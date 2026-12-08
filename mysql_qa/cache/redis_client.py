# 该脚本用于: Redis 缓存层
#
# 职责:
#   1. FAQ 答案缓存 —— 同一个问题第二次问直接命中，毫秒级返回
#   2. 问题库缓存   —— 避免每次启动都重拉全表 + 重新分词建 BM25 索引
#   3. 限流         —— Redis 已在依赖里，顺手做大促防刷，零成本
#
# ⚠️ 电商版相对教育版的关键改动: 【缓存必须设过期时间(TTL)】
#   教育版 set_data 没有 TTL，缓存永不过期 —— 教育课程大纲半年不变，无所谓。
#   但电商的运费、关税、汇率随时在变，缓存不过期会让用户看到几个月前的报价。
#   这是"同一个技术在不同业务域要有不同取值"的典型例子。

import json
import time

import redis

from base.config import config
from base.logger import logger


class RedisClient:
    """Redis 访问入口 —— 缓存读写、答案缓存、限流。"""

    def __init__(self):
        self.logger = logger
        try:
            self.client = redis.StrictRedis(
                host=config.REDIS_HOST,
                port=config.REDIS_PORT,
                password=config.REDIS_PASSWORD or None,
                db=config.REDIS_DB,
                # 自动把返回的字节解码成字符串，省去手动 decode
                decode_responses=True,
                # ⚠️ 超时必须有: Redis 挂掉时不能让整个请求卡死在这里
                socket_timeout=3,
                socket_connect_timeout=3,
            )
            # 启动即探活 —— 早失败早发现，比第一次查询时才报错好
            self.client.ping()
        except redis.RedisError as e:
            self.logger.error(f"Redis 连接失败: {e}")
            raise

        # 默认缓存有效期
        self.answer_ttl = config.REDIS_ANSWER_TTL   # 答案: 1 小时(价格会变)
        self.faq_ttl = config.REDIS_FAQ_TTL         # 问题库: 1 天(相对稳定)
        self.logger.info(f"Redis 连接成功: {config.REDIS_HOST}:{config.REDIS_PORT}"
                         f"/db{config.REDIS_DB}")

    # ═══════════ 通用读写 ═══════════
    def set_data(self, key: str, value, ttl: int = None) -> bool:
        """
        写入缓存(Python 对象序列化成 JSON)。

        :param ttl: 过期秒数。None = 用默认 TTL；0 或负数 = 永不过期
        :return: 是否成功
        """
        try:
            ttl = self.answer_ttl if ttl is None else ttl
            # ensure_ascii=False —— 让中文以原样存储，便于在 redis-cli 里直接看
            payload = json.dumps(value, ensure_ascii=False)
            if ttl and ttl > 0:
                self.client.setex(key, ttl, payload)
            else:
                self.client.set(key, payload)
            return True
        except redis.RedisError as e:
            # 缓存写入失败不该影响主流程 —— 降级为"没有缓存"，只记日志
            self.logger.error(f"Redis 写入失败 [{key}]: {e}")
            return False

    def get_data(self, key: str):
        """读取缓存并反序列化。未命中或出错返回 None"""
        try:
            data = self.client.get(key)
            return json.loads(data) if data else None
        except (redis.RedisError, json.JSONDecodeError) as e:
            self.logger.error(f"Redis 读取失败 [{key}]: {e}")
            return None

    def delete(self, key: str) -> bool:
        try:
            self.client.delete(key)
            return True
        except redis.RedisError as e:
            self.logger.error(f"Redis 删除失败 [{key}]: {e}")
            return False

    # ═══════════ 答案缓存 ═══════════
    # 教育版这里读写不对称: set_data 用了 json.dumps，get_answer 却直接返回原始值，
    # 导致命中缓存时答案会多一对引号。新版统一走 set_data/get_data 消除这个问题。
    @staticmethod
    def _answer_key(query: str) -> str:
        """统一的键格式 —— 集中在一处，避免拼接方式不一致"""
        return f"answer:{query.strip()}"

    def set_answer(self, query: str, answer: str, ttl: int = None) -> bool:
        return self.set_data(self._answer_key(query), answer, ttl=ttl)

    def get_answer(self, query: str):
        """取缓存的答案，未命中返回 None"""
        answer = self.get_data(self._answer_key(query))
        if answer:
            self.logger.info(f"Redis 答案命中: {query[:40]}")
        return answer

    # ═══════════ 限流 ═══════════
    def check_rate_limit(self, user_id: str,
                         limit: int = None, window: int = None) -> bool:
        """
        固定窗口限流: window 秒内最多 limit 次请求。

        实现: 用"时间窗口编号"做键 + INCR 计数 + 首次设置 EXPIRE。
        为什么不用滑动窗口? 固定窗口实现简单、够用，且 INCR 是原子操作，
        不会出现并发计数错乱。

        :return: True 允许通过，False 被限流
        """
        limit = limit or config.RATE_LIMIT_REQUESTS
        window = window or config.RATE_LIMIT_WINDOW
        key = f"ratelimit:{user_id}:{int(time.time()) // window}"
        try:
            count = self.client.incr(key)
            if count == 1:
                # 第一次计数时设置过期，保证窗口结束后键自动清理
                self.client.expire(key, window)
            if count > limit:
                self.logger.warning(f"用户 {user_id} 触发限流 ({count}/{limit})")
                return False
            return True
        except redis.RedisError as e:
            # ⚠️ 降级方向: 限流器故障时【放行】而不是拒绝。
            # 理由: 限流是保护性措施，它自己挂了不该阻断正常业务。
            # (若是对外收费接口，则应反过来拒绝，避免超卖)
            self.logger.error(f"限流检查失败，放行: {e}")
            return True

    # ═══════════ 运维辅助 ═══════════
    def ping(self) -> bool:
        """探活 —— 供健康检查与自检脚本使用"""
        try:
            return bool(self.client.ping())
        except redis.RedisError:
            return False

    def info_keys(self) -> list:
        """列出所有键 —— 调试时看缓存里有什么"""
        try:
            return self.client.keys("*")
        except redis.RedisError:
            return []

    def close(self):
        """关闭连接(连接池由 redis-py 内部管理，这里只是断开)"""
        try:
            self.client.close()
            self.logger.info("Redis 连接已关闭")
        except Exception as e:
            self.logger.error(f"关闭 Redis 连接失败: {e}")


if __name__ == '__main__':
    # 自测: python -m mysql_qa.cache.redis_client
    # 前提: Redis 已启动（docker compose up -d redis）
    client = RedisClient()
    try:
        print("=" * 64)
        print("Redis 缓存自测")
        print("=" * 64)

        # 1. PING
        print(f"PING: {client.ping()}")

        # 2. 通用读写
        client.set_data("selftest:key", {"a": 1, "中文": "值"}, ttl=60)
        print(f"读写: {client.get_data('selftest:key')}")

        # 3. 答案缓存（验证不会多出引号）
        client.set_answer("发到美国运费多少", "美国线路首重 ¥58")
        cached = client.get_answer("发到美国运费多少")
        print(f"答案缓存: {cached!r}")
        assert cached == "美国线路首重 ¥58", f"缓存读写不对称! 拿到 {cached!r}"

        # 4. TTL 生效验证
        ttl_left = client.client.ttl("answer:发到美国运费多少")
        print(f"缓存剩余有效期: {ttl_left} 秒 (应为 3600 左右)")
        assert ttl_left > 0, "TTL 未生效! 缓存会一直留在 Redis 里"

        # 5. 限流
        passed = sum(client.check_rate_limit("selftest:user", limit=5, window=60)
                     for _ in range(7))
        print(f"限流: 7 次请求放行 {passed} 次 (应为 5)")
        assert passed == 5, f"限流异常，放行了 {passed} 次"

        # 清理测试数据
        for k in ["selftest:key", "answer:发到美国运费多少"]:
            client.delete(k)
        print("\n全部断言通过")
    finally:
        client.close()
