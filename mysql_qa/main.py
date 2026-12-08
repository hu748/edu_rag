# 该脚本用于: MySQL 问答链路的命令行入口 —— 里程碑 M1 的验收点
#
# ═══════════════════════════════════════════════════════════════════
# 这条链路在整个系统里的位置
# ═══════════════════════════════════════════════════════════════════
#
# 完整系统是"五层漏斗"，本文件负责第 1 层(FAQ 直答)：
#
#   用户提问
#     └─ ① 问候语正则        ~0ms    app.py
#     └─ ② Redis 答案缓存    ~1ms    ← 本文件
#     └─ ③ BM25 + MySQL      ~10ms   ← 本文件
#     └─ ④ 结构化精确查询     ~20ms   编排层(待实现)
#     └─ ⑤ RAG(检索+生成)    ~8s     rag_qa(待实现)
#
# 为什么先做这一层(而不是先做 RAG):
#   它只依赖 MySQL + Redis，不需要向量库、不需要模型权重、不需要 LLM 额度。
#   做完就能对着终端问"发到美国运费多少"并拿到答案 —— 这是整个项目里
#   第一个能给人演示的东西，也是 20 天工期里最先建立正反馈的里程碑。
#
# ═══════════════════════════════════════════════════════════════════
# 关于 query() 的返回值 —— 一个刻意保留的设计
# ═══════════════════════════════════════════════════════════════════
#
# 返回 (答案, need_rag) 而不是直接返回字符串：
#   上层编排层需要知道这次是"FAQ 直答了"还是"该转 RAG 了"。
#   把决策用一个 bool 显式传出去，比让上层拿 None 去猜"是没命中还是真没答案"清楚。
#   这与 BM25Search.search 的契约保持一致，链路里上下两层不改变语义。

import argparse
import os
import sys
import time

# 把项目根目录加入 sys.path，保证可以从任何目录运行本脚本
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from base.config import config                       # noqa: E402
from base.logger import logger                       # noqa: E402
from mysql_qa.cache.redis_client import RedisClient  # noqa: E402
from mysql_qa.db.mysql_client import MySQLClient     # noqa: E402
from mysql_qa.retrieval.bm25_search import BM25Search  # noqa: E402


# ═══════════════════════════════════════════════════════════════════
# 一类: MySQL 问答系统 —— 把三个组件串成一条可问答的链路
# ═══════════════════════════════════════════════════════════════════
class MySQLQASystem:
    """
    MySQL 链路门面。

    职责边界: 只做"编排 + 埋点"，检索逻辑全在 BM25Search 里。
    保持这个边界的好处是 —— 以后换成别的检索实现时，本文件不用改。
    """

    def __init__(self):
        self.logger = logger
        # 装配顺序有依赖: BM25Search 需要另外两个客户端已就绪
        self.mysql_client = MySQLClient()
        self.redis_client = RedisClient()
        self.bm25_search = BM25Search(self.redis_client, self.mysql_client)

    def query(self, query: str) -> tuple:
        """
        查询一次。

        :param query: 用户问题
        :return: (答案, need_rag)
                 命中 → ("答案文本", False)
                 未命中 → (None, True)   ← 上层据此转 RAG
        """
        start_time = time.time()
        self.logger.info(f"处理查询: {query}")

        answer, need_rag = self.bm25_search.search(query)

        elapsed = time.time() - start_time
        if answer:
            self.logger.info(f"FAQ 命中 | 耗时 {elapsed:.3f}s")
        else:
            self.logger.info(f"FAQ 未命中，需转 RAG | 耗时 {elapsed:.3f}s")
        return answer, need_rag

    def stats(self) -> dict:
        """
        链路自检信息。

        排查"为什么这个问题没命中"时先看这里：
        索引规模为 0 说明压根没导数据，语言分布不对说明问的语言库里没有。
        """
        return {
            "索引规模": len(self.bm25_search.questions or []),
            "语言分布": self.bm25_search._lang_distribution or {},
            "BM25 阈值": config.BM25_THRESHOLD,
        }

    def close(self):
        """关闭连接 —— 只关 MySQL，Redis 由 redis-py 内部管理连接池"""
        self.mysql_client.close()


# ═══════════════════════════════════════════════════════════════════
# 二类: 交互式命令行
# ═══════════════════════════════════════════════════════════════════
def interactive(system: MySQLQASystem):
    """最朴素的 REPL —— M1 阶段"能演示"的含义就是这个"""
    info = system.stats()
    print("\n" + "=" * 64)
    print("  MySQL FAQ 问答链路（里程碑 M1）")
    print("=" * 64)
    print(f"  索引规模  : {info['索引规模']} 条问题")
    print(f"  语言分布  : {info['语言分布']}")
    print(f"  BM25 阈值 : {info['BM25 阈值']}")
    print("-" * 64)
    print("  输入问题回车提问；:stats 看链路状态；exit 退出")
    print("=" * 64)

    while True:
        try:
            query = input("\n请输入查询: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not query:
            continue
        if query.lower() == "exit":
            logger.info("退出 MySQL 系统")
            print("再见！")
            break
        if query == ":stats":
            for k, v in system.stats().items():
                print(f"  {k}: {v}")
            continue

        try:
            answer, need_rag = system.query(query)
        except Exception as e:
            # 单次查询失败不该让整个 REPL 崩掉
            logger.error(f"查询异常: {e}", exc_info=True)
            print("  查询出错，请重试（详情见日志）")
            continue

        if answer:
            print(f"\n  FAQ 直答: {answer}")
        else:
            print("\n  FAQ 未命中 → 该问题应转 RAG 链路（尚未实现）")


# ═══════════════════════════════════════════════════════════════════
# 三类: M1 验收自测
# ═══════════════════════════════════════════════════════════════════
# 用例分两组，必须分开统计 —— 分开才有诊断价值:
#   精确组: 提问与 FAQ 库里的问法一致      → 反映"直答"能力上限
#   转述组: 换个说法问同一个问题(更难)    → 反映 BM25 的泛化能力
# 混在一起算一个命中率，命中率低时无法判断是数据问题还是表述问题。
ZH_EXACT = [
    "发到美国运费多少", "寄到德国要交关税吗", "可以退货吗", "退款要多久到账",
    "支持哪些付款方式", "退货要花多少钱", "保修期多久", "欧洲 VAT 是多少",
    "关税怎么计算", "有货吗", "发日本运费多少", "怎么查退款进度",
]
ZH_PARAPHRASE = [
    "美国几天能到", "包裹丢了怎么办", "英国关税起征点是多少", "支付失败怎么办",
    "换货怎么办", "我需要交多少税", "这个多少钱", "发货要几天",
]
EN_EXACT = [
    "How much does shipping to the US cost?",
    "Can I return an item?",
    "How long does a refund take?",
    "What is the EU customs duty threshold?",
    "What payment methods do you accept?",
]
EN_PARAPHRASE = [
    "Whats the shipping fee to America?",
    "Can I send it back if I dont like it?",
    "How much duty do I pay in the UK?",
    "My parcel never arrived",
    "Do you take PayPal?",
]

# 无答案用例 —— 计划里点名的"边界意图"难例，必须返回 (None, True) 而不是乱命中
NO_ANSWER_CASES = ["你们卖火箭吗", "量子纠缠是什么", "如何申请美国签证"]


def _run_batch(system: MySQLQASystem, cases: list) -> dict:
    """跑一批用例，返回 {命中数, 总数, 命中列表, 未命中列表, 最慢耗时}"""
    hits, misses, slowest = [], [], 0.0
    for q in cases:
        start = time.time()
        try:
            answer, _ = system.query(q)
        except Exception as e:
            logger.error(f"用例执行失败 [{q}]: {e}")
            answer = None
        elapsed = time.time() - start
        slowest = max(slowest, elapsed)
        (hits if answer else misses).append(q)
    return {"命中": len(hits), "总数": len(cases),
            "命中率": len(hits) / len(cases) if cases else 0.0,
            "命中列表": hits, "未命中列表": misses, "最慢耗时": slowest}


def _report(title: str, result: dict, bar: float):
    """打印一组用例的结果，并返回是否达标"""
    rate = result["命中率"]
    ok = rate >= bar
    print(f"\n  {title}")
    print(f"    命中 {result['命中']}/{result['总数']}  "
          f"= {rate:.0%}   要求 ≥ {bar:.0%}   {'[达标]' if ok else '[未达标]'}")
    print(f"    最慢一次耗时 {result['最慢耗时']:.3f}s（M1 要求 < 1s）")
    if result["未命中列表"]:
        print(f"    未命中: {'、'.join(result['未命中列表'])}")
    return ok


def selftest() -> int:
    """
    M1 验收自测 —— 逐条核对里程碑的四项验收标准。

    :return: 进程退出码(0 通过 / 1 未通过)
    """
    print("=" * 68)
    print("  里程碑 M1 验收自测")
    print("=" * 68)

    system = MySQLQASystem()
    checks = []
    try:
        info = system.stats()
        print(f"\n  索引规模: {info['索引规模']} 条问题 | 语言分布: {info['语言分布']}")
        print(f"  BM25 阈值: {info['BM25 阈值']}")

        # ── 前置: 索引为空说明没导数据，后面全是无意义的失败 ──
        if info["索引规模"] == 0:
            print("\n  [X] FAQ 索引为空 —— 请先执行:")
            print("        python scripts/create_tables.py")
            print("        python scripts/import_data.py")
            return 1

        # ── 验收 1/3: 命中率 ──
        print("\n" + "-" * 68)
        print("  【验收 1+3】高频问题命中率（中文 > 60%，英文 > 40%）")
        print("-" * 68)
        zh_exact = _run_batch(system, ZH_EXACT)
        zh_para = _run_batch(system, ZH_PARAPHRASE)
        en_exact = _run_batch(system, EN_EXACT)
        en_para = _run_batch(system, EN_PARAPHRASE)

        zh_all = {"命中": zh_exact["命中"] + zh_para["命中"],
                  "总数": zh_exact["总数"] + zh_para["总数"],
                  "命中率": (zh_exact["命中"] + zh_para["命中"]) /
                            (zh_exact["总数"] + zh_para["总数"]),
                  "未命中列表": zh_exact["未命中列表"] + zh_para["未命中列表"],
                  "最慢耗时": max(zh_exact["最慢耗时"], zh_para["最慢耗时"])}
        en_all = {"命中": en_exact["命中"] + en_para["命中"],
                  "总数": en_exact["总数"] + en_para["总数"],
                  "命中率": (en_exact["命中"] + en_para["命中"]) /
                            (en_exact["总数"] + en_para["总数"]),
                  "未命中列表": en_exact["未命中列表"] + en_para["未命中列表"],
                  "最慢耗时": max(en_exact["最慢耗时"], en_para["最慢耗时"])}

        _report("中文·精确问法", zh_exact, 0.60)
        _report("中文·转述问法", zh_para, 0.60)
        _report("英文·精确问法", en_exact, 0.40)
        _report("英文·转述问法", en_para, 0.40)
        checks.append(("中文命中率 > 60%", _report("中文·合计", zh_all, 0.60)))
        checks.append(("英文命中率 > 40%", _report("英文·合计", en_all, 0.40)))

        # ── 验收 2: Redis 答案缓存 ──
        print("\n" + "-" * 68)
        print("  【验收 2】同一问题第二次提问走 Redis 缓存")
        print("-" * 68)
        probe = "发到美国运费多少"
        cache_key = RedisClient._answer_key(probe)
        system.redis_client.delete(cache_key)          # 先清掉，保证是干净起点

        first_answer, _ = system.query(probe)
        cached = system.redis_client.get_answer(probe)
        ttl_left = system.redis_client.client.ttl(cache_key)
        second_answer, _ = system.query(probe)

        print(f"    首次答案 : {str(first_answer)[:48]}")
        print(f"    缓存内容 : {str(cached)[:48]}")
        print(f"    剩余有效期: {ttl_left} 秒")
        cache_ok = bool(first_answer) and cached == first_answer and ttl_left > 0 \
            and second_answer == first_answer
        if not first_answer:
            print("    [!] 该问题首次就未命中，无法验证缓存 —— 命中率问题见上")
        print(f"    结果: {'[通过]' if cache_ok else '[未通过]'}")
        checks.append(("同一问题第二次走缓存", cache_ok))

        # ── 验收 4: 无匹配时优雅返回，不崩溃 ──
        print("\n" + "-" * 68)
        print("  【验收 4】无匹配时返回 (None, True)，不崩溃、不乱命中")
        print("-" * 68)
        no_answer_ok = True
        for q in NO_ANSWER_CASES:
            try:
                answer, need_rag = system.bm25_search.search(q)
            except Exception as e:
                print(f"    [X] {q} → 抛异常 {type(e).__name__}: {e}")
                no_answer_ok = False
                continue
            good = answer is None and need_rag is True
            no_answer_ok = no_answer_ok and good
            shown = f"命中「{answer[:30]}」" if answer else "未命中，转 RAG"
            print(f"    {'[OK]' if good else '[X] '} {q} → {shown}")
        checks.append(("无匹配返回 (None, True)", no_answer_ok))

        # ── 汇总 ──
        print("\n" + "=" * 68)
        print("  验收汇总")
        print("=" * 68)
        for name, ok in checks:
            print(f"  {'[通过]' if ok else '[未通过]'}  {name}")
        passed = sum(1 for _, ok in checks if ok)
        print("-" * 68)
        print(f"  {passed}/{len(checks)} 项通过")
        if passed < len(checks):
            print("\n  若命中率不达标，先看这两点:")
            print("    1. config.ini 的 bm25_threshold —— softmax 概率在几百条语料上")
            print("       分布很平坦，0.85 会非常难命中，需要用真实命中率反推合理值")
            print("    2. FAQ 库里有没有覆盖这些问题 —— 用 :stats 或 explain() 查")
        print("=" * 68)
        return 0 if passed == len(checks) else 1

    finally:
        system.close()


# ═══════════════════════════════════════════════════════════════════
# 四类: 入口
# ═══════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(description="MySQL FAQ 问答链路")
    ap.add_argument("--selftest", action="store_true",
                    help="跑里程碑 M1 的验收自测，不进入交互模式")
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    try:
        system = MySQLQASystem()
    except Exception as e:
        # 起不来时给出明确指引，而不是抛一栈连接错误
        logger.error(f"初始化失败: {e}")
        print(f"\n  [X] 初始化失败: {type(e).__name__}: {e}")
        print("      请确认服务已启动:  docker compose up -d mysql redis")
        print("      以及数据已导入:    python scripts/import_data.py")
        return 1

    try:
        interactive(system)
    finally:
        system.close()
    return 0


if __name__ == "__main__":
    # 用法:
    #   python -m mysql_qa.main              交互式提问
    #   python -m mysql_qa.main --selftest   M1 验收自测
    sys.exit(main())
