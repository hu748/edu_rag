# 该脚本用于: 全局配置管理
#
# 设计要点:
#   1. 三层取值优先级: 环境变量 > config.ini > 代码 fallback
#      —— 镜像不变、环境变量换配置，符合 12-Factor 原则。
#   2. 密钥只从环境变量读，绝不落进 config.ini(避免误提交泄露)。
#   3. interpolation=None —— 避免密码/文案里的 $ 或 % 被当作插值语法报错。
#   4. 每个取值都带 fallback —— 配置项缺失不会导致启动崩溃。
#   5. 模块级单例 config —— 全项目 from base.config import config 复用同一实例。

import configparser
import json
import os

# ─────────────── 路径推导(不依赖当前工作目录) ───────────────
# 逐层向上定位项目根目录，这样无论从哪个目录启动脚本都能找到 config.ini
_current_file = os.path.abspath(__file__)        # .../newproject/base/config.py
_current_dir = os.path.dirname(_current_file)    # .../newproject/base
PROJECT_ROOT = os.path.dirname(_current_dir)     # .../newproject
CONFIG_FILE_PATH = os.path.join(PROJECT_ROOT, 'config.ini')


class Config:
    """配置解析类 —— 读取 config.ini 并叠加环境变量，提供统一的配置访问入口。"""

    def __init__(self, config_file: str = CONFIG_FILE_PATH):
        # 1. 解析器: interpolation=None，避免值里的 $ / % 被当插值语法
        self.config = configparser.ConfigParser(interpolation=None)

        # 2. 常用目录(统一在这里推导，其他模块不要再各自算一遍)
        self.PROJECT_ROOT = PROJECT_ROOT
        self.LOG_DIR = os.path.join(PROJECT_ROOT, 'logs')
        self.DATA_DIR = os.path.join(PROJECT_ROOT, 'rag_qa', 'data')
        self.MODELS_DIR = os.path.join(PROJECT_ROOT, 'rag_qa', 'models')
        self.CLASSIFY_DATA_DIR = os.path.join(PROJECT_ROOT, 'rag_qa', 'classify_data')

        # 3. 读配置文件(缺失不报错，全部走 fallback)
        if config_file and os.path.exists(config_file):
            self.config.read(config_file, encoding='utf-8')
        self.config_file = config_file

        # ─────────── MySQL ───────────
        self.MYSQL_HOST = self._env('MYSQL_HOST', 'mysql', 'host', 'localhost')
        self.MYSQL_PORT = self._env_int('MYSQL_PORT', 'mysql', 'port', 3306)
        self.MYSQL_USER = self._env('MYSQL_USER', 'mysql', 'user', 'root')
        self.MYSQL_PASSWORD = self._env('MYSQL_PASSWORD', 'mysql', 'password', '123456')
        self.MYSQL_DATABASE = self._env('MYSQL_DATABASE', 'mysql', 'database', 'crossborder_kg')

        # ─────────── Redis ───────────
        self.REDIS_HOST = self._env('REDIS_HOST', 'redis', 'host', 'localhost')
        self.REDIS_PORT = self._env_int('REDIS_PORT', 'redis', 'port', 6379)
        self.REDIS_PASSWORD = self._env('REDIS_PASSWORD', 'redis', 'password', '123456')
        self.REDIS_DB = self._env_int('REDIS_DB', 'redis', 'db', 0)
        # 答案缓存有效期(秒) —— 电商价格会变，缓存必须过期
        self.REDIS_ANSWER_TTL = self._get_int('redis', 'answer_ttl', 3600)
        # FAQ 问题库缓存有效期(秒) —— 数据相对稳定，可以长一些
        self.REDIS_FAQ_TTL = self._get_int('redis', 'faq_ttl', 86400)

        # ─────────── Milvus ───────────
        self.MILVUS_HOST = self._env('MILVUS_HOST', 'milvus', 'host', 'localhost')
        self.MILVUS_PORT = self._env_int('MILVUS_PORT', 'milvus', 'port', 19530)
        self.MILVUS_DATABASE_NAME = self._env('MILVUS_DATABASE_NAME', 'milvus',
                                              'database_name', 'crossborder')
        self.MILVUS_COLLECTION_NAME = self._env('MILVUS_COLLECTION_NAME', 'milvus',
                                                'collection_name', 'ecomrag_final')

        # ─────────── LLM ───────────
        self.LLM_MODEL = self._get('llm', 'model', 'qwen-plus')
        # 密钥只从环境变量读；ini 里即使写了也忽略(防止明文提交后被误用)
        self.DASHSCOPE_API_KEY = os.getenv('DASHSCOPE_API_KEY', '')
        self.DASHSCOPE_BASE_URL = self._get(
            'llm', 'dashscope_base_url',
            'https://dashscope.aliyuncs.com/compatible-mode/v1')
        self.LLM_TEMPERATURE = float(self._get('llm', 'temperature', '0.3'))
        self.LLM_TIMEOUT = self._get_int('llm', 'timeout', 30)

        # ─────────── 检索参数 ───────────
        self.PARENT_CHUNK_SIZE = self._get_int('retrieval', 'parent_chunk_size', 1500)
        self.CHILD_CHUNK_SIZE = self._get_int('retrieval', 'child_chunk_size', 250)
        self.CHUNK_OVERLAP = self._get_int('retrieval', 'chunk_overlap', 50)
        self.RETRIEVAL_K = self._get_int('retrieval', 'retrieval_k', 5)
        self.CANDIDATE_M = self._get_int('retrieval', 'candidate_m', 3)
        self.KNN_NPROBE = self._get_int('retrieval', 'knn_nprobe', 10)
        # 混合检索权重: 稠密(语义) 1.0，稀疏(关键词) 0.7
        self.DENSE_WEIGHT = float(self._get('retrieval', 'dense_weight', '1.0'))
        self.SPARSE_WEIGHT = float(self._get('retrieval', 'sparse_weight', '0.7'))
        # 时间衰减半衰期(天) —— 每过一个半衰期，时效权重减半
        self.RECENCY_HALF_LIFE_DAYS = self._get_int('retrieval', 'recency_half_life_days', 90)
        # BM25 命中阈值(softmax 归一化后的概率)
        self.BM25_THRESHOLD = float(self._get('retrieval', 'bm25_threshold', '0.85'))
        # 分业务域数据最大有效期(天)，null 表示不过期
        self.MAX_AGE_DAYS = self._get_json('retrieval', 'max_age_days', {})

        # ─────────── 应用配置 ───────────
        self.VALID_SOURCES = self._get_json('app', 'valid_sources', [
            "product", "logistics", "customs", "payment", "aftersale", "platform"])
        self.VALID_REGIONS = self._get_json('app', 'valid_regions', [
            "us", "eu", "uk", "jp", "sea", "global"])
        self.SUPPORT_EMAIL = self._get('app', 'support_email', 'support@example.com')
        self.CUSTOMER_SERVICE_PHONE = self._get('app', 'customer_service_phone', '')
        # 意图分类置信度阈值: 低于此值时不按意图过滤业务域，改为全库检索
        self.CLASSIFIER_CONFIDENCE_THRESHOLD = float(
            self._get('app', 'classifier_confidence_threshold', '0.6'))
        # 单用户限流: window 秒内最多 limit 次请求
        self.RATE_LIMIT_REQUESTS = self._get_int('app', 'rate_limit_requests', 20)
        self.RATE_LIMIT_WINDOW = self._get_int('app', 'rate_limit_window', 60)

        # ─────────── 服务 ───────────
        self.HOST = os.getenv('HOST', self._get('server', 'host', '0.0.0.0'))
        self.PORT = self._env_int('PORT', 'server', 'port', 8080)

        # ─────────── 日志 ───────────
        _log_file = self._get('logger', 'log_file', 'logs/app.log')
        # normpath 统一分隔符，避免拼出混用斜杠的路径
        self.LOG_FILE = (_log_file if os.path.isabs(_log_file)
                         else os.path.normpath(os.path.join(PROJECT_ROOT, _log_file)))
        self.LOG_LEVEL = self._get('logger', 'level', 'INFO')

    # ─────────────── 内部取值工具 ───────────────
    def _env(self, env_key: str, section: str, option: str, default):
        """三层取值: 环境变量 → ini → 默认值"""
        val = os.getenv(env_key)
        if val is not None and val != '':
            return val
        return self._get(section, option, default)

    def _env_int(self, env_key: str, section: str, option: str, default: int) -> int:
        val = os.getenv(env_key)
        if val is not None and val != '':
            try:
                return int(val)
            except ValueError:
                pass
        return self._get_int(section, option, default)

    def _get(self, section: str, option: str, default):
        """读字符串配置项，缺失/异常时返回默认值(不抛异常)"""
        try:
            val = self.config.get(section, option)
            return val if val is not None and val.strip() != '' else default
        except (configparser.NoSectionError, configparser.NoOptionError, ValueError):
            return default

    def _get_int(self, section: str, option: str, default: int) -> int:
        try:
            return self.config.getint(section, option)
        except (configparser.NoSectionError, configparser.NoOptionError, ValueError):
            return default

    def _get_json(self, section: str, option: str, default):
        """
        读 JSON 格式的配置项(列表/字典)。
        用 json.loads 而非 eval —— eval 会让被篡改的配置文件获得任意代码执行能力。
        """
        raw = self._get(section, option, None)
        if raw is None:
            return default
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            # 兼容 ini 里写的单引号列表(非标准 JSON)
            try:
                import ast
                return ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                return default

    # ─────────────── 对外辅助方法 ───────────────
    def max_age_for(self, source: str):
        """取某业务域的数据最大有效期(天)，返回 None 表示不过期"""
        if not source or not isinstance(self.MAX_AGE_DAYS, dict):
            return None
        return self.MAX_AGE_DAYS.get(source)

    def describe(self) -> str:
        """返回配置摘要，供启动日志打印(脱敏，不含任何密钥)"""
        lines = [
            f"项目根目录   : {self.PROJECT_ROOT}",
            f"配置文件     : {self.config_file}",
            f"MySQL        : {self.MYSQL_USER}@{self.MYSQL_HOST}:{self.MYSQL_PORT}/{self.MYSQL_DATABASE}",
            f"Redis        : {self.REDIS_HOST}:{self.REDIS_PORT}/db{self.REDIS_DB} "
            f"(答案缓存 {self.REDIS_ANSWER_TTL}s)",
            f"Milvus       : {self.MILVUS_HOST}:{self.MILVUS_PORT} "
            f"db={self.MILVUS_DATABASE_NAME} collection={self.MILVUS_COLLECTION_NAME}",
            f"LLM          : {self.LLM_MODEL} (temp={self.LLM_TEMPERATURE}) "
            f"key={'已设置' if self.DASHSCOPE_API_KEY else '未设置(!!)'}",
            f"业务域       : {self.VALID_SOURCES}",
            f"地区         : {self.VALID_REGIONS}",
            f"切分         : 父{self.PARENT_CHUNK_SIZE}/子{self.CHILD_CHUNK_SIZE} "
            f"overlap={self.CHUNK_OVERLAP}",
            f"检索         : k={self.RETRIEVAL_K} m={self.CANDIDATE_M} "
            f"权重(dense={self.DENSE_WEIGHT}, sparse={self.SPARSE_WEIGHT})",
            f"服务         : {self.HOST}:{self.PORT}",
            f"日志         : {self.LOG_FILE} ({self.LOG_LEVEL})",
        ]
        return "\n".join(lines)


# 模块级单例: 全项目统一 import 这个对象
config = Config()


if __name__ == '__main__':
    # 自测: python -m base.config
    print("=" * 64)
    print("配置摘要")
    print("=" * 64)
    print(config.describe())
    print("=" * 64)
    # 关键项断言，配置写错时能立刻发现
    assert config.PARENT_CHUNK_SIZE > config.CHILD_CHUNK_SIZE, "父块必须大于子块"
    assert len(config.VALID_SOURCES) >= 1, "至少要有 1 个业务域"
    assert isinstance(config.MAX_AGE_DAYS, dict), "max_age_days 必须是 JSON 对象"
    print("配置校验通过")
