# 该脚本用于: 全局日志工具
#
# 设计要点:
#   1. 双输出: 控制台 + 文件(排查线上问题时文件日志是唯一线索)
#   2. 幂等注册: if not logger.handlers —— 模块被重复导入时不会打两遍日志
#   3. 单例 logger: 全项目 from base.logger import logger 复用同一实例
#   4. 目录自动创建: os.makedirs(exist_ok=True)，不存在则建、存在不报错
#
# 用法:
#   from base.logger import logger
#   logger.info("消息")  /  logger.warning(...)  /  logger.error(...)

import logging
import os
import sys

# 直接依赖 base.config(不经过 base 包根)，避免 __init__ 未执行完时的导入顺序问题
from base.config import config

# ─────────────── 日志文件路径 ───────────────
# Config 已经算好绝对路径(相对路径会拼到项目根目录下)
log_file = config.LOG_FILE


def setup_logger(log_file: str = log_file) -> logging.Logger:
    """
    创建并返回日志记录器，同时输出到控制台和文件。

    :param log_file: 日志文件绝对路径
    :return: 配置好的 logging.Logger
    """
    # 1. 确保日志目录存在(exist_ok=True: 已存在不抛异常)
    log_dir = os.path.dirname(log_file)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    # 2. 取/建日志记录器
    logger = logging.getLogger('CrossBorder')
    logger.setLevel(getattr(logging, config.LOG_LEVEL.upper(), logging.INFO))

    # 3. 幂等守卫: handlers 非空说明已配置过，直接返回
    #    没有这个判断的话，模块被多次导入会导致每条日志打印多遍
    if not logger.handlers:
        # 3.1 控制台处理器
        console_handler = logging.StreamHandler(stream=sys.stdout)
        console_handler.setLevel(logging.INFO)

        # 3.2 文件处理器(encoding='utf-8' 必须有，否则中文写文件报错)
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)

        # 3.3 统一格式: 时间 - 名称 - 级别 - 内容
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
        )
        console_handler.setFormatter(formatter)
        file_handler.setFormatter(formatter)

        # 3.4 挂载
        logger.addHandler(console_handler)
        logger.addHandler(file_handler)

        # 3.5 阻止向 root logger 冒泡，避免被第三方库的 handler 重复输出
        logger.propagate = False

    return logger


# ─────────────── 模块级单例 ───────────────
logger = setup_logger()


# ─────────────── 第三方库降噪 ───────────────
# 这些库在 INFO 级别输出大量无关内容，会把我们的日志淹掉
for _noisy in ('httpx', 'httpcore', 'urllib3', 'openai', 'matplotlib',
               'PIL', 'modelscope', 'transformers', 'sentence_transformers'):
    logging.getLogger(_noisy).setLevel(logging.WARNING)


if __name__ == '__main__':
    # 自测: python -m base.logger
    print("=" * 64)
    print(f"日志文件: {log_file}")
    print(f"处理器数量: {len(logger.handlers)} (应为 2)")
    print("=" * 64)

    logger.info("这是一条 INFO 日志")
    logger.warning("这是一条 WARNING 日志")
    logger.error("这是一条 ERROR 日志")

    # 幂等验证: 再次调用不应增加 handler
    logger2 = setup_logger()
    assert len(logger2.handlers) == 2, f"重复调用产生了 {len(logger2.handlers)} 个 handler"
    print(f"幂等验证通过: 重复调用后仍是 {len(logger2.handlers)} 个 handler")

    # 文件写入验证
    assert os.path.exists(log_file), f"日志文件未生成: {log_file}"
    print(f"日志文件已写入 {os.path.getsize(log_file)} 字节 → {log_file}")
