# base 包 —— 基础设施层
#
# 职责: 提供与业务无关的通用能力(配置、日志)，被其他所有模块依赖。
# 原则: base 不依赖任何业务模块，保持可独立测试。
#
# ── 导入方式(统一用显式子模块导入) ──
#     from base.config import config      # 配置单例
#     from base.logger import logger      # 日志单例
#
# ── 为什么这个 __init__ 刻意保持空 ──
# 若在此处 import 子模块，会带来两个副作用:
#   1. `python -m base.config` 自测时触发 RuntimeWarning
#      (子模块在包导入后又被执行一次)
#   2. 强制 config 先于 logger 加载的隐式顺序依赖，导入关系变脆
# 保持精简后，导入顺序由使用方显式决定，行为可预测。
#
# 注意: 因此 `from base import config` 拿到的是【模块】而非【实例】，
#       请始终写 `from base.config import config`。
