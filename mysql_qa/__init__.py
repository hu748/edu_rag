# mysql_qa 包 —— MySQL 精确问答链路
#
# 职责: 高频问答库(FAQ)的检索与缓存，链路独立于 RAG，可单独跑通。
#
# 已实现:
#   MySQLClient  —— 连接池 / 建库建表 / FAQ 与结构化查询

from mysql_qa.db.mysql_client import MySQLClient

__all__ = ["MySQLClient"]
