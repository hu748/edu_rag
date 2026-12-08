# mysql_qa 包 —— MySQL 精确问答链路
#
# 职责: 高频问答库(FAQ)的检索与缓存，链路独立于 RAG，可单独跑通。
#
# 组件:
#   MySQLClient  —— 连接池 / 建库建表 / FAQ 与结构化查询
#   RedisClient  —— 答案缓存(带 TTL) / 问题库缓存 / 限流
#   BM25Search   —— BM25 检索 + softmax 阈值判定
#   preprocess_* —— 多语言分词(中文 jieba / 英文 nltk 词干还原)

from mysql_qa.db.mysql_client import MySQLClient
from mysql_qa.cache.redis_client import RedisClient
from mysql_qa.retrieval.bm25_search import BM25Search
from mysql_qa.utils.preprocess import preprocess_text, preprocess_text_multilang

__all__ = ["MySQLClient", "RedisClient", "BM25Search",
           "preprocess_text", "preprocess_text_multilang"]
