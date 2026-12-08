# 该脚本用于: MySQL 数据访问层
#
# 设计要点:
#   1. 连接池(PooledDB) 而非单连接 —— 单连接在多请求并发时会串游标(一个请求
#      的 fetchall() 读到另一个请求的结果)，这是必须避免的隐患。
#   2. get_cursor() 上下文管理器 —— 每处调用拿到独立游标，用完自动归还。
#   3. 建库与建表分离:
#        ensure_database() —— 连"服务器"建库(此时还不能选中库)
#        create_tables()   —— 连"库"建表
#   4. 建表语句是唯一来源，放在这里而不是 .sql 文件 —— 避免两处定义产生漂移。
#   5. 异常分两类:
#        初始化/写入失败 → 记录 + 回滚 + 抛出(让调用方感知)
#        查询失败        → 记录 + 返回类型一致的兜底值(不拖垮整条链路)

import pymysql
import pandas as pd
from contextlib import contextmanager
from dbutils.pooled_db import PooledDB

from base.config import config
from base.logger import logger


class MySQLClient:
    """MySQL 访问入口 —— 封装连接池、建库建表、以及各业务查询。"""

    # ─────────────── 建表语句(唯一来源) ───────────────
    # 全部使用 CREATE TABLE IF NOT EXISTS，可重复执行(幂等)
    TABLE_DDL = {
        # ① FAQ 高频问答库 —— BM25 命中的答案来源
        "faq": """
            CREATE TABLE IF NOT EXISTS faq (
                id          INT AUTO_INCREMENT PRIMARY KEY,
                domain      VARCHAR(20)  NOT NULL   COMMENT '业务域',
                region      VARCHAR(10)  DEFAULT 'global' COMMENT '适用地区',
                question    VARCHAR(1000) NOT NULL  COMMENT '买家问法',
                answer      VARCHAR(2000) NOT NULL  COMMENT '标准答案',
                lang        VARCHAR(10)  DEFAULT 'zh' COMMENT '问题语言',
                updated_at  DATETIME DEFAULT CURRENT_TIMESTAMP
                            ON UPDATE CURRENT_TIMESTAMP,
                INDEX idx_domain (domain),
                INDEX idx_lang (lang),
                INDEX idx_domain_region (domain, region)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='高频固定问题库'
        """,

        # ② 商品规格表 —— 价格/库存必须精确，走 SQL 而非向量检索
        "product_spec": """
            CREATE TABLE IF NOT EXISTS product_spec (
                sku         VARCHAR(50) PRIMARY KEY COMMENT '商品编码，如 BT-EAR-001',
                title       VARCHAR(500)                 COMMENT '商品标题',
                price_usd   DECIMAL(10,2)                COMMENT '售价(美元)',
                stock       INT DEFAULT 0                COMMENT '库存',
                color       VARCHAR(100),
                size        VARCHAR(100),
                weight_g    INT                          COMMENT '重量(克)，用于运费计算',
                category    VARCHAR(100),
                updated_at  DATETIME DEFAULT CURRENT_TIMESTAMP
                            ON UPDATE CURRENT_TIMESTAMP,
                INDEX idx_category (category)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='商品规格与价格'
        """,

        # ③ 物流报价表 —— 带有效期，过期报价不能返回给用户
        "shipping_rate": """
            CREATE TABLE IF NOT EXISTS shipping_rate (
                id          INT AUTO_INCREMENT PRIMARY KEY,
                country     VARCHAR(50) NOT NULL COMMENT '目的地国家(中文)',
                carrier     VARCHAR(50)          COMMENT '承运商',
                method      VARCHAR(50)          COMMENT '运输方式',
                weight_min  INT                  COMMENT '重量区间下限(克)',
                weight_max  INT                  COMMENT '重量区间上限(克)',
                price_cny   DECIMAL(10,2)        COMMENT '运费(人民币)',
                days_min    INT                  COMMENT '最短时效(工作日)',
                days_max    INT                  COMMENT '最长时效(工作日)',
                valid_from  DATE                 COMMENT '报价生效日',
                valid_to    DATE                 COMMENT '报价失效日，NULL 表示长期有效',
                INDEX idx_country (country),
                INDEX idx_country_weight (country, weight_min, weight_max)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='物流报价(强时效)'
        """,

        # ④ 订单表 —— 支撑"我的包裹到哪了"这类查询
        "orders": """
            CREATE TABLE IF NOT EXISTS orders (
                order_no    VARCHAR(30) PRIMARY KEY COMMENT '订单号',
                sku         VARCHAR(50),
                country     VARCHAR(50),
                status      VARCHAR(20) DEFAULT 'pending'
                            COMMENT 'pending/shipped/in_transit/delivered/returned',
                tracking_no VARCHAR(50)  COMMENT '物流单号',
                amount_usd  DECIMAL(10,2),
                created_at  DATETIME DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_status (status),
                INDEX idx_tracking (tracking_no)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='订单状态'
        """,

        # ⑤ 会话历史表 —— 保留最近 5 轮，写入时清理超出部分
        "conversations": """
            CREATE TABLE IF NOT EXISTS conversations (
                id          INT AUTO_INCREMENT PRIMARY KEY,
                session_id  VARCHAR(36) NOT NULL,
                question    TEXT NOT NULL,
                answer      TEXT NOT NULL,
                timestamp   DATETIME NOT NULL,
                INDEX idx_session_id (session_id),
                INDEX idx_session_time (session_id, timestamp)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='多轮对话历史'
        """,
    }

    # ─────────────── 初始化 ───────────────
    def __init__(self):
        self.logger = logger
        self.pool = None
        # 先建库，再建连接池(池要选中库，库不存在会失败)
        self.ensure_database()
        self._init_pool()
        self.create_tables()

    def ensure_database(self):
        """
        确保数据库存在。
        注意: 必须用【不指定 database】的连接才能执行 CREATE DATABASE。
        Docker 的 MYSQL_DATABASE 环境变量已会自动建库，这里是双保险
        (也支持用本机 MySQL 的场景)。
        """
        try:
            conn = pymysql.connect(
                host=config.MYSQL_HOST, port=config.MYSQL_PORT,
                user=config.MYSQL_USER, password=config.MYSQL_PASSWORD,
                charset='utf8mb4', connect_timeout=5,
            )
            with conn.cursor() as cur:
                cur.execute(
                    f"CREATE DATABASE IF NOT EXISTS `{config.MYSQL_DATABASE}` "
                    f"DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
                )
            conn.commit()
            conn.close()
            self.logger.info(f"数据库就绪: {config.MYSQL_DATABASE}")
        except pymysql.MySQLError as e:
            self.logger.error(f"建库失败: {e}")
            raise

    def _init_pool(self):
        """建连接池 —— 请确认 MySQL 已启动，池在构造时就会建 mincached 个连接"""
        try:
            self.pool = PooledDB(
                creator=pymysql,
                maxconnections=10,   # 最大连接数
                mincached=2,         # 启动时预建 2 个
                maxcached=5,
                blocking=True,       # 池满时阻塞等待而非报错
                ping=1,              # 每次取连接前 ping，避免 MySQL 8 小时断连
                host=config.MYSQL_HOST, port=config.MYSQL_PORT,
                user=config.MYSQL_USER, password=config.MYSQL_PASSWORD,
                database=config.MYSQL_DATABASE,
                charset='utf8mb4',
            )
            self.logger.info(f"MySQL 连接池就绪: "
                             f"{config.MYSQL_HOST}:{config.MYSQL_PORT}/{config.MYSQL_DATABASE}")
        except pymysql.MySQLError as e:
            self.logger.error(f"MySQL 连接池初始化失败: {e}")
            raise

    @contextmanager
    def get_cursor(self):
        """
        每次调用拿到独立游标，退出时归还连接。
        为什么不用 self.cursor？—— 全局共享游标在并发时会串数据。
        """
        conn = self.pool.connection()
        cursor = conn.cursor()
        try:
            yield cursor, conn
        finally:
            cursor.close()
            conn.close()      # PooledDB 的 close 是归还池，不是真关闭

    # ─────────────── 建表 ───────────────
    def create_tables(self):
        """建全部业务表(幂等，可重复执行)"""
        try:
            with self.get_cursor() as (cur, conn):
                for name, ddl in self.TABLE_DDL.items():
                    cur.execute(ddl)
                    self.logger.info(f"表就绪: {name}")
                conn.commit()
            self.logger.info(f"共 {len(self.TABLE_DDL)} 张表初始化完成")
        except pymysql.MySQLError as e:
            self.logger.error(f"建表失败: {e}")
            raise

    def list_tables(self) -> list:
        """列出当前库的所有表 —— 用于验证建表结果"""
        with self.get_cursor() as (cur, _):
            cur.execute("SHOW TABLES")
            return [r[0] for r in cur.fetchall()]

    def table_counts(self) -> dict:
        """统计各表行数 —— 用于验证数据导入结果"""
        counts = {}
        with self.get_cursor() as (cur, _):
            for name in self.TABLE_DDL:
                cur.execute(f"SELECT COUNT(*) FROM `{name}`")
                counts[name] = cur.fetchone()[0]
        return counts

    # ─────────────── 数据导入 ───────────────
    def insert_faq_data(self, csv_path: str, clear_first: bool = False) -> int:
        """
        从 CSV 批量导入 FAQ。
        用 executemany 而非逐行 insert —— 2000 行逐行插入要 2000 次网络往返。

        :param clear_first: 是否先清空 faq 表(避免重复导入产生冗余数据)
        :return: 插入条数
        """
        try:
            df = pd.read_csv(csv_path)
            rows = [
                (row.get('domain', 'product'), row.get('region', 'global'),
                 row['question'], row['answer'], row.get('lang', 'zh'))
                for _, row in df.iterrows()
            ]
            with self.get_cursor() as (cur, conn):
                if clear_first:
                    cur.execute("TRUNCATE TABLE faq")
                cur.executemany(
                    "INSERT INTO faq(domain, region, question, answer, lang) "
                    "VALUES(%s,%s,%s,%s,%s)", rows
                )
                conn.commit()
            self.logger.info(f"FAQ 导入完成: {len(rows)} 条")
            return len(rows)
        except Exception as e:
            self.logger.error(f"FAQ 导入失败: {e}")
            raise

    @staticmethod
    def _nan_to_none(value):
        """
        清洗 pandas 读 CSV 产生的空值。

        空单元格读出来是 NaN(浮点)，不是 None。直接拼进 SQL 会写成字符串 'nan'，
        对 INT / DECIMAL / DATE 列是脏数据，还会让 valid_to 的 NULL 判断失效
        —— 报价表里 "NULL 表示长期有效"，被写成 'nan' 就永远查不出来了。
        """
        if value is None:
            return None
        return None if isinstance(value, float) and pd.isna(value) else value

    def insert_product_spec_data(self, csv_path: str, clear_first: bool = True) -> int:
        """
        从 CSV 批量导入商品规格。

        :param clear_first: 全量重灌(默认)。CSV 是商品表的权威来源，
                            先 TRUNCATE 再插 —— 重复执行不产生重复数据(幂等)
        :return: 插入条数
        """
        try:
            df = pd.read_csv(csv_path)
            clean = self._nan_to_none
            rows = [
                (row['sku'], clean(row.get('title')), clean(row.get('price_usd')),
                 clean(row.get('stock')), clean(row.get('color')), clean(row.get('size')),
                 clean(row.get('weight_g')), clean(row.get('category')))
                for _, row in df.iterrows()
            ]
            with self.get_cursor() as (cur, conn):
                if clear_first:
                    cur.execute("TRUNCATE TABLE product_spec")
                cur.executemany(
                    "INSERT INTO product_spec"
                    "(sku,title,price_usd,stock,color,size,weight_g,category) "
                    "VALUES(%s,%s,%s,%s,%s,%s,%s,%s)", rows
                )
                conn.commit()
            self.logger.info(f"商品规格导入完成: {len(rows)} 条")
            return len(rows)
        except Exception as e:
            self.logger.error(f"商品规格导入失败: {e}")
            raise

    def insert_shipping_rate_data(self, csv_path: str, clear_first: bool = True) -> int:
        """
        从 CSV 批量导入物流报价。

        :param clear_first: 全量重灌(默认)。报价是强时效数据，
                            每次导入都应以 CSV 为准整体覆盖，不做增量合并
        :return: 插入条数
        """
        try:
            df = pd.read_csv(csv_path)
            clean = self._nan_to_none
            rows = [
                (row['country'], clean(row.get('carrier')), clean(row.get('method')),
                 clean(row.get('weight_min')), clean(row.get('weight_max')),
                 clean(row.get('price_cny')), clean(row.get('days_min')),
                 clean(row.get('days_max')), clean(row.get('valid_from')),
                 clean(row.get('valid_to')))
                for _, row in df.iterrows()
            ]
            with self.get_cursor() as (cur, conn):
                if clear_first:
                    cur.execute("TRUNCATE TABLE shipping_rate")
                cur.executemany(
                    "INSERT INTO shipping_rate"
                    "(country,carrier,method,weight_min,weight_max,price_cny,"
                    "days_min,days_max,valid_from,valid_to) "
                    "VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)", rows
                )
                conn.commit()
            self.logger.info(f"物流报价导入完成: {len(rows)} 条")
            return len(rows)
        except Exception as e:
            self.logger.error(f"物流报价导入失败: {e}")
            raise

    # ─────────────── FAQ 查询 ───────────────
    def fetch_questions(self):
        """
        取全部问题 —— 供给 BM25 建索引。
        :return: 元组嵌套 [(问题1,), (问题2,), ...]，取值需用 q[0]
        """
        try:
            with self.get_cursor() as (cur, _):
                cur.execute("SELECT question FROM faq")
                return cur.fetchall()
        except pymysql.MySQLError as e:
            self.logger.error(f"问题查询失败: {e}")
            return []

    def fetch_answer(self, question: str):
        """按问题精确取答案 —— BM25 命中后用原问题回查"""
        try:
            with self.get_cursor() as (cur, _):
                cur.execute("SELECT answer FROM faq WHERE question=%s", (question,))
                row = cur.fetchone()
            return row[0] if row else None
        except pymysql.MySQLError as e:
            self.logger.error(f"答案查询失败: {e}")
            return None

    # ─────────────── 结构化查询(电商核心) ───────────────
    def fetch_product_by_sku(self, sku: str):
        """
        按 SKU 查商品 —— 价格/库存走这条精确路径，绝不经过 LLM 转述。

        :return: dict 或 None
        """
        try:
            with self.get_cursor() as (cur, _):
                cur.execute(
                    "SELECT sku,title,price_usd,stock,color,size,weight_g,category,updated_at "
                    "FROM product_spec WHERE sku=%s", (sku,)
                )
                row = cur.fetchone()
            if not row:
                return None
            cols = ['sku', 'title', 'price_usd', 'stock', 'color',
                    'size', 'weight_g', 'category', 'updated_at']
            return dict(zip(cols, row))
        except pymysql.MySQLError as e:
            self.logger.error(f"SKU 查询失败: {e}")
            return None

    def fetch_shipping_rate(self, country: str, weight_g: int) -> list:
        """
        按国家 + 重量查运费。
        关键: 只返回【有效期内】的报价 —— 这是时效性的第二道防线
        (第一道在 Milvus 的时间过滤)。
        """
        try:
            with self.get_cursor() as (cur, _):
                cur.execute("""
                    SELECT carrier, method, price_cny, days_min, days_max, valid_to
                    FROM shipping_rate
                    WHERE country = %s
                      AND %s BETWEEN weight_min AND weight_max
                      AND (valid_to IS NULL OR valid_to >= CURDATE())
                    ORDER BY price_cny ASC
                """, (country, weight_g))
                rows = cur.fetchall()
            cols = ['carrier', 'method', 'price_cny', 'days_min', 'days_max', 'valid_to']
            return [dict(zip(cols, r)) for r in rows]
        except pymysql.MySQLError as e:
            self.logger.error(f"运费查询失败: {e}")
            return []

    def fetch_order_status(self, order_no: str):
        """按订单号查状态"""
        try:
            with self.get_cursor() as (cur, _):
                cur.execute(
                    "SELECT order_no,status,tracking_no,country,created_at "
                    "FROM orders WHERE order_no = %s", (order_no,)
                )
                row = cur.fetchone()
            if not row:
                return None
            return dict(zip(['order_no', 'status', 'tracking_no',
                             'country', 'created_at'], row))
        except pymysql.MySQLError as e:
            self.logger.error(f"订单查询失败: {e}")
            return None

    # ─────────────── 会话历史 ───────────────
    def save_conversation(self, session_id: str, question: str, answer: str) -> None:
        """
        写入一轮对话，并清理超出 5 轮的旧记录。
        用"写时清理"保证表体积有界，而不是靠定时任务。
        """
        try:
            with self.get_cursor() as (cur, conn):
                cur.execute(
                    "INSERT INTO conversations (session_id, question, answer, timestamp) "
                    "VALUES (%s, %s, %s, NOW())", (session_id, question, answer))
                # 子查询要再包一层 AS sub —— MySQL 不允许在 DELETE 的
                # 子查询里直接引用被删的表
                cur.execute("""
                    DELETE FROM conversations WHERE session_id = %s
                    AND id NOT IN (
                        SELECT id FROM (
                            SELECT id FROM conversations WHERE session_id = %s
                            ORDER BY timestamp DESC LIMIT %s
                        ) AS sub)
                """, (session_id, session_id, 5))
                conn.commit()
        except pymysql.MySQLError as e:
            self.logger.error(f"会话历史写入失败: {e}")
            raise

    def get_conversation_history(self, session_id: str, limit: int = 5) -> list:
        """取最近 N 轮对话，按时间正序返回"""
        try:
            with self.get_cursor() as (cur, _):
                cur.execute("""
                    SELECT question, answer FROM conversations
                    WHERE session_id = %s ORDER BY timestamp DESC LIMIT %s
                """, (session_id, limit))
                rows = cur.fetchall()
            return [{"question": r[0], "answer": r[1]} for r in rows][::-1]
        except pymysql.MySQLError as e:
            self.logger.error(f"会话历史查询失败: {e}")
            return []

    def clear_conversation_history(self, session_id: str) -> bool:
        """清空某会话的全部历史"""
        try:
            with self.get_cursor() as (cur, conn):
                cur.execute("DELETE FROM conversations WHERE session_id = %s",
                            (session_id,))
                conn.commit()
            return True
        except pymysql.MySQLError as e:
            self.logger.error(f"会话历史清除失败: {e}")
            return False

    # ─────────────── 关闭 ───────────────
    def close(self):
        """关闭连接池，释放资源"""
        try:
            if self.pool:
                self.pool.close()
                self.logger.info("MySQL 连接池已关闭")
        except Exception as e:
            self.logger.error(f"关闭连接池失败: {e}")


if __name__ == '__main__':
    # 自测: python -m mysql_qa.db.mysql_client
    # 前提: MySQL 已启动（docker compose up -d）
    client = MySQLClient()
    try:
        print("=" * 64)
        print("建表结果")
        print("=" * 64)
        tables = client.list_tables()
        print("当前库的表:", tables)
        assert set(client.TABLE_DDL.keys()).issubset(set(tables)), \
            f"缺少表: {set(client.TABLE_DDL.keys()) - set(tables)}"
        print("\n各表行数:", client.table_counts())
        print("\nMySQL 客户端自测通过")
    finally:
        client.close()
