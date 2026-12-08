#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据导入脚本 —— 跨境电商智能问答系统

用途: 把 rag_qa/data/ 下的 CSV 一键导入 MySQL（FAQ / 商品规格 / 物流报价）。

用法:
    # 1. 先启动 MySQL 并建表
    docker compose up -d mysql
    python scripts/create_tables.py

    # 2. 导入全部三类数据
    python scripts/import_data.py

    # 3. 只导入其中一类（可重复指定）
    python scripts/import_data.py --only faq
    python scripts/import_data.py --only product_spec --only shipping_rate

幂等性:
    三类数据都是"先 TRUNCATE 再整表插入"—— CSV 是这三张表的权威来源，
    重复执行结果完全一致，不会产生重复行。
    业务表用追加语义也能做，但那样就得处理主键冲突与历史脏数据，
    对一个"整表刷新"的场景是自找麻烦。

⚠️ 数据来源提醒（重要）:
    rag_qa/data/ 下的 faq.csv / product_spec.csv / shipping_rate.csv
    目前是**种子数据**——金额、时效、税率是为了跑通链路而构造的，
    不能直接当作业务事实。上线前必须:
        1. 用真实业务数据替换这几个 CSV
        2. 逐条核对数字（尤其是关税税率、VAT 比例、运费报价）
    理由: 电商场景里报错一个数字就是纠纷，而 LLM 生成的数字是编造高风险区。
"""

import argparse
import os
import socket
import sys

# 把项目根目录加入 sys.path，保证可以从任何目录运行本脚本
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


# ─────────────── 数据源登记 ───────────────
# (表名, CSV 文件名, 导入方法名) —— 一张表一行，加新表只改这里
DATA_SOURCES = [
    ("faq", "faq.csv", "insert_faq_data"),
    ("product_spec", "product_spec.csv", "insert_product_spec_data"),
    ("shipping_rate", "shipping_rate.csv", "insert_shipping_rate_data"),
]


def _port_open(host, port, timeout=3) -> bool:
    """先探端口，给出"服务没起"这种明确提示，而不是抛一堆连接栈"""
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except (socket.timeout, ConnectionRefusedError, OSError):
        return False


def main():
    ap = argparse.ArgumentParser(description="导入 FAQ / 商品 / 报价数据")
    ap.add_argument("--only", action="append", choices=[s[0] for s in DATA_SOURCES],
                    help="只导入指定表，可重复指定（默认全部）")
    args = ap.parse_args()

    from base.config import config
    from base.logger import logger
    from mysql_qa import MySQLClient

    # 要处理的目标: 未指定 --only 则全部
    targets = [s for s in DATA_SOURCES if not args.only or s[0] in args.only]

    print("=" * 64)
    print("  数据导入 — 跨境电商智能问答系统")
    print("=" * 64)
    print(f"  目标库: {config.MYSQL_USER}@{config.MYSQL_HOST}:{config.MYSQL_PORT}"
          f"/{config.MYSQL_DATABASE}")
    print(f"  数据源: {config.DATA_DIR}")

    # ── 前置检查 1: 端口通不通 ──
    if not _port_open(config.MYSQL_HOST, config.MYSQL_PORT):
        print(f"\n  [X] MySQL 未监听 {config.MYSQL_HOST}:{config.MYSQL_PORT}")
        print("      请先启动服务:  docker compose up -d mysql")
        print("      再等它就绪:    docker compose ps  (看到 cb-mysql 是 healthy)")
        return 1

    # ── 前置检查 2: CSV 文件在不在（先查文件，避免连上库才发现缺文件） ──
    missing = [name for name, fname, _ in targets
               if not os.path.exists(os.path.join(config.DATA_DIR, fname))]
    if missing:
        print(f"\n  [X] 缺少数据文件: {missing}")
        print(f"      请确认它们存在于: {config.DATA_DIR}")
        return 1

    client = None
    try:
        client = MySQLClient()
        before = client.table_counts()

        print("\n" + "-" * 64)
        print("  导入结果")
        print("-" * 64)
        print(f"  {'表名':<16}{'导入前':>8}{'导入后':>8}{'CSV':>8}")

        failed = []
        for name, fname, method in targets:
            csv_path = os.path.join(config.DATA_DIR, fname)
            try:
                # 三个 insert_* 方法签名一致: (csv_path, clear_first)
                inserted = getattr(client, method)(csv_path, clear_first=True)
            except Exception as e:
                logger.error(f"{name} 导入失败: {e}", exc_info=True)
                print(f"  {name:<16}  [X] {type(e).__name__}: {e}")
                failed.append(name)
                continue

            after = client.table_counts().get(name, 0)
            print(f"  {name:<16}{before.get(name, 0):>8}{after:>8}{inserted:>8}")

        if failed:
            print(f"\n  [X] 有 {len(failed)} 张表导入失败: {failed}")
            return 1

        print("\n" + "=" * 64)
        print("  完成。下一步:")
        print("    python -m mysql_qa.main --selftest   跑里程碑 M1 验收自测")
        print("    python -m mysql_qa.main              交互式提问")
        print("=" * 64)
        print("\n  [!] 以上为种子数据，金额/时效/税率需替换为真实业务数据后再上线")
        return 0

    except Exception as e:
        print(f"\n  [X] 失败: {type(e).__name__}: {e}")
        logger.error(f"数据导入失败: {e}", exc_info=True)
        return 1
    finally:
        if client:
            client.close()


if __name__ == "__main__":
    sys.exit(main())
