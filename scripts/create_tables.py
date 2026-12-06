#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
建库建表脚本 —— 跨境电商智能问答系统

用途: 一键创建数据库和全部业务表（幂等，可重复执行）。

用法:
    # 1. 先启动 MySQL（docker compose up -d mysql）
    # 2. 运行本脚本
    python scripts/create_tables.py

    # 指定要检查的表是否都有数据
    python scripts/create_tables.py --counts
"""

import argparse
import os
import socket
import sys

# 把项目根目录加入 sys.path，保证可以从任何目录运行本脚本
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


def _port_open(host, port, timeout=3) -> bool:
    """先探端口，给不出"服务没起"这种明确提示，而不是抛一堆连接栈"""
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except (socket.timeout, ConnectionRefusedError, OSError):
        return False


def main():
    ap = argparse.ArgumentParser(description="建库建表")
    ap.add_argument("--counts", action="store_true", help="额外打印各表行数")
    args = ap.parse_args()

    from base.config import config
    from base.logger import logger
    from mysql_qa import MySQLClient

    print("=" * 64)
    print("  建库建表 — 跨境电商智能问答系统")
    print("=" * 64)
    print(f"  目标: {config.MYSQL_USER}@{config.MYSQL_HOST}:{config.MYSQL_PORT}"
          f"/{config.MYSQL_DATABASE}")

    # ── 前置检查: 端口没通就给出明确指引，而不是让 pymysql 抛栈 ──
    if not _port_open(config.MYSQL_HOST, config.MYSQL_PORT):
        print(f"\n  [X] MySQL 未监听 {config.MYSQL_HOST}:{config.MYSQL_PORT}")
        print("      请先启动服务:")
        print("        docker compose up -d mysql")
        print("      然后等它就绪:  docker compose ps   (看到 cb-mysql 是 healthy)")
        return 1

    client = None
    try:
        # MySQLClient.__init__ 会自动完成: 建库 → 建连接池 → 建表
        client = MySQLClient()

        print("\n" + "-" * 64)
        print("  建表结果")
        print("-" * 64)

        tables = client.list_tables()
        expected = set(client.TABLE_DDL.keys())
        missing = expected - set(tables)

        for name in client.TABLE_DDL:
            mark = "[OK]" if name in tables else "[X] "
            print(f"  {mark} {name}")

        if missing:
            print(f"\n  [X] 缺失表: {missing}")
            return 1

        if args.counts:
            print("\n" + "-" * 64)
            print("  各表行数")
            print("-" * 64)
            for name, cnt in client.table_counts().items():
                print(f"  {name:16s} {cnt:>6d} 行")

        print("\n" + "=" * 64)
        print(f"  完成: 数据库 {config.MYSQL_DATABASE} 共 {len(expected)} 张表就绪")
        print("=" * 64)
        return 0

    except Exception as e:
        print(f"\n  [X] 失败: {type(e).__name__}: {e}")
        logger.error(f"建库建表失败: {e}", exc_info=True)
        return 1
    finally:
        if client:
            client.close()


if __name__ == '__main__':
    sys.exit(main())
