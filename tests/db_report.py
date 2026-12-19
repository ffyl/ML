#!/usr/bin/env python3
"""Из чего состоит размер базы и как распределены счётчики.

Запуск в папке с базой:  python3 db_report.py [путь_к_базе]
Только чтение, базу не меняет.
"""
import sqlite3
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "dynamic_memory_v09.db"
c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)

print("=== Размер по таблицам и индексам (МБ) ===")
try:
    rows = c.execute(
        "SELECT name, SUM(pgsize)/1048576.0 FROM dbstat GROUP BY name ORDER BY 2 DESC LIMIT 12"
    ).fetchall()
    for name, mb in rows:
        print(f"{mb:9.1f}  {name}")
except sqlite3.Error as e:
    print("dbstat в этой сборке SQLite недоступен:", e)

co = """FROM memory_links WHERE relation_id =
        (SELECT id FROM memory_items WHERE item_type='RELATION' AND canonical_key='CO_OCCURS')"""
bucket = """CASE WHEN hits=1 THEN '1' WHEN hits=2 THEN '2' WHEN hits<=4 THEN '3-4'
            WHEN hits<=9 THEN '5-9' ELSE '10+' END"""


def histogram(title, sql):
    rows = c.execute(sql).fetchall()
    total = sum(n for _, n in rows) or 1
    print(f"\n=== {title} ===")
    for b, n in sorted(rows, key=lambda r: ["1", "2", "3-4", "5-9", "10+"].index(r[0])):
        print(f"hits {b:>4}: {n:>10}  ({100 * n / total:5.1f}%)")
    print(f"всего:     {total:>10}")


histogram("Ассоциации (CO_OCCURS) по числу повторов",
          f"SELECT {bucket} b, COUNT(*) {co} GROUP BY b")
histogram("N-граммы по числу повторов",
          f"SELECT {bucket} b, COUNT(*) FROM lang_ngrams GROUP BY b")

print("\n=== Строки ===")
for label, sql in [
    ("токены", "SELECT COUNT(*) FROM memory_items WHERE item_type='TOKEN'"),
    ("предложения", "SELECT COUNT(*) FROM memory_items WHERE item_type='STRUCTURE'"),
    ("members (слов в предложениях)", "SELECT COUNT(*) FROM memory_members"),
    ("ассоциации", f"SELECT COUNT(*) {co}"),
    ("n-граммы", "SELECT COUNT(*) FROM lang_ngrams"),
]:
    print(f"{label:32} {c.execute(sql).fetchone()[0]:>10}")