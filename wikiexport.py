#!/usr/bin/env python3
"""Выгрузка части Википедии с Hugging Face в обычные текстовые файлы.

Установка:  pip install datasets
Примеры:
  python3 wiki_export.py en 2000
  python3 wiki_export.py ru 2000
  python3 wiki_export.py en 300 --keywords bgp,vxlan,routing,ethernet

Создаёт wiki_<язык>_train.txt и wiki_<язык>_test.txt.
Статьи в тестовый файл попадают случайно и в обучение не входят.
Данные читаются потоком, весь дамп на диск не скачивается.

Внимание: с --keywords скрипт просматривает статьи подряд, пока не наберёт
нужное количество совпадений. Если слов в Википедии мало, он может прочитать
очень много и работать долго. Для этого случая ставьте небольшое число статей.
"""
import argparse
import random

from datasets import load_dataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("lang", help="код языка: en, ru, de ...")
    p.add_argument("count", type=int, help="сколько статей взять")
    p.add_argument("--snapshot", default="20231101", help="дата снимка дампа")
    p.add_argument("--keywords", default="", help="слова через запятую; пусто = без фильтра")
    p.add_argument("--min-chars", type=int, default=500, help="короткие статьи пропускаются")
    p.add_argument("--test-share", type=float, default=0.1, help="доля статей для проверки")
    a = p.parse_args()

    keys = [k.strip().lower() for k in a.keywords.split(",") if k.strip()]

    ds = load_dataset(
        "wikimedia/wikipedia", f"{a.snapshot}.{a.lang}", split="train", streaming=True
    )
    ds = ds.shuffle(seed=42, buffer_size=10_000)

    rng = random.Random(42)
    taken = 0
    with open(f"wiki_{a.lang}_train.txt", "w", encoding="utf-8") as train, open(
        f"wiki_{a.lang}_test.txt", "w", encoding="utf-8"
    ) as test:
        for row in ds:
            text = row["text"]
            if len(text) < a.min_chars:
                continue
            if keys and not any(k in text.lower() for k in keys):
                continue
            out = test if rng.random() < a.test_share else train
            out.write(" ".join(text.split()) + "\n")
            taken += 1
            if taken >= a.count:
                break

    print(f"Взято статей: {taken}")


if __name__ == "__main__":
    main()