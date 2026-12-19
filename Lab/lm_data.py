"""Данные для lm_compare.py: словарь по частоте, кодирование в uint16, кэш на диске.

Токенизация: нижний регистр, слова (\\w+) и отдельные знаки препинания.
Слова вне словаря заменяются на <unk> (id 0). Работает построчно: корпус
не загружается в списки Python целиком (это и давало скачки оперативной памяти).
"""
import os
import re
from collections import Counter

import numpy as np

TOKEN_RE = re.compile(r"\w+|[^\w\s]")
UNK = 0


def tokenize_line(line):
    return TOKEN_RE.findall(line.lower())


def build_vocab(path, vocab_size):
    counts = Counter()
    with open(path, encoding="utf-8") as f:
        for line in f:
            counts.update(tokenize_line(line))
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[: vocab_size - 1]
    return ["<unk>"] + [w for w, _ in ranked]


def encode_file(path, w2i):
    chunks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            toks = tokenize_line(line)
            if toks:
                chunks.append(
                    np.fromiter((w2i.get(t, UNK) for t in toks), dtype=np.uint16, count=len(toks))
                )
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.uint16)


def load_data(train_path, test_path, vocab_size, cache_dir=".lm_cache"):
    """Возвращает (train_ids, test_ids, vocab). Результат кэшируется."""
    if vocab_size > 65535:
        raise ValueError("vocab_size должен помещаться в uint16 (<= 65535)")
    os.makedirs(cache_dir, exist_ok=True)
    sig = "_".join(
        f"{os.path.basename(p)}-{os.stat(p).st_size}-{int(os.stat(p).st_mtime)}"
        for p in (train_path, test_path)
    )
    base = os.path.join(cache_dir, f"v{vocab_size}_{sig}")
    if os.path.exists(base + ".npz") and os.path.exists(base + ".vocab"):
        z = np.load(base + ".npz")
        with open(base + ".vocab", encoding="utf-8") as f:
            vocab = f.read().split("\n")
        return z["train"], z["test"], vocab

    vocab = build_vocab(train_path, vocab_size)
    w2i = {w: i for i, w in enumerate(vocab)}
    train = encode_file(train_path, w2i)
    test = encode_file(test_path, w2i)
    np.savez(base + ".npz", train=train, test=test)
    with open(base + ".vocab", "w", encoding="utf-8") as f:
        f.write("\n".join(vocab))
    return train, test, vocab


def sample_batch(data, rng, batch, seq_len):
    """Случайные окна из обучающего потока: x = токены, y = они же со сдвигом на 1."""
    ix = rng.integers(0, len(data) - seq_len - 1, size=batch)
    x = np.stack([data[i : i + seq_len] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1 : i + seq_len + 1] for i in ix]).astype(np.int64)
    return x, y


def eval_windows(data, seq_len):
    """Непересекающиеся окна всего тестового потока: (n, seq_len) для x и y."""
    n = (len(data) - 1) // seq_len
    x = data[: n * seq_len].reshape(n, seq_len)
    y = data[1 : n * seq_len + 1].reshape(n, seq_len)
    return x, y
