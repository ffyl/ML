#!/usr/bin/env python3
"""Подсчёт параметров моделей без torch (и вывод таблицы).

Архитектура та же, что в вашем tiny_lm.py по выводу, который вы прислали:
  - токены: nn.Embedding(vocab, d), веса общие со входом и выходом (tied);
  - позиции: обучаемые, seq_len x d;
  - блок: RMSNorm -> q,k,v,o -> RMSNorm -> SwiGLU (gate, up, down), d_ff = 4*d, без bias;
  - итоговый RMSNorm.
Проверено: эти формулы дают ровно ваши числа (см. tests/test_lm_params.py).

Запуск (ваша конфигурация из tiny_lm.py):
  python3 lm_params.py --d-model 2048 --layers 16 --d-ff 8192 --vocab-size 8192 \
      --seq-len 128 --rank 64 --kron-rank 1
"""
import argparse
import math

KINDS = ("dense", "lowrank", "kron", "hybrid", "octonion", "octhybrid", "xorblock", "rsignblock")


def factor_pair(n):
    """n = p * q, p <= q, p как можно ближе к sqrt(n)."""
    p = math.isqrt(n)
    while p > 1 and n % p:
        p -= 1
    return p, n // p


def kron_params(d_in, d_out, k):
    p_in, q_in = factor_pair(d_in)
    p_out, q_out = factor_pair(d_out)
    return k * (p_out * p_in + q_out * q_in)


def linear_params(kind, d_in, d_out, rank, kron_rank):
    if kind == "dense":
        return d_in * d_out
    if kind == "lowrank":
        return rank * (d_in + d_out)
    if kind == "kron":
        return kron_params(d_in, d_out, kron_rank)
    if kind == "hybrid":
        return kron_params(d_in, d_out, kron_rank) + rank * (d_in + d_out)
    if kind in ("octonion", "octhybrid", "xorblock", "rsignblock"):
        if d_in % 8 or d_out % 8:
            raise ValueError("октонионному слою нужны размеры, кратные 8")
        oct_p = d_in * d_out // 8  # один октонион (8 чисел) на блок 8x8 вместо 64
        return oct_p + (rank * (d_in + d_out) if kind == "octhybrid" else 0)
    raise ValueError(kind)


def model_params(kind, d, layers, d_ff, vocab, seq, rank, kron_rank):
    """Возвращает (всего, без эмбеддингов, эмбеддинги)."""
    lin = lambda a, b: linear_params(kind, a, b, rank, kron_rank)  # noqa: E731
    per_layer = 4 * lin(d, d) + 2 * lin(d, d_ff) + lin(d_ff, d) + 2 * d  # + две нормы
    non_emb = layers * per_layer + d  # + итоговая норма
    emb = vocab * d + seq * d
    return emb + non_emb, non_emb, emb


def print_table(args, kinds):
    d_ff = args.d_ff or 4 * args.d_model
    print(f"d_model={args.d_model} layers={args.layers} d_ff={d_ff} vocab={args.vocab_size} "
          f"seq={args.seq_len} rank={args.rank} kron_rank={args.kron_rank}")
    print(f"{'Model':<10}{'Params':>14}{'NonEmb':>14}{'%NE':>7}{'NE MB(2B)':>11}")
    print("-" * 56)
    for kind in kinds:
        total, ne, _ = model_params(kind, args.d_model, args.layers, d_ff, args.vocab_size,
                                    args.seq_len, args.rank, args.kron_rank)
        print(f"{kind:<10}{total:>14,}{ne:>14,}{100 * ne / total:>6.1f}%{ne * 2 / 1048576:>11.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=0, help="0 = 4*d_model")
    p.add_argument("--vocab-size", type=int, default=50000)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--kron-rank", type=int, default=1)
    p.add_argument("--models", default=",".join(KINDS))
    a = p.parse_args()
    print_table(a, [k.strip() for k in a.models.split(",")])


if __name__ == "__main__":
    main()