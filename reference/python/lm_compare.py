#!/usr/bin/env python3
"""Сравнение вариантов линейных слоёв маленького GPT на реальном тексте.

Варианты (все линейные слои q,k,v,o и gate,up,down заменяются целиком):
  dense    W                      обычный слой
  lowrank  W = B A                A: r x d_in, B: d_out x r
  kron     W = sum_m U_m (x) V_m  y = sum_m U_m X V_m^T, X = x.reshape(p_in, q_in)
  hybrid   W = sum_m U_m (x) V_m + B A
  octonion каждый блок 8x8 это умножение на октонион (8 весов вместо 64)
  octhybrid octonion + B A
  xorblock  контроль: тот же узор весов, что у октониона, но без знаков (свёртка по XOR)
  rsignblock контроль: тот же узор со случайными фиксированными знаками

Данные: те же файлы, что и раньше (wiki_en_train.txt / wiki_en_test.txt), словарь
по частоте, слова вне словаря = <unk>. Метрики считаются по позициям, где
правильный ответ НЕ <unk> (иначе точность завышается), и отдельно по всем.

Быстрая проверка, что всё запускается (около минуты):
  python3 lm_compare.py --train wiki_en_train.txt --test wiki_en_test.txt --smoke
Основной запуск (по умолчанию 10 млн токенов на каждую модель):
  python3 lm_compare.py --train wiki_en_train.txt --test wiki_en_test.txt
"""
import argparse
import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lm_data import eval_windows, load_data, sample_batch
from lm_octonion import EINSUM, octonion_structure, xor_structure
from lm_params import factor_pair, model_params


# ---------------------------------------------------------------------------
# Слои
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return out.type_as(x) * self.weight


class DenseLinear(nn.Module):
    def __init__(self, d_in, d_out, std_scale=1.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(d_out, d_in) * (std_scale / math.sqrt(d_in)))

    def forward(self, x):
        return F.linear(x, self.weight)

    def dense_weight(self):
        return self.weight


class LowRankLinear(nn.Module):
    """y = B (A x); W = B A никогда не строится."""

    def __init__(self, d_in, d_out, rank, std_scale=1.0):
        super().__init__()
        # Дисперсия элементов BA = rank * (1/rank) * (1/d_in) = 1/d_in, как у dense.
        self.A = nn.Parameter(torch.randn(rank, d_in) / math.sqrt(d_in))
        self.B = nn.Parameter(torch.randn(d_out, rank) * (std_scale / math.sqrt(rank)))

    def forward(self, x):
        return F.linear(F.linear(x, self.A), self.B)

    def dense_weight(self):
        return self.B @ self.A


class KronLinear(nn.Module):
    """W = sum_m U_m (x) V_m, вычисляется как Y = sum_m U_m X V_m^T.

    Вход x (..., d_in) разворачивается построчно в X (p_in, q_in), как np.kron/row-major,
    поэтому результат совпадает с умножением на np.kron(U, V) (проверено в тестах).
    """

    def __init__(self, d_in, d_out, kron_rank, std_scale=1.0):
        super().__init__()
        self.p_in, self.q_in = factor_pair(d_in)
        self.p_out, self.q_out = factor_pair(d_out)
        self.k = kron_rank
        # Дисперсия элементов W = k * (1/(p_in*k)) * (1/q_in) = 1/d_in.
        self.U = nn.Parameter(
            torch.randn(kron_rank, self.p_out, self.p_in) * (std_scale / math.sqrt(self.p_in * kron_rank))
        )
        self.V = nn.Parameter(torch.randn(kron_rank, self.q_out, self.q_in) / math.sqrt(self.q_in))

    def forward(self, x):
        lead = x.shape[:-1]
        X = x.reshape(-1, self.p_in, self.q_in)  # (N, p_in, q_in)
        Y = None
        for m in range(self.k):
            Z = torch.matmul(X, self.V[m].transpose(0, 1))  # X V^T      -> (N, p_in, q_out)
            T = torch.matmul(self.U[m], Z)  # U (X V^T)  -> (N, p_out, q_out)
            Y = T if Y is None else Y + T
        return Y.reshape(*lead, self.p_out * self.q_out)

    def dense_weight(self):
        return sum(torch.kron(self.U[m], self.V[m]) for m in range(self.k))


class OctonionLinear(nn.Module):
    """Блоки 8x8 вида sum_a w_a P_a (P_a знаковые перестановки), собираются в плотную
    матрицу на каждом шаге: параметров в 8 раз меньше, а число операций как у dense."""

    def __init__(self, d_in, d_out, std_scale=1.0, structure="octonion"):
        super().__init__()
        if d_in % 8 or d_out % 8:
            raise ValueError("октонионному слою нужны размеры, кратные 8")
        table = {"octonion": octonion_structure,
                 "xor": lambda: xor_structure("none"),
                 "rsign": lambda: xor_structure("random")}[structure]()
        self.m, self.n = d_out // 8, d_in // 8
        # Каждый элемент W равен +-одной компоненте w, поэтому std = 1/sqrt(d_in), как у dense.
        self.w = nn.Parameter(torch.randn(8, self.m, self.n) * (std_scale / math.sqrt(d_in)))
        self.register_buffer("C", torch.from_numpy(table).float(), persistent=False)

    def full_weight(self):
        return torch.einsum(EINSUM, self.C, self.w).reshape(self.m * 8, self.n * 8)

    def forward(self, x):
        return F.linear(x, self.full_weight())

    def dense_weight(self):
        return self.full_weight()


class HybridLinear(nn.Module):
    """y = y_first(x) + B (A x), где first это Kron или октонионная ветка. Каждая ветка
    стартует с std/sqrt(2), чтобы сумма сохраняла ту же дисперсию, что у dense."""

    def __init__(self, d_in, d_out, rank, kron_rank, std_scale=1.0, first="kron"):
        super().__init__()
        s = std_scale / math.sqrt(2.0)
        if first == "kron":
            self.kron = KronLinear(d_in, d_out, kron_rank, s)
        else:
            self.kron = OctonionLinear(d_in, d_out, s)
        self.lr = LowRankLinear(d_in, d_out, rank, s)

    def forward(self, x):
        return self.kron(x) + self.lr(x)

    def dense_weight(self):
        return self.kron.dense_weight() + self.lr.dense_weight()


def make_linear(kind, d_in, d_out, cfg, residual=False):
    # Выходные проекции остаточных веток стартуют меньше (как в GPT-2).
    scale = (2.0 * cfg["layers"]) ** -0.5 if residual else 1.0
    if kind == "dense":
        return DenseLinear(d_in, d_out, scale)
    if kind == "lowrank":
        return LowRankLinear(d_in, d_out, cfg["rank"], scale)
    if kind == "kron":
        return KronLinear(d_in, d_out, cfg["kron_rank"], scale)
    if kind == "hybrid":
        return HybridLinear(d_in, d_out, cfg["rank"], cfg["kron_rank"], scale)
    if kind == "octonion":
        return OctonionLinear(d_in, d_out, scale)
    if kind == "xorblock":
        return OctonionLinear(d_in, d_out, scale, structure="xor")
    if kind == "rsignblock":
        return OctonionLinear(d_in, d_out, scale, structure="rsign")
    if kind == "octhybrid":
        return HybridLinear(d_in, d_out, cfg["rank"], cfg["kron_rank"], scale, first="octonion")
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# Модель
# ---------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, kind, cfg):
        super().__init__()
        d, dff = cfg["d_model"], cfg["d_ff"]
        self.heads = cfg["heads"]
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.q_proj = make_linear(kind, d, d, cfg)
        self.k_proj = make_linear(kind, d, d, cfg)
        self.v_proj = make_linear(kind, d, d, cfg)
        self.o_proj = make_linear(kind, d, d, cfg, residual=True)
        self.gate_proj = make_linear(kind, d, dff, cfg)
        self.up_proj = make_linear(kind, d, dff, cfg)
        self.down_proj = make_linear(kind, dff, d, cfg, residual=True)

    def forward(self, x):
        B, T, D = x.shape
        h = self.n1(x)
        split = lambda t: t.reshape(B, T, self.heads, D // self.heads).transpose(1, 2)  # noqa: E731
        q, k, v = split(self.q_proj(h)), split(self.k_proj(h)), split(self.v_proj(h))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(a.transpose(1, 2).reshape(B, T, D))
        h = self.n2(x)
        return x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))


class GPT(nn.Module):
    def __init__(self, kind, cfg):
        super().__init__()
        d = cfg["d_model"]
        self.tok = nn.Embedding(cfg["vocab"], d)
        self.pos = nn.Embedding(cfg["seq_len"], d)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(kind, cfg) for _ in range(cfg["layers"]))
        self.norm = RMSNorm(d)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        return F.linear(self.norm(x), self.tok.weight)  # общие веса входа и выхода


# ---------------------------------------------------------------------------
# Обучение и проверка
# ---------------------------------------------------------------------------
LINEAR_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class MaterializedLinear(nn.Module):
    """Обычный плотный слой: именно такой собирается при загрузке из сжатого файла."""

    def __init__(self, weight):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, x):
        return F.linear(x, self.weight)


def materialize(model):
    """Копия модели, где каждый структурный слой заменён плотной матрицей (результат тот же)."""
    import copy

    dense = copy.deepcopy(model)
    for blk in dense.blocks:
        for name in LINEAR_NAMES:
            w = getattr(blk, name).dense_weight().detach().clone()
            setattr(blk, name, MaterializedLinear(w))
    return dense


@torch.no_grad()
def time_forward(model, x, device, dtype, iters=20, warm=5):
    model.eval()
    for _ in range(warm):
        with autocast_ctx(device, dtype):
            model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        with autocast_ctx(device, dtype):
            model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1000.0


@torch.no_grad()
def infer_report(model, a, device, dtype, vocab_n, test):
    """Хранение в структуре, вычисление плотным: совпадают ли ответы, и что со скоростью и размером."""
    model.eval()
    dense = materialize(model).eval()
    xs, _ = eval_windows(test, a.seq_len)
    x = torch.from_numpy(xs[:4].astype(np.int64)).to(device)
    l1, l2 = model(x).float(), dense(x).float()  # в fp32, без autocast
    diff = float((l1 - l2).abs().max() / l1.abs().max().clamp_min(1e-12))
    rows = []
    for b in (1, 8, 32):
        xb = torch.randint(1, vocab_n, (b, a.seq_len), device=device)
        t_s, t_d = time_forward(model, xb, device, dtype), time_forward(dense, xb, device, dtype)
        rows.append({"batch": b, "structured_ms": t_s, "dense_ms": t_d})
    stored = sum(p.numel() for p in model.parameters()) * 2 / 1048576
    expanded = sum(p.numel() for p in dense.parameters()) * 2 / 1048576
    return {"logit_rel_diff": diff, "file_mb_structured": stored, "mb_dense_in_memory": expanded, "timing": rows}


def lr_at(step, total, a):
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    prog = (step - a.warmup) / max(1, total - a.warmup)
    return a.lr * (a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * prog)))


def make_optimizer(model, a, device):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim < 2 or name.startswith(("tok", "pos")) else decay).append(p)
    groups = [
        {"params": decay, "weight_decay": a.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    try:
        return torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.95), fused=(device.type == "cuda"))
    except (RuntimeError, TypeError):
        return torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.95))


def autocast_ctx(device, dtype):
    if dtype == torch.float32:
        return torch.autocast(device_type=device.type, enabled=False)
    return torch.autocast(device_type=device.type, dtype=dtype)


@torch.no_grad()
def evaluate(model, data, a, device, dtype, vocab):
    model.eval()
    xs, ys = eval_windows(data, a.seq_len)
    if a.max_eval_windows:
        xs, ys = xs[: a.max_eval_windows], ys[: a.max_eval_windows]
    s = dict(n=0, n_known=0, loss_all=0.0, loss_known=0.0, top1_all=0, top1_known=0, top5_known=0)
    for i in range(0, len(xs), a.eval_batch):
        x = torch.from_numpy(xs[i : i + a.eval_batch].astype(np.int64)).to(device)
        y = torch.from_numpy(ys[i : i + a.eval_batch].astype(np.int64)).to(device)
        with autocast_ctx(device, dtype):
            logits = model(x)
        logits = logits.float()
        loss = F.cross_entropy(logits.view(-1, vocab), y.view(-1), reduction="none")
        top5 = logits.topk(5, dim=-1).indices
        hit = (top5 == y.unsqueeze(-1)).view(-1, 5)
        known = (y != 0).view(-1)
        s["n"] += y.numel()
        s["n_known"] += int(known.sum())
        s["loss_all"] += float(loss.sum())
        s["loss_known"] += float(loss[known].sum())
        s["top1_all"] += int(hit[:, 0].sum())
        s["top1_known"] += int(hit[:, 0][known].sum())
        s["top5_known"] += int(hit.any(dim=1)[known].sum())
    model.train()
    nk = max(1, s["n_known"])
    return {
        "positions": s["n"],
        "unk_target_share": 1 - s["n_known"] / max(1, s["n"]),
        "val_loss": s["loss_known"] / nk,
        "ppl": math.exp(min(30.0, s["loss_known"] / nk)),
        "top1": 100.0 * s["top1_known"] / nk,
        "top5": 100.0 * s["top5_known"] / nk,
        "val_loss_with_unk": s["loss_all"] / max(1, s["n"]),
        "top1_with_unk": 100.0 * s["top1_all"] / max(1, s["n"]),
    }


def train_one(kind, a, cfg, train, test, vocab_n, device, dtype):
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)  # одинаковый порядок данных у всех вариантов
    model = GPT(kind, cfg).to(device)
    total_p = sum(p.numel() for p in model.parameters())
    emb_p = model.tok.weight.numel() + model.pos.weight.numel()
    expect = model_params(kind, cfg["d_model"], cfg["layers"], cfg["d_ff"], cfg["vocab"],
                          cfg["seq_len"], cfg["rank"], cfg["kron_rank"])[0]
    if total_p != expect:
        raise RuntimeError(f"число параметров {total_p:,} не совпало с расчётом {expect:,}")
    ne_p = total_p - emb_p

    opt = make_optimizer(model, a, device)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=(dtype == torch.float16))

    steps = max(1, a.train_tokens // (a.batch * a.seq_len))
    print(f"\n=== {kind}: параметров {total_p:,} (без эмбеддингов {ne_p:,}), шагов {steps}, "
          f"токенов на шаг {a.batch * a.seq_len} ===")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    run_loss = torch.zeros((), device=device)
    t0 = time.time()
    t_meas = None
    for step in range(steps):
        lr = lr_at(step, steps, a)
        for g in opt.param_groups:
            g["lr"] = lr
        xb, yb = sample_batch(train, rng, a.batch, a.seq_len)
        x = torch.from_numpy(xb).to(device, non_blocking=True)
        y = torch.from_numpy(yb).to(device, non_blocking=True)
        with autocast_ctx(device, dtype):
            logits = model(x)
        loss = F.cross_entropy(logits.float().view(-1, vocab_n), y.view(-1))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        scaler.step(opt)
        scaler.update()
        run_loss += loss.detach()  # без .item() на каждом шаге: не заставляем CPU ждать GPU

        if step == 9:  # скорость меряем после прогрева
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_meas = time.time()
        if (step + 1) % a.log_every == 0 or step + 1 == steps:
            n = a.log_every if (step + 1) % a.log_every == 0 else (step + 1) % a.log_every
            cur = float(run_loss) / n
            run_loss.zero_()
            if not math.isfinite(cur):
                print("  потери стали NaN/inf: обучение разошлось, уменьшите --lr")
                return {"model": kind, "diverged": True, "params": total_p, "non_emb": ne_p}
            el = time.time() - t0
            eta = el / (step + 1) * (steps - step - 1)
            print(f"  step {step + 1}/{steps} loss {cur:.4f} lr {lr:.2e} "
                  f"{(step + 1) * a.batch * a.seq_len / max(el, 1e-9):,.0f} tok/s eta {eta / 60:.1f} мин")

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_end = time.time()
    tok_s = ((steps - 10) * a.batch * a.seq_len / (t_end - t_meas)) if t_meas and steps > 10 else 0.0
    peak_mb = torch.cuda.max_memory_allocated() / 1048576 if device.type == "cuda" else 0.0

    res = evaluate(model, test, a, device, dtype, vocab_n)
    res.update(model=kind, params=total_p, non_emb=ne_p, ne_mb_fp16=ne_p * 2 / 1048576,
               file_mb=total_p * 2 / 1048576,
               tok_s=tok_s, peak_mb=peak_mb, train_min=(t_end - t0) / 60, steps=steps)
    print(f"  тест: loss {res['val_loss']:.4f}  ppl {res['ppl']:.1f}  top-1 {res['top1']:.2f}%  "
          f"top-5 {res['top5']:.2f}%")
    if a.bench_infer:
        rep = infer_report(model, a, device, dtype, vocab_n, test)
        res['infer'] = rep
        print(f"  развёрнутая плотная модель: расхождение логитов {rep['logit_rel_diff']:.1e}; "
              f"файл в структуре {rep['file_mb_structured']:.1f} МБ, в памяти после разворота {rep['mb_dense_in_memory']:.1f} МБ")
        for r in rep['timing']:
            print(f"    batch {r['batch']:>2} x {a.seq_len}: структура {r['structured_ms']:.2f} мс | плотная {r['dense_ms']:.2f} мс")
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--models", default="dense,lowrank,kron,hybrid,octonion,octhybrid")
    p.add_argument("--vocab-size", type=int, default=50000)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=0, help="0 = 4*d_model")
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--kron-rank", type=int, default=1)
    p.add_argument("--train-tokens", type=int, default=10_000_000, help="токенов обучения на каждую модель")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr-frac", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-batch", type=int, default=16)
    p.add_argument("--max-eval-windows", type=int, default=0, help="0 = весь тест")
    p.add_argument("--results", default="results.jsonl")
    p.add_argument("--cache-dir", default=".lm_cache")
    p.add_argument("--bench-infer", action="store_true",
                   help="после обучения развернуть в плотную модель и сравнить скорость и размер")
    p.add_argument("--smoke", action="store_true", help="крошечная конфигурация для проверки запуска")
    a = p.parse_args()

    if a.smoke:
        a.d_model, a.layers, a.heads, a.seq_len = 64, 2, 4, 32
        a.vocab_size, a.train_tokens, a.batch = 2000, 200_000, 16
        a.warmup, a.log_every, a.rank, a.max_eval_windows = 10, 20, 8, 200
    if a.d_model % a.heads:
        sys.exit("d_model должен делиться на heads")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.dtype == "auto":
        if device.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
    else:
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[a.dtype]
    print(f"Device: {device}; dtype: {dtype}")
    if device.type == "cpu":
        print("ВНИМАНИЕ: GPU не найден, обучение на CPU будет очень медленным.")

    print("Загрузка данных (при первом запуске строится словарь и кэш)...")
    t = time.time()
    train, test, vocab = load_data(a.train, a.test, a.vocab_size, a.cache_dir)
    print(f"Обучающих токенов: {len(train):,}; тестовых: {len(test):,}; словарь: {len(vocab):,}; "
          f"<unk> в тесте: {100 * float((test == 0).mean()):.2f}%  ({time.time() - t:.0f} с)")

    cfg = dict(d_model=a.d_model, layers=a.layers, heads=a.heads, seq_len=a.seq_len,
               d_ff=a.d_ff or 4 * a.d_model, vocab=len(vocab), rank=a.rank, kron_rank=a.kron_rank)

    results = []
    for kind in [k.strip() for k in a.models.split(",")]:
        r = train_one(kind, a, cfg, train, test, len(vocab), device, dtype)
        results.append(r)
        with open(a.results, "a", encoding="utf-8") as f:
            f.write(json.dumps({**r, "config": cfg, "train_tokens": a.train_tokens, "lr": a.lr}) + "\n")

    print("\n" + "=" * 121)
    print(f"{'Model':<9}{'Params':>12}{'NonEmb':>12}{'NE MB(fp16)':>13}{'file MB':>9}{'loss':>8}{'ppl':>9}"
          f"{'top-1 %':>9}{'top-5 %':>9}{'tok/s':>9}{'peak MB':>9}{'мин':>7}")
    print("-" * 121)
    for r in results:
        if r.get("diverged"):
            print(f"{r['model']:<9}{r['params']:>12,}{r['non_emb']:>12,}   разошлось")
            continue
        print(f"{r['model']:<9}{r['params']:>12,}{r['non_emb']:>12,}{r['ne_mb_fp16']:>13.1f}{r['file_mb']:>9.1f}"
              f"{r['val_loss']:>8.3f}{r['ppl']:>9.1f}{r['top1']:>9.2f}{r['top5']:>9.2f}"
              f"{r['tok_s']:>9,.0f}{r['peak_mb']:>9.0f}{r['train_min']:>7.1f}")
    print("Метрики по позициям, где правильный ответ не <unk>; результаты также в", a.results)


if __name__ == "__main__":
    main()