#!/usr/bin/env python3
"""
Minimal tiny-LM benchmark on CUDA (bfloat16).
Compares Dense, LowRank, and CD-8 linear projections on the same dataset.
"""

import argparse
import time
from typing import Callable, Dict

import torch
import torch.nn.functional as F
from torch import nn

from matrix_bench import (
    CayleyDicksonBlockLinear,
    DenseLinear,
    HybridAlgebraLinear,
    LowRankLinear,
    OctonionBlockLinear,
    parse_kron_shape,
)


def replace_linears(
    module: nn.Module,
    factory: Callable[[int, int], nn.Module],
    skip_names: tuple[str, ...] = ("lm_head",),
) -> nn.Module:
    for name, child in list(module.named_children()):
        if name in skip_names:
            continue
        if isinstance(child, nn.Linear):
            setattr(module, name, factory(child.in_features, child.out_features))
        else:
            replace_linears(child, factory, skip_names=skip_names)
    return module


class TinyBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_mult: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = nn.RMSNorm(d_model)
        hidden = d_model * mlp_mult
        self.gate_proj = nn.Linear(d_model, hidden, bias=False)
        self.up_proj = nn.Linear(d_model, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.o_proj(attn)

        h2 = self.norm2(x)
        mlp_out = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + mlp_out


class TinyLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int, seq_len: int):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.layers = nn.ModuleList(
            [TinyBlock(d_model, n_heads) for _ in range(n_layers)]
        )
        self.norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        b, t = idx.shape
        pos = torch.arange(t, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.norm(x))


def make_data(n_seqs: int, seq_len: int, vocab_size: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    base = torch.randint(0, vocab_size, (n_seqs // 4, seq_len), generator=g)
    data = base.repeat(4, 1)[:n_seqs].clone()
    mask = torch.rand(n_seqs, seq_len, generator=g) < 0.1
    noise = torch.randint(0, vocab_size, (n_seqs, seq_len), generator=g)
    data[mask] = noise[mask]
    return data


def build_model(
    kind: str,
    vocab_size: int,
    d_model: int,
    n_layers: int,
    n_heads: int,
    seq_len: int,
    rank: int,
    kron_rank: int,
    cd_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> nn.Module:
    model = TinyLM(vocab_size, d_model, n_layers, n_heads, seq_len).to(device=device, dtype=dtype)
    if kind == "Dense":
        factory = lambda in_f, out_f: DenseLinear(out_f, in_f, dtype, device)
        replace_linears(model, factory)
    elif kind == "LowRank":
        factory = lambda in_f, out_f: LowRankLinear(
            out_f, in_f, min(rank, in_f, out_f), dtype, device
        )
        replace_linears(model, factory)
    elif kind == "CD-8":
        factory = lambda in_f, out_f: CayleyDicksonBlockLinear(
            out_f, in_f, cd_dim, dtype, device
        )
        replace_linears(model, factory)
    elif kind == "Octonion":
        factory = lambda in_f, out_f: OctonionBlockLinear(out_f, in_f, dtype, device)
        replace_linears(model, factory)
    elif kind == "Kron":
        factory = lambda in_f, out_f: HybridAlgebraLinear(
            out_f, in_f, rank, cd_dim, parse_kron_shape(None, out_f, in_f),
            dtype, device, use_cd=False, use_kronecker=True, use_lowrank=False,
            kron_rank=kron_rank,
        )
        replace_linears(model, factory)
    elif kind == "Kron+LowRank":
        factory = lambda in_f, out_f: HybridAlgebraLinear(
            out_f, in_f, min(rank, in_f, out_f), cd_dim, parse_kron_shape(None, out_f, in_f),
            dtype, device, use_cd=False, use_kronecker=True, use_lowrank=True,
            kron_rank=kron_rank,
        )
        replace_linears(model, factory)
    elif kind == "Kron+Oct":
        factory = lambda in_f, out_f: HybridAlgebraLinear(
            out_f,
            in_f,
            rank,
            8,  # cd_dim=8 (октонионная ветка)
            parse_kron_shape(None, out_f, in_f),
            dtype,
            device,
            use_cd=True,
            use_kronecker=True,
            use_lowrank=False,
            kron_rank=kron_rank,
        )
        replace_linears(model, factory)
    else:
        raise ValueError(f"Unknown kind: {kind}")
    return model


@torch.no_grad()
def eval_val_loss(model: nn.Module, val_data: torch.Tensor, batch: int, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    steps = 0
    for i in range(0, val_data.shape[0] - 1, batch):
        chunk = val_data[i : i + batch]
        if chunk.shape[0] < 2:
            continue
        x = chunk[:, :-1].to(device)
        y = chunk[:, 1:].to(device)
        logits = model(x).float()
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        total_loss += loss.item()
        steps += 1
    return total_loss / max(steps, 1)


def run_variant(
    kind: str,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    args: argparse.Namespace,
    dtype: torch.dtype,
    device: torch.device,
) -> Dict[str, float]:
    torch.manual_seed(args.seed)
    model = build_model(
        kind=kind,
        vocab_size=args.vocab,
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
        seq_len=args.seq_len,
        rank=args.rank,
        kron_rank=args.kron_rank,
        cd_dim=args.cd_dim,
        dtype=dtype,
        device=device,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    model.train()
    for s in range(args.warmup):
        idx = (s * args.batch) % (train_data.shape[0] - args.batch)
        chunk = train_data[idx : idx + args.batch]
        x, y = chunk[:, :-1].to(device), chunk[:, 1:].to(device)
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, args.vocab), y.reshape(-1))
        loss.backward()
        opt.step()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    last_loss = float("nan")
    for s in range(args.steps):
        idx = (s * args.batch) % (train_data.shape[0] - args.batch)
        chunk = train_data[idx : idx + args.batch]
        x, y = chunk[:, :-1].to(device), chunk[:, 1:].to(device)
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, args.vocab), y.reshape(-1))
        loss.backward()
        opt.step()
        last_loss = loss.item()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    else:
        peak_mb = float("nan")

    elapsed = time.perf_counter() - t0
    step_ms = (elapsed * 1000.0) / args.steps
    tokens = args.steps * args.batch * (args.seq_len - 1)
    tok_s = tokens / max(elapsed, 1e-9)
    val_loss = eval_val_loss(model, val_data, args.batch, device)
    params = sum(p.numel() for p in model.parameters())
    emb_params = (
        model.tok_emb.weight.numel()
        + model.pos_emb.weight.numel()
        + model.lm_head.weight.numel()
    )
    non_emb = params - emb_params
    non_emb_pct = 100.0 * non_emb / max(params, 1)
    non_emb_mb = non_emb * 2 / (1024 ** 2)

    if kind == "Kron":
        print(f"[debug {kind} kron_rank={args.kron_rank}] replaced / non-emb modules:")
        total_dbg = 0
        for name, mod in model.named_modules():
            if not name:
                continue
            if name.startswith(("tok_emb", "pos_emb", "lm_head")):
                continue
            own_params = sum(p.numel() for p in mod.parameters(recurse=False))
            own_bufs = sum(b.numel() for b in mod.buffers(recurse=False))
            if own_params or own_bufs or isinstance(mod, (nn.Linear, HybridAlgebraLinear)):
                total_dbg += own_params
                print(
                    f"  {name:<42} {type(mod).__name__:<20} "
                    f"params={own_params:>8,d} bufs={own_bufs:>8,d}"
                )
        print(f"  sum(own_params)={total_dbg:,d}")

    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "params": params,
        "train_loss": last_loss,
        "val_loss": val_loss,
        "step_ms": step_ms,
        "tok_s": tok_s,
        "peak_mb": peak_mb,
        "emb_params": emb_params,
        "non_emb": non_emb,
        "non_emb_pct": non_emb_pct,
        "non_emb_mb": non_emb_mb,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--vocab", type=int, default=4096)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--kron-rank", type=int, default=1)
    p.add_argument("--cd-dim", type=int, default=8)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--models", type=str, default="Dense,LowRank,CD-8")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    train_data = make_data(args.batch * (args.steps + 16), args.seq_len, args.vocab, args.seed)
    val_data = make_data(args.batch * 8, args.seq_len, args.vocab, args.seed + 999)

    print(
        f"Device: {device}; dtype: {dtype}; d_model={args.d_model}, "
        f"layers={args.layers}, seq={args.seq_len}, kron_rank={args.kron_rank}"
    )
    print(
        f"{'Model':<12} {'Params':>11} {'NonEmb':>11} {'%NE':>6} {'NE MB':>7} "
        f"{'val loss':>9} {'tok/s':>9} {'peak MB':>8}"
    )
    print("-" * 86)

    for kind in [m.strip() for m in args.models.split(",") if m.strip()]:
        r = run_variant(kind, train_data, val_data, args, dtype, device)
        print(
            f"{kind:<12} {int(r['params']):>11,d} {int(r['non_emb']):>11,d} "
            f"{r['non_emb_pct']:>5.1f}% {r['non_emb_mb']:>7.2f} "
            f"{r['val_loss']:>9.4f} {r['tok_s']:>9.0f} {r['peak_mb']:>8.1f}"
        )


if __name__ == "__main__":
    main()