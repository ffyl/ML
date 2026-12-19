#!/usr/bin/env python3
"""
Benchmark Dense, LowRank, OctonionBlock, Cayley-Dickson, and HybridAlgebraLinear.
Target: PyTorch + CUDA (e.g., NVIDIA RTX 4060, bfloat16).
"""

import argparse
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn

_CD_TABLE_CACHE: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}


# ---------------------------------------------------------------------------
# Cayley-Dickson algebra
# ---------------------------------------------------------------------------

def conjugate(x: torch.Tensor) -> torch.Tensor:
    out = x.clone()
    out[..., 1:] = -out[..., 1:]
    return out


def cd_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Cayley-Dickson product: (a,b)(c,d)=(ac-conj(d)b, da+b conj(c))."""
    size = a.shape[-1]
    if size == 1:
        return a * b
    half = size // 2
    a0, a1 = a[..., :half], a[..., half:]
    b0, b1 = b[..., :half], b[..., half:]
    left = cd_mul(a0, b0) - cd_mul(conjugate(b1), a1)
    right = cd_mul(b1, a0) + cd_mul(a1, conjugate(b0))
    return torch.cat((left, right), dim=-1)


def make_cd_tensor(dim: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """T[d,a,c] is coefficient of e_a in e_d*e_c."""
    if dim not in (2, 4, 8, 16, 32):
        raise ValueError("For this benchmark CD dim must be one of 2, 4, 8, 16, 32.")
    key = (dim, str(device), dtype)
    cached = _CD_TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    basis = torch.eye(dim, dtype=torch.float64)
    table = torch.empty(dim, dim, dim, dtype=torch.float64)
    for d in range(dim):
        for c in range(dim):
            table[d, :, c] = cd_mul(basis[d], basis[c])
    tensor = table.to(device=device, dtype=dtype)
    _CD_TABLE_CACHE[key] = tensor
    return tensor


def make_octonion_tensor(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return make_cd_tensor(8, dtype, device)


# ---------------------------------------------------------------------------
# Linear layers
# ---------------------------------------------------------------------------

class DenseLinear(nn.Module):
    def __init__(self, m: int, n: int, dtype: torch.dtype, device: torch.device):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(m, n, dtype=dtype, device=device))
        nn.init.normal_(self.weight, std=1.0 / math.sqrt(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.T


class LowRankLinear(nn.Module):
    def __init__(self, m: int, n: int, rank: int, dtype: torch.dtype, device: torch.device):
        super().__init__()
        self.left = nn.Parameter(torch.empty(m, rank, dtype=dtype, device=device))
        self.right = nn.Parameter(torch.empty(rank, n, dtype=dtype, device=device))
        nn.init.normal_(self.left, std=1.0 / math.sqrt(rank))
        nn.init.normal_(self.right, std=1.0 / math.sqrt(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x @ self.right.T) @ self.left.T


class OctonionBlockLinear(nn.Module):
    def __init__(self, m: int, n: int, dtype: torch.dtype, device: torch.device):
        super().__init__()
        if m % 8 or n % 8:
            raise ValueError("Octonion layer requires m and n divisible by 8.")
        self.m, self.n = m, n
        self.q = nn.Parameter(torch.empty(m // 8, n // 8, 8, dtype=dtype, device=device))
        nn.init.normal_(self.q, std=1.0 / math.sqrt(n))
        self.register_buffer("table", make_octonion_tensor(dtype, device), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        b = math.prod(lead)
        xb = x.reshape(b, self.n // 8, 8)
        y = torch.einsum("bjc,ijd,dac->bia", xb, self.q, self.table)
        return y.reshape(*lead, self.m)


class CayleyDicksonBlockLinear(nn.Module):
    def __init__(
        self,
        m: int,
        n: int,
        dim: int,
        dtype: torch.dtype,
        device: torch.device,
        chunk_blocks: int = 16,
    ):
        super().__init__()
        if dim not in (2, 4, 8, 16, 32):
            raise ValueError("CD dim must be one of 2, 4, 8, 16, 32.")
        if m % dim or n % dim:
            raise ValueError(f"m and n must be divisible by CD dim={dim}.")
        self.m, self.n, self.dim = m, n, dim
        self.chunk_blocks = chunk_blocks
        self.q = nn.Parameter(torch.empty(m // dim, n // dim, dim, dtype=dtype, device=device))
        nn.init.normal_(self.q, std=1.0 / math.sqrt(n))
        self.register_buffer("table", make_cd_tensor(dim, dtype, device), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = self.dim
        lead = x.shape[:-1]
        b = math.prod(lead)
        j, i = self.n // d, self.m // d
        xb = x.reshape(b, j, d)
        z = torch.einsum("bjc,dac->bjda", xb, self.table).reshape(b, j * d, d)
        pieces = []
        for start in range(0, i, self.chunk_blocks):
            end = min(start + self.chunk_blocks, i)
            q_chunk = self.q[start:end].reshape(end - start, j * d)
            pieces.append(torch.matmul(q_chunk, z))
        return torch.cat(pieces, dim=1).reshape(*lead, self.m)


# ---------------------------------------------------------------------------
# Hybrid layer: Cayley-Dickson + Kronecker + LowRank
# ---------------------------------------------------------------------------

class HybridAlgebraLinear(nn.Module):
    def __init__(
        self,
        m: int,
        n: int,
        rank: int,
        cd_dim: int,
        kron_shape: Tuple[int, int, int, int],
        dtype: torch.dtype,
        device: torch.device,
        use_cd: bool = True,
        use_kronecker: bool = True,
        use_lowrank: bool = True,
        kron_rank: int = 1,
    ):
        super().__init__()
        m1, n1, m2, n2 = kron_shape
        if m1 * m2 != m or n1 * n2 != n:
            raise ValueError(f"kron_shape {kron_shape} does not factorize [{m}, {n}].")
        if cd_dim not in (2, 4, 8, 16) or m % cd_dim or n % cd_dim:
            raise ValueError("cd_dim must be 2, 4, 8, or 16 and divide m and n.")
        if not (use_cd or use_kronecker or use_lowrank):
            raise ValueError("At least one hybrid component must be enabled.")

        self.m, self.n, self.rank = m, n, rank
        self.cd_dim = cd_dim
        self.kron_shape = kron_shape
        self.kron_rank = kron_rank
        self.use_cd = use_cd
        self.use_kronecker = use_kronecker
        self.use_lowrank = use_lowrank

        if use_cd:
            self.q_cd = nn.Parameter(
                torch.empty(m // cd_dim, n // cd_dim, cd_dim, dtype=dtype, device=device)
            )
            nn.init.normal_(self.q_cd, std=1.0 / math.sqrt(n))
            self.register_buffer("cd_table", make_cd_tensor(cd_dim, dtype, device), persistent=False)
        else:
            self.q_cd = None

        if use_kronecker:
            self.kron_bank = KroneckerBank(kron_shape, kron_rank, dtype, device)
        else:
            self.kron_bank = None

        if use_lowrank:
            self.u = nn.Parameter(torch.empty(m, rank, dtype=dtype, device=device))
            self.v = nn.Parameter(torch.empty(n, rank, dtype=dtype, device=device))
            nn.init.normal_(self.u, std=1.0 / math.sqrt(rank))
            nn.init.normal_(self.v, std=1.0 / math.sqrt(n))
        else:
            self.u = self.v = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m1, n1, m2, n2 = self.kron_shape
        lead = x.shape[:-1]
        b = math.prod(lead)
        x_grid = x.reshape(b, n1, n2)

        if self.kron_rank == 1:
            tmp = torch.matmul(x_grid, self.kron_b[0].T)  # [b, n1, m2]
            out = torch.matmul(self.kron_a[0], tmp)       # [b, m1, m2]
            return out.reshape(*lead, m1 * m2)

        out: Optional[torch.Tensor] = None
        for r in range(self.kron_rank):
            tmp = torch.matmul(x_grid, self.kron_b[r].T)
            term = torch.matmul(self.kron_a[r], tmp)
            out = term if out is None else out + term
        assert out is not None
        return out.reshape(*lead, m1 * m2)

    def _forward_kronecker(self, x: torch.Tensor) -> torch.Tensor:
        assert self.kron_bank is not None
        return self.kron_bank(x)

    def _forward_lowrank(self, x: torch.Tensor) -> torch.Tensor:
        return (x @ self.v) @ self.u.T

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: Optional[torch.Tensor] = None
        if self.use_cd:
            term = self._forward_cd(x)
            out = term if out is None else out + term
        if self.use_kronecker:
            term = self._forward_kronecker(x)
            out = term if out is None else out + term
        if self.use_lowrank:
            term = self._forward_lowrank(x)
            out = term if out is None else out + term
        assert out is not None
        return out

class KroneckerBank(nn.Module):
    def __init__(
        self,
        kron_shape: Tuple[int, int, int, int],
        kron_rank: int,
        dtype: torch.dtype,
        device: torch.device,
    ):
        super().__init__()
        if kron_rank < 1:
            raise ValueError("kron_rank must be >= 1.")
        m1, n1, m2, n2 = kron_shape
        self.kron_shape = kron_shape
        self.kron_rank = kron_rank
        scale = 1.0 / math.sqrt(kron_rank)
        self.kron_a = nn.Parameter(
            torch.randn(kron_rank, m1, n1, dtype=dtype, device=device)
            * (scale / math.sqrt(n1))
        )
        self.kron_b = nn.Parameter(
            torch.randn(kron_rank, m2, n2, dtype=dtype, device=device)
            * (scale / math.sqrt(n2))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m1, n1, m2, n2 = self.kron_shape
        lead = x.shape[:-1]
        b = math.prod(lead)
        x_grid = x.reshape(b, n1, n2)
        tmp = torch.einsum("bnk,rmk->brnm", x_grid, self.kron_b)
        out = torch.einsum("rln,brnk->blk", self.kron_a, tmp)
        return out.reshape(*lead, m1 * m2)

# ---------------------------------------------------------------------------
# Benchmark & profiling helpers
# ---------------------------------------------------------------------------

@dataclass
class StepProfile:
    step_ms: float
    fwd_ms: float
    bwd_ms: float
    opt_ms: float
    peak_mb: float
    non_finite: int


@dataclass
class HybridReport:
    name: str
    params: int
    param_mb: float
    state_mb: float
    step_ms: float
    peak_mb: float
    train_rmse: Optional[float]
    val_rmse: Optional[float]


def _split_factor(v: int) -> Tuple[int, int]:
    d = math.isqrt(v)
    while d > 1 and v % d:
        d -= 1
    return d, v // d


def parse_kron_shape(raw: Optional[str], m: int, n: int) -> Tuple[int, int, int, int]:
    if not raw:
        m1, m2 = _split_factor(m)
        n1, n2 = _split_factor(n)
        return m1, n1, m2, n2
    parts = tuple(int(p.strip()) for p in raw.split(","))
    if len(parts) != 4:
        raise ValueError("--kron-shape requires m1,n1,m2,n2.")
    m1, n1, m2, n2 = parts
    if m1 * m2 != m or n1 * n2 != n:
        raise ValueError(f"kron_shape {parts} does not match m={m}, n={n}.")
    return m1, n1, m2, n2


def bytes_for_params(model: nn.Module) -> int:
    return sum(p.numel() * p.element_size() for p in model.parameters())


def bytes_for_state(model: nn.Module) -> int:
    return sum(t.numel() * t.element_size() for t in model.state_dict().values())


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def train_benchmark(
    model: nn.Module,
    x: torch.Tensor,
    device: torch.device,
    steps: int,
    warmup: int,
    profile: bool = False,
    lr: float = 1e-3,
) -> StepProfile:
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    is_cuda = device.type == "cuda"

    def step_plain() -> bool:
        optimizer.zero_grad(set_to_none=True)
        loss = model(x).float().square().mean()
        loss.backward()
        optimizer.step()
        return not torch.isfinite(loss).item()

    for _ in range(warmup):
        step_plain()

    if is_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    non_finite = 0
    if not profile:
        t0 = time.perf_counter()
        for _ in range(steps):
            if step_plain():
                non_finite += 1
        if is_cuda:
            torch.cuda.synchronize(device)
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        else:
            peak_mb = float("nan")
        step_ms = (time.perf_counter() - t0) * 1000.0 / steps
        return StepProfile(step_ms, float("nan"), float("nan"), float("nan"), peak_mb, non_finite)

    fwd_sum = bwd_sum = opt_sum = step_sum = 0.0
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        if is_cuda:
            e0, e1, e2, e3 = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            e0.record()
            loss = model(x).float().square().mean()
            e1.record()
            loss.backward()
            e2.record()
            optimizer.step()
            e3.record()
            torch.cuda.synchronize(device)
            fwd = e0.elapsed_time(e1)
            bwd = e1.elapsed_time(e2)
            opt = e2.elapsed_time(e3)
            tot = e0.elapsed_time(e3)
        else:
            t0 = time.perf_counter()
            loss = model(x).float().square().mean()
            t1 = time.perf_counter()
            loss.backward()
            t2 = time.perf_counter()
            optimizer.step()
            t3 = time.perf_counter()
            fwd, bwd, opt = (t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000
            tot = (t3 - t0) * 1000
        fwd_sum += fwd
        bwd_sum += bwd
        opt_sum += opt
        step_sum += tot
        if not torch.isfinite(loss).item():
            non_finite += 1

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if is_cuda else float("nan")
    return StepProfile(
        step_ms=step_sum / steps,
        fwd_ms=fwd_sum / steps,
        bwd_ms=bwd_sum / steps,
        opt_ms=opt_sum / steps,
        peak_mb=peak_mb,
        non_finite=non_finite,
    )


def _rel_rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    denom = target.square().mean().sqrt().clamp_min(1e-12)
    return ((pred - target).square().mean().sqrt() / denom).item()


def fit_model_to_teacher(
    model: nn.Module,
    teacher: nn.Module,
    x_fit: torch.Tensor,
    x_val: torch.Tensor,
    steps: int,
    lr: float = 2e-2,
) -> Tuple[float, float]:
    model.train()
    with torch.no_grad():
        target_fit = teacher(x_fit).float()
        target_val = teacher(x_val).float()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        pred = model(x_fit).float()
        loss = (pred - target_fit).square().mean()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        train_rmse = _rel_rmse(model(x_fit).float(), target_fit)
        val_rmse = _rel_rmse(model(x_val).float(), target_val)
    return train_rmse, val_rmse


def make_hybrid(
    m: int,
    n: int,
    rank: int,
    cd_dim: int,
    kron_shape: Tuple[int, int, int, int],
    dtype: torch.dtype,
    device: torch.device,
    flags: Tuple[bool, bool, bool],
    kron_rank: int = 1,
) -> HybridAlgebraLinear:
    return HybridAlgebraLinear(
        m, n, rank, cd_dim, kron_shape, dtype, device,
        use_cd=flags[0], use_kronecker=flags[1], use_lowrank=flags[2],
        kron_rank=kron_rank,
    )


def benchmark_hybrid_ablations(
    m: int,
    n: int,
    batch: int,
    rank: int,
    cd_dim: int,
    kron_shape: Tuple[int, int, int, int],
    dtype: torch.dtype,
    device: torch.device,
    steps: int = 50,
    warmup: int = 10,
    fit_steps: int = 0,
    seed: int = 1234,
    profile: bool = False,
    kron_rank: int = 1,
) -> None:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    fit_n = max(batch * 4, 128)
    x = torch.randn(batch, n, device=device, dtype=dtype, generator=gen)
    x_fit = torch.randn(fit_n, n, device=device, dtype=dtype, generator=gen)
    x_val = torch.randn(fit_n, n, device=device, dtype=dtype, generator=gen)

    torch.manual_seed(seed + 1)
    teacher = DenseLinear(m, n, dtype, device).eval()
    teacher.requires_grad_(False)

    configs = {
        "Full": (True, True, True),
        "CD-only": (True, False, False),
        "CD+LowRank": (True, False, True),
        "CD+Kronecker": (True, True, False),
        "Kron-only": (False, True, False),
        "Kron+LowRank": (False, True, True),
        "LowRank-only": (False, False, True),
    }

    torch.manual_seed(seed + 2)
    reference = make_hybrid(
        m, n, rank, cd_dim, kron_shape, dtype, device, configs["Full"], kron_rank=kron_rank
    )
    ref_state = reference.state_dict()

    reports: List[HybridReport] = []
    profiles: Dict[str, StepProfile] = {}

    for name, flags in configs.items():
        torch.manual_seed(seed + 100)
        timing_model = make_hybrid(
            m, n, rank, cd_dim, kron_shape, dtype, device, flags, kron_rank=kron_rank
        )
        prof = train_benchmark(timing_model, x, device, steps, warmup, profile=profile)
        profiles[name] = prof

        train_rmse = val_rmse = None
        if fit_steps > 0:
            fit_model = make_hybrid(
                m, n, rank, cd_dim, kron_shape, dtype, device, flags, kron_rank=kron_rank
            )
            fit_model.load_state_dict(ref_state, strict=False)
            train_rmse, val_rmse = fit_model_to_teacher(fit_model, teacher, x_fit, x_val, fit_steps)
            del fit_model

        reports.append(HybridReport(
            name=name,
            params=count_params(timing_model),
            param_mb=bytes_for_params(timing_model) / (1024 ** 2),
            state_mb=bytes_for_state(timing_model) / (1024 ** 2),
            step_ms=prof.step_ms,
            peak_mb=prof.peak_mb,
            train_rmse=train_rmse,
            val_rmse=val_rmse,
        ))
        del timing_model

    print(
        f"\n{'Variant':<16} {'Params':>12} {'Param MB':>8} {'State MB':>8} "
        f"{'step ms':>10} {'peak MB':>10} {'train RMSE':>11} {'val RMSE':>11}"
    )
    print("-" * 96)
    for r in reports:
        tr = f"{r.train_rmse:.6f}" if r.train_rmse is not None else "n/a"
        va = f"{r.val_rmse:.6f}" if r.val_rmse is not None else "n/a"
        print(
            f"{r.name:<16} {r.params:>12,d} {r.param_mb:>8.3f} {r.state_mb:>8.3f} "
            f"{r.step_ms:>10.3f} {r.peak_mb:>10.1f} {tr:>11} {va:>11}"
        )

    if profile:
        _print_profiles(profiles)


def _print_profiles(profiles: Dict[str, StepProfile]) -> None:
    print(
        f"\n{'Method':<16} {'fwd ms':>10} {'bwd ms':>10} {'opt ms':>10} "
        f"{'step ms':>10} {'NaN/Inf':>8}"
    )
    print("-" * 70)
    for name, p in profiles.items():
        print(
            f"{name:<16} {p.fwd_ms:>10.3f} {p.bwd_ms:>10.3f} {p.opt_ms:>10.3f} "
            f"{p.step_ms:>10.3f} {p.non_finite:>8d}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", type=int, default=512)
    parser.add_argument("--n", type=int, default=512)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--kron-rank", type=int, default=1)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--algebras", type=str, default="2,4,8,16,32")
    parser.add_argument("--chunk-blocks", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--fit-steps", type=int, default=0)
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--hybrid-only", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument(
        "--clifford-dim",
        type=int,
        default=8,
        choices=(2, 4, 8, 16),
        help="Legacy name; controls Cayley-Dickson block dimension.",
    )
    parser.add_argument("--kron-shape", type=str, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    if min(args.m, args.n, args.batch) <= 0:
        raise SystemExit("m, n and batch must be positive.")
    if args.rank <= 0 or args.rank > min(args.m, args.n):
        raise SystemExit("rank must be in [1, min(m,n)].")
    if args.m % 8 or args.n % 8:
        raise SystemExit("m and n must be divisible by 8.")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (
        torch.float32
        if args.fp32 or device.type == "cpu"
        else (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    )
    kron_shape = parse_kron_shape(args.kron_shape, args.m, args.n)

    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Dtype: {dtype}; shape: [{args.m}, {args.n}]; batch: {args.batch}; kron: {kron_shape}")

    if args.hybrid_only:
        benchmark_hybrid_ablations(
            args.m, args.n, args.batch, args.rank, args.clifford_dim,
            kron_shape, dtype, device, args.steps, args.warmup, args.fit_steps,
            args.seed, profile=args.profile, kron_rank=args.kron_rank,
        )
        return

    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)
    x = torch.randn(args.batch, args.n, device=device, dtype=dtype, generator=gen)

    models: Dict[str, nn.Module] = {
        "Dense": DenseLinear(args.m, args.n, dtype, device),
        "LowRank": LowRankLinear(args.m, args.n, args.rank, dtype, device),
        "OctonionBlock": OctonionBlockLinear(args.m, args.n, dtype, device),
    }
    if args.algebras.strip():
        for dim in map(int, args.algebras.split(",")):
            models[f"CD-{dim}"] = CayleyDicksonBlockLinear(
                args.m, args.n, dim, dtype, device, args.chunk_blocks
            )
    if args.hybrid:
        models["HybridAlgebra"] = HybridAlgebraLinear(
            args.m, args.n, args.rank, args.clifford_dim, kron_shape, dtype, device,
            kron_rank=args.kron_rank,
        )

    print(
        f"\n{'Method':<16} {'Params':>14} {'Param MB':>10} {'State MB':>10} "
        f"{'vs dense':>10} {'step ms':>12} {'peak MB':>12}"
    )
    print("-" * 94)
    base_params = args.m * args.n
    profiles: Dict[str, StepProfile] = {}

    for name, model in models.items():
        prof = train_benchmark(model, x, device, args.steps, args.warmup, profile=args.profile)
        profiles[name] = prof
        count = count_params(model)
        param_mb = bytes_for_params(model) / (1024 ** 2)
        state_mb = bytes_for_state(model) / (1024 ** 2)
        print(
            f"{name:<16} {count:>14,d} {param_mb:>10.3f} {state_mb:>10.3f} "
            f"{count/base_params:>9.3f}x {prof.step_ms:>11.3f} {prof.peak_mb:>11.1f}"
        )

    if args.profile:
        _print_profiles(profiles)

    if args.fit_steps > 0:
        fit_n = max(args.batch * 8, 256)
        x_fit = torch.randn(fit_n, args.n, device=device, dtype=dtype, generator=gen)
        x_val = torch.randn(fit_n, args.n, device=device, dtype=dtype, generator=gen)
        torch.manual_seed(args.seed + 1)
        teacher = DenseLinear(args.m, args.n, dtype, device).eval()
        teacher.requires_grad_(False)

        print(f"\n{'Method':<16} {'train RMSE':>12} {'val RMSE':>12}")
        print("-" * 44)
        for name in models:
            if name == "Dense":
                continue
            torch.manual_seed(args.seed + 200)
            if name == "LowRank":
                fresh: nn.Module = LowRankLinear(args.m, args.n, args.rank, dtype, device)
            elif name == "OctonionBlock":
                fresh = OctonionBlockLinear(args.m, args.n, dtype, device)
            elif name.startswith("CD-"):
                dim = int(name.split("-")[1])
                fresh = CayleyDicksonBlockLinear(args.m, args.n, dim, dtype, device, args.chunk_blocks)
            else:
                fresh = HybridAlgebraLinear(
                    args.m, args.n, args.rank, args.clifford_dim, kron_shape, dtype, device,
                    kron_rank=args.kron_rank,
                )
            tr, va = fit_model_to_teacher(fresh, teacher, x_fit, x_val, args.fit_steps)
            print(f"{name:<16} {tr:>12.6f} {va:>12.6f}")
            del fresh


if __name__ == "__main__":
    main()