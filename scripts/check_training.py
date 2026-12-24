#!/usr/bin/env python3
"""Verify OctoX dataset/tokenizer integrity, run compatibility, and training health.

Pure Python standard library; safe to run while training is in progress.

Example:
    python3 scripts/check_training.py --data data/octox_rust_pilot_v3/processed --run target/octox_run_001
    python3 scripts/check_training.py --verify-sha256
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

OFFLOAD_MAGIC_V1 = b"OXOM\x00\x00\x00\x01"
OFFLOAD_MAGIC_V2 = b"OXOM\x00\x00\x00\x02"
TUI_CONFIG_PATH = Path("target/octox_tui.json")


class Report:
    def __init__(self) -> None:
        self.checks: list[dict[str, str]] = []
        self.info: dict[str, Any] = {}

    def add(self, status: str, section: str, message: str) -> None:
        self.checks.append({"status": status, "section": section, "message": message})

    def ok(self, section: str, message: str) -> None:
        self.add("PASS", section, message)

    def warn(self, section: str, message: str) -> None:
        self.add("WARN", section, message)

    def fail(self, section: str, message: str) -> None:
        self.add("FAIL", section, message)

    @property
    def fail_count(self) -> int:
        return sum(1 for c in self.checks if c["status"] == "FAIL")

    @property
    def warn_count(self) -> int:
        return sum(1 for c in self.checks if c["status"] == "WARN")

    @property
    def verdict(self) -> str:
        if self.fail_count > 0:
            return "FAIL"
        if self.warn_count > 0:
            return "WARN"
        return "PASS"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def detect_defaults(data_arg: str | None, run_arg: str | None) -> tuple[Path | None, Path | None]:
    tui_cfg: dict[str, Any] = {}
    if TUI_CONFIG_PATH.is_file():
        try:
            tui_cfg = load_json(TUI_CONFIG_PATH)
        except Exception:
            tui_cfg = {}

    data_path = Path(data_arg) if data_arg else (Path(tui_cfg["data"]) if tui_cfg.get("data") else None)
    run_path = Path(run_arg) if run_arg else None

    if run_path is None:
        out_base = Path(tui_cfg.get("output", "target/octox_run"))
        parent = out_base.parent if str(out_base.parent) not in ("", ".") else Path(".")
        prefix = out_base.name
        if parent.is_dir():
            candidates = sorted(
                (
                    p for p in parent.iterdir()
                    if p.is_dir() and (p.name == prefix or p.name.startswith(prefix + "_"))
                    and (p / "run.json").is_file()
                ),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if candidates:
                run_path = candidates[0]
    return data_path, run_path


def check_dataset(data_dir: Path, verify_sha256: bool, report: Report) -> dict[str, Any] | None:
    section = "dataset"
    if not data_dir.is_dir():
        report.fail(section, f"Dataset directory not found: {data_dir}")
        return None

    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        report.fail(section, f"Missing manifest.json in {data_dir}")
        return None

    try:
        manifest = load_json(manifest_path)
    except Exception as exc:
        report.fail(section, f"Invalid manifest.json: {exc}")
        return None

    actual_manifest_sha = sha256_file(manifest_path)
    manifest_sha_file = data_dir / "manifest.sha256"
    if manifest_sha_file.is_file():
        expected_manifest_sha = manifest_sha_file.read_text(encoding="utf-8").strip().split()[0]
        if actual_manifest_sha == expected_manifest_sha:
            report.ok(section, f"manifest.sha256 matches ({actual_manifest_sha[:12]}...)")
        else:
            report.fail(section, f"manifest.sha256 mismatch: file={expected_manifest_sha[:12]}... actual={actual_manifest_sha[:12]}...")
    else:
        report.warn(section, "manifest.sha256 is missing")

    seq_len = manifest.get("windowing", {}).get("sequence_length")
    vocab_size = manifest.get("vocabulary_size")
    split_seed = manifest.get("split_seed")
    val_docs = manifest.get("validation_document_count")
    train_docs = manifest.get("train_document_count")
    dup_groups = manifest.get("duplicate_groups", 0)
    report.info["dataset"] = {
        "path": str(data_dir),
        "manifest_sha256": actual_manifest_sha,
        "tokenizer_sha256": manifest.get("tokenizer_sha256"),
        "sequence_length": seq_len,
        "vocabulary_size": vocab_size,
        "split_seed": split_seed,
        "train_document_count": train_docs,
        "validation_document_count": val_docs,
        "train_tokens": manifest.get("train", {}).get("total_token_count"),
        "validation_tokens": manifest.get("validation", {}).get("total_token_count"),
        "duplicate_groups": dup_groups,
    }
    report.ok(
        section,
        f"manifest: seq_len={seq_len}, vocab_size={vocab_size}, split_seed={split_seed}, "
        f"train_docs={train_docs}, val_docs={val_docs}, dup_groups={dup_groups}",
    )

    tok_file = data_dir / manifest.get("tokenizer_file", "tokenizer.json")
    if not tok_file.is_file():
        report.fail(section, f"Missing tokenizer file: {tok_file}")
    else:
        expected_size = manifest.get("tokenizer_size_bytes")
        actual_size = tok_file.stat().st_size
        if expected_size is not None and actual_size != expected_size:
            report.fail(section, f"tokenizer.json size mismatch: expected={expected_size}, actual={actual_size}")
        elif verify_sha256:
            tok_sha = sha256_file(tok_file)
            if tok_sha == manifest.get("tokenizer_sha256"):
                report.ok(section, f"tokenizer.json SHA-256 verified ({tok_sha[:12]}...)")
            else:
                report.fail(section, f"tokenizer.json SHA-256 mismatch: expected={manifest.get('tokenizer_sha256')} actual={tok_sha}")
        else:
            report.ok(section, f"tokenizer.json present ({actual_size} bytes)")

    for split_name in ("train", "validation"):
        meta = manifest.get(split_name, {})
        artifact = data_dir / meta.get("artifact_file", f"{split_name}.u32")
        if not artifact.is_file():
            report.fail(section, f"Missing {split_name} artifact: {artifact}")
            continue
        expected_size = meta.get("artifact_size_bytes")
        actual_size = artifact.stat().st_size
        if expected_size is not None and actual_size != expected_size:
            report.fail(section, f"{artifact.name} size mismatch: expected={expected_size}, actual={actual_size}")
        elif verify_sha256:
            actual_sha = sha256_file(artifact)
            if actual_sha == meta.get("artifact_sha256"):
                report.ok(section, f"{artifact.name} SHA-256 verified ({actual_sha[:12]}...)")
            else:
                report.fail(section, f"{artifact.name} SHA-256 mismatch: expected={meta.get('artifact_sha256')} actual={actual_sha}")
        else:
            report.ok(section, f"{artifact.name} present ({actual_size / (1024 * 1024):.1f} MiB, {meta.get('total_token_count')} tokens)")

        unk_rate = meta.get("unknown_token_rate", 0.0)
        if unk_rate and unk_rate > 0.0:
            report.warn(section, f"{split_name} unknown_token_rate={unk_rate:.6f} (> 0)")
        dropped = meta.get("dropped_next_token_targets", 0)
        if dropped and dropped > 0:
            report.warn(section, f"{split_name} dropped_next_token_targets={dropped} (> 0)")

    manifest["_actual_manifest_sha256"] = actual_manifest_sha
    return manifest


def check_compatibility(manifest: dict[str, Any], run_cfg: dict[str, Any], report: Report) -> None:
    section = "compat"
    pairs = [
        ("manifest_sha256", manifest.get("_actual_manifest_sha256"), run_cfg.get("manifest_sha256")),
        ("tokenizer_sha256", manifest.get("tokenizer_sha256"), run_cfg.get("tokenizer_sha256")),
        ("train_artifact_sha256", manifest.get("train", {}).get("artifact_sha256"), run_cfg.get("train_artifact_sha256")),
        ("validation_artifact_sha256", manifest.get("validation", {}).get("artifact_sha256"), run_cfg.get("validation_artifact_sha256")),
        ("sequence_length", manifest.get("windowing", {}).get("sequence_length"), run_cfg.get("sequence_length")),
        ("vocab_size", manifest.get("vocabulary_size"), run_cfg.get("vocab_size")),
        ("split_seed", manifest.get("split_seed"), run_cfg.get("split_seed")),
    ]
    mismatches = 0
    for key, ds_val, run_val in pairs:
        if ds_val != run_val:
            mismatches += 1
            ds_s = f"{ds_val[:12]}..." if isinstance(ds_val, str) and len(ds_val) > 16 else str(ds_val)
            run_s = f"{run_val[:12]}..." if isinstance(run_val, str) and len(run_val) > 16 else str(run_val)
            report.fail(section, f"Mismatch on {key}: dataset={ds_s}, run={run_s}")
    if mismatches == 0:
        report.ok(section, "Run matches dataset manifest, tokenizer, SHA-256 artifacts, seq_len, vocab_size, and split_seed")


def check_metrics(metrics_path: Path, vocab_size: int | None, report: Report) -> None:
    section = "training"
    if not metrics_path.is_file():
        report.fail(section, f"Missing metrics.jsonl: {metrics_path}")
        return

    rows: list[dict[str, Any]] = []
    bad_lines = 0
    with metrics_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad_lines += 1

    if bad_lines > 0:
        report.warn(section, f"Skipped {bad_lines} malformed/partial JSONL line(s) (normal if run is actively writing)")
    if not rows:
        report.fail(section, "metrics.jsonl contains no valid rows")
        return

    non_finite_train = 0
    non_finite_val = 0
    non_finite_grad = 0
    non_finite_lr = 0
    bad_statuses: list[tuple[Any, Any]] = []
    train_losses: list[tuple[int, float]] = []
    val_losses: list[tuple[int, float, float | None]] = []
    grad_norms: list[float] = []
    tps_values: list[float] = []
    step_times: list[float] = []
    max_vram_mib = 0

    for row in rows:
        step = int(row.get("step", -1))
        status = row.get("status")
        if status not in ("ok", "initial_evaluation"):
            bad_statuses.append((step, status))

        tl = row.get("train_loss")
        if tl is not None:
            if is_finite_number(tl):
                train_losses.append((step, float(tl)))
            else:
                non_finite_train += 1

        vl = row.get("validation_loss")
        if vl is not None:
            if is_finite_number(vl):
                ppl = row.get("validation_perplexity")
                val_losses.append((step, float(vl), float(ppl) if is_finite_number(ppl) else None))
            else:
                non_finite_val += 1

        gn = row.get("gradient_norm_before_clip", row.get("gradient_norm"))
        if gn is not None:
            if is_finite_number(gn):
                grad_norms.append(float(gn))
            else:
                non_finite_grad += 1

        lr = row.get("effective_learning_rate")
        if lr is not None and not is_finite_number(lr):
            non_finite_lr += 1

        tps = row.get("targets_per_second")
        if step > 1 and is_finite_number(tps):
            tps_values.append(float(tps))

        st = row.get("step_duration_seconds")
        if step > 1 and is_finite_number(st):
            step_times.append(float(st))

        vram = row.get("cuda_process_memory_mib")
        if isinstance(vram, (int, float)) and vram > max_vram_mib:
            max_vram_mib = int(vram)

    if non_finite_train or non_finite_val or non_finite_grad or non_finite_lr:
        report.fail(
            section,
            f"Non-finite values detected: train_loss={non_finite_train}, val_loss={non_finite_val}, "
            f"grad_norm={non_finite_grad}, lr={non_finite_lr}",
        )
    else:
        report.ok(section, f"All {len(rows)} metric row(s) are finite (no NaN/Inf)")

    if bad_statuses:
        report.fail(section, f"Non-ok step statuses detected ({len(bad_statuses)}): e.g. {bad_statuses[:5]}")

    last_step = int(rows[-1].get("step", -1))
    report.info["training"] = {
        "rows": len(rows),
        "last_step": last_step,
        "max_cuda_process_memory_mib": max_vram_mib or None,
    }

    if train_losses:
        random_baseline = math.log(vocab_size) if vocab_size and vocab_size > 1 else None
        win = min(50, max(5, len(train_losses) // 10))
        early_mean = statistics.fmean(v for _, v in train_losses[:win])
        late_mean = statistics.fmean(v for _, v in train_losses[-win:])
        delta = late_mean - early_mean
        pct = (delta / early_mean * 100.0) if early_mean > 0 else 0.0
        report.info["training"]["early_train_loss"] = round(early_mean, 4)
        report.info["training"]["late_train_loss"] = round(late_mean, 4)
        report.info["training"]["train_loss_delta_pct"] = round(pct, 2)

        msg = (
            f"train_loss: early({win})={early_mean:.4f} -> late({win})={late_mean:.4f} "
            f"({delta:+.4f}, {pct:+.1f}%)"
        )
        if random_baseline is not None:
            msg += f" | ln(vocab)={random_baseline:.4f}"

        if len(train_losses) >= 20 and late_mean > early_mean * 1.15:
            report.fail(section, f"Loss diverged! {msg}")
        elif len(train_losses) >= 100 and late_mean >= early_mean * 0.99:
            report.warn(section, f"Loss barely improved / plateaued: {msg}")
        else:
            report.ok(section, msg)

        if random_baseline is not None and train_losses[0][1] > random_baseline * 1.6:
            report.warn(
                section,
                f"Initial train_loss={train_losses[0][1]:.4f} is much higher than ln(vocab_size)={random_baseline:.4f}",
            )

    if val_losses:
        best_step, best_val, best_ppl = min(val_losses, key=lambda x: x[1])
        first_step, first_val, _ = val_losses[0]
        last_vstep, last_val, last_ppl = val_losses[-1]
        ppl_s = f", ppl={best_ppl:.2f}" if best_ppl is not None else ""
        msg = (
            f"val_loss: step {first_step}={first_val:.4f} -> step {last_vstep}={last_val:.4f} "
            f"(best step {best_step}={best_val:.4f}{ppl_s}, {len(val_losses)} checks)"
        )
        if len(val_losses) >= 2 and last_val > first_val * 1.05:
            report.warn(section, f"Validation loss increased: {msg}")
        else:
            report.ok(section, msg)

        # Check overfitting gap at latest validation step
        near_train = [v for s, v in train_losses if abs(s - last_vstep) <= 25]
        if near_train:
            gap = last_val - statistics.fmean(near_train)
            if gap > 1.0:
                report.warn(section, f"Large val-train gap at step {last_vstep}: {gap:+.4f} (possible overfitting)")
            else:
                report.ok(section, f"val-train gap at step {last_vstep}: {gap:+.4f}")

        report.info["training"]["best_val_step"] = best_step
        report.info["training"]["best_val_loss"] = round(best_val, 4)
        report.info["training"]["last_val_loss"] = round(last_val, 4)
        report.info["training"]["last_val_ppl"] = round(last_ppl, 2) if last_ppl is not None else None

    if grad_norms:
        med = statistics.median(grad_norms)
        mx = max(grad_norms)
        mn = min(grad_norms)
        sorted_gn = sorted(grad_norms)
        p95 = sorted_gn[min(len(sorted_gn) - 1, int(len(sorted_gn) * 0.95))]
        spikes = sum(1 for g in grad_norms if g > max(10.0, med * 10.0))
        vanishing = sum(1 for g in grad_norms if g < 1e-6)
        msg = f"grad_norm: min={mn:.4f}, median={med:.4f}, p95={p95:.4f}, max={mx:.4f}, spikes={spikes}"
        if spikes > max(3, len(grad_norms) // 20):
            report.warn(section, f"Frequent gradient spikes: {msg}")
        elif vanishing > max(3, len(grad_norms) // 10):
            report.warn(section, f"Vanishing gradients detected ({vanishing} steps < 1e-6): {msg}")
        else:
            report.ok(section, msg)

    if tps_values:
        avg_tps = statistics.fmean(tps_values)
        avg_ms = statistics.fmean(step_times) * 1000.0 if step_times else 0.0
        report.ok(section, f"throughput (step>1): avg={avg_tps:.1f} targets/s, avg_step={avg_ms:.1f} ms, peak_vram={max_vram_mib} MiB")


def check_checkpoints(run_dir: Path, run_cfg: dict[str, Any], report: Report) -> None:
    section = "checkpoints"
    ckpt_dirs = sorted(
        p for p in run_dir.iterdir()
        if p.is_dir() and re.match(r"^checkpoint-\d+$", p.name)
    )
    if not ckpt_dirs:
        report.warn(section, "No checkpoint-* directories found yet")
        return

    moe_enabled = bool(run_cfg.get("moe_enabled", False))
    for ckpt in ckpt_dirs:
        has_json = (ckpt / "checkpoint.json").is_file()
        has_bpk = (ckpt / "model.bpk").is_file() and (ckpt / "optimizer.bpk").is_file()
        has_bin = (ckpt / "model.bin").is_file() and (ckpt / "optimizer.bin").is_file()

        if not has_json:
            report.fail(section, f"{ckpt.name}: missing checkpoint.json")
            continue
        if not has_bpk and not has_bin:
            report.fail(section, f"{ckpt.name}: missing model/optimizer pair (.bpk or .bin)")
            continue

        if has_bin:
            model_bin = ckpt / "model.bin"
            try:
                with model_bin.open("rb") as f:
                    magic = f.read(8)
            except Exception as exc:
                report.fail(section, f"{ckpt.name}: cannot read model.bin: {exc}")
                continue
            if magic == OFFLOAD_MAGIC_V2:
                kind = "bin-V2-MoE"
                if not moe_enabled:
                    report.fail(section, f"{ckpt.name}: model.bin is MoE V2 but run.json has moe_enabled=false")
                    continue
            elif magic == OFFLOAD_MAGIC_V1:
                kind = "bin-V1-dense"
                if moe_enabled:
                    report.fail(section, f"{ckpt.name}: model.bin is dense V1 but run.json has moe_enabled=true")
                    continue
            else:
                report.fail(section, f"{ckpt.name}: invalid model.bin magic header: {magic!r}")
                continue
            size_mib = model_bin.stat().st_size / (1024 * 1024)
            report.ok(section, f"{ckpt.name}: resumable ({kind}, model={size_mib:.1f} MiB)")
        else:
            size_mib = (ckpt / "model.bpk").stat().st_size / (1024 * 1024)
            report.ok(section, f"{ckpt.name}: resumable (bpk, model={size_mib:.1f} MiB)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Check OctoX dataset integrity, compatibility, and training health.")
    parser.add_argument("--data", type=str, default=None, help="Processed dataset directory (default: from target/octox_tui.json)")
    parser.add_argument("--run", type=str, default=None, help="Training run directory (default: latest matching run in target/)")
    parser.add_argument("--verify-sha256", action="store_true", help="Compute full SHA-256 of train.u32, validation.u32, and tokenizer.json")
    parser.add_argument("--json", action="store_true", help="Print JSON report")
    parser.add_argument("--strict", action="store_true", help="Exit 1 on warnings as well as failures")
    args = parser.parse_args()

    data_dir, run_dir = detect_defaults(args.data, args.run)
    report = Report()

    manifest: dict[str, Any] | None = None
    if data_dir is not None:
        manifest = check_dataset(data_dir, args.verify_sha256, report)
    else:
        report.warn("dataset", "No dataset directory specified and target/octox_tui.json has none")

    if run_dir is None:
        report.warn("run", "No training run directory found (specify --run PATH)")
    elif not run_dir.is_dir():
        report.fail("run", f"Run directory not found: {run_dir}")
    else:
        run_json = run_dir / "run.json"
        if not run_json.is_file():
            report.fail("run", f"Missing run.json in {run_dir}")
        else:
            try:
                run_cfg = load_json(run_json)
            except Exception as exc:
                report.fail("run", f"Invalid run.json: {exc}")
                run_cfg = None

            if run_cfg is not None:
                report.info["run"] = {
                    "path": str(run_dir),
                    "run_id": run_cfg.get("run_id"),
                    "vocab_size": run_cfg.get("vocab_size"),
                    "sequence_length": run_cfg.get("sequence_length"),
                    "d_model": run_cfg.get("d_model"),
                    "heads": run_cfg.get("heads"),
                    "d_ff": run_cfg.get("d_ff"),
                    "layers": run_cfg.get("layers"),
                    "moe_enabled": run_cfg.get("moe_enabled"),
                    "moe_experts": run_cfg.get("moe_experts"),
                }
                report.ok(
                    "run",
                    f"{run_dir}: d_model={run_cfg.get('d_model')}, layers={run_cfg.get('layers')}, "
                    f"heads={run_cfg.get('heads')}, d_ff={run_cfg.get('d_ff')}, "
                    f"moe={run_cfg.get('moe_enabled')} (E={run_cfg.get('moe_experts')})",
                )
                if manifest is not None:
                    check_compatibility(manifest, run_cfg, report)
                check_metrics(run_dir / "metrics.jsonl", run_cfg.get("vocab_size"), report)
                check_checkpoints(run_dir, run_cfg, report)

    if args.json:
        print(json.dumps({
            "verdict": report.verdict,
            "fail_count": report.fail_count,
            "warn_count": report.warn_count,
            "info": report.info,
            "checks": report.checks,
        }, indent=2, ensure_ascii=False))
    else:
        for item in report.checks:
            print(f"[{item['status']:4s}] [{item['section']:11s}] {item['message']}")
        print(f"\nVerdict: {report.verdict} ({report.fail_count} failed, {report.warn_count} warnings)")

    if report.fail_count > 0:
        return 1
    if args.strict and report.warn_count > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
