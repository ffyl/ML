#!/usr/bin/env python3
"""Run the fixed prompt set through octox generate and write a compact comparison report."""

from __future__ import annotations

import argparse
import collections
import json
import statistics
import subprocess
import sys
from pathlib import Path


def load_prompts(path: Path) -> list[dict]:
    records = []
    seen = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            for field in ("id", "category", "format", "prompt"):
                if field not in record:
                    raise ValueError(f"{path}:{line_no}: missing {field!r}")
            if record["id"] in seen:
                raise ValueError(f"{path}:{line_no}: duplicate id {record['id']!r}")
            if record["format"] not in ("instruction", "code", "text", "raw"):
                raise ValueError(f"{path}:{line_no}: unsupported format {record['format']!r}")
            seen.add(record["id"])
            records.append(record)
    return records


def run_generate_group(
    binary: Path,
    checkpoint: Path,
    tokenizer: Path,
    adapter: Path | None,
    fmt: str,
    prompts: list[str],
    max_new_tokens: int,
) -> dict[str, dict]:
    command = [
        str(binary),
        "generate",
        "--checkpoint",
        str(checkpoint),
        "--tokenizer",
        str(tokenizer),
        "--prompt-format",
        fmt,
        "--max-new-tokens",
        str(max_new_tokens),
    ]
    if adapter is not None:
        command.extend(["--adapter", str(adapter)])
    for prompt in prompts:
        command.extend(["--prompt", prompt])
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(completed.stdout)
    by_prompt = {}
    for sample in report.get("samples", []):
        by_prompt[sample["prompt"]] = sample
    missing = [prompt for prompt in prompts if prompt not in by_prompt]
    if missing:
        raise RuntimeError(f"octox generate omitted {len(missing)} prompt(s)")
    return by_prompt


def summarize(records: list[dict]) -> dict:
    stop_reasons = collections.Counter(r["stop_reason"] for r in records)
    categories = collections.Counter(r["category"] for r in records)
    token_lengths = [r["generated_token_count"] for r in records]
    char_lengths = [len(r["generated_text"]) for r in records]
    category_stats = {}
    for category in sorted(categories):
        group = [r for r in records if r["category"] == category]
        category_stats[category] = {
            "count": len(group),
            "repeat": sum(r["stop_reason"] == "repeat" for r in group),
            "eos": sum(r["stop_reason"] == "eos" for r in group),
            "empty": sum(r["empty"] for r in group),
            "expect_hit": sum(r["expect_hit"] for r in group if r["expect_any"]),
            "expect_total": sum(bool(r["expect_any"]) for r in group),
            "avg_tokens": round(statistics.mean(r["generated_token_count"] for r in group), 1),
        }
    return {
        "total": len(records),
        "stop_reasons": dict(sorted(stop_reasons.items())),
        "repeat": stop_reasons.get("repeat", 0),
        "eos": stop_reasons.get("eos", 0),
        "empty": sum(r["empty"] for r in records),
        "expect_hit": sum(r["expect_hit"] for r in records if r["expect_any"]),
        "expect_total": sum(bool(r["expect_any"]) for r in records),
        "avg_tokens": round(statistics.mean(token_lengths), 1) if token_lengths else 0.0,
        "median_tokens": round(statistics.median(token_lengths), 1) if token_lengths else 0.0,
        "avg_chars": round(statistics.mean(char_lengths), 1) if char_lengths else 0.0,
        "categories": category_stats,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="label for this evaluated model")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--prompts", type=Path, default=Path("scripts/eval_prompts.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("target/eval_results"))
    parser.add_argument("--binary", type=Path, default=Path("target/release/octox"))
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--dry-run", action="store_true", help="validate prompts and show grouping")
    args = parser.parse_args()

    prompts = load_prompts(args.prompts)
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for record in prompts:
        groups[record["format"]].append(record)

    if args.dry_run:
        print(json.dumps({
            "name": args.name,
            "total": len(prompts),
            "groups": {fmt: len(records) for fmt, records in sorted(groups.items())},
            "categories": dict(sorted(collections.Counter(r["category"] for r in prompts).items())),
        }, indent=2))
        return 0

    generated: dict[str, dict] = {}
    for fmt, group in sorted(groups.items()):
        generated.update(run_generate_group(
            binary=args.binary,
            checkpoint=args.checkpoint,
            tokenizer=args.tokenizer,
            adapter=args.adapter,
            fmt=fmt,
            prompts=[r["prompt"] for r in group],
            max_new_tokens=args.max_new_tokens,
        ))

    records = []
    for prompt in prompts:
        sample = generated[prompt["prompt"]]
        text = sample["generated_text"]
        expected = prompt.get("expect_any") or []
        lowered = text.lower()
        expect_hit = any(str(marker).lower() in lowered for marker in expected) if expected else None
        token_ids = sample.get("generated_token_ids") or []
        records.append({
            "id": prompt["id"],
            "category": prompt["category"],
            "format": prompt["format"],
            "prompt": prompt["prompt"],
            "expect_any": expected,
            "expect_hit": expect_hit,
            "generated_text": text,
            "generated_token_count": len(token_ids),
            "stopped_on_eos": bool(sample.get("stopped_on_eos")),
            "stop_reason": sample.get("stop_reason", "unknown"),
            "empty": not text.strip(),
        })

    summary = summarize(records)
    summary["name"] = args.name
    summary["checkpoint"] = str(args.checkpoint)
    summary["adapter"] = str(args.adapter) if args.adapter else None
    summary["max_new_tokens"] = args.max_new_tokens

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / f"{args.name}.jsonl"
    summary_path = args.output_dir / f"{args.name}.summary.json"
    with results_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {results_path} and {summary_path}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
