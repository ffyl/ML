#!/usr/bin/env python3
"""Clean preference JSONL pairs for DPO without touching the source file.

Checklist:
- validates JSONL structure and the trailing `### Response:` prompt boundary;
- drops empty/equal pairs, pairs where `chosen` is just a prefix of the prompt
  response repeated in `rejected` (weak/truncated preference), and pairs with
  degenerate token/line repetition;
- applies a conservative Rust-aware brace scan (line/block comments, strings,
  raw strings, char literals) to trim a trailing unfinished code item after a
  completed balanced block;
- never writes to the input path, refuses to overwrite an explicit output,
  and auto-suffixes the default output (`dpo_cleaned.jsonl`, `_001`, ...);
- `--dry-run` computes and prints statistics without writing any files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any


CODE_ITEM_STARTS = (
    "#[",
    "///",
    "//!",
    "pub ",
    "fn ",
    "async fn ",
    "impl ",
    "struct ",
    "enum ",
    "trait ",
    "const ",
    "static ",
    "use ",
    "mod ",
    "type ",
    "macro_rules!",
    "class ",
    "export ",
    "function ",
    "/*",
    "test(",
)

CODE_MARKERS = re.compile(
    r"\b(?:fn|impl|struct|enum|trait|pub|let|use|mod|macro_rules!|class|function|const)\b"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_ident_char(char: str) -> bool:
    return char.isalnum() or char == "_"


def rust_scan(text: str, initial_depth: int = 0) -> tuple[int, int, list[tuple[int, str, int]]]:
    """Scan braces with Rust-aware lexical states.

    Indices in events are character offsets into `text` (safe for slicing).
    Handles // and nested /* */ comments, normal/byte/raw strings, and char
    literals (including unicode escapes) while ignoring lifetimes.
    """
    index = 0
    depth = initial_depth
    minimum = initial_depth
    events: list[tuple[int, str, int]] = []
    state = "normal"
    block_nesting = 0
    raw_hashes = 0
    length = len(text)

    while index < length:
        char = text[index]
        if state == "line_comment":
            if char == "\n":
                state = "normal"
            index += 1
            continue
        if state == "block_comment":
            if text.startswith("/*", index):
                block_nesting += 1
                index += 2
            elif text.startswith("*/", index):
                block_nesting -= 1
                index += 2
                if block_nesting == 0:
                    state = "normal"
            else:
                index += 1
            continue
        if state == "string":
            if char == "\\":
                index += 2
            else:
                if char == '"':
                    state = "normal"
                index += 1
            continue
        if state == "raw_string":
            closing = '"' + "#" * raw_hashes
            if text.startswith(closing, index):
                state = "normal"
                index += len(closing)
            else:
                index += 1
            continue

        if text.startswith("//", index):
            state = "line_comment"
            index += 2
            continue
        if text.startswith("/*", index):
            state = "block_comment"
            block_nesting = 1
            index += 2
            continue

        raw_open = _raw_string_open(text, index)
        if raw_open is not None:
            raw_hashes, index = raw_open
            state = "raw_string"
            continue

        if char == '"':
            state = "string"
            index += 1
            continue
        if char == "'":
            char_end = _char_literal_end(text, index)
            if char_end is not None:
                index = char_end
                continue
            index += 1
            continue
        if char == "{":
            depth += 1
            minimum = min(minimum, depth)
            events.append((index, "{", depth))
            index += 1
            continue
        if char == "}":
            depth -= 1
            minimum = min(minimum, depth)
            events.append((index, "}", depth))
            index += 1
            continue
        index += 1

    return depth, minimum, events


def _raw_string_open(text: str, index: int) -> tuple[int, int] | None:
    if index > 0 and _is_ident_char(text[index - 1]):
        return None
    char = text[index]
    if char == "r":
        r_index = index
    elif char in ("b", "c") and text[index + 1 : index + 2] == "r":
        r_index = index + 1
    else:
        return None
    cursor = r_index + 1
    while text[cursor : cursor + 1] == "#":
        cursor += 1
    if text[cursor : cursor + 1] != '"':
        return None
    return cursor - (r_index + 1), cursor + 1


def _char_literal_end(text: str, quote: int) -> int | None:
    cursor = quote + 1
    if cursor >= len(text):
        return None
    first = text[cursor]
    if first == "'":
        return None
    if first == "\\":
        cursor += 1
        if cursor >= len(text):
            return None
        if text[cursor] == "u" and text[cursor + 1 : cursor + 2] == "{":
            cursor += 2
            while cursor < len(text) and text[cursor] != "}":
                cursor += 1
            if cursor >= len(text):
                return None
            cursor += 1
        else:
            cursor += 1
    else:
        cursor += 1
    if text[cursor : cursor + 1] == "'":
        return cursor + 1
    return None


def instruction_of(prompt: str) -> str:
    match = re.search(r"### Instruction:\n(.*?)(?:\n|$)", prompt)
    return match.group(1).strip() if match else ""


def looks_like_code_pair(prompt: str, chosen: str) -> bool:
    instruction = instruction_of(prompt).lower()
    if "code" in instruction:
        return True
    return "{" in chosen and "}" in chosen and bool(CODE_MARKERS.search(chosen))


def repeated_text(text: str) -> bool:
    """Detect obvious looped/degenerate responses."""
    tokens = text.split()
    count = len(tokens)
    for period in range(2, 17):
        span = period * 3
        if count < span:
            break
        block_chars = 0
        for start in range(0, count - span + 1):
            block = tokens[start : start + period]
            if all(
                tokens[start + k * period : start + (k + 1) * period] == block
                for k in range(1, 3)
            ):
                block_chars = len(" ".join(block))
                if len(" ".join(tokens[start : start + span])) >= 8 and block_chars >= 4:
                    return True
    # Single-word loops (e.g. "foo foo foo foo foo foo").
    for start in range(0, max(0, count - 5)):
        if len(tokens[start]) >= 4 and tokens[start : start + 6] == [tokens[start]] * 6:
            return True
    # Repeated non-empty lines (3 consecutive copies).
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for start in range(0, max(0, len(lines) - 2)):
        if len(lines[start]) >= 8 and lines[start : start + 3] == [lines[start]] * 3:
            return True
    return False


def truncate_incomplete_code_item(chosen: str) -> tuple[str, bool]:
    """Trim a trailing unfinished item after the last complete top-level block.

    Only acts when brace depth never goes negative (so continuations that start
    inside an outer block are left untouched), the last zero-depth `}` ends its
    line, and the remaining suffix starts a fresh item and is visibly incomplete
    (positive open-brace depth or a dangling doc/attribute line).
    """
    _, minimum, events = rust_scan(chosen)
    if minimum < 0:
        return chosen, False
    zero_closes = [
        index for index, brace, depth in events if brace == "}" and depth == 0
    ]
    best = None
    for position in zero_closes:
        suffix = chosen[position + 1 :]
        if not suffix.strip():
            continue
        # The closing brace must end its line.
        stripped = suffix.lstrip(" \t")
        if not stripped.startswith("\n"):
            continue
        after = stripped.lstrip("\n \t")
        if not after.startswith(CODE_ITEM_STARTS):
            continue
        suffix_depth, _, _ = rust_scan(suffix)
        last_line = after.rstrip().splitlines()[-1].strip() if after.rstrip() else ""
        dangling_doc_or_attr = last_line.startswith(("#[", "///", "//!"))
        if suffix_depth > 0 or dangling_doc_or_attr:
            best = position
    if best is None:
        return chosen, False
    trimmed = chosen[: best + 1].rstrip()
    if not trimmed:
        return chosen, False
    return trimmed, trimmed != chosen


def valid_record(record: Any) -> bool:
    return (
        isinstance(record, dict)
        and all(isinstance(record.get(key), str) for key in ("prompt", "chosen", "rejected"))
    )


def clean_rows(
    rows: list[Any], sample_limit: int = 5
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    kept: list[dict[str, str]] = []
    dropped: Counter[str] = Counter()
    dropped_examples: dict[str, list[dict[str, Any]]] = {}
    trimmed_examples: list[dict[str, Any]] = []
    kept_examples: list[dict[str, Any]] = []
    code_rows = 0
    chosen_truncated = 0
    chars_removed = 0

    def drop(reason: str, line_no: int, record: Any, detail: str = "") -> None:
        dropped[reason] += 1
        if len(dropped_examples.setdefault(reason, [])) < sample_limit:
            dropped_examples[reason].append(
                {
                    "line": line_no,
                    "reason": reason,
                    "detail": detail[:240],
                }
            )

    for line_no, record in enumerate(rows, start=1):
        if not valid_record(record):
            drop("invalid_record", line_no, record, "expected string prompt/chosen/rejected")
            continue
        prompt = record["prompt"]
        chosen = record["chosen"].strip()
        rejected = record["rejected"].strip()
        if not prompt.strip() or not chosen or not rejected:
            drop("empty_field", line_no, record)
            continue
        if not prompt.rstrip().endswith("### Response:"):
            drop("prompt_missing_response_boundary", line_no, record, prompt[-120:])
            continue
        if chosen == rejected:
            drop("equal_chosen_rejected", line_no, record, chosen[:160])
            continue
        if repeated_text(chosen):
            drop("degenerate_chosen_repetition", line_no, record, chosen[:200])
            continue
        if repeated_text(rejected):
            drop("degenerate_rejected_repetition", line_no, record, rejected[:200])
            continue
        if chosen.startswith(rejected):
            drop("rejected_is_chosen_prefix", line_no, record, rejected[:160])
            continue

        if looks_like_code_pair(prompt, chosen):
            code_rows += 1
            before = chosen
            chosen, did_trim = truncate_incomplete_code_item(chosen)
            if did_trim:
                chosen_truncated += 1
                removed = len(before) - len(chosen)
                chars_removed += removed
                if len(trimmed_examples) < sample_limit:
                    trimmed_examples.append(
                        {
                            "line": line_no,
                            "before_chars": len(before),
                            "after_chars": len(chosen),
                            "removed_chars": removed,
                            "removed_tail": before[len(chosen) :][:220],
                        }
                    )
        if not chosen.strip():
            drop("empty_after_truncation", line_no, record)
            continue
        if chosen == rejected:
            drop("equal_after_truncation", line_no, record, chosen[:160])
            continue

        cleaned = {"prompt": prompt, "chosen": chosen, "rejected": rejected}
        kept.append(cleaned)
        if len(kept_examples) < sample_limit:
            kept_examples.append(
                {
                    "line": line_no,
                    "instruction": instruction_of(prompt)[:100],
                    "chosen_chars": len(chosen),
                    "rejected_chars": len(rejected),
                }
            )

    stats = {
        "input_rows": len(rows),
        "kept_rows": len(kept),
        "dropped_rows": sum(dropped.values()),
        "dropped_by_reason": dict(sorted(dropped.items())),
        "code_like_rows_checked": code_rows,
        "chosen_truncated_rows": chosen_truncated,
        "chosen_chars_removed": chars_removed,
        "chosen_chars_before": sum(len(r["chosen"]) for r in rows if valid_record(r)),
        "chosen_chars_after": sum(len(r["chosen"]) for r in kept),
        "dropped_examples": dropped_examples,
        "trimmed_examples": trimmed_examples,
        "kept_examples": kept_examples,
    }
    return kept, stats


def choose_default_output(input_path: Path) -> Path:
    directory = input_path.parent if str(input_path.parent) else Path(".")
    candidate = directory / "dpo_cleaned.jsonl"
    suffix = 0
    while candidate.exists() or candidate.resolve() == input_path.resolve():
        suffix += 1
        candidate = directory / f"dpo_cleaned_{suffix:03d}.jsonl"
    return candidate


def choose_report_path(output_path: Path) -> Path:
    return output_path.with_name(output_path.stem + ".report.json")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/dpo_preferences.jsonl"),
        help="source preferences JSONL (never modified)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="new cleaned JSONL; default auto-suffixes dpo_cleaned.jsonl next to input",
    )
    parser.add_argument(
        "--report", type=Path, default=None, help="optional statistics JSON path"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="compute statistics only; do not write output or report",
    )
    parser.add_argument(
        "--sample-limit",
        type=int,
        default=5,
        help="number of examples per category stored in the report (default 5)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    input_path = args.input
    if not input_path.is_file():
        print(f"error: input file not found: {input_path}", file=sys.stderr)
        return 2
    if args.sample_limit < 0:
        print("error: --sample-limit must be non-negative", file=sys.stderr)
        return 2

    explicit_output = args.output is not None
    if explicit_output:
        output_path = args.output
        if output_path.resolve() == input_path.resolve():
            print("error: refusing to overwrite the input file", file=sys.stderr)
            return 2
        if output_path.exists() and not args.dry_run:
            print(
                f"error: output already exists: {output_path} (choose a new name)",
                file=sys.stderr,
            )
            return 2
    else:
        output_path = choose_default_output(input_path)

    input_sha_before = sha256_file(input_path)
    rows: list[Any] = []
    parse_errors: list[int] = []
    with input_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                parse_errors.append(line_no)
                rows.append(None)

    kept, stats = clean_rows(rows, sample_limit=args.sample_limit)
    stats.update(
        {
            "input": str(input_path),
            "output": str(output_path) if not args.dry_run else None,
            "dry_run": bool(args.dry_run),
            "input_sha256": input_sha_before,
            "json_parse_errors": parse_errors,
            "truncation_rule": "Rust-aware brace scan; trailing unfinished item after last balanced top-level block",
        }
    )
    for line_no in parse_errors:
        stats["dropped_by_reason"]["json_parse_error"] = (
            stats["dropped_by_reason"].get("json_parse_error", 0) + 1
        )
        stats["dropped_rows"] += 1

    if not args.dry_run:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = output_path.with_name(output_path.name + ".tmp")
        if temp_path.exists():
            temp_path.unlink()
        with temp_path.open("w", encoding="utf-8") as handle:
            for record in kept:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        temp_path.replace(output_path)
        input_sha_after = sha256_file(input_path)
        if input_sha_after != input_sha_before:
            print("error: input checksum changed during cleaning", file=sys.stderr)
            return 3
        stats["output_sha256"] = sha256_file(output_path)
        stats["input_unchanged"] = True
        stats["output_rows"] = len(kept)

        report_path = args.report or choose_report_path(output_path)
        if report_path.resolve() == input_path.resolve():
            print("error: refusing to write report over input", file=sys.stderr)
            return 2
        if report_path.exists():
            print(f"error: report already exists: {report_path}", file=sys.stderr)
            return 2
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        stats["report"] = str(report_path)
    else:
        stats["input_unchanged"] = True

    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
