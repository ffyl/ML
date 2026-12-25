#!/usr/bin/env python3
"""Build a mixed English-first OctoX corpus from Hugging Face streaming datasets.

The output raw corpus is one normalized document per UTF-8 line. The script then
calls octox_data prepare-custom to train the matching ByteLevel BPE tokenizer and
write the checksummed .u32 artifacts consumed by the Rust trainer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

try:
    from datasets import __version__ as datasets_version
    from datasets import load_dataset
    from packaging.version import Version
except ImportError:
    print("Missing dependency. Install with: python -m pip install -r scripts/requirements-dataset.txt", file=sys.stderr)
    raise

if sys.version_info >= (3, 14) and Version(datasets_version) < Version("4.4.0"):
    raise SystemExit(
        f"Python {sys.version.split()[0]} requires datasets>=4.4.0; "
        f"found datasets {datasets_version}. Run: "
        "python -m pip install --upgrade 'datasets>=4.4.0,<5.0.0'"
    )

DEFAULT_WEIGHTS = {
    "rust_code": 0.25,
    "rust_instruction": 0.05,
    "other_code": 0.15,
    "linux": 0.15,
    "english_education": 0.15,
    "english_conversation": 0.07,
    "russian_conversation": 0.06,
    "other_languages": 0.02,
}
PERMISSIVE_LICENSES = {
    "mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause",
    "isc", "unlicense", "cc0-1.0", "zlib",
}
LINUX_DOMAINS = (
    "kernel.org", "docs.kernel.org", "wiki.archlinux.org", "archlinux.org",
    "man7.org", "manpages.debian.org", "debian.org", "ubuntu.com",
    "help.ubuntu.com", "gnu.org", "fedoraproject.org", "docs.fedoraproject.org",
    "linux.org", "linuxfoundation.org", "systemd.io", "freedesktop.org",
)
WS = re.compile(r"\s+")


def clean_code(value: Any, min_chars: int = 80) -> str:
    if not isinstance(value, str):
        return ""
    text = value.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", " ")
    text = "\n".join(line.rstrip() for line in text.split("\n")).strip()
    if len(text) < min_chars or len(text) > 20_000:
        return ""
    if sum(ch.isprintable() or ch in "\n\t" for ch in text) / max(1, len(text)) < 0.98:
        return ""
    nonempty = [line for line in text.splitlines() if line.strip()]
    if len(nonempty) < 3:
        return ""
    return text

def clean_text(value: Any, min_chars: int = 120, min_words: int = 20):
    if not isinstance(value, str):
        return ""
    text = value.replace("\x00", " ").replace("\x9d", " ")
    text = WS.sub(" ", text).strip()
    if len(text) < min_chars or len(text) > 20_000:
        return ""
    # Reject navigation fragments, boilerplate and mostly non-text records.
    words = text.split()
    if len(words) < min_words:
        return ""
    printable = sum(ch.isprintable() for ch in text)
    if printable / max(1, len(text)) < 0.98:
        return ""
    return text


def host_is_linux(url: Any) -> bool:
    if not isinstance(url, str):
        return False
    host = (urlparse(url).hostname or "").lower()
    return any(host == domain or host.endswith("." + domain) for domain in LINUX_DOMAINS)


def stream(dataset: str, config: str | None, split: str, seed: int):
    kwargs: dict[str, Any] = {"split": split, "streaming": True}
    ds = load_dataset(dataset, config, **kwargs) if config else load_dataset(dataset, **kwargs)
    try:
        return ds.shuffle(seed=seed, buffer_size=10_000)
    except Exception:
        return ds


def extract_fineweb(row: dict[str, Any]) -> str:
    return clean_text(row.get("text"))


def extract_linux(row: dict[str, Any]) -> str:
    # Normalize common instruction, QA, plain-text and chat schemas.
    for key in ("text", "content", "body"):
        value = clean_text(row.get(key), min_chars=40, min_words=6)
        if value:
            return value
    messages = row.get("messages")
    if isinstance(messages, list):
        turns = []
        for message in messages:
            if isinstance(message, dict):
                role = str(message.get("role") or message.get("from") or "speaker")
                value = clean_text(message.get("content") or message.get("value"), min_chars=8, min_words=2)
                if value:
                    turns.append(f"{role}: {value}")
        value = clean_text(" ".join(turns), min_chars=40, min_words=6)
        if value:
            return value
    pairs = (
        (("input", "instruction", "question", "prompt"), ("output", "response", "answer")),
        (("query",), ("positive",)),
    )
    for left_keys, right_keys in pairs:
        left = next((row.get(k) for k in left_keys if isinstance(row.get(k), str)), None)
        right = next((row.get(k) for k in right_keys if isinstance(row.get(k), str)), None)
        left = clean_text(left, min_chars=8, min_words=2)
        right = clean_text(right, min_chars=8, min_words=2)
        if left and right:
            return clean_text(f"Linux question: {left} Linux answer: {right}", min_chars=24, min_words=4)
    return ""


def doc_digest(text: str) -> str:
    """Normalized SHA-256 digest so whitespace/case duplicates are deduplicated."""
    normalized = " ".join(text.split()).lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def stream_with_retry(dataset: str, config: str | None, split: str, seed: int, retries: int = 3):
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return stream(dataset, config, split, seed)
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                wait_s = min(2.0 ** attempt, 10.0)
                print(
                    f"Warning: {dataset} stream attempt {attempt}/{retries} failed ({exc}); retrying in {wait_s:.0f}s...",
                    file=sys.stderr,
                )
                time.sleep(wait_s)
    raise last_exc if last_exc is not None else RuntimeError(f"failed to stream {dataset}")


def log_progress(label: str, scanned: int, accepted: int, quota: int) -> None:
    if scanned > 0 and scanned % 2000 == 0:
        print(f"  [{label}] scanned={scanned} accepted={accepted}/{quota}", flush=True)


def collect_linux(quota: int, seen: set[str], stats: Counter, seed: int, scan_multiplier: int) -> list[str]:
    collected: list[str] = []
    sources = [
        ("NickIBrody/linux-shell-corpus-ru-en", "train"),
        ("mecha-org/linux-command-dataset", "train"),
        ("sentence-transformers/askubuntu-questions", "train"),
    ]
    for dataset_id, split_name in sources:
        if len(collected) >= quota:
            break
        remaining = quota - len(collected)
        try:
            rows = stream_with_retry(dataset_id, None, split_name, seed + len(collected))
            accepted = 0
            scanned = 0
            for row in rows:
                scanned += 1
                stats["linux.scanned"] += 1
                if scanned > remaining * scan_multiplier or accepted >= remaining:
                    break
                text = extract_linux(row)
                if not text:
                    stats["linux.rejected"] += 1
                    continue
                digest = doc_digest(text)
                if digest in seen:
                    stats["linux.duplicates"] += 1
                    continue
                seen.add(digest)
                collected.append(text)
                accepted += 1
                stats["linux.accepted"] += 1
                log_progress("linux", scanned, len(collected), quota)
        except Exception as exc:
            print(f"Warning: {dataset_id} unavailable: {exc}", file=sys.stderr)
    return collected


def collect_rust_code(quota: int, seen: set[str], stats: Counter, seed: int, scan_multiplier: int) -> list[str]:
    result: list[str] = []
    try:
        rows = stream_with_retry("NickIBrody/rust-code-suite", None, "train", seed)
        scanned = 0
        for row in rows:
            scanned += 1
            stats["rust_code.scanned"] += 1
            if scanned > quota * scan_multiplier or len(result) >= quota:
                break
            license_name = str(row.get("license") or "").lower().strip()
            if license_name not in PERMISSIVE_LICENSES:
                stats["rust_code.license_rejected"] += 1
                continue
            text = clean_code(row.get("text"), min_chars=80)
            if not text:
                stats["rust_code.rejected"] += 1
                continue
            digest = doc_digest(text)
            if digest in seen:
                stats["rust_code.duplicates"] += 1
                continue
            seen.add(digest)
            result.append(text)
            stats["rust_code.accepted"] += 1
            log_progress("rust_code", scanned, len(result), quota)
    except Exception as exc:
        print(f"Warning: NickIBrody/rust-code-suite unavailable: {exc}", file=sys.stderr)
    return result


def collect_rust_instruction(quota: int, seen: set[str], stats: Counter, seed: int, scan_multiplier: int) -> list[str]:
    result: list[str] = []
    try:
        rows = stream_with_retry("Convence/Rust-Coder", None, "train", seed)
        scanned = 0
        for row in rows:
            scanned += 1
            stats["rust_instruction.scanned"] += 1
            if scanned > quota * scan_multiplier or len(result) >= quota:
                break
            instruction = clean_text(row.get("instruction"), min_chars=8, min_words=2)
            code = clean_code(row.get("code"), min_chars=12)
            explanation = clean_text(row.get("explanation"), min_chars=20, min_words=4)
            if not instruction or not code:
                stats["rust_instruction.rejected"] += 1
                continue
            text = f"Rust task: {instruction} Rust code: {code}"
            if explanation:
                text += f" Explanation: {explanation}"
            digest = doc_digest(text)
            if digest in seen:
                stats["rust_instruction.duplicates"] += 1
                continue
            seen.add(digest)
            result.append(text)
            stats["rust_instruction.accepted"] += 1
            log_progress("rust_instruction", scanned, len(result), quota)
    except Exception as exc:
        print(f"Warning: Convence/Rust-Coder unavailable: {exc}", file=sys.stderr)
    return result


def detect_code_language(path: Any) -> str | None:
    """Infer a supported language from the source file path."""
    if not isinstance(path, str):
        return None
    name = path.replace("\\", "/").rsplit("/", 1)[-1].lower()
    suffix = Path(name).suffix.lower()
    by_suffix = {
        ".py": "Python", ".pyw": "Python",
        ".cpp": "C++", ".cc": "C++", ".cxx": "C++", ".hpp": "C++", ".hh": "C++", ".hxx": "C++",
        ".c": "C", ".h": "C",
        ".go": "Go",
        ".js": "JavaScript", ".jsx": "JavaScript", ".mjs": "JavaScript", ".cjs": "JavaScript",
        ".ts": "TypeScript", ".tsx": "TypeScript",
        ".sh": "Shell", ".bash": "Shell", ".zsh": "Shell",
        ".java": "Java",
    }
    if name == "dockerfile" or name.endswith(".dockerfile"):
        return "Dockerfile"
    return by_suffix.get(suffix)


def collect_other_code(quota: int, seen: set[str], stats: Counter, seed: int, scan_multiplier: int) -> list[str]:
    # This mirror is auto-converted to Parquet, so datasets>=4.x can stream it
    # without executing the legacy codeparrot/github-code.py loading script.
    result: list[str] = []
    try:
        rows = stream_with_retry("macrocosm-os/code-parrot-github-code", None, "train", seed)
        scanned = 0
        for row in rows:
            scanned += 1
            stats["other_code.scanned"] += 1
            if scanned > quota * scan_multiplier or len(result) >= quota:
                break
            license_name = str(row.get("license") or "").lower().strip()
            if license_name not in PERMISSIVE_LICENSES:
                stats["other_code.license_rejected"] += 1
                continue
            path = row.get("path") or ""
            language = detect_code_language(path)
            if language is None:
                stats["other_code.language_rejected"] += 1
                continue
            code = clean_code(row.get("content"), min_chars=80)
            if not code:
                stats["other_code.rejected"] += 1
                continue
            text = f"Language: {language} File: {path}\n{code}"
            digest = doc_digest(text)
            if digest in seen:
                stats["other_code.duplicates"] += 1
                continue
            seen.add(digest)
            result.append(text)
            stats["other_code.accepted"] += 1
            stats[f"other_code.language.{language}"] += 1
            log_progress("other_code", scanned, len(result), quota)
    except Exception as exc:
        print(f"Warning: macrocosm-os/code-parrot-github-code unavailable: {exc}", file=sys.stderr)
    return result

def extract_oasst(row: dict[str, Any]) -> tuple[str, str]:
    text = clean_text(row.get("text"), min_chars=24, min_words=4)
    lang = str(row.get("lang") or row.get("language") or "").lower()
    return text, lang


def extract_pair(row: dict[str, Any]) -> str:
    prompt = clean_text(row.get("prompt") or row.get("question") or row.get("q"), min_chars=8, min_words=2)
    answer = clean_text(row.get("response") or row.get("answer") or row.get("a"), min_chars=8, min_words=2)
    if prompt and answer:
        return clean_text(f"User: {prompt} Assistant: {answer}")
    return ""


def take_records(
    rows: Iterable[dict[str, Any]],
    quota: int,
    category: str,
    seen: set[str],
    max_scan: int,
    stats: Counter,
    linux_only: bool = False,
    language: str | None = None,
) -> list[str]:
    result: list[str] = []
    scanned = 0
    for row in rows:
        scanned += 1
        stats[f"{category}.scanned"] += 1
        if scanned > max_scan or len(result) >= quota:
            break
        if linux_only:
            if not host_is_linux(row.get("url")):
                continue
            text = extract_fineweb(row)
        elif category in ("english_conversation", "russian_conversation", "other_languages"):
            text, lang = extract_oasst(row)
            if language == "en" and lang not in ("en", "en-us", "en-gb"):
                continue
            if language == "ru" and lang not in ("ru", "ru-ru"):
                continue
            if language == "other" and (not lang or lang.startswith(("en", "ru"))):
                continue
        else:
            text = extract_fineweb(row)
        if not text:
            stats[f"{category}.rejected"] += 1
            continue
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest in seen:
            stats[f"{category}.duplicates"] += 1
            continue
        seen.add(digest)
        result.append(text)
        stats[f"{category}.accepted"] += 1
    stats[f"{category}.scan_limit_reached"] += int(scanned > max_scan and len(result) < quota)
    return result


def build(args: argparse.Namespace) -> int:
    weights = dict(DEFAULT_WEIGHTS)
    if args.rust_weight is not None:
        weights["rust_code"] = args.rust_weight * (5.0 / 6.0)
        weights["rust_instruction"] = args.rust_weight * (1.0 / 6.0)
    if args.other_code_weight is not None:
        weights["other_code"] = args.other_code_weight
    if args.linux_weight is not None:
        weights["linux"] = args.linux_weight
    if args.english_education_weight is not None:
        weights["english_education"] = args.english_education_weight
    if args.english_conversation_weight is not None:
        weights["english_conversation"] = args.english_conversation_weight
    if args.russian_weight is not None:
        weights["russian_conversation"] = args.russian_weight
    if args.other_weight is not None:
        weights["other_languages"] = args.other_weight
    total_weight = sum(weights.values())
    if total_weight <= 0 or any(v < 0 for v in weights.values()):
        raise ValueError("category weights must be non-negative and have a positive sum")
    weights = {k: v / total_weight for k, v in weights.items()}
    quotas = {k: int(args.max_docs * v) for k, v in weights.items()}
    quotas[max(quotas, key=lambda k: weights[k])] += args.max_docs - sum(quotas.values())

    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    raw_path = output / "corpus.txt"
    stats: Counter = Counter()
    seen: set[str] = set()
    selected: dict[str, list[str]] = {}

    print("OctoX mixed-corpus builder")
    print(f"Target documents: {args.max_docs:,}; output: {output}")
    print("Weights: " + ", ".join(f"{k}={weights[k]:.1%}" for k in weights))

    # Collect code-heavy slices first, then Linux and general-language material.
    if quotas["rust_code"]:
        print("\n[1/8] Streaming Rust source corpus (permissive licenses only)...")
        selected["rust_code"] = collect_rust_code(
            quotas["rust_code"], seen, stats, args.seed, args.scan_multiplier,
        )

    if quotas["rust_instruction"]:
        print("\n[2/8] Loading Rust tasks, code and explanations...")
        selected["rust_instruction"] = collect_rust_instruction(
            quotas["rust_instruction"], seen, stats, args.seed + 1, args.scan_multiplier,
        )

    if quotas["other_code"]:
        print("\n[3/8] Streaming other programming languages...")
        try:
            selected["other_code"] = collect_other_code(
                quotas["other_code"], seen, stats, args.seed + 2, args.scan_multiplier,
            )
        except Exception as exc:
            print(f"Warning: GitHub Code stream unavailable: {exc}", file=sys.stderr)
            selected["other_code"] = []

    if quotas["linux"]:
        print("\n[4/8] Loading Linux shell, command and AskUbuntu corpora...")
        selected["linux"] = collect_linux(
            quotas["linux"], seen, stats, args.seed, args.scan_multiplier,
        )

    if quotas["english_education"]:
        print("\n[5/8] Streaming FineWeb-Edu (English educational/general knowledge)...")
        rows = stream("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", args.seed + 1)
        selected["english_education"] = take_records(
            rows, quotas["english_education"], "english_education", seen,
            quotas["english_education"] * args.scan_multiplier, stats,
        )

    if any(quotas[k] for k in ("english_conversation", "russian_conversation", "other_languages")):
        print("\n[6/8] Streaming OpenAssistant multilingual conversations...")
        rows = stream("OpenAssistant/oasst1", None, "train", args.seed + 2)
        # One pass; route messages into language buckets to avoid downloading the stream repeatedly.
        buckets = {k: [] for k in ("english_conversation", "russian_conversation", "other_languages")}
        bucket_limits = {
            "english_conversation": quotas["english_conversation"],
            "russian_conversation": quotas["russian_conversation"],
            "other_languages": quotas["other_languages"],
        }
        scanned = 0
        for row in rows:
            scanned += 1
            if scanned > sum(bucket_limits.values()) * args.scan_multiplier:
                break
            text, lang = extract_oasst(row)
            if not text:
                continue
            if lang in ("en", "en-us", "en-gb"):
                key = "english_conversation"
            elif lang in ("ru", "ru-ru"):
                key = "russian_conversation"
            elif lang:
                key = "other_languages"
            else:
                continue
            if len(buckets[key]) >= bucket_limits[key]:
                continue
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if digest in seen:
                stats[f"{key}.duplicates"] += 1
                continue
            seen.add(digest)
            buckets[key].append(text)
            stats[f"{key}.accepted"] += 1
            if all(len(buckets[k]) >= bucket_limits[k] for k in buckets):
                break
        stats["oasst.scanned"] = scanned
        for key, values in buckets.items():
            selected[key] = values
            stats[f"{key}.shortfall"] = max(0, bucket_limits[key] - len(values))

    # Optional bilingual prompt/response supplement, only used if OASST has too few Russian turns.
    ru_missing = max(0, quotas["russian_conversation"] - len(selected.get("russian_conversation", [])))
    if ru_missing and args.ru_supplement:
        print(f"\n[7/8] Filling up to {ru_missing:,} Russian records from bilingual prompt/response data...")
        try:
            rows = stream("SonexaAI/ru_eng-dataset", None, "train", args.seed + 3)
            fallback: list[str] = []
            scanned = 0
            for row in rows:
                scanned += 1
                if scanned > ru_missing * args.scan_multiplier:
                    break
                if str(row.get("lang", "")).lower() != "ru":
                    continue
                text = extract_pair(row)
                if not text:
                    continue
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                fallback.append(text)
                if len(fallback) >= ru_missing:
                    break
            selected.setdefault("russian_conversation", []).extend(fallback)
            stats["russian_supplement.accepted"] = len(fallback)
        except Exception as exc:
            print(f"Warning: Russian supplement unavailable: {exc}", file=sys.stderr)

    print("\n[8/8] Writing normalized corpus...")
    ordered: list[tuple[str, str]] = []
    for category, documents in selected.items():
        ordered.extend((category, text) for text in documents)
    # Interleave categories deterministically so early training batches are not single-domain.
    import random
    random.Random(args.seed).shuffle(ordered)

    if len(ordered) < args.min_docs:
        raise RuntimeError(
            f"Only {len(ordered):,} usable documents were collected; minimum is {args.min_docs:,}. "
            "Try a larger --scan-multiplier or smaller --min-docs."
        )
    with raw_path.open("w", encoding="utf-8", newline="\n") as handle:
        for _, text in ordered:
            handle.write(text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\\n").replace("\t", "\\t") + "\n")

    counts = Counter(category for category, _ in ordered)
    metadata = {
        "seed": args.seed,
        "max_docs": args.max_docs,
        "actual_documents": len(ordered),
        "category_weights": weights,
        "category_documents": dict(counts),
        "stream_stats": dict(stats),
        "sources": [
            {"id": "NickIBrody/rust-code-suite", "purpose": "Rust source files; permissive per-file licenses only", "license": "Per-record license metadata"},
            {"id": "Convence/Rust-Coder", "purpose": "Rust instructions, code and explanations", "license": "Apache-2.0"},
            {"id": "macrocosm-os/code-parrot-github-code", "purpose": "Other programming languages from the Parquet-converted GitHub Code mirror; permissive per-record licenses only", "license": "Per-record license metadata"},
            {"id": "NickIBrody/linux-shell-corpus-ru-en", "purpose": "Bilingual Linux shell assistant dialogues", "license": "CC-BY-4.0"},
            {"id": "mecha-org/linux-command-dataset", "purpose": "Natural-language Linux command examples", "license": "Apache-2.0"},
            {"id": "sentence-transformers/askubuntu-questions", "purpose": "AskUbuntu technical questions", "license": "See source dataset card"},
            {"id": "HuggingFaceFW/fineweb-edu", "purpose": "English educational and general knowledge", "license": "ODC-By-1.0; Common Crawl terms apply"},
            {"id": "OpenAssistant/oasst1", "purpose": "English, Russian and other-language conversations", "license": "Apache-2.0"},
            {"id": "SonexaAI/ru_eng-dataset", "purpose": "Optional Russian prompt-response fallback", "license": "CC-BY-4.0"},
        ],
    }
    (output / "corpus_sources.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nRaw corpus: {raw_path}")
    print(f"Documents: {len(ordered):,}")
    for key, count in sorted(counts.items()):
        print(f"  {key:24s} {count:>10,} ({count / len(ordered):6.2%})")

    if args.skip_prepare:
        print("Skipping Rust preprocessing (--skip-prepare).")
        return 0

    binary = Path(args.octox_data_bin)
    if not binary.exists():
        raise FileNotFoundError(
            f"Cannot find {binary}. Build it first: "
            "CUDARC_CUDA_VERSION=13040 cargo build --release --bin octox_data"
        )
    validation_docs = max(1, round(len(ordered) * args.validation_fraction))
    command = [
        str(binary), "prepare-custom",
        "--input", str(raw_path),
        "--output", str(output / "processed"),
        "--seq-len", str(args.seq_len),
        "--validation-docs", str(validation_docs),
        "--vocab-size", str(args.vocab_size),
        "--seed", str(args.seed),
    ]
    print("\nRunning Rust tokenizer/artifact builder:")
    print(" ".join(command))
    subprocess.run(command, check=True)
    print(f"\nDone. Point OctoX training at: {output / 'processed'}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/octox_mixed")
    parser.add_argument("--max-docs", type=int, default=100_000)
    parser.add_argument("--min-docs", type=int, default=10_000)
    parser.add_argument("--scan-multiplier", type=int, default=500,
                        help="Maximum source rows scanned per requested document.")
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--octox-data-bin", default="target/release/octox_data")
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--ru-supplement", action="store_true",
                        help="Allow the CC-BY-4.0 synthetic bilingual dataset to fill Russian shortfall.")
    parser.add_argument("--rust-weight", type=float, help="Combined Rust source and Rust instruction share.")
    parser.add_argument("--other-code-weight", type=float)
    parser.add_argument("--linux-weight", type=float)
    parser.add_argument("--english-education-weight", type=float)
    parser.add_argument("--english-conversation-weight", type=float)
    parser.add_argument("--russian-weight", type=float)
    parser.add_argument("--other-weight", type=float)
    args = parser.parse_args()
    if args.max_docs <= 0 or args.min_docs <= 0 or args.min_docs > args.max_docs:
        parser.error("--max-docs and --min-docs must be positive and min-docs <= max-docs")
    if args.scan_multiplier <= 0:
        parser.error("--scan-multiplier must be positive")
    if not 0.0 < args.validation_fraction < 0.5:
        parser.error("--validation-fraction must be between 0 and 0.5")
    if args.seq_len < 2 or args.vocab_size < 260:
        parser.error("--seq-len must be >= 2 and --vocab-size >= 260")
    return args


if __name__ == "__main__":
    try:
        raise SystemExit(build(parse_args()))
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)
    except subprocess.CalledProcessError as exc:
        print(f"Rust preprocessing failed with exit code {exc.returncode}", file=sys.stderr)
        raise SystemExit(exc.returncode)
    except Exception as exc:
        print(f"Dataset preparation failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
