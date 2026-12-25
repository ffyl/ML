import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean_dpo


class RustScanTests(unittest.TestCase):
    def test_ignores_braces_in_comments_strings_raw_strings_and_chars(self):
        source = r'''
// } { }
/* outer { /* inner } */ still { } */
let a = "} { \" }";
let b = '{';
let c = '\u{7b}';
let d = r#" } { } "#;
let e = br##" } { } "##;
let lifetime: &'static str = "}";
fn f() { if true { } }
'''
        final, minimum, _ = clean_dpo.rust_scan(source)
        self.assertEqual(final, 0)
        self.assertEqual(minimum, 0)

    def test_reports_positive_depth_for_truncated_block(self):
        final, minimum, _ = clean_dpo.rust_scan("fn f() {\n    if x {")
        self.assertEqual(final, 2)
        self.assertEqual(minimum, 0)


class CleaningTests(unittest.TestCase):
    def test_truncates_trailing_unfinished_item_after_balanced_block(self):
        chosen = "fn ok() {\n    let s = \"}\";\n}\n\nfn broken() {\n    if true {"
        trimmed, changed = clean_dpo.truncate_incomplete_code_item(chosen)
        self.assertTrue(changed)
        self.assertEqual(trimmed, "fn ok() {\n    let s = \"}\";\n}")

    def test_does_not_truncate_complete_final_item_or_negative_depth_continuation(self):
        complete = "fn ok() {\n}\n\nfn also_ok() {\n    let x = 1;\n}"
        self.assertEqual(clean_dpo.truncate_incomplete_code_item(complete), (complete, False))
        continuation = "}\n    let x = 1;\n}\n\nfn next() {"
        self.assertEqual(clean_dpo.truncate_incomplete_code_item(continuation), (continuation, False))

    def test_repeated_text_flags_loops_but_not_rust_code(self):
        self.assertTrue(clean_dpo.repeated_text("The following: " * 8))
        self.assertTrue(clean_dpo.repeated_text("import x;\nimport x;\nimport x;"))
        code = "fn main() {\n    let values = [1, 2, 3];\n    println!(\"{:?}\", values);\n}\n"
        self.assertFalse(clean_dpo.repeated_text(code))

    def test_clean_rows_drops_bad_pairs_and_preserves_kept_fields(self):
        prompt = "### Instruction:\nContinue the following code naturally.\n\n### Input:\nfn a() {\n\n### Response:\n"
        rows = [
            {"prompt": prompt, "chosen": "fn ok() {\n    let x = 1;\n}\n\nfn b() {", "rejected": "return 1;"},
            {"prompt": prompt, "chosen": "ok", "rejected": "ok"},
            {"prompt": prompt, "chosen": "ok", "rejected": "bad bad bad bad bad bad"},
            {"prompt": prompt, "chosen": "fn foo() { }", "rejected": "fn foo() {"},
            {"prompt": "missing boundary", "chosen": "a", "rejected": "b"},
            {"prompt": prompt, "chosen": "", "rejected": "b"},
        ]
        kept, stats = clean_dpo.clean_rows(rows, sample_limit=2)
        self.assertEqual(stats["input_rows"], 6)
        self.assertEqual(stats["kept_rows"], 1)
        self.assertEqual(stats["dropped_by_reason"]["equal_chosen_rejected"], 1)
        self.assertEqual(stats["dropped_by_reason"]["degenerate_rejected_repetition"], 1)
        self.assertEqual(stats["dropped_by_reason"]["rejected_is_chosen_prefix"], 1)
        self.assertEqual(stats["dropped_by_reason"]["prompt_missing_response_boundary"], 1)
        self.assertEqual(stats["dropped_by_reason"]["empty_field"], 1)
        self.assertEqual(stats["chosen_truncated_rows"], 1)
        # Original chosen fields in the kept records are stripped/truncated strings.
        self.assertEqual(kept[0]["chosen"], "fn ok() {\n    let x = 1;\n}")
        self.assertEqual(kept[0]["rejected"], "return 1;")
        self.assertEqual(len(kept), 1)

    def test_cli_dry_run_writes_nothing_and_output_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "prefs.jsonl"
            records = [
                {"prompt": "### Instruction:\nx\n\n### Response:\n", "chosen": "a", "rejected": "b"}
            ]
            source.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            before = hashlib.sha256(source.read_bytes()).hexdigest()
            dry = subprocess.run(
                [sys.executable, str(Path(__file__).parent / "clean_dpo.py"), "--input", str(source), "--dry-run"],
                capture_output=True,
                text=True,
                check=True,
            )
            stats = json.loads(dry.stdout)
            self.assertEqual(stats["kept_rows"], 1)
            self.assertIsNone(stats["output"])
            self.assertEqual(list(root.iterdir()), [source])

            first = subprocess.run(
                [sys.executable, str(Path(__file__).parent / "clean_dpo.py"), "--input", str(source)],
                capture_output=True,
                text=True,
                check=True,
            )
            first_stats = json.loads(first.stdout)
            out1 = Path(first_stats["output"])
            self.assertEqual(out1.name, "dpo_cleaned.jsonl")
            self.assertTrue(out1.is_file())
            second = subprocess.run(
                [sys.executable, str(Path(__file__).parent / "clean_dpo.py"), "--input", str(source)],
                capture_output=True,
                text=True,
                check=True,
            )
            out2 = Path(json.loads(second.stdout)["output"])
            self.assertEqual(out2.name, "dpo_cleaned_001.jsonl")
            self.assertTrue(out2.is_file())

            refused = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).parent / "clean_dpo.py"),
                    "--input",
                    str(source),
                    "--output",
                    str(source),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(refused.returncode, 0)
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), before)


if __name__ == "__main__":
    unittest.main()
