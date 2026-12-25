//! Offline real-tokenizer audit and context-aware SFT dataset preparation.

use std::error::Error;
use std::path::{Path, PathBuf};

use octox::sft::data_audit::{
    audit_paths, prepare_dataset,
};

type AppResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

fn usage() -> &'static str {
    "Usage:
  octox_sft_data audit --tokenizer FILE --train FILE.jsonl [--validation FILE.jsonl]
      [--contexts 256,512] [--sample-limit 3] [--report FILE.json]
  octox_sft_data prepare --tokenizer FILE --train FILE.jsonl --validation FILE.jsonl
      --output-dir NEW_DIR --context 256|512 [--seed 20261223]
      [--test-percent 5] [--dry-run]

audit   tokenizes every record with the real SFT tokenizer, reports length quantiles,
        context overflow/truncation, split overlap, structure/repetition stats, and
        up to --sample-limit decoded loss-mask examples.
prepare writes a new directory with sft_train.jsonl, sft_validation.jsonl,
        sft_test.jsonl, and manifest.json. It refuses to reuse an existing
        directory and never modifies source files."
}

fn next_value(args: &mut impl Iterator<Item = String>, option: &str) -> AppResult<String> {
    args.next()
        .ok_or_else(|| format!("missing value for {option}").into())
}

fn parse_usize(value: &str, option: &str) -> AppResult<usize> {
    value
        .parse::<usize>()
        .map_err(|error| format!("invalid integer for {option}: {value} ({error})").into())
}

fn parse_contexts(value: &str) -> AppResult<Vec<usize>> {
    let mut contexts = Vec::new();
    for part in value.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let context = parse_usize(trimmed, "--contexts")?;
        if context < 3 {
            return Err("--contexts entries must be >= 3".into());
        }
        if !contexts.contains(&context) {
            contexts.push(context);
        }
    }
    if contexts.is_empty() {
        return Err("--contexts must contain at least one length".into());
    }
    contexts.sort_unstable();
    Ok(contexts)
}

fn write_json_if_requested(
    path: Option<&Path>,
    value: &impl serde::Serialize,
) -> AppResult<()> {
    if let Some(path) = path {
        if path.exists() {
            return Err(format!("report already exists: {} (choose a new name)", path.display()).into());
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_string_pretty(value)?;
        std::fs::write(path, json + "\n")?;
    }
    Ok(())
}

fn run_audit(args: &mut impl Iterator<Item = String>) -> AppResult<()> {
    let mut tokenizer = None::<PathBuf>;
    let mut train = None::<PathBuf>;
    let mut validation = None::<PathBuf>;
    let mut contexts = vec![256usize, 512];
    let mut sample_limit = 3usize;
    let mut report = None::<PathBuf>;
    while let Some(option) = args.next() {
        match option.as_str() {
            "--help" | "-h" => {
                println!("{}", usage());
                return Ok(());
            }
            "--tokenizer" => tokenizer = Some(PathBuf::from(next_value(args, &option)?)),
            "--train" => train = Some(PathBuf::from(next_value(args, &option)?)),
            "--validation" => validation = Some(PathBuf::from(next_value(args, &option)?)),
            "--contexts" => contexts = parse_contexts(&next_value(args, &option)?)?,
            "--sample-limit" => {
                sample_limit = parse_usize(&next_value(args, &option)?, &option)?
            }
            "--report" => report = Some(PathBuf::from(next_value(args, &option)?)),
            other => return Err(format!("unknown option for audit: {other}").into()),
        }
    }
    let tokenizer = tokenizer.ok_or("audit requires --tokenizer")?;
    let train = train.ok_or("audit requires --train")?;
    let report_data = audit_paths(
        &tokenizer,
        &train,
        validation.as_deref(),
        &contexts,
        sample_limit,
    )?;
    write_json_if_requested(report.as_deref(), &report_data)?;
    println!("{}", serde_json::to_string_pretty(&report_data)?);
    Ok(())
}

fn run_prepare(args: &mut impl Iterator<Item = String>) -> AppResult<()> {
    let mut tokenizer = None::<PathBuf>;
    let mut train = None::<PathBuf>;
    let mut validation = None::<PathBuf>;
    let mut output_dir = None::<PathBuf>;
    let mut context = None::<usize>;
    let mut seed = 20_261_223u64;
    let mut test_percent = 5usize;
    let mut dry_run = false;
    while let Some(option) = args.next() {
        match option.as_str() {
            "--help" | "-h" => {
                println!("{}", usage());
                return Ok(());
            }
            "--tokenizer" => tokenizer = Some(PathBuf::from(next_value(args, &option)?)),
            "--train" => train = Some(PathBuf::from(next_value(args, &option)?)),
            "--validation" => validation = Some(PathBuf::from(next_value(args, &option)?)),
            "--output-dir" => output_dir = Some(PathBuf::from(next_value(args, &option)?)),
            "--context" => context = Some(parse_usize(&next_value(args, &option)?, &option)?),
            "--seed" => {
                seed = next_value(args, &option)?
                    .parse::<u64>()
                    .map_err(|error| format!("invalid --seed: {error}"))?
            }
            "--test-percent" => {
                test_percent = parse_usize(&next_value(args, &option)?, &option)?
            }
            "--dry-run" => dry_run = true,
            other => return Err(format!("unknown option for prepare: {other}").into()),
        }
    }
    let tokenizer = tokenizer.ok_or("prepare requires --tokenizer")?;
    let train = train.ok_or("prepare requires --train")?;
    let validation = validation.ok_or("prepare requires --validation")?;
    let output_dir = output_dir.ok_or("prepare requires --output-dir")?;
    let context = context.ok_or("prepare requires --context")?;
    let report = prepare_dataset(
        &tokenizer,
        &train,
        &validation,
        &output_dir,
        context,
        seed,
        test_percent,
        dry_run,
    )?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn main() -> AppResult<()> {
    let mut args = std::env::args().skip(1);
    let Some(command) = args.next() else {
        print!("{}", usage());
        return Err("missing command".into());
    };
    match command.as_str() {
        "audit" => run_audit(&mut args),
        "prepare" => run_prepare(&mut args),
        "--help" | "-h" | "help" => {
            println!("{}", usage());
            Ok(())
        }
        other => Err(format!("unknown command: {other}").into()),
    }
}
