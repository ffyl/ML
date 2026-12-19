use std::{
    error::Error,
    fs::{self, OpenOptions},
    io::{BufWriter, Write},
    path::PathBuf,
};

use burn::prelude::*;
use octox::{
    data::wiki::{load_manifest, load_tokenizer},
    models::generation::{
        CheckpointGenerationComparison, compare_fixed_prompts, load_inference_checkpoint,
    },
};

type AppResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

fn markdown_report(
    comparisons: &[CheckpointGenerationComparison],
    max_new_tokens: usize,
) -> String {
    let mut report = format!(
        "# Greedy checkpoint generation comparison\n\nMax new tokens: {max_new_tokens}\n\n"
    );
    for comparison in comparisons {
        report.push_str(&format!(
            "## {}\n\nModel SHA-256: `{}`\n\n",
            comparison.checkpoint_identity, comparison.model_sha256
        ));
        for sample in &comparison.samples {
            report.push_str(&format!(
                "### Prompt\n\n> {}\n\n### Generated text\n\n> {}\n\nGenerated token IDs: `{:?}`\n\nStopped on EOS: `{}`\n\n",
                sample.prompt.replace('\n', "\n> "),
                sample.generated_text.replace('\n', "\n> "),
                sample.generated_token_ids,
                sample.stopped_on_eos
            ));
        }
    }
    report
}

struct Options {
    checkpoints: Vec<PathBuf>,
    data_dir: PathBuf,
    prompts: Vec<String>,
    max_new_tokens: usize,
    output: PathBuf,
}

fn usage() -> &'static str {
    "usage: octox_wiki_compare --checkpoint DIR --checkpoint DIR \
     [--data-dir PATH] [--prompt TEXT] [--max-new-tokens N] [--output PATH]"
}

fn parse_options() -> AppResult<Options> {
    let mut options = Options {
        checkpoints: Vec::new(),
        data_dir: PathBuf::from("data/processed/wiki_en"),
        prompts: Vec::new(),
        max_new_tokens: 24,
        output: PathBuf::from("target/stage8_generation_comparison.json"),
    };
    let mut args = std::env::args().skip(1);
    while let Some(argument) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {argument}\n{}", usage()))?;
        match argument.as_str() {
            "--checkpoint" => options.checkpoints.push(PathBuf::from(value)),
            "--data-dir" => options.data_dir = PathBuf::from(value),
            "--prompt" => options.prompts.push(value),
            "--max-new-tokens" => options.max_new_tokens = value.parse()?,
            "--output" => options.output = PathBuf::from(value),
            _ => return Err(format!("unknown option: {argument}\n{}", usage()).into()),
        }
    }
    if options.checkpoints.len() < 2 {
        return Err(format!("provide at least two checkpoints\n{}", usage()).into());
    }
    if options.max_new_tokens == 0 {
        return Err("max_new_tokens must be positive".into());
    }
    if options.prompts.is_empty() {
        options.prompts = vec![
            "The history of the Roman Empire".to_owned(),
            "In the early 20th century, scientists".to_owned(),
            "The process of photosynthesis".to_owned(),
        ];
    }
    Ok(options)
}

fn run() -> AppResult<()> {
    let options = parse_options()?;
    let manifest = load_manifest(&options.data_dir)?;
    let manifest_sha256 = fs::read_to_string(options.data_dir.join("manifest.sha256"))?
        .trim()
        .to_owned();
    let tokenizer = load_tokenizer(&options.data_dir, &manifest)?;
    let device = Device::cuda(0);
    let checkpoints = options
        .checkpoints
        .iter()
        .map(|path| {
            let checkpoint = load_inference_checkpoint(path, &device)?;
            checkpoint.validate_dataset(&manifest, &manifest_sha256)?;
            if tokenizer.get_vocab_size(true) != checkpoint.run.vocab_size {
                return Err("loaded tokenizer vocabulary does not match a checkpoint".into());
            }
            Ok(checkpoint)
        })
        .collect::<AppResult<Vec<_>>>()?;
    let checkpoint_refs = checkpoints
        .iter()
        .map(|checkpoint| {
            (
                checkpoint.checkpoint_identity.as_str(),
                &checkpoint.model,
                checkpoint.run.sequence_length,
                checkpoint.model_sha256.as_str(),
            )
        })
        .collect::<Vec<_>>();
    let comparisons = compare_fixed_prompts(
        &checkpoint_refs,
        &tokenizer,
        &options.prompts,
        options.max_new_tokens,
        manifest.special_tokens.pad,
        manifest.special_tokens.bos,
        manifest.special_tokens.eos,
        &device,
    )?;
    let markdown = markdown_report(&comparisons, options.max_new_tokens);
    let report = serde_json::json!({
        "decoding": {
            "strategy": "greedy",
            "max_new_tokens": options.max_new_tokens,
            "pad_token_id": manifest.special_tokens.pad,
            "bos_token_id": manifest.special_tokens.bos,
            "eos_token_id": manifest.special_tokens.eos,
            "autodiff": false
        },
        "checkpoint_verification": checkpoints.iter().map(|checkpoint| serde_json::json!({
            "checkpoint_identity": checkpoint.checkpoint_identity,
            "checkpoint_step": checkpoint.checkpoint_step,
            "model_sha256": checkpoint.model_sha256,
            "model_parameters_finite": true,
            "model_parameter_tensor_count": checkpoint.model_parameter_tensor_count,
            "manifest_sha256": checkpoint.run.manifest_sha256,
            "tokenizer_sha256": checkpoint.run.tokenizer_sha256,
        })).collect::<Vec<_>>(),
        "prompts": options.prompts,
        "comparisons": comparisons,
    });

    if let Some(parent) = options.output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&options.output)?;
    let mut json_writer = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut json_writer, &report)?;
    json_writer.flush()?;
    let markdown_path = options
        .output
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .join("generation_report.md");
    let markdown_file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(markdown_path)?;
    let mut markdown_writer = BufWriter::new(markdown_file);
    markdown_writer.write_all(markdown.as_bytes())?;
    markdown_writer.flush()?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("octox_wiki_compare failed: {error}");
        std::process::exit(1);
    }
}
