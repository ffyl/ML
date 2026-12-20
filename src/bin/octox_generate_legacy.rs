use std::{
    error::Error,
    fs::{self, OpenOptions},
    io::BufWriter,
    path::PathBuf,
};

use burn::prelude::*;
use octox::{
    data::wiki::{load_manifest, load_tokenizer},
    models::generation::load_inference_checkpoint,
};

type AppResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

#[derive(Debug)]
struct Options {
    checkpoint_dir: PathBuf,
    data_dir: PathBuf,
    prompts: Vec<String>,
    max_new_tokens: usize,
    output: PathBuf,
}

fn parse_options() -> AppResult<Options> {
    let mut options = Options {
        checkpoint_dir: PathBuf::from("target/octox_wiki_pilot_run_001/checkpoint-000500"),
        data_dir: PathBuf::from("data/processed/wiki_en"),
        prompts: Vec::new(),
        max_new_tokens: 24,
        output: PathBuf::from("target/stage7_generation_samples.json"),
    };
    let mut args = std::env::args().skip(1);
    while let Some(argument) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {argument}"))?;
        match argument.as_str() {
            "--checkpoint" => options.checkpoint_dir = PathBuf::from(value),
            "--data-dir" => options.data_dir = PathBuf::from(value),
            "--prompt" => options.prompts.push(value),
            "--max-new-tokens" => options.max_new_tokens = value.parse()?,
            "--output" => options.output = PathBuf::from(value),
            _ => return Err(format!("unknown option: {argument}").into()),
        }
    }
    if options.prompts.is_empty() {
        options.prompts = vec![
            "The history of the Roman Empire".to_owned(),
            "In the early 20th century, scientists".to_owned(),
            "The process of photosynthesis".to_owned(),
        ];
    }
    if options.max_new_tokens == 0 {
        return Err("max_new_tokens must be positive".into());
    }
    Ok(options)
}

fn run() -> AppResult<()> {
    let options = parse_options()?;
    let checkpoint_dir = options.checkpoint_dir.canonicalize()?;
    let manifest = load_manifest(&options.data_dir)?;
    let manifest_sha256 = fs::read_to_string(options.data_dir.join("manifest.sha256"))?
        .trim()
        .to_owned();
    let tokenizer = load_tokenizer(&options.data_dir, &manifest)?;
    let device = Device::cuda(0);
    let checkpoint = load_inference_checkpoint(&checkpoint_dir, &device)?;
    checkpoint.validate_dataset(&manifest, &manifest_sha256)?;
    if tokenizer.get_vocab_size(true) != checkpoint.run.vocab_size {
        return Err("loaded tokenizer vocabulary does not match the checkpoint".into());
    }
    let run_path = checkpoint
        .checkpoint_dir
        .parent()
        .ok_or("checkpoint directory has no run directory")?
        .join("run.json");
    let mut samples = Vec::with_capacity(options.prompts.len());
    for prompt in &options.prompts {
        let generation = octox::models::generation::greedy_generate(
            &checkpoint.model,
            &tokenizer,
            prompt,
            options.max_new_tokens,
            checkpoint.run.sequence_length,
            manifest.special_tokens.pad,
            manifest.special_tokens.bos,
            manifest.special_tokens.eos,
            &device,
        )?;
        samples.push(serde_json::json!({
            "prompt": prompt,
            "generated_text": generation.text,
            "generated_token_ids": generation.token_ids,
            "stopped_on_eos": generation.stopped_on_eos,
        }));
    }

    let report = serde_json::json!({
        "checkpoint_dir": checkpoint.checkpoint_dir,
        "checkpoint_identity": checkpoint.checkpoint_identity,
        "checkpoint_step": checkpoint.checkpoint_step,
        "model_sha256": checkpoint.model_sha256,
        "run_config": run_path,
        "manifest_sha256": manifest_sha256,
        "tokenizer_sha256": manifest.tokenizer_sha256,
        "tokenizer_association": "verified against the checksum-verified dataset manifest",
        "decoding": {
            "strategy": "greedy",
            "max_new_tokens": options.max_new_tokens,
            "pad_token_id": manifest.special_tokens.pad,
            "bos_token_id": manifest.special_tokens.bos,
            "eos_token_id": manifest.special_tokens.eos,
            "autodiff": false
        },
        "samples": samples,
    });
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&options.output)?;
    serde_json::to_writer_pretty(BufWriter::new(file), &report)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("octox_generate_legacy failed: {error}");
        std::process::exit(1);
    }
}
