use std::{error::Error, fs::OpenOptions, io::BufWriter, path::PathBuf};

use burn::prelude::Device;
use octox::models::{generation::greedy_generate, release::load_release_package};

type AppResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

struct Options {
    package: PathBuf,
    prompts: Vec<String>,
    max_new_tokens: usize,
    output: Option<PathBuf>,
}

fn parse_options() -> AppResult<Options> {
    let mut package = None;
    let mut prompts = Vec::new();
    let mut max_new_tokens = 24usize;
    let mut output = None;
    let mut args = std::env::args().skip(1);
    while let Some(option) = args.next() {
        if option == "--help" || option == "-h" {
            println!(
                "Usage: octox_generate --package DIR [--prompt TEXT] \
                 [--max-new-tokens N] [--output JSON]"
            );
            std::process::exit(0);
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {option}"))?;
        match option.as_str() {
            "--package" => package = Some(PathBuf::from(value)),
            "--prompt" => prompts.push(value),
            "--max-new-tokens" => max_new_tokens = value.parse()?,
            "--output" => output = Some(PathBuf::from(value)),
            _ => return Err(format!("unknown option: {option}").into()),
        }
    }
    if max_new_tokens == 0 {
        return Err("max_new_tokens must be positive".into());
    }
    if prompts.is_empty() {
        prompts.push("The history of the Roman Empire".to_owned());
    }
    Ok(Options {
        package: package.ok_or("missing --package")?,
        prompts,
        max_new_tokens,
        output,
    })
}

fn run() -> AppResult<()> {
    let options = parse_options()?;
    let device = Device::cuda(0);
    let release = load_release_package(&options.package, &device)?;
    let mut samples = Vec::with_capacity(options.prompts.len());
    for prompt in &options.prompts {
        let generation = greedy_generate(
            &release.model,
            &release.tokenizer,
            prompt,
            options.max_new_tokens,
            release.manifest.run.sequence_length,
            release.manifest.pad_token_id,
            release.manifest.bos_token_id,
            release.manifest.eos_token_id,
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
        "artifact_dir": release.artifact_dir,
        "artifact_format_version": release.manifest.format_version,
        "checkpoint_identity": release.manifest.checkpoint_identity,
        "checkpoint_step": release.manifest.checkpoint_step,
        "model_sha256": release.manifest.model_sha256,
        "tokenizer_sha256": release.manifest.tokenizer_sha256,
        "decoding": {
            "strategy": "greedy",
            "max_new_tokens": options.max_new_tokens,
            "pad_token_id": release.manifest.pad_token_id,
            "bos_token_id": release.manifest.bos_token_id,
            "eos_token_id": release.manifest.eos_token_id,
            "autodiff": false
        },
        "samples": samples,
    });
    if let Some(output) = options.output {
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(output)?;
        serde_json::to_writer_pretty(BufWriter::new(file), &report)?;
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("octox_generate failed: {error}");
        std::process::exit(1);
    }
}
