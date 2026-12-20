use std::{error::Error, path::PathBuf};

use octox::models::release::{export_release_package, verify_release_package};

type AppResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

fn value(args: &mut impl Iterator<Item = String>, option: &str) -> AppResult<String> {
    args.next()
        .ok_or_else(|| format!("missing value for {option}").into())
}

fn usage() {
    println!(
        "Usage:\n  octox_package export --checkpoint DIR --tokenizer FILE --output DIR\n  \
         octox_package verify --package DIR"
    );
}

fn run() -> AppResult<()> {
    let mut args = std::env::args().skip(1);
    let Some(command) = args.next() else {
        usage();
        return Err("missing command".into());
    };
    if command == "--help" || command == "-h" {
        usage();
        return Ok(());
    }
    match command.as_str() {
        "export" => {
            let mut checkpoint = None;
            let mut tokenizer = None;
            let mut output = None;
            while let Some(option) = args.next() {
                let argument = PathBuf::from(value(&mut args, &option)?);
                match option.as_str() {
                    "--checkpoint" => checkpoint = Some(argument),
                    "--tokenizer" => tokenizer = Some(argument),
                    "--output" => output = Some(argument),
                    _ => return Err(format!("unknown option: {option}").into()),
                }
            }
            let checkpoint = checkpoint.ok_or("missing --checkpoint")?;
            let tokenizer = tokenizer.ok_or("missing --tokenizer")?;
            let output = output.ok_or("missing --output")?;
            let manifest = export_release_package(checkpoint, tokenizer, &output)?;
            let model_bytes = std::fs::metadata(output.join(&manifest.model_file))?.len();
            let tokenizer_bytes = std::fs::metadata(output.join(&manifest.tokenizer_file))?.len();
            let manifest_bytes = std::fs::metadata(output.join("release.json"))?.len();
            println!("Exported inference package: {}", output.display());
            println!("Model: {model_bytes} bytes");
            println!("Tokenizer: {tokenizer_bytes} bytes");
            println!("Manifest: {manifest_bytes} bytes");
            println!(
                "Total: {} bytes",
                model_bytes + tokenizer_bytes + manifest_bytes
            );
            println!("Model SHA-256: {}", manifest.model_sha256);
            println!("Tokenizer SHA-256: {}", manifest.tokenizer_sha256);
        }
        "verify" => {
            let mut package = None;
            while let Some(option) = args.next() {
                let argument = PathBuf::from(value(&mut args, &option)?);
                match option.as_str() {
                    "--package" => package = Some(argument),
                    _ => return Err(format!("unknown option: {option}").into()),
                }
            }
            let package = package.ok_or("missing --package")?;
            let release = verify_release_package(&package)?;
            let total_bytes = [
                release.manifest.model_file.as_str(),
                release.manifest.tokenizer_file.as_str(),
                "release.json",
            ]
            .iter()
            .map(|name| std::fs::metadata(package.join(name)).map(|metadata| metadata.len()))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .sum::<u64>();
            println!(
                "Verified inference package: {}",
                release.artifact_dir.display()
            );
            println!("Checkpoint: {}", release.manifest.checkpoint_identity);
            println!(
                "Tokenizer vocabulary: {}",
                release.tokenizer.get_vocab_size(true)
            );
            println!("Total package bytes: {total_bytes}");
            println!("Checksums, model configuration, and special token IDs: OK");
        }
        _ => {
            usage();
            return Err(format!("unknown command: {command}").into());
        }
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("octox_package failed: {error}");
        std::process::exit(1);
    }
}
