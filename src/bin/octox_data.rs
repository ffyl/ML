use std::error::Error;
use std::path::PathBuf;

use octox::data::wiki::{
    DatasetSplit, PrepareOptions, load_dataset, load_manifest, prepare_dataset,
};

fn main() -> Result<(), Box<dyn Error + Send + Sync>> {
    let mut args = std::env::args().skip(1);
    let Some(command) = args.next() else {
        print_usage();
        return Err("missing command".into());
    };
    if command == "--help" || command == "-h" {
        print_usage();
        return Ok(());
    }
    if command == "verify" {
        let mut directory = PathBuf::from("data/processed/wiki_en");
        while let Some(option) = args.next() {
            let value = args
                .next()
                .ok_or_else(|| format!("missing value for {option}"))?;
            match option.as_str() {
                "--input" => directory = PathBuf::from(value),
                _ => return Err(format!("unknown option: {option}").into()),
            }
        }
        let manifest = load_manifest(&directory)?;
        for split in [DatasetSplit::Train, DatasetSplit::Validation] {
            let (_, dataset) = load_dataset(&directory, split)?;
            println!(
                "{split:?}: {} documents, {} tokens, {} source records",
                dataset.document_count(),
                dataset.token_count(),
                dataset.source_record_indices().len()
            );
        }
        println!(
            "Verified vocabulary={}, source SHA-256={}",
            manifest.vocabulary_size, manifest.source_sha256
        );
        return Ok(());
    }
    if command != "prepare" && command != "prepare-custom" {
        print_usage();
        return Err(format!("unknown command: {command}").into());
    }

    let custom = command == "prepare-custom";
    let mut source = PathBuf::from("wiki_en_train.txt");
    let mut output = PathBuf::from(if custom {
        "data/processed/octox_mixed"
    } else {
        "data/processed/wiki_en"
    });
    let mut sequence_length = 128usize;
    let mut validation_documents = 900usize;
    let mut split_seed = 20_260_326u64;
    let mut vocabulary_size = 8_192usize;
    while let Some(option) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {option}"))?;
        match option.as_str() {
            "--input" => source = PathBuf::from(value),
            "--output" => output = PathBuf::from(value),
            "--seq-len" => {
                sequence_length = value
                    .parse()
                    .map_err(|e| format!("invalid --seq-len: {e}"))?
            }
            "--validation-docs" if custom => {
                validation_documents = value
                    .parse()
                    .map_err(|e| format!("invalid --validation-docs: {e}"))?
            }
            "--seed" if custom => {
                split_seed = value.parse().map_err(|e| format!("invalid --seed: {e}"))?
            }
            "--vocab-size" if custom => {
                vocabulary_size = value
                    .parse()
                    .map_err(|e| format!("invalid --vocab-size: {e}"))?
            }
            _ => return Err(format!("unknown option for {command}: {option}").into()),
        }
    }

    let options = if custom {
        let mut options = PrepareOptions::production(source, output.clone(), sequence_length);
        options.expected_document_count = None;
        options.validation_documents = validation_documents;
        options.split_seed = split_seed;
        options.vocabulary_size = vocabulary_size;
        options
    } else {
        PrepareOptions::production(source, output.clone(), sequence_length)
    };
    let manifest = prepare_dataset(options)?;
    println!("Prepared corpus at {}", output.display());
    println!(
        "Documents: train={}, validation={}; vocabulary={}",
        manifest.train_document_count, manifest.validation_document_count, manifest.vocabulary_size
    );
    println!(
        "Tokens: train={} content / {} total; validation={} content / {} total",
        manifest.train.content_token_count,
        manifest.train.total_token_count,
        manifest.validation.content_token_count,
        manifest.validation.total_token_count
    );
    println!(
        "Artifacts: tokenizer={} bytes, train={} bytes, validation={} bytes",
        manifest.tokenizer_size_bytes,
        manifest.train.artifact_size_bytes,
        manifest.validation.artifact_size_bytes
    );
    println!(
        "Source SHA-256: {}; manifest SHA-256: {}",
        manifest.source_sha256,
        std::fs::read_to_string(output.join("manifest.sha256"))?.trim()
    );
    Ok(())
}

fn print_usage() {
    println!(
        "Usage:\n  octox_data prepare [--input wiki_en_train.txt] \
         [--output data/processed/wiki_en] [--seq-len 128]\n  \
         octox_data prepare-custom --input corpus.txt --output data/processed/custom \
         [--seq-len 128] [--validation-docs 900] [--vocab-size 8192] [--seed 20260326]\n  \
         octox_data verify [--input data/processed/custom]"
    );
}
