use burn::prelude::*;
use octox::{
    data::wiki::{PrepareOptions, load_manifest, load_tokenizer, prepare_dataset},
    models::{
        generation::{compare_fixed_prompts, decode_human_readable},
        transformer::{LowRankTransformer, LowRankTransformerConfig},
    },
};
use std::path::PathBuf;
use std::sync::OnceLock;

static TEST_DATA_DIR: OnceLock<PathBuf> = OnceLock::new();

fn test_data_dir() -> &'static PathBuf {
    TEST_DATA_DIR.get_or_init(|| {
        let root = std::env::temp_dir().join(format!(
            "octox-stage8a-fixture-{}",
            std::process::id()
        ));
        let output_dir = root.join("processed");
        std::fs::create_dir_all(&root).expect("create Stage 8a fixture directory");
        let source_path = root.join("fixture.txt");
        let mut source = String::new();
        for index in 0..16 {
            source.push_str(&format!(
                "Document {index}: The history of the Roman Empire and photosynthesis in alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu.\n"
            ));
        }
        std::fs::write(&source_path, source).expect("write Stage 8a fixture source");
        prepare_dataset(PrepareOptions {
            source_path,
            output_dir: output_dir.clone(),
            sequence_length: 32,
            validation_documents: 4,
            split_seed: 20_260_326,
            vocabulary_size: 260,
            expected_document_count: Some(16),
        })
        .expect("prepare deterministic Stage 8a fixture");
        output_dir
    })
}

#[test]
fn byte_level_decode_preserves_ids_and_checkpoint_comparison_reuses_prompts() {
    let data_dir = test_data_dir();
    let manifest = load_manifest(data_dir).expect("load verified manifest");
    let tokenizer = load_tokenizer(data_dir, &manifest).expect("load exact tokenizer");
    assert!(tokenizer.get_decoder().is_none());
    let prompt = "The history of the Roman Empire";
    let encoded = tokenizer
        .encode(prompt, false)
        .expect("encode fixed prompt");
    let token_ids = encoded.get_ids().to_vec();
    assert_eq!(
        decode_human_readable(&tokenizer, &token_ids).expect("decode byte-level tokens"),
        prompt
    );
    assert!(tokenizer.get_decoder().is_none());
    assert_eq!(
        tokenizer
            .encode(prompt, false)
            .expect("encode prompt again")
            .get_ids(),
        token_ids
    );

    let device = Device::cuda(0);
    device.seed(8_018);
    let model = LowRankTransformer::new(
        LowRankTransformerConfig {
            vocab_size: manifest.vocabulary_size,
            d_model: 16,
            n_heads: 2,
            seq_len: 64,
            d_ff: 64,
            n_layers: 1,
            pad_token_id: manifest.special_tokens.pad as usize,
            tie_weights: false,
            moe_enabled: false,
            moe_experts: 4,
            moe_start_layer: 0,
        },
        &device,
    )
    .expect("create inference model");
    let prompts = vec![prompt.to_owned(), "Photosynthesis".to_owned()];
    let checkpoints = [
        ("checkpoint-A", &model, 64, "model-sha-a"),
        ("checkpoint-B", &model, 64, "model-sha-b"),
    ];
    let comparisons = compare_fixed_prompts(
        &checkpoints,
        &tokenizer,
        &prompts,
        3,
        manifest.special_tokens.pad,
        manifest.special_tokens.bos,
        manifest.special_tokens.eos,
        &device,
    )
    .expect("compare fixed prompts across checkpoints");

    assert_eq!(comparisons.len(), 2);
    assert_eq!(comparisons[0].samples.len(), prompts.len());
    assert_eq!(comparisons[1].samples.len(), prompts.len());
    for (left, right) in comparisons[0].samples.iter().zip(&comparisons[1].samples) {
        assert_eq!(left.prompt, right.prompt);
        assert_eq!(left.generated_token_ids, right.generated_token_ids);
        assert_eq!(left.generated_text, right.generated_text);
        assert!(!left.generated_text.contains('Ġ'));
        assert!(
            left.generated_token_ids
                .iter()
                .all(|id| *id != manifest.special_tokens.pad)
        );
    }
}
