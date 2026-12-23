use burn::prelude::*;
use octox::{
    data::wiki::{load_manifest, load_tokenizer},
    models::{
        generation::{compare_fixed_prompts, decode_human_readable},
        transformer::{OctonionTransformer, OctonionTransformerConfig},
    },
};

// Use the small, versioned pilot fixture committed to the repository. The old
// wiki_en path is not part of the checked-in dataset and made this test fail
// on clean CI checkouts.
const DATA_DIR: &str = "data/octox_rust_pilot_v2/processed";

#[test]
fn byte_level_decode_preserves_ids_and_checkpoint_comparison_reuses_prompts() {
    let manifest = load_manifest(DATA_DIR).expect("load verified manifest");
    let tokenizer = load_tokenizer(DATA_DIR, &manifest).expect("load exact tokenizer");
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
    let model = OctonionTransformer::new(
        OctonionTransformerConfig {
            vocab_size: manifest.vocabulary_size,
            d_model: 16,
            n_heads: 2,
            seq_len: 32,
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
        ("checkpoint-A", &model, 32, "model-sha-a"),
        ("checkpoint-B", &model, 32, "model-sha-b"),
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
