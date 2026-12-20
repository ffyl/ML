# OctoX production baseline

This records the preserved Stage 8B checkpoint as the starting point for the production
artifact work. It is an inventory of existing artifacts; it does not claim that they
were rebuilt during this audit.

## Inference model

- Checkpoint: `target/octox_stage8b_5000/checkpoint-005000`
- Architecture: decoder-only, `d_model=128`, 1 layer, 4 heads, `d_ff=512`, sequence 128.
- Vocabulary: 8,192; learned token and position embeddings; independent dense LM head.
- Training: 5,000 updates; best recorded validation loss 5.308568 at step 4800; final
  validation loss 5.313877 at step 5000. The step-4800 checkpoint was not saved.
- `model.bpk`: 8,555,008 bytes; SHA-256
  `6dd81fac8572fe0321f62e0b75665b6c59b8585bfa42066262f88f725d93b18b`.
- `optimizer.bpk`: 17,111,552 bytes. Exclude it from inference distribution.
- `checkpoint.json`: 4,140 bytes. This is training/resume metadata, not yet a release
  manifest.

## Dataset and tokenizer identity

The source corpus is a Hugging Face English Wikipedia dump used as training material; it
does not define the model architecture or intended product domain.

- Dataset manifest SHA-256: `ad3b67506c6fed50d4b06d2a0c5dbefa09dbc1869d54ff65c760ef4228cf15d2`.
- Tokenizer SHA-256: `a54ccf3999e0416d706ec7f13da0ff839a20da24418c13f5b53d724dc7fe5be6`.
- Training artifact SHA-256:
  `3c69d902337020f557efbaa44b517547e41c04d2a9424b222600310e2487c145`.
- Validation artifact SHA-256:
  `825e862fd86333f85d54e032ff8b6027a2cf96588e93df7a2d1ffc73b6c18205`.

## Storage accounting

The architecture count is 2,138,496 FP32 parameters: 8,553,984 payload bytes before
record/container overhead. The model record is 1,024 bytes larger. The Octonion
projections account for 24,576 parameters; equivalent dense projections would add
172,032 FP32 values (688,128 bytes). Estimated dense-projection model record size is
9,243,136 bytes, about 7.4% larger than the current record.

This estimate assumes the same record overhead and FP32 storage. It is a useful scale
estimate, not a separately trained or serialized dense checkpoint. Quantization should
produce much larger savings than replacing the already-small Octonion projection set
alone.

## Existing inference smoke output

The preserved inference output is `target/octox_stage9_inference_smoke.json`. Its prompt
was `The history of the Roman Empire`, the strategy was greedy, and it generated 24
tokens without EOS. The text was repetitive. Use this exact prompt and checkpoint as a
regression sample, while also adding a fixed multi-prompt set before shipping.

## Baseline limitations

- The checkpoint is FP32 and Burn-specific; a stable standalone release artifact format
  has not been established.
- Existing smoke output verifies one CUDA generation path, not CPU support or a broad
  quality threshold.
- There is no measured Rust Dense-vs-Octonion artifact comparison for this checkpoint.
- The historical Python comparisons use a different architecture and storage path.
