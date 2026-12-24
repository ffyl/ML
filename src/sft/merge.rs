//! Merges a LoRA adapter into a LowRank base checkpoint, producing a new
//! independent checkpoint. The original base checkpoint is never modified.
//!
//! For a LowRank projection `y = x A_b^T B_b^T` the LoRA residual is
//! `s * x A_l^T B_l^T` with `s = alpha / rank`. The exact merged projection is
//! obtained by stacking factors:
//! `A_m = [A_b; A_l]`, `B_m = [B_b, s * B_l]`. For fused QKV the separate
//! q/k/v LoRA deltas are embedded as a block-sparse `B` extension, which keeps
//! the result exact without materializing dense `[out, in]` matrices.
//!
//! Octonion base checkpoints are not mergeable into this factorized format;
//! base + adapter inference remains supported for them.

use std::fs;
use std::path::Path;

use burn::module::Param;
use burn::prelude::*;
use burn::tensor::TensorData;

use crate::layers::lowrank_module::LowRankLinearModule;
use crate::models::generation::{InferenceCheckpoint, InferenceRunConfig, load_inference_checkpoint};
use crate::models::transformer::{
    MatrixKernel, MatrixLinearModule, OctonionTransformer, OctonionTransformerConfig,
};

use super::adapter::{AdapterResult, load_lora_adapter};
use super::lora::{LayerLora, LoraLinear};

fn into_f32<const D: usize>(tensor: Tensor<D>) -> Result<Vec<f32>, String> {
    tensor
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|_| "expected FP32 tensor".to_owned())
}

fn make_lowrank(
    a_values: &[f32],
    b_values: &[f32],
    in_features: usize,
    out_features: usize,
    rank: usize,
    device: &Device,
) -> LowRankLinearModule {
    LowRankLinearModule {
        a: Param::from_tensor(Tensor::from_data(
            TensorData::new(a_values.to_vec(), [rank, in_features]),
            device,
        )),
        b: Param::from_tensor(Tensor::from_data(
            TensorData::new(b_values.to_vec(), [out_features, rank]),
            device,
        )),
        in_features,
        out_features,
        rank,
    }
}

/// Copies the base low-rank factors into a wider rank-R pair and appends each
/// delta `(A_delta [r, in], B_delta [out, r])` in consecutive rank columns/rows.
fn merge_factor(
    base: &LowRankLinearModule,
    deltas: &[(Vec<f32>, Vec<f32>, usize)],
    merged_rank: usize,
    device: &Device,
) -> Result<LowRankLinearModule, String> {
    let base_a = into_f32(base.a.val())?;
    let base_b = into_f32(base.b.val())?;
    let in_features = base.in_features;
    let out_features = base.out_features;
    let base_rank = base.rank;
    let mut a = vec![0.0f32; merged_rank * in_features];
    let mut b = vec![0.0f32; out_features * merged_rank];
    if base_a.len() != base_rank * in_features || base_b.len() != out_features * base_rank {
        return Err("base LowRank factor shape mismatch".to_owned());
    }
    a[..base_rank * in_features].copy_from_slice(&base_a);
    for row in 0..out_features {
        let source = &base_b[row * base_rank..(row + 1) * base_rank];
        b[row * merged_rank..row * merged_rank + base_rank].copy_from_slice(source);
    }
    let mut cursor = base_rank;
    for (delta_a, delta_b, delta_rank) in deltas {
        if cursor + delta_rank > merged_rank {
            return Err("merged LowRank rank overflow".to_owned());
        }
        if delta_a.len() != delta_rank * in_features || delta_b.len() != out_features * delta_rank
        {
            return Err("LoRA delta factor shape mismatch".to_owned());
        }
        a[cursor * in_features..(cursor + delta_rank) * in_features].copy_from_slice(delta_a);
        for row in 0..out_features {
            let source = &delta_b[row * delta_rank..(row + 1) * delta_rank];
            b[row * merged_rank + cursor..row * merged_rank + cursor + delta_rank]
                .copy_from_slice(source);
        }
        cursor += delta_rank;
    }
    Ok(make_lowrank(
        &a,
        &b,
        in_features,
        out_features,
        merged_rank,
        device,
    ))
}

fn lora_delta(lora: &LoraLinear) -> Result<(Vec<f32>, Vec<f32>, usize), String> {
    let a = into_f32(lora.a.val())?;
    let mut b = into_f32(lora.b.val())?;
    let scale = lora.scale;
    for value in &mut b {
        *value *= scale;
    }
    Ok((a, b, lora.rank))
}

fn merge_simple_projection(
    base: &MatrixLinearModule,
    lora: Option<&LoraLinear>,
    merged_rank: usize,
    device: &Device,
) -> Result<MatrixLinearModule, String> {
    let base_lowrank = base
        .lowrank
        .as_ref()
        .ok_or("merged checkpoint requires a LowRank base model")?;
    let deltas = match lora {
        Some(lora) => vec![lora_delta(lora)?],
        None => Vec::new(),
    };
    let merged = merge_factor(base_lowrank, &deltas, merged_rank, device)?;
    Ok(MatrixLinearModule {
        octonion: None,
        lowrank: Some(merged),
        matrix_kernel: MatrixKernel::LowRank,
        in_features: base.in_features,
        out_features: base.out_features,
    })
}

fn merge_qkv_projection(
    base: &MatrixLinearModule,
    q: Option<&LoraLinear>,
    k: Option<&LoraLinear>,
    v: Option<&LoraLinear>,
    merged_rank: usize,
    device: &Device,
) -> Result<MatrixLinearModule, String> {
    let base_lowrank = base
        .lowrank
        .as_ref()
        .ok_or("merged checkpoint requires a LowRank base model")?;
    let d_model = base.in_features;
    if base.out_features != 3 * d_model {
        return Err("fused QKV projection has an unexpected output dimension".to_owned());
    }
    let mut deltas = Vec::new();
    for (offset, lora) in [q, k, v].into_iter().enumerate() {
        let Some(lora) = lora else { continue };
        if lora.in_features != d_model || lora.out_features != d_model {
            return Err("QKV LoRA projection dimension mismatch".to_owned());
        }
        let (a, b, rank) = lora_delta(lora)?;
        // Embed B_lora [d, r] into the q/k/v row slice of a full [3d, r] B.
        let mut full_b = vec![0.0f32; 3 * d_model * rank];
        let row_start = offset * d_model;
        for row in 0..d_model {
            let source = &b[row * rank..(row + 1) * rank];
            let target_row = row_start + row;
            full_b[target_row * rank..(target_row + 1) * rank].copy_from_slice(source);
        }
        deltas.push((a, full_b, rank));
    }
    let merged = merge_factor(base_lowrank, &deltas, merged_rank, device)?;
    Ok(MatrixLinearModule {
        octonion: None,
        lowrank: Some(merged),
        matrix_kernel: MatrixKernel::LowRank,
        in_features: base.in_features,
        out_features: base.out_features,
    })
}

pub fn merged_rank_for(base_rank: usize, layer_lora: Option<&LayerLora>, lora_rank: usize) -> usize {
    let qkv_count = layer_lora
        .map(|layer| {
            [&layer.q, &layer.k, &layer.v]
                .into_iter()
                .filter(|slot| slot.is_some())
                .count()
        })
        .unwrap_or(0);
    let other = layer_lora
        .map(|layer| {
            [&layer.o, &layer.ffn_expand, &layer.ffn_contract]
                .into_iter()
                .any(|slot| slot.is_some())
        })
        .unwrap_or(false);
    base_rank + qkv_count.max(usize::from(other)) * lora_rank
}

/// Merges `adapter_dir` into `base_checkpoint_dir` and writes a new checkpoint
/// run directory at `output_dir` with `run.json` and `checkpoint-NNNNNN/model.bpk`.
pub fn merge_adapter_checkpoint(
    base_checkpoint_dir: impl AsRef<Path>,
    adapter_dir: impl AsRef<Path>,
    output_dir: impl AsRef<Path>,
    device: &Device,
) -> AdapterResult<InferenceCheckpoint> {
    let output_dir = output_dir.as_ref();
    if output_dir.exists() {
        return Err(format!(
            "refusing to overwrite existing merged output directory {}",
            output_dir.display()
        )
        .into());
    }
    let base = load_inference_checkpoint(base_checkpoint_dir.as_ref(), device)?;
    if base.run.matrix_kernel != "lowrank" {
        return Err(format!(
            "LoRA merge is only supported for LowRank base checkpoints; base uses matrix kernel '{}'. Base+adapter inference remains supported for Octonion checkpoints.",
            base.run.matrix_kernel
        )
        .into());
    }
    let model_config = OctonionTransformerConfig {
        vocab_size: base.run.vocab_size,
        d_model: base.run.d_model,
        n_heads: base.run.heads,
        seq_len: base.run.sequence_length,
        d_ff: base.run.d_ff,
        n_layers: base.run.layers,
        pad_token_id: base.run.pad_token_id as usize,
        tie_weights: base.run.tie_weights,
        moe_enabled: base.run.moe_enabled,
        moe_experts: base.run.moe_experts,
        moe_start_layer: base.run.moe_start_layer,
    };
    let (adapter, metadata) = load_lora_adapter(adapter_dir.as_ref(), Some(&model_config), device)?;
    metadata.validate_base_identity(
        &base.model_sha256,
        base.run.tokenizer_sha256.as_deref(),
    )?;

    // Uniform merged rank across all projections is required by the model's
    // single lowrank_rank config. Unused delta slots are zero-padded.
    let delta_rank = adapter
        .layers
        .iter()
        .map(|layer| merged_rank_for(0, Some(layer), adapter.config.rank))
        .max()
        .unwrap_or(0)
        .max(1);
    let merged_rank = base.run.lowrank_rank + delta_rank;

    let base_run = base.run.clone();
    let mut merged_model = OctonionTransformer::new_with_matrix_kernel(
        model_config,
        device,
        MatrixKernel::LowRank,
        merged_rank,
    )?;
    let old_model = base.model;
    merged_model.token_embedding = old_model.token_embedding;
    merged_model.position_embedding = old_model.position_embedding;
    merged_model.final_norm = old_model.final_norm;
    merged_model.lm_head = old_model.lm_head;

    for (layer_index, (new_block, old_block)) in merged_model
        .blocks
        .iter_mut()
        .zip(old_model.blocks.into_iter())
        .enumerate()
    {
        let layer_lora = adapter.layer(layer_index);
        new_block.attention_norm = old_block.attention_norm;
        new_block.ffn_norm = old_block.ffn_norm;
        new_block.activation = old_block.activation;
        new_block.moe_router = old_block.moe_router;
        new_block.qkv_projection = merge_qkv_projection(
            &old_block.qkv_projection,
            layer_lora.and_then(|layer| layer.q.as_ref()),
            layer_lora.and_then(|layer| layer.k.as_ref()),
            layer_lora.and_then(|layer| layer.v.as_ref()),
            merged_rank,
            device,
        )?;
        new_block.attention_output = merge_simple_projection(
            &old_block.attention_output,
            layer_lora.and_then(|layer| layer.o.as_ref()),
            merged_rank,
            device,
        )?;
        new_block.ffn_expand = merge_simple_projection(
            &old_block.ffn_expand,
            layer_lora.and_then(|layer| layer.ffn_expand.as_ref()),
            merged_rank,
            device,
        )?;
        new_block.ffn_contract = merge_simple_projection(
            &old_block.ffn_contract,
            layer_lora.and_then(|layer| layer.ffn_contract.as_ref()),
            merged_rank,
            device,
        )?;
        for (new_expert, old_expert) in new_block
            .moe_extra_experts
            .iter_mut()
            .zip(old_block.moe_extra_experts.into_iter())
        {
            new_expert.activation = old_expert.activation;
            new_expert.expand = merge_simple_projection(
                &old_expert.expand,
                layer_lora.and_then(|layer| layer.ffn_expand.as_ref()),
                merged_rank,
                device,
            )?;
            new_expert.contract = merge_simple_projection(
                &old_expert.contract,
                layer_lora.and_then(|layer| layer.ffn_contract.as_ref()),
                merged_rank,
                device,
            )?;
        }
    }

    let mut merged_run: InferenceRunConfig = base_run;
    merged_run.lowrank_rank = merged_rank;
    merged_run.matrix_kernel = "lowrank".to_owned();
    merged_run.model_record_version = 3;

    let parent = output_dir
        .parent()
        .ok_or("merged output path has no parent directory")?;
    let name = output_dir
        .file_name()
        .and_then(|value| value.to_str())
        .ok_or("merged output directory name is not valid UTF-8")?;
    fs::create_dir_all(parent)?;
    let staging = parent.join(format!(".{name}.tmp-{}", std::process::id()));
    if staging.exists() {
        fs::remove_dir_all(&staging)?;
    }
    fs::create_dir(&staging)?;
    let result = (|| -> AdapterResult<()> {
        let checkpoint_name = format!("checkpoint-{:06}", base.checkpoint_step);
        let checkpoint_path = staging.join(&checkpoint_name);
        fs::create_dir(&checkpoint_path)?;
        merged_model
            .clone()
            .save_file(checkpoint_path.join("model.bpk"))?;
        {
            let file = fs::File::create(staging.join("run.json"))?;
            serde_json::to_writer_pretty(std::io::BufWriter::new(file), &merged_run)?;
        }
        fs::rename(&staging, output_dir)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&staging);
    }
    result?;

    // Return an InferenceCheckpoint for the just-written output so callers can
    // immediately verify/use it.
    let checkpoint_dir = output_dir.join(format!("checkpoint-{:06}", base.checkpoint_step));
    load_inference_checkpoint(checkpoint_dir, device)
}
