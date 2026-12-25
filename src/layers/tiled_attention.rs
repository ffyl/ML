//! FlashAttention-style tiled causal attention with online softmax.
//!
//! Query and key/value sequences are processed in bounded tiles so the full
//! `[batch, heads, seq, seq]` score matrix is never materialized. The optional
//! `query_start` offset allows the same kernel to consume a KV cache: query
//! row `i` represents absolute position `query_start + i` and attends to keys
//! `0..=query_start+i`.
//!
//! [`tiled_causal_attention_blocks`] is the uncached training variant: Q/K/V
//! blocks are projected independently so attention never slices them along the
//! sequence dimension inside autodiff.

use burn::prelude::*;
use burn::tensor::{DType, Int};

/// Default query/key tile size. 128 cuts the number of tile iterations and
/// kernel launches by roughly 3.5x at sequence length 512 while keeping tile
/// score buffers small enough for 8 GiB GPUs.
pub const TILED_ATTENTION_BLOCK_SIZE: usize = 128;

/// Tiled causal scaled dot-product attention.
///
/// `query` is `[batch, heads, tq, head_dim]`; `key`/`value` are
/// `[batch, heads, kv_len, head_dim]` where `kv_len >= query_start + tq`.
pub fn tiled_causal_attention(
    query: Tensor<4>,
    key: Tensor<4>,
    value: Tensor<4>,
    query_start: usize,
    block_size: usize,
) -> Tensor<4> {
    tiled_causal_attention_with_mask(query, key, value, query_start, block_size, None)
}

/// Same as [`tiled_causal_attention`] but additionally applies an arbitrary
/// additive attention bias `[batch, heads, tq, kv_len]` (e.g. a custom mask).
pub fn tiled_causal_attention_with_mask(
    query: Tensor<4>,
    key: Tensor<4>,
    value: Tensor<4>,
    query_start: usize,
    block_size: usize,
    attention_bias: Option<Tensor<4>>,
) -> Tensor<4> {
    let [batch, heads, tq, head_dim] = query.dims();
    let [kb, kh, kv_len, kd] = key.dims();
    assert_eq!([batch, heads, head_dim], [kb, kh, kd]);
    assert_eq!(value.dims(), [batch, heads, kv_len, head_dim]);
    assert!(block_size > 0);
    if tq == 0 {
        return Tensor::zeros([batch, heads, 0, head_dim], &query.device());
    }

    let device = query.device();
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    // BF16 Q/K/V use BF16 tensor-core matmuls with FP32 softmax/accumulator,
    // matching `tiled_causal_attention_blocks`. FP32 inputs keep the FP32 path.
    let bf16_operands = query.dtype() == DType::BF16;

    // `query`/`key`/`value` arrive transposed from token-major projections
    // (`[B, S, H, D]` swapped to `[B, H, S, D]`), which is HighlyPermuted for
    // the batched matmuls: every tile copied its operands inside the matmul
    // kernel path. A rank-collapsing reshape forces one contiguous copy per
    // tensor; tiles then slice contiguous storage, and their transposes stay
    // MildlyPermuted without copies.
    let key = materialize_matrix_batch(key);
    let value = materialize_matrix_batch(value);

    // Slice K/V into tiles once per attention call and reuse the tiles across
    // query blocks. Slicing inside the query loop created up to 20 duplicate
    // tile tensors per layer; in autodiff every slice also retained its own
    // input and zero-initialized a full-sized buffer during backward.
    let max_k_end = kv_len.min(query_start + tq);
    let mut key_tiles = Vec::new();
    let mut value_tiles = Vec::new();
    let mut ones_tiles = Vec::new();
    let mut tile_start = 0usize;
    while tile_start < max_k_end {
        let tile_end = (tile_start + block_size).min(max_k_end);
        key_tiles.push(
            key.clone()
                .slice([0..batch, 0..heads, tile_start..tile_end, 0..head_dim]),
        );
        value_tiles.push(value.clone().slice([
            0..batch,
            0..heads,
            tile_start..tile_end,
            0..head_dim,
        ]));
        // Constant ones column used to compute the softmax row sum through a
        // matmul. Burn's `sum_dim` backward materializes a full ones buffer
        // plus a multiply; a matmul with an untracked ones column only needs
        // one small gemm backward.
        ones_tiles.push(Tensor::<4>::ones(
            [batch, heads, tile_end - tile_start, 1],
            &device,
        ));
        tile_start = tile_end;
    }

    let mut outputs = Vec::new();
    let mut q0 = 0usize;
    while q0 < tq {
        let q1 = (q0 + block_size).min(tq);
        let qb = q1 - q0;
        // Fold the softmax scale into Q once per query tile instead of
        // multiplying every score tile (scores are much larger than Q). With
        // BF16 operands the scale is applied after the matmul in FP32 so Q
        // stays unrounded.
        let q_tile = query
            .clone()
            .slice([0..batch, 0..heads, q0..q1, 0..head_dim]);
        let q_tile = if bf16_operands {
            q_tile
        } else {
            q_tile.mul_scalar(scale)
        };

        // Initialize from the first key tile instead of zero/-inf accumulators:
        // this removes the initial fill kernels and the first-tile correction.
        let mut row_max: Option<Tensor<4>> = None;
        let mut row_sum: Option<Tensor<4>> = None;
        let mut accumulator: Option<Tensor<4>> = None;

        // Every query in this tile attends only up to `query_start + q1 - 1`.
        // Skipping the remaining key tiles avoids materializing and retaining
        // fully masked score/probability tensors in the autodiff graph.
        let k_end = kv_len.min(query_start + q1);
        let mut k0 = 0usize;
        let mut tile_index = 0usize;
        while k0 < k_end {
            let k1 = (k0 + block_size).min(k_end);
            let nb = k1 - k0;
            let base_k = &key_tiles[tile_index];
            let base_v = &value_tiles[tile_index];
            let (k_tile, v_tile, ones_tile) = if base_k.dims()[2] == nb {
                (
                    base_k.clone(),
                    base_v.clone(),
                    ones_tiles[tile_index].clone(),
                )
            } else {
                // A query block cut through the last pre-sliced key tile.
                (
                    base_k
                        .clone()
                        .slice([0..batch, 0..heads, 0..nb, 0..head_dim]),
                    base_v
                        .clone()
                        .slice([0..batch, 0..heads, 0..nb, 0..head_dim]),
                    ones_tiles[tile_index]
                        .clone()
                        .slice([0..batch, 0..heads, 0..nb, 0..1]),
                )
            };

            let mut scores = if bf16_operands {
                q_tile
                    .clone()
                    .matmul(k_tile.transpose())
                    .cast(DType::F32)
                    .mul_scalar(scale)
            } else {
                q_tile.clone().matmul(k_tile.transpose())
            };

            // A key tile needs a causal mask only when some of its keys are
            // newer than the first query in this tile. Earlier tiles are
            // entirely visible; later ones are already excluded by `k_end`.
            // The mask itself is kept at [1, 1, qb, nb] and broadcast by
            // `mask_fill` instead of being expanded to every batch/head.
            if k1 - 1 > query_start + q0 {
                let query_positions = Tensor::<1, Int>::arange(
                    (query_start + q0) as i64..(query_start + q1) as i64,
                    &device,
                )
                .reshape([1, 1, qb, 1]);
                let key_positions =
                    Tensor::<1, Int>::arange(k0 as i64..k1 as i64, &device).reshape([1, 1, 1, nb]);
                let causal_mask = key_positions.greater(query_positions);
                scores = scores.mask_fill(causal_mask, f32::NEG_INFINITY);
            }
            if let Some(ref bias) = attention_bias {
                let bias_tile = bias.clone().slice([0..batch, 0..heads, q0..q1, k0..k1]);
                scores = scores + bias_tile;
            }

            // Softmax is invariant to per-row shifts, so the running maximum only
            // stabilizes numerics. Detaching it keeps the exact score gradient
            // while avoiding max_dim's zero/scatter backward buffers.
            let block_max = scores.clone().detach().max_dim(3);
            let probabilities = match row_max.take() {
                None => (scores - block_max.clone()).exp(),
                Some(previous_max) => {
                    let new_max = previous_max.clone().max_pair(block_max);
                    let correction = (previous_max - new_max.clone()).exp();
                    let probabilities = (scores - new_max.clone()).exp();
                    let previous_sum = row_sum.take().expect("row sum is initialized with row max");
                    let previous_accumulator = accumulator
                        .take()
                        .expect("accumulator is initialized with row max");
                    row_sum = Some(
                        previous_sum * correction.clone() + probabilities.clone().matmul(ones_tile),
                    );
                    let pv = if bf16_operands {
                        probabilities
                            .cast(DType::BF16)
                            .matmul(v_tile)
                            .cast(DType::F32)
                    } else {
                        probabilities.matmul(v_tile)
                    };
                    accumulator = Some(previous_accumulator * correction + pv);
                    row_max = Some(new_max);
                    k0 = k1;
                    tile_index += 1;
                    continue;
                }
            };
            row_max = Some(block_max);
            row_sum = Some(probabilities.clone().matmul(ones_tile));
            accumulator = Some(if bf16_operands {
                probabilities
                    .cast(DType::BF16)
                    .matmul(v_tile)
                    .cast(DType::F32)
            } else {
                probabilities.matmul(v_tile)
            });
            k0 = k1;
            tile_index += 1;
        }

        let row_sum = row_sum.expect("query tile always contains at least one key tile");
        let accumulator = accumulator.expect("query tile always contains at least one key tile");
        // Only a fully masked row has zero sum; clamp keeps the division finite
        // without materializing a broadcasted ones tensor and mask.
        let safe_sum = row_sum.clamp_min(f32::MIN_POSITIVE);
        outputs.push(accumulator / safe_sum);
        q0 = q1;
    }

    Tensor::cat(outputs, 2)
}

fn materialize_matrix_batch(tensor: Tensor<4>) -> Tensor<4> {
    let [b, h, s, d] = tensor.dims();
    tensor.reshape([b * h, s, d]).reshape([b, h, s, d])
}

/// Block-input causal attention for the uncached training path.
///
/// `queries`, `keys` and `values` contain aligned sequence blocks of shape
/// `[batch, heads, block_len, head_dim]` (the last block may be shorter). Query
/// block `i` attends to key/value blocks `0..=i`; only the diagonal block needs
/// a causal mask. Because the Q/K/V blocks arrive directly from block-wise
/// projections, no sequence slices are created or differentiated here.
pub fn tiled_causal_attention_blocks(
    queries: Vec<Tensor<4>>,
    keys: Vec<Tensor<4>>,
    values: Vec<Tensor<4>>,
) -> Tensor<4> {
    assert!(!queries.is_empty());
    assert_eq!(queries.len(), keys.len());
    assert_eq!(queries.len(), values.len());
    let [batch, heads, _, head_dim] = queries[0].dims();
    for (index, (query, key)) in queries.iter().zip(keys.iter()).enumerate() {
        assert_eq!(query.dims()[0..2], [batch, heads]);
        assert_eq!(query.dims()[3], head_dim);
        assert_eq!(key.dims()[0..2], [batch, heads]);
        assert_eq!(key.dims()[3], head_dim);
        assert_eq!(values[index].dims(), key.dims());
        assert_eq!(
            query.dims()[2],
            key.dims()[2],
            "query and key block {index} must be aligned"
        );
    }

    let device = queries[0].device();
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    // QKV block projections emit BF16, so the score and PV matmuls run on
    // BF16 tensor cores (FP32 accumulation inside each GEMM) while softmax and
    // the running accumulator stay FP32. FP32 inputs (e.g. standalone tests)
    // keep the original FP32 path.
    let bf16_operands = queries[0].dtype() == DType::BF16;

    // Contiguous per-block copies give the batched score/PV matmuls the same
    // Contiguous/MildlyPermuted layouts as the full-sequence fallback path.
    let keys: Vec<Tensor<4>> = keys
        .into_iter()
        .map(materialize_matrix_batch)
        .collect();
    let values: Vec<Tensor<4>> = values
        .into_iter()
        .map(materialize_matrix_batch)
        .collect();
    let ones_blocks: Vec<Tensor<4>> = keys
        .iter()
        .map(|key| {
            let block_len = key.dims()[2];
            Tensor::<4>::ones([batch, heads, block_len, 1], &device)
        })
        .collect();

    let scores_matmul = |query_block: &Tensor<4>, key_block: &Tensor<4>| {
        if bf16_operands {
            query_block
                .clone()
                .matmul(key_block.clone().transpose())
                .cast(DType::F32)
                .mul_scalar(scale)
        } else {
            query_block
                .clone()
                .mul_scalar(scale)
                .matmul(key_block.clone().transpose())
        }
    };
    let pv_matmul = |probabilities: &Tensor<4>, value_block: &Tensor<4>| {
        if bf16_operands {
            probabilities
                .clone()
                .cast(DType::BF16)
                .matmul(value_block.clone())
                .cast(DType::F32)
        } else {
            probabilities.clone().matmul(value_block.clone())
        }
    };

    let mut outputs = Vec::with_capacity(queries.len());
    let mut position = 0usize;
    for (query_index, query_block) in queries.into_iter().enumerate() {
        let qb = query_block.dims()[2];
        let mut row_max: Option<Tensor<4>> = None;
        let mut row_sum: Option<Tensor<4>> = None;
        let mut accumulator: Option<Tensor<4>> = None;

        for key_index in 0..=query_index {
            let key_block = keys[key_index].clone();
            let value_block = values[key_index].clone();
            let nb = key_block.dims()[2];
            let mut scores = scores_matmul(&query_block, &key_block);
            if key_index == query_index {
                // Both blocks start at the same absolute sequence offset.
                let query_positions = Tensor::<1, Int>::arange(
                    position as i64..(position + qb) as i64,
                    &device,
                )
                .reshape([1, 1, qb, 1]);
                let key_positions = Tensor::<1, Int>::arange(
                    position as i64..(position + nb) as i64,
                    &device,
                )
                .reshape([1, 1, 1, nb]);
                let causal_mask = key_positions.greater(query_positions);
                scores = scores.mask_fill(causal_mask, f32::NEG_INFINITY);
            }

            let block_max = scores.clone().detach().max_dim(3);
            let probabilities = match row_max.take() {
                None => (scores - block_max.clone()).exp(),
                Some(previous_max) => {
                    let new_max = previous_max.clone().max_pair(block_max);
                    let correction = (previous_max - new_max.clone()).exp();
                    let probabilities = (scores - new_max.clone()).exp();
                    let previous_sum = row_sum.take().expect("row sum is initialized with row max");
                    let previous_accumulator = accumulator
                        .take()
                        .expect("accumulator is initialized with row max");
                    row_sum = Some(
                        previous_sum * correction.clone()
                            + probabilities
                                .clone()
                                .matmul(ones_blocks[key_index].clone()),
                    );
                    accumulator = Some(
                        previous_accumulator * correction
                            + pv_matmul(&probabilities, &value_block),
                    );
                    row_max = Some(new_max);
                    continue;
                }
            };
            row_max = Some(block_max);
            row_sum = Some(probabilities.clone().matmul(ones_blocks[key_index].clone()));
            accumulator = Some(pv_matmul(&probabilities, &value_block));
        }

        let row_sum = row_sum.expect("query block always contains at least one key block");
        let accumulator = accumulator.expect("query block always contains at least one key block");
        let safe_sum = row_sum.clamp_min(f32::MIN_POSITIVE);
        outputs.push(accumulator / safe_sum);
        position += qb;
    }

    Tensor::cat(outputs, 2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{TensorData, activation::softmax};

    fn deterministic_values(count: usize, offset: usize) -> Vec<f32> {
        (0..count)
            .map(|index| (((index * 7 + offset * 5) % 17) as f32 - 8.0) / 8.0)
            .collect()
    }

    fn read_f32<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
        tensor
            .into_data()
            .try_to_vec::<f32>()
            .expect("read FP32 tensor")
    }

    fn dense_causal_attention(
        query: Tensor<4>,
        key: Tensor<4>,
        value: Tensor<4>,
        query_start: usize,
    ) -> Tensor<4> {
        let [batch, heads, tq, head_dim] = query.dims();
        let kv_len = key.dims()[2];
        let device = query.device();
        let scores = query
            .matmul(key.transpose())
            .div_scalar((head_dim as f32).sqrt());
        let query_positions =
            Tensor::<1, Int>::arange((query_start) as i64..(query_start + tq) as i64, &device)
                .reshape([1, 1, tq, 1])
                .expand([batch, heads, tq, kv_len]);
        let key_positions = Tensor::<1, Int>::arange(0..kv_len as i64, &device)
            .reshape([1, 1, 1, kv_len])
            .expand([batch, heads, tq, kv_len]);
        let masked = scores.mask_fill(key_positions.greater(query_positions), f32::NEG_INFINITY);
        softmax(masked, 3).matmul(value)
    }

    #[test]
    fn tiled_causal_attention_gradients_match_dense_reference() {
        let device = Device::cuda(0).autodiff();
        let batch = 1;
        let heads = 2;
        let full_len = 11;
        let head_dim = 4;
        let shape = [batch, heads, full_len, head_dim];
        let values = |offset: usize| {
            TensorData::new(
                deterministic_values(batch * heads * full_len * head_dim, offset),
                shape,
            )
        };
        let weights = Tensor::<4>::from_data(values(9), &device);

        let make_inputs = || {
            let query = Tensor::<4>::from_data(values(1), &device).require_grad();
            let key = Tensor::<4>::from_data(values(2), &device).require_grad();
            let value = Tensor::<4>::from_data(values(3), &device).require_grad();
            (query, key, value)
        };
        let gradients = |query: Tensor<4>, key: Tensor<4>, value: Tensor<4>, output: Tensor<4>| {
            let loss = (output * weights.clone()).sum();
            let grads = loss.backward();
            let read = |tensor: Tensor<4>| -> Vec<f32> {
                tensor
                    .grad(&grads)
                    .expect("leaf tensor did not receive a gradient")
                    .into_data()
                    .try_to_vec::<f32>()
                    .expect("read FP32 gradient")
            };
            (read(query), read(key), read(value))
        };
        let max_diff = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max)
        };

        let (query, key, value) = make_inputs();
        let output = dense_causal_attention(query.clone(), key.clone(), value.clone(), 0);
        let expected = gradients(query, key, value, output);
        // Forward parity covers block_size=1 as well; the gradient check starts
        // at 2 because the all-single-element tile case is only used in the
        // forward test.
        for block_size in [2usize, 3, 64, TILED_ATTENTION_BLOCK_SIZE] {
            let (query, key, value) = make_inputs();
            let output =
                tiled_causal_attention(query.clone(), key.clone(), value.clone(), 0, block_size);
            let actual = gradients(query, key, value, output);
            let diffs = [
                max_diff(&actual.0, &expected.0),
                max_diff(&actual.1, &expected.1),
                max_diff(&actual.2, &expected.2),
            ];
            assert!(
                diffs.iter().all(|diff| *diff < 2e-3),
                "block_size={block_size} gradient diffs={diffs:?}"
            );
        }
    }

    fn split_into_blocks(tensor: Tensor<4>, block_size: usize) -> Vec<Tensor<4>> {
        let [batch, heads, seq_len, head_dim] = tensor.dims();
        let mut blocks = Vec::new();
        let mut start = 0usize;
        while start < seq_len {
            let end = (start + block_size).min(seq_len);
            blocks.push(tensor.clone().slice([
                0..batch,
                0..heads,
                start..end,
                0..head_dim,
            ]));
            start = end;
        }
        blocks
    }

    #[test]
    fn block_tiled_attention_matches_dense_reference() {
        let device = Device::cuda(0);
        let batch = 1;
        let heads = 2;
        let full_len = 11;
        let head_dim = 4;
        let make = |offset: usize| {
            Tensor::<4>::from_data(
                TensorData::new(
                    deterministic_values(batch * heads * full_len * head_dim, offset),
                    [batch, heads, full_len, head_dim],
                ),
                &device,
            )
        };
        let query = make(1);
        let key = make(2);
        let value = make(3);
        let expected =
            read_f32(dense_causal_attention(query.clone(), key.clone(), value.clone(), 0));

        for block_size in [1usize, 2, 3, 64, TILED_ATTENTION_BLOCK_SIZE] {
            let actual = tiled_causal_attention_blocks(
                split_into_blocks(query.clone(), block_size),
                split_into_blocks(key.clone(), block_size),
                split_into_blocks(value.clone(), block_size),
            );
            let actual_values = read_f32(actual);
            let max_diff = actual_values
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 2e-3,
                "block_size={block_size} max_diff={max_diff}"
            );
        }
    }

    #[test]
    fn block_tiled_attention_gradients_match_dense_reference() {
        let device = Device::cuda(0).autodiff();
        let batch = 1;
        let heads = 2;
        let full_len = 11;
        let head_dim = 4;
        let values = |offset: usize| {
            TensorData::new(
                deterministic_values(batch * heads * full_len * head_dim, offset),
                [batch, heads, full_len, head_dim],
            )
        };
        let weights = Tensor::<4>::from_data(values(9), &device);

        let make_inputs = || {
            let query = Tensor::<4>::from_data(values(1), &device).require_grad();
            let key = Tensor::<4>::from_data(values(2), &device).require_grad();
            let value = Tensor::<4>::from_data(values(3), &device).require_grad();
            (query, key, value)
        };
        let gradients = |query: Tensor<4>, key: Tensor<4>, value: Tensor<4>, output: Tensor<4>| {
            let loss = (output * weights.clone()).sum();
            let grads = loss.backward();
            let read = |tensor: Tensor<4>| -> Vec<f32> {
                tensor
                    .grad(&grads)
                    .expect("leaf tensor did not receive a gradient")
                    .into_data()
                    .try_to_vec::<f32>()
                    .expect("read FP32 gradient")
            };
            (read(query), read(key), read(value))
        };
        let max_diff = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max)
        };

        let (query, key, value) = make_inputs();
        let output = dense_causal_attention(query.clone(), key.clone(), value.clone(), 0);
        let expected = gradients(query, key, value, output);
        for block_size in [2usize, 3, 64, TILED_ATTENTION_BLOCK_SIZE] {
            let (query, key, value) = make_inputs();
            let output = tiled_causal_attention_blocks(
                split_into_blocks(query.clone(), block_size),
                split_into_blocks(key.clone(), block_size),
                split_into_blocks(value.clone(), block_size),
            );
            let actual = gradients(query, key, value, output);
            let diffs = [
                max_diff(&actual.0, &expected.0),
                max_diff(&actual.1, &expected.1),
                max_diff(&actual.2, &expected.2),
            ];
            assert!(
                diffs.iter().all(|diff| *diff < 2e-3),
                "block_size={block_size} gradient diffs={diffs:?}"
            );
        }
    }

    #[test]
    fn tiled_causal_attention_matches_dense_reference_for_all_tiles_and_query_start() {
        let device = Device::cuda(0);
        let batch = 1;
        let heads = 2;
        let full_len = 11;
        let head_dim = 4;
        let full_q = Tensor::<4>::from_data(
            TensorData::new(
                deterministic_values(batch * heads * full_len * head_dim, 1),
                [batch, heads, full_len, head_dim],
            ),
            &device,
        );
        let key = Tensor::<4>::from_data(
            TensorData::new(
                deterministic_values(batch * heads * full_len * head_dim, 2),
                [batch, heads, full_len, head_dim],
            ),
            &device,
        );
        let value = Tensor::<4>::from_data(
            TensorData::new(
                deterministic_values(batch * heads * full_len * head_dim, 3),
                [batch, heads, full_len, head_dim],
            ),
            &device,
        );

        for (query_start, tq) in [(0usize, full_len), (5, 4)] {
            let query = full_q.clone().slice([
                0..batch,
                0..heads,
                query_start..query_start + tq,
                0..head_dim,
            ]);
            let expected =
                dense_causal_attention(query.clone(), key.clone(), value.clone(), query_start);
            let expected_values = read_f32(expected);
            for block_size in [1usize, 2, 3, 64, TILED_ATTENTION_BLOCK_SIZE] {
                let actual = tiled_causal_attention(
                    query.clone(),
                    key.clone(),
                    value.clone(),
                    query_start,
                    block_size,
                );
                let actual_values = read_f32(actual);
                let max_diff = actual_values
                    .iter()
                    .zip(&expected_values)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                // Block-wise online softmax accumulation in FP32/TF32 order
                // differs slightly from the dense reference.
                assert!(
                    max_diff < 2e-3,
                    "query_start={query_start} block_size={block_size} max_diff={max_diff}"
                );
            }
        }
    }
}
