//! Dense low-rank linear projection: y = (x A^T) B^T, W = B A is never materialized.
//!
//! Operands are rounded to BF16 and matrix multiplications accumulate in FP32;
//! the result is cast back to the input dtype so surrounding FP32 code (norms,
//! residuals, loss) remains numerically stable.
use core::fmt;

use burn::module::Param;
use burn::nn::Initializer;
use burn::prelude::*;
use burn::tensor::DType;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LowRankLinearError {
    InvalidDimensions,
    InvalidRank,
    InvalidScale,
    InvalidParameterShape,
}

impl fmt::Display for LowRankLinearError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions => write!(f, "LowRankLinear dimensions must be positive"),
            Self::InvalidRank => write!(
                f,
                "LowRankLinear rank must be in 1..=min(in_features, out_features)"
            ),
            Self::InvalidScale => write!(f, "LowRankLinear std_scale must be finite and positive"),
            Self::InvalidParameterShape => write!(f, "LowRankLinear parameter shapes are invalid"),
        }
    }
}

impl std::error::Error for LowRankLinearError {}

/// Trainable factorized projection with A:[rank, in_features] and
/// B:[out_features, rank]. The dense matrix B*A is never constructed.
#[derive(Module, Debug)]
pub struct LowRankLinearModule {
    pub a: Param<Tensor<2>>,
    pub b: Param<Tensor<2>>,
    #[module(skip)]
    pub in_features: usize,
    #[module(skip)]
    pub out_features: usize,
    #[module(skip)]
    pub rank: usize,
}

impl LowRankLinearModule {
    pub fn new(
        in_features: usize,
        out_features: usize,
        rank: usize,
        device: &Device,
    ) -> Result<Self, LowRankLinearError> {
        Self::with_scale(in_features, out_features, rank, 1.0, device)
    }

    pub fn with_scale(
        in_features: usize,
        out_features: usize,
        rank: usize,
        std_scale: f64,
        device: &Device,
    ) -> Result<Self, LowRankLinearError> {
        if in_features == 0 || out_features == 0 {
            return Err(LowRankLinearError::InvalidDimensions);
        }
        if rank == 0 || rank > in_features.min(out_features) {
            return Err(LowRankLinearError::InvalidRank);
        }
        if !std_scale.is_finite() || std_scale <= 0.0 {
            return Err(LowRankLinearError::InvalidScale);
        }

        // Match reference/python/lm_compare.py: Var(A)=1/d_in and
        // Var(B)=std_scale^2/rank, giving Var(B*A)=std_scale^2/d_in.
        let a = Initializer::Normal {
            mean: 0.0,
            std: 1.0 / (in_features as f64).sqrt(),
        }
        .init([rank, in_features], device);
        let b = Initializer::Normal {
            mean: 0.0,
            std: std_scale / (rank as f64).sqrt(),
        }
        .init([out_features, rank], device);

        Ok(Self {
            a,
            b,
            in_features,
            out_features,
            rank,
        })
    }

    pub fn parameter_count(&self) -> usize {
        self.rank * (self.in_features + self.out_features)
    }

    /// BF16 operands, FP32 accumulation/downcast, result cast to input dtype.
    pub fn forward(&self, input: Tensor<2>) -> Result<Tensor<2>, LowRankLinearError> {
        let [batch, in_features] = input.dims();
        if batch == 0 || in_features != self.in_features {
            return Err(LowRankLinearError::InvalidDimensions);
        }
        if self.a.val().dims() != [self.rank, self.in_features]
            || self.b.val().dims() != [self.out_features, self.rank]
        {
            return Err(LowRankLinearError::InvalidParameterShape);
        }

        let input_dtype = input.dtype();
        let input_bf16 = input.cast(DType::BF16);
        let a_bf16 = self.a.val().cast(DType::BF16);
        let b_bf16 = self.b.val().cast(DType::BF16);

        // Two GEMMs in BF16; each product is accumulated/output in FP32 before
        // being rounded to BF16 for the next GEMM. The factorized form is kept:
        // the dense [out_features, in_features] matrix is never allocated.
        let hidden = input_bf16.matmul(a_bf16.transpose()).cast(DType::F32);
        let output = hidden
            .cast(DType::BF16)
            .matmul(b_bf16.transpose())
            .cast(DType::F32);
        if output.dtype() == input_dtype {
            Ok(output)
        } else {
            Ok(output.cast(input_dtype))
        }
    }

    /// Projects into three equal contiguous output slices: the first GEMM is
    /// shared, then B is split into three row blocks. For fused QKV this gives
    /// the same result as one wide GEMM followed by slicing, without creating
    /// a full `[tokens, 3*d_model]` zeros buffer per slice in backward.
    pub fn forward_three_parts(
        &self,
        input: Tensor<2>,
    ) -> Result<[Tensor<2>; 3], LowRankLinearError> {
        let [batch, in_features] = input.dims();
        if batch == 0 || in_features != self.in_features || self.out_features % 3 != 0 {
            return Err(LowRankLinearError::InvalidDimensions);
        }
        if self.a.val().dims() != [self.rank, self.in_features]
            || self.b.val().dims() != [self.out_features, self.rank]
        {
            return Err(LowRankLinearError::InvalidParameterShape);
        }

        let part_features = self.out_features / 3;
        let input_dtype = input.dtype();
        let input_bf16 = input.cast(DType::BF16);
        let a_bf16 = self.a.val().cast(DType::BF16);
        let b_bf16 = self.b.val().cast(DType::BF16);

        let hidden = input_bf16
            .matmul(a_bf16.transpose())
            .cast(DType::F32)
            .cast(DType::BF16);
        let project = |part: usize| {
            let start = part * part_features;
            let b_part = b_bf16
                .clone()
                .slice([start..start + part_features, 0..self.rank]);
            let output = hidden.clone().matmul(b_part.transpose()).cast(DType::F32);
            if output.dtype() == input_dtype {
                output
            } else {
                output.cast(input_dtype)
            }
        };
        Ok([project(0), project(1), project(2)])
    }

    /// Projects into three equal parts split into aligned sequence blocks.
    /// `input` is `[batch * seq_len, in_features]` in batch-major token order;
    /// each returned block is `[batch * block_len, out_features / 3]` in BF16
    /// (the native precision of the projection GEMM) for block attention.
    /// Slicing only happens on the small rank-sized hidden tensor, so backward
    /// never allocates full `[batch, heads, seq, head_dim]` zeros buffers for
    /// Q/K/V.
    pub fn forward_three_parts_blocks(
        &self,
        input: Tensor<2>,
        batch: usize,
        seq_len: usize,
        block_size: usize,
    ) -> Result<[Vec<Tensor<2>>; 3], LowRankLinearError> {
        let [tokens, in_features] = input.dims();
        if batch == 0
            || seq_len == 0
            || block_size == 0
            || tokens != batch * seq_len
            || in_features != self.in_features
            || self.out_features % 3 != 0
        {
            return Err(LowRankLinearError::InvalidDimensions);
        }
        if self.a.val().dims() != [self.rank, self.in_features]
            || self.b.val().dims() != [self.out_features, self.rank]
        {
            return Err(LowRankLinearError::InvalidParameterShape);
        }

        let part_features = self.out_features / 3;
        let input_bf16 = input.cast(DType::BF16);
        let a_bf16 = self.a.val().cast(DType::BF16);
        let b_bf16 = self.b.val().cast(DType::BF16);

        let hidden = input_bf16
            .matmul(a_bf16.transpose())
            .cast(DType::F32)
            .cast(DType::BF16)
            .reshape([batch, seq_len, self.rank]);
        let b_parts = [0usize, 1, 2].map(|part| {
            let start = part * part_features;
            b_bf16
                .clone()
                .slice([start..start + part_features, 0..self.rank])
                .transpose()
        });

        let mut parts: [Vec<Tensor<2>>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut block_start = 0usize;
        while block_start < seq_len {
            let block_end = (block_start + block_size).min(seq_len);
            let block_len = block_end - block_start;
            let hidden_block = hidden
                .clone()
                .slice([0..batch, block_start..block_end, 0..self.rank])
                .reshape([batch * block_len, self.rank]);
            for (part, b_part) in b_parts.iter().enumerate() {
                let output = hidden_block.clone().matmul(b_part.clone());
                parts[part].push(output);
            }
            block_start = block_end;
        }
        Ok(parts)
    }
}
