//! Dense low-rank linear baseline: y = x A^T B^T, W = B A is never materialized.
use core::fmt;

use burn::module::Param;
use burn::nn::Initializer;
use burn::prelude::*;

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

        // Two ordinary GEMMs (Tensor Core eligible on supported CUDA dtypes).
        // Keep the factorized form: never allocate the [out_features, in_features] W.
        let hidden = input.matmul(self.a.val().transpose());
        Ok(hidden.matmul(self.b.val().transpose()))
    }
}
