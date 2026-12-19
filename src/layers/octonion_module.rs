use core::fmt;

use burn::module::Param;
use burn::nn::Initializer;
use burn::prelude::*;

use super::octonion_cubecl::{OctonionKernelError, octonion_forward_cuda_autodiff};

#[derive(Debug, PartialEq, Eq)]
pub enum OctonionLinearModuleError {
    InvalidDimensions,
    InvalidWeightsShape,
    Kernel(OctonionKernelError),
}

impl fmt::Display for OctonionLinearModuleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions => {
                write!(
                    f,
                    "OctonionLinear dimensions must be positive multiples of 8"
                )
            }
            Self::InvalidWeightsShape => {
                write!(
                    f,
                    "OctonionLinear weights must have shape [8, out_groups, in_groups]"
                )
            }
            Self::Kernel(error) => write!(f, "Octonion CUDA operation failed: {error}"),
        }
    }
}

impl std::error::Error for OctonionLinearModuleError {}

impl From<OctonionKernelError> for OctonionLinearModuleError {
    fn from(error: OctonionKernelError) -> Self {
        Self::Kernel(error)
    }
}

#[derive(Module, Debug)]
pub struct OctonionLinearModule {
    pub weights: Param<Tensor<3>>,
    #[module(skip)]
    pub in_groups: usize,
    #[module(skip)]
    pub out_groups: usize,
}

impl OctonionLinearModule {
    pub fn new(
        in_features: usize,
        out_features: usize,
        device: &Device,
    ) -> Result<Self, OctonionLinearModuleError> {
        if in_features == 0 || out_features == 0 || in_features % 8 != 0 || out_features % 8 != 0 {
            return Err(OctonionLinearModuleError::InvalidDimensions);
        }

        let in_groups = in_features / 8;
        let out_groups = out_features / 8;
        let limit = 1.0 / (in_features as f64).sqrt();
        let weights = Initializer::Uniform {
            min: -limit,
            max: limit,
        }
        .init([8, out_groups, in_groups], device);

        Ok(Self {
            weights,
            in_groups,
            out_groups,
        })
    }

    pub fn forward(&self, input: Tensor<2>) -> Result<Tensor<2>, OctonionLinearModuleError> {
        let [batch, in_features] = input.dims();
        if batch == 0 || in_features != self.in_groups * 8 {
            return Err(OctonionLinearModuleError::Kernel(
                OctonionKernelError::InvalidShape,
            ));
        }

        let weights = self.weights.val();
        if weights.dims() != [8, self.out_groups, self.in_groups] {
            return Err(OctonionLinearModuleError::InvalidWeightsShape);
        }

        Ok(octonion_forward_cuda_autodiff(input, weights)?)
    }
}
