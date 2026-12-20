//! Dense reference expansion for measuring cuBLAS as an OctonionLinear ceiling.

use burn::backend::cuda::Cuda;
use burn::cubecl;
use burn::cubecl::prelude::{CubeCount, CubeDim, Tensor as CubeTensor, *};
use burn::prelude::{Int, Tensor, TensorData};
use burn::tensor::DType;
use half::f16;

use crate::octonion::octonion_structure;

#[derive(Debug)]
pub enum DenseExpansionError {
    InvalidShape,
    UnsupportedDType,
    Backend(String),
}

impl core::fmt::Display for DenseExpansionError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidShape => write!(f, "invalid compact octonion weight shape"),
            Self::UnsupportedDType => write!(f, "compact weights must use FP32"),
            Self::Backend(error) => write!(f, "CUDA dense expansion failed: {error}"),
        }
    }
}

impl std::error::Error for DenseExpansionError {}

/// Expands compact `[8, out_groups, in_groups]` weights into row-major
/// `[8*out_groups, 8*in_groups]` FP32 weights on CUDA.
pub fn octonion_dense_expand_cuda(weights: Tensor<3>) -> Result<Tensor<2>, DenseExpansionError> {
    let [components, out_groups, in_groups] = weights.dims();
    if components != 8 || out_groups == 0 || in_groups == 0 {
        return Err(DenseExpansionError::InvalidShape);
    }
    if weights.dtype() != DType::F32 {
        return Err(DenseExpansionError::UnsupportedDType);
    }
    let device = weights.device();
    let weights = weights
        .try_into_primitive::<Cuda>()
        .map_err(|error| DenseExpansionError::Backend(format!("{error:?}")))?;
    if weights.meta.is_tiled() {
        return Err(DenseExpansionError::Backend(
            "storage-tiled weights are unsupported".to_owned(),
        ));
    }

    let structure = octonion_structure();
    let mut sign_masks = [0_i32; 8];
    for m in 0..8 {
        for j in 0..8 {
            let k = m ^ j;
            if structure[m][j][k] < 0.0 {
                sign_masks[m] |= 1 << j;
            }
        }
    }
    let signs = Tensor::<1, Int>::from_data(TensorData::new(sign_masks.to_vec(), [8]), &device)
        .try_into_primitive::<Cuda>()
        .map_err(|error| DenseExpansionError::Backend(format!("{error:?}")))?;

    let dense_rows = out_groups
        .checked_mul(8)
        .ok_or(DenseExpansionError::InvalidShape)?;
    let dense_cols = in_groups
        .checked_mul(8)
        .ok_or(DenseExpansionError::InvalidShape)?;
    let len = dense_rows
        .checked_mul(dense_cols)
        .ok_or(DenseExpansionError::InvalidShape)?;
    let output = Tensor::<2>::empty([dense_rows, dense_cols], &device)
        .try_into_primitive::<Cuda>()
        .map_err(|error| DenseExpansionError::Backend(format!("{error:?}")))?;
    let count = u32::try_from(len.div_ceil(256)).map_err(|_| DenseExpansionError::InvalidShape)?;
    octonion_dense_expand_kernel::launch(
        &weights.client,
        CubeCount::Static(count, 1, 1),
        CubeDim::new_1d(256),
        weights.clone().into_tensor_arg(),
        signs.into_tensor_arg(),
        output.clone().into_tensor_arg(),
        in_groups as u32,
        len as u32,
    );
    Ok(Tensor::<2>::from_primitive::<Cuda>(output))
}

/// Contracts an FP16 dense gradient `[8*out_groups, 8*in_groups]` back to
/// compact FP32 octonion gradients `[8, out_groups, in_groups]`.
pub fn octonion_dense_contract_dw_f16_cuda(
    dense_grad: Tensor<2>,
    out_groups: usize,
    in_groups: usize,
) -> Result<Tensor<3>, DenseExpansionError> {
    let [rows, cols] = dense_grad.dims();
    if out_groups == 0
        || in_groups == 0
        || out_groups.checked_mul(8) != Some(rows)
        || in_groups.checked_mul(8) != Some(cols)
    {
        return Err(DenseExpansionError::InvalidShape);
    }
    if dense_grad.dtype() != DType::F16 {
        return Err(DenseExpansionError::UnsupportedDType);
    }
    let device = dense_grad.device();
    let dense_grad = dense_grad
        .try_into_primitive::<Cuda>()
        .map_err(|error| DenseExpansionError::Backend(format!("{error:?}")))?;
    if dense_grad.meta.is_tiled() {
        return Err(DenseExpansionError::Backend(
            "storage-tiled dense gradient is unsupported".to_owned(),
        ));
    }

    let structure = octonion_structure();
    let mut sign_masks = [0_i32; 8];
    for m in 0..8 {
        for j in 0..8 {
            if structure[m][j][m ^ j] < 0.0 {
                sign_masks[m] |= 1 << j;
            }
        }
    }
    let signs = Tensor::<1, Int>::from_data(TensorData::new(sign_masks.to_vec(), [8]), &device)
        .try_into_primitive::<Cuda>()
        .map_err(|error| DenseExpansionError::Backend(format!("{error:?}")))?;
    let out_len = 8usize
        .checked_mul(out_groups)
        .and_then(|value| value.checked_mul(in_groups))
        .ok_or(DenseExpansionError::InvalidShape)?;
    let output = Tensor::<3>::empty([8, out_groups, in_groups], &device)
        .try_into_primitive::<Cuda>()
        .map_err(|error| DenseExpansionError::Backend(format!("{error:?}")))?;
    let cube_count =
        u32::try_from(out_len.div_ceil(256)).map_err(|_| DenseExpansionError::InvalidShape)?;
    octonion_dense_contract_dw_f16_kernel::launch(
        &dense_grad.client,
        CubeCount::Static(cube_count, 1, 1),
        CubeDim::new_1d(256),
        dense_grad.clone().into_tensor_arg(),
        signs.into_tensor_arg(),
        output.clone().into_tensor_arg(),
        in_groups as u32,
        out_groups as u32,
        out_len as u32,
    );
    Ok(Tensor::<3>::from_primitive::<Cuda>(output))
}

#[cube(launch)]
fn octonion_dense_expand_kernel(
    weights: &CubeTensor<f32>,
    sign_masks: &CubeTensor<i32>,
    dense: &mut CubeTensor<f32>,
    in_groups: u32,
    dense_len: u32,
) {
    let index = ABSOLUTE_POS as usize;
    if index < dense_len as usize {
        let dense_cols = in_groups as usize * 8;
        let row = index / dense_cols;
        let col = index % dense_cols;
        let out_group = row / 8;
        let output_component = row % 8;
        let in_group = col / 8;
        let input_component = col % 8;
        let multiplication_component = output_component ^ input_component;
        let mask = sign_masks[multiplication_component] as u32;
        let weight_index = multiplication_component * weights.stride(0)
            + out_group * weights.stride(1)
            + in_group * weights.stride(2);
        let value = weights[weight_index];
        let output_offset = row * dense.stride(0) + col * dense.stride(1);
        dense[output_offset] = if (mask >> input_component as u32) & 1 == 0 {
            value
        } else {
            -value
        };
    }
}

#[cube(launch)]
fn octonion_dense_contract_dw_f16_kernel(
    dense_grad: &CubeTensor<f16>,
    sign_masks: &CubeTensor<i32>,
    compact_grad: &mut CubeTensor<f32>,
    in_groups: u32,
    out_groups: u32,
    compact_len: u32,
) {
    let index = ABSOLUTE_POS as usize;
    if index < compact_len as usize {
        let group_size = out_groups as usize * in_groups as usize;
        let m = index / group_size;
        let rem = index % group_size;
        let out_group = rem / in_groups as usize;
        let in_group = rem % in_groups as usize;
        let sign_mask = sign_masks[m] as u32;
        let mut sum = 0.0f32;
        for j in 0..8usize {
            let output_component = m ^ j;
            let row = out_group * 8 + output_component;
            let col = in_group * 8 + j;
            let value =
                f32::cast_from(dense_grad[row * dense_grad.stride(0) + col * dense_grad.stride(1)]);
            if (sign_mask >> j as u32) & 1 == 0 {
                sum += value;
            } else {
                sum -= value;
            }
        }
        let output_offset = m * compact_grad.stride(0)
            + out_group * compact_grad.stride(1)
            + in_group * compact_grad.stride(2);
        compact_grad[output_offset] = sum;
    }
}
