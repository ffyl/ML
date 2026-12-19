use core::fmt;

use burn::backend::{
    BackendTypes, DispatchKindConversion, GradientCheckpointingStrategy, cuda::Cuda,
};
use burn::cubecl;
use burn::cubecl::prelude::{Tensor as CubeTensor, *};
use burn::prelude::Tensor;
use burn::tensor::DType;
use burn::tensor::DispatchTensor;
use burn_autodiff::{
    Autodiff, NodeId,
    checkpoint::{
        base::Checkpointer,
        strategy::{BalancedCheckpointing, CheckpointStrategy, NoCheckpointing},
    },
    grads::Gradients,
    ops::{Backward, Ops, OpsKind, binary},
};

#[derive(Debug, PartialEq, Eq)]
pub enum OctonionKernelError {
    InvalidShape,
    DeviceMismatch,
    UnsupportedDType(&'static str),
    UnsupportedLayout(&'static str),
    BackendConversion(String),
    AutodiffStrategyMismatch,
    DimensionOverflow,
}

impl fmt::Display for OctonionKernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidShape => write!(f, "invalid OctonionLinear input or weight shape"),
            Self::DeviceMismatch => write!(f, "input and weights must use the same device"),
            Self::UnsupportedDType(name) => write!(f, "{name} must use FP32"),
            Self::UnsupportedLayout(name) => {
                write!(f, "{name} uses an unsupported storage-tiled layout")
            }
            Self::BackendConversion(error) => write!(f, "cannot access raw CUDA tensor: {error}"),
            Self::AutodiffStrategyMismatch => {
                write!(
                    f,
                    "input and weights use different autodiff checkpoint strategies"
                )
            }
            Self::DimensionOverflow => write!(f, "OctonionLinear dimensions exceed CubeCL limits"),
        }
    }
}

impl std::error::Error for OctonionKernelError {}

/// Forward-only CubeCL operation for FP32 CUDA tensors.
///
/// `input` has shape `[batch, 8 * in_groups]`; `weights` has shape
/// `[8, out_groups, in_groups]`.
pub fn octonion_forward_cuda(
    input: Tensor<2>,
    weights: Tensor<3>,
) -> Result<Tensor<2>, OctonionKernelError> {
    octonion_forward_cuda_impl(input, weights, false)
}

/// Forward-only tiled CubeCL operation. The original kernel remains available through
/// [`octonion_forward_cuda`] as the baseline.
pub fn octonion_forward_cuda_tiled(
    input: Tensor<2>,
    weights: Tensor<3>,
) -> Result<Tensor<2>, OctonionKernelError> {
    octonion_forward_cuda_impl(input, weights, true)
}

/// Direct CUDA forward that records an Octonion operation in Burn's autodiff graph.
///
/// Inputs that do not yet have autodiff enabled are promoted to the strategy of the other input.
/// If neither input has autodiff enabled, this is equivalent to [`octonion_forward_cuda`].
pub fn octonion_forward_cuda_autodiff(
    input: Tensor<2>,
    weights: Tensor<3>,
) -> Result<Tensor<2>, OctonionKernelError> {
    let input_strategy = input.gradient_checkpointing_strategy();
    let weights_strategy = weights.gradient_checkpointing_strategy();

    let strategy = match (input_strategy, weights_strategy) {
        (None, None) => return octonion_forward_cuda(input, weights),
        (Some(input), Some(weights)) if input != weights => {
            return Err(OctonionKernelError::AutodiffStrategyMismatch);
        }
        (Some(strategy), _) | (_, Some(strategy)) => strategy,
    };

    match strategy {
        GradientCheckpointingStrategy::Disabled => {
            octonion_forward_cuda_autodiff_impl::<NoCheckpointing>(input, weights, strategy)
        }
        GradientCheckpointingStrategy::Balanced => {
            octonion_forward_cuda_autodiff_impl::<BalancedCheckpointing>(input, weights, strategy)
        }
    }
}

fn octonion_forward_cuda_autodiff_impl<C>(
    input: Tensor<2>,
    weights: Tensor<3>,
    strategy: GradientCheckpointingStrategy,
) -> Result<Tensor<2>, OctonionKernelError>
where
    C: CheckpointStrategy,
    DispatchTensor: DispatchKindConversion<Autodiff<Cuda, C>>,
{
    let input = match input.gradient_checkpointing_strategy() {
        Some(_) => input,
        None => input
            .autodiff()
            .with_gradient_checkpointing_strategy(strategy),
    };
    let weights = match weights.gradient_checkpointing_strategy() {
        Some(_) => weights,
        None => weights
            .autodiff()
            .with_gradient_checkpointing_strategy(strategy),
    };

    let input = input
        .try_into_primitive::<Autodiff<Cuda, C>>()
        .map_err(|error| OctonionKernelError::BackendConversion(format!("{error:?}")))?;
    let weights = weights
        .try_into_primitive::<Autodiff<Cuda, C>>()
        .map_err(|error| OctonionKernelError::BackendConversion(format!("{error:?}")))?;

    let input_tracked = input.is_tracked();
    let weights_tracked = weights.is_tracked();
    let input_guard = input.node();
    let weights_guard = weights.node();

    let input_primitive = Tensor::<2>::from_primitive::<Cuda>(input.primitive().clone());
    let weights_primitive = Tensor::<3>::from_primitive::<Cuda>(weights.primitive().clone());
    let output = octonion_forward_cuda(input_primitive, weights_primitive)?;
    let output = output
        .try_into_primitive::<Cuda>()
        .map_err(|error| OctonionKernelError::BackendConversion(format!("{error:?}")))?;

    let prep = OctonionBackward
        .prepare::<C>([input_guard, weights_guard])
        .compute_bound()
        .stateful();
    let output = match prep {
        OpsKind::Tracked(mut prep) => {
            let input_id = if weights_tracked {
                Some(prep.checkpoint(&input))
            } else {
                None
            };
            let weights_id = if input_tracked {
                Some(prep.checkpoint(&weights))
            } else {
                None
            };
            prep.finish(
                OctonionBackwardState {
                    input_id,
                    weights_id,
                },
                output,
            )
        }
        OpsKind::UnTracked(prep) => prep.finish(output),
    };

    Ok(Tensor::<2>::from_primitive::<Autodiff<Cuda, C>>(output))
}

#[derive(Debug)]
struct OctonionBackward;

#[derive(Clone, Debug)]
struct OctonionBackwardState {
    input_id: Option<NodeId>,
    weights_id: Option<NodeId>,
}

impl Backward<Cuda, 2> for OctonionBackward {
    type State = OctonionBackwardState;

    fn backward(
        self,
        ops: Ops<Self::State, 2>,
        grads: &mut Gradients,
        checkpointer: &mut Checkpointer,
    ) {
        let input = ops.state.input_id.map(|id| {
            checkpointer.retrieve_node_output::<<Cuda as BackendTypes>::FloatTensorPrimitive>(id)
        });
        let weights = ops.state.weights_id.map(|id| {
            checkpointer.retrieve_node_output::<<Cuda as BackendTypes>::FloatTensorPrimitive>(id)
        });

        binary::<Cuda, _, _>(
            ops.parents,
            ops.node,
            grads,
            move |grad| {
                let weights = weights.expect("tracked Octonion input requires its weights");
                octonion_backward_dx_cuda(
                    Tensor::<2>::from_primitive::<Cuda>(grad),
                    Tensor::<3>::from_primitive::<Cuda>(weights),
                )
                .unwrap_or_else(|error| panic!("Octonion dX CUDA backward failed: {error}"))
                .try_into_primitive::<Cuda>()
                .unwrap_or_else(|error| {
                    panic!("cannot extract Octonion dX CUDA primitive: {error:?}")
                })
            },
            move |grad| {
                let input = input.expect("tracked Octonion weights require their input");
                octonion_backward_dw_cuda(
                    Tensor::<2>::from_primitive::<Cuda>(input),
                    Tensor::<2>::from_primitive::<Cuda>(grad),
                )
                .unwrap_or_else(|error| panic!("Octonion dW CUDA backward failed: {error}"))
                .try_into_primitive::<Cuda>()
                .unwrap_or_else(|error| {
                    panic!("cannot extract Octonion dW CUDA primitive: {error:?}")
                })
            },
        );
    }
}

fn octonion_forward_cuda_impl(
    input: Tensor<2>,
    weights: Tensor<3>,
    tiled: bool,
) -> Result<Tensor<2>, OctonionKernelError> {
    let [batch, in_features] = input.dims();
    let [components, out_groups, in_groups] = weights.dims();
    let device = input.device();

    if components != 8
        || batch == 0
        || in_groups == 0
        || out_groups == 0
        || in_groups.checked_mul(8) != Some(in_features)
    {
        return Err(OctonionKernelError::InvalidShape);
    }
    if device != weights.device() {
        return Err(OctonionKernelError::DeviceMismatch);
    }
    if input.dtype() != DType::F32 {
        return Err(OctonionKernelError::UnsupportedDType("input"));
    }
    if weights.dtype() != DType::F32 {
        return Err(OctonionKernelError::UnsupportedDType("weights"));
    }

    let input = input
        .try_into_primitive::<Cuda>()
        .map_err(|error| OctonionKernelError::BackendConversion(format!("{error:?}")))?;
    let weights = weights
        .try_into_primitive::<Cuda>()
        .map_err(|error| OctonionKernelError::BackendConversion(format!("{error:?}")))?;

    if input.meta.is_tiled() {
        return Err(OctonionKernelError::UnsupportedLayout("input"));
    }
    if weights.meta.is_tiled() {
        return Err(OctonionKernelError::UnsupportedLayout("weights"));
    }

    let output_features = out_groups
        .checked_mul(8)
        .ok_or(OctonionKernelError::DimensionOverflow)?;
    let output_len = batch
        .checked_mul(output_features)
        .ok_or(OctonionKernelError::DimensionOverflow)?;
    let cube_dim = CubeDim::new_1d(256);
    let cube_count = output_len.div_ceil(256);
    let cube_count =
        u32::try_from(cube_count).map_err(|_| OctonionKernelError::DimensionOverflow)?;
    let batch = u32::try_from(batch).map_err(|_| OctonionKernelError::DimensionOverflow)?;
    let in_groups = u32::try_from(in_groups).map_err(|_| OctonionKernelError::DimensionOverflow)?;
    let out_groups =
        u32::try_from(out_groups).map_err(|_| OctonionKernelError::DimensionOverflow)?;

    let output = Tensor::<2>::empty([batch as usize, output_features], &device);
    let output = output
        .try_into_primitive::<Cuda>()
        .map_err(|error| OctonionKernelError::BackendConversion(format!("{error:?}")))?;

    let input_arg = input.clone().into_tensor_arg();
    let weights_arg = weights.clone().into_tensor_arg();
    let output_arg = output.clone().into_tensor_arg();

    if tiled {
        octonion_forward_tiled_kernel::launch(
            &input.client,
            CubeCount::Static(out_groups.div_ceil(4), batch, 1),
            CubeDim::new_1d(32),
            input_arg,
            weights_arg,
            output_arg,
            batch,
            in_groups,
            out_groups,
        );
    } else {
        octonion_forward_kernel::launch(
            &input.client,
            CubeCount::Static(cube_count, 1, 1),
            cube_dim,
            input_arg,
            weights_arg,
            output_arg,
            batch,
            in_groups,
            out_groups,
        );
    }

    Ok(Tensor::<2>::from_primitive::<Cuda>(output))
}

/// Computes the input gradient for an OctonionLinear operation.
///
/// `grad` has shape `[batch, 8 * out_groups]`; `weights` has shape
/// `[8, out_groups, in_groups]`. The result has shape `[batch, 8 * in_groups]`.
pub fn octonion_backward_dx_cuda(
    grad: Tensor<2>,
    weights: Tensor<3>,
) -> Result<Tensor<2>, OctonionKernelError> {
    let [batch, out_features] = grad.dims();
    let [components, out_groups, in_groups] = weights.dims();
    let device = grad.device();

    if components != 8
        || batch == 0
        || in_groups == 0
        || out_groups == 0
        || out_groups.checked_mul(8) != Some(out_features)
    {
        return Err(OctonionKernelError::InvalidShape);
    }
    if device != weights.device() {
        return Err(OctonionKernelError::DeviceMismatch);
    }
    if grad.dtype() != DType::F32 {
        return Err(OctonionKernelError::UnsupportedDType("grad"));
    }
    if weights.dtype() != DType::F32 {
        return Err(OctonionKernelError::UnsupportedDType("weights"));
    }

    let grad = grad
        .try_into_primitive::<Cuda>()
        .map_err(|error| OctonionKernelError::BackendConversion(format!("{error:?}")))?;
    let weights = weights
        .try_into_primitive::<Cuda>()
        .map_err(|error| OctonionKernelError::BackendConversion(format!("{error:?}")))?;

    if grad.meta.is_tiled() {
        return Err(OctonionKernelError::UnsupportedLayout("grad"));
    }
    if weights.meta.is_tiled() {
        return Err(OctonionKernelError::UnsupportedLayout("weights"));
    }

    let input_features = in_groups
        .checked_mul(8)
        .ok_or(OctonionKernelError::DimensionOverflow)?;
    let output_len = batch
        .checked_mul(input_features)
        .ok_or(OctonionKernelError::DimensionOverflow)?;
    let cube_count = u32::try_from(output_len.div_ceil(256))
        .map_err(|_| OctonionKernelError::DimensionOverflow)?;
    let batch = u32::try_from(batch).map_err(|_| OctonionKernelError::DimensionOverflow)?;
    let in_groups = u32::try_from(in_groups).map_err(|_| OctonionKernelError::DimensionOverflow)?;
    let out_groups =
        u32::try_from(out_groups).map_err(|_| OctonionKernelError::DimensionOverflow)?;

    let dx = Tensor::<2>::empty([batch as usize, input_features], &device);
    let dx = dx
        .try_into_primitive::<Cuda>()
        .map_err(|error| OctonionKernelError::BackendConversion(format!("{error:?}")))?;

    octonion_backward_dx_kernel::launch(
        &grad.client,
        CubeCount::Static(cube_count, 1, 1),
        CubeDim::new_1d(256),
        grad.clone().into_tensor_arg(),
        weights.clone().into_tensor_arg(),
        dx.clone().into_tensor_arg(),
        batch,
        in_groups,
        out_groups,
    );

    Ok(Tensor::<2>::from_primitive::<Cuda>(dx))
}

/// Computes the structured weight gradient for an OctonionLinear operation.
///
/// `input` has shape `[batch, 8 * in_groups]`; `grad` has shape
/// `[batch, 8 * out_groups]`. The result has shape `[8, out_groups, in_groups]`.
pub fn octonion_backward_dw_cuda(
    input: Tensor<2>,
    grad: Tensor<2>,
) -> Result<Tensor<3>, OctonionKernelError> {
    let [batch, in_features] = input.dims();
    let [grad_batch, out_features] = grad.dims();
    let device = input.device();

    if batch == 0
        || batch != grad_batch
        || in_features == 0
        || out_features == 0
        || in_features % 8 != 0
        || out_features % 8 != 0
    {
        return Err(OctonionKernelError::InvalidShape);
    }
    if device != grad.device() {
        return Err(OctonionKernelError::DeviceMismatch);
    }
    if input.dtype() != DType::F32 {
        return Err(OctonionKernelError::UnsupportedDType("input"));
    }
    if grad.dtype() != DType::F32 {
        return Err(OctonionKernelError::UnsupportedDType("grad"));
    }

    let in_groups = in_features / 8;
    let out_groups = out_features / 8;
    let input = input
        .try_into_primitive::<Cuda>()
        .map_err(|error| OctonionKernelError::BackendConversion(format!("{error:?}")))?;
    let grad = grad
        .try_into_primitive::<Cuda>()
        .map_err(|error| OctonionKernelError::BackendConversion(format!("{error:?}")))?;

    if input.meta.is_tiled() {
        return Err(OctonionKernelError::UnsupportedLayout("input"));
    }
    if grad.meta.is_tiled() {
        return Err(OctonionKernelError::UnsupportedLayout("grad"));
    }

    let output_len = 8usize
        .checked_mul(out_groups)
        .and_then(|len| len.checked_mul(in_groups))
        .ok_or(OctonionKernelError::DimensionOverflow)?;
    let cube_count = u32::try_from(output_len.div_ceil(256))
        .map_err(|_| OctonionKernelError::DimensionOverflow)?;
    let batch = u32::try_from(batch).map_err(|_| OctonionKernelError::DimensionOverflow)?;
    let in_groups = u32::try_from(in_groups).map_err(|_| OctonionKernelError::DimensionOverflow)?;
    let out_groups =
        u32::try_from(out_groups).map_err(|_| OctonionKernelError::DimensionOverflow)?;

    let dw = Tensor::<3>::empty([8, out_groups as usize, in_groups as usize], &device);
    let dw = dw
        .try_into_primitive::<Cuda>()
        .map_err(|error| OctonionKernelError::BackendConversion(format!("{error:?}")))?;

    octonion_backward_dw_kernel::launch(
        &grad.client,
        CubeCount::Static(cube_count, 1, 1),
        CubeDim::new_1d(256),
        grad.clone().into_tensor_arg(),
        input.clone().into_tensor_arg(),
        dw.clone().into_tensor_arg(),
        batch,
        in_groups,
        out_groups,
    );

    Ok(Tensor::<3>::from_primitive::<Cuda>(dw))
}

#[cube(launch)]
fn octonion_backward_dx_kernel(
    grad: &CubeTensor<f32>,
    weights: &CubeTensor<f32>,
    dx: &mut CubeTensor<f32>,
    batch: u32,
    in_groups: u32,
    out_groups: u32,
) {
    let output_index = ABSOLUTE_POS as usize;
    let output_len = batch as usize * in_groups as usize * 8;

    if output_index < output_len {
        let n = output_index / (in_groups as usize * 8);
        let rem = output_index % (in_groups as usize * 8);
        let i = rem / 8;
        let b = rem % 8;
        let mut sum = 0.0f32;

        for j in 0..out_groups as usize {
            for a in 0..8 {
                let c = a ^ b;
                let sign_mask = match a as u32 {
                    0 => 0u32,
                    1 => 106u32,
                    2 => 198u32,
                    3 => 172u32,
                    4 => 30u32,
                    5 => 116u32,
                    6 => 216u32,
                    _ => 178u32,
                };
                let grad_index = n * grad.stride(0) + (j * 8 + c) * grad.stride(1);
                let weight_index =
                    a * weights.stride(0) + j * weights.stride(1) + i * weights.stride(2);
                let product = grad[grad_index] * weights[weight_index];

                if (sign_mask >> b as u32) & 1 == 0 {
                    sum += product;
                } else {
                    sum -= product;
                }
            }
        }

        let dx_offset = n * dx.stride(0) + (i * 8 + b) * dx.stride(1);
        dx[dx_offset] = sum;
    }
}

#[cube(launch)]
fn octonion_backward_dw_kernel(
    grad: &CubeTensor<f32>,
    input: &CubeTensor<f32>,
    dw: &mut CubeTensor<f32>,
    batch: u32,
    in_groups: u32,
    out_groups: u32,
) {
    let output_index = ABSOLUTE_POS as usize;
    let output_len = 8 * out_groups as usize * in_groups as usize;

    if output_index < output_len {
        let parameters_per_component = out_groups as usize * in_groups as usize;
        let a = output_index / parameters_per_component;
        let rem = output_index % parameters_per_component;
        let j = rem / in_groups as usize;
        let i = rem % in_groups as usize;
        let mut sum = 0.0f32;

        for n in 0..batch as usize {
            for b in 0..8 {
                let c = a ^ b;
                let sign_mask = match a as u32 {
                    0 => 0u32,
                    1 => 106u32,
                    2 => 198u32,
                    3 => 172u32,
                    4 => 30u32,
                    5 => 116u32,
                    6 => 216u32,
                    _ => 178u32,
                };
                let grad_index = n * grad.stride(0) + (j * 8 + c) * grad.stride(1);
                let input_index = n * input.stride(0) + (i * 8 + b) * input.stride(1);
                let product = grad[grad_index] * input[input_index];

                if (sign_mask >> b as u32) & 1 == 0 {
                    sum += product;
                } else {
                    sum -= product;
                }
            }
        }

        let dw_offset = a * dw.stride(0) + j * dw.stride(1) + i * dw.stride(2);
        dw[dw_offset] = sum;
    }
}

#[cube(launch)]
fn octonion_forward_kernel(
    input: &CubeTensor<f32>,
    weights: &CubeTensor<f32>,
    output: &mut CubeTensor<f32>,
    batch: u32,
    in_groups: u32,
    out_groups: u32,
) {
    let output_index = ABSOLUTE_POS as usize;
    let output_len = batch as usize * out_groups as usize * 8;

    if output_index < output_len {
        let output_group_size = out_groups as usize * 8;
        let n = output_index / output_group_size;
        let rem = output_index % output_group_size;
        let j = rem / 8;
        let c = rem % 8;
        let mut sum = 0.0f32;

        for i in 0..in_groups as usize {
            for a in 0..8 {
                let b = a ^ c;
                // Negative signs for C[a, b, a ^ b] under the reference convention.
                let sign_mask = match a as u32 {
                    0 => 0u32,
                    1 => 106u32,
                    2 => 198u32,
                    3 => 172u32,
                    4 => 30u32,
                    5 => 116u32,
                    6 => 216u32,
                    _ => 178u32,
                };
                let weight_index =
                    a * weights.stride(0) + j * weights.stride(1) + i * weights.stride(2);
                let input_index = n * input.stride(0) + (i * 8 + b) * input.stride(1);
                let product = weights[weight_index] * input[input_index];

                if (sign_mask >> b as u32) & 1 == 0 {
                    sum += product;
                } else {
                    sum -= product;
                }
            }
        }

        let output_offset = n * output.stride(0) + (j * 8 + c) * output.stride(1);
        output[output_offset] = sum;
    }
}

#[cube(launch)]
fn octonion_forward_tiled_kernel(
    input: &CubeTensor<f32>,
    weights: &CubeTensor<f32>,
    output: &mut CubeTensor<f32>,
    batch: u32,
    in_groups: u32,
    out_groups: u32,
) {
    let lane = UNIT_POS_PLANE;
    let n = CUBE_POS_Y as usize;
    let j = CUBE_POS_X as usize * 4 + (lane / 8) as usize;
    let c = (lane % 8) as usize;

    if n < batch as usize && j < out_groups as usize {
        let mut sum = 0.0f32;
        let subgroup_base = lane - lane % 8;

        for i in 0..in_groups as usize {
            let input_lane = input[n * input.stride(0) + (i * 8 + c) * input.stride(1)];
            let weight_lane =
                weights[c * weights.stride(0) + j * weights.stride(1) + i * weights.stride(2)];

            for a in 0..8 {
                let b = a ^ c;
                let weight_value = plane_shuffle(weight_lane, subgroup_base + a as u32);
                let input_value = plane_shuffle_xor(input_lane, a as u32);
                let sign_mask = match a as u32 {
                    0 => 0u32,
                    1 => 106u32,
                    2 => 198u32,
                    3 => 172u32,
                    4 => 30u32,
                    5 => 116u32,
                    6 => 216u32,
                    _ => 178u32,
                };
                let product = weight_value * input_value;

                if (sign_mask >> b as u32) & 1 == 0 {
                    sum += product;
                } else {
                    sum -= product;
                }
            }
        }

        let output_offset = n * output.stride(0) + (j * 8 + c) * output.stride(1);
        output[output_offset] = sum;
    }
}

#[cfg(test)]
mod tests {
    use burn::backend::cuda::Cuda;
    use burn::cubecl;
    use burn::cubecl::prelude::*;
    use burn::prelude::{Device, Tensor as BurnTensor};

    use crate::octonion::octonion_structure;

    #[cube(launch)]
    fn plane_shuffle_probe(output: &mut Tensor<f32>) {
        let lane = UNIT_POS_PLANE;
        let subgroup_base = lane - lane % 8;

        for a in 0..8u32 {
            let offset = lane as usize * 16 + a as usize * 2;
            output[offset] = plane_shuffle(lane as f32, subgroup_base + a);
            output[offset + 1] = plane_shuffle_xor(lane as f32, a);
        }
    }

    #[test]
    fn sign_masks_match_cayley_dickson_reference() {
        let structure = octonion_structure();
        let sign_masks = [0u32, 106, 198, 172, 30, 116, 216, 178];

        for a in 0..8 {
            for b in 0..8 {
                let c = a ^ b;
                let expected_sign = if (sign_masks[a] >> b) & 1 == 0 {
                    1.0
                } else {
                    -1.0
                };

                assert_eq!(structure[a][b][c], expected_sign);
            }
        }
    }

    #[test]
    fn plane_shuffles_stay_within_each_eight_lane_group() {
        let device = Device::cuda(0);
        let output = BurnTensor::<1>::empty([32 * 8 * 2], &device);
        let output = output
            .try_into_primitive::<Cuda>()
            .expect("CUDA output primitive");

        plane_shuffle_probe::launch(
            &output.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(32),
            output.clone().into_tensor_arg(),
        );

        let actual = BurnTensor::<1>::from_primitive::<Cuda>(output)
            .into_data()
            .try_to_vec::<f32>()
            .expect("read shuffle probe");
        for lane in 0..32usize {
            let group_start = lane / 8 * 8;
            for a in 0..8usize {
                let offset = lane * 16 + a * 2;
                assert_eq!(actual[offset], (group_start + a) as f32);
                assert_eq!(actual[offset + 1], (lane ^ a) as f32);
            }
        }
    }
}
