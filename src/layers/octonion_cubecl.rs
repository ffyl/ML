use core::fmt;
use std::sync::OnceLock;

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
#[cfg(feature = "cublas-gemm")]
use cubecl_cuda::CudaServer;
use half::f16;

use super::octonion_dense::{
    octonion_dense_contract_dw_bf16_cuda, octonion_dense_contract_dw_f16_cuda,
    octonion_dense_contract_dw_f32_cuda, octonion_dense_expand_bf16_cuda,
    octonion_dense_expand_cuda,
};

#[derive(Debug, PartialEq, Eq)]
pub enum OctonionKernelError {
    InvalidShape,
    DeviceMismatch,
    UnsupportedDType(&'static str),
    UnsupportedLayout(&'static str),
    UnsupportedLayoutDetails(String),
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
            Self::UnsupportedLayoutDetails(details) => write!(f, "{details}"),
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

/// Experimental FP16-input/FP32-accumulator Tensor Core forward.
///
/// The compact octonion weights are expanded only into per-cube shared-memory tiles.
pub fn octonion_forward_cuda_tensor_core(
    input: Tensor<2>,
    weights: Tensor<3>,
) -> Result<Tensor<2>, OctonionKernelError> {
    octonion_forward_cuda_tensor_core_impl(input, weights)
}

/// Experimental dense GEMM forward using FP16 operands and FP32 output.
/// Compact master weights remain FP32; expansion is temporary and uses the
/// shared Cayley-Dickson structure table.
pub fn octonion_forward_cuda_dense_fp16(
    input: Tensor<2>,
    weights: Tensor<3>,
) -> Result<Tensor<2>, OctonionKernelError> {
    Ok(octonion_forward_cuda_dense_fp16_cached(input, weights)?.0)
}

fn octonion_forward_cuda_dense_fp16_cached(
    input: Tensor<2>,
    weights: Tensor<3>,
) -> Result<(Tensor<2>, Tensor<2>, Tensor<2>), OctonionKernelError> {
    let [batch, in_features] = input.dims();
    let [components, out_groups, in_groups] = weights.dims();
    if components != 8
        || batch == 0
        || in_groups == 0
        || out_groups == 0
        || in_groups.checked_mul(8) != Some(in_features)
    {
        return Err(OctonionKernelError::InvalidShape);
    }
    if input.device() != weights.device() {
        return Err(OctonionKernelError::DeviceMismatch);
    }
    if input.dtype() != DType::F32 {
        return Err(OctonionKernelError::UnsupportedDType("input"));
    }
    if weights.dtype() != DType::F32 {
        return Err(OctonionKernelError::UnsupportedDType("weights"));
    }
    let dense = octonion_dense_expand_cuda(weights)
        .map_err(|error| OctonionKernelError::BackendConversion(error.to_string()))?;
    let input_f16 = input.cast(DType::F16);
    let output = input_f16
        .clone()
        .matmul(dense.clone().transpose())
        .cast(DType::F32);
    Ok((output, dense, input_f16))
}

fn octonion_forward_cuda_dense_bf16_cached(
    input: Tensor<2>,
    weights: Tensor<3>,
) -> Result<(Tensor<2>, Tensor<2>, Tensor<2>), OctonionKernelError> {
    let [batch, in_features] = input.dims();
    let [components, out_groups, in_groups] = weights.dims();
    if components != 8
        || batch == 0
        || in_groups == 0
        || out_groups == 0
        || in_groups.checked_mul(8) != Some(in_features)
    {
        return Err(OctonionKernelError::InvalidShape);
    }
    if input.device() != weights.device() {
        return Err(OctonionKernelError::DeviceMismatch);
    }
    if input.dtype() != DType::F32 {
        return Err(OctonionKernelError::UnsupportedDType("input"));
    }
    if weights.dtype() != DType::F32 {
        return Err(OctonionKernelError::UnsupportedDType("weights"));
    }
    let dense = octonion_dense_expand_bf16_cuda(weights)
        .map_err(|error| OctonionKernelError::BackendConversion(error.to_string()))?;
    let input_bf16 = input.cast(DType::BF16);
    let output = input_bf16
        .clone()
        .matmul(dense.clone().transpose())
        .cast(DType::F32);
    Ok((output, dense, input_bf16))
}

/// Experimental dense FP16-input / FP32-output forward using cuBLAS GEMMEx.
///
/// Compact FP32 octonion master weights are expanded to FP16 exactly as in the
/// existing dense path. GEMM is enqueued on the CUDA stream selected by CubeCL.
#[cfg(feature = "cublas-gemm")]
pub fn octonion_forward_cuda_dense_fp16_cublas(
    input: Tensor<2>,
    weights: Tensor<3>,
) -> Result<Tensor<2>, OctonionKernelError> {
    Ok(octonion_forward_cuda_dense_fp16_cublas_cached(input, weights)?.0)
}

#[cfg(feature = "cublas-gemm")]
fn octonion_forward_cuda_dense_fp16_cublas_cached(
    input: Tensor<2>,
    weights: Tensor<3>,
) -> Result<(Tensor<2>, Tensor<2>, Tensor<2>), OctonionKernelError> {
    let [batch, in_features] = input.dims();
    let [components, out_groups, in_groups] = weights.dims();
    if components != 8
        || batch == 0
        || in_groups == 0
        || out_groups == 0
        || in_groups.checked_mul(8) != Some(in_features)
    {
        return Err(OctonionKernelError::InvalidShape);
    }
    if input.device() != weights.device() {
        return Err(OctonionKernelError::DeviceMismatch);
    }
    if input.dtype() != DType::F32 {
        return Err(OctonionKernelError::UnsupportedDType("input"));
    }
    if weights.dtype() != DType::F32 {
        return Err(OctonionKernelError::UnsupportedDType("weights"));
    }

    let out_features = out_groups
        .checked_mul(8)
        .ok_or(OctonionKernelError::DimensionOverflow)?;
    let batch_i32 = i32::try_from(batch).map_err(|_| OctonionKernelError::DimensionOverflow)?;
    let in_features_i32 =
        i32::try_from(in_features).map_err(|_| OctonionKernelError::DimensionOverflow)?;
    let out_features_i32 =
        i32::try_from(out_features).map_err(|_| OctonionKernelError::DimensionOverflow)?;

    let dense = octonion_dense_expand_cuda(weights)
        .map_err(|error| OctonionKernelError::BackendConversion(error.to_string()))?;
    // cuBLAS writes this output through a raw CubeCL buffer. The enclosing
    // Octonion autodiff op records the graph, so allocate the temporary on the
    // concrete non-autodiff device and wrap the result only at the op boundary.
    let device = input.device().without_autodiff();
    let input_f16 = input.cast(DType::F16);
    let output = Tensor::<2>::empty([batch, out_features], &device);

    let input_cuda = materialize_cuda_2d(input_f16.clone())?;
    let dense_cuda = materialize_cuda_2d(dense.clone())?;
    let output_cuda = materialize_cuda_2d(output.clone())?;

    let is_contiguous = |tensor: &burn_cubecl::tensor::CubeTensor, rows: usize, cols: usize| {
        let shape = tensor.meta.shape();
        let strides = tensor.meta.strides();
        shape[0] == rows && shape[1] == cols && strides[0] == cols && strides[1] == 1
    };
    if input_cuda.dtype != DType::F16
        || dense_cuda.dtype != DType::F16
        || output_cuda.dtype != DType::F32
        || !is_contiguous(&input_cuda, batch, in_features)
        || !is_contiguous(&dense_cuda, out_features, in_features)
        || !is_contiguous(&output_cuda, batch, out_features)
    {
        return Err(OctonionKernelError::UnsupportedLayout(
            "cuBLAS GEMM requires contiguous row-major FP16 inputs and FP32 output",
        ));
    }

    // Row-major Y[B,N] = X[B,K] * W[N,K]^T is the same memory operation as
    // column-major Y^T[N,B] = W[N,K] * X^T[K,B].
    let handles = [
        dense_cuda.handle.clone(),
        input_cuda.handle.clone(),
        output_cuda.handle.clone(),
    ];
    let client = input_cuda.client.clone();
    let server_result = client
        .execute_on_server::<CudaServer, _, _>(move |server, stream_id| {
            server.with_cublas_buffers(stream_id, handles, move |handle, _stream, pointers| {
                let [weights_ptr, input_ptr, output_ptr] = pointers;
                let alpha = 1.0f32;
                let beta = 0.0f32;

                // SAFETY: CubeCL resolved and pinned all three buffers, and this
                // callback runs on the server thread that owns the CUDA context.
                // The cuBLAS handle was attached to the exact CubeCL stream.
                unsafe {
                    cudarc::cublas::result::gemm_ex(
                        handle,
                        cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T,
                        cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
                        out_features_i32,
                        batch_i32,
                        in_features_i32,
                        &alpha as *const f32 as *const std::ffi::c_void,
                        weights_ptr as usize as *const std::ffi::c_void,
                        cudarc::cublas::sys::cudaDataType::CUDA_R_16F,
                        in_features_i32,
                        input_ptr as usize as *const std::ffi::c_void,
                        cudarc::cublas::sys::cudaDataType::CUDA_R_16F,
                        in_features_i32,
                        &beta as *const f32 as *const std::ffi::c_void,
                        output_ptr as usize as *mut std::ffi::c_void,
                        cudarc::cublas::sys::cudaDataType::CUDA_R_32F,
                        out_features_i32,
                        cudarc::cublas::sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                        cudarc::cublas::sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                    )
                }
                .map_err(|error| error.to_string())
            })
        })
        .map_err(|error| OctonionKernelError::BackendConversion(error.to_string()))?;
    server_result.map_err(OctonionKernelError::BackendConversion)?;

    Ok((output, dense, input_f16))
}

#[cfg(feature = "cublas-gemm")]
pub fn octonion_forward_cuda_dense_bf16_cublas(
    input: Tensor<2>,
    weights: Tensor<3>,
) -> Result<Tensor<2>, OctonionKernelError> {
    Ok(octonion_forward_cuda_dense_bf16_cublas_cached(input, weights)?.0)
}

#[cfg(feature = "cublas-gemm")]
fn octonion_forward_cuda_dense_bf16_cublas_cached(
    input: Tensor<2>,
    weights: Tensor<3>,
) -> Result<(Tensor<2>, Tensor<2>, Tensor<2>), OctonionKernelError> {
    let [batch, in_features] = input.dims();
    let [components, out_groups, in_groups] = weights.dims();
    if components != 8
        || batch == 0
        || in_groups == 0
        || out_groups == 0
        || in_groups.checked_mul(8) != Some(in_features)
    {
        return Err(OctonionKernelError::InvalidShape);
    }
    if input.device() != weights.device() {
        return Err(OctonionKernelError::DeviceMismatch);
    }
    if input.dtype() != DType::F32 {
        return Err(OctonionKernelError::UnsupportedDType("input"));
    }
    if weights.dtype() != DType::F32 {
        return Err(OctonionKernelError::UnsupportedDType("weights"));
    }

    let out_features = out_groups
        .checked_mul(8)
        .ok_or(OctonionKernelError::DimensionOverflow)?;
    let batch_i32 = i32::try_from(batch).map_err(|_| OctonionKernelError::DimensionOverflow)?;
    let in_features_i32 =
        i32::try_from(in_features).map_err(|_| OctonionKernelError::DimensionOverflow)?;
    let out_features_i32 =
        i32::try_from(out_features).map_err(|_| OctonionKernelError::DimensionOverflow)?;

    let dense = octonion_dense_expand_bf16_cuda(weights)
        .map_err(|error| OctonionKernelError::BackendConversion(error.to_string()))?;
    // cuBLAS writes this output through a raw CubeCL buffer. The enclosing
    // Octonion autodiff op records the graph, so allocate the temporary on the
    // concrete non-autodiff device and wrap the result only at the op boundary.
    let device = input.device().without_autodiff();
    let input_bf16 = input.cast(DType::BF16);
    let output = Tensor::<2>::empty([batch, out_features], &device);

    let input_cuda = materialize_cuda_2d(input_bf16.clone())?;
    let dense_cuda = materialize_cuda_2d(dense.clone())?;
    let output_cuda = materialize_cuda_2d(output.clone())?;

    let is_contiguous = |tensor: &burn_cubecl::tensor::CubeTensor, rows: usize, cols: usize| {
        let shape = tensor.meta.shape();
        let strides = tensor.meta.strides();
        shape[0] == rows && shape[1] == cols && strides[0] == cols && strides[1] == 1
    };
    let input_contiguous = is_contiguous(&input_cuda, batch, in_features);
    let dense_contiguous = is_contiguous(&dense_cuda, out_features, in_features);
    let output_strides = output_cuda.meta.strides();
    // CubeCL may pad the physical row width (e.g. [4, 24] with strides [32, 1]).
    // cuBLAS supports this directly through its output leading dimension.
    let output_row_major = output_cuda.meta.shape()[0] == batch
        && output_cuda.meta.shape()[1] == out_features
        && output_strides[0] >= out_features
        && output_strides[1] == 1;
    if input_cuda.dtype != DType::BF16 {
        return Err(OctonionKernelError::UnsupportedLayout(
            "BF16 cuBLAS input dtype is not BF16",
        ));
    }
    if dense_cuda.dtype != DType::BF16 {
        return Err(OctonionKernelError::UnsupportedLayout(
            "BF16 cuBLAS expanded-weight dtype is not BF16",
        ));
    }
    if output_cuda.dtype != DType::F32 {
        return Err(OctonionKernelError::UnsupportedLayout(
            "BF16 cuBLAS output dtype is not FP32",
        ));
    }
    if !input_contiguous {
        return Err(OctonionKernelError::UnsupportedLayout(
            "BF16 cuBLAS input is not contiguous row-major",
        ));
    }
    if !dense_contiguous {
        return Err(OctonionKernelError::UnsupportedLayout(
            "BF16 cuBLAS expanded weights are not contiguous row-major",
        ));
    }
    let output_leading_dim =
        i32::try_from(output_strides[0]).map_err(|_| OctonionKernelError::DimensionOverflow)?;
    if !output_row_major {
        return Err(OctonionKernelError::UnsupportedLayoutDetails(format!(
            "BF16 cuBLAS output layout mismatch: shape={:?}, strides={:?}, dtype={:?}, expected shape=[{}, {}], strides=[ld >= {}, 1]",
            output_cuda.meta.shape(),
            output_strides,
            output_cuda.dtype,
            batch,
            out_features,
            out_features,
        )));
    }

    // Row-major Y[B,N] = X[B,K] * W[N,K]^T is the same memory operation as
    // column-major Y^T[N,B] = W[N,K] * X^T[K,B].
    let handles = [
        dense_cuda.handle.clone(),
        input_cuda.handle.clone(),
        output_cuda.handle.clone(),
    ];
    let client = input_cuda.client.clone();
    let server_result = client
        .execute_on_server::<CudaServer, _, _>(move |server, stream_id| {
            server.with_cublas_buffers(stream_id, handles, move |handle, _stream, pointers| {
                let [weights_ptr, input_ptr, output_ptr] = pointers;
                let alpha = 1.0f32;
                let beta = 0.0f32;

                // SAFETY: CubeCL resolved and pinned all three buffers, and this
                // callback runs on the server thread that owns the CUDA context.
                // The cuBLAS handle was attached to the exact CubeCL stream.
                unsafe {
                    cudarc::cublas::result::gemm_ex(
                        handle,
                        cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T,
                        cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
                        out_features_i32,
                        batch_i32,
                        in_features_i32,
                        &alpha as *const f32 as *const std::ffi::c_void,
                        weights_ptr as usize as *const std::ffi::c_void,
                        cudarc::cublas::sys::cudaDataType::CUDA_R_16BF,
                        in_features_i32,
                        input_ptr as usize as *const std::ffi::c_void,
                        cudarc::cublas::sys::cudaDataType::CUDA_R_16BF,
                        in_features_i32,
                        &beta as *const f32 as *const std::ffi::c_void,
                        output_ptr as usize as *mut std::ffi::c_void,
                        cudarc::cublas::sys::cudaDataType::CUDA_R_32F,
                        output_leading_dim,
                        cudarc::cublas::sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                        cudarc::cublas::sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                    )
                }
                .map_err(|error| error.to_string())
            })
        })
        .map_err(|error| OctonionKernelError::BackendConversion(error.to_string()))?;
    server_result.map_err(OctonionKernelError::BackendConversion)?;

    Ok((output, dense, input_bf16))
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
        (Some(input), Some(weights)) if input != weights => {
            return Err(OctonionKernelError::AutodiffStrategyMismatch);
        }
        (Some(strategy), _) | (_, Some(strategy)) => strategy,
        (None, None) => GradientCheckpointingStrategy::Disabled,
    };

    match strategy {
        GradientCheckpointingStrategy::Disabled => {
            octonion_forward_cuda_autodiff_impl::<NoCheckpointing>(
                input,
                weights,
                GradientCheckpointingStrategy::Disabled,
            )
        }
        GradientCheckpointingStrategy::Balanced => {
            octonion_forward_cuda_autodiff_impl::<BalancedCheckpointing>(
                input,
                weights,
                GradientCheckpointingStrategy::Balanced,
            )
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

    // The inner Fusion tensors inherit the device's default (Disabled) autodiff
    // context when rebuilt from Autodiff primitives. Restore the exact context before
    // running Fusion ops: newly allocated intermediates (cast/expand/GEMM output) inherit
    // their input device context and must match the outer Autodiff<Cuda, C> graph.
    let input_primitive = Tensor::<2>::from_primitive::<Cuda>(input.primitive().clone())
        .autodiff()
        .with_gradient_checkpointing_strategy(strategy);
    let weights_primitive = Tensor::<3>::from_primitive::<Cuda>(weights.primitive().clone())
        .autodiff()
        .with_gradient_checkpointing_strategy(strategy);
    let (output, dense_weights, input_f16) =
        octonion_forward_selected_with_cache(input_primitive, weights_primitive)?;
    let dense_weights = dense_weights
        .map(|tensor| {
            tensor
                .without_autodiff()
                .try_into_primitive::<Cuda>()
                .map_err(|error| OctonionKernelError::BackendConversion(format!("{error:?}")))
        })
        .transpose()?;
    let input_f16 = input_f16
        .map(|tensor| {
            tensor
                .without_autodiff()
                .try_into_primitive::<Cuda>()
                .map_err(|error| OctonionKernelError::BackendConversion(format!("{error:?}")))
        })
        .transpose()?;
    let output = output
        .without_autodiff()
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
                if dense_weights.is_none() {
                    Some(prep.checkpoint(&weights))
                } else {
                    None
                }
            } else {
                None
            };
            prep.finish(
                OctonionBackwardState {
                    input_id,
                    weights_id,
                    dense_weights,
                    input_f16,
                    strategy,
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
    dense_weights: Option<<Cuda as BackendTypes>::FloatTensorPrimitive>,
    input_f16: Option<<Cuda as BackendTypes>::FloatTensorPrimitive>,
    strategy: GradientCheckpointingStrategy,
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
        let dense_weights = ops.state.dense_weights;
        let input_f16 = ops.state.input_f16;
        let strategy = ops.state.strategy;

        binary::<Cuda, _, _>(
            ops.parents,
            ops.node,
            grads,
            move |grad| {
                let grad = Tensor::<2>::from_primitive::<Cuda>(grad)
                    .autodiff()
                    .with_gradient_checkpointing_strategy(strategy);
                let result = if let Some(dense_weights) = dense_weights {
                    octonion_backward_dx_dense_fp16_cuda(
                        grad,
                        Tensor::<2>::from_primitive::<Cuda>(dense_weights)
                            .autodiff()
                            .with_gradient_checkpointing_strategy(strategy),
                    )
                } else {
                    let weights = weights.expect("tracked Octonion input requires its weights");
                    octonion_backward_dx_cuda(
                        grad,
                        Tensor::<3>::from_primitive::<Cuda>(weights)
                            .autodiff()
                            .with_gradient_checkpointing_strategy(strategy),
                    )
                };
                result
                    .unwrap_or_else(|error| panic!("Octonion dX CUDA backward failed: {error}"))
                    .without_autodiff()
                    .try_into_primitive::<Cuda>()
                    .unwrap_or_else(|error| {
                        panic!("cannot extract Octonion dX CUDA primitive: {error:?}")
                    })
            },
            move |grad| {
                let grad = Tensor::<2>::from_primitive::<Cuda>(grad)
                    .autodiff()
                    .with_gradient_checkpointing_strategy(strategy);
                let [_, out_features] = grad.dims();
                let out_groups = out_features / 8;
                let result = if let Some(input_f16) = input_f16 {
                    let input_f16 = Tensor::<2>::from_primitive::<Cuda>(input_f16)
                        .autodiff()
                        .with_gradient_checkpointing_strategy(strategy);
                    let [_, in_features] = input_f16.dims();
                    let in_groups = in_features / 8;
                    octonion_backward_dw_dense_fp16_cuda(input_f16, grad, out_groups, in_groups)
                } else {
                    let input = input.expect("tracked Octonion weights require their input");
                    octonion_backward_dw_cuda(
                        Tensor::<2>::from_primitive::<Cuda>(input)
                            .autodiff()
                            .with_gradient_checkpointing_strategy(strategy),
                        grad,
                    )
                };
                result
                    .unwrap_or_else(|error| panic!("Octonion dW CUDA backward failed: {error}"))
                    .without_autodiff()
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
    let device =
        device_with_autodiff_context(input.device(), input.gradient_checkpointing_strategy());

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

    let input = materialize_cuda_2d(input)?;
    let weights = materialize_cuda_3d(weights)?;
    check_tiled_cubecl("input")?;
    check_tiled_cubecl("weights")?;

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
    let output_cuda = materialize_cuda_2d(output.clone())?;

    let input_arg = input.clone().into_tensor_arg();
    let weights_arg = weights.clone().into_tensor_arg();
    let output_arg = output_cuda.clone().into_tensor_arg();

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

    Ok(output)
}

fn octonion_forward_cuda_tensor_core_impl(
    input: Tensor<2>,
    weights: Tensor<3>,
) -> Result<Tensor<2>, OctonionKernelError> {
    let [batch, in_features] = input.dims();
    let [components, out_groups, in_groups] = weights.dims();
    let device =
        device_with_autodiff_context(input.device(), input.gradient_checkpointing_strategy());
    if components != 8
        || batch == 0
        || in_groups == 0
        || out_groups == 0
        || in_groups * 8 != in_features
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
    let input = materialize_cuda_2d(input)?;
    let weights = materialize_cuda_3d(weights)?;
    check_tiled_cubecl("input")?;
    check_tiled_cubecl("weights")?;

    let out_features = out_groups
        .checked_mul(8)
        .ok_or(OctonionKernelError::DimensionOverflow)?;
    let output = Tensor::<2>::empty([batch, out_features], &device);
    let output_cuda = materialize_cuda_2d(output.clone())?;
    let cubes_x = u32::try_from(out_features.div_ceil(16))
        .map_err(|_| OctonionKernelError::DimensionOverflow)?;
    let cubes_y =
        u32::try_from(batch.div_ceil(16)).map_err(|_| OctonionKernelError::DimensionOverflow)?;
    let batch_u32 = u32::try_from(batch).map_err(|_| OctonionKernelError::DimensionOverflow)?;
    let in_groups_u32 =
        u32::try_from(in_groups).map_err(|_| OctonionKernelError::DimensionOverflow)?;
    let out_groups_u32 =
        u32::try_from(out_groups).map_err(|_| OctonionKernelError::DimensionOverflow)?;
    octonion_forward_tensor_core_kernel::launch(
        &input.client,
        CubeCount::Static(cubes_x, cubes_y, 1),
        CubeDim::new_1d(32),
        input.clone().into_tensor_arg(),
        weights.into_tensor_arg(),
        output_cuda.clone().into_tensor_arg(),
        batch_u32,
        in_groups_u32,
        out_groups_u32,
        out_features as u32,
    );
    Ok(output)
}

pub(crate) fn selected_forward_kernel() -> &'static str {
    static FORWARD_KERNEL: OnceLock<String> = OnceLock::new();
    FORWARD_KERNEL
        .get_or_init(|| resolve_kernel_str(std::env::var("OCTOX_OCTONION_FORWARD_KERNEL")))
        .as_str()
}

pub(crate) fn octonion_forward_selected_with_cache(
    input: Tensor<2>,
    weights: Tensor<3>,
) -> Result<(Tensor<2>, Option<Tensor<2>>, Option<Tensor<2>>), OctonionKernelError> {
    match selected_forward_kernel() {
        "tiled" => Ok((octonion_forward_cuda_tiled(input, weights)?, None, None)),
        "dense_bf16" => {
            let (output, dense_weights, input_bf16) =
                octonion_forward_cuda_dense_bf16_cached(input, weights)?;
            Ok((output, Some(dense_weights), Some(input_bf16)))
        }
        #[cfg(feature = "cublas-gemm")]
        "dense_bf16_cublas" => {
            let fallback_input = input.clone();
            let fallback_weights = weights.clone();
            match octonion_forward_cuda_dense_bf16_cublas_cached(input, weights) {
                Ok((output, dense_weights, input_bf16)) => {
                    Ok((output, Some(dense_weights), Some(input_bf16)))
                }
                Err(OctonionKernelError::UnsupportedLayout(_)) => {
                    let (output, dense_weights, input_bf16) =
                        octonion_forward_cuda_dense_bf16_cached(fallback_input, fallback_weights)?;
                    Ok((output, Some(dense_weights), Some(input_bf16)))
                }
                Err(error) => Err(error),
            }
        }
        "dense_fp16" => {
            let (output, dense_weights, input_f16) =
                octonion_forward_cuda_dense_fp16_cached(input, weights)?;
            Ok((output, Some(dense_weights), Some(input_f16)))
        }

        #[cfg(feature = "cublas-gemm")]
        "dense_fp16_cublas" => {
            // Some Burn/CubeCL operations produce storage-tiled tensors. cuBLAS
            // accepts only contiguous row-major buffers, so retain the fast path
            // where possible and fall back to the equivalent CubeCL GEMM otherwise.
            let fallback_input = input.clone();
            let fallback_weights = weights.clone();
            match octonion_forward_cuda_dense_fp16_cublas_cached(input, weights) {
                Ok((output, dense_weights, input_f16)) => {
                    Ok((output, Some(dense_weights), Some(input_f16)))
                }
                Err(OctonionKernelError::UnsupportedLayout(_)) => {
                    let (output, dense_weights, input_f16) =
                        octonion_forward_cuda_dense_fp16_cached(fallback_input, fallback_weights)?;
                    Ok((output, Some(dense_weights), Some(input_f16)))
                }
                Err(error) => Err(error),
            }
        }
        _ => Ok((octonion_forward_cuda(input, weights)?, None, None)),
    }
}

pub fn resolve_kernel_str(env_val: Result<String, std::env::VarError>) -> String {
    env_val
        .map(|s| s.to_ascii_lowercase())
        // Match the training executable: use same-stream cuBLAS when compiled in.
        .unwrap_or_else(|_| {
            if cfg!(feature = "cublas-gemm") {
                "dense_fp16_cublas".to_owned()
            } else {
                "dense_fp16".to_owned()
            }
        })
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
    let device =
        device_with_autodiff_context(grad.device(), grad.gradient_checkpointing_strategy());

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

    let grad = materialize_cuda_2d(grad)?;
    let weights = materialize_cuda_3d(weights)?;
    check_tiled_cubecl("grad")?;
    check_tiled_cubecl("weights")?;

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
    let dx_cuda = materialize_cuda_2d(dx.clone())?;

    octonion_backward_dx_kernel::launch(
        &grad.client,
        CubeCount::Static(cube_count, 1, 1),
        CubeDim::new_1d(256),
        grad.clone().into_tensor_arg(),
        weights.clone().into_tensor_arg(),
        dx_cuda.clone().into_tensor_arg(),
        batch,
        in_groups,
        out_groups,
    );

    Ok(dx)
}

/// Computes dX using FP16 or BF16 dense weights retained by the dense GEMM forward.
pub fn octonion_backward_dx_dense_fp16_cuda(
    grad: Tensor<2>,
    dense_weights: Tensor<2>,
) -> Result<Tensor<2>, OctonionKernelError> {
    let [batch, out_features] = grad.dims();
    let [weight_out_features, in_features] = dense_weights.dims();
    if batch == 0 || out_features != weight_out_features || in_features == 0 {
        return Err(OctonionKernelError::InvalidShape);
    }
    if grad.device() != dense_weights.device() {
        return Err(OctonionKernelError::DeviceMismatch);
    }
    if grad.dtype() != DType::F32 {
        return Err(OctonionKernelError::UnsupportedDType("grad"));
    }
    let compute_dtype = dense_weights.dtype();
    if compute_dtype != DType::F16 && compute_dtype != DType::BF16 {
        return Err(OctonionKernelError::UnsupportedDType("dense weights"));
    }
    #[cfg(not(feature = "cublas-gemm"))]
    {
        return Ok(grad
            .cast(compute_dtype)
            .matmul(dense_weights)
            .cast(DType::F32));
    }

    // BF16 dW uses BF16 operands and the backend's FP32-accumulating
    // matmul implementation. The direct cuBLAS BF16->FP32 GEMM path has
    // produced incorrect results on supported layouts, so keep it disabled
    // until its output/leading-dimension contract is independently validated.
    if compute_dtype == DType::BF16 {
        let dense_grad = grad
            .cast(DType::BF16)
            .transpose()
            .matmul(input_f16);
        return octonion_dense_contract_dw_bf16_cuda(dense_grad, out_groups, in_groups)
            .map_err(|error| OctonionKernelError::BackendConversion(error.to_string()));
    }

    #[cfg(feature = "cublas-gemm")]
    {
        let batch_i32 = i32::try_from(batch).map_err(|_| OctonionKernelError::DimensionOverflow)?;
        let out_features_i32 =
            i32::try_from(out_features).map_err(|_| OctonionKernelError::DimensionOverflow)?;
        let in_features_i32 =
            i32::try_from(in_features).map_err(|_| OctonionKernelError::DimensionOverflow)?;

        // Preserve the autodiff tensors for the CubeCL fallback. Some small
        // training/test shapes are represented with storage-tiled layouts that
        // cannot be passed directly to cuBLAS.
        let fallback_grad = grad.clone();
        let fallback_weights = dense_weights.clone();
        let device = grad.device().without_autodiff();
        let grad_f16 = grad.cast(compute_dtype);
        let output = Tensor::<2>::empty([batch, in_features], &device);
        let grad_cuda = materialize_cuda_2d(grad_f16)?;
        let weights_cuda = materialize_cuda_2d(dense_weights)?;
        let output_cuda = materialize_cuda_2d(output.clone())?;

        let is_contiguous = |tensor: &burn_cubecl::tensor::CubeTensor, rows: usize, cols: usize| {
            let shape = tensor.meta.shape();
            let strides = tensor.meta.strides();
            shape[0] == rows && shape[1] == cols && strides[0] == cols && strides[1] == 1
        };
        if grad_cuda.dtype != compute_dtype
            || weights_cuda.dtype != compute_dtype
            || output_cuda.dtype != DType::F32
            || !is_contiguous(&grad_cuda, batch, out_features)
            || !is_contiguous(&weights_cuda, out_features, in_features)
            || !is_contiguous(&output_cuda, batch, in_features)
        {
            // Same low-precision-input / FP32-output operation as cuBLAS, dispatched
            // through CubeCL so it can handle non-contiguous storage layouts.
            return Ok(fallback_grad
                .cast(compute_dtype)
                .matmul(fallback_weights)
                .cast(DType::F32));
        }

        let output_leading_dim = i32::try_from(output_cuda.meta.strides()[0])
            .map_err(|_| OctonionKernelError::DimensionOverflow)?;
        let output_cublas_dtype = cudarc::cublas::sys::cudaDataType::CUDA_R_32F;
        let cublas_dtype = if compute_dtype == DType::BF16 {
            cudarc::cublas::sys::cudaDataType::CUDA_R_16BF
        } else {
            cudarc::cublas::sys::cudaDataType::CUDA_R_16F
        };

        // Row-major dX[B,K] = grad[B,N] * W[N,K]. In column-major form,
        // dX^T[K,B] = W^T[K,N] * grad^T[N,B]; row-major buffers are already
        // the corresponding column-major transposes, so both operations are N.
        let handles = [
            weights_cuda.handle.clone(),
            grad_cuda.handle.clone(),
            output_cuda.handle.clone(),
        ];
        let client = grad_cuda.client.clone();
        let server_result = client
            .execute_on_server::<CudaServer, _, _>(move |server, stream_id| {
                server.with_cublas_buffers(stream_id, handles, move |handle, _stream, pointers| {
                    let [weights_ptr, grad_ptr, output_ptr] = pointers;
                    let alpha = 1.0f32;
                    let beta = 0.0f32;

                    // SAFETY: CubeCL pins all buffers and the cuBLAS handle uses
                    // this exact CubeCL stream, matching the forward GEMM path.
                    unsafe {
                        cudarc::cublas::result::gemm_ex(
                            handle,
                            cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
                            cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
                            in_features_i32,
                            batch_i32,
                            out_features_i32,
                            &alpha as *const f32 as *const std::ffi::c_void,
                            weights_ptr as usize as *const std::ffi::c_void,
                            cublas_dtype,
                            in_features_i32,
                            grad_ptr as usize as *const std::ffi::c_void,
                            cublas_dtype,
                            out_features_i32,
                            &beta as *const f32 as *const std::ffi::c_void,
                            output_ptr as usize as *mut std::ffi::c_void,
                            output_cublas_dtype,
                            output_leading_dim,
                            cudarc::cublas::sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                            cudarc::cublas::sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                        )
                    }
                    .map_err(|error| error.to_string())
                })
            })
            .map_err(|error| OctonionKernelError::BackendConversion(error.to_string()))?;
        server_result.map_err(OctonionKernelError::BackendConversion)?;

        Ok(output)
    }
}

/// Computes the structured weight gradient for an OctonionLinear operation.
///
/// `input` has shape `[batch, 8 * in_groups]`; `grad` has shape
/// `[batch, 8 * out_groups]`. The result has shape `[8, out_groups, in_groups]`.
pub fn octonion_backward_dw_cuda(
    input: Tensor<2>,
    grad: Tensor<2>,
) -> Result<Tensor<3>, OctonionKernelError> {
    static DW_KERNEL: OnceLock<String> = OnceLock::new();
    match DW_KERNEL
        .get_or_init(|| resolve_kernel_str(std::env::var("OCTOX_OCTONION_DW_KERNEL")))
        .as_str()
    {
        "tiled" => return octonion_backward_dw_cuda_tiled(input, grad),
        "dense_bf16" => {
            let [_, in_features] = input.dims();
            let [_, out_features] = grad.dims();
            let in_groups = in_features / 8;
            let out_groups = out_features / 8;
            let input_bf16 = input.cast(DType::BF16);
            return octonion_backward_dw_dense_bf16_cuda(input_bf16, grad, out_groups, in_groups);
        }
        "dense_fp16" => {
            let [_, in_features] = input.dims();
            let [_, out_features] = grad.dims();
            let in_groups = in_features / 8;
            let out_groups = out_features / 8;
            let input_f16 = input.cast(DType::F16);
            return octonion_backward_dw_dense_fp16_cuda(input_f16, grad, out_groups, in_groups);
        }
        _ => {}
    }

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
    let input = materialize_cuda_2d(input)?;
    let grad = materialize_cuda_2d(grad)?;
    check_tiled_cubecl("input")?;
    check_tiled_cubecl("grad")?;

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
    let dw_cuda = materialize_cuda_3d(dw.clone())?;

    octonion_backward_dw_kernel::launch(
        &grad.client,
        CubeCount::Static(cube_count, 1, 1),
        CubeDim::new_1d(256),
        grad.clone().into_tensor_arg(),
        input.clone().into_tensor_arg(),
        dw_cuda.clone().into_tensor_arg(),
        batch,
        in_groups,
        out_groups,
    );

    Ok(dw)
}

/// Computes the structured Octonion weight gradient with each 8-lane subgroup
/// reducing the eight input components for one output weight.
pub fn octonion_backward_dw_cuda_tiled(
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
    let input = materialize_cuda_2d(input)?;
    let grad = materialize_cuda_2d(grad)?;
    check_tiled_cubecl("input")?;
    check_tiled_cubecl("grad")?;

    let output_len = 8usize
        .checked_mul(out_groups)
        .and_then(|len| len.checked_mul(in_groups))
        .ok_or(OctonionKernelError::DimensionOverflow)?;
    let cube_count = u32::try_from(output_len.div_ceil(32))
        .map_err(|_| OctonionKernelError::DimensionOverflow)?;
    let batch = u32::try_from(batch).map_err(|_| OctonionKernelError::DimensionOverflow)?;
    let in_groups = u32::try_from(in_groups).map_err(|_| OctonionKernelError::DimensionOverflow)?;
    let out_groups =
        u32::try_from(out_groups).map_err(|_| OctonionKernelError::DimensionOverflow)?;

    let dw = Tensor::<3>::empty([8, out_groups as usize, in_groups as usize], &device);
    let dw_cuda = materialize_cuda_3d(dw.clone())?;

    octonion_backward_dw_tiled_kernel::launch(
        &grad.client,
        CubeCount::Static(cube_count, 1, 1),
        CubeDim::new_1d(256),
        grad.clone().into_tensor_arg(),
        input.clone().into_tensor_arg(),
        dw_cuda.clone().into_tensor_arg(),
        batch,
        in_groups,
        out_groups,
    );

    Ok(dw)
}

/// BF16 variant of the dense octonion weight-gradient path.
pub fn octonion_backward_dw_dense_bf16_cuda(
    input_bf16: Tensor<2>,
    grad: Tensor<2>,
    out_groups: usize,
    in_groups: usize,
) -> Result<Tensor<3>, OctonionKernelError> {
    octonion_backward_dw_dense_fp16_cuda(input_bf16, grad, out_groups, in_groups)
}

/// Computes compact dW using FP16 or BF16 dense GEMM, then exact octonion contraction.
/// The result and optimizer-facing gradients remain FP32.
pub fn octonion_backward_dw_dense_fp16_cuda(
    input_f16: Tensor<2>,
    grad: Tensor<2>,
    out_groups: usize,
    in_groups: usize,
) -> Result<Tensor<3>, OctonionKernelError> {
    let [batch, in_features] = input_f16.dims();
    let [grad_batch, out_features] = grad.dims();
    if batch == 0
        || batch != grad_batch
        || in_features == 0
        || out_features == 0
        || in_features % 8 != 0
        || out_features % 8 != 0
    {
        return Err(OctonionKernelError::InvalidShape);
    }
    if input_f16.device() != grad.device() {
        return Err(OctonionKernelError::DeviceMismatch);
    }
    let compute_dtype = input_f16.dtype();
    if compute_dtype != DType::F16 && compute_dtype != DType::BF16 {
        return Err(OctonionKernelError::UnsupportedDType("low-precision input"));
    }
    if grad.dtype() != DType::F32 {
        return Err(OctonionKernelError::UnsupportedDType("grad"));
    }

    // BF16 uses low-precision GEMM operands with FP32 accumulation/output
    // in the cuBLAS path below, then contracts the dense gradient in FP32.
    // Keep the validated FP32 reference path available when cuBLAS is disabled.

    #[cfg(not(feature = "cublas-gemm"))]
    {
        let dense_grad = grad.cast(compute_dtype).transpose().matmul(input_f16);
        let contracted = if compute_dtype == DType::BF16 {
            octonion_dense_contract_dw_bf16_cuda(dense_grad, out_groups, in_groups)
        } else {
            octonion_dense_contract_dw_f16_cuda(dense_grad, out_groups, in_groups)
        };
        return contracted
            .map_err(|error| OctonionKernelError::BackendConversion(error.to_string()));
    }

    #[cfg(feature = "cublas-gemm")]
    {
        let batch_i32 = i32::try_from(batch).map_err(|_| OctonionKernelError::DimensionOverflow)?;
        let in_features_i32 =
            i32::try_from(in_features).map_err(|_| OctonionKernelError::DimensionOverflow)?;
        let out_features_i32 =
            i32::try_from(out_features).map_err(|_| OctonionKernelError::DimensionOverflow)?;

        let device = input_f16.device().without_autodiff();
        // Keep the original autodiff tensors for the CubeCL fallback. Some
        // Burn operations produce storage-tiled layouts that cuBLAS cannot use.
        let fallback_input = input_f16.clone();
        let fallback_grad = grad.clone();

        // BF16 GEMM consumes BF16 operands but writes FP32 output with FP32
        // accumulation, avoiding an extra rounding step before octonion contraction.
        let output_dtype = if compute_dtype == DType::BF16 {
            DType::F32
        } else {
            compute_dtype
        };
        let output = Tensor::<2>::empty([out_features, in_features], (&device, output_dtype));
        let input_cuda = materialize_cuda_2d(input_f16)?;
        let grad_cuda = materialize_cuda_2d(grad.cast(compute_dtype))?;
        let output_cuda = materialize_cuda_2d(output.clone())?;

        let is_contiguous = |tensor: &burn_cubecl::tensor::CubeTensor, rows: usize, cols: usize| {
            let shape = tensor.meta.shape();
            let strides = tensor.meta.strides();
            shape[0] == rows && shape[1] == cols && strides[0] == cols && strides[1] == 1
        };
        if input_cuda.dtype != compute_dtype
            || grad_cuda.dtype != compute_dtype
            || output_cuda.dtype != output_dtype
            || !is_contiguous(&input_cuda, batch, in_features)
            || !is_contiguous(&grad_cuda, batch, out_features)
            || output_cuda.meta.shape()[0] != out_features
            || output_cuda.meta.shape()[1] != in_features
            || output_cuda.meta.strides()[1] != 1
            || output_cuda.meta.strides()[0] < in_features
        {
            // Match the non-cuBLAS path: form the low-precision dense gradient with
            // CubeCL, then run the same octonion contraction kernel.
            let dense_grad = fallback_grad
                .cast(compute_dtype)
                .transpose()
                .matmul(fallback_input);
            let contracted = if compute_dtype == DType::BF16 {
                octonion_dense_contract_dw_bf16_cuda(dense_grad, out_groups, in_groups)
            } else {
                octonion_dense_contract_dw_f16_cuda(dense_grad, out_groups, in_groups)
            };
            return contracted
                .map_err(|error| OctonionKernelError::BackendConversion(error.to_string()));
        }

        let output_leading_dim = i32::try_from(output_cuda.meta.strides()[0])
            .map_err(|_| OctonionKernelError::DimensionOverflow)?;
        let output_cublas_dtype = if output_dtype == DType::F32 {
            cudarc::cublas::sys::cudaDataType::CUDA_R_32F
        } else if compute_dtype == DType::BF16 {
            cudarc::cublas::sys::cudaDataType::CUDA_R_16BF
        } else {
            cudarc::cublas::sys::cudaDataType::CUDA_R_16F
        };
        let cublas_dtype = if compute_dtype == DType::BF16 {
            cudarc::cublas::sys::cudaDataType::CUDA_R_16BF
        } else {
            cudarc::cublas::sys::cudaDataType::CUDA_R_16F
        };

        // Row-major dense_grad[N,K] = grad[B,N]^T * input[B,K].
        // In column-major form: dense_grad^T[K,N] = input^T[K,B] * grad[B,N].
        let handles = [
            input_cuda.handle.clone(),
            grad_cuda.handle.clone(),
            output_cuda.handle.clone(),
        ];
        let client = input_cuda.client.clone();
        let server_result = client
            .execute_on_server::<CudaServer, _, _>(move |server, stream_id| {
                server.with_cublas_buffers(stream_id, handles, move |handle, _stream, pointers| {
                    let [input_ptr, grad_ptr, output_ptr] = pointers;
                    let alpha = 1.0f32;
                    let beta = 0.0f32;

                    // SAFETY: CubeCL pins all buffers and the cuBLAS handle uses
                    // this exact CubeCL stream, matching the forward GEMM path.
                    unsafe {
                        cudarc::cublas::result::gemm_ex(
                            handle,
                            cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
                            cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T,
                            in_features_i32,
                            out_features_i32,
                            batch_i32,
                            &alpha as *const f32 as *const std::ffi::c_void,
                            input_ptr as usize as *const std::ffi::c_void,
                            cublas_dtype,
                            in_features_i32,
                            grad_ptr as usize as *const std::ffi::c_void,
                            cublas_dtype,
                            out_features_i32,
                            &beta as *const f32 as *const std::ffi::c_void,
                            output_ptr as usize as *mut std::ffi::c_void,
                            output_cublas_dtype,
                            output_leading_dim,
                            cudarc::cublas::sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                            cudarc::cublas::sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                        )
                    }
                    .map_err(|error| error.to_string())
                })
            })
            .map_err(|error| OctonionKernelError::BackendConversion(error.to_string()))?;
        server_result.map_err(OctonionKernelError::BackendConversion)?;

        let contracted = if compute_dtype == DType::BF16 {
            octonion_dense_contract_dw_f32_cuda(output, out_groups, in_groups)
        } else {
            octonion_dense_contract_dw_f16_cuda(output, out_groups, in_groups)
        };
        contracted.map_err(|error| OctonionKernelError::BackendConversion(error.to_string()))
    }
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
fn octonion_backward_dw_tiled_kernel(
    grad: &CubeTensor<f32>,
    input: &CubeTensor<f32>,
    dw: &mut CubeTensor<f32>,
    batch: u32,
    in_groups: u32,
    out_groups: u32,
) {
    let lane = UNIT_POS_PLANE as usize;
    let component_in = lane % 8;
    let output_index = ABSOLUTE_POS as usize / 8;
    let output_len = 8 * out_groups as usize * in_groups as usize;

    if output_index < output_len {
        let parameters_per_component = out_groups as usize * in_groups as usize;
        let a = output_index / parameters_per_component;
        let rem = output_index % parameters_per_component;
        let j = rem / in_groups as usize;
        let i = rem % in_groups as usize;
        let mut partial_sum = 0.0f32;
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

        for n in 0..batch as usize {
            let c = a ^ component_in;
            let grad_index = n * grad.stride(0) + (j * 8 + c) * grad.stride(1);
            let input_index = n * input.stride(0) + (i * 8 + component_in) * input.stride(1);
            let product = grad[grad_index] * input[input_index];
            if (sign_mask >> component_in as u32) & 1 == 0 {
                partial_sum += product;
            } else {
                partial_sum -= product;
            }
        }

        let sum_1 = partial_sum + plane_shuffle_xor(partial_sum, 1);
        let sum_2 = sum_1 + plane_shuffle_xor(sum_1, 2);
        let sum_4 = sum_2 + plane_shuffle_xor(sum_2, 4);
        let dw_offset = a * dw.stride(0) + j * dw.stride(1) + i * dw.stride(2);
        if component_in == 0 {
            dw[dw_offset] = sum_4;
        }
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

#[cube(launch)]
fn octonion_forward_tensor_core_kernel(
    input: &CubeTensor<f32>,
    weights: &CubeTensor<f32>,
    output: &mut CubeTensor<f32>,
    batch: u32,
    in_groups: u32,
    out_groups: u32,
    out_features: u32,
) {
    let tile_m = CUBE_POS_Y as usize * 16;
    let tile_n = CUBE_POS_X as usize * 16;
    let lane = UNIT_POS as usize;
    let mut lhs = Shared::<[f16]>::new_slice(256usize);
    let mut rhs = Shared::<[f16]>::new_slice(256usize);
    let mut result = Shared::<[f32]>::new_slice(256usize);
    let accumulator = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::Undefined,
        0.0,
    );
    for p in 0..256usize {
        if p % 32 == lane {
            result[p] = 0.0;
        }
    }
    let acc = accumulator;
    let k_tiles = (in_groups as usize * 8).div_ceil(16);
    for kt in 0..k_tiles {
        for p in 0..256usize {
            if p % 32 == lane {
                let row = p / 16;
                let col = p % 16;
                let global_row = tile_m + row;
                let global_k = kt * 16 + col;
                lhs[p] = if global_row < batch as usize && global_k < in_groups as usize * 8 {
                    f16::cast_from(input[global_row * input.stride(0) + global_k * input.stride(1)])
                } else {
                    f16::cast_from(0.0f32)
                };
                let global_k_b = kt * 16 + row;
                let global_col = tile_n + col;
                if global_k_b < in_groups as usize * 8 && global_col < out_groups as usize * 8 {
                    let b = global_k_b % 8;
                    let c = global_col % 8;
                    let a = b ^ c;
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
                    let value = weights[a * weights.stride(0)
                        + (global_col / 8) * weights.stride(1)
                        + (global_k_b / 8) * weights.stride(2)];
                    rhs[p] = if (sign_mask >> b as u32) & 1 == 0 {
                        f16::cast_from(value)
                    } else {
                        f16::cast_from(-value)
                    };
                } else {
                    rhs[p] = f16::cast_from(0.0f32);
                }
            }
        }
        sync_plane();
        let a_mat = cmma::Matrix::<f16>::from_slice(
            cmma::MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            cmma::MatrixLayout::RowMajor,
            lhs.inner_ref(),
            16u32,
        );
        let b_mat = cmma::Matrix::<f16>::from_slice(
            cmma::MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            cmma::MatrixLayout::RowMajor,
            rhs.inner_ref(),
            16u32,
        );
        cmma::execute(&a_mat, &b_mat, &acc, &acc);
    }
    cmma::store(
        result.inner_mut(),
        &acc,
        16u32,
        cmma::MatrixLayout::RowMajor,
    );
    sync_plane();
    let output_stride_0 = output.stride(0);
    let output_stride_1 = output.stride(1);
    for p in 0..256usize {
        if p % 32 == lane {
            let row = p / 16;
            let col = p % 16;
            let global_row = tile_m + row;
            let global_col = tile_n + col;
            if global_row < batch as usize && global_col < out_features as usize {
                output[global_row * output_stride_0 + global_col * output_stride_1] = result[p];
            }
        }
    }
}

pub fn device_with_autodiff_context(
    device: burn::prelude::Device,
    strategy: Option<GradientCheckpointingStrategy>,
) -> burn::prelude::Device {
    match strategy {
        Some(GradientCheckpointingStrategy::Balanced) => device.autodiff().gradient_checkpointing(),
        Some(GradientCheckpointingStrategy::Disabled) => device.autodiff(),
        None => device,
    }
}

pub fn materialize_cuda_3d(
    tensor: Tensor<3>,
) -> Result<burn_cubecl::tensor::CubeTensor, OctonionKernelError> {
    let primitive = tensor
        .without_autodiff()
        .try_into_primitive::<Cuda>()
        .map_err(|error| OctonionKernelError::BackendConversion(format!("{error:?}")))?;
    Ok(primitive
        .client
        .clone()
        .resolve_tensor_float::<burn_cubecl::CubeBackend>(primitive))
}

pub fn materialize_cuda_2d(
    tensor: Tensor<2>,
) -> Result<burn_cubecl::tensor::CubeTensor, OctonionKernelError> {
    let primitive = tensor
        .without_autodiff()
        .try_into_primitive::<Cuda>()
        .map_err(|error| OctonionKernelError::BackendConversion(format!("{error:?}")))?;
    Ok(primitive
        .client
        .clone()
        .resolve_tensor_float::<burn_cubecl::CubeBackend>(primitive))
}

fn check_tiled_cubecl(_name: &'static str) -> Result<(), OctonionKernelError> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::resolve_kernel_str;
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

    #[cfg(not(feature = "fusion"))]
    #[test]
    fn plane_shuffles_stay_within_each_eight_lane_group() {
        let device = Device::cuda(0);
        let output = BurnTensor::<1>::empty([32 * 8 * 2], &device);
        let output = output
            .without_autodiff()
            .try_into_primitive::<Cuda>()
            .expect("CUDA output primitive");
        // Keep the Fusion primitive for Burn's readback API, while resolving
        // the same tensor to its underlying CubeBackend allocation for the raw kernel.
        let output_readback = output.clone();
        let output = output
            .client
            .clone()
            .resolve_tensor_float::<burn_cubecl::CubeBackend>(output);

        plane_shuffle_probe::launch(
            &output.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(32),
            output.clone().into_tensor_arg(),
        );

        let actual = BurnTensor::<1>::from_primitive::<Cuda>(output_readback)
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

    #[test]
    fn kernel_selection_defaults_to_cublas_when_unset() {
        let default_val = resolve_kernel_str(Err(std::env::VarError::NotPresent));
        assert_eq!(default_val, "dense_fp16_cublas");
    }
}
