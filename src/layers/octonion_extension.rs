//! Fusion-registered Octonion operations.
//!
//! The forward call is recorded as one opaque Fusion operation. Its CubeBackend
//! implementation is the only place where the concrete CUDA tensors are
//! materialized for the optional cuBLAS call.

use burn::{
    backend::{
        Dispatch, backend_extension, tensor::FloatTensor,
        autodiff::{
            Autodiff, NodeId,
            checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
            grads::Gradients,
            ops::{Backward, Ops, OpsKind},
        },
    },
    tensor::{Shape, Tensor},
};
use burn::backend::cuda::Cuda;
use burn_cubecl::CubeBackend;

use crate::layers::octonion_cubecl::{
    OctonionKernelError,
    octonion_forward_selected_with_cache,
    octonion_backward_dx_cuda,
    octonion_backward_dx_dense_fp16_cuda,
    octonion_backward_dw_cuda,
    octonion_backward_dw_dense_fp16_cuda,
};
use crate::layers::octonion_dense::octonion_dense_expand_cuda;

/// Backend primitives for the structured Octonion forward and its gradients.
#[backend_extension(Autodiff, Cube, Fusion)]
pub trait OctonionExtension: burn::backend::Backend {
    #[fusion(dtype = input, shape = forward_shape(input, weights))]
    fn octonion_forward(
        input: FloatTensor<Self>,
        weights: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    #[fusion(dtype = grad, shape = dx_shape(grad, weights))]
    fn octonion_backward_dx(
        grad: FloatTensor<Self>,
        weights: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    #[fusion(dtype = input, shape = dw_shape(input, grad))]
    fn octonion_backward_dw(
        input: FloatTensor<Self>,
        grad: FloatTensor<Self>,
    ) -> FloatTensor<Self>;
}

fn forward_shape(input: &Shape, weights: &Shape) -> Shape {
    let [batch, in_features] = input.dims();
    let [components, out_groups, in_groups] = weights.dims();
    assert_eq!(components, 8, "Octonion weights must have eight components");
    assert_eq!(in_features, in_groups * 8, "Octonion input feature mismatch");
    Shape::new([batch, out_groups * 8])
}

fn dx_shape(grad: &Shape, weights: &Shape) -> Shape {
    let [batch, out_features] = grad.dims();
    let [components, out_groups, in_groups] = weights.dims();
    assert_eq!(components, 8, "Octonion weights must have eight components");
    assert_eq!(out_features, out_groups * 8, "Octonion output feature mismatch");
    Shape::new([batch, in_groups * 8])
}

fn dw_shape(input: &Shape, grad: &Shape) -> Shape {
    let [batch, in_features] = input.dims();
    let [grad_batch, out_features] = grad.dims();
    assert_eq!(batch, grad_batch, "Octonion gradient batch mismatch");
    assert_eq!(in_features % 8, 0, "Octonion input features must be divisible by eight");
    assert_eq!(out_features % 8, 0, "Octonion output features must be divisible by eight");
    Shape::new([8, out_features / 8, in_features / 8])
}

/// Public generic-free entry point. Validation happens before Fusion registers
/// the operation, so malformed dimensions fail at the call site.
pub fn octonion_forward_fusion(
    input: Tensor<2>,
    weights: Tensor<3>,
) -> Result<Tensor<2>, OctonionKernelError> {
    let [batch, in_features] = input.dims();
    let [components, out_groups, in_groups] = weights.dims();
    if components != 8
        || batch == 0
        || in_groups == 0
        || out_groups == 0
        || in_groups.checked_mul(8) != Some(in_features)
        || out_groups.checked_mul(8).is_none()
    {
        return Err(OctonionKernelError::InvalidShape);
    }
    if input.device() != weights.device() {
        return Err(OctonionKernelError::DeviceMismatch);
    }
    if input.dtype() != burn::tensor::DType::F32 {
        return Err(OctonionKernelError::UnsupportedDType("input"));
    }
    if weights.dtype() != burn::tensor::DType::F32 {
        return Err(OctonionKernelError::UnsupportedDType("weights"));
    }

    let output = Dispatch::octonion_forward(input.into_dispatch(), weights.into_dispatch());
    Ok(Tensor::from_dispatch(output))
}

impl OctonionExtension for CubeBackend {
    fn octonion_forward(
        input: FloatTensor<Self>,
        weights: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        // This is invoked by Fusion only when the queued operation executes
        // against the concrete CubeBackend. It is therefore safe to use the
        // existing CUDA/CubeCL implementation here: no Fusion tensor is
        // extracted or forced to resolve by the public forward path.
        let input = Tensor::<2>::from_primitive::<Cuda>(input);
        let weights = Tensor::<3>::from_primitive::<Cuda>(weights);
        let (output, _, _) = octonion_forward_selected_with_cache(input, weights)
            .unwrap_or_else(|error| panic!("Octonion Fusion forward failed: {error}"));
        output
            .try_into_primitive::<Cuda>()
            .unwrap_or_else(|error| panic!("cannot return Octonion forward primitive: {error:?}"))
    }

    fn octonion_backward_dx(
        grad: FloatTensor<Self>,
        weights: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        let grad = Tensor::<2>::from_primitive::<Cuda>(grad);
        let weights = Tensor::<3>::from_primitive::<Cuda>(weights);
        let result = if selected_dense_forward() {
            let dense = octonion_dense_expand_cuda(weights)
                .unwrap_or_else(|error| panic!("Octonion dense expansion for dX failed: {error}"));
            octonion_backward_dx_dense_fp16_cuda(grad, dense)
        } else {
            octonion_backward_dx_cuda(grad, weights)
        }
        .unwrap_or_else(|error| panic!("Octonion dX failed: {error}"));
        result
            .try_into_primitive::<Cuda>()
            .unwrap_or_else(|error| panic!("cannot return Octonion dX primitive: {error:?}"))
    }

    fn octonion_backward_dw(
        input: FloatTensor<Self>,
        grad: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        let input = Tensor::<2>::from_primitive::<Cuda>(input);
        let grad = Tensor::<2>::from_primitive::<Cuda>(grad);
        let result = if selected_dense_forward() {
            let [_, in_features] = input.dims();
            let [_, out_features] = grad.dims();
            octonion_backward_dw_dense_fp16_cuda(
                input.cast(burn::tensor::DType::F16),
                grad,
                out_features / 8,
                in_features / 8,
            )
        } else {
            octonion_backward_dw_cuda(input, grad)
        }
        .unwrap_or_else(|error| panic!("Octonion dW failed: {error}"));
        result
            .try_into_primitive::<Cuda>()
            .unwrap_or_else(|error| panic!("cannot return Octonion dW primitive: {error:?}"))
    }
}

fn selected_dense_forward() -> bool {
    let selected = crate::layers::octonion_cubecl::selected_forward_kernel();
    selected == "dense_fp16"
        || (cfg!(feature = "cublas-gemm") && selected == "dense_fp16_cublas")
}

impl<B: OctonionExtension, C: CheckpointStrategy> OctonionExtension for Autodiff<B, C> {
    fn octonion_forward(
        input: FloatTensor<Self>,
        weights: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct OctonionBackward;

        impl<B: OctonionExtension> Backward<B, 2> for OctonionBackward {
            type State = (Option<NodeId>, Option<NodeId>);

            fn backward(
                self,
                ops: Ops<Self::State, 2>,
                grads: &mut Gradients,
                checkpointer: &mut Checkpointer,
            ) {
                let [input_node, weights_node] = ops.parents;
                let (input_id, weights_id) = ops.state;
                let input = input_id.map(|id| checkpointer.retrieve_node_output::<FloatTensor<B>>(id));
                let weights = weights_id.map(|id| checkpointer.retrieve_node_output::<FloatTensor<B>>(id));
                let grad = grads.consume::<B>(&ops.node);

                if let Some(node) = input_node {
                    let weights = weights.expect("tracked Octonion input requires its weights");
                    let grad_input = B::octonion_backward_dx(grad.clone(), weights);
                    grads.register::<B>(node.id, grad_input);
                }
                if let Some(node) = weights_node {
                    let input = input.expect("tracked Octonion weights require their input");
                    let grad_weights = B::octonion_backward_dw(input, grad);
                    grads.register::<B>(node.id, grad_weights);
                }
            }
        }

        match OctonionBackward
            .prepare::<C>([input.node(), weights.node()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(mut prep) => {
                let input_id = if weights.is_tracked() {
                    Some(prep.checkpoint(&input))
                } else {
                    None
                };
                let weights_id = if input.is_tracked() {
                    Some(prep.checkpoint(&weights))
                } else {
                    None
                };
                let output = B::octonion_forward(
                    input.primitive().clone(),
                    weights.primitive().clone(),
                );
                prep.finish((input_id, weights_id), output)
            }
            OpsKind::UnTracked(prep) => {
                let output = B::octonion_forward(input.into_primitive(), weights.into_primitive());
                prep.finish(output)
            }
        }
    }
}fn selected_dense_forward() -> bool {
    let selected = crate::layers::octonion_cubecl::selected_forward_kernel();
    selected == "dense_fp16"
        || (cfg!(feature = "cublas-gemm") && selected == "dense_fp16_cublas")
}

impl<B: OctonionExtension, C: CheckpointStrategy> OctonionExtension for Autodiff<B, C> {
    fn octonion_forward(
        input: FloatTensor<Self>,
        weights: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct OctonionBackward;

        impl<B: OctonionExtension> Backward<B, 2> for OctonionBackward {
            type State = (NodeId, NodeId);

            fn backward(
                self,
                ops: Ops<Self::State, 2>,
                grads: &mut Gradients,
                checkpointer: &mut Checkpointer,
            ) {
                let [input_node, weights_node] = ops.parents;
                let (input_id, weights_id) = ops.state;
                let input: FloatTensor<B> = checkpointer.retrieve_node_output(input_id);
                let weights: FloatTensor<B> = checkpointer.retrieve_node_output(weights_id);
                let grad = grads.consume::<B>(&ops.node);

                let grad_input = B::octonion_backward_dx(grad.clone(), weights);
                let grad_weights = B::octonion_backward_dw(input, grad);

                if let Some(node) = input_node {
                    grads.register::<B>(node.id, grad_input);
                }
                if let Some(node) = weights_node {
                    grads.register::<B>(node.id, grad_weights);
                }
            }
        }

        match OctonionBackward
            .prepare::<C>([input.node(), weights.node()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(mut prep) => {
                let input_id = prep.checkpoint(&input);
                let weights_id = prep.checkpoint(&weights);
                let output = B::octonion_forward(
                    input.primitive().clone(),
                    weights.primitive().clone(),
                );
                prep.finish((input_id, weights_id), output)
            }
            OpsKind::UnTracked(prep) => {
                let output = B::octonion_forward(input.into_primitive(), weights.into_primitive());
                prep.finish(output)
            }
        }
    }
}
