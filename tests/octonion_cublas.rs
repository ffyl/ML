#![cfg(feature = "cublas-gemm")]

use std::time::Instant;

use burn::backend::GradientCheckpointingStrategy;
use burn::prelude::*;
use octox::layers::octonion_cubecl::{
    octonion_backward_dw_cuda, octonion_backward_dx_cuda, octonion_forward_cuda,
    octonion_forward_cuda_autodiff, octonion_forward_cuda_dense_fp16,
    octonion_forward_cuda_dense_fp16_cublas,
};

fn values(len: usize, multiplier: usize, modulus: usize, divisor: f32) -> Vec<f32> {
    (0..len)
        .map(|index| {
            ((index.wrapping_mul(multiplier) % modulus) as f32 - modulus as f32 / 2.0)
                / divisor
        })
        .collect()
}

fn read(tensor: Tensor<2>) -> Vec<f32> {
    tensor
        .into_data()
        .try_to_vec::<f32>()
        .expect("read CUDA tensor")
}

fn relative_l2(actual: &[f32], expected: &[f32]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let difference = actual
        .iter()
        .zip(expected)
        .map(|(actual, expected)| {
            let difference = (*actual as f64) - (*expected as f64);
            difference * difference
        })
        .sum::<f64>();
    let reference = expected
        .iter()
        .map(|value| (*value as f64) * (*value as f64))
        .sum::<f64>();
    difference.sqrt() / reference.sqrt().max(1.0e-12)
}


fn average_forward_ms<F>(run: F) -> f64
where
    F: Fn() -> Tensor<2>,
{
    for _ in 0..2 {
        let _ = run().into_data();
    }
    let iterations = 6;
    let start = Instant::now();
    for _ in 0..iterations {
        let _ = run().into_data();
    }
    start.elapsed().as_secs_f64() * 1000.0 / iterations as f64
}

#[test]
fn cublas_gemm_matches_fp32_reference_and_preserves_octonion_gradients() {
    let device = Device::cuda(0);
    let strategy = GradientCheckpointingStrategy::Balanced;

    // This integration test runs in its own process, so the selector's OnceLock
    // sees this value before the first Octonion forward operation.
    unsafe {
        std::env::set_var("OCTOX_OCTONION_FORWARD_KERNEL", "dense_fp16_cublas");
        std::env::set_var("OCTOX_OCTONION_DW_KERNEL", "baseline");
    }

    // QKV, attention output, FFN expansion, and FFN contraction.
    for (batch, in_features, out_features) in [
        (2usize, 2048usize, 6144usize),
        (2, 2048, 2048),
        (2, 2048, 8192),
        (2, 8192, 2048),
    ] {
        let in_groups = in_features / 8;
        let out_groups = out_features / 8;
        let input_values = values(batch * in_features, 13, 61, 67.0);
        let weight_values = values(8 * out_groups * in_groups, 17, 71, 79.0);
        let upstream_values = values(batch * out_features, 19, 73, 83.0);

        let input = Tensor::<2>::from_data(
            TensorData::new(input_values, [batch, in_features]),
            &device,
        )
        .autodiff()
        .with_gradient_checkpointing_strategy(strategy)
        .require_grad();
        let weights = Tensor::<3>::from_data(
            TensorData::new(weight_values, [8, out_groups, in_groups]),
            &device,
        )
        .autodiff()
        .with_gradient_checkpointing_strategy(strategy)
        .require_grad();
        let upstream = Tensor::<2>::from_data(
            TensorData::new(upstream_values, [batch, out_features]),
            &device,
        )
        .autodiff()
        .with_gradient_checkpointing_strategy(strategy);

        let output = octonion_forward_cuda_autodiff(input.clone(), weights.clone())
            .expect("cuBLAS Octonion forward");
        let expected_output = octonion_forward_cuda(input.clone().inner(), weights.clone().inner())
            .expect("FP32 Octonion forward reference");
        let output_error = relative_l2(&read(output.clone().inner()), &read(expected_output));
        assert!(
            output_error < 2.0e-3,
            "forward relative L2 error for {in_features}->{out_features}: {output_error}"
        );

        let gradients = (output * upstream.clone()).sum().backward();
        let expected_dx = octonion_backward_dx_cuda(
            upstream.clone().inner(),
            weights.clone().inner(),
        )
        .expect("FP32 dX reference");
        let expected_dw = octonion_backward_dw_cuda(
            input.clone().inner(),
            upstream.clone().inner(),
        )
        .expect("FP32 dW reference");
        let actual_dx = read(input.grad(&gradients).expect("input gradient"));
        let actual_dw = weights
            .grad(&gradients)
            .expect("weight gradient")
            .into_data()
            .try_to_vec::<f32>()
            .expect("read weight gradient");
        let dx_expected = read(expected_dx);
        let dw_expected = expected_dw
            .into_data()
            .try_to_vec::<f32>()
            .expect("read expected dW");
        let dx_error = relative_l2(&actual_dx, &dx_expected);
        let dw_error = relative_l2(&actual_dw, &dw_expected);

        println!(
            "shape={in_features}->{out_features} relative_l2: forward={output_error:.6e} dX={dx_error:.6e} dW={dw_error:.6e}"
        );
        assert!(
            dx_error < 2.0e-2,
            "dX relative L2 error for {in_features}->{out_features}: {dx_error}"
        );
        assert!(
            dw_error < 2.0e-2,
            "dW relative L2 error for {in_features}->{out_features}: {dw_error}"
        );
    }

    // Small standalone comparison so the experiment can be evaluated without
    // running a full training epoch. Both paths include the same FP16 expansion
    // and input cast; only the dense matrix multiply implementation differs.
    let batch = 16usize;
    let in_features = 2048usize;
    let out_features = 8192usize;
    let in_groups = in_features / 8;
    let out_groups = out_features / 8;
    let input = Tensor::<2>::from_data(
        TensorData::new(
            values(batch * in_features, 13, 61, 67.0),
            [batch, in_features],
        ),
        &device,
    );
    let weights = Tensor::<3>::from_data(
        TensorData::new(
            values(8 * out_groups * in_groups, 17, 71, 79.0),
            [8, out_groups, in_groups],
        ),
        &device,
    );
    let burn_ms = average_forward_ms(|| {
        octonion_forward_cuda_dense_fp16(input.clone(), weights.clone())
            .expect("Burn dense FP16 forward benchmark")
    });
    let cublas_ms = average_forward_ms(|| {
        octonion_forward_cuda_dense_fp16_cublas(input.clone(), weights.clone())
            .expect("cuBLAS dense FP16 forward benchmark")
    });
    println!(
        "forward_microbench batch={batch} shape={in_features}->{out_features} burn_dense_fp16_ms={burn_ms:.3} cublas_gemm_ex_ms={cublas_ms:.3} speedup={:.3}x",
        burn_ms / cublas_ms
    );
}
