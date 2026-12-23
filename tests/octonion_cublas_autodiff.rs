use burn::prelude::*;
use octox::layers::octonion_cubecl::{
    octonion_backward_dw_cuda, octonion_backward_dx_cuda, octonion_forward_cuda_autodiff,
};

fn read<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor
        .into_data()
        .try_to_vec::<f32>()
        .expect("read CUDA tensor")
}

fn max_abs_error(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

#[test]
fn default_cublas_autodiff_backward_matches_fp32_reference_on_rectangular_shapes() {
    // This integration-test binary contains only this test, so the default
    // forward-kernel OnceLock is initialized without an environment override.
    unsafe {
        std::env::remove_var("OCTOX_OCTONION_FORWARD_KERNEL");
        // Use the original FP32 CubeCL kernel for the independent dW reference.
        std::env::set_var("OCTOX_OCTONION_DW_KERNEL", "baseline");
    }

    let device = Device::cuda(0);
    let (batch, in_groups, out_groups) = (3usize, 2usize, 4usize);
    let in_features = 8 * in_groups;
    let out_features = 8 * out_groups;

    let input_values: Vec<f32> = (0..batch * in_features)
        .map(|i| ((i * 17 % 43) as f32 - 21.0) / 53.0)
        .collect();
    let weight_values: Vec<f32> = (0..8 * out_groups * in_groups)
        .map(|i| ((i * 19 % 47) as f32 - 23.0) / 59.0)
        .collect();
    let upstream_values: Vec<f32> = (0..batch * out_features)
        .map(|i| ((i * 13 % 37) as f32 - 18.0) / 41.0)
        .collect();

    let input =
        Tensor::<2>::from_data(TensorData::new(input_values, [batch, in_features]), &device)
            .autodiff()
            .require_grad();
    let weights = Tensor::<3>::from_data(
        TensorData::new(weight_values, [8, out_groups, in_groups]),
        &device,
    )
    .autodiff()
    .require_grad();
    let upstream = Tensor::<2>::from_data(
        TensorData::new(upstream_values, [batch, out_features]),
        &device,
    );

    // No forward-kernel environment override: this exercises the default
    // dense_fp16_cublas forward and both custom autodiff backward closures.
    let output = octonion_forward_cuda_autodiff(input.clone(), weights.clone())
        .expect("default cuBLAS Octonion forward");
    let gradients = (output * upstream.clone()).sum().backward();

    let actual_dx = read(input.grad(&gradients).expect("autodiff dX"));
    let actual_dw = read(weights.grad(&gradients).expect("autodiff dW"));

    // Independent FP32 reference kernels, with no FP16 dense intermediates.
    let reference_dx = read(
        octonion_backward_dx_cuda(upstream.clone(), weights.clone().inner())
            .expect("FP32 reference dX"),
    );
    let reference_dw = read(
        octonion_backward_dw_cuda(input.clone().inner(), upstream).expect("FP32 reference dW"),
    );

    let dx_error = max_abs_error(&actual_dx, &reference_dx);
    let dw_error = max_abs_error(&actual_dw, &reference_dw);
    println!("default cuBLAS autodiff: max_abs_dX={dx_error:.8e} max_abs_dW={dw_error:.8e}");
    assert!(
        dx_error < 5e-3,
        "dX differs from FP32 reference: {dx_error}"
    );
    assert!(
        dw_error < 5e-3,
        "dW differs from FP32 reference: {dw_error}"
    );
}
