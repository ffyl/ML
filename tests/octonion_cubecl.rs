use burn::prelude::*;
#[cfg(feature = "cublas-gemm")]
use octox::layers::octonion_cubecl::octonion_forward_cuda_dense_bf16_cublas;
use octox::layers::octonion_cubecl::resolve_kernel_str;
use octox::layers::octonion_cubecl::{
    octonion_backward_dw_cuda, octonion_backward_dw_cuda_tiled,
    octonion_backward_dw_dense_bf16_cuda, octonion_backward_dx_cuda,
    octonion_backward_dx_dense_fp16_cuda, octonion_forward_cuda, octonion_forward_cuda_dense_fp16,
    octonion_forward_cuda_tensor_core, octonion_forward_cuda_tiled,
};
use octox::layers::octonion_dense::{
    octonion_dense_contract_dw_bf16_cuda, octonion_dense_contract_dw_f16_cuda,
    octonion_dense_expand_bf16_cuda, octonion_dense_expand_cuda,
};
use octox::layers::octonion_linear::OctonionLinear;
use octox::octonion::octonion_structure;

fn init_baseline_env() {
    unsafe {
        std::env::set_var("OCTOX_OCTONION_FORWARD_KERNEL", "baseline");
        std::env::set_var("OCTOX_OCTONION_DW_KERNEL", "baseline");
    }
}

#[test]
fn direct_cubecl_forward_matches_cpu_and_dense_cuda() {
    init_baseline_env();
    let device = Device::cuda(0);

    for (batch, in_groups, out_groups) in [(1usize, 1usize, 3usize), (2, 5, 2), (3, 3, 5)] {
        let in_features = 8 * in_groups;
        let out_features = 8 * out_groups;
        let weights_f64: Vec<f64> = (0..8 * out_groups * in_groups)
            .map(|i| ((i * 17 % 31) as f64 - 15.0) / 37.0)
            .collect();
        let input_f64: Vec<f64> = (0..batch * in_features)
            .map(|i| ((i * 13 % 29) as f64 - 14.0) / 23.0)
            .collect();
        let weights_f32: Vec<f32> = weights_f64.iter().map(|value| *value as f32).collect();
        let input_f32: Vec<f32> = input_f64.iter().map(|value| *value as f32).collect();

        let input = Tensor::<2>::from_data(
            TensorData::new(input_f32.clone(), [batch, in_features]),
            &device,
        );
        let weights = Tensor::<3>::from_data(
            TensorData::new(weights_f32.clone(), [8, out_groups, in_groups]),
            &device,
        );

        let layer = OctonionLinear::new(in_features, out_features, weights_f64);
        let expected = layer.forward_reference(&input_f64, batch);
        let dense = layer.dense_weight();
        let expanded = octonion_dense_expand_cuda(weights.clone())
            .expect("GPU dense octonion expansion")
            .cast(burn::tensor::DType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .expect("read expanded dense weights");
        for (index, (actual, expected)) in expanded.iter().zip(&dense).enumerate() {
            assert!(
                (f64::from(*actual) - expected).abs() < 1e-3,
                "GPU dense expansion mismatch at {index}: {actual} vs {expected}"
            );
        }
        let dense_f32: Vec<f32> = dense.iter().map(|value| *value as f32).collect();
        let dense_gpu = Tensor::<2>::from_data(
            TensorData::new(dense_f32, [out_features, in_features]),
            &device,
        );
        let dense_output = input.clone().matmul(dense_gpu.transpose());
        let dense_output = dense_output
            .into_data()
            .try_to_vec::<f32>()
            .expect("read dense CUDA output");

        let actual = octonion_forward_cuda(input.clone(), weights.clone())
            .expect("direct CubeCL forward")
            .into_data()
            .try_to_vec::<f32>()
            .expect("read direct CUDA output");
        let tiled = octonion_forward_cuda_tiled(input, weights)
            .expect("tiled CubeCL forward")
            .into_data()
            .try_to_vec::<f32>()
            .expect("read tiled CUDA output");
        let tensor_core = octonion_forward_cuda_tensor_core(
            Tensor::<2>::from_data(
                TensorData::new(input_f32.clone(), [batch, in_features]),
                &device,
            ),
            Tensor::<3>::from_data(
                TensorData::new(weights_f32.clone(), [8, out_groups, in_groups]),
                &device,
            ),
        )
        .expect("Tensor Core CubeCL forward")
        .into_data()
        .try_to_vec::<f32>()
        .expect("read Tensor Core CUDA output");
        let dense_fp16 = octonion_forward_cuda_dense_fp16(
            Tensor::<2>::from_data(
                TensorData::new(input_f32.clone(), [batch, in_features]),
                &device,
            ),
            Tensor::<3>::from_data(
                TensorData::new(weights_f32.clone(), [8, out_groups, in_groups]),
                &device,
            ),
        )
        .expect("Burn FP16 dense GEMM forward")
        .into_data()
        .try_to_vec::<f32>()
        .expect("read Burn FP16 dense GEMM output");

        for (((((expected, actual), tiled), tensor_core), dense_fp16), dense) in expected
            .iter()
            .zip(actual)
            .zip(tiled)
            .zip(tensor_core)
            .zip(dense_fp16)
            .zip(dense_output)
        {
            assert!(
                (expected - f64::from(actual)).abs() < 1e-4,
                "direct kernel mismatch: expected {expected}, got {actual}"
            );
            assert!(
                (expected - f64::from(tiled)).abs() < 1e-4,
                "tiled kernel mismatch: expected {expected}, got {tiled}"
            );
            assert!(
                (expected - f64::from(tensor_core)).abs() < 3e-3,
                "Tensor Core kernel mismatch: expected {expected}, got {tensor_core}"
            );
            assert!(
                (expected - f64::from(dense_fp16)).abs() < 3e-3,
                "Burn FP16 dense GEMM mismatch: expected {expected}, got {dense_fp16}"
            );
            assert!(
                (actual - tiled).abs() < 1e-4,
                "baseline/tiled mismatch: baseline {actual}, tiled {tiled}"
            );
            let dense_error = (f64::from(actual) - f64::from(dense)).abs();
            assert!(
                dense_error < 1e-3,
                "dense CUDA mismatch: direct {actual}, dense {dense}, error {dense_error}"
            );
            let tiled_dense_error = (f64::from(tiled) - f64::from(dense)).abs();
            assert!(
                tiled_dense_error < 1e-3,
                "dense CUDA mismatch: tiled {tiled}, dense {dense}, error {tiled_dense_error}"
            );
        }
    }
}

#[test]
fn dense_fp16_matmul_gradients_contract_to_compact_octonion_gradients() {
    init_baseline_env();
    let device = Device::cuda(0);
    let batch = 3usize;
    let in_groups = 2usize;
    let out_groups = 3usize;
    let in_features = 8 * in_groups;
    let out_features = 8 * out_groups;
    let input_values: Vec<f32> = (0..batch * in_features)
        .map(|index| (index as f32 - 17.0) / 31.0)
        .collect();
    let grad_values: Vec<f32> = (0..batch * out_features)
        .map(|index| (index as f32 - 23.0) / 47.0)
        .collect();
    let weights_values: Vec<f32> = (0..8 * out_groups * in_groups)
        .map(|index| (index as f32 - 13.0) / 59.0)
        .collect();
    let input =
        Tensor::<2>::from_data(TensorData::new(input_values, [batch, in_features]), &device);
    let grad = Tensor::<2>::from_data(TensorData::new(grad_values, [batch, out_features]), &device);
    let weights = Tensor::<3>::from_data(
        TensorData::new(weights_values, [8, out_groups, in_groups]),
        &device,
    );
    let dense = octonion_dense_expand_cuda(weights.clone())
        .expect("dense weights")
        .cast(burn::tensor::DType::F16);
    let input_f16 = input.clone().cast(burn::tensor::DType::F16);
    let grad_f16 = grad.clone().cast(burn::tensor::DType::F16);
    let dense_dx = grad_f16
        .clone()
        .matmul(dense.clone())
        .cast(burn::tensor::DType::F32)
        .into_data()
        .try_to_vec::<f32>()
        .expect("read dense FP16 dX");
    let reference_dx = octonion_backward_dx_cuda(grad.clone(), weights)
        .expect("reference FP32 dX")
        .into_data()
        .try_to_vec::<f32>()
        .expect("read reference dX");
    for (index, (actual, expected)) in dense_dx.iter().zip(&reference_dx).enumerate() {
        assert!(
            (actual - expected).abs() < 3e-3,
            "dense FP16 dX mismatch at {index}: {actual} vs {expected}"
        );
    }

    let dense_dw = grad_f16.transpose().matmul(input_f16);
    let dense_dw_f32 = dense_dw
        .clone()
        .cast(burn::tensor::DType::F32)
        .into_data()
        .try_to_vec::<f32>()
        .expect("read expanded dense dW");
    for row in 0..out_features {
        for col in 0..in_features {
            let expected: f32 = (0..batch)
                .map(|n| {
                    let g = ((n * out_features + row) as f32 - 23.0) / 47.0;
                    let x = ((n * in_features + col) as f32 - 17.0) / 31.0;
                    g * x
                })
                .sum();
            let actual = dense_dw_f32[row * in_features + col];
            assert!(
                (actual - expected).abs() < 3e-3,
                "dense FP16 GEMM dW mismatch at ({row}, {col}): {actual} vs {expected}"
            );
        }
    }
    let compact_dw = octonion_dense_contract_dw_f16_cuda(dense_dw, out_groups, in_groups)
        .expect("compact dense FP16 dW")
        .into_data()
        .try_to_vec::<f32>()
        .expect("read compact dense dW");
    let reference_dw = octonion_backward_dw_cuda_tiled(
        Tensor::<2>::from_data(
            TensorData::new(
                (0..batch * in_features)
                    .map(|index| (index as f32 - 17.0) / 31.0)
                    .collect(),
                [batch, in_features],
            ),
            &device,
        ),
        Tensor::<2>::from_data(
            TensorData::new(
                (0..batch * out_features)
                    .map(|index| (index as f32 - 23.0) / 47.0)
                    .collect(),
                [batch, out_features],
            ),
            &device,
        ),
    )
    .expect("reference FP32 dW")
    .into_data()
    .try_to_vec::<f32>()
    .expect("read reference dW");
    for (index, (actual, expected)) in compact_dw.iter().zip(&reference_dw).enumerate() {
        assert!(
            (actual - expected).abs() < 5e-3,
            "dense FP16 compact dW mismatch at {index}: {actual} vs {expected}"
        );
    }
}

#[test]
fn sliced_cuda_views_keep_their_offset_and_strides() {
    init_baseline_env();
    let device = Device::cuda(0);
    let batch = 2usize;
    let in_groups = 5usize;
    let out_groups = 3usize;
    let in_features = 8 * in_groups;
    let out_features = 8 * out_groups;

    let alignment = {
        let probe = octox::layers::octonion_cubecl::materialize_cuda_2d(Tensor::<2>::zeros(
            [1, 1],
            &device,
        ))
        .expect("CUDA alignment probe");
        usize::try_from(probe.client.properties().memory.alignment)
            .expect("CUDA memory alignment fits usize")
    };
    let element_padding = alignment / std::mem::size_of::<f32>();
    assert!(element_padding > 0);
    assert_eq!(
        element_padding * std::mem::size_of::<f32>() % alignment,
        0,
        "CUDA alignment must be representable in FP32 elements"
    );

    let padded_batch = batch + 2 * element_padding;
    let input_base_data: Vec<f32> = (0..in_features * padded_batch)
        .map(|index| {
            let feature = index / padded_batch;
            let row = index % padded_batch;
            ((feature * 11 + row * 7) as f32 - 31.0) / 37.0
        })
        .collect();
    let input_data: Vec<f64> = (0..batch)
        .flat_map(|n| {
            (0..in_features).map({
                let input_base_data = &input_base_data;
                move |feature| {
                    f64::from(input_base_data[feature * padded_batch + element_padding + n])
                }
            })
        })
        .collect();
    let input_base = Tensor::<2>::from_data(
        TensorData::new(input_base_data, [in_features, padded_batch]),
        &device,
    );
    let input_view = input_base
        .clone()
        .swap_dims(0, 1)
        .slice([element_padding..element_padding + batch, 0..in_features]);

    let padded_in_groups = in_groups + 2 * element_padding;
    let weights_base_data: Vec<f32> = (0..8 * out_groups * padded_in_groups)
        .map(|index| ((index * 13 % 47) as f32 - 23.0) / 29.0)
        .collect();
    let weights_data: Vec<f64> = (0..8)
        .flat_map(|a| {
            (0..out_groups).flat_map({
                let weights_base_data = &weights_base_data;
                move |j| {
                    (0..in_groups).map({
                        let weights_base_data = weights_base_data;
                        move |i| {
                            f64::from(
                                weights_base_data[a * out_groups * padded_in_groups
                                    + j * padded_in_groups
                                    + element_padding
                                    + i],
                            )
                        }
                    })
                }
            })
        })
        .collect();
    let weights_base = Tensor::<3>::from_data(
        TensorData::new(weights_base_data, [8, out_groups, padded_in_groups]),
        &device,
    );
    let weights_view = weights_base.clone().slice([
        0..8,
        0..out_groups,
        element_padding..element_padding + in_groups,
    ]);

    let input_base_raw = octox::layers::octonion_cubecl::materialize_cuda_2d(input_base)
        .expect("input base CUDA primitive");
    let input_view_raw = octox::layers::octonion_cubecl::materialize_cuda_2d(input_view.clone())
        .expect("input view CUDA primitive");
    let weights_base_raw = octox::layers::octonion_cubecl::materialize_cuda_3d(weights_base)
        .expect("weights base CUDA primitive");
    let weights_view_raw =
        octox::layers::octonion_cubecl::materialize_cuda_3d(weights_view.clone())
            .expect("weights view CUDA primitive");

    assert_eq!(
        input_base_raw.handle.clone().binding().memory.id(),
        input_view_raw.handle.clone().binding().memory.id(),
        "input slice must alias its original allocation"
    );
    assert_eq!(
        weights_base_raw.handle.clone().binding().memory.id(),
        weights_view_raw.handle.clone().binding().memory.id(),
        "weight slice must alias its original allocation"
    );
    assert!(input_view_raw.handle.offset_start.unwrap_or(0) > 0);
    assert!(weights_view_raw.handle.offset_start.unwrap_or(0) > 0);
    assert_eq!(input_view_raw.meta.strides()[0], 1);
    assert!(input_view_raw.meta.strides()[1] > 1);
    assert_eq!(weights_view_raw.meta.strides()[2], 1);
    assert!(weights_view_raw.meta.strides()[1] > in_groups);

    let layer = OctonionLinear::new(
        in_features,
        out_features,
        weights_data.iter().copied().collect(),
    );
    let expected = layer.forward_reference(&input_data, batch);
    let baseline = octonion_forward_cuda(input_view.clone(), weights_view.clone())
        .expect("baseline sliced-view forward")
        .into_data()
        .try_to_vec::<f32>()
        .expect("read baseline sliced-view result");
    let tiled = octonion_forward_cuda_tiled(input_view, weights_view)
        .expect("tiled sliced-view forward")
        .into_data()
        .try_to_vec::<f32>()
        .expect("read tiled sliced-view result");

    for ((expected, baseline), tiled) in expected.iter().zip(baseline).zip(tiled) {
        assert!(
            (expected - f64::from(baseline)).abs() < 1e-4,
            "baseline sliced-view mismatch: expected {expected}, got {baseline}"
        );
        assert!(
            (expected - f64::from(tiled)).abs() < 1e-4,
            "tiled sliced-view mismatch: expected {expected}, got {tiled}"
        );
        assert!(
            (baseline - tiled).abs() < 1e-4,
            "sliced baseline/tiled mismatch: baseline {baseline}, tiled {tiled}"
        );
    }
}

fn cpu_backward_reference(
    input: &[f64],
    weights: &[f64],
    grad: &[f64],
    batch: usize,
    in_groups: usize,
    out_groups: usize,
) -> (Vec<f64>, Vec<f64>) {
    let structure = octonion_structure();
    let mut dx = vec![0.0; batch * in_groups * 8];
    let mut dw = vec![0.0; 8 * out_groups * in_groups];

    for n in 0..batch {
        for i in 0..in_groups {
            for b in 0..8 {
                for j in 0..out_groups {
                    for a in 0..8 {
                        let c = a ^ b;
                        let grad_index = n * out_groups * 8 + j * 8 + c;
                        let weight_index = a * out_groups * in_groups + j * in_groups + i;
                        dx[n * in_groups * 8 + i * 8 + b] +=
                            structure[a][b][c] * weights[weight_index] * grad[grad_index];
                    }
                }
            }
        }
    }

    for a in 0..8 {
        for j in 0..out_groups {
            for i in 0..in_groups {
                let weight_index = a * out_groups * in_groups + j * in_groups + i;
                for n in 0..batch {
                    for b in 0..8 {
                        let c = a ^ b;
                        let grad_index = n * out_groups * 8 + j * 8 + c;
                        let input_index = n * in_groups * 8 + i * 8 + b;
                        dw[weight_index] +=
                            structure[a][b][c] * grad[grad_index] * input[input_index];
                    }
                }
            }
        }
    }

    (dx, dw)
}

fn cuda_backward(
    input: &[f32],
    weights: &[f32],
    grad: &[f32],
    batch: usize,
    in_groups: usize,
    out_groups: usize,
) -> (Vec<f32>, Vec<f32>) {
    let device = Device::cuda(0);
    let input = Tensor::<2>::from_data(
        TensorData::new(input.to_vec(), [batch, in_groups * 8]),
        &device,
    );
    let weights = Tensor::<3>::from_data(
        TensorData::new(weights.to_vec(), [8, out_groups, in_groups]),
        &device,
    );
    let grad = Tensor::<2>::from_data(
        TensorData::new(grad.to_vec(), [batch, out_groups * 8]),
        &device,
    );

    let dx = octonion_backward_dx_cuda(grad.clone(), weights)
        .expect("CUDA dX kernel")
        .into_data()
        .try_to_vec::<f32>()
        .expect("read CUDA dX");
    let dw = octonion_backward_dw_cuda(input, grad)
        .expect("CUDA dW kernel")
        .into_data()
        .try_to_vec::<f32>()
        .expect("read CUDA dW");
    (dx, dw)
}

fn max_abs_error_f32_f64(actual: &[f32], expected: &[f64]) -> f64 {
    actual
        .iter()
        .zip(expected)
        .map(|(actual, expected)| (f64::from(*actual) - expected).abs())
        .fold(0.0, f64::max)
}

#[test]
fn cuda_backward_gradients_match_cpu_reference_for_multiple_batches_and_groups() {
    init_baseline_env();
    for (batch, in_groups, out_groups) in [(1usize, 2usize, 3usize), (2, 4, 2), (8, 3, 5)] {
        let input: Vec<f32> = (0..batch * in_groups * 8)
            .map(|index| ((index * 17 % 53) as f32 - 26.0) / 61.0)
            .collect();
        let weights: Vec<f32> = (0..8 * out_groups * in_groups)
            .map(|index| ((index * 19 % 59) as f32 - 29.0) / 67.0)
            .collect();
        let grad: Vec<f32> = (0..batch * out_groups * 8)
            .map(|index| ((index * 23 % 47) as f32 - 23.0) / 53.0)
            .collect();

        let input_f64: Vec<f64> = input.iter().map(|value| f64::from(*value)).collect();
        let weights_f64: Vec<f64> = weights.iter().map(|value| f64::from(*value)).collect();
        let grad_f64: Vec<f64> = grad.iter().map(|value| f64::from(*value)).collect();
        let (expected_dx, expected_dw) = cpu_backward_reference(
            &input_f64,
            &weights_f64,
            &grad_f64,
            batch,
            in_groups,
            out_groups,
        );
        let (actual_dx, actual_dw) =
            cuda_backward(&input, &weights, &grad, batch, in_groups, out_groups);
        let device = Device::cuda(0);
        let tiled_dw = octonion_backward_dw_cuda_tiled(
            Tensor::<2>::from_data(
                TensorData::new(input.clone(), [batch, in_groups * 8]),
                &device,
            ),
            Tensor::<2>::from_data(
                TensorData::new(grad.clone(), [batch, out_groups * 8]),
                &device,
            ),
        )
        .expect("tiled CUDA dW kernel")
        .into_data()
        .try_to_vec::<f32>()
        .expect("read tiled CUDA dW");

        let dx_error = max_abs_error_f32_f64(&actual_dx, &expected_dx);
        let dw_error = max_abs_error_f32_f64(&actual_dw, &expected_dw);
        let tiled_dw_error = max_abs_error_f32_f64(&tiled_dw, &expected_dw);
        println!(
            "batch={batch} in_groups={in_groups} out_groups={out_groups} \
             max_abs_dX={dx_error:.8e} max_abs_dW={dw_error:.8e}"
        );
        assert!(dx_error < 1e-4, "dX CPU-reference error: {dx_error}");
        assert!(dw_error < 1e-4, "dW CPU-reference error: {dw_error}");
        assert!(
            tiled_dw_error < 1e-4,
            "tiled dW CPU-reference error: {tiled_dw_error}"
        );
        assert!(actual_dx.iter().any(|value| value.abs() > 1e-6));
        assert!(actual_dw.iter().any(|value| value.abs() > 1e-6));
    }
}

fn scalar_loss(
    input: &[f64],
    weights: &[f64],
    grad: &[f64],
    batch: usize,
    in_groups: usize,
    out_groups: usize,
) -> f64 {
    let layer = OctonionLinear::new(in_groups * 8, out_groups * 8, weights.to_vec());
    layer
        .forward_reference(input, batch)
        .iter()
        .zip(grad)
        .map(|(output, grad)| output * grad)
        .sum()
}

#[test]
fn cuda_backward_gradients_pass_finite_difference_check() {
    init_baseline_env();
    let (batch, in_groups, out_groups) = (2usize, 2usize, 3usize);
    let input: Vec<f32> = (0..batch * in_groups * 8)
        .map(|index| ((index * 17 % 53) as f32 - 26.0) / 61.0)
        .collect();
    let weights: Vec<f32> = (0..8 * out_groups * in_groups)
        .map(|index| ((index * 19 % 59) as f32 - 29.0) / 67.0)
        .collect();
    let grad: Vec<f32> = (0..batch * out_groups * 8)
        .map(|index| ((index * 23 % 47) as f32 - 23.0) / 53.0)
        .collect();
    let input_f64: Vec<f64> = input.iter().map(|value| f64::from(*value)).collect();
    let weights_f64: Vec<f64> = weights.iter().map(|value| f64::from(*value)).collect();
    let grad_f64: Vec<f64> = grad.iter().map(|value| f64::from(*value)).collect();
    let (actual_dx, actual_dw) =
        cuda_backward(&input, &weights, &grad, batch, in_groups, out_groups);

    let epsilon = 1e-5;
    let mut max_dx_error = 0.0f64;
    let mut max_dw_error = 0.0f64;
    let mut max_relative_error = 0.0f64;

    for index in 0..input_f64.len() {
        let mut perturbed = input_f64.clone();
        perturbed[index] += epsilon;
        let loss_plus = scalar_loss(
            &perturbed,
            &weights_f64,
            &grad_f64,
            batch,
            in_groups,
            out_groups,
        );
        perturbed[index] -= 2.0 * epsilon;
        let loss_minus = scalar_loss(
            &perturbed,
            &weights_f64,
            &grad_f64,
            batch,
            in_groups,
            out_groups,
        );
        let finite_difference = (loss_plus - loss_minus) / (2.0 * epsilon);
        let error = (f64::from(actual_dx[index]) - finite_difference).abs();
        max_dx_error = max_dx_error.max(error);
        if finite_difference.abs() > 1e-2 {
            max_relative_error = max_relative_error.max(error / finite_difference.abs());
        }
    }

    for index in 0..weights_f64.len() {
        let mut perturbed = weights_f64.clone();
        perturbed[index] += epsilon;
        let loss_plus = scalar_loss(
            &input_f64, &perturbed, &grad_f64, batch, in_groups, out_groups,
        );
        perturbed[index] -= 2.0 * epsilon;
        let loss_minus = scalar_loss(
            &input_f64, &perturbed, &grad_f64, batch, in_groups, out_groups,
        );
        let finite_difference = (loss_plus - loss_minus) / (2.0 * epsilon);
        let error = (f64::from(actual_dw[index]) - finite_difference).abs();
        max_dw_error = max_dw_error.max(error);
        if finite_difference.abs() > 1e-2 {
            max_relative_error = max_relative_error.max(error / finite_difference.abs());
        }
    }

    println!(
        "finite difference: max_abs_dX={max_dx_error:.8e} \
         max_abs_dW={max_dw_error:.8e} max_relative={max_relative_error:.8e}"
    );
    assert!(
        max_dx_error < 1e-4,
        "finite-difference dX error: {max_dx_error}"
    );
    assert!(
        max_dw_error < 1e-4,
        "finite-difference dW error: {max_dw_error}"
    );
    assert!(
        max_relative_error < 1e-3,
        "finite-difference relative error: {max_relative_error}"
    );
}

#[test]
fn cuda_backward_kernels_preserve_zero_and_nonzero_gradient_behavior() {
    init_baseline_env();
    let (batch, in_groups, out_groups) = (2usize, 3usize, 2usize);
    let input: Vec<f32> = (0..batch * in_groups * 8)
        .map(|index| ((index * 7 % 37) as f32 - 18.0) / 41.0)
        .collect();
    let weights: Vec<f32> = (0..8 * out_groups * in_groups)
        .map(|index| ((index * 11 % 43) as f32 - 21.0) / 47.0)
        .collect();
    let grad: Vec<f32> = (0..batch * out_groups * 8)
        .map(|index| ((index * 13 % 31) as f32 - 15.0) / 37.0)
        .collect();

    let (dx, dw) = cuda_backward(&input, &weights, &grad, batch, in_groups, out_groups);
    assert!(dx.iter().any(|value| value.abs() > 1e-6));
    assert!(dw.iter().any(|value| value.abs() > 1e-6));

    let zero_grad = vec![0.0; grad.len()];
    let (dx, dw) = cuda_backward(&input, &weights, &zero_grad, batch, in_groups, out_groups);
    assert!(dx.iter().all(|value| *value == 0.0));
    assert!(dw.iter().all(|value| *value == 0.0));

    let zero_weights = vec![0.0; weights.len()];
    let (dx, _) = cuda_backward(&input, &zero_weights, &grad, batch, in_groups, out_groups);
    assert!(dx.iter().all(|value| *value == 0.0));

    let zero_input = vec![0.0; input.len()];
    let (_, dw) = cuda_backward(&zero_input, &weights, &grad, batch, in_groups, out_groups);
    assert!(dw.iter().all(|value| *value == 0.0));
}

#[test]
fn cuda_backward_kernels_respect_sliced_tensor_strides() {
    init_baseline_env();
    let device = Device::cuda(0);
    let (batch, in_groups, out_groups) = (2usize, 3usize, 2usize);
    let in_features = in_groups * 8;
    let out_features = out_groups * 8;
    let alignment = {
        let probe = octox::layers::octonion_cubecl::materialize_cuda_2d(Tensor::<2>::zeros(
            [1, 1],
            &device,
        ))
        .expect("CUDA alignment probe");
        usize::try_from(probe.client.properties().memory.alignment)
            .expect("CUDA memory alignment fits usize")
    };
    let padding = alignment / std::mem::size_of::<f32>();
    assert!(padding > 0);

    let padded_batch = batch + 2 * padding;
    let input_base_data: Vec<f32> = (0..in_features * padded_batch)
        .map(|index| ((index * 7 % 37) as f32 - 18.0) / 41.0)
        .collect();
    let input_values: Vec<f64> = (0..batch)
        .flat_map(|n| {
            (0..in_features).map({
                let input_base_data = &input_base_data;
                move |feature| f64::from(input_base_data[feature * padded_batch + padding + n])
            })
        })
        .collect();
    let input_base = Tensor::<2>::from_data(
        TensorData::new(input_base_data, [in_features, padded_batch]),
        &device,
    );
    let input_view = input_base
        .clone()
        .swap_dims(0, 1)
        .slice([padding..padding + batch, 0..in_features]);

    let padded_in_groups = in_groups + 2 * padding;
    let weights_base_data: Vec<f32> = (0..8 * out_groups * padded_in_groups)
        .map(|index| ((index * 11 % 43) as f32 - 21.0) / 47.0)
        .collect();
    let weights_values: Vec<f64> = (0..8)
        .flat_map(|a| {
            (0..out_groups).flat_map({
                let weights_base_data = &weights_base_data;
                move |j| {
                    (0..in_groups).map({
                        let weights_base_data = weights_base_data;
                        move |i| {
                            f64::from(
                                weights_base_data[a * out_groups * padded_in_groups
                                    + j * padded_in_groups
                                    + padding
                                    + i],
                            )
                        }
                    })
                }
            })
        })
        .collect();
    let weights_base = Tensor::<3>::from_data(
        TensorData::new(weights_base_data, [8, out_groups, padded_in_groups]),
        &device,
    );
    let weights_view =
        weights_base
            .clone()
            .slice([0..8, 0..out_groups, padding..padding + in_groups]);

    let grad_base_data: Vec<f32> = (0..out_features * padded_batch)
        .map(|index| ((index * 13 % 31) as f32 - 15.0) / 37.0)
        .collect();
    let grad_values: Vec<f64> = (0..batch)
        .flat_map(|n| {
            (0..out_features).map({
                let grad_base_data = &grad_base_data;
                move |feature| f64::from(grad_base_data[feature * padded_batch + padding + n])
            })
        })
        .collect();
    let grad_base = Tensor::<2>::from_data(
        TensorData::new(grad_base_data, [out_features, padded_batch]),
        &device,
    );
    let grad_view = grad_base
        .clone()
        .swap_dims(0, 1)
        .slice([padding..padding + batch, 0..out_features]);

    let input_raw = octox::layers::octonion_cubecl::materialize_cuda_2d(input_view.clone())
        .expect("sliced input CUDA primitive");
    let weights_raw = octox::layers::octonion_cubecl::materialize_cuda_3d(weights_view.clone())
        .expect("sliced weights CUDA primitive");
    let grad_raw = octox::layers::octonion_cubecl::materialize_cuda_2d(grad_view.clone())
        .expect("sliced grad CUDA primitive");
    assert!(input_raw.handle.offset_start.unwrap_or(0) > 0);
    assert!(weights_raw.handle.offset_start.unwrap_or(0) > 0);
    assert!(grad_raw.handle.offset_start.unwrap_or(0) > 0);
    assert!(input_raw.meta.strides()[1] > 1);
    assert!(weights_raw.meta.strides()[1] > in_groups);
    assert!(grad_raw.meta.strides()[1] > 1);

    let (expected_dx, expected_dw) = cpu_backward_reference(
        &input_values,
        &weights_values,
        &grad_values,
        batch,
        in_groups,
        out_groups,
    );
    let actual_dx = octonion_backward_dx_cuda(grad_view.clone(), weights_view)
        .expect("CUDA sliced dX kernel")
        .into_data()
        .try_to_vec::<f32>()
        .expect("read CUDA sliced dX");
    let actual_dw = octonion_backward_dw_cuda(input_view, grad_view)
        .expect("CUDA sliced dW kernel")
        .into_data()
        .try_to_vec::<f32>()
        .expect("read CUDA sliced dW");

    let dx_error = max_abs_error_f32_f64(&actual_dx, &expected_dx);
    let dw_error = max_abs_error_f32_f64(&actual_dw, &expected_dw);
    println!("sliced views: max_abs_dX={dx_error:.8e} max_abs_dW={dw_error:.8e}");
    assert!(dx_error < 1e-4, "sliced dX CPU-reference error: {dx_error}");
    assert!(dw_error < 1e-4, "sliced dW CPU-reference error: {dw_error}");
}

#[test]
fn default_octonion_kernel_uses_cublas_gemm() {
    assert_eq!(
        resolve_kernel_str(Err(std::env::VarError::NotPresent)),
        "dense_fp16_cublas"
    );
}

#[cfg(feature = "cublas-gemm")]
#[test]
fn bf16_dense_cublas_forward_and_backward_match_fp32_reference() {
    init_baseline_env();
    let device = Device::cuda(0);
    let batch = 4usize;
    let in_groups = 2usize;
    let out_groups = 3usize;
    let in_features = in_groups * 8;
    let out_features = out_groups * 8;
    let input_values: Vec<f32> = (0..batch * in_features)
        .map(|i| (i as f32 - 19.0) / 37.0)
        .collect();
    let weight_values: Vec<f32> = (0..8 * out_groups * in_groups)
        .map(|i| (i as f32 - 13.0) / 53.0)
        .collect();
    let grad_values: Vec<f32> = (0..batch * out_features)
        .map(|i| (i as f32 - 23.0) / 41.0)
        .collect();

    let input = Tensor::<2>::from_data(
        TensorData::new(input_values.clone(), [batch, in_features]),
        &device,
    );
    let weights = Tensor::<3>::from_data(
        TensorData::new(weight_values.clone(), [8, out_groups, in_groups]),
        &device,
    );
    let grad = Tensor::<2>::from_data(
        TensorData::new(grad_values.clone(), [batch, out_features]),
        &device,
    );

    let output = octonion_forward_cuda_dense_bf16_cublas(input.clone(), weights.clone())
        .expect("BF16 cuBLAS forward")
        .into_data()
        .try_to_vec::<f32>()
        .expect("read BF16 forward");
    let reference = OctonionLinear::new(
        in_features,
        out_features,
        weight_values.iter().map(|v| f64::from(*v)).collect(),
    )
    .forward_reference(
        &input_values
            .iter()
            .map(|v| f64::from(*v))
            .collect::<Vec<_>>(),
        batch,
    );
    for (index, (actual, expected)) in output.iter().zip(reference.iter()).enumerate() {
        assert!(
            (f64::from(*actual) - expected).abs() < 0.02,
            "BF16 forward mismatch at {index}: {actual} vs {expected}"
        );
    }

    let dense_bf16 =
        octonion_dense_expand_bf16_cuda(weights.clone()).expect("BF16 dense expansion");
    let dx = octonion_backward_dx_dense_fp16_cuda(grad.clone(), dense_bf16)
        .expect("BF16 dX")
        .into_data()
        .try_to_vec::<f32>()
        .expect("read BF16 dX");
    let reference_dx = octonion_backward_dx_cuda(grad.clone(), weights.clone())
        .expect("FP32 reference dX")
        .into_data()
        .try_to_vec::<f32>()
        .expect("read reference dX");
    for (index, (actual, expected)) in dx.iter().zip(reference_dx.iter()).enumerate() {
        assert!(
            (actual - expected).abs() < 0.02,
            "BF16 dX mismatch at {index}: {actual} vs {expected}"
        );
    }

    let input_bf16 = input.clone().cast(burn::tensor::DType::BF16);
    let compact_dw =
        octonion_backward_dw_dense_bf16_cuda(input_bf16, grad.clone(), out_groups, in_groups)
            .expect("BF16 dW")
            .into_data()
            .try_to_vec::<f32>()
            .expect("read BF16 dW");
    let reference_dw = octonion_backward_dw_cuda_tiled(input, grad)
        .expect("FP32 reference dW")
        .into_data()
        .try_to_vec::<f32>()
        .expect("read reference dW");
    for (index, (actual, expected)) in compact_dw.iter().zip(reference_dw.iter()).enumerate() {
        assert!(
            (actual - expected).abs() < 0.03,
            "BF16 dW mismatch at {index}: {actual} vs {expected}"
        );
    }

    let dense_grad = Tensor::<2>::from_data(
        TensorData::new(
            (0..out_features * in_features)
                .map(|i| (i as f32 - 29.0) / 61.0)
                .collect::<Vec<_>>(),
            [out_features, in_features],
        ),
        &device,
    )
    .cast(burn::tensor::DType::BF16);
    let compact_from_contract =
        octonion_dense_contract_dw_bf16_cuda(dense_grad, out_groups, in_groups)
            .expect("BF16 dense gradient contraction");
    assert_eq!(compact_from_contract.dims(), [8, out_groups, in_groups]);
}
