use burn::backend::GradientCheckpointingStrategy;
use burn::module::Param;
use burn::prelude::*;
use octox::layers::octonion_cubecl::{
    octonion_backward_dw_cuda, octonion_backward_dx_cuda, octonion_forward_cuda_autodiff,
};

fn init_baseline_env() {
    unsafe {
        std::env::set_var("OCTOX_OCTONION_FORWARD_KERNEL", "baseline");
        std::env::set_var("OCTOX_OCTONION_DW_KERNEL", "baseline");
    }
}

fn tensor2(
    values: &[f32],
    batch: usize,
    features: usize,
    device: &Device,
    strategy: GradientCheckpointingStrategy,
) -> Tensor<2> {
    init_baseline_env();
    Tensor::<2>::from_data(TensorData::new(values.to_vec(), [batch, features]), device)
        .autodiff()
        .with_gradient_checkpointing_strategy(strategy)
}

fn tensor3(
    values: &[f32],
    shape: [usize; 3],
    device: &Device,
    strategy: GradientCheckpointingStrategy,
) -> Tensor<3> {
    init_baseline_env();
    Tensor::<3>::from_data(TensorData::new(values.to_vec(), shape), device)
        .autodiff()
        .with_gradient_checkpointing_strategy(strategy)
}

fn read_tensor<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor
        .into_data()
        .try_to_vec::<f32>()
        .expect("read CUDA tensor")
}

fn max_abs_difference(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0, f32::max)
}

fn reference_cuda_gradients(
    input: &Tensor<2>,
    weights: &Tensor<3>,
    grad: &Tensor<2>,
) -> (Vec<f32>, Vec<f32>) {
    let dx = octonion_backward_dx_cuda(grad.clone().inner(), weights.clone().inner())
        .expect("verified CUDA dX kernel");
    let dw = octonion_backward_dw_cuda(input.clone().inner(), grad.clone().inner())
        .expect("verified CUDA dW kernel");
    (read_tensor(dx), read_tensor(dw))
}

#[test]
fn autodiff_supports_default_cuda_autodiff_device_without_checkpointing() {
    let device = Device::cuda(0).autodiff();
    let input = Tensor::<2>::from_data(
        TensorData::new(vec![0.1f32; 2 * 16], [2, 16]),
        &device,
    )
    .require_grad();
    let weights = Tensor::<3>::from_data(
        TensorData::new(vec![0.2f32; 8 * 3 * 2], [8, 3, 2]),
        &device,
    )
    .require_grad();

    let output = octonion_forward_cuda_autodiff(input.clone(), weights.clone())
        .expect("forward on default CUDA autodiff device");
    let gradients = output.sum().backward();

    assert!(input.grad(&gradients).is_some());
    assert!(weights.grad(&gradients).is_some());
}

#[test]
fn autodiff_tracks_each_operand_with_both_checkpoint_strategies() {
    let device = Device::cuda(0);
    let (batch, in_groups, out_groups) = (2usize, 3usize, 2usize);
    let input_values: Vec<f32> = (0..batch * in_groups * 8)
        .map(|i| ((i * 17 % 53) as f32 - 26.0) / 61.0)
        .collect();
    let weight_values: Vec<f32> = (0..8 * out_groups * in_groups)
        .map(|i| ((i * 19 % 59) as f32 - 29.0) / 67.0)
        .collect();
    let grad_values: Vec<f32> = (0..batch * out_groups * 8)
        .map(|i| ((i * 23 % 47) as f32 - 23.0) / 53.0)
        .collect();

    for strategy in [
        GradientCheckpointingStrategy::Disabled,
        GradientCheckpointingStrategy::Balanced,
    ] {
        for (track_input, track_weights) in [(true, true), (true, false), (false, true)] {
            let input = if track_input {
                tensor2(&input_values, batch, in_groups * 8, &device, strategy).require_grad()
            } else {
                Tensor::<2>::from_data(
                    TensorData::new(input_values.clone(), [batch, in_groups * 8]),
                    &device,
                )
            };
            let weights = if track_weights {
                tensor3(
                    &weight_values,
                    [8, out_groups, in_groups],
                    &device,
                    strategy,
                )
                .require_grad()
            } else {
                Tensor::<3>::from_data(
                    TensorData::new(weight_values.clone(), [8, out_groups, in_groups]),
                    &device,
                )
            };
            let grad = tensor2(&grad_values, batch, out_groups * 8, &device, strategy);

            let output = octonion_forward_cuda_autodiff(input.clone(), weights.clone())
                .expect("Autodiff Octonion forward");
            let loss = (output * grad.clone()).sum();
            let gradients = loss.backward();
            let (expected_dx, expected_dw) = reference_cuda_gradients(&input, &weights, &grad);

            match input.grad(&gradients) {
                Some(actual) if track_input => {
                    let error = max_abs_difference(&read_tensor(actual), &expected_dx);
                    assert!(
                        error < 1e-4,
                        "dX mismatch for {strategy:?}, tracked=({track_input},{track_weights}): {error}"
                    );
                }
                None if !track_input => {}
                other => panic!(
                    "unexpected dX presence for {strategy:?}, tracked=({track_input},{track_weights}): {}",
                    other.is_some()
                ),
            }

            match weights.grad(&gradients) {
                Some(actual) if track_weights => {
                    let error = max_abs_difference(&read_tensor(actual), &expected_dw);
                    assert!(
                        error < 1e-4,
                        "dW mismatch for {strategy:?}, tracked=({track_input},{track_weights}): {error}"
                    );
                }
                None if !track_weights => {}
                other => panic!(
                    "unexpected dW presence for {strategy:?}, tracked=({track_input},{track_weights}): {}",
                    other.is_some()
                ),
            }
        }
    }
}

#[test]
fn autodiff_accumulates_gradients_from_multiple_octonion_calls() {
    let device = Device::cuda(0);
    let (batch, in_groups, out_groups) = (2usize, 2usize, 3usize);
    let input_values: Vec<f32> = (0..batch * in_groups * 8)
        .map(|i| ((i * 13 % 41) as f32 - 20.0) / 47.0)
        .collect();
    let weight_values: Vec<f32> = (0..8 * out_groups * in_groups)
        .map(|i| ((i * 17 % 43) as f32 - 21.0) / 59.0)
        .collect();
    let grad_a_values: Vec<f32> = (0..batch * out_groups * 8)
        .map(|i| ((i * 19 % 37) as f32 - 18.0) / 43.0)
        .collect();
    let grad_b_values: Vec<f32> = (0..batch * out_groups * 8)
        .map(|i| ((i * 11 % 31) as f32 - 15.0) / 41.0)
        .collect();

    for strategy in [
        GradientCheckpointingStrategy::Disabled,
        GradientCheckpointingStrategy::Balanced,
    ] {
        let input = tensor2(&input_values, batch, in_groups * 8, &device, strategy).require_grad();
        let weights = tensor3(
            &weight_values,
            [8, out_groups, in_groups],
            &device,
            strategy,
        )
        .require_grad();
        let grad_a = tensor2(&grad_a_values, batch, out_groups * 8, &device, strategy);
        let grad_b = tensor2(&grad_b_values, batch, out_groups * 8, &device, strategy);

        let output_a = octonion_forward_cuda_autodiff(input.clone(), weights.clone())
            .expect("first Autodiff Octonion forward");
        let output_b = octonion_forward_cuda_autodiff(input.clone(), weights.clone())
            .expect("second Autodiff Octonion forward");
        let loss = (output_a * grad_a.clone()).sum() + (output_b * grad_b.clone()).sum();
        let gradients = loss.backward();

        let (dx_a, dw_a) = reference_cuda_gradients(&input, &weights, &grad_a);
        let (dx_b, dw_b) = reference_cuda_gradients(&input, &weights, &grad_b);
        let expected_dx: Vec<f32> = dx_a.iter().zip(dx_b).map(|(a, b)| a + b).collect();
        let expected_dw: Vec<f32> = dw_a.iter().zip(dw_b).map(|(a, b)| a + b).collect();
        let actual_dx = read_tensor(input.grad(&gradients).expect("accumulated input gradient"));
        let actual_dw = read_tensor(
            weights
                .grad(&gradients)
                .expect("accumulated weight gradient"),
        );

        assert!(max_abs_difference(&actual_dx, &expected_dx) < 1e-4);
        assert!(max_abs_difference(&actual_dw, &expected_dw) < 1e-4);
    }
}

#[test]
fn autodiff_registers_gradient_for_burn_parameter() {
    let device = Device::cuda(0);
    let strategy = GradientCheckpointingStrategy::Balanced;
    let (batch, in_groups, out_groups) = (2usize, 3usize, 2usize);
    let input_values: Vec<f32> = (0..batch * in_groups * 8)
        .map(|i| ((i * 7 % 37) as f32 - 18.0) / 41.0)
        .collect();
    let weight_values: Vec<f32> = (0..8 * out_groups * in_groups)
        .map(|i| ((i * 11 % 43) as f32 - 21.0) / 47.0)
        .collect();
    let grad_values: Vec<f32> = (0..batch * out_groups * 8)
        .map(|i| ((i * 13 % 31) as f32 - 15.0) / 37.0)
        .collect();

    let input = tensor2(&input_values, batch, in_groups * 8, &device, strategy).require_grad();
    let weight_param = Param::from_tensor(tensor3(
        &weight_values,
        [8, out_groups, in_groups],
        &device,
        strategy,
    ));
    let weights = weight_param.val();
    let grad = tensor2(&grad_values, batch, out_groups * 8, &device, strategy);

    let output =
        octonion_forward_cuda_autodiff(input.clone(), weights.clone()).expect("parameter forward");
    let gradients = (output * grad.clone()).sum().backward();
    let actual_dw = read_tensor(
        weight_param
            .val()
            .grad(&gradients)
            .expect("Burn parameter gradient"),
    );
    let (_, expected_dw) = reference_cuda_gradients(&input, &weights, &grad);

    assert!(max_abs_difference(&actual_dw, &expected_dw) < 1e-4);
}
