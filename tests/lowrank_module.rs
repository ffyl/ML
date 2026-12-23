use burn::prelude::*;
use burn::tensor::TensorData;
use octox::layers::lowrank_module::{LowRankLinearError, LowRankLinearModule};

fn read_f32<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.into_data().try_to_vec::<f32>().expect("FP32 CUDA tensor")
}

#[test]
fn lowrank_linear_validates_dimensions_and_rank() {
    let device = Device::cuda(0);
    assert!(matches!(
        LowRankLinearModule::new(0, 32, 4, &device),
        Err(LowRankLinearError::InvalidDimensions)
    ));
    assert!(matches!(
        LowRankLinearModule::new(32, 16, 0, &device),
        Err(LowRankLinearError::InvalidRank)
    ));
    assert!(matches!(
        LowRankLinearModule::new(32, 16, 17, &device),
        Err(LowRankLinearError::InvalidRank)
    ));
}

#[test]
fn lowrank_linear_forward_and_factor_gradients_are_valid() {
    let device = Device::cuda(0).autodiff();
    device.seed(0x10_77_2026);
    let layer = LowRankLinearModule::new(16, 24, 5, &device).expect("LowRank layer");
    assert_eq!(layer.a.val().dims(), [5, 16]);
    assert_eq!(layer.b.val().dims(), [24, 5]);
    assert_eq!(layer.parameter_count(), 200);

    let input_values: Vec<f32> = (0..64).map(|i| (i as f32 - 17.0) / 31.0).collect();
    let input = Tensor::<2>::from_data(TensorData::new(input_values, [4, 16]), &device);
    let output = layer.forward(input).expect("LowRank forward");
    assert_eq!(output.dims(), [4, 24]);
    assert!(read_f32(output).iter().all(|value| value.is_finite()));

    let input = Tensor::<2>::from_data(
        TensorData::new(
            (0..64).map(|i| (i as f32 - 17.0) / 31.0).collect(),
            [4, 16],
        ),
        &device,
    );
    let target = Tensor::<2>::zeros([4, 24], &device);
    let loss = (layer.forward(input).expect("LowRank forward") - target)
        .square()
        .sum()
        .mul_scalar(1.0 / (4 * 24) as f32);
    let gradients = loss.backward();
    let a_gradient = layer.a.val().grad(&gradients).expect("A gradient");
    let b_gradient = layer.b.val().grad(&gradients).expect("B gradient");
    assert!(read_f32(a_gradient).iter().any(|value| value.abs() > 1e-10));
    assert!(read_f32(b_gradient).iter().any(|value| value.abs() > 1e-10));
}
