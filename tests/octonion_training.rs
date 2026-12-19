use burn::backend::GradientCheckpointingStrategy;
use burn::module::Param;
use burn::optim::{AdamConfig, GradientsParams};
use burn::prelude::*;
use octox::layers::octonion_cubecl::octonion_forward_cuda_autodiff;
use octox::layers::octonion_linear::OctonionLinear;
use octox::octonion::octonion_structure;

const BATCH: usize = 32;
const IN_GROUPS: usize = 4;
const OUT_GROUPS: usize = 3;
const TRAINING_STEPS: usize = 100;
const CHECKPOINT_INTERVAL: usize = 10;
const LEARNING_RATE: f64 = 0.02;

#[derive(Module, Debug)]
struct TrainableOctonionLinear {
    weights: Param<Tensor<3>>,
}

impl TrainableOctonionLinear {
    fn forward(
        &self,
        input: Tensor<2>,
    ) -> Result<Tensor<2>, octox::layers::octonion_cubecl::OctonionKernelError> {
        octonion_forward_cuda_autodiff(input, self.weights.val())
    }
}

struct TrainingResult {
    initial_loss: f32,
    loss_checkpoints: Vec<f32>,
    initial_gradient: Vec<f32>,
    weight_update_max_abs: f32,
    gradient_max_abs_error: f64,
}

fn seeded_values(seed: u64, count: usize, scale: f32) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = (state >> 40) as f32 / 16_777_216.0;
            (2.0 * unit - 1.0) * scale
        })
        .collect()
}

fn make_loss(model: &TrainableOctonionLinear, input: &Tensor<2>, target: &Tensor<2>) -> Tensor<1> {
    (model.forward(input.clone()).expect("Octonion forward") - target.clone())
        .square()
        .sum()
        .mul_scalar(1.0 / (BATCH * OUT_GROUPS * 8) as f32)
}

fn read_tensor<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor
        .into_data()
        .try_to_vec::<f32>()
        .expect("read CUDA tensor for test assertion")
}

fn read_scalar(tensor: Tensor<1>) -> f32 {
    read_tensor(tensor)[0]
}

fn max_abs_difference_f32(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, f32::max)
}

fn cpu_f64_mse_weight_gradient(input: &[f32], target: &[f32], initial_weights: &[f32]) -> Vec<f64> {
    let in_features = IN_GROUPS * 8;
    let out_features = OUT_GROUPS * 8;
    let input_f64: Vec<f64> = input.iter().map(|value| f64::from(*value)).collect();
    let weights_f64: Vec<f64> = initial_weights
        .iter()
        .map(|value| f64::from(*value))
        .collect();
    let target_f64: Vec<f64> = target.iter().map(|value| f64::from(*value)).collect();
    let layer = OctonionLinear::new(in_features, out_features, weights_f64);
    let prediction = layer.forward_reference(&input_f64, BATCH);
    let structure = octonion_structure();
    let loss_scale = 2.0 / target.len() as f64;
    let mut gradient = vec![0.0; 8 * OUT_GROUPS * IN_GROUPS];

    for a in 0..8 {
        for j in 0..OUT_GROUPS {
            for i in 0..IN_GROUPS {
                let weight_index = a * OUT_GROUPS * IN_GROUPS + j * IN_GROUPS + i;
                for n in 0..BATCH {
                    for b in 0..8 {
                        for c in 0..8 {
                            let coefficient = structure[a][b][c];
                            if coefficient == 0.0 {
                                continue;
                            }
                            let output_index = n * out_features + j * 8 + c;
                            let input_index = n * in_features + i * 8 + b;
                            let output_gradient =
                                (prediction[output_index] - target_f64[output_index]) * loss_scale;
                            gradient[weight_index] +=
                                output_gradient * coefficient * input_f64[input_index];
                        }
                    }
                }
            }
        }
    }

    gradient
}

fn max_abs_error_f64(actual: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(actual, expected)| (f64::from(*actual) - expected).abs())
        .fold(0.0, f64::max)
}

fn train_with_strategy(
    device: &Device,
    strategy: GradientCheckpointingStrategy,
    input_values: &[f32],
    target_values: &[f32],
    initial_weights: &[f32],
) -> TrainingResult {
    let input = Tensor::<2>::from_data(
        TensorData::new(input_values.to_vec(), [BATCH, IN_GROUPS * 8]),
        device,
    );
    let target = Tensor::<2>::from_data(
        TensorData::new(target_values.to_vec(), [BATCH, OUT_GROUPS * 8]),
        device,
    );
    let weights = Tensor::<3>::from_data(
        TensorData::new(initial_weights.to_vec(), [8, OUT_GROUPS, IN_GROUPS]),
        device,
    )
    .autodiff()
    .with_gradient_checkpointing_strategy(strategy);
    let mut model = TrainableOctonionLinear {
        weights: Param::from_tensor(weights),
    };
    let mut optimizer = AdamConfig::new().init();
    let mut initial_loss = None;
    let mut initial_gradient = None;
    let mut loss_checkpoints = Vec::new();

    for step in 0..TRAINING_STEPS {
        let loss = make_loss(&model, &input, &target);
        let loss_value = read_scalar(loss.clone());
        if initial_loss.is_none() {
            initial_loss = Some(loss_value);
        }

        let gradients = loss.backward();
        if initial_gradient.is_none() {
            let gradient = model
                .weights
                .val()
                .grad(&gradients)
                .expect("tracked Octonion weights have a gradient");
            initial_gradient = Some(read_tensor(gradient));
        }
        let gradients = GradientsParams::from_grads(gradients, &model);
        model = optimizer.step(LEARNING_RATE, model, gradients);

        if (step + 1) % CHECKPOINT_INTERVAL == 0 {
            loss_checkpoints.push(read_scalar(make_loss(&model, &input, &target)));
        }
    }

    let final_weights = read_tensor(model.weights.val());
    let initial_gradient = initial_gradient.expect("initial gradient was recorded");
    let cpu_gradient = cpu_f64_mse_weight_gradient(input_values, target_values, initial_weights);
    let weight_update_max_abs = max_abs_difference_f32(initial_weights, &final_weights);

    TrainingResult {
        initial_loss: initial_loss.expect("initial loss was recorded"),
        loss_checkpoints,
        gradient_max_abs_error: max_abs_error_f64(&initial_gradient, &cpu_gradient),
        initial_gradient,
        weight_update_max_abs,
    }
}

#[test]
fn octonion_linear_trains_weights_with_both_checkpoint_strategies() {
    let device = Device::cuda(0);
    let input_values = seeded_values(0x5eed_2026, BATCH * IN_GROUPS * 8, 0.8);
    let teacher_weights = seeded_values(0x7ea_c4e7, 8 * OUT_GROUPS * IN_GROUPS, 0.35);
    let initial_weights = seeded_values(0x1a17_2026, 8 * OUT_GROUPS * IN_GROUPS, 0.06);
    let input_f64: Vec<f64> = input_values.iter().map(|value| f64::from(*value)).collect();
    let teacher_f64: Vec<f64> = teacher_weights
        .iter()
        .map(|value| f64::from(*value))
        .collect();
    let teacher = OctonionLinear::new(IN_GROUPS * 8, OUT_GROUPS * 8, teacher_f64);
    let target_values: Vec<f32> = teacher
        .forward_reference(&input_f64, BATCH)
        .into_iter()
        .map(|value| value as f32)
        .collect();

    assert!(
        max_abs_difference_f32(&initial_weights, &teacher_weights) > 0.05,
        "initial weights must differ from teacher weights"
    );

    let strategies = [
        GradientCheckpointingStrategy::Disabled,
        GradientCheckpointingStrategy::Balanced,
    ];
    let results: Vec<TrainingResult> = strategies
        .into_iter()
        .map(|strategy| {
            train_with_strategy(
                &device,
                strategy,
                &input_values,
                &target_values,
                &initial_weights,
            )
        })
        .collect();

    for (strategy, result) in strategies.into_iter().zip(&results) {
        assert_eq!(
            result.loss_checkpoints.len(),
            TRAINING_STEPS / CHECKPOINT_INTERVAL
        );
        let mut losses =
            std::iter::once(result.initial_loss).chain(result.loss_checkpoints.iter().copied());
        let mut previous = losses.next().expect("initial loss");
        for (index, current) in losses.enumerate() {
            assert!(
                current < previous,
                "{strategy:?} checkpoint loss did not decrease at interval {}: {previous} -> {current}",
                index + 1
            );
            previous = current;
        }
        assert!(
            previous < result.initial_loss * 0.1,
            "{strategy:?} final loss {} was not substantially below initial loss {}",
            previous,
            result.initial_loss
        );
        assert!(
            result.weight_update_max_abs > 1e-3,
            "{strategy:?} training did not update weights"
        );
        assert!(
            result.gradient_max_abs_error < 1e-4,
            "{strategy:?} initial CUDA-vs-CPU-f64 dW error is too large: {}",
            result.gradient_max_abs_error
        );
        println!(
            "{strategy:?}: initial_loss={:.7e}, final_loss={:.7e}, \
             max_abs_weight_update={:.7e}, initial_dW_max_abs_error={:.7e}",
            result.initial_loss,
            previous,
            result.weight_update_max_abs,
            result.gradient_max_abs_error
        );
    }

    let strategy_gradient_error =
        max_abs_difference_f32(&results[0].initial_gradient, &results[1].initial_gradient);
    let strategy_final_loss_error = (results[0].loss_checkpoints.last().unwrap()
        - results[1].loss_checkpoints.last().unwrap())
    .abs();
    assert!(
        strategy_gradient_error < 1e-5,
        "checkpoint strategies produced inconsistent initial gradients"
    );
    assert!(
        strategy_final_loss_error < 1e-5,
        "checkpoint strategies produced inconsistent final losses"
    );
    println!(
        "Disabled/Balanced parity: initial_dW_max_abs_difference={strategy_gradient_error:.7e}, \
         final_loss_abs_difference={strategy_final_loss_error:.7e}"
    );
}
