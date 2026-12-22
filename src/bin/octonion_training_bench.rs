use std::hint::black_box;
use std::time::{Duration, Instant};

use burn::backend::{Backend, BackendTypes, GradientCheckpointingStrategy, cuda::Cuda};
use burn::module::Param;
use burn::optim::{AdamConfig, GradientsParams};
use burn::prelude::*;
use octox::layers::octonion_cubecl::{
    octonion_backward_dw_cuda, octonion_forward_cuda, octonion_forward_cuda_autodiff,
    octonion_forward_cuda_tiled,
};
use octox::layers::octonion_linear::OctonionLinear;

const BATCH: usize = 32;
const IN_GROUPS: usize = 4;
const OUT_GROUPS: usize = 3;
const WARMUP_ITERATIONS: usize = 5;
const MEASURED_ITERATIONS: usize = 25;
const LEARNING_RATE: f64 = 0.02;

#[derive(Module, Debug)]
struct TrainableOctonionLinear {
    weights: Param<Tensor<3>>,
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

fn synchronize(device: &<Cuda as BackendTypes>::Device) {
    <Cuda as Backend>::sync(device).expect("CUDA synchronization");
}

fn measure_once<F>(operation: &mut F, device: &<Cuda as BackendTypes>::Device) -> Duration
where
    F: FnMut(),
{
    synchronize(device);
    let start = Instant::now();
    black_box(operation());
    synchronize(device);
    start.elapsed()
}

fn median(mut samples: Vec<Duration>) -> Duration {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn report(mode: &str, strategy: &str, samples: Vec<Duration>) {
    println!(
        "{mode:<18} {strategy:<10} {BATCH:>5} {:>5}->{:<5} FP32 \
         {WARMUP_ITERATIONS:>4} {MEASURED_ITERATIONS:>6} {:>12.2}",
        IN_GROUPS * 8,
        OUT_GROUPS * 8,
        median(samples).as_secs_f64() * 1e6,
    );
}

fn benchmark_forward(
    input: &Tensor<2>,
    weights: &Tensor<3>,
    device: &<Cuda as BackendTypes>::Device,
) {
    let mut baseline = || {
        drop(black_box(
            octonion_forward_cuda(input.clone(), weights.clone())
                .expect("baseline Octonion forward"),
        ));
    };
    let mut tiled = || {
        drop(black_box(
            octonion_forward_cuda_tiled(input.clone(), weights.clone())
                .expect("tiled Octonion forward"),
        ));
    };

    let baseline_values = octonion_forward_cuda(input.clone(), weights.clone())
        .expect("baseline forward validation")
        .into_data()
        .try_to_vec::<f32>()
        .expect("read baseline output");
    let tiled_values = octonion_forward_cuda_tiled(input.clone(), weights.clone())
        .expect("tiled forward validation")
        .into_data()
        .try_to_vec::<f32>()
        .expect("read tiled output");
    let max_error = baseline_values
        .iter()
        .zip(&tiled_values)
        .map(|(baseline, tiled)| (baseline - tiled).abs())
        .fold(0.0, f32::max);
    assert!(max_error < 1e-4, "baseline/tiled output error: {max_error}");

    for iteration in 0..WARMUP_ITERATIONS {
        if iteration % 2 == 0 {
            baseline();
            synchronize(device);
            tiled();
        } else {
            tiled();
            synchronize(device);
            baseline();
        }
        synchronize(device);
    }

    let mut baseline_samples = Vec::with_capacity(MEASURED_ITERATIONS);
    let mut tiled_samples = Vec::with_capacity(MEASURED_ITERATIONS);
    for iteration in 0..MEASURED_ITERATIONS {
        if iteration % 2 == 0 {
            baseline_samples.push(measure_once(&mut baseline, device));
            tiled_samples.push(measure_once(&mut tiled, device));
        } else {
            tiled_samples.push(measure_once(&mut tiled, device));
            baseline_samples.push(measure_once(&mut baseline, device));
        }
    }

    println!("Forward baseline/tiled validation max_abs_error={max_error:.7e}");
    report("forward baseline", "-", baseline_samples);
    report("forward tiled", "-", tiled_samples);
}

fn benchmark_backward_dw(
    input: &Tensor<2>,
    grad: &Tensor<2>,
    device: &<Cuda as BackendTypes>::Device,
) {
    let mut backward = || {
        drop(black_box(
            octonion_backward_dw_cuda(input.clone(), grad.clone())
                .expect("Octonion dW CUDA backward"),
        ));
    };
    for _ in 0..WARMUP_ITERATIONS {
        backward();
        synchronize(device);
    }
    let samples = (0..MEASURED_ITERATIONS)
        .map(|_| measure_once(&mut backward, device))
        .collect();
    report("backward dW", "-", samples);
}

fn benchmark_training_step(
    input: &Tensor<2>,
    target: &Tensor<2>,
    initial_weights: &[f32],
    strategy: GradientCheckpointingStrategy,
    device: &<Cuda as BackendTypes>::Device,
) {
    let strategy_name = match strategy {
        GradientCheckpointingStrategy::Disabled => "Disabled",
        GradientCheckpointingStrategy::Balanced => "Balanced",
    };
    let burn_device = input.device();
    let weights = Tensor::<3>::from_data(
        TensorData::new(initial_weights.to_vec(), [8, OUT_GROUPS, IN_GROUPS]),
        &burn_device,
    )
    .autodiff()
    .with_gradient_checkpointing_strategy(strategy);
    let mut model = Some(TrainableOctonionLinear {
        weights: Param::from_tensor(weights),
    });
    let mut optimizer = AdamConfig::new().init();
    let mut training_step = || {
        let current_model = model.take().expect("training model is available");
        let output = octonion_forward_cuda_autodiff(input.clone(), current_model.weights.val())
            .expect("Octonion Autodiff forward");
        let loss = (output - target.clone())
            .square()
            .sum()
            .mul_scalar(1.0 / (BATCH * OUT_GROUPS * 8) as f32);
        let gradients = GradientsParams::from_grads(loss.backward(), &current_model);
        model = Some(optimizer.step(LEARNING_RATE, current_model, gradients));
    };

    for _ in 0..WARMUP_ITERATIONS {
        training_step();
        synchronize(device);
    }
    let samples = (0..MEASURED_ITERATIONS)
        .map(|_| measure_once(&mut training_step, device))
        .collect();
    report("training step Adam", strategy_name, samples);
}

fn main() {
    let device = Device::cuda(0);
    let input_values = seeded_values(0x5eed_2026, BATCH * IN_GROUPS * 8, 0.8);
    let initial_weights = seeded_values(0x1a17_2026, 8 * OUT_GROUPS * IN_GROUPS, 0.06);
    let teacher_weights = seeded_values(0x7ea_c4e7, 8 * OUT_GROUPS * IN_GROUPS, 0.35);
    let input_f64: Vec<f64> = input_values.iter().map(|value| f64::from(*value)).collect();
    let teacher_f64: Vec<f64> = teacher_weights
        .iter()
        .map(|value| f64::from(*value))
        .collect();
    let target_values: Vec<f32> = OctonionLinear::new(IN_GROUPS * 8, OUT_GROUPS * 8, teacher_f64)
        .forward_reference(&input_f64, BATCH)
        .into_iter()
        .map(|value| value as f32)
        .collect();
    let input = Tensor::<2>::from_data(
        TensorData::new(input_values, [BATCH, IN_GROUPS * 8]),
        &device,
    );
    let weights = Tensor::<3>::from_data(
        TensorData::new(initial_weights.clone(), [8, OUT_GROUPS, IN_GROUPS]),
        &device,
    );
    let target = Tensor::<2>::from_data(
        TensorData::new(target_values, [BATCH, OUT_GROUPS * 8]),
        &device,
    );
    let grad = Tensor::<2>::ones([BATCH, OUT_GROUPS * 8], &device);
    #[cfg(feature = "fusion")]
    let cuda_device = input
        .clone()
        .try_into_primitive::<Cuda>()
        .expect("CUDA input primitive")
        .client
        .device()
        .clone();
    #[cfg(not(feature = "fusion"))]
    let cuda_device = input
        .clone()
        .try_into_primitive::<Cuda>()
        .expect("CUDA input primitive")
        .device;

    println!(
        "Octonion training benchmark: batch={BATCH}, input={} output={}, dtype=FP32, \
         warmup={WARMUP_ITERATIONS}, measurements={MEASURED_ITERATIONS}",
        IN_GROUPS * 8,
        OUT_GROUPS * 8,
    );
    println!("Mode               Strategy   batch input->output dtype warmup samples median_us");
    benchmark_forward(&input, &weights, &cuda_device);
    benchmark_backward_dw(&input, &grad, &cuda_device);
    for strategy in [
        GradientCheckpointingStrategy::Disabled,
        GradientCheckpointingStrategy::Balanced,
    ] {
        benchmark_training_step(&input, &target, &initial_weights, strategy, &cuda_device);
    }
    println!(
        "Each forward/backward row includes wrapper output allocation and kernel launch. \
         Training-step rows include forward, MSE, autodiff dW, GradientsParams conversion, \
         and Burn Adam update. Input/target setup and validation readback are excluded; \
         CUDA synchronization brackets each timed sample."
    );
}
