use std::hint::black_box;
use std::time::{Duration, Instant};

use burn::backend::{Backend, BackendTypes, cuda::Cuda};
use burn::optim::{AdamConfig, GradientsParams};
use burn::prelude::*;
use octox::layers::lowrank_module::LowRankLinearModule;
use octox::layers::octonion_module::OctonionLinearModule;

const BATCH: usize = 8;
const SEQ_LEN: usize = 128;
const IN_FEATURES: usize = 128;
const OUT_FEATURES: usize = 512;
const LOWRANK_RANK: usize = 13;
const WARMUP: usize = 5;
const SAMPLES: usize = 25;
const LEARNING_RATE: f64 = 0.001;

#[derive(Module, Debug)]
struct OctonionModel {
    layer: OctonionLinearModule,
}

#[derive(Module, Debug)]
struct LowRankModel {
    layer: LowRankLinearModule,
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

fn median(mut samples: Vec<Duration>) -> Duration {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn measure<F: FnMut()>(mut operation: F, device: &<Cuda as BackendTypes>::Device) -> Duration {
    synchronize(device);
    let start = Instant::now();
    black_box(operation());
    synchronize(device);
    start.elapsed()
}

fn benchmark_forward(
    name: &str,
    mut operation: impl FnMut(),
    device: &<Cuda as BackendTypes>::Device,
) -> Duration {
    for _ in 0..WARMUP {
        operation();
        synchronize(device);
    }
    let samples = (0..SAMPLES)
        .map(|_| measure(&mut operation, device))
        .collect();
    let elapsed = median(samples);
    println!("{name:<18} forward median: {:>10.2} us", elapsed.as_secs_f64() * 1e6);
    elapsed
}

fn benchmark_octonion_training(
    input: &Tensor<2>,
    target: &Tensor<2>,
    model: OctonionModel,
    device: &<Cuda as BackendTypes>::Device,
) -> Duration {
    let mut model = Some(model);
    let mut optimizer = AdamConfig::new().init();
    let mut step = || {
        let current = model.take().expect("Octonion model");
        let output = current.layer.forward(input.clone()).expect("Octonion forward");
        let loss = (output - target.clone()).square().sum()
            .mul_scalar(1.0 / (BATCH * SEQ_LEN * OUT_FEATURES) as f32);
        let gradients = GradientsParams::from_grads(loss.backward(), &current);
        model = Some(optimizer.step(LEARNING_RATE, current, gradients));
    };
    for _ in 0..WARMUP {
        step();
        synchronize(device);
    }
    let elapsed = median((0..SAMPLES).map(|_| measure(&mut step, device)).collect());
    println!("Octonion           train median:   {:>10.2} us", elapsed.as_secs_f64() * 1e6);
    elapsed
}

fn benchmark_lowrank_training(
    input: &Tensor<2>,
    target: &Tensor<2>,
    model: LowRankModel,
    device: &<Cuda as BackendTypes>::Device,
) -> Duration {
    let mut model = Some(model);
    let mut optimizer = AdamConfig::new().init();
    let mut step = || {
        let current = model.take().expect("LowRank model");
        let output = current.layer.forward(input.clone()).expect("LowRank forward");
        let loss = (output - target.clone()).square().sum()
            .mul_scalar(1.0 / (BATCH * SEQ_LEN * OUT_FEATURES) as f32);
        let gradients = GradientsParams::from_grads(loss.backward(), &current);
        model = Some(optimizer.step(LEARNING_RATE, current, gradients));
    };
    for _ in 0..WARMUP {
        step();
        synchronize(device);
    }
    let elapsed = median((0..SAMPLES).map(|_| measure(&mut step, device)).collect());
    println!("LowRank            train median:   {:>10.2} us", elapsed.as_secs_f64() * 1e6);
    elapsed
}

fn main() {
    let device = Device::cuda(0).autodiff();
    let rows = BATCH * SEQ_LEN;
    let input_values = seeded_values(0x5eed_2026, rows * IN_FEATURES, 0.5);
    let target_values = seeded_values(0x7ea_c4e7, rows * OUT_FEATURES, 0.2);
    let input = Tensor::<2>::from_data(
        TensorData::new(input_values, [rows, IN_FEATURES]),
        &device,
    );
    let target = Tensor::<2>::from_data(
        TensorData::new(target_values, [rows, OUT_FEATURES]),
        &device,
    );
    // Synchronization requires the concrete CubeCL device. Strip the
    // autodiff context from a tensor before converting it to the base CUDA backend.
    let cuda_device = input
        .clone()
        .without_autodiff()
        .try_into_primitive::<Cuda>()
        .expect("CUDA input primitive")
        .client
        .device()
        .clone();

    device.seed(0x0c70_2026);
    let octonion = OctonionModel {
        layer: OctonionLinearModule::new(IN_FEATURES, OUT_FEATURES, &device)
            .expect("Octonion layer"),
    };
    device.seed(0x10_77_2026);
    let lowrank = LowRankModel {
        layer: LowRankLinearModule::new(IN_FEATURES, OUT_FEATURES, LOWRANK_RANK, &device)
            .expect("LowRank layer"),
    };

    let octonion_params = 8 * (OUT_FEATURES / 8) * (IN_FEATURES / 8);
    let lowrank_params = lowrank.layer.parameter_count();
    println!(
        "OctoX layer comparison | FP32 | batch={BATCH} seq={SEQ_LEN} rows={rows}          {IN_FEATURES}->{OUT_FEATURES} | warmup={WARMUP} samples={SAMPLES}"
    );
    println!("Parameters: Octonion={octonion_params}, LowRank(r={LOWRANK_RANK})={lowrank_params} ({:+.2}%)",
        (lowrank_params as f64 / octonion_params as f64 - 1.0) * 100.0);

    let oct_forward = benchmark_forward(
        "Octonion",
        || drop(black_box(octonion.layer.forward(input.clone()).expect("Octonion forward"))),
        &cuda_device,
    );
    let low_forward = benchmark_forward(
        "LowRank",
        || drop(black_box(lowrank.layer.forward(input.clone()).expect("LowRank forward"))),
        &cuda_device,
    );
    let oct_train = benchmark_octonion_training(&input, &target, octonion, &cuda_device);
    let low_train = benchmark_lowrank_training(&input, &target, lowrank, &cuda_device);

    println!(
        "Ratios (LowRank / Octonion): forward={:.3}x, train_step={:.3}x",
        low_forward.as_secs_f64() / oct_forward.as_secs_f64(),
        low_train.as_secs_f64() / oct_train.as_secs_f64(),
    );
    println!(
        "Includes forward, MSE, autodiff backward, gradient collection and Adam update.          CUDA sync brackets each sample; data setup is excluded. Run on an otherwise idle GPU."
    );
}
