use std::hint::black_box;
use std::time::{Duration, Instant};

use burn::backend::{Backend, BackendTypes, cuda::Cuda};
use burn::optim::{AdamConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::DType;
use octox::layers::lowrank_module::LowRankLinearModule;
use octox::layers::octonion_module::OctonionLinearModule;

const BATCH: usize = 32;
const SEQ_LEN: usize = 128;
const IN_FEATURES: usize = 512;
const OUT_FEATURES: usize = 512;
const LOWRANK_RANK: usize = 64;
const WARMUP: usize = 30;
const SAMPLES: usize = 60;
const LEARNING_RATE: f64 = 0.001;

#[derive(Module, Debug)]
struct OctonionModel {
    layer: OctonionLinearModule,
}

#[derive(Module, Debug)]
struct LowRankModel {
    layer: LowRankLinearModule,
}

#[derive(Clone, Copy)]
struct Stats {
    min: Duration,
    p10: Duration,
    median: Duration,
    p90: Duration,
    max: Duration,
}

impl Stats {
    fn from_samples(mut samples: Vec<Duration>) -> Self {
        assert!(
            !samples.is_empty(),
            "benchmark requires at least one sample"
        );
        samples.sort_unstable();
        let at = |q: f64| -> Duration {
            let index = ((samples.len() - 1) as f64 * q).round() as usize;
            samples[index]
        };
        Self {
            min: samples[0],
            p10: at(0.10),
            median: at(0.50),
            p90: at(0.90),
            max: samples[samples.len() - 1],
        }
    }

    fn print(&self, name: &str, stage: &str) {
        println!(
            "{name:<18} {stage:<10} median {:>9.2} us | p10 {:>9.2} | p90 {:>9.2} | min {:>9.2} | max {:>9.2}",
            micros(self.median),
            micros(self.p10),
            micros(self.p90),
            micros(self.min),
            micros(self.max),
        );
    }
}

fn micros(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1e6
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

fn measure<F: FnMut()>(operation: &mut F, device: &<Cuda as BackendTypes>::Device) -> Duration {
    synchronize(device);
    let start = Instant::now();
    black_box(operation());
    synchronize(device);
    start.elapsed()
}

/// Warm up and measure two implementations in alternating order. Pairing them
/// avoids always giving one implementation the same GPU clock/cache position.
fn benchmark_pair<A, B>(
    name_a: &str,
    name_b: &str,
    stage: &str,
    mut operation_a: A,
    mut operation_b: B,
    device: &<Cuda as BackendTypes>::Device,
) -> (Stats, Stats)
where
    A: FnMut(),
    B: FnMut(),
{
    for i in 0..WARMUP {
        if i % 2 == 0 {
            operation_a();
            synchronize(device);
            operation_b();
        } else {
            operation_b();
            synchronize(device);
            operation_a();
        }
        synchronize(device);
    }

    let mut samples_a = Vec::with_capacity(SAMPLES);
    let mut samples_b = Vec::with_capacity(SAMPLES);
    for i in 0..SAMPLES {
        if i % 2 == 0 {
            samples_a.push(measure(&mut operation_a, device));
            samples_b.push(measure(&mut operation_b, device));
        } else {
            samples_b.push(measure(&mut operation_b, device));
            samples_a.push(measure(&mut operation_a, device));
        }
    }

    let stats_a = Stats::from_samples(samples_a);
    let stats_b = Stats::from_samples(samples_b);
    stats_a.print(name_a, stage);
    stats_b.print(name_b, stage);
    (stats_a, stats_b)
}

/// LowRank uses BF16 operands for both GEMMs while retaining FP32 master parameters
/// and FP32 output/loss, matching the Octonion BF16 kernel's accumulation boundary.
fn lowrank_bf16_forward(layer: &LowRankLinearModule, input: Tensor<2>) -> Tensor<2> {
    let input_bf16 = input.cast(DType::BF16);
    let a_bf16 = layer.a.val().cast(DType::BF16);
    let b_bf16 = layer.b.val().cast(DType::BF16);
    input_bf16
        .matmul(a_bf16.transpose())
        .matmul(b_bf16.transpose())
        .cast(DType::F32)
}

fn make_octonion_step<'a>(
    input: &'a Tensor<2>,
    target: &'a Tensor<2>,
    model: OctonionModel,
) -> impl FnMut() + 'a {
    let mut model = Some(model);
    let mut optimizer = AdamConfig::new().init();
    move || {
        let current = model.take().expect("Octonion model");
        let output = current
            .layer
            .forward(input.clone())
            .expect("Octonion forward");
        let loss = (output - target.clone())
            .square()
            .sum()
            .mul_scalar(1.0 / (BATCH * SEQ_LEN * OUT_FEATURES) as f32);
        let gradients = GradientsParams::from_grads(loss.backward(), &current);
        model = Some(optimizer.step(LEARNING_RATE, current, gradients));
    }
}

fn make_lowrank_step<'a>(
    input: &'a Tensor<2>,
    target: &'a Tensor<2>,
    model: LowRankModel,
) -> impl FnMut() + 'a {
    let mut model = Some(model);
    let mut optimizer = AdamConfig::new().init();
    move || {
        let current = model.take().expect("LowRank model");
        let output = lowrank_bf16_forward(&current.layer, input.clone());
        let loss = (output - target.clone())
            .square()
            .sum()
            .mul_scalar(1.0 / (BATCH * SEQ_LEN * OUT_FEATURES) as f32);
        let gradients = GradientsParams::from_grads(loss.backward(), &current);
        model = Some(optimizer.step(LEARNING_RATE, current, gradients));
    }
}

fn main() {
    // Force the Octonion path to use BF16 GEMM operands (FP32 accumulation/output).
    // Set this before the kernel selector is initialized for the first time.
    unsafe {
        std::env::set_var("OCTOX_OCTONION_FORWARD_KERNEL", "dense_bf16");
    }

    let device = Device::cuda(0).autodiff();
    let rows = BATCH * SEQ_LEN;
    let input_values = seeded_values(0x5eed_2026, rows * IN_FEATURES, 0.5);
    let target_values = seeded_values(0x7ea_c4e7, rows * OUT_FEATURES, 0.2);
    let input = Tensor::<2>::from_data(TensorData::new(input_values, [rows, IN_FEATURES]), &device);
    let target = Tensor::<2>::from_data(
        TensorData::new(target_values, [rows, OUT_FEATURES]),
        &device,
    );

    // Extract the concrete CubeCL device required by CUDA synchronization.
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
        "OctoX paired layer benchmark | BF16 compute / FP32 master params + accumulation | batch={BATCH} seq={SEQ_LEN} rows={rows} {IN_FEATURES}->{OUT_FEATURES} | warmup={WARMUP} samples={SAMPLES}"
    );
    println!(
        "Parameters: Octonion={octonion_params}, LowRank(r={LOWRANK_RANK})={lowrank_params} ({:+.2}%)",
        (lowrank_params as f64 / octonion_params as f64 - 1.0) * 100.0
    );
    println!(
        "Statistics: median / p10 / p90 / min / max; implementations are measured in alternating order."
    );

    let (oct_forward, low_forward) = benchmark_pair(
        "Octonion",
        "LowRank",
        "forward",
        || {
            drop(black_box(
                octonion
                    .layer
                    .forward(input.clone())
                    .expect("Octonion forward"),
            ))
        },
        || {
            drop(black_box(lowrank_bf16_forward(
                &lowrank.layer,
                input.clone(),
            )))
        },
        &cuda_device,
    );

    let oct_step = make_octonion_step(&input, &target, octonion);
    let low_step = make_lowrank_step(&input, &target, lowrank);
    let (oct_train, low_train) = benchmark_pair(
        "Octonion",
        "LowRank",
        "train",
        oct_step,
        low_step,
        &cuda_device,
    );

    println!(
        "Ratios (LowRank / Octonion): forward={:.3}x, train_step={:.3}x",
        low_forward.median.as_secs_f64() / oct_forward.median.as_secs_f64(),
        low_train.median.as_secs_f64() / oct_train.median.as_secs_f64(),
    );
    println!(
        "BF16 GEMM operands are used by both implementations; parameters, accumulation/output, MSE loss and Adam state remain FP32. Training includes forward, MSE, autodiff backward, gradient collection and Adam update. CUDA sync brackets each sample; data setup is excluded. Run on an otherwise idle GPU."
    );
}
