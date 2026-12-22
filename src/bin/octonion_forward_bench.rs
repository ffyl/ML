use std::hint::black_box;
use std::time::{Duration, Instant};

use burn::backend::{Backend, BackendTypes, cuda::Cuda};
use burn::prelude::*;
use octox::layers::octonion_cubecl::{
    octonion_forward_cuda, octonion_forward_cuda_tensor_core, octonion_forward_cuda_tiled,
};
use octox::layers::octonion_linear::OctonionLinear;

const WARMUP_ITERATIONS: usize = 5;
const MEASURED_ITERATIONS: usize = 25;

fn synchronize(device: &<Cuda as BackendTypes>::Device) {
    <Cuda as Backend>::sync(device).expect("CUDA synchronization");
}

fn measure_once<F>(operation: &mut F, device: &<Cuda as BackendTypes>::Device) -> Duration
where
    F: FnMut() -> Tensor<2>,
{
    synchronize(device);
    let start = Instant::now();
    let output = black_box(operation());
    synchronize(device);
    let elapsed = start.elapsed();
    drop(output);
    elapsed
}

fn median(mut samples: Vec<Duration>) -> Duration {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn mib(bytes: usize) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn max_error_f32_f64(values: &[f32], reference: &[f64]) -> f64 {
    values
        .iter()
        .zip(reference)
        .map(|(value, expected)| (f64::from(*value) - expected).abs())
        .fold(0.0, f64::max)
}

fn max_error_f32(left: &[f32], right: &[f32]) -> f32 {
    left.iter()
        .zip(right)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, f32::max)
}

fn benchmark_case(batch: usize, in_groups: usize, out_groups: usize, burn_device: &Device) {
    let in_features = 8 * in_groups;
    let out_features = 8 * out_groups;
    let weights_f64: Vec<f64> = (0..8 * out_groups * in_groups)
        .map(|index| {
            ((index as f64 * 0.017).sin() * 0.5 + (index as f64 * 0.031).cos() * 0.5)
                / (in_features as f64).sqrt()
        })
        .collect();
    let input_f32: Vec<f32> = (0..batch * in_features)
        .map(|index| ((index as f64 * 0.013).sin() * 0.5) as f32)
        .collect();
    let weights_f32: Vec<f32> = weights_f64.iter().map(|value| *value as f32).collect();
    let input_f64: Vec<f64> = input_f32.iter().map(|value| f64::from(*value)).collect();
    let weights_reference: Vec<f64> = weights_f32.iter().map(|value| f64::from(*value)).collect();
    let layer = OctonionLinear::new(in_features, out_features, weights_reference);
    let cpu_reference = layer.forward_reference(&input_f64, batch);

    let input = Tensor::<2>::from_data(
        TensorData::new(input_f32, [batch, in_features]),
        burn_device,
    );
    let structured_weights = Tensor::<3>::from_data(
        TensorData::new(weights_f32, [8, out_groups, in_groups]),
        burn_device,
    );
    #[cfg(feature = "fusion")]
    let cuda_device = input
        .clone()
        .try_into_primitive::<Cuda>()
        .expect("CUDA tensor primitive")
        .client
        .device()
        .clone();
    #[cfg(not(feature = "fusion"))]
    let cuda_device = input
        .clone()
        .try_into_primitive::<Cuda>()
        .expect("CUDA tensor primitive")
        .device;

    let mut baseline = || {
        octonion_forward_cuda(input.clone(), structured_weights.clone())
            .expect("baseline Octonion CubeCL forward")
    };
    let mut tiled = || {
        octonion_forward_cuda_tiled(input.clone(), structured_weights.clone())
            .expect("tiled Octonion CubeCL forward")
    };
    let mut tensor_core = || {
        octonion_forward_cuda_tensor_core(input.clone(), structured_weights.clone())
            .expect("Tensor Core Octonion CubeCL forward")
    };

    let baseline_check = baseline()
        .into_data()
        .try_to_vec::<f32>()
        .expect("read baseline result");
    let tiled_check = tiled()
        .into_data()
        .try_to_vec::<f32>()
        .expect("read tiled result");
    let tensor_core_check = tensor_core()
        .into_data()
        .try_to_vec::<f32>()
        .expect("read Tensor Core result");
    let baseline_cpu_error = max_error_f32_f64(&baseline_check, &cpu_reference);
    let tiled_cpu_error = max_error_f32_f64(&tiled_check, &cpu_reference);
    let tensor_core_cpu_error = max_error_f32_f64(&tensor_core_check, &cpu_reference);
    let baseline_tiled_error = max_error_f32(&baseline_check, &tiled_check);
    assert!(
        baseline_tiled_error < 1e-4,
        "baseline/tiled mismatch for batch={batch}, in={in_features}, out={out_features}: \
         {baseline_tiled_error}"
    );
    assert!(
        tensor_core_cpu_error < 5e-3,
        "Tensor Core CPU-reference mismatch for batch={batch}, in={in_features}, out={out_features}: \
         {tensor_core_cpu_error}"
    );

    for _ in 0..WARMUP_ITERATIONS {
        drop(black_box(baseline()));
        synchronize(&cuda_device);
        drop(black_box(tiled()));
        synchronize(&cuda_device);
        drop(black_box(tensor_core()));
        synchronize(&cuda_device);
    }

    let mut baseline_samples = Vec::with_capacity(MEASURED_ITERATIONS);
    let mut tiled_samples = Vec::with_capacity(MEASURED_ITERATIONS);
    let mut tensor_core_samples = Vec::with_capacity(MEASURED_ITERATIONS);
    for iteration in 0..MEASURED_ITERATIONS {
        if iteration % 2 == 0 {
            baseline_samples.push(measure_once(&mut baseline, &cuda_device));
            tiled_samples.push(measure_once(&mut tiled, &cuda_device));
            tensor_core_samples.push(measure_once(&mut tensor_core, &cuda_device));
        } else {
            tensor_core_samples.push(measure_once(&mut tensor_core, &cuda_device));
            tiled_samples.push(measure_once(&mut tiled, &cuda_device));
            baseline_samples.push(measure_once(&mut baseline, &cuda_device));
        }
    }

    let baseline_median = median(baseline_samples);
    let tiled_median = median(tiled_samples);
    let tensor_core_median = median(tensor_core_samples);
    let operations = batch as f64 * in_features as f64 * out_features as f64 * 2.0;
    let baseline_seconds = baseline_median.as_secs_f64();
    let tiled_seconds = tiled_median.as_secs_f64();
    let weight_elements = 8 * in_groups * out_groups;
    let weight_bytes = weight_elements * std::mem::size_of::<f32>();

    println!(
        "{batch:>5} {in_features:>5}->{out_features:<5} \
         {baseline_cpu_error:>11.2e} {tiled_cpu_error:>11.2e} {baseline_tiled_error:>12.2e} \
         {tensor_core_cpu_error:>13.2e} {baseline_us:>11.2} {tiled_us:>11.2} \
         {tensor_core_us:>14.2} {tc_speedup:>10.3} {baseline_speedup:>9.3} \
         {baseline_gflops:>12.3} {tiled_gflops:>10.3} {tensor_core_gflops:>14.3} \
         {weight_elements:>12} {weight_mib:>11.3}",
        baseline_cpu_error = baseline_cpu_error,
        tiled_cpu_error = tiled_cpu_error,
        baseline_tiled_error = baseline_tiled_error,
        tensor_core_cpu_error = tensor_core_cpu_error,
        baseline_us = baseline_median.as_secs_f64() * 1e6,
        tiled_us = tiled_median.as_secs_f64() * 1e6,
        tensor_core_us = tensor_core_median.as_secs_f64() * 1e6,
        tc_speedup = tiled_seconds / tensor_core_median.as_secs_f64(),
        baseline_speedup = baseline_seconds / tensor_core_median.as_secs_f64(),
        baseline_gflops = operations / baseline_seconds / 1e9,
        tiled_gflops = operations / tiled_seconds / 1e9,
        tensor_core_gflops = operations / tensor_core_median.as_secs_f64() / 1e9,
        weight_mib = mib(weight_bytes),
    );
}

fn main() {
    let device = Device::cuda(0);
    println!(
        "CUDA baseline, tiled, and Tensor Core Octonion forward: {WARMUP_ITERATIONS} warmups, \
         {MEASURED_ITERATIONS} synchronized samples, median latency"
    );
    println!(
        "batch  input->output baseline_CPU_err tiled_CPU_err tiled-baseline_err TC_CPU_err \
         baseline_us tiled_us tensor_core_us TC/tiled TC/base baseline_GFLOP/s tiled_GFLOP/s \
         TC_GFLOP/s weight_elems weight_MiB"
    );

    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|arg| arg == "--case") {
        if args.len() != 4 {
            eprintln!("usage: octonion_forward_bench --case BATCH IN_FEATURES OUT_FEATURES");
            std::process::exit(2);
        }
        let parse = |index: usize| {
            args[index]
                .parse::<usize>()
                .unwrap_or_else(|_| panic!("invalid integer argument: {}", args[index]))
        };
        let batch = parse(1);
        let in_features = parse(2);
        let out_features = parse(3);
        assert!(in_features % 8 == 0 && out_features % 8 == 0);
        benchmark_case(batch, in_features / 8, out_features / 8, &device);
    } else if args.is_empty() {
        for features in [64usize, 512, 1024] {
            let groups = features / 8;
            for batch in [1usize, 8, 32] {
                benchmark_case(batch, groups, groups, &device);
            }
        }
        for (in_groups, out_groups) in [(8usize, 16usize), (16, 8)] {
            for batch in [1usize, 8, 32] {
                benchmark_case(batch, in_groups, out_groups, &device);
            }
        }
        benchmark_case(1024, 256, 1024, &device);
    } else {
        eprintln!("usage: octonion_forward_bench [--case BATCH IN_FEATURES OUT_FEATURES]");
        std::process::exit(2);
    }

    println!(
        "Weight volume is logical FP32 payload: 8 * in_groups * out_groups elements; all three \
         kernels use the same allocation."
    );
    println!(
        "Both wrappers, output allocations, launches, and synchronized CUDA execution are timed; \
         data setup and CPU-reference evaluation are excluded."
    );
}
