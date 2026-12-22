use std::{env, hint::black_box, time::Duration, time::Instant};

use burn::backend::{Backend, BackendTypes, GradientCheckpointingStrategy, cuda::Cuda};
use burn::module::Param;
use burn::optim::{AdamConfig, GradientsParams};
use burn::prelude::*;
use octox::layers::octonion_cubecl::{
    octonion_backward_dw_cuda, octonion_backward_dw_cuda_tiled, octonion_backward_dx_cuda,
    octonion_forward_cuda, octonion_forward_cuda_autodiff, octonion_forward_cuda_tiled,
};
use octox::octonion::octonion_structure;

const CPU_REFERENCE_MAX_TERMS: u64 = 150_000_000;
const CPU_FORWARD_TOLERANCE: f64 = 1e-4;
const CPU_GRAD_TOLERANCE: f64 = 1e-4;
const BASELINE_TILED_TOLERANCE: f32 = 1e-4;
const DW_BASELINE_TILED_ABS_TOLERANCE: f32 = 5e-4;
const STABILITY_STEPS: usize = 10;
const LEARNING_RATE: f64 = 0.02;

#[derive(Clone, Copy, Debug)]
struct Case {
    batch: usize,
    in_features: usize,
    out_features: usize,
}

impl Case {
    fn new(batch: usize, in_features: usize, out_features: usize) -> Self {
        assert!(batch > 0, "batch must be positive");
        assert!(
            in_features > 0 && in_features % 8 == 0,
            "input features must be a positive multiple of 8"
        );
        assert!(
            out_features > 0 && out_features % 8 == 0,
            "output features must be a positive multiple of 8"
        );
        Self {
            batch,
            in_features,
            out_features,
        }
    }

    fn in_groups(self) -> usize {
        self.in_features / 8
    }

    fn out_groups(self) -> usize {
        self.out_features / 8
    }

    fn reference_terms(self) -> u64 {
        self.batch as u64 * self.in_features as u64 * self.out_features as u64
    }

    fn parameter_count(self) -> usize {
        8 * self.in_groups() * self.out_groups()
    }

    fn sample_plan(self) -> (usize, usize) {
        match self.in_features.max(self.out_features) {
            0..=1024 => (3, 15),
            1025..=2048 => (2, 9),
            _ => (2, 5),
        }
    }
}

#[derive(Module, Debug)]
struct TrainableOctonion {
    weights: Param<Tensor<3>>,
}

fn cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for features in [64, 256, 512, 1024, 2048, 4096] {
        for batch in [1, 8, 32] {
            cases.push(Case::new(batch, features, features));
        }
    }
    for batch in [1, 8, 32] {
        cases.push(Case::new(batch, 512, 1024));
    }
    cases
}

fn selected_case() -> Option<Case> {
    let mut args = env::args().skip(1);
    match (args.next(), args.next(), args.next()) {
        (None, None, None) => None,
        (Some(flag), Some(shape), None) if flag == "--case" => {
            let values: Vec<usize> = shape
                .split(':')
                .map(|value| value.parse().expect("case values must be integers"))
                .collect();
            assert_eq!(values.len(), 3, "case must be IN:OUT:BATCH");
            Some(Case::new(values[2], values[0], values[1]))
        }
        _ => panic!("usage: octonion_scaling_bench [--case IN:OUT:BATCH]"),
    }
}

fn seeded_values(seed: u64, count: usize, scale: f32) -> Vec<f32> {
    let mut state = seed.max(1);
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

fn case_seed(case: Case, salt: u64) -> u64 {
    salt ^ (case.in_features as u64).rotate_left(19) ^ (case.out_features as u64).rotate_left(37)
}

fn max_abs_error_f32_f64(actual: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(actual, expected)| (f64::from(*actual) - expected).abs())
        .fold(0.0, f64::max)
}

fn max_abs_difference_f32(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, f32::max)
}

fn cpu_forward_f64(
    input: &[f32],
    weights: &[f32],
    case: Case,
    structure: &[[[f64; 8]; 8]; 8],
) -> Vec<f64> {
    let mut output = vec![0.0; case.batch * case.out_features];
    for n in 0..case.batch {
        for j in 0..case.out_groups() {
            for i in 0..case.in_groups() {
                for a in 0..8 {
                    for b in 0..8 {
                        let c = a ^ b;
                        let coefficient = structure[a][b][c];
                        let weight_index =
                            a * case.out_groups() * case.in_groups() + j * case.in_groups() + i;
                        let input_index = n * case.in_features + i * 8 + b;
                        let output_index = n * case.out_features + j * 8 + c;
                        output[output_index] += coefficient
                            * f64::from(weights[weight_index])
                            * f64::from(input[input_index]);
                    }
                }
            }
        }
    }
    output
}

fn cpu_backward_f64(
    input: &[f32],
    weights: &[f32],
    grad: &[f32],
    case: Case,
    structure: &[[[f64; 8]; 8]; 8],
) -> (Vec<f64>, Vec<f64>) {
    let mut dx = vec![0.0; case.batch * case.in_features];
    let mut dw = vec![0.0; case.parameter_count()];

    for n in 0..case.batch {
        for i in 0..case.in_groups() {
            for b in 0..8 {
                let mut sum = 0.0;
                for j in 0..case.out_groups() {
                    for a in 0..8 {
                        let c = a ^ b;
                        let coefficient = structure[a][b][c];
                        let grad_index = n * case.out_features + j * 8 + c;
                        let weight_index =
                            a * case.out_groups() * case.in_groups() + j * case.in_groups() + i;
                        sum += coefficient
                            * f64::from(weights[weight_index])
                            * f64::from(grad[grad_index]);
                    }
                }
                dx[n * case.in_features + i * 8 + b] = sum;
            }
        }
    }

    for a in 0..8 {
        for j in 0..case.out_groups() {
            for i in 0..case.in_groups() {
                let weight_index =
                    a * case.out_groups() * case.in_groups() + j * case.in_groups() + i;
                let mut sum = 0.0;
                for n in 0..case.batch {
                    for b in 0..8 {
                        let c = a ^ b;
                        let coefficient = structure[a][b][c];
                        let grad_index = n * case.out_features + j * 8 + c;
                        let input_index = n * case.in_features + i * 8 + b;
                        sum += coefficient
                            * f64::from(grad[grad_index])
                            * f64::from(input[input_index]);
                    }
                }
                dw[weight_index] = sum;
            }
        }
    }
    (dx, dw)
}

fn read_tensor<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor
        .into_data()
        .try_to_vec::<f32>()
        .expect("read CUDA tensor for validation")
}

fn read_scalar(tensor: Tensor<1>) -> f32 {
    read_tensor(tensor)[0]
}

fn l2_norm(values: &[f32]) -> f64 {
    values
        .iter()
        .map(|value| f64::from(*value).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn non_finite_count(values: &[f32]) -> usize {
    values.iter().filter(|value| !value.is_finite()).count()
}

fn synchronize(device: &<Cuda as BackendTypes>::Device) {
    <Cuda as Backend>::sync(device).expect("CUDA synchronization");
}

fn median(mut samples: Vec<Duration>) -> Duration {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn measure_tensor<const D: usize, F>(
    operation: &mut F,
    device: &<Cuda as BackendTypes>::Device,
) -> Duration
where
    F: FnMut() -> Tensor<D>,
{
    synchronize(device);
    let start = Instant::now();
    let output = black_box(operation());
    synchronize(device);
    let elapsed = start.elapsed();
    drop(output);
    elapsed
}

fn measure_step<F>(operation: &mut F, device: &<Cuda as BackendTypes>::Device) -> Duration
where
    F: FnMut(),
{
    synchronize(device);
    let start = Instant::now();
    black_box(operation());
    synchronize(device);
    start.elapsed()
}

fn mse_loss(output: Tensor<2>, target: &Tensor<2>) -> Tensor<1> {
    (output - target.clone())
        .square()
        .sum()
        .mul_scalar(1.0 / (target.dims()[0] * target.dims()[1]) as f32)
}

fn train_step_benchmark(
    case: Case,
    input: &Tensor<2>,
    target: &Tensor<2>,
    initial_weights: &[f32],
    device: &<Cuda as BackendTypes>::Device,
    warmups: usize,
    samples: usize,
) -> Duration {
    let burn_device = input.device();
    let weights = Tensor::<3>::from_data(
        TensorData::new(
            initial_weights.to_vec(),
            [8, case.out_groups(), case.in_groups()],
        ),
        &burn_device,
    )
    .autodiff()
    .with_gradient_checkpointing_strategy(GradientCheckpointingStrategy::Disabled);
    let mut model = Some(TrainableOctonion {
        weights: Param::from_tensor(weights),
    });
    let mut optimizer = AdamConfig::new().init();
    let mut operation = || {
        let current = model.take().expect("training model is available");
        let output = octonion_forward_cuda_autodiff(input.clone(), current.weights.val())
            .expect("Autodiff Octonion forward");
        let gradients = GradientsParams::from_grads(mse_loss(output, target).backward(), &current);
        model = Some(optimizer.step(LEARNING_RATE, current, gradients));
    };

    for _ in 0..warmups {
        operation();
        synchronize(device);
    }
    median(
        (0..samples)
            .map(|_| measure_step(&mut operation, device))
            .collect(),
    )
}

fn run_training_stability(
    case: Case,
    input: &Tensor<2>,
    target: &Tensor<2>,
    initial_weights: &[f32],
) {
    let burn_device = input.device();
    let weights = Tensor::<3>::from_data(
        TensorData::new(
            initial_weights.to_vec(),
            [8, case.out_groups(), case.in_groups()],
        ),
        &burn_device,
    )
    .autodiff()
    .with_gradient_checkpointing_strategy(GradientCheckpointingStrategy::Disabled);
    let mut model = TrainableOctonion {
        weights: Param::from_tensor(weights),
    };
    let mut optimizer = AdamConfig::new().init();
    let mut losses = Vec::with_capacity(STABILITY_STEPS + 1);
    let mut non_finite = 0usize;
    let mut initial_gradient_norm = None;
    let mut completed_updates = 0usize;

    for step in 0..STABILITY_STEPS {
        let output = octonion_forward_cuda_autodiff(input.clone(), model.weights.val())
            .expect("stability forward");
        let loss = mse_loss(output, target);
        let loss_value = read_scalar(loss.clone());
        non_finite += usize::from(!loss_value.is_finite());
        losses.push(loss_value);
        let gradients = loss.backward();
        let mut initial_gradient_non_finite = false;
        if step == 0 {
            let gradient = read_tensor(
                model
                    .weights
                    .val()
                    .grad(&gradients)
                    .expect("tracked weights have a gradient"),
            );
            let gradient_non_finite_count = non_finite_count(&gradient);
            non_finite += gradient_non_finite_count;
            initial_gradient_non_finite = gradient_non_finite_count > 0;
            initial_gradient_norm = Some(l2_norm(&gradient));
        }
        if !loss_value.is_finite() || initial_gradient_non_finite {
            break;
        }
        let gradients = GradientsParams::from_grads(gradients, &model);
        model = optimizer.step(LEARNING_RATE, model, gradients);
        completed_updates += 1;
    }

    let output = octonion_forward_cuda_autodiff(input.clone(), model.weights.val())
        .expect("final stability forward");
    let final_loss = read_scalar(mse_loss(output.clone(), target));
    non_finite += usize::from(!final_loss.is_finite());
    let final_gradients = mse_loss(output, target).backward();
    let final_gradient = read_tensor(
        model
            .weights
            .val()
            .grad(&final_gradients)
            .expect("final tracked weights have a gradient"),
    );
    let final_gradient_norm = l2_norm(&final_gradient);
    non_finite += non_finite_count(&final_gradient);
    let final_weights = read_tensor(model.weights.val());
    non_finite += non_finite_count(&final_weights);

    let loss_increases = losses.windows(2).filter(|pair| pair[1] > pair[0]).count()
        + usize::from(losses.last().is_some_and(|last| final_loss > *last));
    println!(
        "  training stability batch={} updates={} initial_loss={:.7e} final_loss={:.7e} \
         initial_dW_L2={:.7e} final_dW_L2={:.7e} loss_increases={} non_finite_observed={}",
        case.batch,
        completed_updates,
        losses.first().copied().unwrap_or(f32::NAN),
        final_loss,
        initial_gradient_norm.unwrap_or(f64::NAN),
        final_gradient_norm,
        loss_increases,
        non_finite
    );
}

fn benchmark_case(case: Case, device: &Device, selected_only: bool) {
    let (warmups, samples) = case.sample_plan();
    let weight_count = case.parameter_count();
    let input_values = seeded_values(
        case_seed(case, 0x5eed_2026),
        case.batch * case.in_features,
        0.5,
    );
    let weights_values = seeded_values(
        case_seed(case, 0x1a17_2026),
        weight_count,
        1.0 / (case.in_features as f32).sqrt(),
    );
    let teacher_values = seeded_values(
        case_seed(case, 0x7ea_c4e7),
        weight_count,
        1.0 / (case.in_features as f32).sqrt(),
    );
    let grad_values = seeded_values(
        case_seed(case, 0x9bad_2026),
        case.batch * case.out_features,
        0.5,
    );
    let input = Tensor::<2>::from_data(
        TensorData::new(input_values.clone(), [case.batch, case.in_features]),
        device,
    );
    let weights = Tensor::<3>::from_data(
        TensorData::new(
            weights_values.clone(),
            [8, case.out_groups(), case.in_groups()],
        ),
        device,
    );
    let grad = Tensor::<2>::from_data(
        TensorData::new(grad_values.clone(), [case.batch, case.out_features]),
        device,
    );
    let teacher = Tensor::<3>::from_data(
        TensorData::new(teacher_values, [8, case.out_groups(), case.in_groups()]),
        device,
    );
    let target =
        octonion_forward_cuda(input.clone(), teacher).expect("deterministic teacher forward");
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

    let mut baseline =
        || octonion_forward_cuda(input.clone(), weights.clone()).expect("baseline forward");
    let mut tiled =
        || octonion_forward_cuda_tiled(input.clone(), weights.clone()).expect("tiled forward");
    let mut backward_dx =
        || octonion_backward_dx_cuda(grad.clone(), weights.clone()).expect("CUDA dX");
    let mut backward_dw =
        || octonion_backward_dw_cuda(input.clone(), grad.clone()).expect("CUDA dW");
    let mut backward_dw_tiled =
        || octonion_backward_dw_cuda_tiled(input.clone(), grad.clone()).expect("tiled CUDA dW");

    let baseline_values = read_tensor(baseline());
    let tiled_values = read_tensor(tiled());
    let actual_dx = read_tensor(backward_dx());
    let actual_dw = read_tensor(backward_dw());
    let actual_dw_tiled = read_tensor(backward_dw_tiled());
    let baseline_tiled_error = max_abs_difference_f32(&baseline_values, &tiled_values);
    let dw_tiled_error = max_abs_difference_f32(&actual_dw, &actual_dw_tiled);
    assert!(
        baseline_tiled_error < BASELINE_TILED_TOLERANCE,
        "baseline/tiled mismatch for {case:?}: {baseline_tiled_error}"
    );
    assert!(
        dw_tiled_error < DW_BASELINE_TILED_ABS_TOLERANCE,
        "baseline/tiled dW absolute error exceeded FP32 reduction tolerance for {case:?}: \
         {dw_tiled_error} >= {DW_BASELINE_TILED_ABS_TOLERANCE}"
    );

    let terms = case.reference_terms();
    let (forward_error, tiled_error, dx_error, dw_error) = if terms <= CPU_REFERENCE_MAX_TERMS {
        let structure = octonion_structure();
        let expected = cpu_forward_f64(&input_values, &weights_values, case, &structure);
        let (expected_dx, expected_dw) = cpu_backward_f64(
            &input_values,
            &weights_values,
            &grad_values,
            case,
            &structure,
        );
        let errors = (
            max_abs_error_f32_f64(&baseline_values, &expected),
            max_abs_error_f32_f64(&tiled_values, &expected),
            max_abs_error_f32_f64(&actual_dx, &expected_dx),
            max_abs_error_f32_f64(&actual_dw, &expected_dw),
        );
        assert!(
            errors.0 < CPU_FORWARD_TOLERANCE && errors.1 < CPU_FORWARD_TOLERANCE,
            "forward CPU-f64 mismatch for {case:?}: baseline={} tiled={}",
            errors.0,
            errors.1
        );
        assert!(
            errors.2 < CPU_GRAD_TOLERANCE && errors.3 < CPU_GRAD_TOLERANCE,
            "backward CPU-f64 mismatch for {case:?}: dX={} dW={}",
            errors.2,
            errors.3
        );
        (
            Some(errors.0),
            Some(errors.1),
            Some(errors.2),
            Some(errors.3),
        )
    } else {
        (None, None, None, None)
    };

    for iteration in 0..warmups {
        if iteration % 2 == 0 {
            drop(baseline());
            synchronize(&cuda_device);
            drop(tiled());
        } else {
            drop(tiled());
            synchronize(&cuda_device);
            drop(baseline());
        }
        drop(backward_dx());
        drop(backward_dw());
        drop(backward_dw_tiled());
        synchronize(&cuda_device);
    }

    let mut baseline_samples = Vec::with_capacity(samples);
    let mut tiled_samples = Vec::with_capacity(samples);
    for iteration in 0..samples {
        if iteration % 2 == 0 {
            baseline_samples.push(measure_tensor(&mut baseline, &cuda_device));
            tiled_samples.push(measure_tensor(&mut tiled, &cuda_device));
        } else {
            tiled_samples.push(measure_tensor(&mut tiled, &cuda_device));
            baseline_samples.push(measure_tensor(&mut baseline, &cuda_device));
        }
    }
    let mut dx_samples = Vec::with_capacity(samples);
    let mut dw_samples = Vec::with_capacity(samples);
    let mut dw_tiled_samples = Vec::with_capacity(samples);
    for _ in 0..warmups {
        drop(backward_dx());
        drop(backward_dw());
        drop(backward_dw_tiled());
        synchronize(&cuda_device);
    }
    for _ in 0..samples {
        dx_samples.push(measure_tensor(&mut backward_dx, &cuda_device));
        dw_samples.push(measure_tensor(&mut backward_dw, &cuda_device));
        dw_tiled_samples.push(measure_tensor(&mut backward_dw_tiled, &cuda_device));
    }
    let training_median = train_step_benchmark(
        case,
        &input,
        &target,
        &weights_values,
        &cuda_device,
        warmups,
        samples,
    );

    let dense_equivalent_flops =
        2.0 * case.batch as f64 * case.in_features as f64 * case.out_features as f64;
    let weight_mib = weight_count as f64 * 4.0 / (1024.0 * 1024.0);
    let baseline_median = median(baseline_samples);
    let tiled_median = median(tiled_samples);
    let dx_median = median(dx_samples);
    let dw_median = median(dw_samples);
    let dw_tiled_median = median(dw_tiled_samples);
    let training_flops = 2.0 * dense_equivalent_flops;
    let errors = match (forward_error, tiled_error, dx_error, dw_error) {
        (Some(forward), Some(tiled), Some(dx), Some(dw)) => format!(
            "fwd={forward:.3e}/{tiled:.3e} dX={dx:.3e} dW={dw:.3e}/{dw_tiled_error:.3e} baseline-tiled={baseline_tiled_error:.3e}"
        ),
        _ => format!(
            "CPU-reference=SKIPPED terms/op={terms} dW-baseline-tiled={dw_tiled_error:.3e} baseline-tiled={baseline_tiled_error:.3e}"
        ),
    };
    println!(
        "CASE batch={} {}->{} FP32 params={} weights_MiB={:.6} warmups={} samples={} {errors}",
        case.batch, case.in_features, case.out_features, weight_count, weight_mib, warmups, samples
    );
    println!(
        "  forward baseline={:.2}us dense-equivalent={:.3}GFLOP/s; \
         tiled={:.2}us dense-equivalent={:.3}GFLOP/s",
        baseline_median.as_secs_f64() * 1e6,
        dense_equivalent_flops / baseline_median.as_secs_f64() / 1e9,
        tiled_median.as_secs_f64() * 1e6,
        dense_equivalent_flops / tiled_median.as_secs_f64() / 1e9
    );
    println!(
        "  backward dX={:.2}us dense-equivalent={:.3}GFLOP/s; \
         dW baseline={:.2}us tiled={:.2}us speedup={:.3}x",
        dx_median.as_secs_f64() * 1e6,
        dense_equivalent_flops / dx_median.as_secs_f64() / 1e9,
        dw_median.as_secs_f64() * 1e6,
        dw_tiled_median.as_secs_f64() * 1e6,
        dw_median.as_secs_f64() / dw_tiled_median.as_secs_f64()
    );
    println!(
        "  training step Adam Disabled={:.2}us dense-equivalent-fwd+dW={:.3}GFLOP/s",
        training_median.as_secs_f64() * 1e6,
        training_flops / training_median.as_secs_f64() / 1e9
    );
    if selected_only || case.batch == 8 {
        run_training_stability(case, &input, &target, &weights_values);
    }
}

fn main() {
    let selected = selected_case();
    let run_cases = selected.map_or_else(cases, |case| vec![case]);
    println!(
        "OctonionLinear scaling study: FP32 CUDA; {} case(s); no automatic kernel dispatch",
        run_cases.len()
    );
    println!(
        "Dense-equivalent GFLOP/s = 2*B*Din*Dout/time for each kernel; training-step throughput \
         counts only forward+dW, not Autodiff or Adam operations."
    );
    println!(
        "Timed paths include Burn wrappers, output allocations, launches, and synchronized GPU \
         execution. Setup, CPU references, teacher creation, and validation readback are excluded."
    );

    let device = Device::cuda(0);
    for case in run_cases {
        benchmark_case(case, &device, selected.is_some());
    }
}
