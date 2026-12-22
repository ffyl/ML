use std::{
    env, fs,
    fs::OpenOptions,
    hint::black_box,
    io::Write,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use burn::{
    backend::{Backend, BackendTypes, GradientCheckpointingStrategy, cuda::Cuda},
    module::Param,
    optim::{AdamConfig, AdamWConfig, GradientsParams, ModuleOptimizer, decay::WeightDecayConfig},
    prelude::*,
};
use octox::{
    layers::octonion_cubecl::{
        octonion_backward_dw_cuda, octonion_backward_dx_cuda, octonion_forward_cuda,
        octonion_forward_cuda_autodiff,
    },
    octonion::octonion_structure,
};

const FEATURES: [usize; 4] = [512, 1024, 2048, 4096];
const LEARNING_RATES: [f64; 4] = [0.0001, 0.0003, 0.001, 0.003];
const WEIGHT_DECAYS: [f64; 3] = [0.0, 0.01, 0.1];
const TRAIN_EXAMPLES: usize = 2400;
const VALIDATION_EXAMPLES: usize = 128;
const BATCH_LR: usize = 8;
const BASE_UPDATES: usize = 100;
const EXTENDED_UPDATES: usize = 300;
const EQUAL_EXAMPLE_BUDGET: usize = 800;
const CPU_GRADIENT_MAX_FEATURES: usize = 1024;
const CPU_GRADIENT_TOLERANCE: f64 = 1e-4;
const WARMUP_SAMPLES: usize = 5;
const MEASURED_SAMPLES: usize = 25;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum InitKind {
    PythonNormal,
    RustUniform,
    XavierNormal,
}

impl InitKind {
    fn parse(value: &str) -> Option<Self> {
        match value {
            "python-normal" => Some(Self::PythonNormal),
            "rust-uniform" => Some(Self::RustUniform),
            "xavier-normal" => Some(Self::XavierNormal),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::PythonNormal => "python-normal",
            Self::RustUniform => "rust-uniform",
            Self::XavierNormal => "xavier-normal",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OptimizerKind {
    Adam,
    AdamW,
}

impl OptimizerKind {
    fn parse(value: &str) -> Option<Self> {
        match value {
            "adam" => Some(Self::Adam),
            "adamw" => Some(Self::AdamW),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Adam => "adam",
            Self::AdamW => "adamw",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Phase {
    LearningRate,
    Initialization,
    Optimizer,
    Batch,
    Performance,
}

impl Phase {
    fn parse(value: &str) -> Option<Self> {
        match value {
            "lr" => Some(Self::LearningRate),
            "init" => Some(Self::Initialization),
            "optimizer" => Some(Self::Optimizer),
            "batch" => Some(Self::Batch),
            "performance" => Some(Self::Performance),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::LearningRate => "lr",
            Self::Initialization => "init",
            Self::Optimizer => "optimizer",
            Self::Batch => "batch",
            Self::Performance => "performance",
        }
    }
}

struct Options {
    phase: Phase,
    output: PathBuf,
    selected_lr: Option<f64>,
    selected_init: Option<InitKind>,
    optimizer: Option<OptimizerKind>,
    weight_decay: Option<f64>,
    features_filter: Option<usize>,
    batch_filter: Option<usize>,
}

#[derive(Module, Debug)]
struct TrainableOctonion {
    weights: Param<Tensor<3>>,
}

struct Dataset {
    input: Tensor<2>,
    target: Tensor<2>,
    examples: usize,
    in_features: usize,
    out_features: usize,
}

impl Dataset {
    fn batch(&self, start: usize, batch: usize) -> (Tensor<2>, Tensor<2>) {
        assert!(start + batch <= self.examples);
        (
            self.input
                .clone()
                .slice([start..start + batch, 0..self.in_features]),
            self.target
                .clone()
                .slice([start..start + batch, 0..self.out_features]),
        )
    }
}

#[derive(Clone, Copy, Default)]
struct Moments {
    mean: f64,
    std: f64,
    l2: f64,
    rms: f64,
    variance: f64,
}

struct HistoryRow {
    step: usize,
    train_loss: f64,
    validation_loss: Option<f64>,
    output_mean: f64,
    output_std: f64,
    gradient_l2: f64,
    gradient_rms: f64,
    weight_l2: f64,
    weight_rms: f64,
    nan_count: usize,
    inf_count: usize,
    exploding: bool,
}

struct RunResult {
    rows: Vec<HistoryRow>,
    initial_gradient: Vec<f32>,
    initial_output: Vec<f32>,
    initial_input: Vec<f32>,
    initial_target: Vec<f32>,
    final_weights: Vec<f32>,
}

fn usage() -> &'static str {
    "usage: octonion_stability_bench --phase lr|init|optimizer|batch|performance [--output DIR] [--lr VALUE] [--init python-normal|rust-uniform|xavier-normal] [--optimizer adam|adamw] [--weight-decay VALUE] [--features SIZE --batch 8|32]"
}

fn parse_options() -> Options {
    let mut args = env::args().skip(1);
    let mut phase = None;
    let mut output = PathBuf::from("target/octonion_stability");
    let mut selected_lr = None;
    let mut selected_init = None;
    let mut optimizer = None;
    let mut weight_decay = None;
    let mut features_filter = None;
    let mut batch_filter = None;

    while let Some(argument) = args.next() {
        let value = args.next().unwrap_or_else(|| panic!("{}", usage()));
        match argument.as_str() {
            "--phase" => phase = Phase::parse(&value),
            "--output" => output = PathBuf::from(value),
            "--lr" => selected_lr = Some(value.parse().expect("LR must be a number")),
            "--init" => {
                selected_init = InitKind::parse(&value);
                assert!(selected_init.is_some(), "invalid --init; {}", usage());
            }
            "--optimizer" => {
                optimizer = OptimizerKind::parse(&value);
                assert!(optimizer.is_some(), "invalid --optimizer; {}", usage());
            }
            "--weight-decay" => {
                weight_decay = Some(value.parse().expect("weight decay must be a number"));
            }
            "--features" => {
                features_filter = Some(value.parse().expect("features must be an integer"));
            }
            "--batch" => {
                batch_filter = Some(value.parse().expect("batch must be an integer"));
            }
            _ => panic!("{}", usage()),
        }
    }

    let phase = phase.unwrap_or_else(|| panic!("{}", usage()));
    assert!(
        phase == Phase::Performance || (features_filter.is_none() && batch_filter.is_none()),
        "--features and --batch filters are only valid for --phase performance"
    );
    match phase {
        Phase::LearningRate => {}
        Phase::Initialization => {
            assert!(selected_lr.is_some(), "--phase init requires --lr");
        }
        Phase::Optimizer => {
            assert!(
                selected_lr.is_some() && selected_init.is_some(),
                "--phase {} requires --lr and --init",
                phase.as_str()
            );
        }
        Phase::Batch => {
            assert!(
                selected_lr.is_some()
                    && selected_init.is_some()
                    && optimizer.is_some()
                    && weight_decay.is_some(),
                "--phase batch requires --lr, --init, --optimizer and --weight-decay"
            );
        }
        Phase::Performance => {
            assert!(
                selected_lr.is_some()
                    && selected_init.is_some()
                    && optimizer.is_some()
                    && weight_decay.is_some(),
                "--phase performance requires --lr, --init, --optimizer and --weight-decay"
            );
            assert_eq!(
                features_filter.is_some(),
                batch_filter.is_some(),
                "--phase performance requires --features and --batch together"
            );
            if let (Some(features), Some(batch)) = (features_filter, batch_filter) {
                assert!(
                    FEATURES.contains(&features) && [8, 32].contains(&batch),
                    "performance case must use a supported feature size and batch 8 or 32"
                );
            }
        }
    }

    Options {
        phase,
        output,
        selected_lr,
        selected_init,
        optimizer,
        weight_decay,
        features_filter,
        batch_filter,
    }
}

fn next_u64(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn uniform01(state: &mut u64) -> f64 {
    ((next_u64(state) >> 11) as f64) / ((1_u64 << 53) as f64)
}

fn uniform_values(seed: u64, count: usize, low: f32, high: f32) -> Vec<f32> {
    let mut state = seed.max(1);
    (0..count)
        .map(|_| (low as f64 + (high - low) as f64 * uniform01(&mut state)) as f32)
        .collect()
}

fn normal_values(seed: u64, count: usize, std: f64) -> Vec<f32> {
    let mut state = seed.max(1);
    let mut values = Vec::with_capacity(count);
    while values.len() < count {
        let u1 = uniform01(&mut state).max(f64::MIN_POSITIVE);
        let u2 = uniform01(&mut state);
        let radius = (-2.0 * u1.ln()).sqrt();
        let angle = std::f64::consts::TAU * u2;
        values.push((std * radius * angle.cos()) as f32);
        if values.len() < count {
            values.push((std * radius * angle.sin()) as f32);
        }
    }
    values
}

fn initialized_weights(kind: InitKind, in_features: usize, out_features: usize) -> Vec<f32> {
    let count = in_features * out_features / 8;
    let seed = 0x1a17_2026 ^ (in_features as u64).rotate_left(17);
    match kind {
        InitKind::PythonNormal => normal_values(seed, count, 1.0 / (in_features as f64).sqrt()),
        InitKind::RustUniform => {
            let bound = 1.0 / (in_features as f32).sqrt();
            uniform_values(seed, count, -bound, bound)
        }
        InitKind::XavierNormal => normal_values(
            seed,
            count,
            (2.0 / (in_features + out_features) as f64).sqrt(),
        ),
    }
}

fn teacher_weights(in_features: usize, out_features: usize) -> Vec<f32> {
    let count = in_features * out_features / 8;
    let seed = 0x7ea_c4e7 ^ (in_features as u64).rotate_left(23);
    normal_values(seed, count, 1.0 / (in_features as f64).sqrt())
}

fn moments(values: &[f32]) -> Moments {
    if values.is_empty() {
        return Moments::default();
    }
    let mean = values.iter().map(|value| f64::from(*value)).sum::<f64>() / values.len() as f64;
    let variance = values
        .iter()
        .map(|value| (f64::from(*value) - mean).powi(2))
        .sum::<f64>()
        / values.len() as f64;
    let l2 = values
        .iter()
        .map(|value| f64::from(*value).powi(2))
        .sum::<f64>()
        .sqrt();
    Moments {
        mean,
        std: variance.sqrt(),
        l2,
        rms: l2 / (values.len() as f64).sqrt(),
        variance,
    }
}

fn error_counts(values: &[f32]) -> (usize, usize) {
    values.iter().fold((0, 0), |(nans, infs), value| {
        (
            nans + usize::from(value.is_nan()),
            infs + usize::from(value.is_infinite()),
        )
    })
}

fn read_tensor<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor
        .into_data()
        .try_to_vec::<f32>()
        .expect("CUDA tensor readback for diagnostics")
}

fn read_scalar(tensor: Tensor<1>) -> f32 {
    read_tensor(tensor)[0]
}

fn sync(device: &<Cuda as BackendTypes>::Device) {
    <Cuda as Backend>::sync(device).expect("CUDA synchronization");
}

fn mse(output: Tensor<2>, target: &Tensor<2>) -> Tensor<1> {
    (output - target.clone())
        .square()
        .sum()
        .mul_scalar(1.0 / (target.dims()[0] * target.dims()[1]) as f32)
}

fn create_dataset(
    device: &Device,
    in_features: usize,
    out_features: usize,
    examples: usize,
    input_seed: u64,
    teacher: &[f32],
) -> Dataset {
    let input_values = uniform_values(input_seed, examples * in_features, -0.5, 0.5);
    let input = Tensor::<2>::from_data(
        TensorData::new(input_values, [examples, in_features]),
        device,
    );
    let teacher_tensor = Tensor::<3>::from_data(
        TensorData::new(teacher.to_vec(), [8, out_features / 8, in_features / 8]),
        device,
    );
    let target = octonion_forward_cuda(input.clone(), teacher_tensor)
        .expect("CUDA teacher forward; teacher uses independent seed");
    Dataset {
        input,
        target,
        examples,
        in_features,
        out_features,
    }
}

fn optimizer(kind: OptimizerKind, decay: f64) -> ModuleOptimizer {
    match kind {
        OptimizerKind::Adam => AdamConfig::new()
            .with_weight_decay(Some(WeightDecayConfig::new(decay as f32)))
            .init(),
        OptimizerKind::AdamW => AdamWConfig::new().with_weight_decay(decay as f32).init(),
    }
}

fn make_model(
    device: &Device,
    in_features: usize,
    out_features: usize,
    weights: &[f32],
) -> TrainableOctonion {
    let tensor = Tensor::<3>::from_data(
        TensorData::new(weights.to_vec(), [8, out_features / 8, in_features / 8]),
        device,
    )
    .autodiff()
    .with_gradient_checkpointing_strategy(GradientCheckpointingStrategy::Disabled);
    TrainableOctonion {
        weights: Param::from_tensor(tensor),
    }
}

fn cpu_gradient_f64(
    input: &[f32],
    target: &[f32],
    weights: &[f32],
    batch: usize,
    in_features: usize,
    out_features: usize,
) -> Vec<f64> {
    let in_groups = in_features / 8;
    let out_groups = out_features / 8;
    let structure = octonion_structure();
    let mut prediction = vec![0.0_f64; batch * out_features];
    for n in 0..batch {
        for j in 0..out_groups {
            for i in 0..in_groups {
                for b in 0..8 {
                    for a in 0..8 {
                        let c = (0..8).find(|&c| structure[a][b][c] != 0.0).unwrap();
                        let wi = a * out_groups * in_groups + j * in_groups + i;
                        let xi = n * in_features + i * 8 + b;
                        let yi = n * out_features + j * 8 + c;
                        prediction[yi] +=
                            structure[a][b][c] * f64::from(weights[wi]) * f64::from(input[xi]);
                    }
                }
            }
        }
    }

    let scale = 2.0 / (batch * out_features) as f64;
    let mut gradient = vec![0.0_f64; weights.len()];
    for a in 0..8 {
        for j in 0..out_groups {
            for i in 0..in_groups {
                let wi = a * out_groups * in_groups + j * in_groups + i;
                for n in 0..batch {
                    for b in 0..8 {
                        let c = (0..8).find(|&c| structure[a][b][c] != 0.0).unwrap();
                        let xi = n * in_features + i * 8 + b;
                        let yi = n * out_features + j * 8 + c;
                        let error = prediction[yi] - f64::from(target[yi]);
                        gradient[wi] += scale * error * structure[a][b][c] * f64::from(input[xi]);
                    }
                }
            }
        }
    }
    gradient
}

fn max_abs_error(actual: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (f64::from(*a) - b).abs())
        .fold(0.0, f64::max)
}

fn csv_append(path: &Path, header: &str, row: &str) {
    let exists = path.exists();
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .unwrap_or_else(|error| panic!("cannot open {}: {error}", path.display()));
    if !exists {
        writeln!(file, "{header}").expect("write CSV header");
    }
    writeln!(file, "{row}").expect("write CSV row");
}

fn output_dir(options: &Options) -> &Path {
    &options.output
}

fn run_name(
    phase: Phase,
    features: usize,
    batch: usize,
    init: InitKind,
    optimizer: OptimizerKind,
    decay: f64,
    lr: f64,
) -> String {
    format!(
        "{}-{}-b{}-{}-{}-wd{}-lr{}",
        phase.as_str(),
        features,
        batch,
        init.as_str(),
        optimizer.as_str(),
        decay,
        lr
    )
}

fn training_run(
    phase: Phase,
    features: usize,
    batch: usize,
    updates: usize,
    learning_rate: f64,
    init: InitKind,
    optimizer_kind: OptimizerKind,
    decay: f64,
    dataset: &Dataset,
    validation: &Dataset,
    initial_weights: &[f32],
    device: &Device,
    out_dir: &Path,
    extend_if_stable: bool,
) -> RunResult {
    let out_features = features;
    let mut model = make_model(device, features, out_features, initial_weights);
    let mut opt = optimizer(optimizer_kind, decay);
    let max_updates = if extend_if_stable {
        EXTENDED_UPDATES
    } else {
        updates
    };
    let mut rows = Vec::with_capacity(max_updates);
    let mut initial_gradient_values = Vec::new();
    let mut initial_output_values = Vec::new();
    let mut initial_input_values = Vec::new();
    let mut initial_target_values = Vec::new();
    let mut initial_gradient_l2 = None;
    #[cfg(feature = "fusion")]
    let cuda_device = dataset
        .input
        .clone()
        .try_into_primitive::<Cuda>()
        .expect("CUDA dataset input")
        .client
        .device()
        .clone();
    #[cfg(not(feature = "fusion"))]
    let cuda_device = dataset
        .input
        .clone()
        .try_into_primitive::<Cuda>()
        .expect("CUDA dataset input")
        .device;
    let start_time = Instant::now();
    let mut extended = false;

    for step in 0..max_updates {
        let start = (step * batch) % dataset.examples;
        let (input, target) = dataset.batch(start, batch);
        let output = octonion_forward_cuda_autodiff(input, model.weights.val())
            .expect("Octonion Autodiff forward");
        let output_values = read_tensor(output.clone());
        let target_values = read_tensor(target.clone());
        let output_stats = moments(&output_values);
        let loss = mse(output, &target);
        let loss_value = f64::from(read_scalar(loss.clone()));
        let gradients = loss.backward();
        let gradient_values = read_tensor(
            model
                .weights
                .val()
                .grad(&gradients)
                .expect("tracked Octonion weights have gradient"),
        );
        let gradient_stats = moments(&gradient_values);
        if step == 0 {
            initial_gradient_l2 = Some(gradient_stats.l2);
            initial_gradient_values = gradient_values.clone();
            initial_output_values = output_values.clone();
            initial_input_values = read_tensor(dataset.batch(start, batch).0);
            initial_target_values = target_values.clone();
        }
        let gradient_errors = error_counts(&gradient_values);
        let output_errors = error_counts(&output_values);
        let loss_error = error_counts(&[loss_value as f32]);
        let nan_count = gradient_errors.0 + output_errors.0 + loss_error.0;
        let inf_count = gradient_errors.1 + output_errors.1 + loss_error.1;
        let grads = GradientsParams::from_grads(gradients, &model);
        model = opt.step(learning_rate, model, grads);

        let weight_values = read_tensor(model.weights.val());
        let weight_stats = moments(&weight_values);
        let weight_errors = error_counts(&weight_values);
        let validation_loss = if (step + 1) % 10 == 0 || step + 1 == max_updates {
            let (validation_input, validation_target) = validation.batch(0, validation.examples);
            let validation_output =
                octonion_forward_cuda_autodiff(validation_input, model.weights.val())
                    .expect("validation forward");
            Some(f64::from(read_scalar(mse(
                validation_output,
                &validation_target,
            ))))
        } else {
            None
        };
        let nan_count = nan_count + weight_errors.0;
        let inf_count = inf_count + weight_errors.1;
        let exploding = initial_gradient_l2
            .is_some_and(|initial| initial > 0.0 && gradient_stats.l2 > initial * 10.0);
        let row = HistoryRow {
            step: step + 1,
            train_loss: loss_value,
            validation_loss,
            output_mean: output_stats.mean,
            output_std: output_stats.std,
            gradient_l2: gradient_stats.l2,
            gradient_rms: gradient_stats.rms,
            weight_l2: weight_stats.l2,
            weight_rms: weight_stats.rms,
            nan_count,
            inf_count,
            exploding,
        };
        save_history(
            out_dir,
            phase,
            features,
            batch,
            init,
            optimizer_kind,
            decay,
            learning_rate,
            &row,
        );
        rows.push(row);

        if extend_if_stable && step + 1 == updates {
            extended = stable_for_extension(&rows);
            if !extended {
                break;
            }
            println!(
                "EXTEND features={features} lr={learning_rate}: continuing same optimizer state to {max_updates} updates"
            );
        }
    }
    sync(&cuda_device);
    let duration = start_time.elapsed();
    let (final_input, final_target) = dataset.batch(0, batch);
    let final_output = octonion_forward_cuda_autodiff(final_input, model.weights.val())
        .expect("final training-set forward");
    let final_train_loss = f64::from(read_scalar(mse(final_output, &final_target)));
    let final_weights = read_tensor(model.weights.val());

    save_summary(
        out_dir,
        phase,
        features,
        batch,
        init,
        optimizer_kind,
        decay,
        learning_rate,
        &rows,
        final_train_loss,
        duration,
        extended,
    );
    save_svg(
        out_dir,
        &run_name(
            phase,
            features,
            batch,
            init,
            optimizer_kind,
            decay,
            learning_rate,
        ),
        &rows,
    );
    RunResult {
        rows,
        initial_gradient: initial_gradient_values,
        initial_output: initial_output_values,
        initial_input: initial_input_values,
        initial_target: initial_target_values,
        final_weights,
    }
}

fn stable_for_extension(rows: &[HistoryRow]) -> bool {
    let Some(initial) = rows.first() else {
        return false;
    };
    let Some(final_row) = rows.last() else {
        return false;
    };
    let max_loss = rows
        .iter()
        .map(|row| row.train_loss)
        .fold(f64::NEG_INFINITY, f64::max);
    rows.iter()
        .all(|row| row.nan_count == 0 && row.inf_count == 0)
        && final_row.train_loss < initial.train_loss
        && max_loss <= initial.train_loss.max(1e-20) * 10.0
        && rows.iter().all(|row| !row.exploding)
}

fn save_history(
    out_dir: &Path,
    phase: Phase,
    features: usize,
    batch: usize,
    init: InitKind,
    optimizer_kind: OptimizerKind,
    decay: f64,
    lr: f64,
    row: &HistoryRow,
) {
    csv_append(
        &out_dir.join("history.csv"),
        "phase,features,batch,init,optimizer,weight_decay,lr,step,train_loss,validation_loss,output_mean,output_std,dw_l2,dw_rms,weight_l2,weight_rms,nan_count,inf_count,exploding",
        &format!(
            "{},{},{},{},{},{},{},{},{:.9e},{},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{},{},{}",
            phase.as_str(),
            features,
            batch,
            init.as_str(),
            optimizer_kind.as_str(),
            decay,
            lr,
            row.step,
            row.train_loss,
            row.validation_loss
                .map_or_else(String::new, |value| format!("{value:.9e}")),
            row.output_mean,
            row.output_std,
            row.gradient_l2,
            row.gradient_rms,
            row.weight_l2,
            row.weight_rms,
            row.nan_count,
            row.inf_count,
            row.exploding
        ),
    );
}

fn save_summary(
    out_dir: &Path,
    phase: Phase,
    features: usize,
    batch: usize,
    init: InitKind,
    optimizer_kind: OptimizerKind,
    decay: f64,
    lr: f64,
    rows: &[HistoryRow],
    final_train_loss: f64,
    duration: Duration,
    extended: bool,
) {
    let losses: Vec<f64> = rows.iter().map(|row| row.train_loss).collect();
    let initial = losses.first().copied().unwrap_or(f64::NAN);
    let final_loss = final_train_loss;
    let min_loss = losses
        .iter()
        .copied()
        .chain([final_train_loss])
        .fold(f64::INFINITY, f64::min);
    let max_loss = losses
        .iter()
        .copied()
        .chain([final_train_loss])
        .fold(f64::NEG_INFINITY, f64::max);
    let increases = losses.windows(2).filter(|pair| pair[1] > pair[0]).count()
        + usize::from(losses.last().is_some_and(|last| final_train_loss > *last));
    let nan_count = rows.iter().map(|row| row.nan_count).sum::<usize>();
    let nan_count = nan_count + usize::from(final_loss.is_nan());
    let inf_count =
        rows.iter().map(|row| row.inf_count).sum::<usize>() + usize::from(final_loss.is_infinite());
    let exploding_steps = rows.iter().filter(|row| row.exploding).count();
    let stable = nan_count == 0
        && inf_count == 0
        && final_loss < initial
        && max_loss <= initial.max(1e-20) * 10.0
        && exploding_steps == 0;
    csv_append(
        &out_dir.join("summary.csv"),
        "phase,features,batch,init,optimizer,weight_decay,lr,updates,initial_loss,final_loss,min_loss,max_loss,loss_increases,nan_count,inf_count,exploding_steps,elapsed_seconds,stable_for_extension,extended_to_300",
        &format!(
            "{},{},{},{},{},{},{},{},{:.9e},{:.9e},{:.9e},{:.9e},{},{},{},{},{:.6},{},{}",
            phase.as_str(),
            features,
            batch,
            init.as_str(),
            optimizer_kind.as_str(),
            decay,
            lr,
            rows.len(),
            initial,
            final_loss,
            min_loss,
            max_loss,
            increases,
            nan_count,
            inf_count,
            exploding_steps,
            duration.as_secs_f64(),
            stable,
            extended
        ),
    );
    println!(
        "SUMMARY phase={} features={} batch={} init={} optimizer={} wd={} lr={} updates={} initial={:.6e} final={:.6e} min={:.6e} max={:.6e} increases={} NaN={} Inf={} exploding_steps={} elapsed={:.2}s stable_for_extension={} extended_to_300={}",
        phase.as_str(),
        features,
        batch,
        init.as_str(),
        optimizer_kind.as_str(),
        decay,
        lr,
        rows.len(),
        initial,
        final_loss,
        min_loss,
        max_loss,
        increases,
        nan_count,
        inf_count,
        exploding_steps,
        duration.as_secs_f64(),
        stable,
        extended
    );
}

fn save_svg(out_dir: &Path, name: &str, rows: &[HistoryRow]) {
    if rows.is_empty() {
        return;
    }
    let metrics: [(&str, fn(&HistoryRow) -> f64); 3] = [
        ("Training loss", |row| row.train_loss),
        ("Gradient L2", |row| row.gradient_l2),
        ("Weight L2", |row| row.weight_l2),
    ];
    let mut svg = String::from(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="900" viewBox="0 0 1000 900"><rect width="100%" height="100%" fill="white"/>"#,
    );
    for (panel, (title, metric)) in metrics.iter().enumerate() {
        let top = 40 + panel * 285;
        let left = 90.0;
        let width = 850.0;
        let height = 220.0;
        let values: Vec<f64> = rows.iter().map(|row| metric(row)).collect();
        let min = values.iter().copied().fold(f64::INFINITY, f64::min);
        let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let span = (max - min).max(1e-20);
        svg.push_str(&format!(
            r##"<text x="90" y="{}" font-family="sans-serif" font-size="20">{}</text><path d="M {left} {} V {} H {}" fill="none" stroke="#555"/>"##,
            top + 20,
            title,
            top as f64 + 35.0,
            top as f64 + 35.0 + height,
            left + width
        ));
        let points = values
            .iter()
            .enumerate()
            .map(|(index, value)| {
                let x =
                    left + index as f64 * width / (values.len().saturating_sub(1).max(1)) as f64;
                let y = top as f64 + 35.0 + height - (value - min) / span * height;
                format!("{x:.1},{y:.1}")
            })
            .collect::<Vec<_>>()
            .join(" ");
        svg.push_str(&format!(
            r##"<polyline points="{points}" fill="none" stroke="#1769aa" stroke-width="2"/><text x="10" y="{}" font-family="sans-serif" font-size="12">{min:.3e} .. {max:.3e}</text>"##,
            top as f64 + 50.0 + height
        ));
    }
    svg.push_str("</svg>");
    fs::write(out_dir.join(format!("{name}.svg")), svg).expect("write SVG plot");
}

fn record_initialization(
    out_dir: &Path,
    features: usize,
    batch: usize,
    init: InitKind,
    lr: f64,
    weights: &[f32],
    run: &RunResult,
) {
    let weight_stats = moments(weights);
    let output_stats = moments(&run.initial_output);
    let input_stats = moments(&run.initial_input);
    let expected_variance = features as f64 * weight_stats.variance * input_stats.variance;
    let per_example_losses: Vec<f32> = run
        .initial_output
        .chunks_exact(features)
        .zip(run.initial_target.chunks_exact(features))
        .map(|(output, target)| {
            output
                .iter()
                .zip(target)
                .map(|(output, target)| (output - target).powi(2))
                .sum::<f32>()
                / features as f32
        })
        .collect();
    let loss_stats = moments(&per_example_losses);
    let cpu_error = if features <= CPU_GRADIENT_MAX_FEATURES {
        let expected = cpu_gradient_f64(
            &run.initial_input,
            &run.initial_target,
            weights,
            batch,
            features,
            features,
        );
        Some(max_abs_error(&run.initial_gradient, &expected))
    } else {
        None
    };
    if let Some(error) = cpu_error {
        assert!(
            error < CPU_GRADIENT_TOLERANCE,
            "CUDA-vs-CPU-f64 dW mismatch for {features} features and {init:?}: {error}"
        );
    }
    csv_append(
        &out_dir.join("initialization.csv"),
        "features,batch,init,lr,weight_std,weight_l2,output_mean,output_std,input_std,initial_per_example_loss_mean,initial_per_example_loss_std,predicted_output_variance,empirical_output_variance,initial_dw_l2,initial_dw_rms,cpu_f64_dw_max_error",
        &format!(
            "{},{},{},{},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{}",
            features,
            batch,
            init.as_str(),
            lr,
            weight_stats.std,
            weight_stats.l2,
            output_stats.mean,
            output_stats.std,
            input_stats.std,
            loss_stats.mean,
            loss_stats.std,
            expected_variance,
            output_stats.variance,
            moments(&run.initial_gradient).l2,
            moments(&run.initial_gradient).rms,
            cpu_error.map_or_else(String::new, |value| format!("{value:.9e}"))
        ),
    );
    println!(
        "INIT features={} variant={} weight_std={:.4e} output_std={:.4e} predicted_var={:.4e} empirical_var={:.4e} initial_dW_L2={:.4e} CPU_f64_dW_error={}",
        features,
        init.as_str(),
        weight_stats.std,
        output_stats.std,
        expected_variance,
        output_stats.variance,
        moments(&run.initial_gradient).l2,
        cpu_error.map_or_else(|| "SKIPPED".to_string(), |value| format!("{value:.3e}"))
    );
}

fn evaluate_phase(
    phase: Phase,
    features: usize,
    batch: usize,
    updates: usize,
    lr: f64,
    init: InitKind,
    optimizer_kind: OptimizerKind,
    decay: f64,
    device: &Device,
    out_dir: &Path,
) -> RunResult {
    let teacher = teacher_weights(features, features);
    let train = create_dataset(
        device,
        features,
        features,
        TRAIN_EXAMPLES,
        0x5eed_2026 ^ features as u64,
        &teacher,
    );
    let validation = create_dataset(
        device,
        features,
        features,
        VALIDATION_EXAMPLES,
        0x51da_2026 ^ features as u64,
        &teacher,
    );
    let weights = initialized_weights(init, features, features);
    training_run(
        phase,
        features,
        batch,
        updates,
        lr,
        init,
        optimizer_kind,
        decay,
        &train,
        &validation,
        &weights,
        device,
        out_dir,
        false,
    )
}

fn run_lr_screen(device: &Device, out_dir: &Path) {
    for features in FEATURES {
        for lr in LEARNING_RATES {
            let teacher = teacher_weights(features, features);
            let train = create_dataset(
                device,
                features,
                features,
                TRAIN_EXAMPLES,
                0x5eed_2026 ^ features as u64,
                &teacher,
            );
            let validation = create_dataset(
                device,
                features,
                features,
                VALIDATION_EXAMPLES,
                0x51da_2026 ^ features as u64,
                &teacher,
            );
            let weights = initialized_weights(InitKind::PythonNormal, features, features);
            let _ = training_run(
                Phase::LearningRate,
                features,
                BATCH_LR,
                BASE_UPDATES,
                lr,
                InitKind::PythonNormal,
                OptimizerKind::Adam,
                0.0,
                &train,
                &validation,
                &weights,
                device,
                out_dir,
                true,
            );
        }
    }
}

fn run_init_screen(lr: f64, device: &Device, out_dir: &Path) {
    for features in FEATURES {
        for init in [
            InitKind::PythonNormal,
            InitKind::RustUniform,
            InitKind::XavierNormal,
        ] {
            let teacher = teacher_weights(features, features);
            let train = create_dataset(
                device,
                features,
                features,
                TRAIN_EXAMPLES,
                0x5eed_2026 ^ features as u64,
                &teacher,
            );
            let validation = create_dataset(
                device,
                features,
                features,
                VALIDATION_EXAMPLES,
                0x51da_2026 ^ features as u64,
                &teacher,
            );
            let weights = initialized_weights(init, features, features);
            let run = training_run(
                Phase::Initialization,
                features,
                BATCH_LR,
                BASE_UPDATES,
                lr,
                init,
                OptimizerKind::Adam,
                0.0,
                &train,
                &validation,
                &weights,
                device,
                out_dir,
                false,
            );
            record_initialization(out_dir, features, BATCH_LR, init, lr, &weights, &run);
        }
    }
}

fn run_optimizer_comparison(lr: f64, init: InitKind, device: &Device, out_dir: &Path) {
    for features in FEATURES {
        let mut adam_zero_decay = None;
        for optimizer_kind in [OptimizerKind::Adam, OptimizerKind::AdamW] {
            for decay in WEIGHT_DECAYS {
                let result = evaluate_phase(
                    Phase::Optimizer,
                    features,
                    BATCH_LR,
                    BASE_UPDATES,
                    lr,
                    init,
                    optimizer_kind,
                    decay,
                    device,
                    out_dir,
                );
                if decay == 0.0 && optimizer_kind == OptimizerKind::Adam {
                    adam_zero_decay = Some(result);
                } else if decay == 0.0 && optimizer_kind == OptimizerKind::AdamW {
                    let adam = adam_zero_decay
                        .as_ref()
                        .expect("Adam zero-decay run precedes AdamW");
                    let weight_error = adam
                        .final_weights
                        .iter()
                        .zip(&result.final_weights)
                        .map(|(left, right)| (left - right).abs())
                        .fold(0.0_f32, f32::max);
                    let loss_error = (adam.rows.last().unwrap().train_loss
                        - result.rows.last().unwrap().train_loss)
                        .abs();
                    assert!(
                        weight_error < 1e-5 && loss_error < 1e-5,
                        "Adam/AdamW mismatch at zero decay for {features}: loss={loss_error}, weights={weight_error}"
                    );
                    csv_append(
                        &out_dir.join("optimizer-parity.csv"),
                        "features,lr,init,updates,adam_adamw_final_loss_abs_error,adam_adamw_final_weight_max_abs_error",
                        &format!(
                            "{features},{lr},{},{},{loss_error:.9e},{weight_error:.9e}",
                            init.as_str(),
                            result.rows.len()
                        ),
                    );
                    println!(
                        "OPTIMIZER_ZERO_DECAY features={features} final_loss_abs_error={loss_error:.3e} final_weight_max_abs_error={weight_error:.3e}"
                    );
                }
            }
        }
    }
}

fn run_batch_comparison(
    lr: f64,
    init: InitKind,
    optimizer_kind: OptimizerKind,
    decay: f64,
    device: &Device,
    out_dir: &Path,
) {
    for features in FEATURES {
        for batch in [8, 32] {
            let updates = EQUAL_EXAMPLE_BUDGET / batch;
            let _ = evaluate_phase(
                Phase::Batch,
                features,
                batch,
                updates,
                lr,
                init,
                optimizer_kind,
                decay,
                device,
                out_dir,
            );
        }
    }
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
    sync(device);
    let start = Instant::now();
    let result = black_box(operation());
    sync(device);
    let elapsed = start.elapsed();
    drop(result);
    elapsed
}

fn measure_performance(
    features: usize,
    batch: usize,
    lr: f64,
    init: InitKind,
    optimizer_kind: OptimizerKind,
    decay: f64,
    device: &Device,
    out_dir: &Path,
) {
    let teacher = teacher_weights(features, features);
    let dataset = create_dataset(
        device,
        features,
        features,
        batch,
        0x5eed_2026 ^ features as u64,
        &teacher,
    );
    let (input, target) = dataset.batch(0, batch);
    let weights_values = initialized_weights(init, features, features);
    let weights = Tensor::<3>::from_data(
        TensorData::new(weights_values.clone(), [8, features / 8, features / 8]),
        device,
    );
    let grad = Tensor::<2>::ones([batch, features], device);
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
    let mut forward =
        || octonion_forward_cuda(input.clone(), weights.clone()).expect("benchmark forward");
    let mut backward_dx =
        || octonion_backward_dx_cuda(grad.clone(), weights.clone()).expect("benchmark dX");
    let mut backward_dw =
        || octonion_backward_dw_cuda(input.clone(), grad.clone()).expect("benchmark dW");
    for _ in 0..WARMUP_SAMPLES {
        drop(forward());
        drop(backward_dx());
        drop(backward_dw());
        sync(&cuda_device);
    }
    let forward_samples = (0..MEASURED_SAMPLES)
        .map(|_| measure_tensor(&mut forward, &cuda_device))
        .collect();
    let dx_samples = (0..MEASURED_SAMPLES)
        .map(|_| measure_tensor(&mut backward_dx, &cuda_device))
        .collect();
    let backward_samples = (0..MEASURED_SAMPLES)
        .map(|_| measure_tensor(&mut backward_dw, &cuda_device))
        .collect();

    let mut model = Some(make_model(device, features, features, &weights_values));
    let mut opt = optimizer(optimizer_kind, decay);
    let mut train_step = || {
        let current = model.take().expect("benchmark model exists");
        let output = octonion_forward_cuda_autodiff(input.clone(), current.weights.val())
            .expect("benchmark Autodiff forward");
        let gradients = GradientsParams::from_grads(mse(output, &target).backward(), &current);
        model = Some(opt.step(lr, current, gradients));
    };
    for _ in 0..WARMUP_SAMPLES {
        train_step();
        sync(&cuda_device);
    }
    let step_samples = (0..MEASURED_SAMPLES)
        .map(|_| {
            sync(&cuda_device);
            let start = Instant::now();
            train_step();
            sync(&cuda_device);
            start.elapsed()
        })
        .collect();
    let forward_us = median(forward_samples).as_secs_f64() * 1e6;
    let dx_us = median(dx_samples).as_secs_f64() * 1e6;
    let backward_us = median(backward_samples).as_secs_f64() * 1e6;
    let step_us = median(step_samples).as_secs_f64() * 1e6;
    csv_append(
        &out_dir.join("performance.csv"),
        "features,batch,init,optimizer,weight_decay,lr,warmups,samples,forward_median_us,dx_median_us,dw_median_us,training_step_median_us",
        &format!(
            "{features},{batch},{},{},{decay},{lr},{WARMUP_SAMPLES},{MEASURED_SAMPLES},{forward_us:.3},{dx_us:.3},{backward_us:.3},{step_us:.3}",
            init.as_str(),
            optimizer_kind.as_str()
        ),
    );
    println!(
        "PERF features={features} batch={batch} init={} optimizer={} wd={decay} lr={lr} warmup={WARMUP_SAMPLES} samples={MEASURED_SAMPLES} forward={forward_us:.2}us dX={dx_us:.2}us dW={backward_us:.2}us step={step_us:.2}us",
        init.as_str(),
        optimizer_kind.as_str()
    );
}

fn run_performance(
    lr: f64,
    init: InitKind,
    optimizer_kind: OptimizerKind,
    decay: f64,
    features_filter: Option<usize>,
    batch_filter: Option<usize>,
    device: &Device,
    out_dir: &Path,
) {
    let feature_cases = FEATURES
        .into_iter()
        .filter(|features| features_filter.is_none_or(|selected| selected == *features));
    let batch_cases = [8, 32]
        .into_iter()
        .filter(|batch| batch_filter.is_none_or(|selected| selected == *batch));
    for features in feature_cases {
        for batch in batch_cases.clone() {
            measure_performance(
                features,
                batch,
                lr,
                init,
                optimizer_kind,
                decay,
                device,
                out_dir,
            );
        }
    }
}

fn main() {
    let options = parse_options();
    fs::create_dir_all(output_dir(&options)).expect("create output directory");
    let device = Device::cuda(0);
    println!(
        "Stage 4 Octonion stability study: phase={}, device=CUDA, dtype=FP32, checkpoint=Disabled",
        options.phase.as_str()
    );
    println!(
        "All training/runtime inputs are preloaded on CUDA. Diagnostic history reads values back; performance samples are measured separately with CUDA sync."
    );
    match options.phase {
        Phase::LearningRate => run_lr_screen(&device, output_dir(&options)),
        Phase::Initialization => run_init_screen(
            options.selected_lr.expect("validated LR"),
            &device,
            output_dir(&options),
        ),
        Phase::Optimizer => run_optimizer_comparison(
            options.selected_lr.expect("validated LR"),
            options.selected_init.expect("validated init"),
            &device,
            output_dir(&options),
        ),
        Phase::Batch => run_batch_comparison(
            options.selected_lr.expect("validated LR"),
            options.selected_init.expect("validated init"),
            options.optimizer.expect("validated optimizer"),
            options.weight_decay.expect("validated weight decay"),
            &device,
            output_dir(&options),
        ),
        Phase::Performance => run_performance(
            options.selected_lr.expect("validated LR"),
            options.selected_init.expect("validated init"),
            options.optimizer.expect("validated optimizer"),
            options.weight_decay.expect("validated weight decay"),
            options.features_filter,
            options.batch_filter,
            &device,
            output_dir(&options),
        ),
    }
}
