use std::hint::black_box;
use std::time::{Duration, Instant};

use burn::backend::{Backend, BackendTypes, cuda::Cuda};
use burn::prelude::*;
use burn::tensor::DType;
use cudarc::cublas::{CudaBlas, Gemm, GemmConfig, result, sys};
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr, DevicePtrMut};
use half::{bf16, f16};
use octox::layers::octonion_cubecl::{
    octonion_backward_dw_cuda_tiled, octonion_backward_dx_cuda, octonion_forward_cuda_tiled,
};
use octox::layers::octonion_dense::{
    octonion_dense_contract_dw_f16_cuda, octonion_dense_expand_cuda,
};

const BATCH: usize = 1024;
const IN_FEATURES: usize = 2048;
const OUT_FEATURES: usize = 8192;
const WARMUPS: usize = 5;
const SAMPLES: usize = 25;

fn burn_sync(device: &<Cuda as BackendTypes>::Device) {
    <Cuda as Backend>::sync(device).expect("Burn CUDA sync");
}

fn median(mut samples: Vec<Duration>) -> Duration {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn time_burn_expand(weights: &Tensor<3>, device: &<Cuda as BackendTypes>::Device) -> Duration {
    for _ in 0..WARMUPS {
        drop(octonion_dense_expand_cuda(weights.clone()).expect("dense expand warmup"));
        burn_sync(device);
    }
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        burn_sync(device);
        let start = Instant::now();
        let output = black_box(octonion_dense_expand_cuda(weights.clone()).expect("dense expand"));
        burn_sync(device);
        samples.push(start.elapsed());
        drop(output);
    }
    median(samples)
}

fn burn_fp16_dense_gemm(input: &Tensor<2>, weights: &Tensor<3>) -> Tensor<2> {
    let dense = octonion_dense_expand_cuda(weights.clone())
        .expect("Burn dense expansion")
        .cast(DType::F16);
    input
        .clone()
        .cast(DType::F16)
        .matmul(dense.transpose())
        .cast(DType::F32)
}

fn burn_fp16_dense_training_step(
    input: &Tensor<2>,
    weights: &Tensor<3>,
    grad: &Tensor<2>,
) -> (Tensor<2>, Tensor<2>, Tensor<3>) {
    let dense = octonion_dense_expand_cuda(weights.clone())
        .expect("Burn dense expansion")
        .cast(DType::F16);
    let input_f16 = input.clone().cast(DType::F16);
    let grad_f16 = grad.clone().cast(DType::F16);
    let output = input_f16
        .clone()
        .matmul(dense.clone().transpose())
        .cast(DType::F32);
    let dx = grad_f16.clone().matmul(dense).cast(DType::F32);
    let dense_dw = grad_f16.transpose().matmul(input_f16);
    let dw = octonion_dense_contract_dw_f16_cuda(dense_dw, OUT_FEATURES / 8, IN_FEATURES / 8)
        .expect("contract dense FP16 gradient");
    (output, dx, dw)
}

fn time_burn_training_step(
    input: &Tensor<2>,
    weights: &Tensor<3>,
    grad: &Tensor<2>,
    device: &<Cuda as BackendTypes>::Device,
) -> Duration {
    for _ in 0..WARMUPS {
        drop(burn_fp16_dense_training_step(input, weights, grad));
        burn_sync(device);
    }
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        burn_sync(device);
        let start = Instant::now();
        let result = black_box(burn_fp16_dense_training_step(input, weights, grad));
        burn_sync(device);
        samples.push(start.elapsed());
        drop(result);
    }
    median(samples)
}

fn time_octonion_training_step(
    input: &Tensor<2>,
    weights: &Tensor<3>,
    grad: &Tensor<2>,
    device: &<Cuda as BackendTypes>::Device,
) -> Duration {
    for _ in 0..WARMUPS {
        let output = octonion_forward_cuda_tiled(input.clone(), weights.clone())
            .expect("tiled forward warmup");
        let dx = octonion_backward_dx_cuda(grad.clone(), weights.clone()).expect("dX warmup");
        let dw =
            octonion_backward_dw_cuda_tiled(input.clone(), grad.clone()).expect("tiled dW warmup");
        drop((output, dx, dw));
        burn_sync(device);
    }
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        burn_sync(device);
        let start = Instant::now();
        let output =
            octonion_forward_cuda_tiled(input.clone(), weights.clone()).expect("tiled forward");
        let dx = octonion_backward_dx_cuda(grad.clone(), weights.clone()).expect("dX");
        let dw = octonion_backward_dw_cuda_tiled(input.clone(), grad.clone()).expect("tiled dW");
        burn_sync(device);
        samples.push(start.elapsed());
        drop((output, dx, dw));
    }
    median(samples)
}

fn time_burn_fp16_dense_gemm(
    input: &Tensor<2>,
    weights: &Tensor<3>,
    device: &<Cuda as BackendTypes>::Device,
) -> Duration {
    for _ in 0..WARMUPS {
        drop(burn_fp16_dense_gemm(input, weights));
        burn_sync(device);
    }
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        burn_sync(device);
        let start = Instant::now();
        let output = black_box(burn_fp16_dense_gemm(input, weights));
        burn_sync(device);
        samples.push(start.elapsed());
        drop(output);
    }
    median(samples)
}

fn time_gemm<F>(stream: &CudaStream, mut run: F) -> Duration
where
    F: FnMut(),
{
    for _ in 0..WARMUPS {
        run();
        stream.synchronize().expect("cuBLAS warmup sync");
    }
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        stream.synchronize().expect("cuBLAS pre-sync");
        let start = Instant::now();
        run();
        stream.synchronize().expect("cuBLAS post-sync");
        samples.push(start.elapsed());
    }
    median(samples)
}

fn report(name: &str, duration: Duration, operations: f64, relative_error: f64) {
    let seconds = duration.as_secs_f64();
    println!(
        "{name:<12} {us:>12.2} {gflops:>14.3} {relative_error:>16.3e}",
        us = seconds * 1e6,
        gflops = operations / seconds / 1e9,
    );
}

fn relative_l2(actual: &[f32], expected: &[f32]) -> f64 {
    let (error, reference) =
        actual
            .iter()
            .zip(expected)
            .fold((0.0f64, 0.0f64), |(error, reference), (a, b)| {
                let difference = f64::from(*a - *b);
                (
                    error + difference * difference,
                    reference + f64::from(*b) * f64::from(*b),
                )
            });
    (error / reference.max(f64::MIN_POSITIVE)).sqrt()
}

#[allow(clippy::too_many_arguments)]
unsafe fn gemm_ex(
    blas: &CudaBlas,
    a_ptr: u64,
    a_type: sys::cudaDataType_t,
    b_ptr: u64,
    b_type: sys::cudaDataType_t,
    c_ptr: u64,
    c_type: sys::cudaDataType_t,
    compute_type: sys::cublasComputeType_t,
) -> Result<(), cudarc::cublas::result::CublasError> {
    let alpha = 1.0f32;
    let beta = 0.0f32;
    unsafe {
        result::gemm_ex(
            *blas.handle(),
            sys::cublasOperation_t::CUBLAS_OP_T,
            sys::cublasOperation_t::CUBLAS_OP_N,
            OUT_FEATURES as i32,
            BATCH as i32,
            IN_FEATURES as i32,
            (&alpha as *const f32).cast(),
            a_ptr as *const _,
            a_type,
            IN_FEATURES as i32,
            b_ptr as *const _,
            b_type,
            IN_FEATURES as i32,
            (&beta as *const f32).cast(),
            c_ptr as *mut _,
            c_type,
            OUT_FEATURES as i32,
            compute_type,
            sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
        )
    }
}

fn ptr<'a, T: cudarc::driver::DeviceRepr>(
    value: &'a CudaSlice<T>,
    stream: &'a CudaStream,
) -> (u64, cudarc::driver::SyncOnDrop<'a>) {
    value.device_ptr(stream)
}

fn run_gemm_ex<T: cudarc::driver::DeviceRepr>(
    blas: &CudaBlas,
    stream: &CudaStream,
    a: &CudaSlice<T>,
    a_type: sys::cudaDataType_t,
    b: &CudaSlice<T>,
    b_type: sys::cudaDataType_t,
    c: &mut CudaSlice<f32>,
    compute_type: sys::cublasComputeType_t,
) -> Result<(), cudarc::cublas::result::CublasError> {
    let (a_ptr, _a_sync) = ptr(a, stream);
    let (b_ptr, _b_sync) = ptr(b, stream);
    let (c_ptr, _c_sync) = c.device_ptr_mut(stream);
    unsafe {
        gemm_ex(
            blas,
            a_ptr,
            a_type,
            b_ptr,
            b_type,
            c_ptr,
            sys::cudaDataType_t::CUDA_R_32F,
            compute_type,
        )
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let burn_device = Device::cuda(0);
    let input_values: Vec<f32> = (0..BATCH * IN_FEATURES)
        .map(|index| ((index as f64 * 0.013).sin() * 0.5) as f32)
        .collect();
    let grad_values: Vec<f32> = (0..BATCH * OUT_FEATURES)
        .map(|index| ((index as f64 * 0.007).cos() * 0.25) as f32)
        .collect();
    let compact_values: Vec<f32> = (0..8 * (OUT_FEATURES / 8) * (IN_FEATURES / 8))
        .map(|index| {
            let index = index as f64;
            ((index * 0.017).sin() * 0.5 + (index * 0.031).cos() * 0.5)
                / (IN_FEATURES as f64).sqrt()
        })
        .map(|value| value as f32)
        .collect();
    let input = Tensor::<2>::from_data(
        TensorData::new(input_values.clone(), [BATCH, IN_FEATURES]),
        &burn_device,
    );
    let grad = Tensor::<2>::from_data(
        TensorData::new(grad_values, [BATCH, OUT_FEATURES]),
        &burn_device,
    );
    let weights = Tensor::<3>::from_data(
        TensorData::new(compact_values, [8, OUT_FEATURES / 8, IN_FEATURES / 8]),
        &burn_device,
    );
    #[cfg(feature = "fusion")]
    let cuda_device = weights
        .clone()
        .try_into_primitive::<Cuda>()
        .expect("CUDA weights")
        .client
        .device()
        .clone();
    #[cfg(not(feature = "fusion"))]
    let cuda_device = weights
        .clone()
        .try_into_primitive::<Cuda>()
        .expect("CUDA weights")
        .device;

    let expansion_time = time_burn_expand(&weights, &cuda_device);
    let dense_tensor = octonion_dense_expand_cuda(weights.clone())?;
    let dense_values = dense_tensor
        .into_data()
        .try_to_vec::<f32>()
        .expect("dense expanded weights are FP32");
    let reference = octonion_forward_cuda_tiled(input.clone(), weights.clone())?
        .into_data()
        .try_to_vec::<f32>()
        .expect("read Octonion tiled FP32 output");

    let baseline_dx = octonion_backward_dx_cuda(grad.clone(), weights.clone())?
        .into_data()
        .try_to_vec::<f32>()
        .expect("read tiled dX");
    let baseline_dw = octonion_backward_dw_cuda_tiled(input.clone(), grad.clone())?
        .into_data()
        .try_to_vec::<f32>()
        .expect("read tiled dW");
    let dense_training_result = burn_fp16_dense_training_step(&input, &weights, &grad);
    let dense_training_output = dense_training_result
        .0
        .into_data()
        .try_to_vec::<f32>()
        .expect("read dense training forward");
    let dense_training_dx = dense_training_result
        .1
        .into_data()
        .try_to_vec::<f32>()
        .expect("read dense training dX");
    let dense_training_dw = dense_training_result
        .2
        .into_data()
        .try_to_vec::<f32>()
        .expect("read dense training dW");
    let baseline_step_time = time_octonion_training_step(&input, &weights, &grad, &cuda_device);
    let dense_step_time = time_burn_training_step(&input, &weights, &grad, &cuda_device);

    let context = CudaContext::new(0)?;
    let stream = context.default_stream();
    let blas = CudaBlas::new(stream.clone())?;
    let w_f32 = stream.clone_htod(&dense_values)?;
    let x_f32 = stream.clone_htod(&input_values)?;
    let mut y_f32 = stream.alloc_zeros::<f32>(BATCH * OUT_FEATURES)?;
    let config = GemmConfig {
        transa: sys::cublasOperation_t::CUBLAS_OP_T,
        transb: sys::cublasOperation_t::CUBLAS_OP_N,
        m: OUT_FEATURES as i32,
        n: BATCH as i32,
        k: IN_FEATURES as i32,
        alpha: 1.0f32,
        lda: IN_FEATURES as i32,
        ldb: IN_FEATURES as i32,
        beta: 0.0f32,
        ldc: OUT_FEATURES as i32,
    };

    let sgemm_time = time_gemm(&stream, || unsafe {
        blas.gemm(config, &w_f32, &x_f32, &mut y_f32)
            .expect("cuBLAS SGEMM")
    });
    let sgemm_result = stream.clone_dtoh(&y_f32)?;
    let operations = 2.0 * BATCH as f64 * IN_FEATURES as f64 * OUT_FEATURES as f64;
    let burn_fp16_time = time_burn_fp16_dense_gemm(&input, &weights, &cuda_device);
    let burn_fp16_result = burn_fp16_dense_gemm(&input, &weights)
        .into_data()
        .try_to_vec::<f32>()
        .expect("read Burn FP16 dense GEMM output");

    let w_f16_host: Vec<f16> = dense_values.iter().copied().map(f16::from_f32).collect();
    let x_f16_host: Vec<f16> = input_values.iter().copied().map(f16::from_f32).collect();
    let w_f16 = stream.clone_htod(&w_f16_host)?;
    let x_f16 = stream.clone_htod(&x_f16_host)?;
    let mut y_f16_input = stream.alloc_zeros::<f32>(BATCH * OUT_FEATURES)?;
    let fp16_time = time_gemm(&stream, || {
        run_gemm_ex(
            &blas,
            &stream,
            &w_f16,
            sys::cudaDataType_t::CUDA_R_16F,
            &x_f16,
            sys::cudaDataType_t::CUDA_R_16F,
            &mut y_f16_input,
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
        )
        .expect("cuBLAS FP16 GEMMEx")
    });
    let fp16_result = stream.clone_dtoh(&y_f16_input)?;

    let w_bf16_host: Vec<bf16> = dense_values.iter().copied().map(bf16::from_f32).collect();
    let x_bf16_host: Vec<bf16> = input_values.iter().copied().map(bf16::from_f32).collect();
    let w_bf16 = stream.clone_htod(&w_bf16_host)?;
    let x_bf16 = stream.clone_htod(&x_bf16_host)?;
    let mut y_bf16_input = stream.alloc_zeros::<f32>(BATCH * OUT_FEATURES)?;
    let bf16_time = time_gemm(&stream, || {
        run_gemm_ex(
            &blas,
            &stream,
            &w_bf16,
            sys::cudaDataType_t::CUDA_R_16BF,
            &x_bf16,
            sys::cudaDataType_t::CUDA_R_16BF,
            &mut y_bf16_input,
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
        )
        .expect("cuBLAS BF16 GEMMEx")
    });
    let bf16_result = stream.clone_dtoh(&y_bf16_input)?;

    let mut y_tf32 = stream.alloc_zeros::<f32>(BATCH * OUT_FEATURES)?;
    let tf32_time = time_gemm(&stream, || {
        run_gemm_ex(
            &blas,
            &stream,
            &w_f32,
            sys::cudaDataType_t::CUDA_R_32F,
            &x_f32,
            sys::cudaDataType_t::CUDA_R_32F,
            &mut y_tf32,
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_TF32,
        )
        .expect("cuBLAS TF32 GEMMEx")
    });
    let tf32_result = stream.clone_dtoh(&y_tf32)?;

    println!(
        "Octonion dense expansion + cuBLAS ceiling; {WARMUPS} warmups, {SAMPLES} samples, median"
    );
    println!(
        "expansion_ms={:.3} (Burn wrapper, allocation, launch, sync)",
        expansion_time.as_secs_f64() * 1e3
    );
    println!("path              median_us   dense_GFLOP/s   relative_L2_error");
    report(
        "cublasSgemm",
        sgemm_time,
        operations,
        relative_l2(&sgemm_result, &reference),
    );
    report(
        "Burn FP16 GEMM",
        burn_fp16_time,
        operations,
        relative_l2(&burn_fp16_result, &reference),
    );
    report(
        "GEMMEx TF32",
        tf32_time,
        operations,
        relative_l2(&tf32_result, &reference),
    );
    report(
        "GEMMEx FP16",
        fp16_time,
        operations,
        relative_l2(&fp16_result, &reference),
    );
    report(
        "GEMMEx BF16",
        bf16_time,
        operations,
        relative_l2(&bf16_result, &reference),
    );
    println!("\nforward+dX+dW, with temporary dense weights; 5 warmups, 25 samples, median");
    println!("path             median_ms   speedup   forward_rel_L2   dX_rel_L2   dW_rel_L2");
    println!(
        "{:<16} {:>10.3} {:>9.3} {:>15.3e} {:>12.3e} {:>12.3e}",
        "Octonion tiled",
        baseline_step_time.as_secs_f64() * 1e3,
        1.0,
        relative_l2(&reference, &reference),
        relative_l2(&baseline_dx, &baseline_dx),
        relative_l2(&baseline_dw, &baseline_dw),
    );
    println!(
        "{:<16} {:>10.3} {:>9.3} {:>15.3e} {:>12.3e} {:>12.3e}",
        "Burn FP16 GEMM",
        dense_step_time.as_secs_f64() * 1e3,
        baseline_step_time.as_secs_f64() / dense_step_time.as_secs_f64(),
        relative_l2(&dense_training_output, &reference),
        relative_l2(&dense_training_dx, &baseline_dx),
        relative_l2(&dense_training_dw, &baseline_dw),
    );
    Ok(())
}
