//! Raw cuBLAS GEMMEx FFI acceleration module under opt/rfc-cuda-cublas.

use cudarc::cublas::{CudaBlas, result, sys};
use cudarc::driver::CudaStream;
use std::sync::Arc;

#[derive(Debug)]
pub enum CublasGemmError {
    Cublas(result::CublasError),
    InvalidDimensions,
}

impl std::fmt::Display for CublasGemmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cublas(e) => write!(f, "cuBLAS error: {e:?}"),
            Self::InvalidDimensions => write!(f, "invalid GEMM dimensions or null pointers"),
        }
    }
}

impl std::error::Error for CublasGemmError {}

/// Executes raw FP16 cuBLAS GEMMEx bound to the active CudaStream without host-side synchronization.
pub unsafe fn cublas_gemm_ex_f16(
    blas: &mut CudaBlas,
    stream: Arc<CudaStream>,
    m: i32,
    n: i32,
    k: i32,
    a_ptr: u64,
    b_ptr: u64,
    c_ptr: u64,
) -> Result<(), CublasGemmError> {
    if m <= 0 || n <= 0 || k <= 0 || a_ptr == 0 || b_ptr == 0 || c_ptr == 0 {
        return Err(CublasGemmError::InvalidDimensions);
    }

    let alpha: f32 = 1.0;
    let beta: f32 = 0.0;

    unsafe {
        blas.set_stream(stream).map_err(CublasGemmError::Cublas)?;
    }

    unsafe {
        result::gemm_ex(
            *blas.handle(),
            sys::cublasOperation_t::CUBLAS_OP_T,
            sys::cublasOperation_t::CUBLAS_OP_N,
            m,
            n,
            k,
            (&alpha as *const f32).cast(),
            a_ptr as *const _,
            sys::cudaDataType_t::CUDA_R_16F,
            k,
            b_ptr as *const _,
            sys::cudaDataType_t::CUDA_R_16F,
            k,
            (&beta as *const f32).cast(),
            c_ptr as *mut _,
            sys::cudaDataType_t::CUDA_R_32F,
            m,
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
        )
        .map_err(CublasGemmError::Cublas)
    }
}
