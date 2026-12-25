pub mod cuda;
pub mod data;
pub mod layers;
pub mod lowrank_offload;
pub mod models;
pub mod sft;
pub mod training;

/// Shared lock for CUDA unit tests. CubeCL's RNG seed is process-global, so
/// tests that seed devices must not overlap with tests that initialize random
/// parameters (or with other GPU work that could affect autotuning).
#[cfg(test)]
pub(crate) mod test_support {
    pub(crate) fn cuda_test_lock() -> &'static std::sync::Mutex<()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        &LOCK
    }
}
