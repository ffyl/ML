//! CPU-side backing store and deterministic VRAM residency planner for LowRank factors.
//!
//! This module owns host copies and residency metadata only. It does not perform CUDA
//! transfers or participate in autograd; the trainer must connect those operations to
//! the forward/backward lifecycle before training offload can be enabled.

use std::collections::HashMap;

/// Stable identifier assigned to one LowRank factor (A or B).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct FactorId(pub u64);

/// A row-major FP32 factor stored in CPU memory.
#[derive(Clone, Debug, PartialEq)]
pub struct HostFactor {
    rows: usize,
    cols: usize,
    values: Vec<f32>,
}

impl HostFactor {
    pub fn new(rows: usize, cols: usize, values: Vec<f32>) -> Result<Self, ResidencyError> {
        if rows == 0 || cols == 0 {
            return Err(ResidencyError::InvalidShape);
        }
        let expected = rows.checked_mul(cols).ok_or(ResidencyError::SizeOverflow)?;
        if values.len() != expected {
            return Err(ResidencyError::ValueCountMismatch { expected, actual: values.len() });
        }
        Ok(Self { rows, cols, values })
    }

    pub fn shape(&self) -> [usize; 2] { [self.rows, self.cols] }
    pub fn values(&self) -> &[f32] { &self.values }
    pub fn byte_len(&self) -> usize { self.values.len() * std::mem::size_of::<f32>() }
}

#[derive(Clone, Copy, Debug)]
struct ResidentEntry { bytes: usize, last_used: u64, pinned: bool }

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ResidencyError {
    InvalidShape,
    SizeOverflow,
    ValueCountMismatch { expected: usize, actual: usize },
    DuplicateFactor(FactorId),
    MissingFactor(FactorId),
    FactorExceedsBudget { factor_bytes: usize, budget_bytes: usize },
    PinnedFactorsExceedBudget { required_bytes: usize, budget_bytes: usize },
}

impl std::fmt::Display for ResidencyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidShape => write!(f, "factor dimensions must be positive"),
            Self::SizeOverflow => write!(f, "factor size overflowed usize"),
            Self::ValueCountMismatch { expected, actual } => write!(f, "factor has {actual} values, expected {expected}"),
            Self::DuplicateFactor(id) => write!(f, "factor {:?} already exists", id),
            Self::MissingFactor(id) => write!(f, "factor {:?} does not exist", id),
            Self::FactorExceedsBudget { factor_bytes, budget_bytes } => write!(f, "factor requires {factor_bytes} bytes, exceeding VRAM budget {budget_bytes}"),
            Self::PinnedFactorsExceedBudget { required_bytes, budget_bytes } => write!(f, "pinned factors require {required_bytes} bytes, exceeding VRAM budget {budget_bytes}"),
        }
    }
}
impl std::error::Error for ResidencyError {}

/// CPU master copies plus an LRU planner for a bounded GPU working set.
///
/// Host factors remain available when marked non-resident. admit() returns IDs
/// that the caller must evict from VRAM before uploading the requested factor.
/// This type updates metadata only; it never claims that a CUDA transfer occurred.
#[derive(Debug)]
pub struct LowRankResidencyManager {
    budget_bytes: usize,
    resident_bytes: usize,
    clock: u64,
    host: HashMap<FactorId, HostFactor>,
    resident: HashMap<FactorId, ResidentEntry>,
}

impl LowRankResidencyManager {
    pub fn new(budget_bytes: usize) -> Self {
        Self { budget_bytes, resident_bytes: 0, clock: 0, host: HashMap::new(), resident: HashMap::new() }
    }

    pub fn insert_host(&mut self, id: FactorId, factor: HostFactor) -> Result<(), ResidencyError> {
        if self.host.contains_key(&id) { return Err(ResidencyError::DuplicateFactor(id)); }
        self.host.insert(id, factor);
        Ok(())
    }

    pub fn host_factor(&self, id: FactorId) -> Result<&HostFactor, ResidencyError> {
        self.host.get(&id).ok_or(ResidencyError::MissingFactor(id))
    }

    pub fn remove_host(&mut self, id: FactorId) -> Result<HostFactor, ResidencyError> {
        if self.resident.contains_key(&id) { self.release(id)?; }
        self.host.remove(&id).ok_or(ResidencyError::MissingFactor(id))
    }

    /// Admit a factor and return least-recently-used victims. Pinned entries cannot
    /// be selected. The caller is responsible for actual device copies and autograd safety.
    pub fn admit(&mut self, id: FactorId) -> Result<Vec<FactorId>, ResidencyError> {
        let factor_bytes = self.host_factor(id)?.byte_len();
        if factor_bytes > self.budget_bytes {
            return Err(ResidencyError::FactorExceedsBudget { factor_bytes, budget_bytes: self.budget_bytes });
        }
        self.tick();
        if let Some(entry) = self.resident.get_mut(&id) {
            entry.last_used = self.clock;
            return Ok(Vec::new());
        }

        let pinned_bytes = self.resident.values().filter(|entry| entry.pinned).map(|entry| entry.bytes).sum::<usize>();
        if pinned_bytes + factor_bytes > self.budget_bytes {
            return Err(ResidencyError::PinnedFactorsExceedBudget { required_bytes: pinned_bytes + factor_bytes, budget_bytes: self.budget_bytes });
        }

        let mut victims = Vec::new();
        while self.resident_bytes + factor_bytes > self.budget_bytes {
            let victim = self.resident.iter()
                .filter(|(_, entry)| !entry.pinned)
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(victim, _)| *victim)
                .ok_or(ResidencyError::PinnedFactorsExceedBudget {
                    required_bytes: self.resident_bytes + factor_bytes,
                    budget_bytes: self.budget_bytes,
                })?;
            let entry = self.resident.remove(&victim).expect("selected resident factor");
            self.resident_bytes -= entry.bytes;
            victims.push(victim);
        }
        self.resident.insert(id, ResidentEntry { bytes: factor_bytes, last_used: self.clock, pinned: false });
        self.resident_bytes += factor_bytes;
        Ok(victims)
    }

    pub fn touch(&mut self, id: FactorId) -> Result<(), ResidencyError> {
        self.tick();
        let entry = self.resident.get_mut(&id).ok_or(ResidencyError::MissingFactor(id))?;
        entry.last_used = self.clock;
        Ok(())
    }

    pub fn pin(&mut self, id: FactorId) -> Result<(), ResidencyError> {
        self.touch(id)?;
        self.resident.get_mut(&id).expect("touched resident factor").pinned = true;
        Ok(())
    }

    pub fn unpin(&mut self, id: FactorId) -> Result<(), ResidencyError> {
        let entry = self.resident.get_mut(&id).ok_or(ResidencyError::MissingFactor(id))?;
        entry.pinned = false;
        Ok(())
    }

    pub fn release(&mut self, id: FactorId) -> Result<(), ResidencyError> {
        let entry = self.resident.remove(&id).ok_or(ResidencyError::MissingFactor(id))?;
        self.resident_bytes -= entry.bytes;
        Ok(())
    }

    pub fn is_resident(&self, id: FactorId) -> bool { self.resident.contains_key(&id) }
    pub fn budget_bytes(&self) -> usize { self.budget_bytes }
    pub fn resident_bytes(&self) -> usize { self.resident_bytes }
    pub fn host_bytes(&self) -> usize { self.host.values().map(HostFactor::byte_len).sum() }

    fn tick(&mut self) { self.clock = self.clock.wrapping_add(1); }
}

#[cfg(test)]
mod tests {
    use super::{FactorId, HostFactor, LowRankResidencyManager, ResidencyError};

    fn factor(elements: usize) -> HostFactor { HostFactor::new(1, elements, vec![0.0; elements]).unwrap() }

    #[test]
    fn stores_factor_in_host_memory_and_tracks_size() {
        let mut manager = LowRankResidencyManager::new(16);
        manager.insert_host(FactorId(1), factor(8)).unwrap();
        assert_eq!(manager.host_factor(FactorId(1)).unwrap().shape(), [1, 8]);
        assert_eq!(manager.host_bytes(), 32);
        assert_eq!(manager.resident_bytes(), 0);
    }

    #[test]
    fn admission_evicts_least_recently_used_factor() {
        let mut manager = LowRankResidencyManager::new(32);
        for id in 1..=3 { manager.insert_host(FactorId(id), factor(4)).unwrap(); }
        assert!(manager.admit(FactorId(1)).unwrap().is_empty());
        assert!(manager.admit(FactorId(2)).unwrap().is_empty());
        manager.touch(FactorId(1)).unwrap();
        assert_eq!(manager.admit(FactorId(3)).unwrap(), vec![FactorId(2)]);
        assert!(manager.is_resident(FactorId(1)));
        assert!(!manager.is_resident(FactorId(2)));
        assert!(manager.is_resident(FactorId(3)));
        assert_eq!(manager.resident_bytes(), 32);
    }

    #[test]
    fn pinned_factor_is_not_evicted() {
        let mut manager = LowRankResidencyManager::new(32);
        for id in 1..=3 { manager.insert_host(FactorId(id), factor(4)).unwrap(); }
        manager.admit(FactorId(1)).unwrap();
        manager.pin(FactorId(1)).unwrap();
        manager.admit(FactorId(2)).unwrap();
        assert_eq!(manager.admit(FactorId(3)).unwrap(), vec![FactorId(2)]);
        assert!(manager.is_resident(FactorId(1)));
    }

    #[test]
    fn rejects_factor_larger_than_budget_without_mutating_state() {
        let mut manager = LowRankResidencyManager::new(8);
        manager.insert_host(FactorId(1), factor(4)).unwrap();
        assert!(matches!(manager.admit(FactorId(1)), Err(ResidencyError::FactorExceedsBudget { .. })));
        assert_eq!(manager.resident_bytes(), 0);
    }

    #[test]
    fn refuses_admission_when_pinned_set_leaves_insufficient_space() {
        let mut manager = LowRankResidencyManager::new(32);
        for id in 1..=3 { manager.insert_host(FactorId(id), factor(4)).unwrap(); }
        manager.admit(FactorId(1)).unwrap();
        manager.pin(FactorId(1)).unwrap();
        manager.admit(FactorId(2)).unwrap();
        manager.pin(FactorId(2)).unwrap();
        assert!(matches!(manager.admit(FactorId(3)), Err(ResidencyError::PinnedFactorsExceedBudget { .. })));
        assert_eq!(manager.resident_bytes(), 32);
    }

    #[test]
    fn validates_factor_shape_and_value_count() {
        assert!(HostFactor::new(0, 1, vec![]).is_err());
        assert!(HostFactor::new(2, 2, vec![0.0; 3]).is_err());
    }
}
