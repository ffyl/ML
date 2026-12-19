//! CPU reference implementation of the structured layer.
//! The Burn/CubeCL trainable kernel is intentionally kept separate until this
//! reference has been checked against the Python implementation.
use crate::octonion::{Structure, full_weight, octonion_structure};

#[derive(Clone, Debug)]
pub struct OctonionLinear {
    pub in_groups: usize,
    pub out_groups: usize,
    /// Flattened [8, out_groups, in_groups], same layout as Python `self.w`.
    pub weights: Vec<f64>,
    structure: Structure,
}

impl OctonionLinear {
    pub fn new(in_features: usize, out_features: usize, weights: Vec<f64>) -> Self {
        assert_eq!(in_features % 8, 0, "in_features must be divisible by 8");
        assert_eq!(out_features % 8, 0, "out_features must be divisible by 8");
        let in_groups = in_features / 8;
        let out_groups = out_features / 8;
        assert_eq!(weights.len(), 8 * in_groups * out_groups);
        Self {
            in_groups,
            out_groups,
            weights,
            structure: octonion_structure(),
        }
    }

    pub fn dense_weight(&self) -> Vec<f64> {
        full_weight(
            &self.weights,
            self.out_groups,
            self.in_groups,
            &self.structure,
        )
    }

    /// x is row-major [batch, in_features]. Reference only; does not allocate parameters as dense.
    pub fn forward_reference(&self, x: &[f64], batch: usize) -> Vec<f64> {
        let in_features = 8 * self.in_groups;
        let out_features = 8 * self.out_groups;
        assert_eq!(x.len(), batch * in_features);
        let mut y = vec![0.0; batch * out_features];
        for n in 0..batch {
            for j in 0..self.out_groups {
                for i in 0..self.in_groups {
                    let mut product = [0.0; 8];
                    for cc in 0..8 {
                        for b in 0..8 {
                            for a in 0..8 {
                                product[cc] += self.structure[a][b][cc]
                                    * self.weights[a * self.out_groups * self.in_groups
                                        + j * self.in_groups
                                        + i]
                                    * x[n * in_features + i * 8 + b];
                            }
                        }
                    }
                    for cc in 0..8 {
                        y[n * out_features + j * 8 + cc] += product[cc];
                    }
                }
            }
        }
        y
    }
}
