use approx::assert_abs_diff_eq;
use octox::layers::octonion_linear::OctonionLinear;
use octox::octonion::{cd_mul, full_weight, octonion_structure};

fn norm(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[test]
fn basis_identity_and_squares() {
    let c = octonion_structure();
    for a in 0..8 {
        for b in 0..8 {
            assert_eq!(c[0][b], {
                let mut e = [0.0; 8];
                e[b] = 1.0;
                e
            });
            assert_eq!(c[a][0], {
                let mut e = [0.0; 8];
                e[a] = 1.0;
                e
            });
        }
    }
    for i in 1..8 {
        let mut minus_one = [0.0; 8];
        minus_one[0] = -1.0;
        assert_eq!(c[i][i], minus_one);
    }
}

#[test]
fn norm_multiplicative_noncommutative_nonassociative_alternative() {
    let x = [0.3, -0.7, 1.1, 0.2, 0.9, -0.4, 0.6, 0.8];
    let y = [-0.2, 0.5, 0.4, 1.2, -0.3, 0.7, 0.1, -0.9];
    let z = [0.8, 0.1, -0.6, 0.3, 0.2, 1.0, -0.5, 0.4];
    let xy = cd_mul(&x, &y);
    assert_abs_diff_eq!(norm(&xy), norm(&x) * norm(&y), epsilon = 1e-10);
    assert!(
        norm(
            &cd_mul(&x, &y)
                .iter()
                .zip(cd_mul(&y, &x))
                .map(|(a, b)| a - b)
                .collect::<Vec<_>>()
        ) > 1e-6
    );
    let lhs = cd_mul(&cd_mul(&x, &y), &z);
    let rhs = cd_mul(&x, &cd_mul(&y, &z));
    assert!(norm(&lhs.iter().zip(rhs).map(|(a, b)| a - b).collect::<Vec<_>>()) > 1e-6);
    let xx_y = cd_mul(&cd_mul(&x, &x), &y);
    let x_xy = cd_mul(&x, &cd_mul(&x, &y));
    for (a, b) in xx_y.iter().zip(x_xy) {
        assert_abs_diff_eq!(*a, b, epsilon = 1e-10);
    }
}

#[test]
fn left_multiplication_block_is_scaled_orthogonal() {
    let c = octonion_structure();
    let w = [0.2, -0.3, 0.5, 0.7, -0.1, 0.9, 0.4, -0.6];
    let dense = full_weight(&w, 1, 1, &c);
    let scale = dot(&w, &w);
    for r in 0..8 {
        for col in 0..8 {
            let mut value = 0.0;
            for k in 0..8 {
                value += dense[k * 8 + r] * dense[k * 8 + col];
            }
            assert_abs_diff_eq!(value, if r == col { scale } else { 0.0 }, epsilon = 1e-10);
        }
    }
}

#[test]
fn structured_forward_matches_dense_reference() {
    let (m, n, batch) = (3usize, 5usize, 4usize);
    let weights: Vec<f64> = (0..8 * m * n)
        .map(|i| ((i * 17 % 29) as f64 - 14.0) / 13.0)
        .collect();
    let x: Vec<f64> = (0..batch * 8 * n)
        .map(|i| ((i * 11 % 31) as f64 - 15.0) / 17.0)
        .collect();
    let layer = OctonionLinear::new(8 * n, 8 * m, weights);
    let direct = layer.forward_reference(&x, batch);
    let dense = layer.dense_weight();
    let mut expected = vec![0.0; batch * 8 * m];
    for b in 0..batch {
        for o in 0..8 * m {
            for i in 0..8 * n {
                expected[b * 8 * m + o] += x[b * 8 * n + i] * dense[o * 8 * n + i];
            }
        }
    }
    for (a, b) in direct.iter().zip(expected) {
        assert_abs_diff_eq!(*a, b, epsilon = 1e-10);
    }
}
