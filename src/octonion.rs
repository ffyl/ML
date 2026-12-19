//! Reference Cayley-Dickson algebra, matching the uploaded `lm_octonion.py`.

pub type Octonion = [f64; 8];
pub type Structure = [[[f64; 8]; 8]; 8]; // C[a][b][c]

fn conjugate(x: &[f64]) -> Vec<f64> {
    let mut out: Vec<f64> = x.iter().map(|v| -*v).collect();
    if let Some(real) = out.first_mut() {
        *real = x[0];
    }
    out
}

/// Cayley-Dickson product: (a,b)(c,d) = (ac - conjugate(d)b, da + b conjugate(c)).
pub fn cd_mul(x: &[f64], y: &[f64]) -> Vec<f64> {
    assert_eq!(
        x.len(),
        y.len(),
        "Cayley-Dickson operands must have equal dimensions"
    );
    assert!(
        x.len().is_power_of_two(),
        "dimension must be a power of two"
    );
    if x.len() == 1 {
        return vec![x[0] * y[0]];
    }
    let h = x.len() / 2;
    let (a, b) = x.split_at(h);
    let (c, d) = y.split_at(h);
    let ac = cd_mul(a, c);
    let db = cd_mul(&conjugate(d), b);
    let da = cd_mul(d, a);
    let bc = cd_mul(b, &conjugate(c));
    let mut out = vec![0.0; x.len()];
    for i in 0..h {
        out[i] = ac[i] - db[i];
        out[h + i] = da[i] + bc[i];
    }
    out
}

pub fn octonion_structure() -> Structure {
    let mut c = [[[0.0; 8]; 8]; 8];
    for a in 0..8 {
        for b in 0..8 {
            let mut ea = [0.0; 8];
            let mut eb = [0.0; 8];
            ea[a] = 1.0;
            eb[b] = 1.0;
            let p = cd_mul(&ea, &eb);
            c[a][b].copy_from_slice(&p);
        }
    }
    c
}

/// Builds the exact dense reference matrix. `w` is laid out as [8, out_groups, in_groups].
/// Matrix row = (out_group, output_component), column = (in_group, input_component).
pub fn full_weight(w: &[f64], out_groups: usize, in_groups: usize, c: &Structure) -> Vec<f64> {
    assert_eq!(w.len(), 8 * out_groups * in_groups);
    let rows = 8 * out_groups;
    let cols = 8 * in_groups;
    let mut dense = vec![0.0; rows * cols];
    for j in 0..out_groups {
        for cc in 0..8 {
            for i in 0..in_groups {
                for b in 0..8 {
                    let mut sum = 0.0;
                    for a in 0..8 {
                        let wi = a * out_groups * in_groups + j * in_groups + i;
                        sum += c[a][b][cc] * w[wi];
                    }
                    dense[(j * 8 + cc) * cols + (i * 8 + b)] = sum;
                }
            }
        }
    }
    dense
}

pub fn dense_forward(
    x: &[f64],
    batch: usize,
    in_features: usize,
    out_features: usize,
    w: &[f64],
) -> Vec<f64> {
    assert_eq!(x.len(), batch * in_features);
    assert_eq!(w.len(), out_features * in_features);
    let mut y = vec![0.0; batch * out_features];
    for n in 0..batch {
        for o in 0..out_features {
            for i in 0..in_features {
                y[n * out_features + o] += x[n * in_features + i] * w[o * in_features + i];
            }
        }
    }
    y
}
