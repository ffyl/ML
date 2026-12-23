use burn::prelude::*;

use octox::layers::octonion_linear::OctonionLinear;

fn main() {
    const BATCH: usize = 2;
    const IN_FEATURES: usize = 16;
    const OUT_FEATURES: usize = 16;

    let device = Device::cuda(0);

    // Детерминированные тестовые веса.
    let weights: Vec<f64> = (0..8 * 2 * 2)
        .map(|i| ((i as f64 * 0.17).sin()) * 0.1)
        .collect();

    // Детерминированный вход.
    let x: Vec<f64> = (0..BATCH * IN_FEATURES)
        .map(|i| ((i as f64 * 0.13).cos()) * 0.5)
        .collect();

    // CPU reference.
    let layer = OctonionLinear::new(IN_FEATURES, OUT_FEATURES, weights);

    let expected = layer.forward_reference(&x, BATCH);

    // Строим плотную матрицу только для проверки parity.
    let dense = layer.dense_weight();

    let x_f32: Vec<f32> = x.iter().map(|v| *v as f32).collect();
    let w_f32: Vec<f32> = dense.iter().map(|v| *v as f32).collect();

    // Загружаем данные на CUDA.
    let x_gpu = Tensor::<2>::from_data(TensorData::new(x_f32, [BATCH, IN_FEATURES]), &device);

    let w_gpu =
        Tensor::<2>::from_data(TensorData::new(w_f32, [OUT_FEATURES, IN_FEATURES]), &device);

    // GPU forward: Y = X * W^T.
    let y_gpu = x_gpu.matmul(w_gpu.transpose());

    // Считываем результат обратно.
    let actual = y_gpu
        .into_data()
        .try_to_vec::<f32>()
        .expect("Failed to read CUDA output");

    // Сравниваем с CPU reference.
    let mut max_error = 0.0f64;

    for (expected, actual) in expected.iter().zip(actual.iter()) {
        let error = (expected - *actual as f64).abs();
        max_error = max_error.max(error);
    }

    println!("OctoX CUDA parity test");
    println!("Batch:         {BATCH}");
    println!("Input:         {IN_FEATURES}");
    println!("Output:        {OUT_FEATURES}");
    println!("Max abs error: {max_error:.10e}");

    if max_error < 1e-4 {
        println!("RESULT: PASS");
    } else {
        panic!("RESULT: FAIL — CUDA and CPU outputs differ");
    }
}
