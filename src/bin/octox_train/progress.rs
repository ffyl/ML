fn show_training_progress(
    step: usize,
    total_steps: usize,
    batches_per_epoch: usize,
    loss: f32,
    targets_per_second: f64,
    elapsed: f64,
    end_line: bool,
) {
    let stdout = std::io::stdout();
    if !stdout.is_terminal() {
        return;
    }
    let width = 24usize;
    let fraction = step as f64 / total_steps.max(1) as f64;
    let filled = (fraction * width as f64).round() as usize;
    let bar = format!(
        "{}{}",
        "█".repeat(filled.min(width)),
        "░".repeat(width - filled.min(width))
    );
    let average_step_seconds = elapsed / step.max(1) as f64;
    let remaining_seconds = average_step_seconds * total_steps.saturating_sub(step) as f64;
    let epoch = step.div_ceil(batches_per_epoch.max(1));
    let epoch_step = (step - 1) % batches_per_epoch.max(1) + 1;
    let line = format!(
        "\r\x1b[2K[{bar}] {:>3.0}% {step}/{total_steps} | эпоха {epoch} {epoch_step}/{} | loss {loss:.4} | {:.1} tok/s | прошло {} осталось {}",
        fraction * 100.0,
        batches_per_epoch,
        targets_per_second,
        format_duration(elapsed),
        format_duration(remaining_seconds),
    );
    let mut output = stdout.lock();
    let _ = output.write_all(line.as_bytes());
    if end_line {
        let _ = output.write_all(b"\n");
    }
    let _ = output.flush();
}

fn format_duration(seconds: f64) -> String {
    let total_seconds = seconds.max(0.0).round() as u64;
    let hours = total_seconds / 3600;
    let minutes = (total_seconds % 3600) / 60;
    let seconds = total_seconds % 60;
    if hours > 0 {
        format!("{hours}:{minutes:02}:{seconds:02}")
    } else {
        format!("{minutes}:{seconds:02}")
    }
}

fn read_float_values(tensor: Tensor<1>) -> AppResult<Vec<f32>> {
    Ok(tensor.try_into_data()?.try_to_vec::<f32>()?)
}

fn read_float_scalar(tensor: Tensor<1>) -> AppResult<f32> {
    read_float_values(tensor)?
        .first()
        .copied()
        .ok_or_else(|| "expected one scalar value".into())
}

fn read_int_scalar(tensor: Tensor<1, Int>) -> AppResult<i32> {
    Ok(tensor
        .try_into_data()?
        .try_to_vec::<i32>()?
        .first()
        .copied()
        .ok_or("expected one integer scalar value")?)
}

#[allow(dead_code)]
fn valid_target_count(tokens: Tensor<2, Int>) -> AppResult<u64> {
    let [batch, sequence_length] = tokens.dims();
    if sequence_length < 2 {
        return Err("token batch must contain at least two positions".into());
    }
    let count = tokens
        .slice([0..batch, 1..sequence_length])
        .not_equal_elem(PAD_ID as i32)
        .int()
        .sum();
    let count = read_int_scalar(count)?;
    u64::try_from(count).map_err(|error| error.into())
}

