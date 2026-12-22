fn csv_number(value: Option<f64>) -> String {
    value.map_or_else(String::new, |value| format!("{value:.8}"))
}

fn write_csv_row(writer: &mut impl Write, row: &MetricRow) -> AppResult<()> {
    let fields = [
        row.run_id.clone(),
        row.checkpoint_identity.clone(),
        row.checkpoint_persisted.to_string(),
        row.step.to_string(),
        row.epoch.to_string(),
        csv_number(row.train_loss),
        csv_number(row.validation_loss),
        csv_number(row.validation_perplexity),
        row.validation_targets
            .map_or_else(String::new, |v| v.to_string()),
        csv_number(row.validation_duration_seconds),
        csv_number(row.gradient_norm),
        csv_number(row.gradient_norm_before_clip),
        csv_number(row.gradient_norm_after_clip),
        csv_number(row.effective_learning_rate),
        csv_number(row.forward_seconds),
        csv_number(row.loss_seconds),
        csv_number(row.backward_seconds),
        csv_number(row.grad_norm_seconds),
        csv_number(row.optimizer_seconds),
        row.non_pad_targets_processed.to_string(),
        row.cumulative_non_pad_targets_processed.to_string(),
        csv_number(row.targets_per_second),
        csv_number(row.step_duration_seconds),
        format!("{:.8}", row.elapsed_seconds),
        row.cuda_process_memory_mib
            .map_or_else(String::new, |v| v.to_string()),
        row.cuda_device_memory_used_mib
            .map_or_else(String::new, |v| v.to_string()),
        row.cuda_device_memory_free_mib
            .map_or_else(String::new, |v| v.to_string()),
        row.cuda_memory_observation_error
            .as_deref()
            .unwrap_or_default()
            .replace(',', ";")
            .replace('\n', " ")
            .replace('\r', " "),
        row.status.to_owned(),
    ];
    writeln!(writer, "{}", fields.join(","))?;
    Ok(())
}

fn write_metric_row(
    csv: &mut impl Write,
    jsonl: &mut impl Write,
    row: &MetricRow,
) -> AppResult<()> {
    write_csv_row(csv, row)?;
    serde_json::to_writer(&mut *jsonl, row)?;
    writeln!(jsonl)?;
    csv.flush()?;
    jsonl.flush()?;
    Ok(())
}

