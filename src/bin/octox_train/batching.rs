struct TrainingBatch {
    tokens: Tensor<2, Int>,
    target_count: u64,
    row_target_counts: Vec<u64>,
}

fn next_train_batch<'a>(
    dataset: &'a octox::data::wiki::TokenizedDataset,
    sequence_length: usize,
    device: &Device,
    batch_size: usize,
    shuffle_seed: u64,
    epoch: &mut u64,
    batches: &mut octox::data::wiki::EpochBatchIterator<'a>,
) -> AppResult<TrainingBatch> {
    if let Some((tokens, target_count, row_target_counts)) = batches.next_with_target_counts() {
        return Ok(TrainingBatch {
            tokens,
            target_count,
            row_target_counts,
        });
    }
    *epoch = epoch
        .checked_add(1)
        .ok_or("training epoch counter overflowed")?;
    *batches =
        dataset.batches_for_epoch(sequence_length, batch_size, shuffle_seed, *epoch, device)?;
    let (tokens, target_count, row_target_counts) = batches
        .next_with_target_counts()
        .ok_or("training split produced no batches")?;
    Ok(TrainingBatch {
        tokens,
        target_count,
        row_target_counts,
    })
}
