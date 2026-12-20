#!/usr/bin/env bash
set -euo pipefail

repo_root="$(dirname "$(dirname "${BASH_SOURCE[0]}")")"
cd "$repo_root"
sweep_status=0

for learning_rate in 0.0001 0.0003 0.001; do
  rate_label="${learning_rate//./p}"
  output_dir="target/octox_scale_lr_${rate_label}"
  printf 'Running LR %s into %s\n' "$learning_rate" "$output_dir"
  if CUDARC_CUDA_VERSION=13040 cargo run --release --locked --bin octox_train -- \
      --data-dir data/processed/wiki_en \
      --output-dir "$output_dir" \
      --stage "OctoX scale stability LR sweep" \
      --updates 100 \
      --validation-interval 50 \
      --validation-batches 16 \
      --seed 20261221 \
      --lr "$learning_rate" \
      --weight-decay 0.1; then
    printf 'LR %s completed\n' "$learning_rate"
  else
    command_status=$?
    sweep_status=1
    printf 'LR %s failed with status %s; continuing the sweep\n' \
      "$learning_rate" "$command_status" >&2
  fi
done

printf '\nRun summaries:\n'
find target -maxdepth 2 -path 'target/octox_scale_lr_*' -type f \
  \( -name summary.json -o -name failure.json \) -print | sort
exit "$sweep_status"
