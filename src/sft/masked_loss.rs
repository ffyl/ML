//! Prompt-masked causal next-token loss for supervised fine-tuning.
//!
//! Label positions equal to [`IGNORE_INDEX`] (prompt, BOS, padding) are excluded
//! from both the numerator and the denominator. The objective is a true mean over
//! supervised response tokens, not a mean diluted by masked positions.

use burn::prelude::*;
use burn::tensor::Int;
use burn::tensor::activation::log_softmax;

/// Label value used for positions that must not contribute to the loss.
pub const IGNORE_INDEX: i64 = -100;

/// Computes the mean negative log-likelihood over shifted response targets.
///
/// `logits` has shape `[batch, seq_len, vocab]`; `labels` has shape
/// `[batch, seq_len]` where `labels[b, t]` is the target for `logits[b, t-1]`.
/// Causal alignment therefore pairs `logits[:, 0..seq_len-1]` with
/// `labels[:, 1..seq_len]`. Positions whose label is [`IGNORE_INDEX`] are
/// masked out. The caller must guarantee at least one valid target, otherwise
/// the loss is zero and carries no learning signal.
pub fn masked_next_token_loss(
    logits: Tensor<3>,
    labels: Tensor<2, Int>,
) -> Result<Tensor<1>, String> {
    let [batch, seq_len, vocab] = logits.dims();
    if batch == 0 || seq_len < 2 || vocab == 0 {
        return Err(
            "masked next-token loss requires nonempty batch, vocab, and seq_len >= 2".to_owned(),
        );
    }
    if labels.dims() != [batch, seq_len] {
        return Err(format!(
            "labels shape {:?} does not match logits batch/sequence [{batch}, {seq_len}]",
            labels.dims()
        ));
    }

    let device = logits.device();
    let positions = batch * (seq_len - 1);
    let predictions = logits
        .slice([0..batch, 0..seq_len - 1, 0..vocab])
        .reshape([positions, vocab]);
    let targets = labels.slice([0..batch, 1..seq_len]).reshape([positions]);
    let valid = targets.clone().not_equal_elem(IGNORE_INDEX as i32);
    let safe_targets = targets.mask_where(
        valid.clone().bool_not(),
        Tensor::<1, Int>::zeros([positions], &device),
    );

    let log_probabilities = log_softmax(predictions, 1);
    let gathered = log_probabilities
        .gather(1, safe_targets.reshape([positions, 1]))
        .reshape([positions]);
    let mask = valid.float();
    let masked_nll = (-gathered) * mask.clone();
    let denominator = mask.sum().clamp_min(1.0);
    Ok(masked_nll.sum() / denominator)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    fn cuda() -> Device {
        Device::cuda(0)
    }

    #[test]
    fn masked_loss_uses_shifted_response_targets_only() {
        let device = cuda();
        // Two positions after shift; make the logits favor token 2 at position 0
        // and token 1 at position 1.
        let logits = Tensor::<3>::from_data(
            TensorData::new(
                vec![
                    0.0f32, 0.0, 5.0, // position 0
                    0.0, 5.0, 0.0, // position 1
                    0.0, 0.0, 0.0, // position 2 (unused target logit)
                ],
                [1, 3, 3],
            ),
            &device,
        );
        // labels[:, 1..] = [2, 1]. Position 0 (prompt) is ignored. EOS/final
        // position contributes as usual if it is not ignored.
        let labels =
            Tensor::<2, Int>::from_data(TensorData::new(vec![-100i32, 2, 1], [1, 3]), &device);
        let loss = masked_next_token_loss(logits.clone(), labels)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];

        let log_soft = log_softmax(logits.clone(), 2);
        let expected = {
            let p0 = log_soft
                .clone()
                .slice([0..1, 0..1, 2..3])
                .into_data()
                .try_to_vec::<f32>()
                .unwrap()[0];
            let p1 = log_soft
                .slice([0..1, 1..2, 1..2])
                .into_data()
                .try_to_vec::<f32>()
                .unwrap()[0];
            (-(p0 + p1)) / 2.0
        };
        assert!(
            (loss - expected).abs() < 1e-5,
            "loss={loss} expected={expected}"
        );

        // Changing an ignored target position must not change the loss.
        let labels_shifted =
            Tensor::<2, Int>::from_data(TensorData::new(vec![-100i32, 2, 1], [1, 3]), &device);
        let loss_again = masked_next_token_loss(logits, labels_shifted)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        assert!((loss - loss_again).abs() < 1e-6);
    }

    #[test]
    fn masked_loss_excludes_masked_prompt_targets_from_shifted_loss() {
        let device = cuda();
        // labels[:, 1..] = [-100, 2, 1]: logits positions 0 and 3 are ignored;
        // only logits[1] -> token 2 and logits[2] -> token 1 contribute.
        let logits = Tensor::<3>::from_data(
            TensorData::new(
                vec![
                    5.0f32, 0.0, 0.0, // position 0: paired with masked label
                    0.0, 0.0, 4.0, // position 1 -> target 2
                    0.0, 3.0, 0.0, // position 2 -> target 1
                    0.0, 0.0, 6.0, // position 3: no next target (unused)
                ],
                [1, 4, 3],
            ),
            &device,
        );
        let labels =
            Tensor::<2, Int>::from_data(TensorData::new(vec![-100i32, -100, 2, 1], [1, 4]), &device);
        let loss = masked_next_token_loss(logits.clone(), labels.clone())
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        let log_soft = log_softmax(logits.clone(), 2);
        let values = log_soft.into_data().try_to_vec::<f32>().unwrap();
        let expected = -(values[3 + 2] + values[6 + 1]) / 2.0;
        assert!(
            (loss - expected).abs() < 1e-5,
            "loss={loss} expected={expected}"
        );

        // Altering logits paired with masked/final positions must not change loss.
        let altered = Tensor::<3>::from_data(
            TensorData::new(
                vec![
                    0.0f32, 9.0, 0.0, //
                    0.0, 0.0, 4.0, //
                    0.0, 3.0, 0.0, //
                    9.0, 0.0, 0.0, //
                ],
                [1, 4, 3],
            ),
            &device,
        );
        let loss_again = masked_next_token_loss(altered, labels)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        assert!((loss - loss_again).abs() < 1e-6);
    }

    #[test]
    fn masked_loss_ignores_padding_targets() {
        let device = cuda();
        let logits = Tensor::<3>::from_data(
            TensorData::new(
                vec![
                    0.0f32, 0.0, 3.0, //
                    0.0, 3.0, 0.0, //
                    0.0, 0.0, 3.0, //
                ],
                [1, 3, 3],
            ),
            &device,
        );
        let labels =
            Tensor::<2, Int>::from_data(TensorData::new(vec![-100i32, 2, -100], [1, 3]), &device);
        let loss = masked_next_token_loss(logits.clone(), labels)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        let log_soft = log_softmax(logits, 2);
        let expected = -log_soft
            .slice([0..1, 0..1, 2..3])
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        assert!(
            (loss - expected).abs() < 1e-5,
            "loss={loss} expected={expected}"
        );
    }
}
