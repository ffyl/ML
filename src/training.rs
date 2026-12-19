#[derive(Debug, Default)]
pub struct TokenWeightedLoss {
    weighted_loss_sum: f64,
    target_count: u64,
}

impl TokenWeightedLoss {
    pub fn add_batch_mean(
        &mut self,
        mean_loss: f64,
        target_count: u64,
    ) -> Result<(), &'static str> {
        if !mean_loss.is_finite() {
            return Err("batch loss must be finite");
        }
        if target_count == 0 {
            return Err("batch must contain at least one valid target");
        }
        let weighted_loss = mean_loss * target_count as f64;
        if !weighted_loss.is_finite() {
            return Err("weighted batch loss is non-finite");
        }
        let target_count = self
            .target_count
            .checked_add(target_count)
            .ok_or("valid target count overflowed")?;
        let weighted_loss_sum = self.weighted_loss_sum + weighted_loss;
        if !weighted_loss_sum.is_finite() {
            return Err("weighted validation loss is non-finite");
        }
        self.weighted_loss_sum = weighted_loss_sum;
        self.target_count = target_count;
        Ok(())
    }

    pub fn mean(&self) -> Result<f64, &'static str> {
        if self.target_count == 0 {
            return Err("validation contains no valid targets");
        }
        let mean = self.weighted_loss_sum / self.target_count as f64;
        if !mean.is_finite() {
            return Err("mean validation loss is non-finite");
        }
        Ok(mean)
    }

    pub fn target_count(&self) -> u64 {
        self.target_count
    }
}

#[cfg(test)]
mod tests {
    use super::TokenWeightedLoss;

    #[test]
    fn validation_loss_is_weighted_by_non_pad_targets() {
        let mut loss = TokenWeightedLoss::default();
        loss.add_batch_mean(4.0, 1).unwrap();
        loss.add_batch_mean(0.5, 3).unwrap();

        assert_eq!(loss.target_count(), 4);
        assert_eq!(loss.mean().unwrap(), 1.375);
        assert_ne!(loss.mean().unwrap(), (4.0 + 0.5) / 2.0);
    }

    #[test]
    fn validation_loss_rejects_empty_or_non_finite_batches() {
        let mut loss = TokenWeightedLoss::default();
        assert!(loss.add_batch_mean(1.0, 0).is_err());
        assert!(loss.add_batch_mean(f64::NAN, 1).is_err());
        assert!(loss.mean().is_err());
    }
}
