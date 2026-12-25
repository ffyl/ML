fn gradient_norm_tensor<M: Module>(
    model: &M,
    gradients: &GradientsParams,
    allowed_missing_parameter_ids: &HashSet<u64>,
) -> AppResult<Tensor<1>> {
    let mut visitor = GradientNormVisitor {
        gradients,
        allowed_missing_parameter_ids,
        squared_norm: None,
        missing: 0,
    };
    model.visit(&mut visitor);
    if visitor.missing != 0 {
        return Err(format!(
            "{} trainable parameters outside inactive MoE experts did not receive gradients",
            visitor.missing
        )
        .into());
    }
    visitor
        .squared_norm
        .ok_or_else(|| "no trainable parameters received gradients".into())
        .map(|squared_norm| squared_norm.sqrt())
}

#[cfg(test)]
fn gradient_norm<M: Module>(
    model: &M,
    gradients: &GradientsParams,
    allowed_missing_parameter_ids: &HashSet<u64>,
) -> AppResult<f32> {
    Ok(read_float_scalar(gradient_norm_tensor(
        model,
        gradients,
        allowed_missing_parameter_ids,
    )?)?)
}

fn clip_global_gradient_norm<M: Module>(
    model: &M,
    gradients: &mut GradientsParams,
    max_norm: f32,
    allowed_missing_parameter_ids: &HashSet<u64>,
) -> AppResult<(Tensor<1>, Tensor<1>)> {
    if !max_norm.is_finite() || max_norm <= 0.0 {
        return Err("gradient clipping max_norm must be finite and positive".into());
    }
    let norm_before = gradient_norm_tensor(model, gradients, allowed_missing_parameter_ids)?;
    // Keep the clipping decision and scale on the GPU. This avoids forcing a
    // host readback before the gradients have been scaled.
    let scale = (Tensor::full([1], f64::from(max_norm), &norm_before.device())
        / norm_before.clone())
    .clamp(0.0, 1.0);
    model.visit(&mut GradientScaleVisitor {
        gradients,
        scale: scale.clone(),
    });
    let norm_after = norm_before.clone() * scale;
    Ok((norm_before, norm_after))
}

fn effective_learning_rate(
    peak_lr: f64,
    warmup_steps: usize,
    total_steps: usize,
    step: usize,
    min_lr_ratio: f64,
) -> f64 {
    if warmup_steps > 0 && step <= warmup_steps {
        return peak_lr * step as f64 / warmup_steps as f64;
    }
    let decay_steps = total_steps.saturating_sub(warmup_steps).max(1);
    let decay_step = step.saturating_sub(warmup_steps).min(decay_steps);
    let progress = decay_step as f64 / decay_steps as f64;
    let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
    peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)
}

fn default_min_lr_ratio() -> f64 {
    DEFAULT_MIN_LR_RATIO
}

fn default_beta_2() -> f32 {
    DEFAULT_BETA_2
}

fn build_optimizer(options: &Options) -> ModuleOptimizer {
    let decay = AdamWConfig::new()
        .with_beta_2(options.beta_2)
        .with_weight_decay(options.weight_decay as f32)
        .build();
    let mut optimizer = ModuleOptimizer::from(decay);
    if options.exclude_weight_decay {
        let no_decay = AdamWConfig::new()
            .with_beta_2(options.beta_2)
            .with_weight_decay(0.0)
            .build();
        optimizer = optimizer.with_group(
            ParamGroup::from_any_predicates(vec![
                "token_embedding",
                "position_embedding",
                "norm",
                "lm_head",
            ]),
            no_decay,
            None,
        );
    }
    if options.optimizer == "muon" {
        // Muon orthogonalizes rank-2 updates, so it is applied only to LowRank
        // matrix factors A and B; embeddings, norms, routers and lm_head stay on AdamW.
        let muon = MuonConfig::new()
            .with_weight_decay(Some(burn::optim::decay::WeightDecayConfig::new(
                options.weight_decay as f32,
            )))
            .with_adjust_lr_fn(AdjustLrFn::MatchRmsAdamW)
            .build();
        optimizer = optimizer.with_group(
            ParamGroup::from_any_predicates(vec![".lowrank.a", ".lowrank.b"]),
            muon,
            None,
        );
    }
    optimizer
}

