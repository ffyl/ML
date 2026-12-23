fn clip_global_gradient_norm<M: Module>(
    model: &M,
    gradients: &mut Gradients,
    max_norm: f32,
    allowed_missing_parameter_ids: &HashSet<u64>,
) -> AppResult<(f32, f32)> {
    let norm_before = gradient_norm(model, gradients, allowed_missing_parameter_ids)?;
    if norm_before > max_norm {
        let scale = max_norm / norm_before;
        model.visit(&mut GradientScaleVisitor { gradients, scale });
        Ok((norm_before, max_norm))
    } else {
        Ok((norm_before, norm_before))
    }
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
    optimizer
}

