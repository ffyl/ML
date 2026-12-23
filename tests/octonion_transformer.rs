use burn::backend::GradientCheckpointingStrategy;
use burn::module::{Module, ModuleVisitor, Param};
use burn::optim::{AdamConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::{Gradients, Int, TensorData};
use octox::layers::octonion_module::OctonionLinearModule;
use octox::models::transformer::{
    OctonionTransformer, OctonionTransformerConfig, OctonionTransformerError,
};

fn cuda_device(strategy: GradientCheckpointingStrategy) -> Device {
    let device = Device::cuda(0).autodiff();
    match strategy {
        GradientCheckpointingStrategy::Disabled => device,
        GradientCheckpointingStrategy::Balanced => device.gradient_checkpointing(),
    }
}

fn read_f32<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor
        .into_data()
        .try_to_vec::<f32>()
        .expect("FP32 CUDA tensor")
}

fn tensor_tokens(values: Vec<i64>, shape: [usize; 2], device: &Device) -> Tensor<2, Int> {
    Tensor::from_data(TensorData::new(values, shape), device)
}

#[derive(Default)]
struct ParameterSnapshot {
    tensors: Vec<Vec<f32>>,
}

impl ModuleVisitor for ParameterSnapshot {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        self.tensors.push(read_f32(param.val()));
    }
}

struct GradientPresenceVisitor<'a> {
    gradients: &'a Gradients,
    present: usize,
    missing: usize,
}

impl ModuleVisitor for GradientPresenceVisitor<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if param.val().grad(self.gradients).is_some() {
            self.present += 1;
        } else {
            self.missing += 1;
        }
    }
}

fn assert_module_gradient_presence<M: Module>(
    module: &M,
    gradients: &Gradients,
    expect_gradients: bool,
) {
    let mut visitor = GradientPresenceVisitor {
        gradients,
        present: 0,
        missing: 0,
    };
    module.visit(&mut visitor);
    assert!(
        visitor.present + visitor.missing > 0,
        "module had no parameters"
    );
    if expect_gradients {
        assert_eq!(
            visitor.missing, 0,
            "active expert parameter missed a gradient"
        );
    } else {
        assert_eq!(
            visitor.present, 0,
            "inactive expert unexpectedly received gradients"
        );
    }
}

fn snapshot<M: Module>(module: &M) -> Vec<Vec<f32>> {
    let mut visitor = ParameterSnapshot::default();
    module.visit(&mut visitor);
    visitor.tensors
}

struct NonZeroGradientVisitor<'a> {
    gradients: &'a Gradients,
    found_nonzero: bool,
}

impl ModuleVisitor for NonZeroGradientVisitor<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if let Some(gradient) = param.val().grad(self.gradients) {
            self.found_nonzero |= read_f32(gradient).iter().any(|value| value.abs() > 1e-12);
        }
    }
}

fn module_has_nonzero_gradient<M: Module>(module: &M, gradients: &Gradients) -> bool {
    let mut visitor = NonZeroGradientVisitor {
        gradients,
        found_nonzero: false,
    };
    module.visit(&mut visitor);
    visitor.found_nonzero
}

#[test]
fn transformer_configs_validate_all_projection_and_head_dimensions() {
    let debug = OctonionTransformerConfig::debug();
    debug.validate().expect("debug config");
    assert_eq!(debug.d_model / debug.n_heads, 16);
    assert_eq!(debug.d_ff, 4 * debug.d_model);

    let small = OctonionTransformerConfig::small();
    small.validate().expect("small config");
    assert_eq!(small.d_model / small.n_heads, 32);
    assert_eq!(small.d_ff, 4 * small.d_model);

    let mut invalid = debug;
    invalid.d_model = 66;
    assert!(matches!(
        invalid.validate(),
        Err(OctonionTransformerError::InvalidConfig(_))
    ));

    let mut invalid = small;
    invalid.n_heads = 7;
    assert!(matches!(
        invalid.validate(),
        Err(OctonionTransformerError::InvalidConfig(_))
    ));

    assert!(OctonionLinearModule::new(10, 64, &Device::cuda(0)).is_err());
}

#[test]
fn cuda_forward_shapes_are_finite_and_causally_masked() {
    let device = cuda_device(GradientCheckpointingStrategy::Disabled);
    device.seed(0x5eed);
    let config = OctonionTransformerConfig::debug();
    let model = OctonionTransformer::new(config, &device)
        .expect("build CUDA Transformer")
        .train();

    let tokens = tensor_tokens(
        (0..64).map(|i| (i % 1023 + 1) as i64).collect(),
        [2, 32],
        &device,
    );
    let logits = model.forward(tokens.clone()).expect("CUDA forward");
    assert_eq!(logits.dims(), [2, 32, 1024]);
    assert!(
        read_f32(logits.clone())
            .iter()
            .all(|value| value.is_finite())
    );

    let prefix = 12;
    let mut changed_values: Vec<i64> = (0..64).map(|i| (i % 1023 + 1) as i64).collect();
    for token in &mut changed_values[prefix..32] {
        *token = (*token + 37) % 1024;
    }
    let changed = tensor_tokens(changed_values, [2, 32], &device);
    let changed_logits = model.forward(changed).expect("second CUDA forward");
    let first = read_f32(logits);
    let second = read_f32(changed_logits);
    let prefix_len = prefix * 1024;
    let max_prefix_difference = first
        .iter()
        .zip(second.iter())
        .take(prefix_len)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_prefix_difference < 1e-5,
        "future tokens changed earlier logits: max diff={max_prefix_difference}"
    );
}

#[test]
fn cuda_small_configuration_forward_shape_is_supported() {
    let device = cuda_device(GradientCheckpointingStrategy::Disabled);
    device.seed(0x5eed_128);
    let model = OctonionTransformer::new(OctonionTransformerConfig::small(), &device)
        .expect("build CUDA Transformer")
        .train();
    let tokens = tensor_tokens(
        (0..8 * 128).map(|i| (i % 1024) as i64).collect(),
        [8, 128],
        &device,
    );
    let logits = model.forward(tokens).expect("small CUDA forward");
    assert_eq!(logits.dims(), [8, 128, 1024]);
    assert!(read_f32(logits).iter().all(|value| value.is_finite()));
}

#[test]
fn shifted_next_token_loss_ignores_padding_targets() {
    let device = Device::cuda(0);
    let mut config = OctonionTransformerConfig::debug();
    config.vocab_size = 4;
    let model = OctonionTransformer::new(config, &device).expect("build CUDA Transformer");
    let tokens = tensor_tokens(vec![1, 2, 0, 3], [1, 4], &device);
    let logits = Tensor::<3>::from_data(
        TensorData::new(
            vec![
                0.0, 0.0, 20.0, 0.0, // position 0 predicts token 2
                0.0, 0.0, 0.0, 0.0, // position 1 predicts PAD, excluded from loss
                0.0, 0.0, 0.0, 20.0, // position 2 predicts token 3
                0.0, 0.0, 0.0, 0.0,
            ],
            [1, 4, 4],
        ),
        &device,
    );
    let loss = model
        .next_token_loss(logits.clone(), tokens.clone())
        .expect("shifted loss");
    let loss_value = read_f32(loss)[0];
    assert!(
        loss_value < 1e-4,
        "expected correct shifted labels: {loss_value}"
    );

    let mut changed_logits = read_f32(logits);
    changed_logits[4..8].copy_from_slice(&[1000.0, -1000.0, 500.0, -500.0]);
    let changed_logits =
        Tensor::<3>::from_data(TensorData::new(changed_logits, [1, 4, 4]), &device);
    let changed_loss = model
        .next_token_loss(changed_logits, tokens.clone())
        .expect("padded target loss");
    assert!(
        (read_f32(changed_loss)[0] - loss_value).abs() < 1e-6,
        "changing logits at a padded target affected the loss"
    );

    let wrong_shift_logits = Tensor::<3>::from_data(
        TensorData::new(
            vec![
                0.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0.0,
            ],
            [1, 4, 4],
        ),
        &device,
    );
    let wrong_loss = model
        .next_token_loss(wrong_shift_logits, tokens)
        .expect("wrong-class shifted loss");
    assert!(read_f32(wrong_loss)[0] > loss_value + 1.0);
}

#[test]
fn cuda_gradients_and_optimizer_updates_cover_every_parameter_for_both_strategies() {
    for strategy in [
        GradientCheckpointingStrategy::Disabled,
        GradientCheckpointingStrategy::Balanced,
    ] {
        let device = cuda_device(strategy);
        device.seed(0x1234);
        let model = OctonionTransformer::new(OctonionTransformerConfig::small(), &device)
            .expect("build CUDA Transformer")
            .train();
        let tokens = tensor_tokens(
            (0..32).map(|i| (i * 37 % 1023 + 1) as i64).collect(),
            [2, 16],
            &device,
        );
        let logits = model.forward(tokens.clone()).expect("CUDA forward");
        let loss = model
            .next_token_loss(logits, tokens)
            .expect("next-token loss");
        let gradients = loss.backward();

        macro_rules! assert_gradient {
            ($param:expr) => {{
                let gradient = $param
                    .val()
                    .grad(&gradients)
                    .expect("expected trainable parameter gradient");
                let values = read_f32(gradient);
                assert!(values.iter().all(|value| value.is_finite()));
                assert!(values.iter().any(|value| value.abs() > 0.0));
            }};
        }

        assert_gradient!(model.token_embedding.weight);
        assert_gradient!(model.position_embedding.weight);
        assert_gradient!(model.final_norm.gamma);
        assert_gradient!(
            model
                .lm_head
                .as_ref()
                .expect("untied model has an LM head")
                .weight
        );
        for block in &model.blocks {
            assert_gradient!(block.attention_norm.gamma);
            assert_gradient!(
                block
                    .qkv_projection
                    .octonion
                    .as_ref()
                    .expect("Octonion matrix kernel")
                    .weights
            );
            assert_gradient!(
                block
                    .attention_output
                    .octonion
                    .as_ref()
                    .expect("Octonion matrix kernel")
                    .weights
            );
            assert_gradient!(block.ffn_norm.gamma);
            assert_gradient!(
                block
                    .ffn_expand
                    .octonion
                    .as_ref()
                    .expect("Octonion matrix kernel")
                    .weights
            );
            assert_gradient!(
                block
                    .ffn_contract
                    .octonion
                    .as_ref()
                    .expect("Octonion matrix kernel")
                    .weights
            );
        }

        let before = snapshot(&model);
        let mut optimizer = AdamConfig::new().init();
        let gradients = GradientsParams::from_grads(gradients, &model);
        let updated = optimizer.step(1e-3, model, gradients);
        let after = snapshot(&updated);
        assert_eq!(before.len(), after.len());
        for (index, (old, new)) in before.iter().zip(&after).enumerate() {
            assert_eq!(old.len(), new.len());
            assert!(
                old.iter().zip(new).any(|(old, new)| old != new),
                "parameter {index} did not update for {strategy:?}"
            );
        }
    }
}

#[test]
fn cuda_synthetic_next_token_task_overfits_with_both_checkpoint_strategies() {
    for strategy in [
        GradientCheckpointingStrategy::Disabled,
        GradientCheckpointingStrategy::Balanced,
    ] {
        let device = cuda_device(strategy);
        device.seed(0xa11ce);
        let model = OctonionTransformer::new(OctonionTransformerConfig::debug(), &device)
            .expect("build synthetic CUDA model")
            .train();
        let tokens = tensor_tokens(
            (0..64)
                .map(|i| (if i < 32 { i + 1 } else { 64 - i }) as i64)
                .collect(),
            [2, 32],
            &device,
        );
        let initial_logits = model.forward(tokens.clone()).expect("initial forward");
        let initial_loss = model
            .next_token_loss(initial_logits, tokens.clone())
            .expect("initial loss");
        let initial_value = read_f32(initial_loss.clone())[0];

        let mut optimizer = AdamConfig::new().init();
        let mut model = model;
        let mut final_value = initial_value;
        for _ in 0..30 {
            let logits = model.forward(tokens.clone()).expect("training forward");
            let loss = model
                .next_token_loss(logits, tokens.clone())
                .expect("training loss");
            let gradients = loss.backward();
            let gradients = GradientsParams::from_grads(gradients, &model);
            model = optimizer.step(3e-3, model, gradients);
            let logits = model
                .forward(tokens.clone())
                .expect("loss evaluation forward");
            final_value = read_f32(
                model
                    .next_token_loss(logits, tokens.clone())
                    .expect("loss evaluation"),
            )[0];
        }

        assert!(
            final_value < initial_value * 0.8,
            "{strategy:?}: synthetic loss did not fall enough: {initial_value} -> {final_value}"
        );
        println!(
            "{strategy:?}: synthetic next-token loss {initial_value:.6} -> {final_value:.6} in 30 updates"
        );
    }
}

#[test]
fn debug_and_small_config_parameter_counts_match_expected_layouts() {
    let device = Device::cuda(0);
    for (config, expected) in [
        (OctonionTransformerConfig::debug(), 139_456usize),
        (OctonionTransformerConfig::small(), 328_320usize),
    ] {
        let model = OctonionTransformer::new(config, &device).expect("build model");
        let actual: usize = snapshot(&model).iter().map(Vec::len).sum();
        assert_eq!(actual, expected);
    }
}

#[test]
fn cuda_sparse_moe_gradients_match_actual_expert_routing() {
    let device = cuda_device(GradientCheckpointingStrategy::Disabled);
    device.seed(0x4d4f_455f_4752);
    let mut config = OctonionTransformerConfig::debug();
    config.moe_enabled = true;
    config.moe_experts = 4;
    config.moe_start_layer = 0;
    let model = OctonionTransformer::new(config, &device)
        .expect("build sparse MoE Transformer")
        .train();
    // Two input tokens can activate at most two of the four experts, so the
    // test always exercises inactive-expert gradient handling regardless of
    // the randomly initialized router weights.
    let tokens = tensor_tokens(vec![17, 29], [1, 2], &device);
    let (logits, auxiliary_loss, activity) = model
        .forward_with_aux_loss_and_routing(tokens.clone())
        .expect("MoE forward with routing metadata");
    assert_eq!(activity.len(), 1);
    assert_eq!(activity[0].len(), 4);
    assert!(activity[0].iter().any(|active| *active));
    assert!(
        activity[0].iter().any(|active| !*active),
        "test batch should leave at least one expert inactive"
    );

    let loss = model
        .next_token_loss(logits, tokens)
        .expect("MoE next-token loss")
        + auxiliary_loss.mul_scalar(0.01);
    let gradients = loss.backward();
    let block = &model.blocks[0];
    assert_module_gradient_presence(
        block.moe_router.as_ref().expect("MoE router"),
        &gradients,
        true,
    );

    let mut expert_snapshots = Vec::with_capacity(4);
    for (expert_index, active) in activity[0].iter().copied().enumerate() {
        if expert_index == 0 {
            assert_module_gradient_presence(&block.ffn_expand, &gradients, active);
            assert_module_gradient_presence(&block.ffn_contract, &gradients, active);
            let mut values = snapshot(&block.ffn_expand);
            values.extend(snapshot(&block.ffn_contract));
            expert_snapshots.push(values);
        } else {
            let expert = &block.moe_extra_experts[expert_index - 1];
            assert_module_gradient_presence(expert, &gradients, active);
            expert_snapshots.push(snapshot(expert));
        }
    }

    let allowed_missing = model
        .inactive_moe_parameter_ids(&activity)
        .expect("derive inactive expert parameter allowlist");
    assert!(!allowed_missing.is_empty());

    let expert_has_nonzero_gradient: Vec<bool> = (0..4)
        .map(|expert_index| {
            if expert_index == 0 {
                module_has_nonzero_gradient(&block.ffn_expand, &gradients)
                    || module_has_nonzero_gradient(&block.ffn_contract, &gradients)
            } else {
                module_has_nonzero_gradient(&block.moe_extra_experts[expert_index - 1], &gradients)
            }
        })
        .collect();
    let gradients = GradientsParams::from_grads(gradients, &model);
    let mut optimizer = AdamConfig::new().init();
    let updated = optimizer.step(1e-3, model, gradients);
    for (expert_index, active) in activity[0].iter().copied().enumerate() {
        let block = &updated.blocks[0];
        let after = if expert_index == 0 {
            let mut values = snapshot(&block.ffn_expand);
            values.extend(snapshot(&block.ffn_contract));
            values
        } else {
            snapshot(&block.moe_extra_experts[expert_index - 1])
        };
        let before = &expert_snapshots[expert_index];
        assert_eq!(before.len(), after.len());
        let changed = before.iter().zip(&after).any(|(old, new)| old != new);
        if active && expert_has_nonzero_gradient[expert_index] {
            assert!(
                changed,
                "expert {expert_index} has non-zero gradients but did not update"
            );
        } else {
            assert!(
                !changed,
                "expert {expert_index} changed without a non-zero loss gradient"
            );
        }
    }
}
