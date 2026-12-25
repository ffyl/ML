#[allow(dead_code)]
#[path = "octox_train.rs"]
mod trainer;

use std::{
    env, fs, io,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use burn::module::Module;
use burn::prelude::Device;
use crossterm::{
    cursor::{Hide, MoveTo, Show},
    event::{
        self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyEventKind, KeyModifiers,
        MouseButton, MouseEventKind,
    },
    execute,
    terminal::{
        Clear as TerminalClear, ClearType, EnterAlternateScreen, LeaveAlternateScreen,
        disable_raw_mode, enable_raw_mode,
    },
};
use octox::{
    data::wiki::{BOS_ID, EOS_ID, PAD_ID},
    models::{
        generation::{
            greedy_generate_with_adapter_and_options, load_adapter_for_checkpoint,
            load_inference_checkpoint,
        },
        stop_conditions::StopOptions,
    },
    sft::adapter::AdapterMetadata,
    sft::lora::{LoraConfig, TargetModule},
    sft::prompt::{PromptFormat, code_mode_enabled, format_inference_prompt},
    sft::trainer::resolve_sft_micro_batch_size,
};
use ratatui::{
    Frame, Terminal,
    backend::CrosstermBackend,
    layout::{Alignment, Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Clear, List, ListItem, ListState, Paragraph, Wrap},
};
use tokenizers::Tokenizer;

// Keep the terminal's own background (transparent in transparent terminals).
const BG_DARK: Color = Color::Reset;
const BG_PANEL: Color = Color::Reset;
const BG_SELECTED: Color = Color::Rgb(168, 28, 36);
const FG_WHITE: Color = Color::Rgb(242, 242, 245);
const FG_GRAY: Color = Color::Rgb(168, 168, 178);
const FG_MUTED: Color = Color::Rgb(110, 110, 122);
const ACCENT_RED: Color = Color::Rgb(224, 52, 60);
const ACCENT_RED_BRIGHT: Color = Color::Rgb(255, 92, 100);
const BORDER_GRAY: Color = Color::Rgb(78, 78, 90);

fn themed_block<'a>(title: impl Into<ratatui::text::Line<'a>>) -> Block<'a> {
    Block::default()
        .title(title)
        .borders(Borders::ALL)
        .border_style(Style::default().fg(BORDER_GRAY))
        .style(Style::default().bg(BG_PANEL).fg(FG_WHITE))
}

fn brand_header(subtitle: &str) -> Line<'static> {
    Line::from(vec![
        Span::styled(
            " OCTOX ",
            Style::default()
                .bg(ACCENT_RED)
                .fg(FG_WHITE)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" "),
        Span::styled(
            subtitle.to_owned(),
            Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
        ),
    ])
}

#[derive(Clone, Debug)]
struct ButtonHit {
    action: &'static str,
    area: Rect,
}

#[derive(Clone, Debug)]
struct ListHit {
    area: Rect,
    offset: usize,
    len: usize,
}

#[derive(Default, Clone, Debug)]
struct ScreenHits {
    buttons: Vec<ButtonHit>,
    list: Option<ListHit>,
}

impl ScreenHits {
    fn button_at(&self, column: u16, row: u16) -> Option<&'static str> {
        self.button_hit_at(column, row).map(|(_, action)| action)
    }

    fn button_hit_at(&self, column: u16, row: u16) -> Option<(usize, &'static str)> {
        self.buttons
            .iter()
            .enumerate()
            .find(|(_, hit)| point_in_rect(hit.area, column, row))
            .map(|(index, hit)| (index, hit.action))
    }

    fn row_at(&self, column: u16, row: u16) -> Option<(usize, usize)> {
        let list = self.list.as_ref()?;
        let inner = Rect::new(
            list.area.x.saturating_add(1),
            list.area.y.saturating_add(1),
            list.area.width.saturating_sub(2),
            list.area.height.saturating_sub(2),
        );
        if !point_in_rect(inner, column, row) {
            return None;
        }
        let visible_row = row.saturating_sub(inner.y) as usize;
        let index = list.offset.saturating_add(visible_row);
        (index < list.len).then_some((index, visible_row))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Focus {
    Content,
    Button(usize),
}

fn focus_index(focus: Focus) -> Option<usize> {
    match focus {
        Focus::Content => None,
        Focus::Button(index) => Some(index),
    }
}

fn focus_next(focus: Focus, button_count: usize, has_content: bool) -> Focus {
    if button_count == 0 {
        return Focus::Content;
    }
    match focus {
        Focus::Content => Focus::Button(0),
        Focus::Button(index) if index + 1 < button_count => Focus::Button(index + 1),
        Focus::Button(_) if has_content => Focus::Content,
        Focus::Button(_) => Focus::Button(0),
    }
}

fn focus_prev(focus: Focus, button_count: usize, has_content: bool) -> Focus {
    if button_count == 0 {
        return Focus::Content;
    }
    match focus {
        Focus::Content => Focus::Button(button_count - 1),
        Focus::Button(0) if has_content => Focus::Content,
        Focus::Button(0) => Focus::Button(button_count - 1),
        Focus::Button(index) => Focus::Button(index - 1),
    }
}

fn focus_step_button(focus: Focus, button_count: usize, delta: i32) -> Focus {
    match focus {
        Focus::Button(index) if button_count > 0 => {
            let count = button_count as i32;
            Focus::Button((index as i32 + delta).rem_euclid(count) as usize)
        }
        other => other,
    }
}

fn focus_block<'a>(title: impl Into<ratatui::text::Line<'a>>, focused: bool) -> Block<'a> {
    Block::default()
        .title(title)
        .borders(Borders::ALL)
        .border_style(Style::default().fg(if focused {
            ACCENT_RED_BRIGHT
        } else {
            BORDER_GRAY
        }))
        .style(Style::default().bg(BG_PANEL).fg(FG_WHITE))
}

fn point_in_rect(area: Rect, column: u16, row: u16) -> bool {
    column >= area.x
        && column < area.x.saturating_add(area.width)
        && row >= area.y
        && row < area.y.saturating_add(area.height)
}

fn list_highlight_style() -> Style {
    Style::default()
        .bg(BG_SELECTED)
        .fg(FG_WHITE)
        .add_modifier(Modifier::BOLD)
}

fn render_button_bar(
    frame: &mut Frame,
    area: Rect,
    buttons: &[(&'static str, &'static str)],
    focused: Option<usize>,
) -> Vec<ButtonHit> {
    if buttons.is_empty() || area.height == 0 || area.width == 0 {
        return Vec::new();
    }
    let chunks = Layout::default()
        .direction(Direction::Horizontal)
        .constraints(vec![Constraint::Fill(1); buttons.len()])
        .spacing(1)
        .split(area);
    let mut hits = Vec::new();
    for (index, ((action, label), chunk)) in buttons.iter().zip(chunks.iter().copied()).enumerate()
    {
        let is_focused = focused == Some(index);
        let block = Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(if is_focused {
                ACCENT_RED_BRIGHT
            } else {
                BORDER_GRAY
            }))
            .style(Style::default().bg(BG_PANEL).fg(FG_WHITE));
        let text = Paragraph::new(Line::from(Span::styled(
            label.to_string(),
            Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
        )))
        .alignment(Alignment::Center)
        .block(block)
        .style(Style::default().bg(BG_PANEL).fg(FG_WHITE));
        frame.render_widget(text, chunk);
        hits.push(ButtonHit {
            action,
            area: chunk,
        });
    }
    hits
}

fn mouse_left_click(event: &Event) -> Option<(u16, u16)> {
    match event {
        Event::Mouse(mouse) if mouse.kind == MouseEventKind::Down(MouseButton::Left) => {
            Some((mouse.column, mouse.row))
        }
        _ => None,
    }
}

fn mouse_wheel_delta(event: &Event) -> Option<i8> {
    match event {
        Event::Mouse(mouse) if mouse.kind == MouseEventKind::ScrollUp => Some(-1),
        Event::Mouse(mouse) if mouse.kind == MouseEventKind::ScrollDown => Some(1),
        _ => None,
    }
}

fn list_state_offset(state: &ListState) -> usize {
    state.offset()
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(default)]
struct Settings {
    data: String,
    output: String,
    batch: usize,
    epochs: usize,
    lr: f64,
    warmup: usize,
    val_interval: usize,
    val_batches: usize,
    seed: u64,
    tied: bool,
    checkpoint: bool,
    #[serde(default)]
    lowrank_cpu_offload: bool,
    #[serde(default = "default_offload_vram_budget_mib")]
    offload_vram_budget_mib: usize,
    #[serde(default = "default_true")]
    offload_gpu_ckpt: bool,
    moe: bool,
    moe_experts: usize,
    moe_start_layer: usize,
    #[serde(default = "default_d_model")]
    d_model: usize,
    #[serde(default = "default_n_heads")]
    n_heads: usize,
    #[serde(default = "default_d_ff")]
    d_ff: usize,
    #[serde(default = "default_n_layers")]
    n_layers: usize,
    #[serde(default = "default_lowrank_rank")]
    lowrank_rank: usize,
    #[serde(default = "default_optimizer")]
    optimizer: String,
    #[serde(default = "default_min_lr_ratio")]
    min_lr_ratio: f64,
    #[serde(default = "default_grad_clip")]
    grad_clip: f32,
    #[serde(default = "default_beta_2")]
    beta_2: f32,
    #[serde(default = "default_weight_decay")]
    weight_decay: f64,
    #[serde(default = "default_true")]
    weight_decay_exclusions: bool,
    #[serde(default = "default_stage")]
    stage: String,
}
fn default_offload_vram_budget_mib() -> usize {
    64
}
fn default_true() -> bool {
    true
}
fn default_d_model() -> usize {
    trainer::D_MODEL
}
fn default_n_heads() -> usize {
    trainer::HEADS
}
fn default_d_ff() -> usize {
    trainer::D_FF
}
fn default_n_layers() -> usize {
    trainer::LAYERS
}
fn default_lowrank_rank() -> usize {
    64
}
fn default_optimizer() -> String {
    "adamw".to_owned()
}
fn default_min_lr_ratio() -> f64 {
    0.1
}
fn default_grad_clip() -> f32 {
    1.0
}
fn default_beta_2() -> f32 {
    0.95
}
fn default_weight_decay() -> f64 {
    0.1
}
fn default_stage() -> String {
    "OctoX Stage 8B controlled language-model training".to_owned()
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            data: "data/processed/wiki_en".into(),
            output: "target/octox_run".into(),
            batch: 16,
            epochs: 1,
            lr: 0.001,
            warmup: 500,
            val_interval: 1000,
            val_batches: 32,
            seed: 12345,
            tied: true,
            checkpoint: true,
            lowrank_cpu_offload: false,
            offload_vram_budget_mib: default_offload_vram_budget_mib(),
            offload_gpu_ckpt: true,
            moe: false,
            moe_experts: 4,
            moe_start_layer: 2,
            d_model: default_d_model(),
            n_heads: default_n_heads(),
            d_ff: default_d_ff(),
            n_layers: default_n_layers(),
            lowrank_rank: default_lowrank_rank(),
            optimizer: default_optimizer(),
            min_lr_ratio: default_min_lr_ratio(),
            grad_clip: default_grad_clip(),
            beta_2: default_beta_2(),
            weight_decay: default_weight_decay(),
            weight_decay_exclusions: true,
            stage: default_stage(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
struct SftSettings {
    base_checkpoint: String,
    tokenizer: String,
    data: String,
    validation_data: String,
    validation_interval: usize,
    validation_batches: usize,
    output: String,
    resume: String,
    max_steps: usize,
    epochs: usize,
    early_stop_patience: usize,
    batch_size: usize,
    micro_batch_size: usize,
    gradient_checkpointing: bool,
    max_seq_len: usize,
    learning_rate: f64,
    weight_decay: f32,
    beta_2: f32,
    grad_clip: f32,
    seed: u64,
    save_every: usize,
    log_every: usize,
    lora_rank: usize,
    lora_alpha: f32,
    lora_dropout: f64,
    lora_targets: String,
    lora_layers: String,
    moe_aux_loss: f32,
    dpo_data: String,
    dpo_output: String,
    dpo_init_adapter: String,
    dpo_resume: String,
    dpo_max_steps: usize,
    dpo_batch_size: usize,
    dpo_max_seq_len: usize,
    dpo_learning_rate: f64,
    dpo_beta: f32,
    dpo_save_every: usize,
    dpo_log_every: usize,
    dpo_epochs: usize,
    dpo_early_stop_patience: usize,
    dpo_validation_data: String,
    dpo_validation_interval: usize,
    dpo_validation_batches: usize,
}

impl Default for SftSettings {
    fn default() -> Self {
        Self {
            base_checkpoint: "target/octox_run".into(),
            tokenizer: "data/processed/wiki_en/tokenizer.json".into(),
            data: "data/sft_train.jsonl".into(),
            validation_data: String::new(),
            validation_interval: octox::sft::trainer::SFT_DEFAULT_VALIDATION_INTERVAL,
            validation_batches: 0,
            output: "target/octox_sft".into(),
            resume: String::new(),
            max_steps: 100,
            epochs: 0,
            early_stop_patience: 0,
            batch_size: 4,
            micro_batch_size: 0,
            gradient_checkpointing: false,
            max_seq_len: 0,
            learning_rate: 0.0002,
            weight_decay: 0.0,
            beta_2: 0.999,
            grad_clip: 1.0,
            seed: 42,
            save_every: 100,
            log_every: 10,
            lora_rank: 8,
            lora_alpha: 16.0,
            lora_dropout: 0.05,
            lora_targets: "all".into(),
            lora_layers: "all".into(),
            moe_aux_loss: 0.0,
            dpo_data: "data/dpo_preferences.jsonl".into(),
            dpo_output: "target/octox_sft_dpo".into(),
            dpo_init_adapter: String::new(),
            dpo_resume: String::new(),
            dpo_max_steps: 100,
            dpo_batch_size: 4,
            dpo_max_seq_len: 0,
            dpo_learning_rate: 0.00005,
            dpo_beta: 0.1,
            dpo_save_every: 50,
            dpo_log_every: 1,
            dpo_epochs: 0,
            dpo_early_stop_patience: 0,
            dpo_validation_data: String::new(),
            dpo_validation_interval: octox::sft::dpo::DPO_DEFAULT_VALIDATION_INTERVAL,
            dpo_validation_batches: 0,
        }
    }
}

struct DataInfo {
    tokens: u64,
    validation: u64,
    windows: u64,
    docs: u64,
    vocab: u64,
    seq: u64,
    train_sha256: String,
}
fn field(v: &serde_json::Value, path: &[&str]) -> u64 {
    path.iter()
        .try_fold(v, |x, k| x.get(*k))
        .and_then(|x| x.as_u64())
        .unwrap_or(0)
}
fn data_info(path: &str) -> Result<DataInfo, String> {
    let p = Path::new(path).join("manifest.json");
    let raw = fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    let v: serde_json::Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
    let d = DataInfo {
        tokens: field(&v, &["train", "content_token_count"]),
        validation: field(&v, &["validation", "content_token_count"]),
        windows: field(&v, &["train", "window_count"]),
        docs: field(&v, &["train", "document_count"]),
        vocab: field(&v, &["vocabulary_size"]),
        seq: field(&v, &["windowing", "sequence_length"]),
        train_sha256: v
            .get("train")
            .and_then(|x| x.get("artifact_sha256"))
            .and_then(|x| x.as_str())
            .unwrap_or_default()
            .to_owned(),
    };
    if d.tokens == 0 || d.windows == 0 {
        return Err("manifest has no training tokens/windows".into());
    }
    Ok(d)
}
fn settings_lowrank_parameter_count(input: u64, output: u64, rank: u64) -> u64 {
    rank * (input + output)
}

fn model_parameter_count(data: &DataInfo, tied_embeddings: bool, settings: &Settings) -> u64 {
    let d_model = settings.d_model as u64;
    let d_ff = settings.d_ff as u64;
    let layers = settings.n_layers as u64;
    let rank = settings.lowrank_rank as u64;
    let vocab = data.vocab;
    let sequence = data.seq;

    let matrix_linear =
        |input: u64, output: u64| settings_lowrank_parameter_count(input, output, rank);
    let qkv = matrix_linear(d_model, 3 * d_model);
    let attention_output = matrix_linear(d_model, d_model);
    let ffn_expand = matrix_linear(d_model, d_ff);
    let ffn_contract = matrix_linear(d_ff, d_model);
    let block_norms = 2 * d_model;
    let block_parameters = qkv + attention_output + ffn_expand + ffn_contract + block_norms;

    let token_embeddings = vocab * d_model;
    let position_embeddings = sequence * d_model;
    let lm_head = if tied_embeddings { 0 } else { vocab * d_model };
    let final_norm = d_model;

    let dense_total =
        token_embeddings + position_embeddings + lm_head + layers * block_parameters + final_norm;
    if settings.moe {
        let moe_layers = settings.n_layers.saturating_sub(settings.moe_start_layer) as u64;
        let extra_experts = settings.moe_experts.saturating_sub(1) as u64;
        let router = d_model * settings.moe_experts as u64 + settings.moe_experts as u64;
        dense_total + moe_layers * (extra_experts * (ffn_expand + ffn_contract) + router)
    } else {
        dense_total
    }
}

fn model_active_parameter_count(
    data: &DataInfo,
    tied_embeddings: bool,
    settings: &Settings,
) -> u64 {
    let dense_settings = Settings {
        moe: false,
        ..settings.clone()
    };
    let base = model_parameter_count(data, tied_embeddings, &dense_settings);
    if !settings.moe {
        return base;
    }
    let router_per_layer =
        settings.d_model as u64 * settings.moe_experts as u64 + settings.moe_experts as u64;
    base + settings.n_layers.saturating_sub(settings.moe_start_layer) as u64 * router_per_layer
}

/// Parameters updated by Muon: every LowRank factor pair A/B (attention and
/// FFN projections in all layers, plus extra MoE experts). Everything else
/// (embeddings, norms, routers, lm_head) stays on AdamW.
fn model_muon_parameter_count(settings: &Settings) -> u64 {
    let d_model = settings.d_model as u64;
    let d_ff = settings.d_ff as u64;
    let rank = settings.lowrank_rank as u64;
    let matrix_linear =
        |input: u64, output: u64| settings_lowrank_parameter_count(input, output, rank);
    let block = matrix_linear(d_model, 3 * d_model)
        + matrix_linear(d_model, d_model)
        + matrix_linear(d_model, d_ff)
        + matrix_linear(d_ff, d_model);
    let layers = settings.n_layers as u64;
    let mut total = layers * block;
    if settings.moe {
        let moe_layers = settings.n_layers.saturating_sub(settings.moe_start_layer) as u64;
        let extra_experts = settings.moe_experts.saturating_sub(1) as u64;
        total += moe_layers * extra_experts * (matrix_linear(d_model, d_ff) + matrix_linear(d_ff, d_model));
    }
    total
}

fn model_adamw_parameter_count(data: &DataInfo, tied_embeddings: bool, settings: &Settings) -> u64 {
    model_parameter_count(data, tied_embeddings, settings)
        .saturating_sub(model_muon_parameter_count(settings))
}

fn matching_training_speed(data: &DataInfo, settings: &Settings) -> Option<f64> {
    let mut roots = vec![Path::new("target").to_path_buf()];
    if let Some(parent) = Path::new(&settings.output).parent() {
        roots.push(if parent.as_os_str().is_empty() {
            Path::new(".").to_path_buf()
        } else {
            parent.to_path_buf()
        });
    }
    roots.sort();
    roots.dedup();

    let mut candidates = Vec::new();
    for root in roots {
        let Ok(entries) = fs::read_dir(root) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let config_path = path.join("run.json");
            let Ok(config_text) = fs::read_to_string(config_path) else {
                continue;
            };
            let Ok(config) = serde_json::from_str::<serde_json::Value>(&config_text) else {
                continue;
            };

            let matches = config.get("train_artifact_sha256").and_then(|v| v.as_str())
                == Some(data.train_sha256.as_str())
                && config.get("batch_size").and_then(|v| v.as_u64()) == Some(settings.batch as u64)
                && config.get("sequence_length").and_then(|v| v.as_u64()) == Some(data.seq)
                && config.get("d_model").and_then(|v| v.as_u64()) == Some(settings.d_model as u64)
                && config.get("d_ff").and_then(|v| v.as_u64()) == Some(settings.d_ff as u64)
                && config.get("layers").and_then(|v| v.as_u64()) == Some(settings.n_layers as u64)
                && config.get("heads").and_then(|v| v.as_u64()) == Some(settings.n_heads as u64)
                && config
                    .get("lowrank_rank")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(64)
                    == settings.lowrank_rank as u64
                && config.get("tie_weights").and_then(|v| v.as_bool()) == Some(settings.tied)
                && config
                    .get("gradient_checkpointing")
                    .and_then(|v| v.as_bool())
                    == Some(settings.checkpoint)
                && config
                    .get("matrix_kernel")
                    .and_then(|v| v.as_str())
                    .map(|kernel| kernel == "lowrank")
                    .unwrap_or(true)
                && config
                    .get("lowrank_cpu_offload")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
                    == settings.lowrank_cpu_offload
                && config
                    .get("moe_enabled")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
                    == settings.moe
                && config
                    .get("moe_experts")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(4)
                    == settings.moe_experts as u64
                && config
                    .get("moe_start_layer")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0)
                    == if settings.moe {
                        settings.moe_start_layer as u64
                    } else {
                        0
                    };
            if !matches {
                continue;
            }

            let modified = fs::metadata(&path).and_then(|m| m.modified()).ok();
            candidates.push((modified, path));
        }
    }
    candidates.sort_by_key(|(modified, _)| *modified);
    for (_, path) in candidates.into_iter().rev() {
        let metrics_path = path.join("metrics.jsonl");
        let Ok(content) = fs::read_to_string(metrics_path) else {
            continue;
        };
        for line in content.lines().rev() {
            let Ok(row) = serde_json::from_str::<serde_json::Value>(line) else {
                continue;
            };
            if let Some(rate) = row
                .get("targets_per_second")
                .and_then(|v| v.as_f64())
                .filter(|v| v.is_finite() && *v > 0.0)
            {
                return Some(rate);
            }
        }
        let summary_path = path.join("summary.json");
        if let Ok(summary) = fs::read_to_string(summary_path) {
            if let Ok(value) = serde_json::from_str::<serde_json::Value>(&summary) {
                if let Some(rate) = value
                    .get("average_training_targets_per_second")
                    .and_then(|v| v.as_f64())
                    .filter(|v| v.is_finite() && *v > 0.0)
                {
                    return Some(rate);
                }
            }
        }
    }
    None
}

fn format_duration(seconds: f64) -> String {
    if !seconds.is_finite() || seconds < 0.0 {
        return "unavailable".into();
    }
    let total = seconds.round() as u64;
    let hours = total / 3600;
    let minutes = (total % 3600) / 60;
    let secs = total % 60;
    if hours > 0 {
        format!("{hours}h {minutes:02}m")
    } else if minutes > 0 {
        format!("{minutes}m {secs:02}s")
    } else {
        format!("{secs}s")
    }
}

fn fmt(n: u64) -> String {
    let raw = n.to_string();
    let mut out = String::new();
    for (i, ch) in raw.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}
fn save(settings: &Settings) {
    let _ = fs::create_dir_all("target");
    if let Ok(bytes) = serde_json::to_vec_pretty(settings) {
        let _ = fs::write("target/octox_tui.json", bytes);
    }
}
fn is_toggle_setting(index: usize) -> bool {
    matches!(index, 9 | 10 | 11 | 12 | 16 | 27)
}
fn toggle(settings: &mut Settings, selected: usize) {
    match selected {
        9 => settings.lowrank_cpu_offload = !settings.lowrank_cpu_offload,
        10 => settings.tied = !settings.tied,
        11 => settings.checkpoint = !settings.checkpoint,
        12 => settings.moe = !settings.moe,
        16 => settings.offload_gpu_ckpt = !settings.offload_gpu_ckpt,
        27 => settings.weight_decay_exclusions = !settings.weight_decay_exclusions,
        _ => {}
    }
}
fn validate_settings(s: &Settings) -> Result<(), String> {
    if s.data.trim().is_empty() {
        return Err("Dataset directory cannot be empty.".into());
    }
    if s.output.trim().is_empty() {
        return Err("Output directory cannot be empty.".into());
    }
    if s.stage.trim().is_empty() {
        return Err("Stage label cannot be empty.".into());
    }
    if !(1..=64).contains(&s.batch) {
        return Err(format!("Batch size must be in 1..=64, got {}.", s.batch));
    }
    if !(1..=100).contains(&s.epochs) {
        return Err(format!("Epochs must be in 1..=100, got {}.", s.epochs));
    }
    if !s.lr.is_finite() || s.lr <= 0.0 {
        return Err("Learning rate must be finite and positive.".into());
    }
    if !s.min_lr_ratio.is_finite() || !(0.0..=1.0).contains(&s.min_lr_ratio) {
        return Err("Min LR ratio must be finite and in 0..=1.".into());
    }
    if !s.grad_clip.is_finite() || s.grad_clip <= 0.0 {
        return Err("Gradient clip must be finite and positive.".into());
    }
    if !s.beta_2.is_finite() || !(0.0..1.0).contains(&s.beta_2) {
        return Err("AdamW beta2 must be finite and in 0..1.".into());
    }
    if !s.weight_decay.is_finite() || s.weight_decay < 0.0 {
        return Err("Weight decay must be finite and nonnegative.".into());
    }
    if s.val_interval == 0 {
        return Err("Validation interval must be positive.".into());
    }
    if s.d_model == 0 || s.n_heads == 0 || s.d_ff == 0 || s.n_layers == 0 {
        return Err("Model d_model, attention heads, d_ff and layers must be positive.".into());
    }
    if s.d_model % 8 != 0 {
        return Err(format!(
            "Conflict: d_model must be a multiple of 8, got {}.",
            s.d_model
        ));
    }
    if s.d_model % s.n_heads != 0 {
        return Err(format!(
            "Conflict: d_model ({}) must be divisible by attention heads ({}).",
            s.d_model, s.n_heads
        ));
    }
    let expected_d_ff = s
        .d_model
        .checked_mul(4)
        .ok_or_else(|| "d_model is too large to compute d_ff = 4 * d_model.".to_owned())?;
    if s.d_ff != expected_d_ff {
        return Err(format!(
            "Conflict: FFN d_ff must equal 4 * d_model ({expected_d_ff}); currently {}. Edit d_model to auto-sync d_ff or set d_ff to {expected_d_ff}.",
            s.d_ff
        ));
    }
    let max_rank = s.d_model.min(s.d_ff);
    if s.lowrank_rank == 0 || s.lowrank_rank > max_rank {
        return Err(format!(
            "Conflict: LowRank rank must be in 1..={max_rank}, got {}.",
            s.lowrank_rank
        ));
    }
    if !(2..=16).contains(&s.moe_experts) {
        return Err(format!(
            "MoE experts must be in 2..=16, got {}.",
            s.moe_experts
        ));
    }
    if s.moe && s.moe_start_layer >= s.n_layers {
        return Err(format!(
            "Conflict: MoE first layer ({}) must be less than Transformer layers ({}). Lower the first MoE layer or disable Sparse MoE.",
            s.moe_start_layer, s.n_layers
        ));
    }
    let optimizer = s.optimizer.to_ascii_lowercase();
    if optimizer != "adamw" && optimizer != "muon" {
        return Err(format!(
            "Optimizer must be adamw or muon, got '{}'.",
            s.optimizer
        ));
    }
    if s.lowrank_cpu_offload && optimizer == "muon" {
        return Err(
            "Conflict: LowRank CPU offload supports only AdamW (CpuAdamW). Set optimizer to adamw or turn LowRank CPU offload OFF."
                .into(),
        );
    }
    Ok(())
}
fn parse_usize_setting(input: &str, name: &str) -> Result<usize, String> {
    input
        .parse::<usize>()
        .map_err(|_| format!("{name} must be a non-negative integer, got '{input}'."))
}
fn parse_f64_setting(input: &str, name: &str) -> Result<f64, String> {
    input
        .parse::<f64>()
        .map_err(|_| format!("{name} must be a decimal number, got '{input}'."))
}
fn parse_f32_setting(input: &str, name: &str) -> Result<f32, String> {
    input
        .parse::<f32>()
        .map_err(|_| format!("{name} must be a decimal number, got '{input}'."))
}
fn apply_setting_value(settings: &mut Settings, index: usize, trimmed: &str) -> Result<(), String> {
    let mut candidate = settings.clone();
    match index {
        0 => {
            if trimmed.is_empty() {
                return Err("Dataset directory cannot be empty.".into());
            }
            candidate.data = trimmed.to_owned();
        }
        1 => {
            if trimmed.is_empty() {
                return Err("Output directory cannot be empty.".into());
            }
            candidate.output = trimmed.to_owned();
        }
        2 => candidate.batch = parse_usize_setting(trimmed, "Batch size")?,
        3 => candidate.epochs = parse_usize_setting(trimmed, "Epochs")?,
        4 => candidate.lr = parse_f64_setting(trimmed, "Learning rate")?,
        5 => candidate.warmup = parse_usize_setting(trimmed, "Warmup steps")?,
        6 => {
            candidate.val_interval = parse_usize_setting(trimmed, "Validation interval")?;
        }
        7 => {
            candidate.val_batches = parse_usize_setting(trimmed, "Validation batches")?;
        }
        8 => candidate.seed = parse_usize_setting(trimmed, "Random seed")? as u64,
        13 => {
            candidate.moe_experts = parse_usize_setting(trimmed, "MoE experts")?;
        }
        14 => {
            candidate.moe_start_layer = parse_usize_setting(trimmed, "First MoE layer")?;
        }
        15 => {
            if trimmed.eq_ignore_ascii_case("auto") {
                candidate.offload_vram_budget_mib = 0;
            } else {
                candidate.offload_vram_budget_mib =
                    parse_usize_setting(trimmed, "Offload VRAM cache")?;
            }
        }
        17 => {
            let next_d_model = parse_usize_setting(trimmed, "Model d_model")?;
            if candidate.d_ff == settings.d_model.saturating_mul(4) {
                candidate.d_ff = next_d_model.saturating_mul(4);
            }
            candidate.d_model = next_d_model;
        }
        18 => {
            candidate.n_heads = parse_usize_setting(trimmed, "Attention heads")?;
        }
        19 => {
            candidate.d_ff = parse_usize_setting(trimmed, "FFN d_ff")?;
        }
        20 => {
            candidate.n_layers = parse_usize_setting(trimmed, "Transformer layers")?;
        }
        21 => {
            candidate.lowrank_rank = parse_usize_setting(trimmed, "LowRank rank")?;
        }
        22 => {
            let optimizer = trimmed.to_ascii_lowercase();
            if optimizer != "adamw" && optimizer != "muon" {
                return Err(format!("Optimizer must be adamw or muon, got '{trimmed}'."));
            }
            candidate.optimizer = optimizer;
        }
        23 => {
            candidate.min_lr_ratio = parse_f64_setting(trimmed, "Min LR ratio")?;
        }
        24 => {
            candidate.grad_clip = parse_f32_setting(trimmed, "Gradient clip")?;
        }
        25 => {
            candidate.beta_2 = parse_f32_setting(trimmed, "AdamW beta2")?;
        }
        26 => {
            candidate.weight_decay = parse_f64_setting(trimmed, "Weight decay")?;
        }
        28 => {
            if trimmed.is_empty() {
                return Err("Stage label cannot be empty.".into());
            }
            candidate.stage = trimmed.to_owned();
        }
        _ if is_toggle_setting(index) => {
            return Err("This setting is a toggle; press Enter or Space instead.".into());
        }
        _ => return Err("This setting is not editable.".into()),
    }
    validate_settings(&candidate)?;
    *settings = candidate;
    Ok(())
}
fn toggle_setting(settings: &mut Settings, index: usize) -> Result<(), String> {
    if !is_toggle_setting(index) {
        return Err("This setting is not a toggle.".into());
    }
    let mut candidate = settings.clone();
    toggle(&mut candidate, index);
    validate_settings(&candidate)?;
    *settings = candidate;
    Ok(())
}
fn setting_rows(s: &Settings) -> Vec<(&'static str, String)> {
    vec![
        ("Dataset directory", s.data.clone()),
        ("Output directory", s.output.clone()),
        ("Batch size", s.batch.to_string()),
        ("Epochs", s.epochs.to_string()),
        ("Learning rate", s.lr.to_string()),
        ("Warmup steps", s.warmup.to_string()),
        ("Validation interval", s.val_interval.to_string()),
        (
            "Validation batches",
            if s.val_batches == 0 {
                "Full split".into()
            } else {
                s.val_batches.to_string()
            },
        ),
        ("Random seed", s.seed.to_string()),
        (
            "LowRank CPU offload",
            if s.lowrank_cpu_offload && s.moe {
                "ON (Demand-Paged MoE)".into()
            } else if s.lowrank_cpu_offload {
                "ON".into()
            } else {
                "OFF".into()
            },
        ),
        ("Tied embeddings", if s.tied { "ON" } else { "OFF" }.into()),
        (
            "Activation checkpointing",
            if s.checkpoint { "BALANCED" } else { "OFF" }.into(),
        ),
        ("Sparse MoE", if s.moe { "TOP-1 ON" } else { "OFF" }.into()),
        ("MoE experts", s.moe_experts.to_string()),
        ("First MoE layer (0-based)", s.moe_start_layer.to_string()),
        (
            "Offload VRAM cache (MiB)",
            if s.offload_vram_budget_mib == 0 {
                "Auto".into()
            } else {
                s.offload_vram_budget_mib.to_string()
            },
        ),
        (
            "Offload GPU ckpt",
            if s.offload_gpu_ckpt { "ON" } else { "OFF" }.into(),
        ),
        ("Model d_model", s.d_model.to_string()),
        ("Attention heads", s.n_heads.to_string()),
        ("FFN d_ff", s.d_ff.to_string()),
        ("Transformer layers", s.n_layers.to_string()),
        ("LowRank rank", s.lowrank_rank.to_string()),
        (
            "Optimizer",
            match s.optimizer.to_ascii_lowercase().as_str() {
                "muon" => "Muon".into(),
                _ => "AdamW".into(),
            },
        ),
        ("Min LR ratio", s.min_lr_ratio.to_string()),
        ("Gradient clip", s.grad_clip.to_string()),
        ("AdamW beta2", s.beta_2.to_string()),
        ("Weight decay", s.weight_decay.to_string()),
        (
            "Weight-decay exclusions",
            if s.weight_decay_exclusions {
                "ON"
            } else {
                "OFF"
            }
            .into(),
        ),
        ("Stage label", s.stage.clone()),
    ]
}
#[derive(Clone, Copy, Debug)]
struct SettingsGroup {
    title: &'static str,
    summary: &'static str,
    indices: &'static [usize],
}

#[derive(Clone, Copy, Debug)]
struct SettingHelp {
    description: &'static str,
    expected: &'static str,
}

fn setting_groups() -> [SettingsGroup; 6] {
    [
        SettingsGroup {
            title: "Data & Output",
            summary: "Dataset directory, output directory, stage label",
            indices: &[0, 1, 28],
        },
        SettingsGroup {
            title: "Training",
            summary: "Batch, epochs, learning rate, validation, seed",
            indices: &[2, 3, 4, 5, 6, 7, 8],
        },
        SettingsGroup {
            title: "Optimizer & Schedule",
            summary: "AdamW/Muon, LR decay, clipping, beta2, weight decay",
            indices: &[22, 23, 24, 25, 26, 27],
        },
        SettingsGroup {
            title: "Model",
            summary: "d_model, heads, d_ff, layers, embeddings, LowRank rank",
            indices: &[17, 18, 19, 20, 10, 21],
        },
        SettingsGroup {
            title: "Memory & Offload",
            summary: "CPU offload, activation checkpointing, VRAM cache",
            indices: &[9, 11, 15, 16],
        },
        SettingsGroup {
            title: "Mixture of Experts",
            summary: "Sparse MoE switch, experts, first MoE layer",
            indices: &[12, 13, 14],
        },
    ]
}

fn setting_help(index: usize) -> SettingHelp {
    let (description, expected) = match index {
        0 => (
            "Folder with the processed dataset (manifest.json and tokenizer.json).",
            "Directory path, e.g. data/processed/wiki_en",
        ),
        1 => (
            "Folder where training runs and checkpoints are written.",
            "Directory path, e.g. target/octox_run",
        ),
        2 => (
            "Number of training examples in one optimizer step.",
            "Integer 1..=64, e.g. 16",
        ),
        3 => (
            "How many full passes over the dataset to run.",
            "Integer 1..=100, e.g. 1",
        ),
        4 => (
            "Peak learning rate used by AdamW or Muon.",
            "Positive decimal, e.g. 0.001",
        ),
        5 => (
            "Linear warmup optimizer steps before the learning rate schedule decays.",
            "Non-negative integer, e.g. 500",
        ),
        6 => (
            "Run validation every N optimizer steps.",
            "Positive integer steps, e.g. 1000",
        ),
        7 => (
            "How many validation batches to evaluate; 0 evaluates the full split.",
            "Integer >= 0 (0 = full split), e.g. 32",
        ),
        8 => (
            "Seed for data ordering and model initialization.",
            "Unsigned integer, e.g. 12345",
        ),
        9 => (
            "Offload LowRank factor weights to CPU RAM with a GPU cache (AdamW only; conflicts with Muon are blocked).",
            "Toggle: press Enter or Space (ON / OFF)",
        ),
        10 => (
            "Share the token embedding matrix and LM head weights.",
            "Toggle: press Enter or Space (ON / OFF)",
        ),
        11 => (
            "Recompute activations in backward to reduce VRAM use.",
            "Toggle: press Enter or Space (BALANCED / OFF)",
        ),
        12 => (
            "Enable top-1 sparse mixture-of-experts routing.",
            "Toggle: press Enter or Space (TOP-1 ON / OFF)",
        ),
        13 => (
            "Number of experts in every MoE layer.",
            "Integer 2..=16, e.g. 4",
        ),
        14 => (
            "0-based layer index where MoE routing starts (must be < layers when MoE is ON).",
            "Integer 0..=n_layers-1, e.g. 2",
        ),
        15 => (
            "GPU cache budget for CPU offload; Auto lets the runtime choose.",
            "Integer MiB or 'auto', e.g. 64 or auto",
        ),
        16 => (
            "Keep checkpoint tensors on the GPU while CPU offload is enabled.",
            "Toggle: press Enter or Space (ON / OFF)",
        ),
        17 => (
            "Transformer hidden size (multiple of 8, divisible by heads); changing it auto-syncs d_ff = 4 * d_model.",
            "Positive multiple of 8, e.g. 2048",
        ),
        18 => (
            "Number of attention heads; d_model must divide by this value.",
            "Positive integer, e.g. 32",
        ),
        19 => (
            "Hidden size of the feed-forward blocks; must equal 4 * d_model.",
            "Positive integer equal to 4 * d_model, e.g. 8192",
        ),
        20 => (
            "Number of Transformer decoder layers.",
            "Positive integer, e.g. 4",
        ),
        21 => (
            "Rank of LowRank factorized projections (W = B * A).",
            "Integer 1..=min(d_model, d_ff), e.g. 64",
        ),
        22 => (
            "Optimizer: AdamW updates all parameters; Muon updates LowRank A/B factors while embeddings, norms, routers and lm_head stay on AdamW. Muon + CPU offload is blocked.",
            "Text: adamw or muon",
        ),
        23 => (
            "Cosine schedule floor as a fraction of the peak learning rate.",
            "Decimal 0..=1, e.g. 0.1",
        ),
        24 => (
            "Global gradient norm clipping threshold.",
            "Positive decimal, e.g. 1.0",
        ),
        25 => (
            "AdamW second-moment decay (beta2); also used for Muon's AdamW parameters.",
            "Decimal 0..=0.999..., e.g. 0.95",
        ),
        26 => (
            "Decoupled weight decay applied by the optimizer.",
            "Non-negative decimal, e.g. 0.1",
        ),
        27 => (
            "Skip weight decay for embeddings, norms, routers and lm_head.",
            "Toggle: press Enter or Space (ON / OFF)",
        ),
        28 => (
            "Human-readable stage label stored in run.json for this training run.",
            "Text, e.g. OctoX Stage 8B controlled language-model training",
        ),
        _ => ("No description available.", "Enter a valid value"),
    };
    SettingHelp {
        description,
        expected,
    }
}

fn edit_setting(
    settings: &mut Settings,
    index: usize,
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
) -> Result<Option<String>, String> {
    if is_toggle_setting(index) {
        toggle_setting(settings, index)?;
        return Ok(Some("Setting toggled.".into()));
    }
    let rows = setting_rows(settings);
    let Some((label, current)) = rows.get(index) else {
        return Ok(None);
    };
    let current = if index == 7 && settings.val_batches == 0 {
        "0".to_owned()
    } else {
        current.clone()
    };
    let help = setting_help(index);
    let Some(value) = edit_value_modal(terminal, label, &current, help.expected)
        .map_err(|error| error.to_string())?
    else {
        return Ok(None);
    };
    apply_setting_value(settings, index, value.trim())?;
    Ok(Some("Setting saved.".into()))
}

fn centered_rect(percent_x: u16, height: u16, area: Rect) -> Rect {
    let vertical = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(height.min(area.height)),
            Constraint::Min(0),
        ])
        .split(Rect::new(
            area.x,
            area.y + area.height.saturating_sub(height) / 2,
            area.width,
            height.min(area.height),
        ));
    let width = area.width.saturating_mul(percent_x) / 100;
    Rect::new(
        area.x + area.width.saturating_sub(width) / 2,
        vertical[0].y,
        width,
        vertical[0].height,
    )
}

#[derive(Clone)]
struct CheckpointEntry {
    name: String,
    step: usize,
    size_bytes: u64,
    is_best: bool,
}

fn checkpoint_step(name: &str) -> Option<usize> {
    let suffix = name.strip_prefix("checkpoint-")?;
    let digits = suffix
        .chars()
        .take_while(|ch| ch.is_ascii_digit())
        .collect::<String>();
    if digits.is_empty() {
        return None;
    }
    let remainder = &suffix[digits.len()..];
    if !remainder.is_empty() && !remainder.starts_with('_') {
        return None;
    }
    digits.parse().ok()
}

fn directory_size(path: &Path) -> io::Result<u64> {
    let mut total = 0u64;
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        if kind.is_symlink() {
            continue;
        }
        if kind.is_dir() {
            total = total.saturating_add(directory_size(&entry.path())?);
        } else if kind.is_file() {
            total = total.saturating_add(entry.metadata()?.len());
        }
    }
    Ok(total)
}

fn best_checkpoint_step(output_dir: &Path) -> Option<usize> {
    if let Ok(raw) = fs::read_to_string(output_dir.join("summary.json")) {
        if let Ok(value) = serde_json::from_str::<serde_json::Value>(&raw) {
            if let Some(step) = value.get("best_validation_step").and_then(|v| v.as_u64()) {
                return usize::try_from(step).ok();
            }
        }
    }
    let metrics = fs::read_to_string(output_dir.join("metrics.jsonl")).ok()?;
    metrics
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter_map(|row| {
            let step = usize::try_from(row.get("step")?.as_u64()?).ok()?;
            let loss = row.get("validation_loss")?.as_f64()?;
            loss.is_finite().then_some((step, loss))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(step, _)| step)
}

fn checkpoint_step_exists(output_dir: &Path, step: usize) -> bool {
    fs::read_dir(output_dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .any(|entry| {
            entry.file_type().map(|kind| kind.is_dir()).unwrap_or(false)
                && entry.file_name().to_str().and_then(checkpoint_step) == Some(step)
        })
}

fn checkpoint_entries(output_dir: &Path) -> io::Result<Vec<CheckpointEntry>> {
    if !output_dir.is_dir() {
        return Ok(Vec::new());
    }
    let best = best_checkpoint_step(output_dir);
    let mut entries = Vec::new();
    for entry in fs::read_dir(output_dir)? {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        let Some(step) = checkpoint_step(name) else {
            continue;
        };
        entries.push(CheckpointEntry {
            name: name.to_owned(),
            step,
            size_bytes: directory_size(&entry.path())?,
            is_best: false,
        });
    }
    entries.sort_by(|a, b| a.step.cmp(&b.step).then_with(|| a.name.cmp(&b.name)));
    if let Some(best_step) = best {
        let canonical = format!("checkpoint-{best_step:06}");
        let best_index = entries
            .iter()
            .position(|entry| entry.step == best_step && entry.name == canonical)
            .or_else(|| entries.iter().position(|entry| entry.step == best_step));
        if let Some(index) = best_index {
            entries[index].is_best = true;
        }
    }
    Ok(entries)
}

fn human_bytes(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["B", "KiB", "MiB", "GiB"];
    let mut value = bytes as f64;
    let mut unit = 0usize;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    format!("{value:.2} {}", UNITS[unit])
}

fn render_checkpoint_manager(
    frame: &mut Frame,
    output_dir: &Path,
    entries: &[CheckpointEntry],
    selected: usize,
    message: &str,
    list_state: &mut ListState,
    focus: Focus,
) -> ScreenHits {
    let area = frame.area();
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(6),
            Constraint::Length(3),
            Constraint::Length(3),
        ])
        .split(area);
    frame.render_widget(Block::default().style(Style::default().bg(BG_DARK)), area);
    frame.render_widget(
        Paragraph::new(brand_header("CHECKPOINT MANAGER")).block(
            Block::default()
                .borders(Borders::BOTTOM)
                .border_style(Style::default().fg(ACCENT_RED))
                .style(Style::default().bg(BG_DARK)),
        ),
        outer[0],
    );

    let total = entries
        .iter()
        .fold(0u64, |sum, item| sum.saturating_add(item.size_bytes));
    let content = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(3)])
        .split(outer[1]);
    let info = vec![
        Line::from(vec![
            Span::styled(
                "Output: ",
                Style::default()
                    .fg(ACCENT_RED_BRIGHT)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                output_dir.display().to_string(),
                Style::default().fg(FG_WHITE),
            ),
        ]),
        Line::from(Span::styled(
            format!(
                "Checkpoints: {}    Total size: {}",
                entries.len(),
                human_bytes(total)
            ),
            Style::default().fg(FG_GRAY),
        )),
    ];
    frame.render_widget(
        Paragraph::new(info).block(themed_block(Span::styled(
            " STORAGE ",
            Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
        ))),
        content[0],
    );
    let list_area = content[1];
    let items = if entries.is_empty() {
        vec![ListItem::new(Span::styled(
            "No checkpoints found in this output directory.",
            Style::default().fg(FG_GRAY),
        ))]
    } else {
        entries
            .iter()
            .enumerate()
            .map(|(index, item)| {
                let mut spans = vec![
                    Span::raw(item.name.clone()),
                    Span::raw(format!("    {}", human_bytes(item.size_bytes))),
                ];
                if item.is_best {
                    spans.push(Span::styled(
                        "    BEST",
                        Style::default()
                            .fg(if index == selected {
                                FG_WHITE
                            } else {
                                ACCENT_RED_BRIGHT
                            })
                            .add_modifier(Modifier::BOLD),
                    ));
                }
                let style = if index == selected {
                    Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(FG_WHITE).bg(BG_PANEL)
                };
                ListItem::new(Line::from(spans)).style(style)
            })
            .collect()
    };
    if entries.is_empty() {
        list_state.select(None);
    } else {
        list_state.select(Some(selected.min(entries.len() - 1)));
    }
    frame.render_stateful_widget(
        List::new(items)
            .block(focus_block(
                Span::styled(
                    " CHECKPOINTS ",
                    Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
                ),
                focus == Focus::Content,
            ))
            .highlight_style(list_highlight_style())
            .highlight_symbol("› "),
        list_area,
        list_state,
    );
    let hits = ScreenHits {
        buttons: render_button_bar(
            frame,
            outer[2],
            &[
                ("resume", "Resume (Enter)"),
                ("delete", "Delete (D)"),
                ("refresh", "Refresh (F)"),
                ("back", "Back (Esc)"),
            ],
            focus_index(focus),
        ),
        list: Some(ListHit {
            area: list_area,
            offset: list_state_offset(list_state),
            len: entries.len(),
        }),
    };
    frame.render_widget(
        Paragraph::new(vec![
            Line::from(Span::styled(
                message,
                Style::default().fg(ACCENT_RED_BRIGHT),
            )),
            Line::from(Span::styled(
                "Tab Focus  ←/→ Button  ↑/↓ Select  Enter/R Resume  D Delete  F Refresh  Esc Back  Mouse: click",
                Style::default().fg(FG_MUTED),
            )),
        ])
        .block(
            Block::default()
                .borders(Borders::TOP)
                .border_style(Style::default().fg(BORDER_GRAY))
                .style(Style::default().bg(BG_DARK)),
        ),
        outer[3],
    );
    hits
}

fn checkpoint_manager(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    output_root: &Path,
    tokenizer_sha256: &str,
) -> Result<Option<PathBuf>, String> {
    // Match the Playground: choose a training run first, then a checkpoint
    // inside that run. This also makes resumed runs discoverable.
    let runs = inference_runs(output_root, tokenizer_sha256)?;
    if runs.is_empty() {
        return Err(format!(
            "no resumable runs with a matching tokenizer found near {}",
            output_root.display()
        ));
    }
    let run_rows = runs
        .iter()
        .map(|run| {
            let best = run
                .checkpoints
                .iter()
                .find(|checkpoint| checkpoint.is_best)
                .map(|checkpoint| format!("BEST step {}", checkpoint.step))
                .unwrap_or_else(|| "BEST unavailable".into());
            format!(
                "{}    {} checkpoints    {}    {}",
                run.label,
                run.checkpoints.len(),
                best,
                run.path.display()
            )
        })
        .collect::<Vec<_>>();
    let Some(run_index) = choose_inference_item(
        terminal,
        "CHECKPOINT MANAGER · SELECT TRAINING RUN",
        &run_rows,
    )?
    else {
        return Ok(None);
    };
    let output_dir = runs[run_index].path.as_path();
    let mut selected = 0usize;
    let mut message = format!(
        "Run: {}. Best checkpoint is protected from manual deletion.",
        runs[run_index].label
    );
    let mut entries = checkpoint_entries(output_dir).map_err(|e| e.to_string())?;
    let mut list_state = ListState::default();
    let mut hits = ScreenHits::default();
    let mut focus = Focus::Content;
    loop {
        terminal
            .draw(|frame| {
                hits = render_checkpoint_manager(
                    frame,
                    output_dir,
                    &entries,
                    selected,
                    &message,
                    &mut list_state,
                    focus,
                );
            })
            .map_err(|e| e.to_string())?;
        if !event::poll(Duration::from_millis(200)).map_err(|e| e.to_string())? {
            continue;
        }
        let event = event::read().map_err(|e| e.to_string())?;
        let key_code = if let Some((column, row)) = mouse_left_click(&event) {
            if let Some((button_index, action)) = hits.button_hit_at(column, row) {
                focus = Focus::Button(button_index);
                match action {
                    "resume" => Some(KeyCode::Enter),
                    "delete" => Some(KeyCode::Char('d')),
                    "refresh" => Some(KeyCode::Char('f')),
                    "back" => Some(KeyCode::Esc),
                    _ => None,
                }
            } else if let Some((index, _)) = hits.row_at(column, row) {
                focus = Focus::Content;
                selected = index;
                continue;
            } else {
                continue;
            }
        } else if let Some(delta) = mouse_wheel_delta(&event) {
            if delta < 0 {
                selected = selected.saturating_sub(1);
            } else {
                selected = (selected + 1).min(entries.len().saturating_sub(1));
            }
            continue;
        } else if let Event::Key(key) = event {
            if key.kind != KeyEventKind::Press {
                continue;
            }
            let button_count = hits.buttons.len();
            match key.code {
                KeyCode::Tab => {
                    focus = focus_next(focus, button_count, true);
                    continue;
                }
                KeyCode::BackTab => {
                    focus = focus_prev(focus, button_count, true);
                    continue;
                }
                KeyCode::Left if matches!(focus, Focus::Button(_)) => {
                    focus = focus_step_button(focus, button_count, -1);
                    continue;
                }
                KeyCode::Right if matches!(focus, Focus::Button(_)) => {
                    focus = focus_step_button(focus, button_count, 1);
                    continue;
                }
                KeyCode::Enter | KeyCode::Char(' ') if matches!(focus, Focus::Button(_)) => {
                    let action = focus_index(focus).and_then(|i| hits.buttons.get(i));
                    match action.map(|button| button.action) {
                        Some("resume") => Some(KeyCode::Enter),
                        Some("delete") => Some(KeyCode::Char('d')),
                        Some("refresh") => Some(KeyCode::Char('f')),
                        Some("back") => Some(KeyCode::Esc),
                        _ => continue,
                    }
                }
                other => Some(other),
            }
        } else {
            continue;
        };
        let Some(key_code) = key_code else {
            continue;
        };
        match key_code {
            KeyCode::Esc | KeyCode::Char('q') | KeyCode::Char('Q') => return Ok(None),
            KeyCode::Enter | KeyCode::Char('r') | KeyCode::Char('R') if !entries.is_empty() => {
                let item = &entries[selected.min(entries.len() - 1)];
                let path = output_dir.join(&item.name);
                let has_bpk =
                    path.join("model.bpk").is_file() && path.join("optimizer.bpk").is_file();
                let has_bin =
                    path.join("model.bin").is_file() && path.join("optimizer.bin").is_file();
                if !path.join("checkpoint.json").is_file() {
                    message = format!("{} is not resumable: missing checkpoint.json.", item.name);
                } else if !has_bpk && !has_bin {
                    message = format!(
                        "{} is not resumable: missing model/optimizer pair (.bpk or .bin).",
                        item.name
                    );
                } else {
                    return Ok(Some(path));
                }
            }
            KeyCode::Up => selected = selected.saturating_sub(1),
            KeyCode::Down => selected = (selected + 1).min(entries.len().saturating_sub(1)),
            KeyCode::PageUp => selected = selected.saturating_sub(10),
            KeyCode::PageDown => {
                selected = (selected + 10).min(entries.len().saturating_sub(1));
            }
            KeyCode::Home => selected = 0,
            KeyCode::End => selected = entries.len().saturating_sub(1),
            KeyCode::Char('f') | KeyCode::Char('F') => {
                entries = checkpoint_entries(output_dir).map_err(|e| e.to_string())?;
                selected = selected.min(entries.len().saturating_sub(1));
                message = "Checkpoint list refreshed.".into();
            }
            KeyCode::Char('d') | KeyCode::Char('D') if !entries.is_empty() => {
                let item = &entries[selected.min(entries.len() - 1)];
                if item.is_best {
                    message = "Refusing to delete the best-validation checkpoint.".into();
                    continue;
                }
                let step = item.step;
                let checkpoint_name = item.name.clone();
                let size = human_bytes(item.size_bytes);
                let path = output_dir.join(&checkpoint_name);
                let mut confirm_focus = Focus::Button(1);
                let confirmed = loop {
                    let mut confirm_hits = ScreenHits::default();
                    terminal
                        .draw(|frame| {
                            let area = centered_rect(76, 10, frame.area());
                            frame.render_widget(Clear, area);
                            let block = Block::default()
                                .title(Span::styled(
                                    " Confirm checkpoint deletion ",
                                    Style::default()
                                        .fg(ACCENT_RED_BRIGHT)
                                        .add_modifier(Modifier::BOLD),
                                ))
                                .borders(Borders::ALL)
                                .border_style(Style::default().fg(ACCENT_RED))
                                .style(Style::default().bg(BG_PANEL).fg(FG_WHITE));
                            let inner = block.inner(area);
                            frame.render_widget(block, area);
                            let chunks = Layout::default()
                                .direction(Direction::Vertical)
                                .constraints([Constraint::Min(3), Constraint::Length(3)])
                                .split(inner);
                            frame.render_widget(
                                Paragraph::new(vec![
                                    Line::from(format!("Delete {} ({})?", checkpoint_name, size)),
                                    Line::from("This removes its model and optimizer state."),
                                    Line::from(
                                        "Tab / ←/→: choose    Enter / Space: activate    Y: delete    Esc: cancel",
                                    ),
                                ])
                                .wrap(Wrap { trim: true }),
                                chunks[0],
                            );
                            confirm_hits.buttons = render_button_bar(
                                frame,
                                chunks[1],
                                &[("yes", "Delete (Y)"), ("cancel", "Cancel (Esc)")],
                                focus_index(confirm_focus),
                            );
                        })
                        .map_err(|e| e.to_string())?;
                    if !event::poll(Duration::from_millis(200)).map_err(|e| e.to_string())? {
                        continue;
                    }
                    let confirm = event::read().map_err(|e| e.to_string())?;
                    if let Some((column, row)) = mouse_left_click(&confirm) {
                        if let Some((button_index, action)) =
                            confirm_hits.button_hit_at(column, row)
                        {
                            confirm_focus = Focus::Button(button_index);
                            match action {
                                "yes" => break true,
                                "cancel" => break false,
                                _ => {}
                            }
                        }
                        continue;
                    }
                    if let Event::Key(confirm) = confirm {
                        if confirm.kind != KeyEventKind::Press {
                            continue;
                        }
                        match confirm.code {
                            KeyCode::Tab | KeyCode::Down => {
                                confirm_focus = focus_next(confirm_focus, 2, false);
                            }
                            KeyCode::BackTab | KeyCode::Up => {
                                confirm_focus = focus_prev(confirm_focus, 2, false);
                            }
                            KeyCode::Left => {
                                confirm_focus = focus_step_button(confirm_focus, 2, -1);
                            }
                            KeyCode::Right => {
                                confirm_focus = focus_step_button(confirm_focus, 2, 1);
                            }
                            KeyCode::Enter | KeyCode::Char(' ') => {
                                break focus_index(confirm_focus) == Some(0);
                            }
                            KeyCode::Char('y') | KeyCode::Char('Y') => break true,
                            _ => break false,
                        }
                    }
                };
                if confirmed {
                    let metadata = fs::symlink_metadata(&path).map_err(|e| e.to_string())?;
                    if !metadata.is_dir() || metadata.file_type().is_symlink() {
                        message = "Refusing to remove a non-directory checkpoint path.".into();
                    } else {
                        fs::remove_dir_all(&path).map_err(|e| e.to_string())?;
                        let summary_path = output_dir.join("summary.json");
                        if let Ok(raw) = fs::read_to_string(&summary_path) {
                            if let Ok(mut summary) = serde_json::from_str::<serde_json::Value>(&raw)
                            {
                                if let Some(inventory) = summary
                                    .get_mut("checkpoint_inventory")
                                    .and_then(|v| v.as_array_mut())
                                {
                                    inventory.retain(|item| {
                                        item.get("step").and_then(|v| v.as_u64())
                                            != Some(step as u64)
                                            || checkpoint_step_exists(output_dir, step)
                                    });
                                    if let Ok(updated) = serde_json::to_vec_pretty(&summary) {
                                        let _ = fs::write(&summary_path, updated);
                                    }
                                }
                            }
                        }
                        message =
                            format!("Deleted {}; freed approximately {}.", checkpoint_name, size);
                        entries = checkpoint_entries(output_dir).map_err(|e| e.to_string())?;
                        selected = selected.min(entries.len().saturating_sub(1));
                    }
                } else {
                    message = "Deletion cancelled.".into();
                }
            }
            _ => {}
        }
    }
}

fn wrapped_line_count(text: &str, width: usize) -> usize {
    let w = width.max(1);
    let mut total = 0usize;
    for line in text.split('\n') {
        let len = line.chars().count();
        if len == 0 {
            total += 1;
        } else {
            total += len.div_ceil(w);
        }
    }
    total.max(1)
}

fn inference_playground_layout(area: Rect) -> [Rect; 5] {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(2),
            Constraint::Min(5),
            Constraint::Length(2),
            Constraint::Length(3),
            Constraint::Length(2),
        ])
        .split(area);
    [chunks[0], chunks[1], chunks[2], chunks[3], chunks[4]]
}

fn transcript_scroll_bounds(area: Rect, transcript: &str) -> (usize, usize) {
    let chunks = inference_playground_layout(area);
    let inner_width = chunks[1].width.max(1) as usize;
    let inner_height = chunks[1].height.max(1) as usize;
    let total_lines = wrapped_line_count(transcript, inner_width);
    let max_scroll = total_lines.saturating_sub(inner_height);
    (max_scroll, inner_height.max(1))
}

fn styled_transcript<'a>(transcript: &'a str) -> Vec<Line<'a>> {
    transcript
        .split('\n')
        .map(|line| {
            if line == "PROMPT" {
                Line::from(Span::styled(
                    line,
                    Style::default()
                        .fg(ACCENT_RED_BRIGHT)
                        .add_modifier(Modifier::BOLD),
                ))
            } else if line == "GENERATION" {
                Line::from(Span::styled(
                    line,
                    Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
                ))
            } else if line == "[EOS]" || line.starts_with("[stop: ") {
                Line::from(Span::styled(line, Style::default().fg(FG_MUTED)))
            } else {
                Line::from(Span::styled(line, Style::default().fg(FG_GRAY)))
            }
        })
        .collect()
}

fn visible_prompt_window(editor: &TextEditor, width: usize) -> (String, usize) {
    let width = width.max(1);
    let scroll = (editor.cursor + 1).saturating_sub(width);
    let visible: String = editor.chars.iter().skip(scroll).take(width).collect();
    let cursor = visible.chars().count().min(editor.cursor.saturating_sub(scroll));
    (visible, cursor)
}

fn render_inference_playground(
    frame: &mut Frame,
    checkpoint: &str,
    transcript: &str,
    input: &TextEditor,
    status: &str,
    prompt_format_label: &str,
    scroll_offset: u16,
    auto_scroll: bool,
    focus: Focus,
) -> ScreenHits {
    let area = frame.area();
    let chunks = inference_playground_layout(area);
    let (max_scroll, _) = transcript_scroll_bounds(area, transcript);
    let effective_scroll = if auto_scroll {
        max_scroll
    } else {
        (scroll_offset as usize).min(max_scroll)
    } as u16;
    let model_title = if max_scroll == 0 {
        format!("MODEL: {checkpoint}")
    } else if auto_scroll {
        format!("MODEL: {checkpoint} · LIVE [{effective_scroll}/{max_scroll}]")
    } else {
        format!("MODEL: {checkpoint} · SCROLL [{effective_scroll}/{max_scroll}]")
    };
    frame.render_widget(
        Paragraph::new(vec![
            brand_header("INFERENCE PLAYGROUND"),
            Line::from(Span::styled(model_title, Style::default().fg(FG_GRAY))),
        ]),
        chunks[0],
    );
    frame.render_widget(
        Paragraph::new(styled_transcript(transcript))
            .wrap(Wrap { trim: false })
            .scroll((effective_scroll, 0)),
        chunks[1],
    );
    let prompt_style = if focus == Focus::Content {
        Style::default()
            .fg(ACCENT_RED_BRIGHT)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(FG_MUTED)
    };
    let input_width = (chunks[2].width as usize).saturating_sub(2).max(1);
    let (visible, cursor_in_view) = visible_prompt_window(input, input_width);
    let visible_chars: Vec<char> = visible.chars().collect();
    let mut prompt_spans = vec![Span::styled("> ", prompt_style)];
    if focus == Focus::Content && cursor_in_view < visible_chars.len() {
        let before: String = visible_chars[..cursor_in_view].iter().collect();
        let at = visible_chars[cursor_in_view].to_string();
        let after: String = visible_chars[cursor_in_view + 1..].iter().collect();
        prompt_spans.push(Span::styled(before, Style::default().fg(FG_WHITE)));
        prompt_spans.push(Span::styled(
            at,
            Style::default()
                .fg(FG_WHITE)
                .add_modifier(Modifier::REVERSED),
        ));
        prompt_spans.push(Span::styled(after, Style::default().fg(FG_WHITE)));
    } else {
        prompt_spans.push(Span::styled(visible, Style::default().fg(FG_WHITE)));
        if focus == Focus::Content {
            prompt_spans.push(Span::styled(
                "█",
                Style::default().fg(ACCENT_RED_BRIGHT),
            ));
        }
    }
    frame.render_widget(
        Paragraph::new(vec![
            Line::from(Span::styled(
                if focus == Focus::Content {
                    format!(
                        "PROMPT [{prompt_format_label}] (Enter generate · ←/→ Home/End edit · F2 format)"
                    )
                } else {
                    format!("PROMPT [{prompt_format_label}]")
                },
                Style::default().fg(FG_MUTED),
            )),
            Line::from(prompt_spans),
        ]),
        chunks[2],
    );
    let hits = ScreenHits {
        buttons: render_button_bar(
            frame,
            chunks[3],
            &[("generate", "Generate (Enter)"), ("back", "Back (Esc)")],
            focus_index(focus),
        ),
        list: None,
    };
    frame.render_widget(
        Paragraph::new(vec![
            Line::from(Span::styled(status, Style::default().fg(ACCENT_RED_BRIGHT))),
            Line::from(Span::styled(
                "F2 format  Tab Focus  ←/→ edit/buttons  Home/End  Del  Ctrl+W/U  Enter generate  Esc back  ↑/↓ PgUp/PgDn scroll",
                Style::default().fg(FG_MUTED),
            )),
        ]),
        chunks[4],
    );
    hits
}
struct InferenceRun {
    path: std::path::PathBuf,
    label: String,
    created: u64,
    checkpoints: Vec<CheckpointEntry>,
}

fn inference_runs(root: &Path, tokenizer_sha256: &str) -> Result<Vec<InferenceRun>, String> {
    let parent = root
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let base = root
        .file_name()
        .ok_or("output directory has no final component")?
        .to_string_lossy();
    let mut runs = Vec::new();
    for entry in fs::read_dir(parent)
        .map_err(|e| format!("{}: {e}", parent.display()))?
        .flatten()
    {
        if !entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
            continue;
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name != base
            && !name
                .strip_prefix(base.as_ref())
                .is_some_and(|suffix| suffix.starts_with('_'))
        {
            continue;
        }
        let path = entry.path();
        let Ok(raw) = fs::read_to_string(path.join("run.json")) else {
            continue;
        };
        let Ok(config) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };
        if config.get("tokenizer_sha256").and_then(|v| v.as_str()) != Some(tokenizer_sha256) {
            continue;
        }
        let checkpoints = checkpoint_entries(&path).map_err(|e| e.to_string())?;
        if checkpoints.is_empty() {
            continue;
        }
        let label = config
            .get("run_id")
            .and_then(|v| v.as_str())
            .filter(|v| !v.is_empty())
            .unwrap_or(name.as_ref())
            .to_owned();
        let created = config
            .get("created_unix_seconds")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        runs.push(InferenceRun {
            path,
            label,
            created,
            checkpoints,
        });
    }
    runs.sort_by(|a, b| {
        b.created
            .cmp(&a.created)
            .then_with(|| a.label.cmp(&b.label))
    });
    Ok(runs)
}

struct InferenceAdapterCandidate {
    path: PathBuf,
    metadata: AdapterMetadata,
    step: usize,
}

struct FineTunedInferenceChoice {
    adapter: InferenceAdapterCandidate,
    checkpoint_path: PathBuf,
    checkpoint_label: String,
    run_label: String,
}

fn checkpoint_model_sha256(checkpoint_dir: &Path) -> Option<String> {
    let raw = fs::read_to_string(checkpoint_dir.join("checkpoint.json")).ok()?;
    let value: serde_json::Value = serde_json::from_str(&raw).ok()?;
    value
        .get("model_sha256")
        .and_then(|entry| entry.as_str())
        .map(str::to_owned)
}

fn adapter_step_from_path(path: &Path) -> usize {
    path.file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| {
            name.strip_prefix("adapter-")
                .or_else(|| name.strip_prefix("dpo-"))
        })
        .and_then(|suffix| {
            let digits = suffix
                .chars()
                .take_while(|ch| ch.is_ascii_digit())
                .collect::<String>();
            if digits.is_empty() {
                return None;
            }
            let remainder = &suffix[digits.len()..];
            if !remainder.is_empty() && !remainder.starts_with('_') {
                return None;
            }
            digits.parse::<usize>().ok()
        })
        .unwrap_or(0)
}

fn inference_adapter_search_dirs(
    main_output: &Path,
    sft_output: Option<&Path>,
    dpo_output: Option<&Path>,
) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut parents = Vec::new();
    for output in [Some(main_output), sft_output, dpo_output]
        .into_iter()
        .flatten()
        .filter(|path| !path.as_os_str().is_empty())
    {
        dirs.push(output.to_path_buf());
        let parent = output
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        parents.push(parent.to_path_buf());
    }
    parents.sort();
    parents.dedup();
    for parent in parents {
        let Ok(entries) = fs::read_dir(&parent) else {
            continue;
        };
        for entry in entries.flatten() {
            if !entry.file_type().map(|kind| kind.is_dir()).unwrap_or(false) {
                continue;
            }
            let path = entry.path();
            let is_run = path.join("sft_run.json").is_file()
                || path.join("dpo_run.json").is_file()
                || path.join("adapters").is_dir()
                || path.join("dpo").is_dir()
                || path.join("best").is_dir()
                || path.join("adapter.json").is_file();
            if is_run {
                dirs.push(path);
            }
        }
    }
    dirs.sort();
    dirs.dedup();
    dirs
}

fn collect_adapter_checkpoint_dirs(dir: &Path, adapter_dirs: &mut Vec<PathBuf>) {
    let looks_like_adapter = |path: &Path| {
        path.is_dir()
            && path.join("adapter.json").is_file()
            && path.join("adapter.bin").is_file()
    };
    if looks_like_adapter(dir) {
        adapter_dirs.push(dir.to_path_buf());
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if name.starts_with("adapter-") || name.starts_with("dpo-") {
            if looks_like_adapter(&path) {
                adapter_dirs.push(path);
            }
        } else if path.is_dir() && (name == "adapters" || name == "dpo" || name == "best") {
            let Ok(nested) = fs::read_dir(&path) else {
                continue;
            };
            for nested_entry in nested.flatten() {
                let nested_path = nested_entry.path();
                let Some(nested_name) =
                    nested_path.file_name().and_then(|name| name.to_str())
                else {
                    continue;
                };
                if (nested_name.starts_with("adapter-") || nested_name.starts_with("dpo-"))
                    && looks_like_adapter(&nested_path)
                {
                    adapter_dirs.push(nested_path);
                }
            }
        }
    }
}

fn collect_adapter_candidates(search_dirs: &[PathBuf]) -> Vec<InferenceAdapterCandidate> {
    let mut adapter_dirs = Vec::new();
    for dir in search_dirs {
        collect_adapter_checkpoint_dirs(dir, &mut adapter_dirs);
    }
    adapter_dirs.sort();
    adapter_dirs.dedup();
    let mut candidates = Vec::new();
    for path in adapter_dirs {
        let Ok(raw) = fs::read(path.join("adapter.json")) else {
            continue;
        };
        let Ok(metadata) = serde_json::from_slice::<AdapterMetadata>(&raw) else {
            continue;
        };
        let step = metadata
            .training
            .as_ref()
            .map(|training| training.completed_steps)
            .filter(|step| *step > 0)
            .unwrap_or_else(|| adapter_step_from_path(&path));
        candidates.push(InferenceAdapterCandidate {
            path,
            metadata,
            step,
        });
    }
    candidates.sort_by(|a, b| {
        b.step
            .cmp(&a.step)
            .then_with(|| {
                b.metadata
                    .created_unix_seconds
                    .cmp(&a.metadata.created_unix_seconds)
            })
            .then_with(|| a.path.cmp(&b.path))
    });
    // The same weights are often stored both in `adapters/`/`dpo/` and in the
    // protected `best/` snapshot at the same step; show each once.
    let mut seen_weights = Vec::new();
    candidates.retain(|candidate| {
        let sha = &candidate.metadata.weights_sha256;
        if sha.is_empty() {
            return true;
        }
        if seen_weights
            .iter()
            .any(|(seen_sha, seen_step)| seen_sha == sha && *seen_step == candidate.step)
        {
            return false;
        }
        seen_weights.push((sha.clone(), candidate.step));
        true
    });
    candidates
}

fn discover_compatible_adapters(
    search_dirs: &[PathBuf],
    base_model_sha256: &str,
    tokenizer_sha256: Option<&str>,
) -> Vec<InferenceAdapterCandidate> {
    collect_adapter_candidates(search_dirs)
        .into_iter()
        .filter(|candidate| {
            candidate
                .metadata
                .validate_base_identity(base_model_sha256, tokenizer_sha256)
                .is_ok()
        })
        .collect()
}

fn choose_inference_item(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    title: &str,
    rows: &[String],
) -> Result<Option<usize>, String> {
    if rows.is_empty() {
        return Ok(None);
    }
    let mut selected = 0usize;
    let mut list_state = ListState::default();
    let mut focus = Focus::Content;
    loop {
        let mut hits = ScreenHits::default();
        terminal
            .draw(|frame| {
                let chunks = Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([
                        Constraint::Length(3),
                        Constraint::Min(4),
                        Constraint::Length(3),
                        Constraint::Length(2),
                    ])
                    .split(frame.area());
                frame.render_widget(
                    Block::default().style(Style::default().bg(BG_DARK)),
                    frame.area(),
                );
                frame.render_widget(
                    Paragraph::new(brand_header(title)).block(
                        Block::default()
                            .borders(Borders::BOTTOM)
                            .border_style(Style::default().fg(ACCENT_RED))
                            .style(Style::default().bg(BG_DARK)),
                    ),
                    chunks[0],
                );
                let items = rows
                    .iter()
                    .enumerate()
                    .map(|(i, row)| {
                        let style = if i == selected {
                            Style::default()
                                .fg(FG_WHITE)
                                .add_modifier(Modifier::BOLD)
                        } else {
                            Style::default().fg(FG_WHITE).bg(BG_PANEL)
                        };
                        ListItem::new(row.as_str()).style(style)
                    })
                    .collect::<Vec<_>>();
                list_state.select(Some(selected));
                frame.render_stateful_widget(
                    List::new(items)
                        .block(focus_block(
                            Span::styled(
                                " SELECT ",
                                Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
                            ),
                            focus == Focus::Content,
                        ))
                        .highlight_style(list_highlight_style())
                        .highlight_symbol("› "),
                    chunks[1],
                    &mut list_state,
                );
                hits.list = Some(ListHit {
                    area: chunks[1],
                    offset: list_state_offset(&list_state),
                    len: rows.len(),
                });
                hits.buttons = render_button_bar(
                    frame,
                    chunks[2],
                    &[("confirm", "Confirm (Enter)"), ("back", "Back (Esc)")],
                    focus_index(focus),
                );
                frame.render_widget(
                    Paragraph::new(Span::styled(
                        "Tab Focus  ←/→ Button  ↑/↓ or wheel Select  Enter Confirm  Esc Back  Mouse: click",
                        Style::default().fg(FG_MUTED),
                    ))
                    .block(
                        Block::default()
                            .borders(Borders::TOP)
                            .border_style(Style::default().fg(BORDER_GRAY))
                            .style(Style::default().bg(BG_DARK)),
                    ),
                    chunks[3],
                );
            })
            .map_err(|e| e.to_string())?;
        if !event::poll(Duration::from_millis(200)).map_err(|e| e.to_string())? {
            continue;
        }
        let event = event::read().map_err(|e| e.to_string())?;
        if let Some((column, row)) = mouse_left_click(&event) {
            if let Some((button_index, action)) = hits.button_hit_at(column, row) {
                focus = Focus::Button(button_index);
                match action {
                    "confirm" => return Ok(Some(selected)),
                    "back" => return Ok(None),
                    _ => {}
                }
            } else if let Some((index, _)) = hits.row_at(column, row) {
                focus = Focus::Content;
                selected = index;
            }
            continue;
        }
        if let Some(delta) = mouse_wheel_delta(&event) {
            if delta < 0 {
                selected = selected.saturating_sub(1);
            } else {
                selected = (selected + 1).min(rows.len() - 1);
            }
            continue;
        }
        let Event::Key(key) = event else {
            continue;
        };
        if key.kind != KeyEventKind::Press {
            continue;
        }
        let button_count = hits.buttons.len();
        match key.code {
            KeyCode::Esc | KeyCode::Char('q') | KeyCode::Char('Q') => return Ok(None),
            KeyCode::Tab => {
                focus = focus_next(focus, button_count, true);
            }
            KeyCode::BackTab => {
                focus = focus_prev(focus, button_count, true);
            }
            KeyCode::Left if matches!(focus, Focus::Button(_)) => {
                focus = focus_step_button(focus, button_count, -1);
            }
            KeyCode::Right if matches!(focus, Focus::Button(_)) => {
                focus = focus_step_button(focus, button_count, 1);
            }
            KeyCode::Enter | KeyCode::Char(' ') if matches!(focus, Focus::Button(_)) => {
                match focus_index(focus)
                    .and_then(|i| hits.buttons.get(i))
                    .map(|b| b.action)
                {
                    Some("confirm") => return Ok(Some(selected)),
                    Some("back") => return Ok(None),
                    _ => {}
                }
            }
            KeyCode::Up if focus == Focus::Content => selected = selected.saturating_sub(1),
            KeyCode::Down if focus == Focus::Content => {
                selected = (selected + 1).min(rows.len() - 1)
            }
            KeyCode::PageUp if focus == Focus::Content => selected = selected.saturating_sub(10),
            KeyCode::PageDown if focus == Focus::Content => {
                selected = (selected + 10).min(rows.len() - 1)
            }
            KeyCode::Home if focus == Focus::Content => selected = 0,
            KeyCode::End if focus == Focus::Content => selected = rows.len() - 1,
            KeyCode::Enter => return Ok(Some(selected)),
            _ => {}
        }
    }
}

fn inference_playground(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    settings: &Settings,
) -> Result<(), String> {
    let manifest_path = Path::new(&settings.data).join("manifest.json");
    let manifest_raw = fs::read_to_string(&manifest_path)
        .map_err(|e| format!("{}: {e}", manifest_path.display()))?;
    let manifest: serde_json::Value =
        serde_json::from_str(&manifest_raw).map_err(|e| e.to_string())?;
    let tokenizer_sha256 = manifest
        .get("tokenizer_sha256")
        .and_then(|v| v.as_str())
        .ok_or("dataset manifest has no tokenizer SHA-256")?;
    let runs = inference_runs(Path::new(&settings.output), tokenizer_sha256)?;
    if runs.is_empty() {
        return Err(format!(
            "no runs with checkpoints and a matching tokenizer found near {}",
            settings.output
        ));
    }

    let sft_settings = load_sft_settings(settings);
    let sft_output = PathBuf::from(sft_settings.output.trim());
    let dpo_output = PathBuf::from(sft_settings.dpo_output.trim());
    let search_dirs = inference_adapter_search_dirs(
        Path::new(&settings.output),
        (!sft_output.as_os_str().is_empty()).then_some(sft_output.as_path()),
        (!dpo_output.as_os_str().is_empty()).then_some(dpo_output.as_path()),
    );
    let mut fine_tuned: Vec<FineTunedInferenceChoice> = Vec::new();
    for adapter_candidate in collect_adapter_candidates(&search_dirs) {
        'find_base: for run in &runs {
            for entry in run.checkpoints.iter().rev() {
                let candidate_checkpoint = run.path.join(&entry.name);
                let Some(base_sha) = checkpoint_model_sha256(&candidate_checkpoint) else {
                    continue;
                };
                if adapter_candidate
                    .metadata
                    .validate_base_identity(&base_sha, Some(tokenizer_sha256))
                    .is_ok()
                {
                    fine_tuned.push(FineTunedInferenceChoice {
                        adapter: adapter_candidate,
                        checkpoint_path: candidate_checkpoint,
                        checkpoint_label: format!("{} / {}", run.label, entry.name),
                        run_label: run.label.clone(),
                    });
                    break 'find_base;
                }
            }
        }
    }

    let mut selected_checkpoint_path: Option<PathBuf> = None;
    let mut checkpoint_label = String::new();
    let mut selected_run_label = String::new();
    let mut pre_selected_adapter: Option<InferenceAdapterCandidate> = None;
    if !fine_tuned.is_empty() {
        let mut model_rows = fine_tuned
            .iter()
            .map(|choice| {
                format!(
                    "Fine-tuned: {}    LoRA step {}    on {}    {} params    rank {}",
                    choice.adapter.path.display(),
                    choice.adapter.step,
                    choice.checkpoint_label,
                    fmt(choice.adapter.metadata.parameter_count as u64),
                    choice.adapter.metadata.lora.rank
                )
            })
            .collect::<Vec<_>>();
        model_rows.push("Base model only (choose run and checkpoint)".into());
        let Some(selection) =
            choose_inference_item(terminal, "INFERENCE PLAYGROUND · SELECT MODEL", &model_rows)?
        else {
            return Ok(());
        };
        if selection < fine_tuned.len() {
            let choice = fine_tuned.swap_remove(selection);
            selected_checkpoint_path = Some(choice.checkpoint_path);
            checkpoint_label = choice.checkpoint_label;
            selected_run_label = choice.run_label;
            pre_selected_adapter = Some(choice.adapter);
        }
    }
    if selected_checkpoint_path.is_none() {
        let run_rows = runs
            .iter()
            .map(|run| {
                let best = run
                    .checkpoints
                    .iter()
                    .find(|c| c.is_best)
                    .map(|c| format!("BEST step {}", c.step))
                    .unwrap_or_else(|| "BEST unavailable".into());
                let adapter_count = fine_tuned
                    .iter()
                    .filter(|choice| choice.run_label == run.label)
                    .count();
                let adapter_note = if adapter_count > 0 {
                    format!("    Fine-tuned models: {}", adapter_count)
                } else {
                    String::new()
                };
                format!(
                    "{}    {} checkpoints    {}    {}{}",
                    run.label,
                    run.checkpoints.len(),
                    best,
                    run.path.display(),
                    adapter_note
                )
            })
            .collect::<Vec<_>>();
        let Some(run_index) = choose_inference_item(
            terminal,
            "INFERENCE PLAYGROUND · SELECT TRAINING RUN",
            &run_rows,
        )?
        else {
            return Ok(());
        };
        let run = &runs[run_index];
        let ordered_checkpoints = run.checkpoints.iter().rev().collect::<Vec<_>>();
        let checkpoint_rows = ordered_checkpoints
            .iter()
            .map(|entry| {
                let entry_path = run.path.join(&entry.name);
                let adapter_count = checkpoint_model_sha256(&entry_path)
                    .map(|base_sha| {
                        discover_compatible_adapters(
                            &search_dirs,
                            &base_sha,
                            Some(tokenizer_sha256),
                        )
                        .len()
                    })
                    .unwrap_or(0);
                let adapter_note = if adapter_count > 0 {
                    format!("    Fine-tuned: {}", adapter_count)
                } else {
                    String::new()
                };
                format!(
                    "{}    {}{}{}",
                    entry.name,
                    human_bytes(entry.size_bytes),
                    if entry.is_best { "    BEST" } else { "" },
                    adapter_note
                )
            })
            .collect::<Vec<_>>();
        let Some(checkpoint_index) = choose_inference_item(
            terminal,
            "INFERENCE PLAYGROUND · SELECT CHECKPOINT",
            &checkpoint_rows,
        )?
        else {
            return Ok(());
        };
        let chosen = ordered_checkpoints[checkpoint_index];
        selected_checkpoint_path = Some(run.path.join(&chosen.name));
        checkpoint_label = format!("{} / {}", run.label, chosen.name);
        selected_run_label = run.label.clone();
    }
    let checkpoint_path = selected_checkpoint_path.expect("checkpoint path was selected");

    terminal
        .draw(|frame| {
            let area = frame.area();
            frame.render_widget(Clear, area);
            frame.render_widget(
                Paragraph::new(format!("Loading {checkpoint_label} onto CUDA device 0...")).block(
                    Block::default()
                        .title(" OCTOX INFERENCE ")
                        .borders(Borders::ALL),
                ),
                area,
            );
        })
        .map_err(|e| e.to_string())?;
    let device = Device::cuda(0);
    let checkpoint =
        load_inference_checkpoint(&checkpoint_path, &device).map_err(|e| e.to_string())?;
    let tokenizer_path = Path::new(&settings.data).join("tokenizer.json");
    let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|e| e.to_string())?;
    if tokenizer.get_vocab_size(true) != checkpoint.run.vocab_size {
        return Err("dataset tokenizer vocabulary does not match checkpoint".into());
    }
    if checkpoint.run.pad_token_id != PAD_ID
        || tokenizer.token_to_id("<|octox_pad|>") != Some(PAD_ID)
        || tokenizer.token_to_id("<|octox_bos|>") != Some(BOS_ID)
        || tokenizer.token_to_id("<|octox_eos|>") != Some(EOS_ID)
    {
        return Err("dataset tokenizer special-token IDs do not match the checkpoint".into());
    }
    let mut loaded_adapter = None;
    let mut adapter_label = "none (base only)".to_owned();
    if let Some(candidate) = pre_selected_adapter {
        terminal
            .draw(|frame| {
                let area = frame.area();
                frame.render_widget(Clear, area);
                frame.render_widget(
                    Paragraph::new(format!(
                        "Loading LoRA adapter {} onto CUDA device 0...",
                        candidate.path.display()
                    ))
                    .block(
                        Block::default()
                            .title(" OCTOX INFERENCE ")
                            .borders(Borders::ALL),
                    ),
                    area,
                );
            })
            .map_err(|e| e.to_string())?;
        let (adapter, metadata) =
            load_adapter_for_checkpoint(&checkpoint, &candidate.path, &device)
                .map_err(|e| e.to_string())?;
        adapter_label = format!(
            "{} ({} params, step {})",
            candidate.path.display(),
            fmt(metadata.parameter_count as u64),
            candidate.step
        );
        loaded_adapter = Some(adapter.valid());
    }
    let mut transcript = format!(
        "Loaded {}\nRun: {}\nAdapter: {}\nModel tensors: {}\nGreedy decoding; max context: {} tokens.\n\n",
        checkpoint.checkpoint_identity,
        selected_run_label,
        adapter_label,
        checkpoint.model_parameter_tensor_count,
        checkpoint.run.sequence_length
    );
    let mut input = TextEditor::new("");
    let mut scroll_offset: u16 = 0;
    let mut auto_scroll = true;
    let mut last_max_scroll: usize = 0;
    let mut last_page_size: usize = 10;
    let mut prompt_format = if loaded_adapter.is_some() {
        PromptFormat::Auto
    } else {
        PromptFormat::Raw
    };
    let mut status = if loaded_adapter.is_some() {
        "Inference ready with base + LoRA adapter. Raw prompts are auto-formatted as Alpaca; F2 changes format."
            .to_string()
    } else {
        "Inference ready with base only (no adapter). Raw prompts are sent unchanged; F2 changes format."
            .to_string()
    };
    let _mouse_pause = MouseCapturePause::enter();
    let mut hits = ScreenHits::default();
    let mut focus = Focus::Content;
    loop {
        terminal
            .draw(|frame| {
                let (max_scroll, page_size) = transcript_scroll_bounds(frame.area(), &transcript);
                last_max_scroll = max_scroll;
                last_page_size = page_size;
                if auto_scroll {
                    scroll_offset = max_scroll.min(u16::MAX as usize) as u16;
                } else {
                    scroll_offset = (scroll_offset as usize)
                        .min(max_scroll)
                        .min(u16::MAX as usize) as u16;
                }
                hits = render_inference_playground(
                    frame,
                    &checkpoint_label,
                    &transcript,
                    &input,
                    &status,
                    prompt_format.label(),
                    scroll_offset,
                    auto_scroll,
                    focus,
                );
            })
            .map_err(|e| e.to_string())?;
        if !event::poll(Duration::from_millis(200)).map_err(|e| e.to_string())? {
            continue;
        }
        let event = event::read().map_err(|e| e.to_string())?;
        let key_code = if let Some((column, row)) = mouse_left_click(&event) {
            match hits.button_hit_at(column, row) {
                Some((button_index, "generate")) => {
                    focus = Focus::Button(button_index);
                    Some(KeyCode::Enter)
                }
                Some((button_index, "back")) => {
                    focus = Focus::Button(button_index);
                    Some(KeyCode::Esc)
                }
                _ => continue,
            }
        } else if let Some(delta) = mouse_wheel_delta(&event) {
            if delta < 0 {
                auto_scroll = false;
                scroll_offset = scroll_offset.saturating_sub(1);
            } else {
                let next = (scroll_offset as usize)
                    .saturating_add(1)
                    .min(last_max_scroll);
                scroll_offset = next.min(u16::MAX as usize) as u16;
                auto_scroll = next >= last_max_scroll;
            }
            continue;
        } else if let Event::Key(key) = event {
            if key.kind != KeyEventKind::Press {
                continue;
            }
            let button_count = hits.buttons.len();
            match key.code {
                KeyCode::Tab => {
                    focus = focus_next(focus, button_count, true);
                    continue;
                }
                KeyCode::BackTab => {
                    focus = focus_prev(focus, button_count, true);
                    continue;
                }
                KeyCode::Left if matches!(focus, Focus::Button(_)) => {
                    focus = focus_step_button(focus, button_count, -1);
                    continue;
                }
                KeyCode::Right if matches!(focus, Focus::Button(_)) => {
                    focus = focus_step_button(focus, button_count, 1);
                    continue;
                }
                KeyCode::Enter | KeyCode::Char(' ') if matches!(focus, Focus::Button(_)) => {
                    match focus_index(focus)
                        .and_then(|index| hits.buttons.get(index))
                        .map(|button| button.action)
                    {
                        Some("generate") => Some(KeyCode::Enter),
                        Some("back") => Some(KeyCode::Esc),
                        _ => continue,
                    }
                }
                KeyCode::Left if focus == Focus::Content => {
                    input.left();
                    continue;
                }
                KeyCode::Right if focus == Focus::Content => {
                    input.right();
                    continue;
                }
                KeyCode::Home if focus == Focus::Content => {
                    input.home();
                    continue;
                }
                KeyCode::End if focus == Focus::Content => {
                    input.end();
                    continue;
                }
                KeyCode::Backspace if focus == Focus::Content => {
                    input.backspace();
                    continue;
                }
                KeyCode::Delete if focus == Focus::Content => {
                    input.delete();
                    continue;
                }
                KeyCode::Char('u') | KeyCode::Char('U')
                    if focus == Focus::Content
                        && key.modifiers.contains(KeyModifiers::CONTROL) =>
                {
                    input.clear();
                    continue;
                }
                KeyCode::Char('w') | KeyCode::Char('W')
                    if focus == Focus::Content
                        && key.modifiers.contains(KeyModifiers::CONTROL) =>
                {
                    input.delete_word_back();
                    continue;
                }
                KeyCode::Char(ch)
                    if focus == Focus::Content
                        && !key.modifiers.contains(KeyModifiers::CONTROL) =>
                {
                    input.insert(ch);
                    continue;
                }
                KeyCode::Backspace if focus != Focus::Content => continue,
                other => Some(other),
            }
        } else {
            continue;
        };
        let Some(key_code) = key_code else {
            continue;
        };
        match key_code {
            KeyCode::Esc => break,
            KeyCode::F(2) => {
                prompt_format = prompt_format.next();
                status = format!("Prompt format: {}.", prompt_format.label());
            }
            KeyCode::Up => {
                auto_scroll = false;
                scroll_offset = scroll_offset.saturating_sub(1);
            }
            KeyCode::Down => {
                let next = (scroll_offset as usize)
                    .saturating_add(1)
                    .min(last_max_scroll);
                scroll_offset = next.min(u16::MAX as usize) as u16;
                auto_scroll = next >= last_max_scroll;
            }
            KeyCode::PageUp => {
                auto_scroll = false;
                scroll_offset = (scroll_offset as usize)
                    .saturating_sub(last_page_size.max(1))
                    .min(u16::MAX as usize) as u16;
            }
            KeyCode::PageDown => {
                let next = (scroll_offset as usize)
                    .saturating_add(last_page_size.max(1))
                    .min(last_max_scroll);
                scroll_offset = next.min(u16::MAX as usize) as u16;
                auto_scroll = next >= last_max_scroll;
            }
            KeyCode::Home => {
                auto_scroll = false;
                scroll_offset = 0;
            }
            KeyCode::End => {
                auto_scroll = true;
                scroll_offset = last_max_scroll.min(u16::MAX as usize) as u16;
            }
            KeyCode::Enter => {
                let raw_prompt = input.text().trim().to_owned();
                if raw_prompt.is_empty() {
                    continue;
                }
                input.clear();
                let (prompt, template) = format_inference_prompt(&raw_prompt, prompt_format);
                let encoding = tokenizer
                    .encode(prompt.as_str(), false)
                    .map_err(|e| e.to_string())?;
                let available = checkpoint
                    .run
                    .sequence_length
                    .saturating_sub(encoding.len().saturating_add(1));
                if available == 0 {
                    status = format!(
                        "Prompt is too long for the {}-token context ({}).",
                        checkpoint.run.sequence_length,
                        template.label()
                    );
                    continue;
                }
                let max_new_tokens = available.min(192);
                let code_mode = code_mode_enabled(&raw_prompt, &prompt, template);
                status = format!(
                    "Generating up to {max_new_tokens} tokens ({} format)...",
                    template.label()
                );
                auto_scroll = true;
                terminal
                    .draw(|frame| {
                        let (max_scroll, page_size) =
                            transcript_scroll_bounds(frame.area(), &transcript);
                        last_max_scroll = max_scroll;
                        last_page_size = page_size;
                        scroll_offset = max_scroll.min(u16::MAX as usize) as u16;
                        let _ = render_inference_playground(
                            frame,
                            &checkpoint_label,
                            &transcript,
                            &input,
                            &status,
                            prompt_format.label(),
                            scroll_offset,
                            auto_scroll,
                            focus,
                        );
                    })
                    .map_err(|e| e.to_string())?;
                match greedy_generate_with_adapter_and_options(
                    &checkpoint.model,
                    loaded_adapter.as_ref(),
                    &tokenizer,
                    &prompt,
                    max_new_tokens,
                    checkpoint.run.sequence_length,
                    PAD_ID,
                    BOS_ID,
                    EOS_ID,
                    &device,
                    StopOptions { code_mode },
                ) {
                    Ok(generation) => {
                        transcript.push_str("PROMPT\n");
                        transcript.push_str(prompt.trim_end());
                        transcript.push_str("\n\nGENERATION\n");
                        transcript.push_str(&generation.text);
                        transcript.push_str(&format!(
                            "\n\n[stop: {}]\n\n",
                            generation.stop_reason.as_str()
                        ));
                        auto_scroll = true;
                        status = format!(
                            "Generated {} tokens ({} format, stop_reason={}).",
                            generation.token_ids.len(),
                            template.label(),
                            generation.stop_reason.as_str()
                        );
                    }
                    Err(error) => status = format!("Generation failed: {error}"),
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn sft_settings_path() -> PathBuf {
    Path::new("target").join("octox_tui_sft.json")
}

fn load_sft_settings(main: &Settings) -> SftSettings {
    if let Ok(raw) = fs::read_to_string(sft_settings_path()) {
        if let Ok(settings) = serde_json::from_str::<SftSettings>(&raw) {
            return settings;
        }
    }
    let mut settings = SftSettings::default();
    if !main.output.trim().is_empty() {
        settings.base_checkpoint = main.output.trim().to_owned();
        settings.output = format!("{}_sft", main.output.trim());
    }
    let tokenizer = Path::new(&main.data).join("tokenizer.json");
    if tokenizer.is_file() {
        settings.tokenizer = tokenizer.display().to_string();
    }
    settings
}

fn save_sft_settings(settings: &SftSettings) -> Result<(), String> {
    fs::create_dir_all("target").map_err(|e| e.to_string())?;
    let bytes = serde_json::to_vec_pretty(settings).map_err(|e| e.to_string())?;
    fs::write(sft_settings_path(), bytes).map_err(|e| e.to_string())
}

fn sft_setting_rows(settings: &SftSettings) -> Vec<(&'static str, String)> {
    vec![
        ("Base checkpoint", settings.base_checkpoint.clone()),
        ("Tokenizer", settings.tokenizer.clone()),
        ("Training JSONL", settings.data.clone()),
        ("Validation JSONL", settings.validation_data.clone()),
        ("Validation every", settings.validation_interval.to_string()),
        (
            "Validation batches",
            if settings.validation_batches == 0 {
                "Full split".into()
            } else {
                settings.validation_batches.to_string()
            },
        ),
        ("Output directory", settings.output.clone()),
        ("Resume adapter", settings.resume.clone()),
        ("Max steps", settings.max_steps.to_string()),
        ("Epochs", settings.epochs.to_string()),
        (
            "Early stop patience",
            settings.early_stop_patience.to_string(),
        ),
        ("Batch size", settings.batch_size.to_string()),
        ("Max sequence length", settings.max_seq_len.to_string()),
        ("Learning rate", settings.learning_rate.to_string()),
        ("Weight decay", settings.weight_decay.to_string()),
        ("Beta2", settings.beta_2.to_string()),
        ("Gradient clip", settings.grad_clip.to_string()),
        ("Random seed", settings.seed.to_string()),
        ("Save every", settings.save_every.to_string()),
        ("Log every", settings.log_every.to_string()),
        ("LoRA rank", settings.lora_rank.to_string()),
        ("LoRA alpha", settings.lora_alpha.to_string()),
        ("LoRA dropout", settings.lora_dropout.to_string()),
        ("LoRA targets", settings.lora_targets.clone()),
        ("LoRA layers", settings.lora_layers.clone()),
        ("MoE aux-loss", settings.moe_aux_loss.to_string()),
        (
            "Micro-batch",
            if settings.micro_batch_size == 0 {
                "Auto".into()
            } else {
                settings.micro_batch_size.to_string()
            },
        ),
        (
            "Gradient checkpointing",
            settings.gradient_checkpointing.to_string(),
        ),
        ("DPO preferences JSONL", settings.dpo_data.clone()),
        ("DPO output directory", settings.dpo_output.clone()),
        (
            "DPO init adapter",
            if settings.dpo_init_adapter.trim().is_empty() {
                "Auto (latest SFT adapter)".into()
            } else {
                settings.dpo_init_adapter.clone()
            },
        ),
        ("DPO max steps", settings.dpo_max_steps.to_string()),
        ("DPO resume", settings.dpo_resume.clone()),
        ("DPO batch size", settings.dpo_batch_size.to_string()),
        (
            "DPO max sequence length",
            if settings.dpo_max_seq_len == 0 {
                "Model max".into()
            } else {
                settings.dpo_max_seq_len.to_string()
            },
        ),
        ("DPO learning rate", settings.dpo_learning_rate.to_string()),
        ("DPO beta", settings.dpo_beta.to_string()),
        ("DPO save every", settings.dpo_save_every.to_string()),
        ("DPO log every", settings.dpo_log_every.to_string()),
        ("DPO epochs", settings.dpo_epochs.to_string()),
        (
            "DPO early stop patience",
            settings.dpo_early_stop_patience.to_string(),
        ),
        (
            "DPO validation JSONL",
            settings.dpo_validation_data.clone(),
        ),
        (
            "DPO validation every",
            settings.dpo_validation_interval.to_string(),
        ),
        (
            "DPO validation batches",
            if settings.dpo_validation_batches == 0 {
                "Full split".into()
            } else {
                settings.dpo_validation_batches.to_string()
            },
        ),
    ]
}

fn sft_setting_groups() -> [SettingsGroup; 4] {
    [
        SettingsGroup {
            title: "Data & Paths",
            summary: "Base checkpoint, tokenizer, JSONL files, output, resume",
            indices: &[0, 1, 2, 3, 6, 7],
        },
        SettingsGroup {
            title: "Training",
            summary: "Steps, epochs, early stop, batch, sequence, optimizer, validation, saving",
            indices: &[4, 5, 8, 9, 10, 11, 26, 27, 12, 13, 14, 25, 15, 16, 17, 18, 19],
        },
        SettingsGroup {
            title: "LoRA",
            summary: "Shared rank, alpha, dropout, target projections and layers",
            indices: &[20, 21, 22, 23, 24],
        },
        SettingsGroup {
            title: "DPO",
            summary: "Preferences, SFT adapter chain, beta, epochs, validation and output",
            indices: &[
                28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43,
            ],
        },
    ]
}

fn sft_setting_help(index: usize) -> SettingHelp {
    let (description, expected) = match index {
        0 => (
            "Base training run / checkpoint directory the LoRA adapter is attached to.",
            "Directory with run.json, e.g. target/octox_run",
        ),
        1 => (
            "Tokenizer JSON file matching the base checkpoint.",
            "Path to tokenizer.json",
        ),
        2 => (
            "Instruction/response training file in JSONL format.",
            "Path to .jsonl, e.g. data/sft_train.jsonl",
        ),
        3 => (
            "Optional validation JSONL file; leave empty to skip validation.",
            "Path to .jsonl or empty",
        ),
        4 => (
            "Run SFT validation every N optimizer steps.",
            "Positive integer steps, e.g. 100",
        ),
        5 => (
            "Number of validation batches; 0 evaluates the full split.",
            "Integer >= 0 (0 = full split)",
        ),
        6 => (
            "Folder where SFT adapters, logs and summaries are saved.",
            "Directory path, e.g. target/octox_sft",
        ),
        7 => (
            "Optional adapter directory to continue training from.",
            "Path to adapter-NNNNNN or empty",
        ),
        8 => (
            "Total number of optimizer steps when Epochs is 0; ignored when Epochs > 0.",
            "Positive integer, e.g. 100",
        ),
        9 => (
            "Train for this many dataset epochs (including the final partial batch); >0 overrides Max steps and sets steps = epochs * ceil(records / batch).",
            "Integer >= 0 (0 = use Max steps)",
        ),
        10 => (
            "Stop early after N validations without best-loss improvement; requires Validation JSONL.",
            "Integer >= 0 (0 = off)",
        ),
        11 => (
            "Effective batch size; micro-batches are accumulated to this before each optimizer step.",
            "Positive integer, e.g. 4",
        ),
        12 => (
            "Maximum tokens per training example; 0 uses the base model sequence length.",
            "Integer 0 or 3..=model max, e.g. 0 or 512",
        ),
        13 => (
            "Peak AdamW learning rate for the LoRA adapter.",
            "Positive decimal, e.g. 0.0002",
        ),
        14 => (
            "AdamW weight decay applied to LoRA parameters.",
            "Non-negative decimal, e.g. 0.0",
        ),
        15 => (
            "AdamW second-moment decay (beta2).",
            "Decimal between 0 and 1, e.g. 0.999",
        ),
        16 => (
            "Global gradient norm clipping threshold.",
            "Positive decimal, e.g. 1.0",
        ),
        17 => (
            "Seed for sampling and adapter initialization.",
            "Unsigned integer, e.g. 42",
        ),
        18 => (
            "Save a new adapter checkpoint every N optimizer steps.",
            "Positive integer, e.g. 100",
        ),
        19 => (
            "Append a metrics row every N optimizer steps.",
            "Positive integer, e.g. 10",
        ),
        20 => (
            "Low-rank dimension of the LoRA adapter.",
            "Positive integer, e.g. 8",
        ),
        21 => (
            "LoRA scaling numerator (applied scale is alpha / rank).",
            "Non-negative decimal, e.g. 16.0",
        ),
        22 => (
            "Dropout probability applied to LoRA activations.",
            "Decimal in [0,1), e.g. 0.05",
        ),
        23 => (
            "Projection names to adapt: all, or comma-separated names.",
            "Text: all or qkv,o,ffn_up,ffn_down",
        ),
        24 => (
            "Layer indices to adapt: all, or comma-separated indices.",
            "Text: all or 0,1,2,3",
        ),
        25 => (
            "Auxiliary load-balancing loss coefficient for MoE layers in the base model (0.0 disables it).",
            "Non-negative decimal, e.g. 0.0 or 0.01",
        ),
        26 => (
            "Examples processed per forward/backward micro-batch; 0 selects automatically up to Batch size.",
            "Integer 0..=Batch size (0 = auto)",
        ),
        27 => (
            "Recompute layer activations during backward to reduce VRAM at the cost of speed.",
            "true/false (or on/off)",
        ),
        28 => (
            "Preference JSONL for DPO with prompt, chosen and rejected fields.",
            "Path to .jsonl, e.g. data/dpo_preferences.jsonl",
        ),
        29 => (
            "Folder where DPO checkpoints, metrics and dpo_run.json are saved.",
            "Directory path, e.g. target/octox_sft_dpo",
        ),
        30 => (
            "Initial LoRA adapter for DPO training; leave blank to use the latest adapter from the SFT output directory. It also becomes the frozen DPO reference.",
            "Path to adapter-NNNNNN or empty for latest SFT adapter",
        ),
        31 => (
            "Total optimizer steps for this DPO run when Epochs is 0; ignored when Epochs > 0.",
            "Positive integer, e.g. 100",
        ),
        32 => (
            "Optional dpo-NNNNNN directory to resume DPO training from.",
            "Path to dpo-NNNNNN or empty",
        ),
        33 => (
            "Preference pairs per DPO optimizer step.",
            "Positive integer, e.g. 4",
        ),
        34 => (
            "Maximum tokens per preference pair; 0 uses the base model sequence length.",
            "Integer 0 or 3..=model max, e.g. 0 or 512",
        ),
        35 => (
            "AdamW learning rate for DPO.",
            "Positive decimal, e.g. 0.00005",
        ),
        36 => (
            "DPO temperature beta (higher keeps policy closer to the reference).",
            "Positive decimal, e.g. 0.1",
        ),
        37 => (
            "Save a DPO checkpoint every N optimizer steps; latest two are kept.",
            "Positive integer, e.g. 50",
        ),
        38 => (
            "Append a DPO metrics row every N optimizer steps.",
            "Positive integer, e.g. 1",
        ),
        39 => (
            "Train DPO for this many full preference epochs; >0 overrides DPO max steps.",
            "Integer >= 0 (0 = use DPO max steps)",
        ),
        40 => (
            "Stop DPO early after N validations without best-loss improvement; requires DPO validation JSONL.",
            "Integer >= 0 (0 = off)",
        ),
        41 => (
            "Optional preference JSONL for DPO validation; leave empty to skip validation.",
            "Path to .jsonl or empty",
        ),
        42 => (
            "Run DPO validation every N optimizer steps (also at epoch end and final step).",
            "Positive integer, e.g. 100",
        ),
        43 => (
            "Number of DPO validation batches; 0 evaluates the full validation split.",
            "Integer >= 0 (0 = full split)",
        ),
        _ => ("No description available.", "Enter a valid value"),
    };
    SettingHelp {
        description,
        expected,
    }
}

#[derive(Clone, Debug)]
struct TextEditor {
    chars: Vec<char>,
    cursor: usize,
}

impl TextEditor {
    fn new(text: &str) -> Self {
        let chars: Vec<char> = text.chars().collect();
        let cursor = chars.len();
        Self { chars, cursor }
    }

    fn text(&self) -> String {
        self.chars.iter().collect()
    }

    fn insert(&mut self, ch: char) {
        self.chars.insert(self.cursor, ch);
        self.cursor += 1;
    }

    fn backspace(&mut self) {
        if self.cursor > 0 {
            self.chars.remove(self.cursor - 1);
            self.cursor -= 1;
        }
    }

    fn delete(&mut self) {
        if self.cursor < self.chars.len() {
            self.chars.remove(self.cursor);
        }
    }

    fn left(&mut self) {
        self.cursor = self.cursor.saturating_sub(1);
    }

    fn right(&mut self) {
        self.cursor = (self.cursor + 1).min(self.chars.len());
    }

    fn home(&mut self) {
        self.cursor = 0;
    }

    fn end(&mut self) {
        self.cursor = self.chars.len();
    }

    fn clear(&mut self) {
        self.chars.clear();
        self.cursor = 0;
    }

    fn delete_word_back(&mut self) {
        while self.cursor > 0 && self.chars[self.cursor - 1].is_whitespace() {
            self.chars.remove(self.cursor - 1);
            self.cursor -= 1;
        }
        while self.cursor > 0 && !self.chars[self.cursor - 1].is_whitespace() {
            self.chars.remove(self.cursor - 1);
            self.cursor -= 1;
        }
    }
}

fn edit_value_modal(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    label: &str,
    initial: &str,
    expected: &str,
) -> io::Result<Option<String>> {
    let mut editor = TextEditor::new(initial);
    let mut hits = ScreenHits::default();
    let mut focus = Focus::Content;
    terminal.show_cursor()?;
    let result = (|| -> io::Result<Option<String>> {
        loop {
            terminal.draw(|frame| {
                let area = centered_rect(78, 11, frame.area());
                frame.render_widget(Clear, area);
                let block = Block::default()
                    .title(Span::styled(
                        format!(" Edit {label} "),
                        Style::default()
                            .fg(ACCENT_RED_BRIGHT)
                            .add_modifier(Modifier::BOLD),
                    ))
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(if focus == Focus::Content {
                        ACCENT_RED_BRIGHT
                    } else {
                        ACCENT_RED
                    }))
                    .style(Style::default().fg(FG_WHITE));
                let inner = block.inner(area);
                frame.render_widget(block, area);
                let chunks = Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([
                        Constraint::Length(1),
                        Constraint::Min(2),
                        Constraint::Length(3),
                    ])
                    .split(inner);
                let width = chunks[0].width.max(1) as usize;
                let scroll = (editor.cursor + 1).saturating_sub(width);
                let visible: String = editor
                    .chars
                    .iter()
                    .skip(scroll)
                    .take(width)
                    .collect();
                frame.render_widget(
                    Paragraph::new(Line::from(Span::styled(
                        visible,
                        Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
                    ))),
                    chunks[0],
                );
                frame.render_widget(
                    Paragraph::new(vec![
                        Line::from(vec![
                            Span::styled("Expected: ", Style::default().fg(ACCENT_RED_BRIGHT)),
                            Span::styled(expected, Style::default().fg(FG_GRAY)),
                        ]),
                        Line::from(Span::styled(
                            "←/→ Move cursor  Home/End  Backspace/Delete  Ctrl+W delete word  Enter Apply  Esc Cancel",
                            Style::default().fg(FG_MUTED),
                        )),
                    ])
                    .wrap(Wrap { trim: false }),
                    chunks[1],
                );
                if focus == Focus::Content {
                    let cursor_x = chunks[0]
                        .x
                        .saturating_add((editor.cursor - scroll).min(width.saturating_sub(1)) as u16);
                    frame.set_cursor_position((cursor_x, chunks[0].y));
                }
                hits.buttons = render_button_bar(
                    frame,
                    chunks[2],
                    &[("apply", "Apply (Enter)"), ("cancel", "Cancel (Esc)")],
                    focus_index(focus),
                );
            })?;
            let event = event::read()?;
            if let Some((column, row)) = mouse_left_click(&event) {
                if let Some((button_index, action)) = hits.button_hit_at(column, row) {
                    focus = Focus::Button(button_index);
                    match action {
                        "apply" => return Ok(Some(editor.text())),
                        "cancel" => return Ok(None),
                        _ => {}
                    }
                }
                continue;
            }
            let Event::Key(key) = event else {
                continue;
            };
            if key.kind != KeyEventKind::Press {
                continue;
            }
            let button_count = hits.buttons.len();
            match key.code {
                KeyCode::Tab => {
                    focus = focus_next(focus, button_count, true);
                }
                KeyCode::BackTab => {
                    focus = focus_prev(focus, button_count, true);
                }
                KeyCode::Left if matches!(focus, Focus::Button(_)) => {
                    focus = focus_step_button(focus, button_count, -1);
                }
                KeyCode::Right if matches!(focus, Focus::Button(_)) => {
                    focus = focus_step_button(focus, button_count, 1);
                }
                KeyCode::Enter | KeyCode::Char(' ') if matches!(focus, Focus::Button(_)) => {
                    match focus_index(focus)
                        .and_then(|index| hits.buttons.get(index))
                        .map(|button| button.action)
                    {
                        Some("apply") => return Ok(Some(editor.text())),
                        Some("cancel") => return Ok(None),
                        _ => {}
                    }
                }
                KeyCode::Esc => return Ok(None),
                KeyCode::Enter => return Ok(Some(editor.text())),
                KeyCode::Left if focus == Focus::Content => editor.left(),
                KeyCode::Right if focus == Focus::Content => editor.right(),
                KeyCode::Home if focus == Focus::Content => editor.home(),
                KeyCode::End if focus == Focus::Content => editor.end(),
                KeyCode::Backspace if focus == Focus::Content => editor.backspace(),
                KeyCode::Delete if focus == Focus::Content => editor.delete(),
                KeyCode::Char('u') | KeyCode::Char('U')
                    if focus == Focus::Content && key.modifiers.contains(KeyModifiers::CONTROL) =>
                {
                    editor.clear();
                }
                KeyCode::Char('w') | KeyCode::Char('W')
                    if focus == Focus::Content && key.modifiers.contains(KeyModifiers::CONTROL) =>
                {
                    editor.delete_word_back();
                }
                KeyCode::Char(ch)
                    if focus == Focus::Content
                        && !key.modifiers.contains(KeyModifiers::CONTROL) =>
                {
                    editor.insert(ch);
                }
                _ => {}
            }
        }
    })();
    let _ = terminal.hide_cursor();
    result
}
fn validate_lora_values(settings: &SftSettings) -> Result<(), String> {
    if settings.lora_rank == 0 {
        return Err("LoRA rank must be positive".into());
    }
    if !settings.lora_alpha.is_finite() || settings.lora_alpha < 0.0 {
        return Err("LoRA alpha must be finite and nonnegative".into());
    }
    if !settings.lora_dropout.is_finite() || !(0.0..1.0).contains(&settings.lora_dropout) {
        return Err("LoRA dropout must be in [0, 1)".into());
    }
    if settings.lora_targets.trim().is_empty() {
        return Err("LoRA targets cannot be empty".into());
    }
    LoraConfig::parse_targets(&[settings.lora_targets.trim().to_owned()])?;
    let lora_layers = settings.lora_layers.trim();
    if lora_layers.is_empty() {
        return Err("LoRA layers cannot be empty; use 'all' for all layers".into());
    }
    if !lora_layers.eq_ignore_ascii_case("all") {
        LoraConfig::parse_layers(lora_layers)?;
    }
    Ok(())
}

fn validate_sft_values(settings: &SftSettings) -> Result<(), String> {
    if settings.validation_interval == 0 {
        return Err("Validation every must be positive".into());
    }
    if settings.max_steps == 0 && settings.epochs == 0 {
        return Err("either Max steps or Epochs must be positive".into());
    }
    if settings.early_stop_patience > 0 && settings.validation_data.trim().is_empty() {
        return Err("Early stop patience requires Validation JSONL".into());
    }
    if settings.batch_size == 0 {
        return Err("Batch size must be positive".into());
    }
    if settings.micro_batch_size > settings.batch_size {
        return Err(format!(
            "Micro-batch must be 0 (auto) or at most Batch size ({})",
            settings.batch_size
        ));
    }
    if settings.max_seq_len != 0 && settings.max_seq_len < 3 {
        return Err("Max sequence length must be 0 (model default) or at least 3".into());
    }
    if !settings.learning_rate.is_finite() || settings.learning_rate <= 0.0 {
        return Err("Learning rate must be finite and positive".into());
    }
    if !settings.weight_decay.is_finite() || settings.weight_decay < 0.0 {
        return Err("Weight decay must be finite and nonnegative".into());
    }
    if !settings.beta_2.is_finite() || !(0.0..1.0).contains(&settings.beta_2) {
        return Err("Beta2 must be in [0, 1)".into());
    }
    if !settings.grad_clip.is_finite() || settings.grad_clip <= 0.0 {
        return Err("Gradient clip must be finite and positive".into());
    }
    if settings.save_every == 0 || settings.log_every == 0 {
        return Err("Save every and Log every must be positive".into());
    }
    if !settings.moe_aux_loss.is_finite() || settings.moe_aux_loss < 0.0 {
        return Err("MoE aux-loss must be finite and nonnegative".into());
    }
    validate_lora_values(settings)
}

fn validate_dpo_values(settings: &SftSettings) -> Result<(), String> {
    if settings.dpo_max_steps == 0 && settings.dpo_epochs == 0 {
        return Err("either DPO max steps or DPO epochs must be positive".into());
    }
    if settings.dpo_batch_size == 0 {
        return Err("DPO batch size must be positive".into());
    }
    if settings.dpo_validation_interval == 0 {
        return Err("DPO validation every must be positive".into());
    }
    if settings.dpo_early_stop_patience > 0 && settings.dpo_validation_data.trim().is_empty() {
        return Err("DPO early stop patience requires DPO validation JSONL".into());
    }
    if settings.dpo_max_seq_len != 0 && settings.dpo_max_seq_len < 3 {
        return Err("DPO max sequence length must be 0 (model default) or at least 3".into());
    }
    if !settings.dpo_learning_rate.is_finite() || settings.dpo_learning_rate <= 0.0 {
        return Err("DPO learning rate must be finite and positive".into());
    }
    if !settings.dpo_beta.is_finite() || settings.dpo_beta <= 0.0 {
        return Err("DPO beta must be finite and positive".into());
    }
    if settings.dpo_save_every == 0 || settings.dpo_log_every == 0 {
        return Err("DPO save every and log every must be positive".into());
    }
    Ok(())
}

fn validate_sft_settings(settings: &SftSettings) -> Result<(), String> {
    if settings.base_checkpoint.trim().is_empty() {
        return Err("set Base checkpoint first".into());
    }
    if settings.tokenizer.trim().is_empty() {
        return Err("set Tokenizer first".into());
    }
    if settings.data.trim().is_empty() {
        return Err("set Training JSONL first".into());
    }
    if settings.output.trim().is_empty() {
        return Err("set Output directory first".into());
    }
    validate_sft_values(settings)
}

fn validate_dpo_settings(settings: &SftSettings) -> Result<(), String> {
    if settings.base_checkpoint.trim().is_empty() {
        return Err("set Base checkpoint first".into());
    }
    if settings.tokenizer.trim().is_empty() {
        return Err("set Tokenizer first".into());
    }
    if settings.dpo_data.trim().is_empty() {
        return Err("set DPO preferences JSONL first".into());
    }
    if settings.dpo_output.trim().is_empty() {
        return Err("set DPO output directory first".into());
    }
    validate_dpo_values(settings)?;
    validate_lora_values(settings)
}

fn sft_lora_config(settings: &SftSettings) -> Result<LoraConfig, String> {
    let lora = LoraConfig {
        rank: settings.lora_rank,
        alpha: settings.lora_alpha,
        dropout: settings.lora_dropout,
        target_modules: LoraConfig::parse_targets(&[settings.lora_targets.trim().to_owned()])?,
        target_layers: if settings.lora_layers.trim().eq_ignore_ascii_case("all") {
            None
        } else {
            Some(LoraConfig::parse_layers(settings.lora_layers.trim())?)
        },
    };
    lora.validate()?;
    Ok(lora)
}

fn apply_sft_setting_value(
    settings: &mut SftSettings,
    index: usize,
    trimmed: &str,
) -> Result<(), String> {
    let mut candidate = settings.clone();
    let parse_usize = |name: &str| -> Result<usize, String> {
        trimmed
            .parse::<usize>()
            .map_err(|_| format!("{name} must be a non-negative integer, got '{trimmed}'."))
    };
    let parse_f64 = |name: &str| -> Result<f64, String> {
        trimmed
            .parse::<f64>()
            .map_err(|_| format!("{name} must be a decimal number, got '{trimmed}'."))
    };
    let parse_f32 = |name: &str| -> Result<f32, String> {
        trimmed
            .parse::<f32>()
            .map_err(|_| format!("{name} must be a decimal number, got '{trimmed}'."))
    };
    match index {
        0 => {
            if trimmed.is_empty() {
                return Err("Base checkpoint cannot be empty.".into());
            }
            candidate.base_checkpoint = trimmed.to_owned();
        }
        1 => {
            if trimmed.is_empty() {
                return Err("Tokenizer cannot be empty.".into());
            }
            candidate.tokenizer = trimmed.to_owned();
        }
        2 => {
            if trimmed.is_empty() {
                return Err("Training JSONL cannot be empty.".into());
            }
            candidate.data = trimmed.to_owned();
        }
        3 => candidate.validation_data = trimmed.to_owned(),
        4 => candidate.validation_interval = parse_usize("Validation every")?,
        5 => candidate.validation_batches = parse_usize("Validation batches")?,
        6 => {
            if trimmed.is_empty() {
                return Err("Output directory cannot be empty.".into());
            }
            candidate.output = trimmed.to_owned();
        }
        7 => candidate.resume = trimmed.to_owned(),
        8 => candidate.max_steps = parse_usize("Max steps")?,
        9 => candidate.epochs = parse_usize("Epochs")?,
        10 => candidate.early_stop_patience = parse_usize("Early stop patience")?,
        11 => candidate.batch_size = parse_usize("Batch size")?,
        12 => candidate.max_seq_len = parse_usize("Max sequence length")?,
        13 => candidate.learning_rate = parse_f64("Learning rate")?,
        14 => candidate.weight_decay = parse_f32("Weight decay")?,
        15 => candidate.beta_2 = parse_f32("Beta2")?,
        16 => candidate.grad_clip = parse_f32("Gradient clip")?,
        17 => {
            candidate.seed = trimmed.parse::<u64>().map_err(|_| {
                format!("Random seed must be a non-negative integer, got '{trimmed}'.")
            })?
        }
        18 => candidate.save_every = parse_usize("Save every")?,
        19 => candidate.log_every = parse_usize("Log every")?,
        20 => candidate.lora_rank = parse_usize("LoRA rank")?,
        21 => candidate.lora_alpha = parse_f32("LoRA alpha")?,
        22 => candidate.lora_dropout = parse_f64("LoRA dropout")?,
        23 => {
            if trimmed.is_empty() {
                return Err("LoRA targets cannot be empty.".into());
            }
            candidate.lora_targets = trimmed.to_owned();
        }
        24 => {
            if trimmed.is_empty() {
                return Err("LoRA layers cannot be empty; use 'all' for all layers.".into());
            }
            candidate.lora_layers = trimmed.to_owned();
        }
        25 => candidate.moe_aux_loss = parse_f32("MoE aux-loss")?,
        26 => candidate.micro_batch_size = parse_usize("Micro-batch")?,
        27 => {
            candidate.gradient_checkpointing = match trimmed.to_ascii_lowercase().as_str() {
                "true" | "on" | "yes" | "1" => true,
                "false" | "off" | "no" | "0" => false,
                _ => {
                    return Err(
                        "Gradient checkpointing must be true/false (or on/off).".into()
                    );
                }
            }
        }
        28 => {
            if trimmed.is_empty() {
                return Err("DPO preferences JSONL cannot be empty.".into());
            }
            candidate.dpo_data = trimmed.to_owned();
        }
        29 => {
            if trimmed.is_empty() {
                return Err("DPO output directory cannot be empty.".into());
            }
            candidate.dpo_output = trimmed.to_owned();
        }
        30 => candidate.dpo_init_adapter = trimmed.to_owned(),
        31 => candidate.dpo_max_steps = parse_usize("DPO max steps")?,
        32 => candidate.dpo_resume = trimmed.to_owned(),
        33 => candidate.dpo_batch_size = parse_usize("DPO batch size")?,
        34 => candidate.dpo_max_seq_len = parse_usize("DPO max sequence length")?,
        35 => candidate.dpo_learning_rate = parse_f64("DPO learning rate")?,
        36 => candidate.dpo_beta = parse_f32("DPO beta")?,
        37 => candidate.dpo_save_every = parse_usize("DPO save every")?,
        38 => candidate.dpo_log_every = parse_usize("DPO log every")?,
        39 => candidate.dpo_epochs = parse_usize("DPO epochs")?,
        40 => {
            candidate.dpo_early_stop_patience = parse_usize("DPO early stop patience")?
        }
        41 => candidate.dpo_validation_data = trimmed.to_owned(),
        42 => candidate.dpo_validation_interval = parse_usize("DPO validation every")?,
        43 => candidate.dpo_validation_batches = parse_usize("DPO validation batches")?,
        _ => return Err("This setting is not editable.".into()),
    }
    if index >= 28 {
        validate_dpo_values(&candidate)?;
        validate_lora_values(&candidate)?;
    } else {
        validate_sft_values(&candidate)?;
    }
    *settings = candidate;
    Ok(())
}

fn edit_sft_setting(
    settings: &mut SftSettings,
    index: usize,
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
) -> Result<Option<String>, String> {
    let rows = sft_setting_rows(settings);
    let Some((label, current)) = rows.get(index) else {
        return Ok(None);
    };
    let current = if (matches!(index, 5) && settings.validation_batches == 0)
        || (matches!(index, 26) && settings.micro_batch_size == 0)
        || (matches!(index, 34) && settings.dpo_max_seq_len == 0)
        || (matches!(index, 43) && settings.dpo_validation_batches == 0)
    {
        "0".to_owned()
    } else if matches!(index, 30) && settings.dpo_init_adapter.trim().is_empty() {
        String::new()
    } else {
        current.clone()
    };
    let help = sft_setting_help(index);
    let Some(value) = edit_value_modal(
        terminal,
        &format!("Post-training · {label}"),
        &current,
        help.expected,
    )
    .map_err(|error| error.to_string())?
    else {
        return Ok(None);
    };
    apply_sft_setting_value(settings, index, value.trim())?;
    Ok(Some("Setting saved.".into()))
}

fn sft_cli_args(settings: &SftSettings) -> Result<Vec<String>, String> {
    validate_sft_settings(settings)?;
    let base_checkpoint = settings.base_checkpoint.trim().to_owned();
    let tokenizer = settings.tokenizer.trim().to_owned();
    let data = settings.data.trim().to_owned();
    let output = settings.output.trim().to_owned();

    let mut args = vec![
        "sft".to_owned(),
        "--base-checkpoint".to_owned(),
        base_checkpoint,
        "--tokenizer".to_owned(),
        tokenizer,
        "--data".to_owned(),
        data,
        "--output".to_owned(),
        output,
        "--max-steps".to_owned(),
        settings.max_steps.to_string(),
        "--epochs".to_owned(),
        settings.epochs.to_string(),
        "--early-stop-patience".to_owned(),
        settings.early_stop_patience.to_string(),
        "--batch-size".to_owned(),
        settings.batch_size.to_string(),
        "--micro-batch-size".to_owned(),
        settings.micro_batch_size.to_string(),
        if settings.gradient_checkpointing {
            "--gradient-checkpointing".to_owned()
        } else {
            "--no-gradient-checkpointing".to_owned()
        },
        "--max-seq-len".to_owned(),
        settings.max_seq_len.to_string(),
        "--learning-rate".to_owned(),
        settings.learning_rate.to_string(),
        "--weight-decay".to_owned(),
        settings.weight_decay.to_string(),
        "--beta-2".to_owned(),
        settings.beta_2.to_string(),
        "--grad-clip".to_owned(),
        settings.grad_clip.to_string(),
        "--moe-aux-loss".to_owned(),
        settings.moe_aux_loss.to_string(),
        "--seed".to_owned(),
        settings.seed.to_string(),
        "--save-every".to_owned(),
        settings.save_every.to_string(),
        "--log-every".to_owned(),
        settings.log_every.to_string(),
        "--validation-interval".to_owned(),
        settings.validation_interval.to_string(),
        "--validation-batches".to_owned(),
        settings.validation_batches.to_string(),
        "--lora-rank".to_owned(),
        settings.lora_rank.to_string(),
        "--lora-alpha".to_owned(),
        settings.lora_alpha.to_string(),
        "--lora-dropout".to_owned(),
        settings.lora_dropout.to_string(),
        "--lora-targets".to_owned(),
        settings.lora_targets.trim().to_owned(),
        "--lora-layers".to_owned(),
        settings.lora_layers.trim().to_owned(),
    ];
    let validation_data = settings.validation_data.trim();
    if !validation_data.is_empty() {
        args.extend(["--validation-data".to_owned(), validation_data.to_owned()]);
    }
    let resume = settings.resume.trim();
    if !resume.is_empty() {
        args.extend(["--resume".to_owned(), resume.to_owned()]);
    }
    Ok(args)
}

#[cfg(test)]
fn format_command(args: &[String]) -> String {
    args.iter()
        .map(|arg| {
            if arg.chars().any(char::is_whitespace) {
                format!("\"{}\"", arg.replace('"', "\\\""))
            } else {
                arg.clone()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn sft_steps_per_epoch(data: &str, batch_size: usize) -> Result<usize, String> {
    if batch_size == 0 {
        return Err("Batch size must be positive".into());
    }
    let file = fs::File::open(data).map_err(|e| format!("{data}: {e}"))?;
    let mut reader = std::io::BufReader::new(file);
    let mut records = 0usize;
    let mut line = String::new();
    loop {
        line.clear();
        let bytes = std::io::BufRead::read_line(&mut reader, &mut line)
            .map_err(|e| format!("could not read {data}: {e}"))?;
        if bytes == 0 {
            break;
        }
        if !line.trim().is_empty() {
            records += 1;
        }
    }
    if records < batch_size {
        return Err(format!(
            "dataset has {records} records, fewer than batch_size {batch_size}"
        ));
    }
    Ok(records.div_ceil(batch_size))
}

fn log_tail(path: &Path, max_lines: usize) -> Option<String> {
    let raw = fs::read_to_string(path).ok()?;
    let lines: Vec<&str> = raw
        .lines()
        .map(str::trim_end)
        .filter(|line| !line.trim().is_empty())
        .collect();
    if lines.is_empty() {
        return None;
    }
    let start = lines.len().saturating_sub(max_lines.max(1));
    Some(lines[start..].join(" | "))
}

fn allocate_posttrain_output_dir(path: &Path) -> Result<PathBuf, String> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let name = path
        .file_name()
        .ok_or("output directory must have a final path component")?
        .to_string_lossy();
    fs::create_dir_all(parent)
        .map_err(|error| format!("could not create {}: {error}", parent.display()))?;
    for suffix in 0_u64.. {
        let candidate = if suffix == 0 {
            path.to_path_buf()
        } else {
            parent.join(format!("{name}_{suffix:03}"))
        };
        match fs::create_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => {
                return Err(format!(
                    "could not create output directory {}: {error}",
                    candidate.display()
                ))
            }
        }
    }
    unreachable!("the u64 suffix range is finite")
}

fn sft_output_preflight(settings: &SftSettings) -> Result<(), String> {
    if settings.resume.trim().is_empty() {
        return Ok(());
    }
    let output = Path::new(settings.output.trim());
    if !output.join("sft_run.json").is_file() {
        return Err(format!(
            "Resume adapter requires an existing SFT run in Output (missing sft_run.json in {})",
            output.display()
        ));
    }
    Ok(())
}

fn launch_sft_from_tui(
    settings: &mut SftSettings,
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
) -> Result<String, String> {
    ensure_no_active_training()?;
    validate_sft_settings(settings)?;
    if settings.resume.trim().is_empty() {
        let output = allocate_posttrain_output_dir(Path::new(settings.output.trim()))?;
        settings.output = output.display().to_string();
    }
    sft_output_preflight(settings)?;
    let args = sft_cli_args(settings)?;
    let steps_per_epoch = sft_steps_per_epoch(settings.data.trim(), settings.batch_size)?;
    save_sft_settings(settings)?;
    let log_dir = Path::new(settings.output.trim());
    let log_path = log_dir.join("sft.log");
    let log_file = fs::File::create(&log_path)
        .map_err(|e| format!("could not create {}: {e}", log_path.display()))?;
    let log_err = log_file
        .try_clone()
        .map_err(|e| format!("could not open {} for stderr: {e}", log_path.display()))?;
    let exe = env::current_exe().map_err(|e| e.to_string())?;
    let start_wall = std::time::SystemTime::now();
    let mut child = Command::new("setsid")
        .arg(exe)
        .args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_err))
        .spawn()
        .map_err(|e| format!("failed to launch detached SFT (setsid): {e}"))?;
    let total_steps = if settings.epochs > 0 {
        settings.epochs.saturating_mul(steps_per_epoch)
    } else {
        settings.max_steps
    };
    let session = ActiveTraining {
        pid: child.id(),
        output: settings.output.trim().to_owned(),
        total_steps,
        steps_per_epoch,
        kind: ActiveKind::Sft,
    };
    if let Err(error) = save_active_training(&session) {
        let _ = child.kill();
        let _ = child.wait();
        return Err(error);
    }
    training_monitor(
        terminal,
        &mut child,
        Path::new(&session.output),
        start_wall,
        session.total_steps,
        session.steps_per_epoch,
        session.kind,
    )?;
    if child.try_wait().map_err(|e| e.to_string())?.is_none() {
        return Ok(format!(
            "SFT continues in the background (pid {}). Press A on the main screen to reattach.",
            session.pid
        ));
    }
    let status = child.wait().map_err(|e| e.to_string())?;
    let _ = fs::remove_file(active_training_path());
    if status.success() {
        Ok(format!(
            "SFT finished. Adapters and metrics are in {}.",
            settings.output.trim()
        ))
    } else {
        let tail = log_tail(&log_path, 3)
            .map(|lines| format!(" — {lines}"))
            .unwrap_or_default();
        Err(format!(
            "SFT exited with {status}. Log: {}{tail}",
            log_path.display()
        ))
    }
}

fn latest_sft_adapter(sft_output: &str) -> Result<PathBuf, String> {
    let output = sft_output.trim();
    if output.is_empty() {
        return Err("SFT Output directory is empty; set DPO init adapter explicitly".into());
    }
    let output_dir = PathBuf::from(output);
    // Prefer the protected best snapshot selected by validation/early stopping.
    let best_dir = output_dir.join("best");
    if let Some(candidate) = collect_adapter_candidates(std::slice::from_ref(&best_dir))
        .into_iter()
        .find(|candidate| candidate.path.starts_with(&best_dir))
    {
        return Ok(candidate.path);
    }
    collect_adapter_candidates(&[output_dir])
        .into_iter()
        .next()
        .map(|candidate| candidate.path)
        .ok_or_else(|| {
            format!(
                "no SFT adapter found in {}; run SFT first or set DPO init adapter",
                output
            )
        })
}

fn resolve_dpo_init_adapter(settings: &SftSettings) -> Result<PathBuf, String> {
    let explicit = settings.dpo_init_adapter.trim();
    if !explicit.is_empty() {
        return Ok(PathBuf::from(explicit));
    }
    latest_sft_adapter(&settings.output)
}

fn dpo_init_adapter_preflight(
    settings: &SftSettings,
    adapter: &Path,
) -> Result<(), String> {
    let metadata_path = adapter.join("adapter.json");
    if !adapter.join("adapter.bin").is_file() || !metadata_path.is_file() {
        return Err(format!(
            "DPO init adapter {} must contain adapter.json and adapter.bin",
            adapter.display()
        ));
    }
    let raw = fs::read(&metadata_path)
        .map_err(|e| format!("{}: {e}", metadata_path.display()))?;
    let metadata: AdapterMetadata = serde_json::from_slice(&raw)
        .map_err(|e| format!("invalid {}: {e}", metadata_path.display()))?;
    let expected = sft_lora_config(settings)?;
    if metadata.lora != expected {
        return Err(format!(
            "DPO init adapter {} uses a different LoRA config than the shared LoRA settings",
            adapter.display()
        ));
    }
    Ok(())
}

fn dpo_cli_args(settings: &SftSettings) -> Result<Vec<String>, String> {
    validate_dpo_settings(settings)?;
    let resume = settings.dpo_resume.trim();
    let explicit_init = !settings.dpo_init_adapter.trim().is_empty();
    let init_adapter = if resume.is_empty() || explicit_init {
        let adapter = resolve_dpo_init_adapter(settings)?;
        dpo_init_adapter_preflight(settings, &adapter)?;
        Some(adapter)
    } else {
        None
    };

    let mut args = vec![
        "dpo".to_owned(),
        "--base-checkpoint".to_owned(),
        settings.base_checkpoint.trim().to_owned(),
        "--tokenizer".to_owned(),
        settings.tokenizer.trim().to_owned(),
        "--data".to_owned(),
        settings.dpo_data.trim().to_owned(),
        "--output".to_owned(),
        settings.dpo_output.trim().to_owned(),
        "--max-steps".to_owned(),
        settings.dpo_max_steps.to_string(),
        "--epochs".to_owned(),
        settings.dpo_epochs.to_string(),
        "--early-stop-patience".to_owned(),
        settings.dpo_early_stop_patience.to_string(),
        "--validation-interval".to_owned(),
        settings.dpo_validation_interval.to_string(),
        "--validation-batches".to_owned(),
        settings.dpo_validation_batches.to_string(),
        "--batch-size".to_owned(),
        settings.dpo_batch_size.to_string(),
        "--max-seq-len".to_owned(),
        settings.dpo_max_seq_len.to_string(),
        "--learning-rate".to_owned(),
        settings.dpo_learning_rate.to_string(),
        "--weight-decay".to_owned(),
        settings.weight_decay.to_string(),
        "--beta-2".to_owned(),
        settings.beta_2.to_string(),
        "--grad-clip".to_owned(),
        settings.grad_clip.to_string(),
        "--seed".to_owned(),
        settings.seed.to_string(),
        "--save-every".to_owned(),
        settings.dpo_save_every.to_string(),
        "--log-every".to_owned(),
        settings.dpo_log_every.to_string(),
        "--dpo-beta".to_owned(),
        settings.dpo_beta.to_string(),
        "--lora-rank".to_owned(),
        settings.lora_rank.to_string(),
        "--lora-alpha".to_owned(),
        settings.lora_alpha.to_string(),
        "--lora-dropout".to_owned(),
        settings.lora_dropout.to_string(),
        "--lora-targets".to_owned(),
        settings.lora_targets.trim().to_owned(),
        "--lora-layers".to_owned(),
        settings.lora_layers.trim().to_owned(),
    ];
    if let Some(adapter) = init_adapter {
        args.extend([
            "--init-adapter".to_owned(),
            adapter.display().to_string(),
        ]);
    }
    let validation_data = settings.dpo_validation_data.trim();
    if !validation_data.is_empty() {
        args.extend([
            "--validation-data".to_owned(),
            validation_data.to_owned(),
        ]);
    }
    if !resume.is_empty() {
        args.extend(["--resume".to_owned(), resume.to_owned()]);
    }
    Ok(args)
}

fn dpo_steps_per_epoch(data: &str, batch_size: usize) -> Result<usize, String> {
    if batch_size == 0 {
        return Err("DPO batch size must be positive".into());
    }
    let file = fs::File::open(data).map_err(|e| format!("{data}: {e}"))?;
    let mut reader = std::io::BufReader::new(file);
    let mut records = 0usize;
    let mut line_number = 0usize;
    let mut line = String::new();
    loop {
        line.clear();
        let bytes = std::io::BufRead::read_line(&mut reader, &mut line)
            .map_err(|e| format!("could not read {data}: {e}"))?;
        if bytes == 0 {
            break;
        }
        line_number += 1;
        if line.trim().is_empty() {
            continue;
        }
        let value: serde_json::Value = serde_json::from_str(line.trim())
            .map_err(|e| format!("{data}:{line_number}: invalid JSON: {e}"))?;
        for field in ["prompt", "chosen", "rejected"] {
            let text = value
                .get(field)
                .and_then(|entry| entry.as_str())
                .map(str::trim)
                .unwrap_or_default();
            if text.is_empty() {
                return Err(format!(
                    "{data}:{line_number}: preference {field} must be nonempty"
                ));
            }
        }
        records += 1;
    }
    if records < batch_size {
        return Err(format!(
            "preference dataset has {records} records, fewer than batch_size {batch_size}"
        ));
    }
    Ok(records.div_ceil(batch_size))
}

fn dpo_output_preflight(settings: &SftSettings) -> Result<(), String> {
    if settings.dpo_resume.trim().is_empty() {
        return Ok(());
    }
    let output = Path::new(settings.dpo_output.trim());
    if !output.join("dpo_run.json").is_file() {
        return Err(format!(
            "DPO resume requires an existing DPO run in DPO output (missing dpo_run.json in {})",
            output.display()
        ));
    }
    Ok(())
}

fn launch_dpo_from_tui(
    settings: &mut SftSettings,
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
) -> Result<String, String> {
    ensure_no_active_training()?;
    validate_dpo_settings(settings)?;
    if settings.dpo_resume.trim().is_empty() {
        let output = allocate_posttrain_output_dir(Path::new(settings.dpo_output.trim()))?;
        settings.dpo_output = output.display().to_string();
    }
    dpo_output_preflight(settings)?;
    let args = dpo_cli_args(settings)?;
    let steps_per_epoch = dpo_steps_per_epoch(settings.dpo_data.trim(), settings.dpo_batch_size)?;
    save_sft_settings(settings)?;
    let log_dir = Path::new(settings.dpo_output.trim());
    let log_path = log_dir.join("dpo.log");
    let log_file = fs::File::create(&log_path)
        .map_err(|e| format!("could not create {}: {e}", log_path.display()))?;
    let log_err = log_file
        .try_clone()
        .map_err(|e| format!("could not open {} for stderr: {e}", log_path.display()))?;
    let exe = env::current_exe().map_err(|e| e.to_string())?;
    let start_wall = std::time::SystemTime::now();
    let mut child = Command::new("setsid")
        .arg(exe)
        .args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_err))
        .spawn()
        .map_err(|e| format!("failed to launch detached DPO (setsid): {e}"))?;
    let total_steps = if settings.dpo_epochs > 0 {
        settings.dpo_epochs.saturating_mul(steps_per_epoch)
    } else {
        settings.dpo_max_steps
    };
    let session = ActiveTraining {
        pid: child.id(),
        output: settings.dpo_output.trim().to_owned(),
        total_steps,
        steps_per_epoch,
        kind: ActiveKind::Dpo,
    };
    if let Err(error) = save_active_training(&session) {
        let _ = child.kill();
        let _ = child.wait();
        return Err(error);
    }
    training_monitor(
        terminal,
        &mut child,
        Path::new(&session.output),
        start_wall,
        session.total_steps,
        session.steps_per_epoch,
        session.kind,
    )?;
    if child.try_wait().map_err(|e| e.to_string())?.is_none() {
        return Ok(format!(
            "DPO continues in the background (pid {}). Press A on the main screen to reattach.",
            session.pid
        ));
    }
    let status = child.wait().map_err(|e| e.to_string())?;
    let _ = fs::remove_file(active_training_path());
    if status.success() {
        Ok(format!(
            "DPO finished. Checkpoints and metrics are in {}.",
            settings.dpo_output.trim()
        ))
    } else {
        let tail = log_tail(&log_path, 3)
            .map(|lines| format!(" — {lines}"))
            .unwrap_or_default();
        Err(format!(
            "DPO exited with {status}. Log: {}{tail}",
            log_path.display()
        ))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SftResourceEstimate {
    base_params: u64,
    base_weight_bytes: u64,
    lora_params: u64,
    lora_weight_bytes: u64,
    lora_optimizer_bytes: u64,
    effective_batch: usize,
    micro_batch: usize,
    seq_len: usize,
    model_seq_len: usize,
    lora_layer_count: usize,
    lora_target_count: usize,
    vram_peak_bytes: u64,
    ram_bytes: u64,
}

fn estimate_mul(a: u64, b: u64) -> Result<u64, String> {
    a.checked_mul(b)
        .ok_or_else(|| "resource estimate overflowed".to_owned())
}

fn sft_resource_estimate(settings: &SftSettings) -> Result<SftResourceEstimate, String> {
    let base = settings.base_checkpoint.trim();
    if base.is_empty() {
        return Err("set Base checkpoint first".into());
    }
    let base_path = Path::new(base);
    let run_dir = if base_path.join("model.bin").is_file() || base_path.join("model.bpk").is_file()
    {
        base_path
            .parent()
            .ok_or_else(|| "base checkpoint directory has no parent run directory".to_owned())?
    } else {
        base_path
    };
    let run_path = run_dir.join("run.json");
    let raw = fs::read_to_string(&run_path).map_err(|e| format!("{}: {e}", run_path.display()))?;
    let run: serde_json::Value =
        serde_json::from_str(&raw).map_err(|e| format!("{}: {e}", run_path.display()))?;
    let positive = |key: &str| -> Result<u64, String> {
        run.get(key)
            .and_then(|value| value.as_u64())
            .filter(|value| *value > 0)
            .ok_or_else(|| format!("run.json is missing positive {key}"))
    };
    let vocab = positive("vocab_size")?;
    let d_model = positive("d_model")?;
    let heads = positive("heads")?;
    let d_ff = positive("d_ff")?;
    let layers = positive("layers")?;
    let model_seq_len = positive("sequence_length")?;
    if d_model % heads != 0 {
        return Err("run.json d_model must be divisible by heads".into());
    }
    let tie_weights = run
        .get("tie_weights")
        .and_then(|value| value.as_bool())
        .unwrap_or(false);
    let kernel = run
        .get("matrix_kernel")
        .and_then(|value| value.as_str())
        .map(str::to_ascii_lowercase);
    if kernel.as_deref().is_some_and(|kernel| kernel != "lowrank") {
        return Err(format!(
            "run.json uses unsupported matrix_kernel '{}'; only lowrank is supported",
            kernel.unwrap_or_default()
        ));
    }
    let lowrank_rank = run
        .get("lowrank_rank")
        .and_then(|value| value.as_u64())
        .unwrap_or(64);
    if lowrank_rank == 0 {
        return Err("run.json lowrank_rank must be positive".into());
    }
    if settings.batch_size == 0 {
        return Err("Batch size must be positive".into());
    }
    let seq_len = if settings.max_seq_len == 0 {
        model_seq_len as usize
    } else {
        settings.max_seq_len
    };
    if seq_len < 3 || seq_len as u64 > model_seq_len {
        return Err(format!(
            "Max sequence length {seq_len} must be in 3..={model_seq_len}"
        ));
    }
    if settings.lora_rank == 0 {
        return Err("LoRA rank must be positive".into());
    }
    let max_rank = d_model.min(d_ff);
    if settings.lora_rank as u64 > max_rank {
        return Err(format!(
            "LoRA rank {} exceeds projection limit {max_rank}",
            settings.lora_rank
        ));
    }
    let targets = LoraConfig::parse_targets(&[settings.lora_targets.clone()])?;
    let active_layers = if settings.lora_layers.trim().eq_ignore_ascii_case("all") {
        (0..layers as usize).collect::<Vec<_>>()
    } else {
        let parsed = LoraConfig::parse_layers(settings.lora_layers.trim())?;
        if let Some(invalid) = parsed.iter().find(|layer| **layer as u64 >= layers) {
            return Err(format!(
                "LoRA target layer {invalid} is outside model layer count {layers}"
            ));
        }
        parsed
    };

    let matrix_linear = |input: u64, output: u64| -> Result<u64, String> {
        estimate_mul(lowrank_rank, input + output)
    };
    let token_embedding = estimate_mul(vocab, d_model)?;
    let position_embedding = estimate_mul(model_seq_len, d_model)?;
    let qkv = matrix_linear(d_model, 3 * d_model)?;
    let attn_out = matrix_linear(d_model, d_model)?;
    let ffn_expand = matrix_linear(d_model, d_ff)?;
    let ffn_contract = matrix_linear(d_ff, d_model)?;
    let block_params = qkv
        .checked_add(attn_out)
        .and_then(|v| v.checked_add(ffn_expand))
        .and_then(|v| v.checked_add(ffn_contract))
        .and_then(|v| v.checked_add(2 * d_model))
        .ok_or_else(|| "resource estimate overflowed".to_owned())?;
    let mut base_params = token_embedding
        .checked_add(position_embedding)
        .and_then(|v| v.checked_add(estimate_mul(block_params, layers).ok()?))
        .ok_or_else(|| "resource estimate overflowed".to_owned())?;
    if !tie_weights {
        base_params = base_params
            .checked_add(token_embedding)
            .ok_or_else(|| "resource estimate overflowed".to_owned())?;
    }
    let base_weight_bytes = estimate_mul(base_params, 4)?;

    let lora_rank = settings.lora_rank as u64;
    let per_layer_params = targets
        .iter()
        .map(|target| match target {
            TargetModule::Q | TargetModule::K | TargetModule::V | TargetModule::O => {
                estimate_mul(lora_rank, 2 * d_model)
            }
            TargetModule::FfnExpand | TargetModule::FfnContract => {
                estimate_mul(lora_rank, d_model + d_ff)
            }
        })
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .try_fold(0u64, |acc, value| {
            acc.checked_add(value)
                .ok_or_else(|| "resource estimate overflowed".to_owned())
        })?;
    let lora_params = estimate_mul(per_layer_params, active_layers.len() as u64)?;
    let lora_weight_bytes = estimate_mul(lora_params, 4)?;
    // AdamW keeps two FP32 moment tensors per adapter weight; gradients are a
    // third. Base weights remain frozen and have no optimizer state.
    let lora_optimizer_bytes = estimate_mul(lora_params, 12)?;

    let micro_batch = resolve_sft_micro_batch_size(
        settings.micro_batch_size,
        settings.batch_size,
        layers as usize,
        d_model as usize,
        d_ff as usize,
        heads as usize,
        seq_len,
    );
    let seq = seq_len as u64;
    let per_token_working =
        estimate_mul(8, d_model)? + estimate_mul(2, d_ff)? + estimate_mul(heads, seq)?;
    let working_bytes = estimate_mul(
        estimate_mul(micro_batch as u64, seq)?,
        estimate_mul(per_token_working, 4)?,
    )?;
    let working_bytes = estimate_mul(working_bytes, layers)?;
    // Balanced checkpointing retains roughly one forward working set plus
    // backward/recompute scratch; calibrated against the 4-layer LowRank base.
    let activation_bytes = working_bytes
        .checked_mul(9)
        .and_then(|v| v.checked_div(4))
        .ok_or_else(|| "resource estimate overflowed".to_owned())?;
    let cuda_overhead_bytes = 192 * 1024 * 1024;
    let vram_peak_bytes = base_weight_bytes
        .checked_add(lora_weight_bytes)
        .and_then(|v| v.checked_add(lora_optimizer_bytes))
        .and_then(|v| v.checked_add(activation_bytes))
        .and_then(|v| v.checked_add(cuda_overhead_bytes))
        .ok_or_else(|| "resource estimate overflowed".to_owned())?;
    // Process RSS observed for the streaming trainer: runtime/tokenizer
    // baseline, one checkpoint copy, and adapter/optimizer tensors.
    let ram_bytes = (384u64 * 1024 * 1024)
        .checked_add(estimate_mul(base_weight_bytes, 3)? / 2)
        .and_then(|v| v.checked_add(lora_weight_bytes))
        .and_then(|v| v.checked_add(lora_optimizer_bytes))
        .ok_or_else(|| "resource estimate overflowed".to_owned())?;

    Ok(SftResourceEstimate {
        base_params,
        base_weight_bytes,
        lora_params,
        lora_weight_bytes,
        lora_optimizer_bytes,
        effective_batch: settings.batch_size,
        micro_batch,
        seq_len,
        model_seq_len: model_seq_len as usize,
        lora_layer_count: active_layers.len(),
        lora_target_count: targets.len(),
        vram_peak_bytes,
        ram_bytes,
    })
}

fn sft_estimate_lines(settings: &SftSettings) -> Vec<Line<'static>> {
    let white = Style::default().fg(FG_WHITE);
    let gray = Style::default().fg(FG_GRAY);
    let muted = Style::default().fg(FG_MUTED);
    match sft_resource_estimate(settings) {
        Ok(estimate) => vec![
            Line::from(Span::styled(
                format!(
                    "GPU peak   ~{} VRAM (est.)",
                    human_bytes(estimate.vram_peak_bytes)
                ),
                Style::default()
                    .fg(ACCENT_RED_BRIGHT)
                    .add_modifier(Modifier::BOLD),
            )),
            Line::from(Span::styled(
                format!("System RAM ~{} RSS (est.)", human_bytes(estimate.ram_bytes)),
                white,
            )),
            Line::from(Span::styled(
                format!(
                    "Base       {} params · {}",
                    fmt(estimate.base_params),
                    human_bytes(estimate.base_weight_bytes)
                ),
                white,
            )),
            Line::from(Span::styled(
                format!(
                    "LoRA       {} params · {}",
                    fmt(estimate.lora_params),
                    human_bytes(estimate.lora_weight_bytes)
                ),
                gray,
            )),
            Line::from(Span::styled(
                format!(
                    "AdamW+grad ~{} · {} targets × {} layers",
                    human_bytes(estimate.lora_optimizer_bytes),
                    estimate.lora_target_count,
                    estimate.lora_layer_count
                ),
                gray,
            )),
            Line::from(Span::styled(
                format!(
                    "Batch      {} (micro {} × {} accum)",
                    estimate.effective_batch,
                    estimate.micro_batch,
                    estimate.effective_batch.div_ceil(estimate.micro_batch)
                ),
                gray,
            )),
            Line::from(Span::styled(
                format!(
                    "Sequence   {} tokens (model max {})",
                    estimate.seq_len, estimate.model_seq_len
                ),
                gray,
            )),
            Line::from(""),
            Line::from(Span::styled(
                if settings.gradient_checkpointing {
                    "FP32 + gradient checkpointing; actual varies with batch seq and CUDA allocator."
                } else {
                    "FP32; gradient checkpointing off; actual varies with batch seq and CUDA allocator."
                },
                muted,
            )),
        ],
        Err(error) => vec![
            Line::from(Span::styled(
                format!("Estimate unavailable: {error}"),
                Style::default().fg(ACCENT_RED_BRIGHT),
            )),
            Line::from(""),
            Line::from(Span::styled(
                "Requires a valid base checkpoint run.json plus positive batch/LoRA values.",
                gray,
            )),
            Line::from(Span::styled(
                "Micro-batches accumulate to the configured effective batch size.",
                muted,
            )),
            Line::from(Span::styled(
                "Base checkpoint is never modified; adapters save under <output>/adapters/.",
                muted,
            )),
        ],
    }
}

fn render_sft_screen(
    frame: &mut Frame,
    settings: &SftSettings,
    selected: usize,
    status: &str,
    list_state: &mut ListState,
    focus: Focus,
) -> ScreenHits {
    let area = frame.area();
    frame.render_widget(Block::default().style(Style::default().bg(BG_DARK)), area);
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(2),
            Constraint::Min(8),
            Constraint::Length(3),
            Constraint::Length(4),
        ])
        .split(area);
    frame.render_widget(
        Paragraph::new(brand_header("POST-TRAINING · SFT + DPO")).block(
            Block::default()
                .borders(Borders::BOTTOM)
                .border_style(Style::default().fg(ACCENT_RED))
                .style(Style::default().bg(BG_DARK)),
        ),
        outer[0],
    );
    let columns = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(56), Constraint::Percentage(44)])
        .split(outer[1]);

    let groups = sft_setting_groups();
    let selected = selected.min(groups.len().saturating_sub(1));
    let items: Vec<ListItem> = groups
        .iter()
        .enumerate()
        .map(|(i, group)| {
            let is_sel = i == selected;
            let row_style = if is_sel {
                Style::default()
                    .fg(FG_WHITE)
                    .bg(BG_SELECTED)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(FG_GRAY).bg(BG_PANEL)
            };
            let title_style = if is_sel {
                row_style
            } else {
                Style::default()
                    .fg(FG_WHITE)
                    .bg(BG_PANEL)
                    .add_modifier(Modifier::BOLD)
            };
            let count_style = if is_sel {
                row_style
            } else {
                Style::default().fg(ACCENT_RED_BRIGHT).bg(BG_PANEL)
            };
            ListItem::new(Line::from(vec![
                Span::styled(format!(" {:<22} ", group.title), title_style),
                Span::styled(format!("({})", group.indices.len()), count_style),
            ]))
            .style(row_style)
        })
        .collect();
    list_state.select(Some(selected));
    frame.render_stateful_widget(
        List::new(items)
            .block(focus_block(
                Span::styled(
                    " POST-TRAINING GROUPS ",
                    Style::default()
                        .fg(ACCENT_RED_BRIGHT)
                        .add_modifier(Modifier::BOLD),
                ),
                focus == Focus::Content,
            ))
            .highlight_style(list_highlight_style())
            .highlight_symbol("› "),
        columns[0],
        list_state,
    );

    let right = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(38), Constraint::Percentage(62)])
        .split(columns[1]);
    frame.render_widget(
        Paragraph::new(sft_estimate_lines(settings))
            .wrap(Wrap { trim: false })
            .block(themed_block(Span::styled(
                " EXPECTED RESOURCES ",
                Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
            ))),
        right[0],
    );

    let checkpoint = if settings.base_checkpoint.trim().is_empty() {
        "<base>"
    } else {
        settings.base_checkpoint.trim()
    };
    let output = if settings.output.trim().is_empty() {
        "<output>"
    } else {
        settings.output.trim()
    };
    let dpo_output = if settings.dpo_output.trim().is_empty() {
        "<dpo_output>"
    } else {
        settings.dpo_output.trim()
    };
    let init_adapter = if settings.dpo_init_adapter.trim().is_empty() {
        "auto (latest SFT adapter)"
    } else {
        settings.dpo_init_adapter.trim()
    };
    let heading = |title: &str| {
        Line::from(Span::styled(
            title.to_owned(),
            Style::default()
                .fg(ACCENT_RED_BRIGHT)
                .add_modifier(Modifier::BOLD),
        ))
    };
    let commands = vec![
        heading("SFT + LORA"),
        Line::from(Span::styled(
            format!(
                "octox sft --base-checkpoint {checkpoint} --data {} --output {output} --max-steps {}",
                if settings.data.trim().is_empty() {
                    "<sft_data>"
                } else {
                    settings.data.trim()
                },
                settings.max_steps
            ),
            Style::default().fg(FG_WHITE),
        )),
        heading("DPO (SFT adapter -> policy + frozen reference)"),
        Line::from(Span::styled(
            format!(
                "octox dpo --base-checkpoint {checkpoint} --data {} --output {dpo_output} --init-adapter {init_adapter} --max-steps {}",
                if settings.dpo_data.trim().is_empty() {
                    "<dpo_data>"
                } else {
                    settings.dpo_data.trim()
                },
                settings.dpo_max_steps
            ),
            Style::default().fg(FG_WHITE),
        )),
        heading("BASE + ADAPTER INFERENCE"),
        Line::from(Span::styled(
            format!(
                "octox generate --checkpoint {checkpoint} --adapter {output}/adapters/adapter-NNNNNN --prompt \"...\""
            ),
            Style::default().fg(FG_GRAY),
        )),
        heading("MERGE (LowRank base only)"),
        Line::from(Span::styled(
            format!(
                "octox sft merge --base-checkpoint {checkpoint} --adapter {output}/adapters/adapter-NNNNNN --output {output}_merged"
            ),
            Style::default().fg(FG_GRAY),
        )),
    ];
    frame.render_widget(
        Paragraph::new(commands)
            .wrap(Wrap { trim: false })
            .block(themed_block(Span::styled(
                " EXAMPLE COMMANDS ",
                Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
            ))),
        right[1],
    );

    let hits = ScreenHits {
        buttons: render_button_bar(
            frame,
            outer[2],
            &[
                ("start_sft", "Start SFT+LoRA (S)"),
                ("start_dpo", "Start DPO (D)"),
                ("back", "Back (Esc)"),
            ],
            focus_index(focus),
        ),
        list: Some(ListHit {
            area: columns[0],
            offset: list_state_offset(list_state),
            len: groups.len(),
        }),
    };
    let footer = Paragraph::new(vec![
        Line::from(Span::styled(status, Style::default().fg(ACCENT_RED_BRIGHT))),
        Line::from(vec![
            Span::styled("Group: ", Style::default().fg(ACCENT_RED_BRIGHT)),
            Span::styled(groups[selected].summary, Style::default().fg(FG_GRAY)),
        ]),
        Line::from(Span::styled(
            "Tab Focus  ←/→ Button  ↑/↓ Select  Enter Open group  S SFT  D DPO  Esc Back",
            Style::default().fg(FG_MUTED),
        )),
    ])
    .block(
        Block::default()
            .borders(Borders::TOP)
            .border_style(Style::default().fg(BORDER_GRAY))
            .style(Style::default().bg(BG_DARK)),
    );
    frame.render_widget(footer, outer[3]);
    hits
}

fn render_sft_group_screen(
    frame: &mut Frame,
    rows: &[(&'static str, String)],
    group_index: usize,
    selected: usize,
    status: &str,
    list_state: &mut ListState,
    focus: Focus,
) -> ScreenHits {
    let groups = sft_setting_groups();
    let group_index = group_index.min(groups.len().saturating_sub(1));
    let group = &groups[group_index];
    let area = frame.area();
    frame.render_widget(Block::default().style(Style::default().bg(BG_DARK)), area);
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(2),
            Constraint::Min(8),
            Constraint::Length(3),
            Constraint::Length(2),
        ])
        .split(area);
    frame.render_widget(
        Paragraph::new(vec![
            brand_header(&format!("POST-TRAINING · {}", group.title)),
            Line::from(Span::styled(
                format!(
                    "Group {}/{} · {}",
                    group_index + 1,
                    groups.len(),
                    group.summary
                ),
                Style::default().fg(FG_GRAY),
            )),
        ]),
        outer[0],
    );
    let columns = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
        .split(outer[1]);

    let group_rows = group.indices.len();
    let selected = selected.min(group_rows.saturating_sub(1));
    let items: Vec<ListItem> = group
        .indices
        .iter()
        .enumerate()
        .filter_map(|(local, &global)| {
            let (name, value) = rows.get(global)?;
            let is_sel = local == selected;
            let row_style = if is_sel {
                Style::default()
                    .fg(FG_WHITE)
                    .bg(BG_SELECTED)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(FG_GRAY).bg(BG_PANEL)
            };
            let display_value = if value.is_empty() && matches!(global, 3 | 7 | 30) {
                "(none)".to_owned()
            } else {
                value.clone()
            };
            let val_style = if is_sel {
                row_style
            } else {
                Style::default().fg(FG_WHITE).bg(BG_PANEL)
            };
            Some(
                ListItem::new(Line::from(vec![
                    Span::styled(format!(" {:<26} ", name), row_style),
                    Span::styled(display_value, val_style),
                ]))
                .style(row_style),
            )
        })
        .collect();
    if group_rows == 0 {
        list_state.select(None);
    } else {
        list_state.select(Some(selected));
    }
    frame.render_stateful_widget(
        List::new(items)
            .block(focus_block(
                Span::styled(
                    " PARAMETERS ",
                    Style::default()
                        .fg(ACCENT_RED_BRIGHT)
                        .add_modifier(Modifier::BOLD),
                ),
                focus == Focus::Content,
            ))
            .highlight_style(list_highlight_style())
            .highlight_symbol("› "),
        columns[0],
        list_state,
    );

    let selected_global = group.indices.get(selected).copied();
    let help = selected_global
        .map(sft_setting_help)
        .unwrap_or(SettingHelp {
            description: "No parameter in this group.",
            expected: "Enter a valid value",
        });
    let (name, value) = selected_global
        .and_then(|global| rows.get(global))
        .map(|(name, value)| (*name, value.as_str()))
        .unwrap_or(("", ""));
    let help_lines = vec![
        Line::from(Span::styled(
            name,
            Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
        )),
        Line::from(vec![
            Span::styled("Current: ", Style::default().fg(FG_MUTED)),
            Span::styled(
                value,
                Style::default()
                    .fg(ACCENT_RED_BRIGHT)
                    .add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(""),
        Line::from(Span::styled(
            "DESCRIPTION",
            Style::default()
                .fg(ACCENT_RED_BRIGHT)
                .add_modifier(Modifier::BOLD),
        )),
        Line::from(Span::styled(help.description, Style::default().fg(FG_GRAY))),
        Line::from(""),
        Line::from(Span::styled(
            "EXPECTED INPUT",
            Style::default()
                .fg(ACCENT_RED_BRIGHT)
                .add_modifier(Modifier::BOLD),
        )),
        Line::from(Span::styled(help.expected, Style::default().fg(FG_WHITE))),
        Line::from(""),
        Line::from(Span::styled(
            "Enter edit · Tab buttons · Esc all groups",
            Style::default().fg(FG_MUTED),
        )),
    ];
    frame.render_widget(
        Paragraph::new(help_lines)
            .wrap(Wrap { trim: false })
            .block(themed_block(Span::styled(
                " SETTING HELP ",
                Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
            ))),
        columns[1],
    );

    let hits = ScreenHits {
        buttons: render_button_bar(
            frame,
            outer[2],
            &[
                ("prev", "← Prev group"),
                ("all", "All groups (Esc)"),
                ("next", "Next group →"),
            ],
            focus_index(focus),
        ),
        list: Some(ListHit {
            area: columns[0],
            offset: list_state_offset(list_state),
            len: group_rows,
        }),
    };
    frame.render_widget(
        Paragraph::new(vec![
            Line::from(Span::styled(status, Style::default().fg(ACCENT_RED_BRIGHT))),
            Line::from(Span::styled(
                "Tab Focus  ←/→ Button  ↑/↓ PgUp/PgDn Home/End Select  Enter Edit  Esc All groups",
                Style::default().fg(FG_MUTED),
            )),
        ]),
        outer[3],
    );
    hits
}

fn sft_settings_group_screen(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    settings: &mut SftSettings,
    initial_group: usize,
) -> Result<usize, String> {
    let groups = sft_setting_groups();
    let group_count = groups.len();
    let mut group_index = initial_group.min(group_count.saturating_sub(1));
    let mut selected = 0usize;
    let mut list_state = ListState::default();
    let mut hits = ScreenHits::default();
    let mut focus = Focus::Content;
    let mut status = "Select a parameter, then press Enter to edit it.".to_string();
    loop {
        let rows = sft_setting_rows(settings);
        let row_count = groups[group_index].indices.len();
        if row_count == 0 {
            selected = 0;
        } else if selected >= row_count {
            selected = row_count - 1;
        }
        terminal
            .draw(|frame| {
                hits = render_sft_group_screen(
                    frame,
                    &rows,
                    group_index,
                    selected,
                    &status,
                    &mut list_state,
                    focus,
                );
            })
            .map_err(|e| e.to_string())?;
        if !event::poll(Duration::from_millis(200)).map_err(|e| e.to_string())? {
            continue;
        }
        let event = event::read().map_err(|e| e.to_string())?;
        let key_code = if let Some((column, row)) = mouse_left_click(&event) {
            if let Some((button_index, action)) = hits.button_hit_at(column, row) {
                focus = Focus::Button(button_index);
                match action {
                    "prev" => Some(KeyCode::Char('[')),
                    "all" => Some(KeyCode::Esc),
                    "next" => Some(KeyCode::Char(']')),
                    _ => None,
                }
            } else if let Some((index, _)) = hits.row_at(column, row) {
                focus = Focus::Content;
                selected = index;
                continue;
            } else {
                continue;
            }
        } else if let Some(delta) = mouse_wheel_delta(&event) {
            if delta < 0 {
                selected = selected.saturating_sub(1);
            } else {
                selected = (selected + 1).min(row_count.saturating_sub(1));
            }
            continue;
        } else if let Event::Key(key) = event {
            if key.kind != KeyEventKind::Press {
                continue;
            }
            let button_count = hits.buttons.len();
            match key.code {
                KeyCode::Tab => {
                    focus = focus_next(focus, button_count, true);
                    continue;
                }
                KeyCode::BackTab => {
                    focus = focus_prev(focus, button_count, true);
                    continue;
                }
                KeyCode::Left if matches!(focus, Focus::Button(_)) => {
                    focus = focus_step_button(focus, button_count, -1);
                    continue;
                }
                KeyCode::Right if matches!(focus, Focus::Button(_)) => {
                    focus = focus_step_button(focus, button_count, 1);
                    continue;
                }
                KeyCode::Enter | KeyCode::Char(' ') if matches!(focus, Focus::Button(_)) => {
                    match focus_index(focus)
                        .and_then(|index| hits.buttons.get(index))
                        .map(|button| button.action)
                    {
                        Some("prev") => Some(KeyCode::Char('[')),
                        Some("all") => Some(KeyCode::Esc),
                        Some("next") => Some(KeyCode::Char(']')),
                        _ => continue,
                    }
                }
                other => Some(other),
            }
        } else {
            continue;
        };
        let Some(key_code) = key_code else {
            continue;
        };
        match key_code {
            KeyCode::Esc => {
                let _ = save_sft_settings(settings);
                return Ok(group_index);
            }
            KeyCode::Char('[') => {
                if group_count > 0 {
                    group_index = (group_index + group_count - 1) % group_count;
                }
                selected = 0;
                list_state = ListState::default();
                focus = Focus::Content;
                status = format!("Switched to {}.", groups[group_index].title);
            }
            KeyCode::Char(']') => {
                if group_count > 0 {
                    group_index = (group_index + 1) % group_count;
                }
                selected = 0;
                list_state = ListState::default();
                focus = Focus::Content;
                status = format!("Switched to {}.", groups[group_index].title);
            }
            KeyCode::Up if focus == Focus::Content => selected = selected.saturating_sub(1),
            KeyCode::Down if focus == Focus::Content => {
                selected = (selected + 1).min(row_count.saturating_sub(1))
            }
            KeyCode::PageUp if focus == Focus::Content => selected = selected.saturating_sub(10),
            KeyCode::PageDown if focus == Focus::Content => {
                selected = (selected + 10).min(row_count.saturating_sub(1))
            }
            KeyCode::Home if focus == Focus::Content => selected = 0,
            KeyCode::End if focus == Focus::Content => selected = row_count.saturating_sub(1),
            KeyCode::Enter if focus == Focus::Content => {
                let Some(global) = groups[group_index].indices.get(selected).copied() else {
                    continue;
                };
                match edit_sft_setting(settings, global, terminal) {
                    Ok(Some(message)) => {
                        let _ = save_sft_settings(settings);
                        status = message;
                    }
                    Ok(None) => {}
                    Err(error) => status = format!("Blocked: {error}"),
                }
            }
            _ => {}
        }
    }
}

fn sft_training_screen(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    main: &Settings,
) -> Result<(), String> {
    let mut settings = load_sft_settings(main);
    let mut selected = 0usize;
    let mut list_state = ListState::default();
    let mut hits = ScreenHits::default();
    let mut focus = Focus::Content;
    let mut status =
        "Configure LoRA SFT and DPO; S starts SFT, D starts DPO. Esc returns.".to_string();
    loop {
        terminal
            .draw(|frame| {
                hits =
                    render_sft_screen(frame, &settings, selected, &status, &mut list_state, focus);
            })
            .map_err(|e| e.to_string())?;
        if !event::poll(Duration::from_millis(200)).map_err(|e| e.to_string())? {
            continue;
        }
        let event = event::read().map_err(|e| e.to_string())?;
        let key_code = if let Some((column, row)) = mouse_left_click(&event) {
            if let Some((button_index, action)) = hits.button_hit_at(column, row) {
                focus = Focus::Button(button_index);
                match action {
                    "start_sft" => Some(KeyCode::Char('s')),
                    "start_dpo" => Some(KeyCode::Char('d')),
                    "back" => Some(KeyCode::Esc),
                    _ => None,
                }
            } else if let Some((index, _)) = hits.row_at(column, row) {
                focus = Focus::Content;
                selected = index;
                continue;
            } else {
                continue;
            }
        } else if let Some(delta) = mouse_wheel_delta(&event) {
            let len = sft_setting_groups().len();
            if delta < 0 {
                selected = selected.saturating_sub(1);
            } else {
                selected = (selected + 1).min(len.saturating_sub(1));
            }
            continue;
        } else if let Event::Key(key) = event {
            if key.kind != KeyEventKind::Press {
                continue;
            }
            let button_count = hits.buttons.len();
            match key.code {
                KeyCode::Tab => {
                    focus = focus_next(focus, button_count, true);
                    continue;
                }
                KeyCode::BackTab => {
                    focus = focus_prev(focus, button_count, true);
                    continue;
                }
                KeyCode::Left if matches!(focus, Focus::Button(_)) => {
                    focus = focus_step_button(focus, button_count, -1);
                    continue;
                }
                KeyCode::Right if matches!(focus, Focus::Button(_)) => {
                    focus = focus_step_button(focus, button_count, 1);
                    continue;
                }
                KeyCode::Enter | KeyCode::Char(' ') if matches!(focus, Focus::Button(_)) => {
                    match focus_index(focus)
                        .and_then(|index| hits.buttons.get(index))
                        .map(|button| button.action)
                    {
                        Some("start_sft") => Some(KeyCode::Char('s')),
                        Some("start_dpo") => Some(KeyCode::Char('d')),
                        Some("back") => Some(KeyCode::Esc),
                        _ => continue,
                    }
                }
                other => Some(other),
            }
        } else {
            continue;
        };
        let Some(key_code) = key_code else {
            continue;
        };
        let row_count = sft_setting_groups().len();
        match key_code {
            KeyCode::Esc => {
                let _ = save_sft_settings(&settings);
                return Ok(());
            }
            KeyCode::Up if focus == Focus::Content => selected = selected.saturating_sub(1),
            KeyCode::Down if focus == Focus::Content => {
                selected = (selected + 1).min(row_count.saturating_sub(1))
            }
            KeyCode::PageUp if focus == Focus::Content => selected = selected.saturating_sub(10),
            KeyCode::PageDown if focus == Focus::Content => {
                selected = (selected + 10).min(row_count.saturating_sub(1))
            }
            KeyCode::Home if focus == Focus::Content => selected = 0,
            KeyCode::End if focus == Focus::Content => selected = row_count.saturating_sub(1),
            KeyCode::Enter if focus == Focus::Content => {
                let group_index = sft_settings_group_screen(terminal, &mut settings, selected)?;
                selected = group_index.min(row_count.saturating_sub(1));
                let _ = save_sft_settings(&settings);
                status = format!(
                    "Returned from post-training group: {}.",
                    sft_setting_groups()
                        .get(selected)
                        .map(|group| group.title)
                        .unwrap_or("settings")
                );
            }
            KeyCode::Char('s') | KeyCode::Char('S') => {
                status = match launch_sft_from_tui(&mut settings, terminal) {
                    Ok(message) => message,
                    Err(error) => format!("SFT failed: {error}"),
                };
            }
            KeyCode::Char('d') | KeyCode::Char('D') => {
                status = match launch_dpo_from_tui(&mut settings, terminal) {
                    Ok(message) => message,
                    Err(error) => format!("DPO failed: {error}"),
                };
            }
            _ => {}
        }
    }
}

fn render_settings_group(
    frame: &mut Frame,
    rows: &[(&'static str, String)],
    group_index: usize,
    selected: usize,
    message: &str,
    list_state: &mut ListState,
    focus: Focus,
) -> ScreenHits {
    let groups = setting_groups();
    let group_index = group_index.min(groups.len().saturating_sub(1));
    let group = &groups[group_index];
    let area = frame.area();
    frame.render_widget(Block::default().style(Style::default().bg(BG_DARK)), area);
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(2),
            Constraint::Min(8),
            Constraint::Length(3),
            Constraint::Length(2),
        ])
        .split(area);
    frame.render_widget(
        Paragraph::new(vec![
            brand_header(&format!("SETTINGS · {}", group.title)),
            Line::from(Span::styled(
                format!(
                    "Group {}/{} · {}",
                    group_index + 1,
                    groups.len(),
                    group.summary
                ),
                Style::default().fg(FG_GRAY),
            )),
        ]),
        outer[0],
    );
    let columns = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
        .split(outer[1]);

    let group_rows = group.indices.len();
    let selected = selected.min(group_rows.saturating_sub(1));
    let items: Vec<ListItem> = group
        .indices
        .iter()
        .enumerate()
        .filter_map(|(local, &global)| {
            let (name, value) = rows.get(global)?;
            let is_sel = local == selected;
            let row_style = if is_sel {
                Style::default()
                    .fg(FG_WHITE)
                    .bg(BG_SELECTED)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(FG_GRAY).bg(BG_PANEL)
            };
            let val_style = if is_sel {
                row_style
            } else if value.starts_with("ON") || value == "BALANCED" || value == "TOP-1 ON" {
                Style::default()
                    .fg(ACCENT_RED_BRIGHT)
                    .bg(BG_PANEL)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(FG_WHITE).bg(BG_PANEL)
            };
            Some(
                ListItem::new(Line::from(vec![
                    Span::styled(format!(" {:<32} ", name), row_style),
                    Span::styled(value.as_str(), val_style),
                ]))
                .style(row_style),
            )
        })
        .collect();
    if group_rows == 0 {
        list_state.select(None);
    } else {
        list_state.select(Some(selected));
    }
    frame.render_stateful_widget(
        List::new(items)
            .block(focus_block(
                Span::styled(
                    " PARAMETERS ",
                    Style::default()
                        .fg(ACCENT_RED_BRIGHT)
                        .add_modifier(Modifier::BOLD),
                ),
                focus == Focus::Content,
            ))
            .highlight_style(list_highlight_style())
            .highlight_symbol("› "),
        columns[0],
        list_state,
    );

    let selected_global = group.indices.get(selected).copied();
    let help = selected_global.map(setting_help).unwrap_or(SettingHelp {
        description: "No parameter in this group.",
        expected: "Enter a valid value",
    });
    let (name, value) = selected_global
        .and_then(|global| rows.get(global))
        .map(|(name, value)| (*name, value.as_str()))
        .unwrap_or(("", ""));
    let help_lines = vec![
        Line::from(Span::styled(
            name,
            Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
        )),
        Line::from(vec![
            Span::styled("Current: ", Style::default().fg(FG_MUTED)),
            Span::styled(
                value,
                Style::default()
                    .fg(ACCENT_RED_BRIGHT)
                    .add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(""),
        Line::from(Span::styled(
            "DESCRIPTION",
            Style::default()
                .fg(ACCENT_RED_BRIGHT)
                .add_modifier(Modifier::BOLD),
        )),
        Line::from(Span::styled(help.description, Style::default().fg(FG_GRAY))),
        Line::from(""),
        Line::from(Span::styled(
            "EXPECTED INPUT",
            Style::default()
                .fg(ACCENT_RED_BRIGHT)
                .add_modifier(Modifier::BOLD),
        )),
        Line::from(Span::styled(help.expected, Style::default().fg(FG_WHITE))),
        Line::from(""),
        Line::from(Span::styled(
            "Enter edit/toggle · Space/←/→ toggle · Tab buttons",
            Style::default().fg(FG_MUTED),
        )),
    ];
    frame.render_widget(
        Paragraph::new(help_lines)
            .wrap(Wrap { trim: false })
            .block(themed_block(Span::styled(
                " SETTING HELP ",
                Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
            ))),
        columns[1],
    );

    let hits = ScreenHits {
        buttons: render_button_bar(
            frame,
            outer[2],
            &[
                ("prev", "← Prev group"),
                ("all", "All groups (Esc)"),
                ("next", "Next group →"),
            ],
            focus_index(focus),
        ),
        list: Some(ListHit {
            area: columns[0],
            offset: list_state_offset(list_state),
            len: group_rows,
        }),
    };
    frame.render_widget(
        Paragraph::new(vec![
            Line::from(Span::styled(
                message,
                Style::default().fg(ACCENT_RED_BRIGHT),
            )),
            Line::from(Span::styled(
                "Tab Focus  ←/→ Button  ↑/↓ PgUp/PgDn Home/End Select  Enter Edit/Toggle  Esc All groups",
                Style::default().fg(FG_MUTED),
            )),
        ]),
        outer[3],
    );
    hits
}

fn settings_group_screen(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    settings: &mut Settings,
    initial_group: usize,
) -> io::Result<usize> {
    let groups = setting_groups();
    let group_count = groups.len();
    let mut group_index = initial_group.min(group_count.saturating_sub(1));
    let mut selected = 0usize;
    let mut list_state = ListState::default();
    let mut hits = ScreenHits::default();
    let mut focus = Focus::Content;
    let mut message = "Select a parameter, then press Enter to edit it.".to_string();
    loop {
        let rows = setting_rows(settings);
        let row_count = groups[group_index].indices.len();
        if row_count == 0 {
            selected = 0;
        } else if selected >= row_count {
            selected = row_count - 1;
        }
        terminal.draw(|frame| {
            hits = render_settings_group(
                frame,
                &rows,
                group_index,
                selected,
                &message,
                &mut list_state,
                focus,
            );
        })?;
        if !event::poll(Duration::from_millis(200))? {
            continue;
        }
        let event = event::read()?;
        let key_code = if let Some((column, row)) = mouse_left_click(&event) {
            if let Some((button_index, action)) = hits.button_hit_at(column, row) {
                focus = Focus::Button(button_index);
                match action {
                    "prev" => Some(KeyCode::Char('[')),
                    "all" => Some(KeyCode::Esc),
                    "next" => Some(KeyCode::Char(']')),
                    _ => None,
                }
            } else if let Some((index, _)) = hits.row_at(column, row) {
                focus = Focus::Content;
                selected = index;
                continue;
            } else {
                continue;
            }
        } else if let Some(delta) = mouse_wheel_delta(&event) {
            if delta < 0 {
                selected = selected.saturating_sub(1);
            } else {
                selected = (selected + 1).min(row_count.saturating_sub(1));
            }
            continue;
        } else if let Event::Key(key) = event {
            if key.kind != KeyEventKind::Press {
                continue;
            }
            let button_count = hits.buttons.len();
            match key.code {
                KeyCode::Tab => {
                    focus = focus_next(focus, button_count, true);
                    continue;
                }
                KeyCode::BackTab => {
                    focus = focus_prev(focus, button_count, true);
                    continue;
                }
                KeyCode::Left if matches!(focus, Focus::Button(_)) => {
                    focus = focus_step_button(focus, button_count, -1);
                    continue;
                }
                KeyCode::Right if matches!(focus, Focus::Button(_)) => {
                    focus = focus_step_button(focus, button_count, 1);
                    continue;
                }
                KeyCode::Enter | KeyCode::Char(' ') if matches!(focus, Focus::Button(_)) => {
                    match focus_index(focus)
                        .and_then(|index| hits.buttons.get(index))
                        .map(|button| button.action)
                    {
                        Some("prev") => Some(KeyCode::Char('[')),
                        Some("all") => Some(KeyCode::Esc),
                        Some("next") => Some(KeyCode::Char(']')),
                        _ => continue,
                    }
                }
                other => Some(other),
            }
        } else {
            continue;
        };
        let Some(key_code) = key_code else {
            continue;
        };
        match key_code {
            KeyCode::Esc => return Ok(group_index),
            KeyCode::Char('[') => {
                if group_count > 0 {
                    group_index = (group_index + group_count - 1) % group_count;
                }
                selected = 0;
                list_state = ListState::default();
                focus = Focus::Content;
                message = format!("Switched to {}.", groups[group_index].title);
            }
            KeyCode::Char(']') => {
                if group_count > 0 {
                    group_index = (group_index + 1) % group_count;
                }
                selected = 0;
                list_state = ListState::default();
                focus = Focus::Content;
                message = format!("Switched to {}.", groups[group_index].title);
            }
            KeyCode::Up if focus == Focus::Content => selected = selected.saturating_sub(1),
            KeyCode::Down if focus == Focus::Content => {
                selected = (selected + 1).min(row_count.saturating_sub(1))
            }
            KeyCode::PageUp if focus == Focus::Content => selected = selected.saturating_sub(10),
            KeyCode::PageDown if focus == Focus::Content => {
                selected = (selected + 10).min(row_count.saturating_sub(1))
            }
            KeyCode::Home if focus == Focus::Content => selected = 0,
            KeyCode::End if focus == Focus::Content => selected = row_count.saturating_sub(1),
            KeyCode::Enter if focus == Focus::Content => {
                let Some(global) = groups[group_index].indices.get(selected).copied() else {
                    continue;
                };
                match edit_setting(settings, global, terminal) {
                    Ok(Some(text)) => {
                        save(settings);
                        message = text;
                    }
                    Ok(None) => {}
                    Err(error) => message = format!("Blocked: {error}"),
                }
            }
            KeyCode::Char(' ') if focus == Focus::Content => {
                if let Some(global) = groups[group_index].indices.get(selected).copied() {
                    if is_toggle_setting(global) {
                        match toggle_setting(settings, global) {
                            Ok(()) => {
                                save(settings);
                                message = "Setting toggled.".into();
                            }
                            Err(error) => message = format!("Blocked: {error}"),
                        }
                    }
                }
            }
            KeyCode::Left | KeyCode::Right if focus == Focus::Content => {
                if let Some(global) = groups[group_index].indices.get(selected).copied() {
                    if is_toggle_setting(global) {
                        match toggle_setting(settings, global) {
                            Ok(()) => {
                                save(settings);
                                message = "Setting toggled.".into();
                            }
                            Err(error) => message = format!("Blocked: {error}"),
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

fn render(
    frame: &mut Frame,
    settings: &Settings,
    selected: usize,
    message: &str,
    list_state: &mut ListState,
    focus: Focus,
) -> ScreenHits {
    let area = frame.area();
    frame.render_widget(Block::default().style(Style::default().bg(BG_DARK)), area);
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Length(3),
            Constraint::Min(8),
            Constraint::Length(3),
            Constraint::Length(3),
        ])
        .split(area);

    let header = Paragraph::new(Line::from(vec![
        Span::styled(
            " OCTOX ",
            Style::default()
                .bg(ACCENT_RED)
                .fg(FG_WHITE)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" "),
        Span::styled(
            "MODEL STUDIO",
            Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
        ),
        Span::raw("                                      "),
        Span::styled("v0.4  RED·CARBON", Style::default().fg(FG_MUTED)),
    ]))
    .block(
        Block::default()
            .borders(Borders::BOTTOM)
            .border_style(Style::default().fg(ACCENT_RED))
            .style(Style::default().bg(BG_DARK)),
    );
    frame.render_widget(header, outer[0]);

    let project = Paragraph::new(vec![
        Line::from(vec![
            Span::styled(
                "Dataset  ",
                Style::default()
                    .fg(ACCENT_RED_BRIGHT)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(settings.data.as_str(), Style::default().fg(FG_WHITE)),
        ]),
        Line::from(vec![
            Span::styled(
                "Output   ",
                Style::default()
                    .fg(ACCENT_RED_BRIGHT)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(settings.output.as_str(), Style::default().fg(FG_WHITE)),
        ]),
    ])
    .block(themed_block(Span::styled(
        " PROJECT ",
        Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
    )));
    frame.render_widget(project, outer[1]);

    let body = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(42), Constraint::Percentage(58)])
        .split(outer[2]);
    let columns = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage(34),
            Constraint::Percentage(33),
            Constraint::Percentage(33),
        ])
        .split(body[0]);

    let dataset = match data_info(&settings.data) {
        Ok(d) => vec![
            Line::from(Span::styled(
                format!("Train tokens       {}", fmt(d.tokens)),
                Style::default().fg(FG_WHITE),
            )),
            Line::from(Span::styled(
                format!("Validation tokens  {}", fmt(d.validation)),
                Style::default().fg(FG_GRAY),
            )),
            Line::from(Span::styled(
                format!("Documents          {}", fmt(d.docs)),
                Style::default().fg(FG_GRAY),
            )),
            Line::from(Span::styled(
                format!("Vocabulary         {}", fmt(d.vocab)),
                Style::default().fg(FG_GRAY),
            )),
            Line::from(Span::styled(
                format!("Windows            {}", fmt(d.windows)),
                Style::default().fg(FG_GRAY),
            )),
            Line::from(Span::styled(
                format!("Sequence length    {}", fmt(d.seq)),
                Style::default().fg(FG_GRAY),
            )),
        ],
        Err(e) => vec![
            Line::styled(
                "Dataset not ready",
                Style::default()
                    .fg(ACCENT_RED_BRIGHT)
                    .add_modifier(Modifier::BOLD),
            ),
            Line::from(Span::styled(e, Style::default().fg(FG_GRAY))),
            Line::from(Span::styled(
                "Expected manifest.json in dataset directory",
                Style::default().fg(FG_MUTED),
            )),
        ],
    };
    frame.render_widget(
        Paragraph::new(dataset)
            .block(themed_block(Span::styled(
                " DATASET OVERVIEW ",
                Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
            )))
            .wrap(Wrap { trim: true }),
        columns[0],
    );

    let model = match data_info(&settings.data) {
        Ok(d) => {
            let parameters = model_parameter_count(&d, settings.tied, settings);
            let active_parameters = model_active_parameter_count(&d, settings.tied, settings);
            let active_line = if settings.moe {
                Line::from(Span::styled(
                    format!("Active params/tok {}", fmt(active_parameters)),
                    Style::default().fg(ACCENT_RED_BRIGHT),
                ))
            } else {
                Line::from(Span::styled(
                    "Dense model       all params active",
                    Style::default().fg(FG_GRAY),
                ))
            };
            let optimizer_line = (settings.optimizer == "muon").then(|| {
                let muon = model_muon_parameter_count(settings);
                let adamw = model_adamw_parameter_count(&d, settings.tied, settings);
                Line::from(Span::styled(
                    format!("Muon A/B / AdamW  {} / {}", fmt(muon), fmt(adamw)),
                    Style::default().fg(FG_GRAY),
                ))
            });
            let mut lines = vec![
                Line::from(Span::styled(
                    format!("Total params      {}", fmt(parameters)),
                    Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
                )),
                active_line,
                Line::from(Span::styled(
                    format!(
                        "MoE               {}",
                        if settings.moe {
                            format!(
                                "Top-1 / {} exp / L{}..{}",
                                settings.moe_experts,
                                settings.moe_start_layer,
                                settings.n_layers.saturating_sub(1)
                            )
                        } else {
                            "OFF".into()
                        }
                    ),
                    Style::default().fg(FG_GRAY),
                )),
            ];
            if let Some(line) = optimizer_line {
                lines.push(line);
            }
            lines.extend([
                Line::from(Span::styled(
                    format!(
                        "FP32 weights      {}",
                        human_bytes(parameters.saturating_mul(4))
                    ),
                    Style::default().fg(FG_GRAY),
                )),
                Line::from(Span::styled(
                    format!(
                        "FP16 equivalent   {}",
                        human_bytes(parameters.saturating_mul(2))
                    ),
                    Style::default().fg(FG_GRAY),
                )),
                Line::from(Span::styled(
                    format!("D model / FFN     {} / {}", settings.d_model, settings.d_ff),
                    Style::default().fg(FG_WHITE),
                )),
                Line::from(Span::styled(
                    format!(
                        "Layers / Heads    {} / {}",
                        settings.n_layers, settings.n_heads
                    ),
                    Style::default().fg(FG_WHITE),
                )),
                Line::from(Span::styled(
                    format!("Projection / Rank LowRank (r={})", settings.lowrank_rank),
                    Style::default().fg(FG_GRAY),
                )),
                Line::from(Span::styled(
                    format!("Vocab / Ctx       {} / {}", fmt(d.vocab), fmt(d.seq)),
                    Style::default().fg(FG_GRAY),
                )),
                Line::from(Span::styled(
                    format!(
                        "LM embeddings     {}",
                        if settings.tied { "TIED" } else { "UNTIED" }
                    ),
                    Style::default().fg(FG_MUTED),
                )),
            ]);
            lines
        }
        Err(_) => vec![Line::from(Span::styled(
            "Model estimate unavailable until dataset manifest is valid.",
            Style::default().fg(FG_MUTED),
        ))],
    };
    frame.render_widget(
        Paragraph::new(model)
            .block(themed_block(Span::styled(
                " MODEL CONFIGURATION ",
                Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
            )))
            .wrap(Wrap { trim: true }),
        columns[1],
    );

    let estimate = match data_info(&settings.data) {
        Ok(d) => {
            let updates_per_epoch = d.windows.div_ceil(settings.batch.max(1) as u64);
            let updates = updates_per_epoch.saturating_mul(settings.epochs as u64);
            // Each document contributes one EOS target in addition to its content tokens.
            let targets_per_epoch = d.tokens.saturating_add(d.docs);
            let speed = matching_training_speed(&d, settings);
            let per_epoch = speed.map(|rate| format_duration(targets_per_epoch as f64 / rate));
            let total_eta = speed.map(|rate| {
                format_duration(targets_per_epoch as f64 * settings.epochs as f64 / rate)
            });
            vec![
                Line::from(Span::styled(
                    format!("Epochs                 {}", settings.epochs),
                    Style::default().fg(FG_WHITE),
                )),
                Line::from(Span::styled(
                    format!("Steps per epoch        ~{}", fmt(updates_per_epoch)),
                    Style::default().fg(FG_GRAY),
                )),
                Line::from(Span::styled(
                    format!("Total optimizer steps  ~{}", fmt(updates)),
                    Style::default().fg(FG_GRAY),
                )),
                Line::from(Span::styled(
                    format!("Train targets / epoch  ~{}", fmt(targets_per_epoch)),
                    Style::default().fg(FG_GRAY),
                )),
                Line::from(Span::styled(
                    format!(
                        "Time per full epoch    {}",
                        per_epoch.unwrap_or_else(|| "needs matching run".into())
                    ),
                    Style::default().fg(if speed.is_some() {
                        ACCENT_RED_BRIGHT
                    } else {
                        FG_MUTED
                    }),
                )),
                Line::from(Span::styled(
                    format!(
                        "All epochs estimate    {}",
                        total_eta.unwrap_or_else(|| "needs matching run".into())
                    ),
                    Style::default().fg(FG_GRAY),
                )),
                Line::from(Span::styled(
                    if speed.is_some() {
                        "Speed source: matching dataset + model + batch + kernel"
                    } else {
                        "ETA unavailable: run this exact configuration once to calibrate."
                    },
                    Style::default().fg(FG_MUTED),
                )),
            ]
        }
        Err(_) => vec![Line::from(Span::styled(
            "Training estimate unavailable",
            Style::default().fg(FG_MUTED),
        ))],
    };
    frame.render_widget(
        Paragraph::new(estimate)
            .block(themed_block(Span::styled(
                " TRAINING ESTIMATE ",
                Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
            )))
            .wrap(Wrap { trim: true }),
        columns[2],
    );

    let config_area = body[1];
    let groups = setting_groups();
    let items: Vec<ListItem> = groups
        .iter()
        .enumerate()
        .map(|(i, group)| {
            let is_sel = i == selected;
            let row_style = if is_sel {
                Style::default()
                    .fg(FG_WHITE)
                    .bg(BG_SELECTED)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(FG_GRAY).bg(BG_PANEL)
            };
            let title_style = if is_sel {
                row_style
            } else {
                Style::default()
                    .fg(FG_WHITE)
                    .bg(BG_PANEL)
                    .add_modifier(Modifier::BOLD)
            };
            let count_style = if is_sel {
                row_style
            } else {
                Style::default().fg(ACCENT_RED_BRIGHT).bg(BG_PANEL)
            };
            ListItem::new(Line::from(vec![
                Span::styled(format!(" {:<20} ", group.title), title_style),
                Span::styled(format!("({}) ", group.indices.len()), count_style),
                Span::styled(group.summary, row_style),
            ]))
            .style(row_style)
        })
        .collect();
    let selected = selected.min(groups.len().saturating_sub(1));
    list_state.select(Some(selected));
    frame.render_stateful_widget(
        List::new(items)
            .block(focus_block(
                Span::styled(
                    " SETTING GROUPS ",
                    Style::default()
                        .fg(ACCENT_RED_BRIGHT)
                        .add_modifier(Modifier::BOLD),
                ),
                focus == Focus::Content,
            ))
            .highlight_style(list_highlight_style())
            .highlight_symbol("› "),
        config_area,
        list_state,
    );

    let hits = ScreenHits {
        buttons: render_button_bar(
            frame,
            outer[3],
            &[
                ("start", "Start[S]"),
                ("attach", "Attach[A]"),
                ("checkpoints", "Ckpts[C]"),
                ("inference", "Infer[I]"),
                ("posttrain", "PostTrain"),
                ("quit", "Quit[Q]"),
            ],
            focus_index(focus),
        ),
        list: Some(ListHit {
            area: config_area,
            offset: list_state_offset(list_state),
            len: groups.len(),
        }),
    };
    let footer = Paragraph::new(vec![
        Line::from(Span::styled(
            message,
            Style::default().fg(ACCENT_RED_BRIGHT),
        )),
        Line::from(Span::styled(
            "Tab Focus  ←/→ Button  ↑/↓ PgUp/PgDn Home/End Select  Enter Open group  S A C I L Q",
            Style::default().fg(FG_MUTED),
        )),
    ])
    .block(
        Block::default()
            .borders(Borders::TOP)
            .border_style(Style::default().fg(BORDER_GRAY))
            .style(Style::default().bg(BG_DARK)),
    );
    frame.render_widget(footer, outer[4]);
    hits
}
#[derive(Default)]
struct LiveMetrics {
    step: usize,
    epoch: u64,
    train_loss: Option<f64>,
    validation_loss: Option<f64>,
    targets_per_second: Option<f64>,
    elapsed_seconds: f64,
    cuda_process_mib: Option<u64>,
    cuda_used_mib: Option<u64>,
    cuda_free_mib: Option<u64>,
}
fn newest_run_dir(root: &Path, started: std::time::SystemTime) -> Option<std::path::PathBuf> {
    let parent = root
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let base = root.file_name()?.to_string_lossy();
    let mut candidates = Vec::new();
    for entry in fs::read_dir(parent).ok()?.flatten() {
        if !entry.file_type().ok()?.is_dir() {
            continue;
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name != base
            && !name
                .strip_prefix(base.as_ref())
                .is_some_and(|suffix| suffix.starts_with('_'))
        {
            continue;
        }
        let p = entry.path();
        if !p.join("run.json").is_file() {
            continue;
        }
        let modified = entry.metadata().ok()?.modified().ok()?;
        if modified >= started {
            candidates.push((modified, p));
        }
    }
    candidates.sort_by_key(|(time, _)| *time);
    candidates.pop().map(|(_, path)| path)
}
fn live_metrics(path: &Path) -> (LiveMetrics, Vec<f64>) {
    let mut current = LiveMetrics::default();
    let mut losses = Vec::new();
    let Ok(raw) = fs::read_to_string(path.join("metrics.jsonl")) else {
        return (current, losses);
    };
    for line in raw.lines() {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        current.step = v
            .get("step")
            .and_then(|x| x.as_u64())
            .unwrap_or(current.step as u64) as usize;
        current.epoch = v
            .get("epoch")
            .and_then(|x| x.as_u64())
            .unwrap_or(current.epoch);
        current.train_loss = v
            .get("train_loss")
            .and_then(|x| x.as_f64())
            .or_else(|| v.get("dpo_loss").and_then(|x| x.as_f64()))
            .or(current.train_loss);
        current.validation_loss = v
            .get("validation_loss")
            .and_then(|x| x.as_f64())
            .or(current.validation_loss);
        current.targets_per_second = v
            .get("targets_per_second")
            .and_then(|x| x.as_f64())
            .or(current.targets_per_second);
        current.elapsed_seconds = v
            .get("elapsed_seconds")
            .and_then(|x| x.as_f64())
            .unwrap_or(current.elapsed_seconds);
        current.cuda_process_mib = v
            .get("cuda_process_memory_mib")
            .and_then(|x| x.as_u64())
            .or(current.cuda_process_mib);
        current.cuda_used_mib = v
            .get("cuda_device_memory_used_mib")
            .and_then(|x| x.as_u64())
            .or(current.cuda_used_mib);
        current.cuda_free_mib = v
            .get("cuda_device_memory_free_mib")
            .and_then(|x| x.as_u64())
            .or(current.cuda_free_mib);
        if let Some(loss) = current.train_loss.filter(|x| x.is_finite()) {
            losses.push(loss);
        }
    }
    (current, losses)
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SystemRamSnapshot {
    total_kib: u64,
    available_kib: u64,
    used_kib: u64,
}

fn parse_meminfo(raw: &str) -> Option<SystemRamSnapshot> {
    let mut total_kib = None;
    let mut available_kib = None;
    for line in raw.lines() {
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("MemTotal:") => total_kib = parts.next().and_then(|x| x.parse::<u64>().ok()),
            Some("MemAvailable:") => {
                available_kib = parts.next().and_then(|x| x.parse::<u64>().ok())
            }
            _ => {}
        }
    }
    let total_kib = total_kib?;
    let available_kib = available_kib?.min(total_kib);
    Some(SystemRamSnapshot {
        total_kib,
        available_kib,
        used_kib: total_kib.saturating_sub(available_kib),
    })
}

fn system_memory() -> Option<SystemRamSnapshot> {
    let raw = fs::read_to_string("/proc/meminfo").ok()?;
    parse_meminfo(&raw)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct GpuLiveSnapshot {
    used_mib: Option<u64>,
    total_mib: Option<u64>,
    free_mib: Option<u64>,
    utilization_pct: Option<u64>,
    process_vram_mib: Option<u64>,
    available: bool,
}

fn parse_nvidia_smi_u64(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("N/A")
        || trimmed.eq_ignore_ascii_case("[N/A]")
        || trimmed.eq_ignore_ascii_case("[Not Supported]")
        || trimmed.eq_ignore_ascii_case("[Unknown Error]")
    {
        return None;
    }
    trimmed.parse::<u64>().ok()
}

fn parse_nvidia_smi_gpu(
    output: &str,
) -> Option<(Option<u64>, Option<u64>, Option<u64>, Option<u64>)> {
    let line = output.lines().map(str::trim).find(|l| !l.is_empty())?;
    let mut fields = line.split(',').map(str::trim);
    let used_mib = fields.next().and_then(parse_nvidia_smi_u64);
    let total_mib = fields.next().and_then(parse_nvidia_smi_u64);
    let free_mib = fields.next().and_then(parse_nvidia_smi_u64);
    let utilization_pct = fields.next().and_then(parse_nvidia_smi_u64);
    if used_mib.is_none() && total_mib.is_none() && free_mib.is_none() && utilization_pct.is_none()
    {
        return None;
    }
    Some((used_mib, total_mib, free_mib, utilization_pct))
}

fn parse_nvidia_smi_process_vram(output: &str, target_pid: u32) -> Option<u64> {
    let mut found = false;
    let mut total_mib = 0u64;
    for line in output.lines() {
        let mut fields = line.split(',').map(str::trim);
        let Some(pid) = fields.next().and_then(|v| v.parse::<u32>().ok()) else {
            continue;
        };
        if pid != target_pid {
            continue;
        }
        if let Some(mib) = fields.next().and_then(parse_nvidia_smi_u64) {
            total_mib = total_mib.saturating_add(mib);
            found = true;
        }
    }
    found.then_some(total_mib)
}

fn poll_nvidia_smi(target_pid: u32) -> GpuLiveSnapshot {
    let gpu_out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.used,memory.total,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ])
        .output();
    let (used_mib, total_mib, free_mib, utilization_pct, available) = match gpu_out {
        Ok(out) if out.status.success() => {
            let text = String::from_utf8_lossy(&out.stdout);
            match parse_nvidia_smi_gpu(&text) {
                Some((u, t, f, util)) => (u, t, f, util, true),
                None => (None, None, None, None, false),
            }
        }
        _ => (None, None, None, None, false),
    };
    let process_vram_mib = if available {
        Command::new("nvidia-smi")
            .args([
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ])
            .output()
            .ok()
            .filter(|out| out.status.success())
            .and_then(|out| {
                let text = String::from_utf8_lossy(&out.stdout);
                parse_nvidia_smi_process_vram(&text, target_pid)
            })
    } else {
        None
    };
    GpuLiveSnapshot {
        used_mib,
        total_mib,
        free_mib,
        utilization_pct,
        process_vram_mib,
        available,
    }
}

struct GpuPoller {
    stop: Arc<AtomicBool>,
    latest: Arc<Mutex<Option<GpuLiveSnapshot>>>,
    handle: Option<thread::JoinHandle<()>>,
}

impl GpuPoller {
    fn start(target_pid: u32) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let latest = Arc::new(Mutex::new(None));
        let stop_bg = Arc::clone(&stop);
        let latest_bg = Arc::clone(&latest);
        let handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                let snap = poll_nvidia_smi(target_pid);
                if let Ok(mut guard) = latest_bg.lock() {
                    *guard = Some(snap);
                }
                for _ in 0..10 {
                    if stop_bg.load(Ordering::Relaxed) {
                        break;
                    }
                    thread::sleep(Duration::from_millis(100));
                }
            }
        });
        Self {
            stop,
            latest,
            handle: Some(handle),
        }
    }

    fn snapshot(&self) -> Option<GpuLiveSnapshot> {
        self.latest.try_lock().ok().and_then(|guard| *guard)
    }
}

impl Drop for GpuPoller {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn format_gpu_status_lines(
    gpu_live: Option<GpuLiveSnapshot>,
    metrics: &LiveMetrics,
) -> (String, String) {
    let live = gpu_live.filter(|s| s.available);
    let (used, total, free, util, gpu_source) = if let Some(s) = live {
        let used = s.used_mib.or(metrics.cuda_used_mib);
        let free = s.free_mib.or(metrics.cuda_free_mib);
        let total = s
            .total_mib
            .or_else(|| used.zip(free).map(|(u, f)| u.saturating_add(f)));
        (used, total, free, s.utilization_pct, "nvidia-smi")
    } else if metrics.cuda_used_mib.is_some() || metrics.cuda_free_mib.is_some() {
        let used = metrics.cuda_used_mib;
        let free = metrics.cuda_free_mib;
        let total = used.zip(free).map(|(u, f)| u.saturating_add(f));
        (used, total, free, None, "metrics.jsonl fallback")
    } else {
        (None, None, None, None, "unavailable")
    };

    let fmt_mib = |v: Option<u64>| {
        v.map(|x| format!("{x} MiB"))
            .unwrap_or_else(|| "N/A".into())
    };
    let util_str = util
        .map(|u| format!("{u}%"))
        .unwrap_or_else(|| "N/A".into());
    let gpu_line = if gpu_source == "unavailable" {
        format!("GPU VRAM (total): N/A / N/A · free N/A   Util: N/A")
    } else {
        format!(
            "GPU VRAM (total): {} / {} · free {}   Util: {} ({gpu_source})",
            fmt_mib(used),
            fmt_mib(total),
            fmt_mib(free),
            util_str,
        )
    };

    let proc_line = if let Some(mib) = live.and_then(|s| s.process_vram_mib) {
        format!("Training process VRAM: {mib} MiB (nvidia-smi)")
    } else if let Some(mib) = metrics.cuda_process_mib {
        format!("Training process VRAM: {mib} MiB (metrics.jsonl fallback)")
    } else {
        "Training process VRAM: N/A".into()
    };

    (gpu_line, proc_line)
}
fn process_rss(pid: u32) -> Option<u64> {
    let raw = fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    raw.lines()
        .find(|line| line.starts_with("VmRSS:"))?
        .split_whitespace()
        .nth(1)?
        .parse::<u64>()
        .ok()
        .map(|kb| kb / 1024)
}
fn sparkline(values: &[f64], width: usize) -> String {
    const LEVELS: &[char] = &['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let tail = if values.len() > width {
        &values[values.len() - width..]
    } else {
        values
    };
    if tail.is_empty() {
        return "waiting for loss samples…".into();
    }
    let min = tail.iter().copied().fold(f64::INFINITY, f64::min);
    let max = tail.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span = (max - min).max(1e-9);
    tail.iter()
        .map(|v| LEVELS[(((*v - min) / span * 7.0).round() as usize).min(7)])
        .collect()
}
fn render_training_monitor(
    frame: &mut Frame,
    pid: u32,
    run_dir: Option<&Path>,
    started: Instant,
    total_steps: usize,
    steps_per_epoch: usize,
    done: bool,
    error: Option<&str>,
    gpu_live: Option<GpuLiveSnapshot>,
    kind: ActiveKind,
) -> ScreenHits {
    let area = frame.area();
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Length(11),
            Constraint::Length(4),
            Constraint::Min(3),
            Constraint::Length(3),
        ])
        .split(area);
    let (metrics, losses) = run_dir.map(live_metrics).unwrap_or_default();
    let avg = if losses.is_empty() {
        None
    } else {
        let tail = &losses[losses.len().saturating_sub(100)..];
        Some(tail.iter().sum::<f64>() / tail.len() as f64)
    };
    let ram_snap = system_memory();
    let rss = process_rss(pid);
    let pct = (metrics.step as f64 / total_steps.max(1) as f64).clamp(0.0, 1.0);
    frame.render_widget(Block::default().style(Style::default().bg(BG_DARK)), area);
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(
                " OCTOX ",
                Style::default()
                    .bg(ACCENT_RED)
                    .fg(FG_WHITE)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(" "),
            Span::styled(
                match kind {
                    ActiveKind::Pretrain => "TRAINING MONITOR",
                    ActiveKind::Sft => "SFT TRAINING MONITOR",
                    ActiveKind::Dpo => "DPO TRAINING MONITOR",
                },
                Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
            ),
            Span::raw("   "),
            Span::styled(
                if done { " FINISHED " } else { " RUNNING " },
                Style::default()
                    .bg(if done { BORDER_GRAY } else { ACCENT_RED })
                    .fg(FG_WHITE)
                    .add_modifier(Modifier::BOLD),
            ),
        ]))
        .block(
            Block::default()
                .borders(Borders::BOTTOM)
                .border_style(Style::default().fg(ACCENT_RED))
                .style(Style::default().bg(BG_DARK)),
        ),
        chunks[0],
    );
    let ram = match ram_snap {
        Some(r) => format!(
            "System RAM: {:.2}/{:.2} GiB used · {:.2} GiB available",
            r.used_kib as f64 / 1048576.0,
            r.total_kib as f64 / 1048576.0,
            r.available_kib as f64 / 1048576.0
        ),
        None => "System RAM: N/A".into(),
    };
    let (gpu_total_line, gpu_process_line) = format_gpu_status_lines(gpu_live, &metrics);
    let elapsed = if metrics.elapsed_seconds > 0.0 {
        metrics.elapsed_seconds
    } else {
        started.elapsed().as_secs_f64()
    };
    let average_step_seconds = (metrics.step > 0).then_some(elapsed / metrics.step as f64);
    let steps_done_in_epoch = if metrics.step == 0 {
        0
    } else {
        (metrics.step - 1) % steps_per_epoch.max(1) + 1
    };
    let epoch_elapsed = average_step_seconds.map(|v| v * steps_done_in_epoch as f64);
    let epoch_remaining = average_step_seconds
        .map(|v| v * steps_per_epoch.saturating_sub(steps_done_in_epoch) as f64);
    let total_remaining =
        average_step_seconds.map(|v| v * total_steps.saturating_sub(metrics.step) as f64);
    let mut top = vec![
        Line::from(format!(
            "Step {:>7}/{}   {:>5.1}%   Epoch {}   {:.1} tok/s",
            metrics.step,
            total_steps,
            pct * 100.0,
            metrics.epoch + 1,
            metrics.targets_per_second.unwrap_or(0.0)
        )),
        Line::from(format!(
            "Epoch time: {} elapsed · {} remaining",
            epoch_elapsed
                .map(format_duration)
                .unwrap_or_else(|| "—".into()),
            epoch_remaining
                .map(format_duration)
                .unwrap_or_else(|| "—".into())
        )),
        Line::from(format!(
            "Total time: {} elapsed · ETA {}",
            format_duration(elapsed),
            total_remaining
                .map(format_duration)
                .unwrap_or_else(|| "—".into())
        )),
        Line::from(format!(
            "{}: {:>9}     AVG100: {:>9}     Validation: {:>9}",
            match kind {
                ActiveKind::Dpo => "DPO loss",
                ActiveKind::Pretrain | ActiveKind::Sft => "Raw loss",
            },
            metrics
                .train_loss
                .map(|x| format!("{x:.5}"))
                .unwrap_or("—".into()),
            avg.map(|x| format!("{x:.5}")).unwrap_or("—".into()),
            metrics
                .validation_loss
                .map(|x| format!("{x:.5}"))
                .unwrap_or("—".into())
        )),
        Line::from(ram),
        Line::from(format!(
            "Training process RAM (RSS): {}",
            rss.map(|x| format!("{x} MiB")).unwrap_or("N/A".into())
        )),
        Line::from(gpu_total_line),
        Line::from(gpu_process_line),
    ];
    if let Some(e) = error {
        top.push(Line::styled(
            e,
            Style::default()
                .fg(ACCENT_RED_BRIGHT)
                .add_modifier(Modifier::BOLD),
        ));
    }
    frame.render_widget(
        Paragraph::new(top).block(themed_block(Span::styled(
            " LIVE STATUS ",
            Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
        ))),
        chunks[1],
    );
    let filled = (pct * 40.0) as usize;
    let progress_line = Line::from(vec![
        Span::styled("[", Style::default().fg(FG_MUTED)),
        Span::styled("█".repeat(filled), Style::default().fg(ACCENT_RED)),
        Span::styled("░".repeat(40 - filled), Style::default().fg(BORDER_GRAY)),
        Span::styled("] ", Style::default().fg(FG_MUTED)),
        Span::styled(
            format!("{:.1}%", pct * 100.0),
            Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
        ),
    ]);
    frame.render_widget(
        Paragraph::new(vec![
            progress_line,
            Line::from(Span::styled(
                format!(
                    "{}: {}",
                    match kind {
                        ActiveKind::Pretrain => "Output",
                        ActiveKind::Sft => "Output / adapters",
                        ActiveKind::Dpo => "Output / dpo",
                    },
                    run_dir
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "initializing run directory…".into())
                ),
                Style::default().fg(FG_GRAY),
            )),
        ])
        .block(themed_block(Span::styled(
            " PROGRESS ",
            Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
        ))),
        chunks[2],
    );
    let graph = sparkline(&losses, area.width.saturating_sub(4) as usize);
    frame.render_widget(
        Paragraph::new(vec![
            Line::from(Span::styled(graph, Style::default().fg(ACCENT_RED_BRIGHT))),
            Line::from(Span::styled(
                "Loss history · last 100 samples are averaged for AVG100; raw loss remains untouched.",
                Style::default().fg(FG_GRAY),
            )),
            Line::from(Span::styled(
                "AVG100 is display-only and does not affect gradients, optimizer, or BEST selection.",
                Style::default().fg(FG_MUTED),
            )),
        ])
        .block(themed_block(Span::styled(
            " LOSS GRAPH ",
            Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
        ))),
        chunks[3],
    );
    ScreenHits {
        buttons: render_button_bar(
            frame,
            chunks[4],
            &[(
                if done { "close" } else { "detach" },
                if done {
                    "Return (Enter)"
                } else {
                    "Detach (Q / Enter)"
                },
            )],
            Some(0),
        ),
        list: None,
    }
}
fn training_monitor(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    child: &mut std::process::Child,
    root: &Path,
    start_wall: std::time::SystemTime,
    total_steps: usize,
    steps_per_epoch: usize,
    kind: ActiveKind,
) -> Result<(), String> {
    let started = Instant::now();
    let gpu_poller = GpuPoller::start(child.id());
    let mut hits = ScreenHits::default();
    loop {
        let run_dir = match kind {
            ActiveKind::Pretrain => newest_run_dir(root, start_wall),
            ActiveKind::Sft | ActiveKind::Dpo => Some(root.to_path_buf()),
        };
        let status = child.try_wait().map_err(|e| e.to_string())?;
        let done = status.is_some();
        let gpu_live = gpu_poller.snapshot();
        terminal
            .draw(|frame| {
                hits = render_training_monitor(
                    frame,
                    child.id(),
                    run_dir.as_deref(),
                    started,
                    total_steps,
                    steps_per_epoch,
                    done,
                    None,
                    gpu_live,
                    kind,
                );
            })
            .map_err(|e| e.to_string())?;
        if !event::poll(Duration::from_millis(250)).map_err(|e| e.to_string())? {
            continue;
        }
        let event = event::read().map_err(|e| e.to_string())?;
        let should_close = match &event {
            Event::Key(key) if key.kind == KeyEventKind::Press => {
                done || matches!(
                    key.code,
                    KeyCode::Char('q')
                        | KeyCode::Char('Q')
                        | KeyCode::Enter
                        | KeyCode::Char(' ')
                        | KeyCode::Esc
                )
            }
            Event::Mouse(_) => mouse_left_click(&event)
                .and_then(|(column, row)| hits.button_at(column, row))
                .is_some(),
            _ => false,
        };
        if should_close {
            break;
        }
    }
    Ok(())
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum ActiveKind {
    #[default]
    Pretrain,
    Sft,
    Dpo,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct ActiveTraining {
    pid: u32,
    output: String,
    total_steps: usize,
    steps_per_epoch: usize,
    #[serde(default)]
    kind: ActiveKind,
}

fn active_training_path() -> std::path::PathBuf {
    Path::new("target").join("octox_active_training.json")
}
fn save_active_training(session: &ActiveTraining) -> Result<(), String> {
    fs::create_dir_all("target").map_err(|e| e.to_string())?;
    let bytes = serde_json::to_vec_pretty(session).map_err(|e| e.to_string())?;
    fs::write(active_training_path(), bytes).map_err(|e| e.to_string())
}
fn read_active_training() -> Option<ActiveTraining> {
    let raw = fs::read_to_string(active_training_path()).ok()?;
    serde_json::from_str(&raw).ok()
}
fn ensure_no_active_training() -> Result<(), String> {
    if let Some(active) = read_active_training() {
        if process_is_running(active.pid, active.kind) {
            return Err(format!(
                "training process {} is already running; press A to attach to it",
                active.pid
            ));
        }
        let _ = fs::remove_file(active_training_path());
    }
    Ok(())
}
fn process_is_running(pid: u32, kind: ActiveKind) -> bool {
    let stat_path = Path::new("/proc").join(pid.to_string()).join("stat");
    let Ok(stat) = fs::read_to_string(stat_path) else {
        return false;
    };
    let active_state = stat
        .rsplit_once(')')
        .and_then(|(_, tail)| tail.split_whitespace().next())
        .is_some_and(|state| state != "Z" && state != "X");
    let command_line = fs::read_to_string(Path::new("/proc").join(pid.to_string()).join("cmdline"))
        .unwrap_or_default();
    let expected = match kind {
        ActiveKind::Pretrain => command_line.split('\0').any(|arg| arg == "--cli-internal"),
        ActiveKind::Sft => command_line.split('\0').any(|arg| arg == "sft"),
        ActiveKind::Dpo => command_line.split('\0').any(|arg| arg == "dpo"),
    };
    active_state && expected
}

fn attach_active_training(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
) -> Result<bool, String> {
    let Some(session) = read_active_training() else {
        return Ok(false);
    };
    if !process_is_running(session.pid, session.kind) {
        let _ = fs::remove_file(active_training_path());
        return Ok(false);
    }
    attached_training_monitor(terminal, &session)?;
    if !process_is_running(session.pid, session.kind) {
        let _ = fs::remove_file(active_training_path());
    }
    Ok(true)
}

fn attached_training_monitor(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    session: &ActiveTraining,
) -> Result<(), String> {
    let started = Instant::now();
    let root = Path::new(&session.output);
    let gpu_poller = GpuPoller::start(session.pid);
    let mut hits = ScreenHits::default();
    loop {
        let run_dir = match session.kind {
            ActiveKind::Pretrain => newest_run_dir(root, std::time::UNIX_EPOCH),
            ActiveKind::Sft | ActiveKind::Dpo => Some(root.to_path_buf()),
        };
        let done = !process_is_running(session.pid, session.kind);
        let gpu_live = gpu_poller.snapshot();
        terminal
            .draw(|frame| {
                hits = render_training_monitor(
                    frame,
                    session.pid,
                    run_dir.as_deref(),
                    started,
                    session.total_steps,
                    session.steps_per_epoch,
                    done,
                    None,
                    gpu_live,
                    session.kind,
                );
            })
            .map_err(|e| e.to_string())?;
        if !event::poll(Duration::from_millis(250)).map_err(|e| e.to_string())? {
            if done {
                break;
            }
            continue;
        }
        let event = event::read().map_err(|e| e.to_string())?;
        let should_close = match &event {
            Event::Key(key) if key.kind == KeyEventKind::Press => {
                done || matches!(
                    key.code,
                    KeyCode::Char('q')
                        | KeyCode::Char('Q')
                        | KeyCode::Enter
                        | KeyCode::Char(' ')
                        | KeyCode::Esc
                )
            }
            Event::Mouse(_) => mouse_left_click(&event)
                .and_then(|(column, row)| hits.button_at(column, row))
                .is_some(),
            _ => false,
        };
        if should_close || done {
            break;
        }
    }
    Ok(())
}

fn launch(
    settings: &Settings,
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    resume_from: Option<&Path>,
) -> Result<(), String> {
    ensure_no_active_training()?;
    if resume_from.is_none() {
        validate_settings(settings)?;
    }
    let d = data_info(&settings.data)?;
    let resume_config = if let Some(checkpoint_path) = resume_from {
        let run_path = checkpoint_path
            .parent()
            .ok_or("checkpoint directory has no parent run directory")?
            .join("run.json");
        let raw = fs::read(&run_path).map_err(|e| {
            format!(
                "cannot read source run configuration {}: {e}",
                run_path.display()
            )
        })?;
        Some(
            serde_json::from_slice::<serde_json::Value>(&raw)
                .map_err(|e| format!("invalid source run configuration: {e}"))?,
        )
    } else {
        None
    };
    let batch_size = resume_config
        .as_ref()
        .and_then(|v| v.get("batch_size"))
        .and_then(|v| v.as_u64())
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(settings.batch);
    if !(1..=64).contains(&batch_size) {
        return Err(format!(
            "checkpoint batch size must be 1..=64, got {batch_size}"
        ));
    }
    let steps_per_epoch = d.windows.div_ceil(batch_size as u64) as usize;
    let completed_updates = resume_from
        .and_then(|path| fs::read(path.join("checkpoint.json")).ok())
        .and_then(|raw| serde_json::from_slice::<serde_json::Value>(&raw).ok())
        .and_then(|value| value.get("completed_updates").and_then(|v| v.as_u64()))
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(0);
    let minimum_resume_epochs = completed_updates / steps_per_epoch + 1;
    let target_epochs = if resume_from.is_some() {
        settings.epochs.max(minimum_resume_epochs)
    } else {
        settings.epochs
    };
    let total_steps = steps_per_epoch * target_epochs;
    let exe = env::current_exe().map_err(|e| e.to_string())?;
    let mut args = vec![
        "--cli-internal".into(),
        "--data-dir".into(),
        settings.data.clone(),
        "--output-dir".into(),
        settings.output.clone(),
        "--epochs".into(),
        target_epochs.to_string(),
        "--batch-size".into(),
        settings.batch.to_string(),
        "--lr".into(),
        settings.lr.to_string(),
        "--warmup-steps".into(),
        settings.warmup.to_string(),
        "--validation-interval".into(),
        settings.val_interval.to_string(),
        "--validation-batches".into(),
        settings.val_batches.to_string(),
        "--seed".into(),
        settings.seed.to_string(),
        "--matrix-kernel".into(),
        "lowrank".into(),
    ];
    if resume_config.is_none() {
        args.extend([
            "--d-model".into(),
            settings.d_model.to_string(),
            "--n-heads".into(),
            settings.n_heads.to_string(),
            "--d-ff".into(),
            settings.d_ff.to_string(),
            "--n-layers".into(),
            settings.n_layers.to_string(),
            "--lowrank-rank".into(),
            settings.lowrank_rank.to_string(),
        ]);
    }
    if resume_config.is_none() {
        args.extend([
            "--optimizer".into(),
            settings.optimizer.to_ascii_lowercase(),
            "--min-lr-ratio".into(),
            settings.min_lr_ratio.to_string(),
            "--grad-clip".into(),
            settings.grad_clip.to_string(),
            "--beta2".into(),
            settings.beta_2.to_string(),
            "--weight-decay".into(),
            settings.weight_decay.to_string(),
            "--stage".into(),
            settings.stage.trim().to_owned(),
        ]);
        if !settings.weight_decay_exclusions {
            args.push("--no-weight-decay-exclusions".into());
        }
    }
    if resume_config.is_none() && settings.lowrank_cpu_offload {
        args.push("--lowrank-cpu-offload".into());
    }
    if resume_config.is_none() && settings.tied {
        args.push("--tie-weights".into());
    }
    if resume_config.is_none() && settings.checkpoint {
        args.extend(["--gradient-checkpointing".into(), "balanced".into()]);
    }
    if resume_config.is_none() && settings.moe {
        args.push("--moe".into());
        args.extend([
            "--moe-experts".into(),
            settings.moe_experts.to_string(),
            "--moe-start-layer".into(),
            settings.moe_start_layer.to_string(),
        ]);
    }
    if let Some(config) = resume_config.as_ref() {
        let string = |key: &str| {
            config
                .get(key)
                .and_then(|v| v.as_str())
                .map(str::to_owned)
                .ok_or_else(|| format!("checkpoint run.json is missing {key}"))
        };
        let number = |key: &str| {
            config
                .get(key)
                .and_then(|v| v.as_u64())
                .ok_or_else(|| format!("checkpoint run.json is missing numeric {key}"))
        };
        let float = |key: &str| {
            config
                .get(key)
                .and_then(|v| v.as_f64())
                .ok_or_else(|| format!("checkpoint run.json is missing numeric {key}"))
        };
        let boolean = |key: &str| {
            config
                .get(key)
                .and_then(|v| v.as_bool())
                .ok_or_else(|| format!("checkpoint run.json is missing boolean {key}"))
        };
        let saved_validation_batches = string("validation_batches")?;
        let validation_batches = if saved_validation_batches.starts_with("full validation") {
            0
        } else {
            saved_validation_batches
                .split_whitespace()
                .next()
                .ok_or("invalid saved validation_batches")?
                .parse::<usize>()
                .map_err(|_| "invalid saved validation_batches")?
        };
        args.extend([
            "--resume-from".into(),
            resume_from.unwrap().display().to_string(),
            "--stage".into(),
            string("stage")?,
            "--batch-size".into(),
            batch_size.to_string(),
            "--lr".into(),
            float("learning_rate")?.to_string(),
            "--warmup-steps".into(),
            number("warmup_steps")?.to_string(),
            "--min-lr-ratio".into(),
            float("min_lr_ratio")?.to_string(),
            "--validation-interval".into(),
            number("validation_interval_updates")?.to_string(),
            "--validation-batches".into(),
            validation_batches.to_string(),
            "--seed".into(),
            number("seed")?.to_string(),
            "--beta2".into(),
            float("adamw_beta_2")?.to_string(),
            "--weight-decay".into(),
            float("weight_decay")?.to_string(),
        ]);
        if let Some(clipping) = config.get("gradient_clipping").and_then(|v| v.as_str()) {
            if let Some(value) = clipping.strip_prefix("global_norm:") {
                args.extend(["--grad-clip".into(), value.to_string()]);
            }
        }
        if !boolean("exclude_weight_decay_from_embeddings_norms_and_lm_head")? {
            args.push("--no-weight-decay-exclusions".into());
        }
        if boolean("tie_weights")? {
            args.push("--tie-weights".into());
        } else {
            args.push("--untie-weights".into());
        }
        if boolean("gradient_checkpointing")? {
            args.extend(["--gradient-checkpointing".into(), "balanced".into()]);
        }
        if boolean("moe_enabled")? {
            args.extend([
                "--moe".into(),
                "--moe-experts".into(),
                number("moe_experts")?.to_string(),
                "--moe-start-layer".into(),
                number("moe_start_layer")?.to_string(),
            ]);
        }
        let saved_matrix_kernel = config
            .get("matrix_kernel")
            .and_then(|v| v.as_str())
            .unwrap_or("lowrank");
        if saved_matrix_kernel != "lowrank" {
            return Err(format!(
                "checkpoint uses unsupported matrix kernel '{saved_matrix_kernel}'; only lowrank can be resumed"
            ));
        }
        args.extend(["--matrix-kernel".into(), "lowrank".to_owned()]);
        let saved_offload = config
            .get("lowrank_cpu_offload")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if settings.lowrank_cpu_offload != saved_offload {
            return Err(format!(
                "checkpoint uses lowrank_cpu_offload={saved_offload}; match the same setting before resuming"
            ));
        }
        if saved_offload {
            args.push("--lowrank-cpu-offload".into());
        }
        let saved_optimizer = string("optimizer")?;
        args.extend([
            "--optimizer".into(),
            if saved_optimizer.contains("Muon") {
                "muon".to_owned()
            } else {
                "adamw".to_owned()
            },
        ]);
        let saved_d_model = config
            .get("d_model")
            .and_then(|v| v.as_u64())
            .unwrap_or(trainer::D_MODEL as u64);
        let saved_heads = config
            .get("heads")
            .and_then(|v| v.as_u64())
            .unwrap_or(trainer::HEADS as u64);
        let saved_d_ff = config
            .get("d_ff")
            .and_then(|v| v.as_u64())
            .unwrap_or(trainer::D_FF as u64);
        let saved_layers = config
            .get("layers")
            .and_then(|v| v.as_u64())
            .unwrap_or(trainer::LAYERS as u64);
        let saved_rank = config
            .get("lowrank_rank")
            .and_then(|v| v.as_u64())
            .unwrap_or(64);
        args.extend([
            "--d-model".into(),
            saved_d_model.to_string(),
            "--n-heads".into(),
            saved_heads.to_string(),
            "--d-ff".into(),
            saved_d_ff.to_string(),
            "--n-layers".into(),
            saved_layers.to_string(),
            "--lowrank-rank".into(),
            saved_rank.to_string(),
        ]);
    }
    let start_wall = std::time::SystemTime::now();
    let mut cmd = Command::new("setsid");
    cmd.arg(exe).args(args);
    if settings.lowrank_cpu_offload {
        if settings.offload_vram_budget_mib > 0 {
            cmd.env(
                "OCTOX_OFFLOAD_VRAM_BUDGET_MIB",
                settings.offload_vram_budget_mib.to_string(),
            );
        }
        cmd.env(
            "OCTOX_OFFLOAD_GPU_CKPT",
            if settings.offload_gpu_ckpt { "1" } else { "0" },
        );
    }
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("failed to launch detached trainer (setsid): {e}"))?;
    let session = ActiveTraining {
        pid: child.id(),
        output: settings.output.clone(),
        total_steps,
        steps_per_epoch,
        kind: ActiveKind::Pretrain,
    };
    if let Err(error) = save_active_training(&session) {
        let _ = child.kill();
        let _ = child.wait();
        return Err(error);
    }
    training_monitor(
        terminal,
        &mut child,
        Path::new(&settings.output),
        start_wall,
        total_steps,
        steps_per_epoch,
        ActiveKind::Pretrain,
    )?;
    if child.try_wait().map_err(|e| e.to_string())?.is_none() {
        return Err("Detached from training monitor; training continues in the background.".into());
    }
    let status = child.wait().map_err(|e| e.to_string())?;
    let _ = fs::remove_file(active_training_path());
    if !status.success() {
        return Err(format!("trainer exited with {status}"));
    }
    Ok(())
}
struct TuiGuard;
impl TuiGuard {
    fn enter() -> Result<Self, String> {
        enable_raw_mode().map_err(|e| e.to_string())?;
        if let Err(error) = execute!(
            io::stdout(),
            EnterAlternateScreen,
            EnableMouseCapture,
            TerminalClear(ClearType::All),
            MoveTo(0, 0),
            Hide
        ) {
            let _ = disable_raw_mode();
            return Err(error.to_string());
        }
        Ok(Self)
    }
}
impl Drop for TuiGuard {
    fn drop(&mut self) {
        // Restore the user's terminal even when a nested TUI screen returns an error.
        let _ = execute!(
            io::stdout(),
            Show,
            DisableMouseCapture,
            TerminalClear(ClearType::All),
            MoveTo(0, 0),
            LeaveAlternateScreen
        );
        let _ = disable_raw_mode();
    }
}

/// Temporarily hand the mouse back to the terminal so drag-selection and copy work.
struct MouseCapturePause;
impl MouseCapturePause {
    fn enter() -> Self {
        let _ = execute!(io::stdout(), DisableMouseCapture);
        Self
    }
}
impl Drop for MouseCapturePause {
    fn drop(&mut self) {
        let _ = execute!(io::stdout(), EnableMouseCapture);
    }
}
fn checkpoint_manager_from_settings(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    settings: &Settings,
) -> Result<Option<PathBuf>, String> {
    let manifest_path = Path::new(&settings.data).join("manifest.json");
    let manifest_raw = fs::read_to_string(&manifest_path)
        .map_err(|e| format!("{}: {e}", manifest_path.display()))?;
    let manifest: serde_json::Value =
        serde_json::from_str(&manifest_raw).map_err(|e| e.to_string())?;
    let tokenizer_sha256 = manifest
        .get("tokenizer_sha256")
        .and_then(|value| value.as_str())
        .ok_or("dataset manifest has no tokenizer SHA-256")?;
    checkpoint_manager(terminal, Path::new(&settings.output), tokenizer_sha256)
}

fn tui() -> Result<(), String> {
    let mut settings = fs::read_to_string("target/octox_tui.json")
        .ok()
        .and_then(|raw| serde_json::from_str::<Settings>(&raw).ok())
        .unwrap_or_default();
    let mut selected = 0usize;
    let mut list_state = ListState::default();
    let mut hits = ScreenHits::default();
    let mut focus = Focus::Content;
    let mut message = if read_active_training()
        .is_some_and(|session| process_is_running(session.pid, session.kind))
    {
        "Training is active in background. Click Attach[A] or press A to reattach to its monitor."
            .to_string()
    } else {
        "Ready. Select a setting to configure your training run.".to_string()
    };
    let _guard = TuiGuard::enter()?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = ratatui::Terminal::new(backend).map_err(|e| e.to_string())?;
    loop {
        terminal
            .draw(|frame| {
                hits = render(frame, &settings, selected, &message, &mut list_state, focus);
            })
            .map_err(|e| e.to_string())?;
        if !event::poll(Duration::from_millis(200)).map_err(|e| e.to_string())? {
            continue;
        }
        let event = event::read().map_err(|e| e.to_string())?;
        let key_code = if let Some((column, row)) = mouse_left_click(&event) {
            if let Some((button_index, action)) = hits.button_hit_at(column, row) {
                focus = Focus::Button(button_index);
                match action {
                    "start" => Some(KeyCode::Char('s')),
                    "attach" => Some(KeyCode::Char('a')),
                    "checkpoints" => Some(KeyCode::Char('c')),
                    "inference" => Some(KeyCode::Char('i')),
                    "posttrain" => Some(KeyCode::Char('l')),
                    "quit" => Some(KeyCode::Char('q')),
                    _ => None,
                }
            } else if let Some((index, _)) = hits.row_at(column, row) {
                focus = Focus::Content;
                selected = index;
                continue;
            } else {
                continue;
            }
        } else if let Some(delta) = mouse_wheel_delta(&event) {
            let len = setting_groups().len();
            if delta < 0 {
                selected = selected.saturating_sub(1);
            } else {
                selected = (selected + 1).min(len.saturating_sub(1));
            }
            continue;
        } else if let Event::Key(key) = event {
            if key.kind != KeyEventKind::Press {
                continue;
            }
            let button_count = hits.buttons.len();
            match key.code {
                KeyCode::Tab => {
                    focus = focus_next(focus, button_count, true);
                    continue;
                }
                KeyCode::BackTab => {
                    focus = focus_prev(focus, button_count, true);
                    continue;
                }
                KeyCode::Left | KeyCode::Right if matches!(focus, Focus::Button(_)) => {
                    focus = focus_step_button(
                        focus,
                        button_count,
                        if key.code == KeyCode::Left { -1 } else { 1 },
                    );
                    continue;
                }
                KeyCode::Enter | KeyCode::Char(' ') if matches!(focus, Focus::Button(_)) => {
                    match focus_index(focus)
                        .and_then(|index| hits.buttons.get(index))
                        .map(|button| button.action)
                    {
                        Some("start") => Some(KeyCode::Char('s')),
                        Some("attach") => Some(KeyCode::Char('a')),
                        Some("checkpoints") => Some(KeyCode::Char('c')),
                        Some("inference") => Some(KeyCode::Char('i')),
                        Some("posttrain") => Some(KeyCode::Char('l')),
                        Some("quit") => Some(KeyCode::Char('q')),
                        _ => continue,
                    }
                }
                other => Some(other),
            }
        } else {
            continue;
        };
        let Some(key_code) = key_code else {
            continue;
        };
        let row_count = setting_groups().len();
        match key_code {
            KeyCode::Char('q') | KeyCode::Char('Q') => {
                save(&settings);
                break;
            }
            KeyCode::Char('i') | KeyCode::Char('I') => {
                match inference_playground(&mut terminal, &settings) {
                    Ok(()) => message = "Returned from Inference Playground.".into(),
                    Err(error) => message = format!("Inference unavailable: {error}"),
                }
            }
            KeyCode::Char('a') | KeyCode::Char('A') => {
                match attach_active_training(&mut terminal) {
                    Ok(true) => {
                        message =
                            "Training monitor closed; training continues in background.".into()
                    }
                    Ok(false) => message = "No active training process found.".into(),
                    Err(error) => message = format!("Cannot attach to training: {error}"),
                }
            }
            KeyCode::Char('l') | KeyCode::Char('L') => {
                match sft_training_screen(&mut terminal, &settings) {
                    Ok(()) => message = "Returned from Post-training.".into(),
                    Err(error) => message = format!("Post-training screen unavailable: {error}"),
                }
            }
            KeyCode::Char('c') | KeyCode::Char('C') => {
                match checkpoint_manager_from_settings(&mut terminal, &settings) {
                    Ok(Some(checkpoint_path)) => {
                        save(&settings);
                        match launch(&settings, &mut terminal, Some(&checkpoint_path)) {
                            Ok(()) => {
                                message = format!(
                                    "Resumed training from {} successfully.",
                                    checkpoint_path.display()
                                )
                            }
                            Err(error) => message = format!("Resume failed: {error}"),
                        }
                    }
                    Ok(None) => message = "Returned from Checkpoint Manager.".into(),
                    Err(error) => message = format!("Checkpoints unavailable: {error}"),
                }
            }
            KeyCode::Char('s') | KeyCode::Char('S') => {
                save(&settings);
                match launch(&settings, &mut terminal, None) {
                    Ok(()) => message = "Training completed successfully.".into(),
                    Err(error) => message = error,
                }
            }
            KeyCode::Up if focus == Focus::Content => selected = selected.saturating_sub(1),
            KeyCode::Down if focus == Focus::Content => {
                selected = (selected + 1).min(row_count.saturating_sub(1))
            }
            KeyCode::PageUp if focus == Focus::Content => selected = selected.saturating_sub(10),
            KeyCode::PageDown if focus == Focus::Content => {
                selected = (selected + 10).min(row_count.saturating_sub(1))
            }
            KeyCode::Home if focus == Focus::Content => selected = 0,
            KeyCode::End if focus == Focus::Content => selected = row_count.saturating_sub(1),
            KeyCode::Enter if focus == Focus::Content => {
                let group_index = settings_group_screen(&mut terminal, &mut settings, selected)
                    .map_err(|e| e.to_string())?;
                selected = group_index.min(row_count.saturating_sub(1));
                save(&settings);
                message = format!(
                    "Returned from settings group: {}.",
                    setting_groups()
                        .get(selected)
                        .map(|group| group.title)
                        .unwrap_or("settings")
                );
            }
            _ => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod sft_tui_tests {
    use super::{
        ACCENT_RED_BRIGHT, ActiveKind, ActiveTraining, BG_PANEL, BORDER_GRAY, ButtonHit, Focus,
        ListHit, ScreenHits, Settings, SftSettings, TextEditor, adapter_step_from_path,
        allocate_posttrain_output_dir, apply_setting_value,
        apply_sft_setting_value, discover_compatible_adapters, focus_next, focus_prev,
        focus_step_button, format_command, inference_adapter_search_dirs, is_toggle_setting,
        log_tail, render, render_inference_playground, render_settings_group,
        render_sft_group_screen, render_sft_screen, render_training_monitor, setting_groups,
        visible_prompt_window,
        setting_help, setting_rows, sft_cli_args, sft_output_preflight, sft_resource_estimate,
        sft_setting_groups, sft_setting_help, sft_setting_rows, sft_steps_per_epoch,
        toggle_setting, validate_settings, validate_sft_settings, dpo_cli_args,
        dpo_init_adapter_preflight, dpo_output_preflight, dpo_steps_per_epoch, latest_sft_adapter,
        live_metrics, resolve_dpo_init_adapter, sft_lora_config, validate_dpo_settings,
        validate_dpo_values, DataInfo, model_active_parameter_count, model_adamw_parameter_count,
        model_muon_parameter_count, model_parameter_count,
    };
    use octox::sft::adapter::{AdapterMetadata, ModelConfigRecord};
    use octox::sft::cli::SFT_EXAMPLE_JSONL;
    use octox::sft::lora::LoraConfig;
    use ratatui::{Terminal, backend::TestBackend, layout::Rect, widgets::ListState};

    #[test]
    fn screen_hits_map_buttons_and_scrolled_list_rows() {
        let hits = ScreenHits {
            buttons: vec![ButtonHit {
                action: "start",
                area: Rect::new(2, 5, 10, 3),
            }],
            list: Some(ListHit {
                area: Rect::new(0, 0, 20, 10),
                offset: 4,
                len: 12,
            }),
        };
        assert_eq!(hits.button_at(2, 5), Some("start"));
        assert_eq!(hits.button_at(11, 7), Some("start"));
        assert_eq!(hits.button_at(12, 5), None);
        assert_eq!(hits.button_at(2, 8), None);
        assert_eq!(hits.row_at(1, 1), Some((4, 0)));
        assert_eq!(hits.row_at(18, 8), Some((11, 7)));
        assert_eq!(hits.row_at(19, 1), None);
        assert_eq!(hits.row_at(0, 1), None);
        assert_eq!(hits.row_at(1, 0), None);
        assert_eq!(hits.row_at(1, 9), None);

        let clipped = ScreenHits {
            buttons: Vec::new(),
            list: Some(ListHit {
                area: Rect::new(0, 0, 20, 10),
                offset: 10,
                len: 12,
            }),
        };
        assert_eq!(clipped.row_at(1, 1), Some((10, 0)));
        assert_eq!(clipped.row_at(1, 2), Some((11, 1)));
        assert_eq!(clipped.row_at(1, 3), None);
    }

    #[test]
    fn screens_render_clickable_controls_and_scroll_selection() {
        let mut terminal = Terminal::new(TestBackend::new(80, 30)).unwrap();
        let settings = Settings::default();
        let mut state = ListState::default();
        let mut hits = ScreenHits::default();
        terminal
            .draw(|frame| {
                hits = render(frame, &settings, 2, "ready", &mut state, Focus::Content);
            })
            .unwrap();
        for action in ["start", "attach", "checkpoints", "inference", "posttrain", "quit"] {
            assert!(
                hits.buttons.iter().any(|button| button.action == action),
                "missing main-screen button {action}"
            );
        }
        assert!(buffer_text(&terminal).contains("PostTrain"));
        assert_eq!(state.selected(), Some(2));
        let list = hits.list.as_ref().unwrap();
        assert_eq!(list.len, setting_groups().len());
        assert_eq!(
            hits.row_at(list.area.x + 1, list.area.y + 1),
            Some((state.offset(), 0))
        );

        let sft = SftSettings::default();
        let mut sft_state = ListState::default();
        let mut sft_hits = ScreenHits::default();
        terminal
            .draw(|frame| {
                sft_hits =
                    render_sft_screen(frame, &sft, 1, "ready", &mut sft_state, Focus::Content);
            })
            .unwrap();
        for action in ["start_sft", "start_dpo", "back"] {
            assert!(
                sft_hits
                    .buttons
                    .iter()
                    .any(|button| button.action == action),
                "missing SFT-screen button {action}"
            );
        }
        let sft_text = buffer_text(&terminal);
        assert!(sft_text.contains("POST-TRAINING · SFT + DPO"));
        assert!(sft_text.contains("Start SFT+LoRA (S)"));
        assert!(sft_text.contains("Start DPO (D)"));
        assert!(sft_text.contains("octox dpo"));
        assert_eq!(sft_state.selected(), Some(1));
        let list = sft_hits.list.as_ref().unwrap();
        assert_eq!(list.len, sft_setting_groups().len());
        assert_eq!(
            sft_hits.row_at(list.area.x + 1, list.area.y + 1),
            Some((sft_state.offset(), 0))
        );

        let mut inference_hits = ScreenHits::default();
        terminal
            .draw(|frame| {
                inference_hits = render_inference_playground(
                    frame,
                    "model",
                    "line\nline",
                    &TextEditor::new("prompt"),
                    "ready",
                    "Auto",
                    0,
                    true,
                    Focus::Content,
                );
            })
            .unwrap();
        for action in ["generate", "back"] {
            assert!(
                inference_hits
                    .buttons
                    .iter()
                    .any(|button| button.action == action),
                "missing inference-screen button {action}"
            );
        }
        let inference_text = buffer_text(&terminal);
        assert!(inference_text.contains("PROMPT [Auto]"));
        assert!(inference_text.contains("F2 format"));
    }

    fn buffer_text(terminal: &Terminal<TestBackend>) -> String {
        terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect()
    }

    #[test]
    fn settings_groups_cover_every_parameter_once() {
        let rows = setting_rows(&Settings::default());
        let mut seen = vec![false; rows.len()];
        for group in setting_groups() {
            assert!(!group.title.is_empty());
            assert!(!group.summary.is_empty());
            assert!(!group.indices.is_empty());
            for &index in group.indices {
                assert!(index < seen.len(), "group index {index} out of range");
                assert!(!seen[index], "duplicate group index {index}");
                seen[index] = true;
                let help = setting_help(index);
                assert!(!help.description.is_empty());
                assert!(!help.expected.is_empty());
            }
        }
        assert!(
            seen.into_iter().all(|covered| covered),
            "pretraining groups must cover every setting row"
        );

        let sft_rows = sft_setting_rows(&SftSettings::default());
        let mut seen = vec![false; sft_rows.len()];
        for group in sft_setting_groups() {
            assert!(!group.title.is_empty());
            assert!(!group.summary.is_empty());
            assert!(!group.indices.is_empty());
            for &index in group.indices {
                assert!(index < seen.len(), "SFT group index {index} out of range");
                assert!(!seen[index], "duplicate SFT group index {index}");
                seen[index] = true;
                let help = sft_setting_help(index);
                assert!(!help.description.is_empty());
                assert!(!help.expected.is_empty());
            }
        }
        assert!(
            seen.into_iter().all(|covered| covered),
            "SFT groups must cover every setting row"
        );
    }

    #[test]
    fn group_screens_render_help_and_navigation_buttons() {
        let mut terminal = Terminal::new(TestBackend::new(100, 30)).unwrap();
        let mut settings = Settings::default();
        settings.batch = 16;
        let rows = setting_rows(&settings);
        let mut state = ListState::default();
        let mut hits = ScreenHits::default();
        terminal
            .draw(|frame| {
                hits =
                    render_settings_group(frame, &rows, 1, 0, "ready", &mut state, Focus::Content);
            })
            .unwrap();
        for action in ["prev", "all", "next"] {
            assert!(
                hits.buttons.iter().any(|button| button.action == action),
                "missing group-screen button {action}"
            );
        }
        let list = hits.list.as_ref().unwrap();
        assert_eq!(list.len, setting_groups()[1].indices.len());
        assert_eq!(
            hits.row_at(list.area.x + 1, list.area.y + 1),
            Some((state.offset(), 0))
        );
        let text = buffer_text(&terminal);
        assert!(text.contains("SETTINGS · Training"), "missing group header");
        assert!(text.contains("SETTING HELP"), "missing help panel");
        assert!(text.contains("DESCRIPTION"), "missing description section");
        assert!(
            text.contains("EXPECTED INPUT"),
            "missing expected input section"
        );
        assert!(
            text.contains("Integer 1..=64"),
            "missing batch-size expected hint"
        );

        let mut sft = SftSettings::default();
        sft.validation_interval = 100;
        let sft_rows = sft_setting_rows(&sft);
        let mut sft_state = ListState::default();
        let mut sft_hits = ScreenHits::default();
        terminal
            .draw(|frame| {
                sft_hits = render_sft_group_screen(
                    frame,
                    &sft_rows,
                    1,
                    0,
                    "ready",
                    &mut sft_state,
                    Focus::Content,
                );
            })
            .unwrap();
        for action in ["prev", "all", "next"] {
            assert!(
                sft_hits
                    .buttons
                    .iter()
                    .any(|button| button.action == action),
                "missing SFT group-screen button {action}"
            );
        }
        let list = sft_hits.list.as_ref().unwrap();
        assert_eq!(list.len, sft_setting_groups()[1].indices.len());
        let text = buffer_text(&terminal);
        assert!(
            text.contains("POST-TRAINING · Training"),
            "missing post-training group header"
        );
        assert!(text.contains("SETTING HELP"), "missing SFT help panel");
        assert!(
            text.contains("Positive integer steps"),
            "missing SFT validation expected hint"
        );
    }

    #[test]
    fn text_editor_supports_typo_correction() {
        let mut editor = TextEditor::new("learing");
        assert_eq!(editor.cursor, 7);
        for _ in 0..3 {
            editor.left();
        }
        editor.insert('n');
        assert_eq!(editor.text(), "learning");
        assert_eq!(editor.cursor, 5);

        editor.home();
        editor.delete();
        assert_eq!(editor.text(), "earning");
        editor.insert('l');
        assert_eq!(editor.text(), "learning");

        editor.end();
        editor.insert('x');
        editor.backspace();
        assert_eq!(editor.text(), "learning");

        editor.home();
        editor.right();
        editor.delete();
        assert_eq!(editor.text(), "larning");
        editor.insert('e');
        assert_eq!(editor.text(), "learning");

        editor.end();
        editor.left();
        editor.insert('!');
        assert_eq!(editor.text(), "learnin!g");
        editor.backspace();
        editor.right();
        editor.insert('x');
        assert_eq!(editor.text(), "learningx");

        let mut words = TextEditor::new("hello wrld");
        words.delete_word_back();
        assert_eq!(words.text(), "hello ");
        words.insert('w');
        words.insert('o');
        words.insert('r');
        words.insert('l');
        words.insert('d');
        assert_eq!(words.text(), "hello world");

        words.clear();
        assert_eq!(words.text(), "");
        assert_eq!(words.cursor, 0);
        words.backspace();
        words.delete();
        words.left();
        words.right();
        assert_eq!(words.text(), "");
    }

    #[test]
    fn inference_prompt_window_follows_cursor_and_supports_mid_string_edits() {
        let mut editor = TextEditor::new("hello world");
        editor.home();
        for _ in 0..5 {
            editor.right();
        }
        editor.insert(',');
        assert_eq!(editor.text(), "hello, world");
        editor.left();
        editor.delete();
        assert_eq!(editor.text(), "hello world");
        editor.home();
        editor.end();
        editor.insert('!');
        assert_eq!(editor.text(), "hello world!");
        editor.delete_word_back();
        assert_eq!(editor.text(), "hello ");

        let mut long = TextEditor::new("0123456789");
        long.home();
        let (visible, cursor) = visible_prompt_window(&long, 4);
        assert_eq!(visible, "0123");
        assert_eq!(cursor, 0);
        long.end();
        let (visible, cursor) = visible_prompt_window(&long, 4);
        assert_eq!(visible, "789");
        assert_eq!(cursor, 3);
        long.left();
        long.left();
        let (visible, cursor) = visible_prompt_window(&long, 4);
        assert_eq!(visible, "5678");
        assert_eq!(cursor, 3);
    }

    #[test]
    fn training_monitor_renders_progress_and_loss_graph() {
        let dir = std::env::temp_dir().join(format!("octox_monitor_graph_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut metrics = String::new();
        for (step, loss) in [5.0, 4.5, 3.8, 3.1, 2.7, 2.2, 1.9, 1.5]
            .into_iter()
            .enumerate()
        {
            metrics.push_str(&format!(
                "{{\"step\":{},\"epoch\":0,\"train_loss\":{loss},\"elapsed_seconds\":{}}}\n",
                step + 1,
                step + 1
            ));
        }
        std::fs::write(dir.join("metrics.jsonl"), metrics).unwrap();

        let mut terminal = Terminal::new(TestBackend::new(100, 30)).unwrap();
        let mut hits = ScreenHits::default();
        terminal
            .draw(|frame| {
                hits = render_training_monitor(
                    frame,
                    std::process::id(),
                    Some(&dir),
                    std::time::Instant::now(),
                    10,
                    5,
                    false,
                    None,
                    None,
                    ActiveKind::Pretrain,
                );
            })
            .unwrap();
        let text = buffer_text(&terminal);
        assert!(text.contains("PROGRESS"), "progress panel missing");
        assert!(text.contains("80.0%"), "progress percentage missing");
        assert!(text.contains("LOSS GRAPH"), "loss graph panel missing");
        assert!(text.contains('▇'), "loss graph levels missing");
        assert!(text.contains('▆'), "loss graph levels missing");
        assert!(text.contains('▄'), "loss graph levels missing");
        assert!(text.contains('▃'), "loss graph levels missing");
        assert!(text.contains('▁'), "loss graph levels missing");
        assert_eq!(hits.buttons.len(), 1);
        assert_eq!(hits.buttons[0].action, "detach");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn focus_cycles_like_window_tab_order() {
        assert_eq!(focus_next(Focus::Content, 3, true), Focus::Button(0));
        assert_eq!(focus_next(Focus::Button(0), 3, true), Focus::Button(1));
        assert_eq!(focus_next(Focus::Button(2), 3, true), Focus::Content);
        assert_eq!(focus_prev(Focus::Content, 3, true), Focus::Button(2));
        assert_eq!(focus_prev(Focus::Button(0), 3, true), Focus::Content);
        assert_eq!(focus_prev(Focus::Button(2), 3, true), Focus::Button(1));
        assert_eq!(focus_next(Focus::Button(0), 2, false), Focus::Button(1));
        assert_eq!(focus_next(Focus::Button(1), 2, false), Focus::Button(0));
        assert_eq!(focus_prev(Focus::Button(0), 2, false), Focus::Button(1));
        assert_eq!(focus_step_button(Focus::Button(0), 3, -1), Focus::Button(2));
        assert_eq!(focus_step_button(Focus::Button(2), 3, 1), Focus::Button(0));
        assert_eq!(focus_step_button(Focus::Content, 3, 1), Focus::Content);
    }

    #[test]
    fn button_bars_fill_the_full_screen_width() {
        let mut terminal = Terminal::new(TestBackend::new(80, 30)).unwrap();
        let settings = Settings::default();
        let mut state = ListState::default();
        let mut hits = ScreenHits::default();
        terminal
            .draw(|frame| {
                hits = render(frame, &settings, 0, "ready", &mut state, Focus::Button(2));
            })
            .unwrap();
        assert_eq!(hits.buttons.len(), 6);
        assert_eq!(hits.buttons[0].area.x, 0);
        let last = hits.buttons.last().unwrap();
        assert_eq!(last.area.x + last.area.width, 80);
        for pair in hits.buttons.windows(2) {
            assert!(pair[0].area.x + pair[0].area.width < pair[1].area.x);
            assert!(pair[1].area.width.abs_diff(pair[0].area.width) <= 1);
        }
        let focused = hits.buttons[2].area;
        let unfocused = hits.buttons[0].area;
        let buffer = terminal.backend().buffer();
        // Selection is shown only by the border: no red fill in the button body.
        assert_eq!(
            buffer
                .cell((focused.x + 1, focused.y + 1))
                .map(|cell| cell.bg),
            Some(BG_PANEL)
        );
        assert_eq!(
            buffer.cell((focused.x, focused.y)).map(|cell| cell.fg),
            Some(ACCENT_RED_BRIGHT)
        );
        assert_eq!(
            buffer.cell((unfocused.x, unfocused.y)).map(|cell| cell.fg),
            Some(BORDER_GRAY)
        );

        let sft = SftSettings::default();
        let mut sft_state = ListState::default();
        let mut sft_hits = ScreenHits::default();
        terminal
            .draw(|frame| {
                sft_hits =
                    render_sft_screen(frame, &sft, 0, "ready", &mut sft_state, Focus::Button(0));
            })
            .unwrap();
        assert_eq!(sft_hits.buttons.len(), 3);
        assert_eq!(sft_hits.buttons[0].area.x, 0);
        assert_eq!(
            sft_hits.buttons[2].area.x + sft_hits.buttons[2].area.width,
            80
        );
        for button in &sft_hits.buttons {
            assert!(button.area.width >= 24);
        }

        let mut inference_hits = ScreenHits::default();
        terminal
            .draw(|frame| {
                inference_hits = render_inference_playground(
                    frame,
                    "model",
                    "line",
                    &TextEditor::new("prompt"),
                    "ready",
                    "Auto",
                    0,
                    true,
                    Focus::Button(1),
                );
            })
            .unwrap();
        assert_eq!(inference_hits.buttons.len(), 2);
        assert_eq!(inference_hits.buttons[0].area.x, 0);
        assert_eq!(
            inference_hits.buttons[1].area.x + inference_hits.buttons[1].area.width,
            80
        );
    }

    #[test]
    fn posttrain_output_allocation_uses_001_suffix_and_resume_requires_run() {
        let root = std::env::temp_dir().join(format!(
            "octox_sft_tui_output_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let base = root.join("sft_out");
        let first = allocate_posttrain_output_dir(&base).unwrap();
        assert_eq!(first, base);
        std::fs::write(first.join("sentinel"), "preserve").unwrap();
        let second = allocate_posttrain_output_dir(&base).unwrap();
        assert_eq!(second, root.join("sft_out_001"));
        assert_eq!(
            std::fs::read_to_string(first.join("sentinel")).unwrap(),
            "preserve"
        );
        assert!(second.is_dir());

        let mut settings = SftSettings::default();
        settings.output = base.display().to_string();
        // Fresh runs are allowed even when the directory is occupied; launch
        // allocates the next free suffix.
        assert!(sft_output_preflight(&settings).is_ok());
        settings.resume = "target/octox_run_sft/adapters/adapter-000100".into();
        let error = sft_output_preflight(&settings).unwrap_err();
        assert!(error.contains("sft_run.json"), "{error}");
        std::fs::write(base.join("sft_run.json"), "{}").unwrap();
        assert!(sft_output_preflight(&settings).is_ok());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn estimates_sft_resources_from_base_run_config() {
        let path =
            std::env::temp_dir().join(format!("octox_sft_tui_estimate_{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(
            path.join("run.json"),
            r#"{
                "vocab_size": 8192,
                "d_model": 2048,
                "heads": 32,
                "d_ff": 8192,
                "sequence_length": 512,
                "layers": 4,
                "tie_weights": true,
                "matrix_kernel": "lowrank",
                "lowrank_rank": 64
            }"#,
        )
        .unwrap();
        let mut settings = SftSettings::default();
        settings.base_checkpoint = path.display().to_string();
        settings.batch_size = 8;
        settings.max_seq_len = 0;
        settings.lora_rank = 8;
        settings.lora_targets = "all".into();
        settings.lora_layers = "all".into();
        let estimate = sft_resource_estimate(&settings).unwrap();
        assert_eq!(estimate.base_params, 26_230_784);
        assert_eq!(estimate.base_weight_bytes, 104_923_136);
        assert_eq!(estimate.lora_params, 1_179_648);
        assert_eq!(estimate.seq_len, 512);
        assert_eq!(estimate.micro_batch, 4);
        assert_eq!(estimate.effective_batch, 8);
        assert_eq!(estimate.lora_layer_count, 4);
        assert_eq!(estimate.lora_target_count, 6);
        let gib = 1024u64 * 1024 * 1024;
        assert!(
            estimate.vram_peak_bytes > 3 * gib && estimate.vram_peak_bytes < (4 * gib),
            "unexpected VRAM estimate {}",
            estimate.vram_peak_bytes
        );
        assert!(estimate.ram_bytes > 400 * 1024 * 1024 && estimate.ram_bytes < 800 * 1024 * 1024);

        settings.micro_batch_size = 1;
        let single = sft_resource_estimate(&settings).unwrap();
        assert_eq!(single.micro_batch, 1);
        assert!(single.vram_peak_bytes < estimate.vram_peak_bytes);
        settings.micro_batch_size = 0;

        // Restricting layers/targets reduces adapter estimates; invalid model
        // sequence or missing base metadata returns a readable error.
        settings.lora_layers = "0,2-3".into();
        settings.lora_targets = "q,k".into();
        let smaller = sft_resource_estimate(&settings).unwrap();
        assert_eq!(smaller.lora_layer_count, 3);
        assert_eq!(smaller.lora_target_count, 2);
        assert!(smaller.lora_params < estimate.lora_params);

        settings.max_seq_len = 1024;
        assert!(
            sft_resource_estimate(&settings)
                .unwrap_err()
                .contains("3..=512")
        );
        settings.max_seq_len = 0;
        settings.base_checkpoint = path.join("missing").display().to_string();
        assert!(
            sft_resource_estimate(&settings)
                .unwrap_err()
                .contains("run.json")
        );
        let _ = std::fs::remove_dir_all(path);
    }

    #[test]
    fn reports_last_nonempty_log_lines_for_failed_launch() {
        let path =
            std::env::temp_dir().join(format!("octox_sft_tui_log_{}.log", std::process::id()));
        std::fs::write(&path, "first\n\nsecond line  \nthird\n").unwrap();
        assert_eq!(log_tail(&path, 2).as_deref(), Some("second line | third"));
        let _ = std::fs::remove_file(&path);
        assert_eq!(log_tail(&path, 2), None);
    }

    #[test]
    fn counts_sft_steps_per_epoch_from_jsonl() {
        let path =
            std::env::temp_dir().join(format!("octox_sft_tui_steps_{}.jsonl", std::process::id()));
        std::fs::write(
            &path,
            "{\"output\":\"a\"}\n\n{\"output\":\"b\"}\n{\"output\":\"c\"}\n",
        )
        .unwrap();
        let steps = sft_steps_per_epoch(path.to_str().unwrap(), 2).unwrap();
        assert_eq!(steps, 2);
        assert!(sft_steps_per_epoch(path.to_str().unwrap(), 4).is_err());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn active_training_session_supports_pretrain_sft_and_dpo_kinds() {
        let legacy: ActiveTraining = serde_json::from_str(
            r#"{"pid":1,"output":"target/run","total_steps":10,"steps_per_epoch":5}"#,
        )
        .unwrap();
        assert_eq!(legacy.kind, ActiveKind::Pretrain);

        let sft: ActiveTraining = serde_json::from_str(
            r#"{"pid":2,"output":"target/sft","total_steps":20,"steps_per_epoch":4,"kind":"sft"}"#,
        )
        .unwrap();
        assert_eq!(sft.kind, ActiveKind::Sft);

        let dpo: ActiveTraining = serde_json::from_str(
            r#"{"pid":3,"output":"target/dpo","total_steps":30,"steps_per_epoch":6,"kind":"dpo"}"#,
        )
        .unwrap();
        assert_eq!(dpo.kind, ActiveKind::Dpo);
    }

    #[test]
    fn shares_valid_example_jsonl_with_cli() {
        let value: serde_json::Value = serde_json::from_str(SFT_EXAMPLE_JSONL).unwrap();
        assert!(value.get("instruction").and_then(|v| v.as_str()).is_some());
        assert!(value.get("output").and_then(|v| v.as_str()).is_some());
    }

    #[test]
    fn builds_sft_cli_args_for_training_and_resume() {
        let mut settings = SftSettings::default();
        settings.validation_data = "data/val.jsonl".into();
        settings.resume = "target/octox_sft/adapters/adapter-000100".into();
        settings.lora_targets = "q,k,v,o,ffn_expand,ffn_contract".into();
        settings.lora_layers = "0,2-3".into();
        let args = sft_cli_args(&settings).unwrap();
        assert_eq!(args[0], "sft");
        assert!(
            args.windows(2)
                .any(|w| w == ["--validation-data", "data/val.jsonl"])
        );
        assert!(
            args.windows(2)
                .any(|w| w == ["--resume", "target/octox_sft/adapters/adapter-000100"])
        );
        assert!(args.windows(2).any(|w| w == ["--lora-layers", "0,2-3"]));
        assert!(
            args.windows(2)
                .any(|w| w == ["--validation-interval", "1000"])
        );
        assert!(args.windows(2).any(|w| w == ["--validation-batches", "0"]));
        assert!(format_command(&args).starts_with("sft --base-checkpoint "));

        let mut invalid = SftSettings::default();
        invalid.validation_interval = 0;
        assert!(
            sft_cli_args(&invalid)
                .unwrap_err()
                .contains("Validation every")
        );
    }

    #[test]
    fn sft_cli_args_rejects_missing_or_invalid_configuration() {
        let mut settings = SftSettings::default();
        settings.base_checkpoint.clear();
        assert!(
            sft_cli_args(&settings)
                .unwrap_err()
                .contains("Base checkpoint")
        );

        let mut settings = SftSettings::default();
        settings.lora_targets = "not_a_target".into();
        assert!(sft_cli_args(&settings).is_err());

        let mut settings = SftSettings::default();
        settings.lora_dropout = 1.0;
        assert!(sft_cli_args(&settings).is_err());

        let mut settings = SftSettings::default();
        settings.learning_rate = 0.0;
        assert!(sft_cli_args(&settings).is_err());
    }
    #[test]
    fn discovers_only_compatible_sft_adapters_nearest_latest_first() {
        let root = std::env::temp_dir().join(format!(
            "octox_tui_adapter_discovery_{}",
            std::process::id()
        ));
        let sft_output = root.join("sft_run");
        let main_output = root.join("base_run");
        std::fs::create_dir_all(&main_output).unwrap();
        for (step, base_sha) in [
            (10usize, "base-sha"),
            (20usize, "base-sha"),
            (30, "other-base"),
        ] {
            let adapter_dir = sft_output
                .join("adapters")
                .join(format!("adapter-{step:06}"));
            std::fs::create_dir_all(&adapter_dir).unwrap();
            std::fs::write(adapter_dir.join("adapter.bin"), b"dummy").unwrap();
            let metadata = serde_json::json!({
                "format_version": 1,
                "base_model_sha256": base_sha,
                "base_checkpoint_identity": null,
                "tokenizer_sha256": "token-sha",
                "model_config": {
                    "vocab_size": 16, "d_model": 8, "n_heads": 2, "seq_len": 8,
                    "d_ff": 32, "n_layers": 1, "pad_token_id": 0, "tie_weights": false,
                    "moe_enabled": false, "moe_experts": 2, "moe_start_layer": 0
                },
                "lora": {
                    "rank": 8, "alpha": 16.0, "dropout": 0.05,
                    "target_modules": ["q"], "target_layers": null
                },
                "created_unix_seconds": step as u64,
                "tensor_count": 2,
                "parameter_count": 128,
                "weights_bytes": 512,
                "weights_sha256": "weights-sha",
                "training": {
                    "completed_steps": step,
                    "next_epoch": 0,
                    "next_position": 0,
                    "parameter_ids": [],
                    "optimizer_sha256": null
                }
            });
            std::fs::write(
                adapter_dir.join("adapter.json"),
                serde_json::to_vec(&metadata).unwrap(),
            )
            .unwrap();
        }
        let search_dirs =
            inference_adapter_search_dirs(&main_output, Some(sft_output.as_path()), None);
        assert!(search_dirs.contains(&sft_output));
        let found = discover_compatible_adapters(&search_dirs, "base-sha", Some("token-sha"));
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].step, 20);
        assert_eq!(found[1].step, 10);
        assert!(found.iter().all(|candidate| {
            candidate
                .path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("adapter-"))
        }));
        assert!(
            discover_compatible_adapters(&search_dirs, "base-sha", Some("wrong-token")).is_empty()
        );
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn discovers_dpo_and_best_sft_adapters_for_inference() {
        let root = std::env::temp_dir().join(format!(
            "octox_tui_dpo_adapter_discovery_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let main_output = root.join("base_run");
        let sft_output = root.join("sft_run");
        let dpo_output = root.join("dpo_run");
        std::fs::create_dir_all(&main_output).unwrap();
        let lora = sft_lora_config(&SftSettings::default()).unwrap();
        let sft_best = sft_output.join("best/adapter-000007");
        let sft_latest = sft_output.join("adapters/adapter-000010");
        write_fake_sft_adapter(&sft_best, &lora);
        write_fake_sft_adapter(&sft_latest, &lora);
        let dpo_checkpoint = dpo_output.join("dpo/dpo-000037");
        let dpo_best = dpo_output.join("best/dpo-000030");
        write_fake_sft_adapter(&dpo_checkpoint, &lora);
        write_fake_sft_adapter(&dpo_best, &lora);
        std::fs::write(dpo_output.join("dpo_run.json"), "{}").unwrap();

        let search_dirs = inference_adapter_search_dirs(
            &main_output,
            Some(sft_output.as_path()),
            Some(dpo_output.as_path()),
        );
        let found = discover_compatible_adapters(&search_dirs, "base-sha", None);
        let paths: Vec<_> = found.iter().map(|candidate| candidate.path.clone()).collect();
        assert!(paths.contains(&sft_best), "{paths:?}");
        assert!(paths.contains(&sft_latest), "{paths:?}");
        assert!(paths.contains(&dpo_checkpoint), "{paths:?}");
        assert!(paths.contains(&dpo_best), "{paths:?}");
        // Auto DPO init prefers the protected SFT best snapshot.
        assert_eq!(
            latest_sft_adapter(&sft_output.display().to_string()).unwrap(),
            sft_best
        );
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn parses_adapter_steps_and_inference_search_suffixes() {
        use std::path::Path;
        assert_eq!(
            adapter_step_from_path(Path::new("adapters/adapter-000123")),
            123
        );
        assert_eq!(adapter_step_from_path(Path::new("x/adapter-7_resume")), 7);
        assert_eq!(adapter_step_from_path(Path::new("x/adapter-abc")), 0);
        assert_eq!(adapter_step_from_path(Path::new("x/adapter-12x")), 0);
    }

    #[test]
    fn pretrain_settings_block_invalid_and_conflicting_values() {
        let base = Settings::default();
        assert!(validate_settings(&base).is_ok());
        assert!(is_toggle_setting(27));
        assert!(!is_toggle_setting(28));

        // d_model edits auto-sync d_ff when the previous ratio was valid.
        let mut settings = base.clone();
        apply_setting_value(&mut settings, 17, "1024").unwrap();
        assert_eq!(settings.d_model, 1024);
        assert_eq!(settings.d_ff, 4096);
        assert!(apply_setting_value(&mut settings, 17, "1000").is_err());

        // d_model must divide by heads and d_ff must equal 4 * d_model.
        let mut settings = base.clone();
        let error = apply_setting_value(&mut settings, 18, "3").unwrap_err();
        assert!(error.contains("divisible"), "{error}");
        assert_eq!(settings.n_heads, base.n_heads);
        let error = apply_setting_value(&mut settings, 19, "100").unwrap_err();
        assert!(error.contains("4 * d_model"), "{error}");
        assert_eq!(settings.d_ff, base.d_ff);
        let error = apply_setting_value(&mut settings, 21, "999999").unwrap_err();
        assert!(error.contains("LowRank rank"), "{error}");
        assert_eq!(settings.lowrank_rank, base.lowrank_rank);
        let error = apply_setting_value(&mut settings, 13, "1").unwrap_err();
        assert!(error.contains("MoE experts"), "{error}");
        assert_eq!(settings.moe_experts, base.moe_experts);

        // MoE first layer has to stay below n_layers when MoE is enabled.
        let mut settings = base.clone();
        settings.moe = true;
        settings.moe_start_layer = 2;
        settings.n_layers = 4;
        let error = apply_setting_value(&mut settings, 20, "2").unwrap_err();
        assert!(error.contains("MoE first layer"), "{error}");
        assert_eq!(settings.n_layers, 4);

        // Muon conflicts with LowRank CPU offload in both edit orderings.
        let mut settings = base.clone();
        settings.lowrank_cpu_offload = true;
        let error = apply_setting_value(&mut settings, 22, "muon").unwrap_err();
        assert!(error.contains("Conflict"), "{error}");
        assert_eq!(settings.optimizer, "adamw");
        let mut settings = base.clone();
        settings.optimizer = "muon".into();
        let error = toggle_setting(&mut settings, 9).unwrap_err();
        assert!(error.contains("Conflict"), "{error}");
        assert!(!settings.lowrank_cpu_offload);
        assert!(validate_settings(&settings).is_ok());

        // Invalid optimizer, ranges and numeric syntax are rejected without mutation.
        let mut settings = base.clone();
        assert!(apply_setting_value(&mut settings, 22, "soap").is_err());
        assert!(apply_setting_value(&mut settings, 23, "1.5").is_err());
        assert!(apply_setting_value(&mut settings, 24, "0").is_err());
        assert!(apply_setting_value(&mut settings, 25, "1").is_err());
        assert!(apply_setting_value(&mut settings, 26, "-0.1").is_err());
        assert!(apply_setting_value(&mut settings, 2, "0").is_err());
        assert!(apply_setting_value(&mut settings, 3, "101").is_err());
        assert_eq!(settings.optimizer, base.optimizer);
        assert_eq!(settings.min_lr_ratio, base.min_lr_ratio);
        assert_eq!(settings.batch, base.batch);
        assert_eq!(settings.epochs, base.epochs);
    }

    #[test]
    fn sft_settings_block_invalid_moe_aux_loss_and_conflicts() {
        let mut settings = SftSettings::default();
        apply_sft_setting_value(&mut settings, 25, "0.01").unwrap();
        assert!((settings.moe_aux_loss - 0.01).abs() < 1e-6);
        let baseline = settings.clone();
        let error = apply_sft_setting_value(&mut settings, 25, "-0.1").unwrap_err();
        assert!(error.contains("MoE aux-loss"), "{error}");
        assert!((settings.moe_aux_loss - 0.01).abs() < 1e-6);
        assert!(apply_sft_setting_value(&mut settings, 25, "nan").is_err());

        assert!(apply_sft_setting_value(&mut settings, 12, "2").is_err());
        assert!(apply_sft_setting_value(&mut settings, 15, "1.0").is_err());
        assert!(apply_sft_setting_value(&mut settings, 22, "1.0").is_err());
        assert!(apply_sft_setting_value(&mut settings, 23, "bad_target").is_err());
        assert!(apply_sft_setting_value(&mut settings, 24, "bad_layer").is_err());
        assert!(apply_sft_setting_value(&mut settings, 2, "").is_err());
        assert_eq!(settings, baseline);

        let args = sft_cli_args(&settings).unwrap();
        assert!(args.windows(2).any(|w| w == ["--moe-aux-loss", "0.01"]));
        assert!(
            args.windows(2)
                .any(|w| w == ["--micro-batch-size", "0"])
        );
        assert!(args.iter().any(|arg| arg == "--no-gradient-checkpointing"));

        apply_sft_setting_value(&mut settings, 26, "2").unwrap();
        assert_eq!(settings.micro_batch_size, 2);
        assert!(apply_sft_setting_value(&mut settings, 26, "99").is_err());
        apply_sft_setting_value(&mut settings, 27, "on").unwrap();
        assert!(settings.gradient_checkpointing);
        let args = sft_cli_args(&settings).unwrap();
        assert!(
            args.windows(2)
                .any(|w| w == ["--micro-batch-size", "2"])
        );
        assert!(args.iter().any(|arg| arg == "--gradient-checkpointing"));
        apply_sft_setting_value(&mut settings, 27, "off").unwrap();
        assert!(!settings.gradient_checkpointing);
        assert!(apply_sft_setting_value(&mut settings, 27, "maybe").is_err());

        // Epochs override max steps, and early stop requires validation data.
        let mut epochs = SftSettings::default();
        apply_sft_setting_value(&mut epochs, 8, "0").unwrap_err();
        apply_sft_setting_value(&mut epochs, 9, "3").unwrap();
        assert_eq!(epochs.epochs, 3);
        apply_sft_setting_value(&mut epochs, 10, "2").unwrap_err();
        apply_sft_setting_value(&mut epochs, 3, "data/val.jsonl").unwrap();
        apply_sft_setting_value(&mut epochs, 10, "2").unwrap();
        apply_sft_setting_value(&mut epochs, 8, "0").unwrap();
        let args = sft_cli_args(&epochs).unwrap();
        assert!(args.windows(2).any(|w| w == ["--epochs", "3"]));
        assert!(args.windows(2).any(|w| w == ["--max-steps", "0"]));
        assert!(args.windows(2).any(|w| w == ["--early-stop-patience", "2"]));

        settings.base_checkpoint.clear();
        assert!(validate_sft_settings(&settings).is_err());
    }

    #[test]
    fn pretrain_parameter_counts_are_dense_active_and_split_muon_adamw() {
        let data = DataInfo {
            tokens: 1,
            validation: 0,
            windows: 1,
            docs: 1,
            vocab: 8192,
            seq: 512,
            train_sha256: String::new(),
        };
        let mut dense = Settings::default();
        dense.d_model = 2048;
        dense.d_ff = 8192;
        dense.n_layers = 8;
        dense.lowrank_rank = 64;
        dense.tied = true;
        dense.moe = false;
        dense.optimizer = "muon".into();
        let total = model_parameter_count(&data, true, &dense);
        let active = model_active_parameter_count(&data, true, &dense);
        assert_eq!(total, 34_637_824);
        assert_eq!(active, total, "dense model has no inactive parameters");
        let muon = model_muon_parameter_count(&dense);
        let adamw = model_adamw_parameter_count(&data, true, &dense);
        assert_eq!(muon, 16_777_216);
        assert_eq!(adamw, 17_860_608);
        assert_eq!(muon + adamw, total);

        let mut moe = dense.clone();
        moe.moe = true;
        moe.moe_experts = 4;
        moe.moe_start_layer = 2;
        let moe_total = model_parameter_count(&data, true, &moe);
        let moe_active = model_active_parameter_count(&data, true, &moe);
        assert!(moe_active < moe_total);
        assert!(moe_active > total);
        let moe_muon = model_muon_parameter_count(&moe);
        let moe_adamw = model_adamw_parameter_count(&data, true, &moe);
        assert_eq!(moe_total, 58_279_960);
        assert_eq!(moe_active, 34_687_000);
        assert_eq!(moe_muon, 40_370_176);
        assert_eq!(moe_adamw, 17_909_784);
        assert_eq!(moe_muon + moe_adamw, moe_total);
        assert!(moe_muon > muon, "extra MoE experts are LowRank A/B updated by Muon");
        assert!(moe_adamw > adamw, "MoE routers stay on AdamW");
    }

    #[test]
    fn sft_tui_rows_keep_lowrank_lora_fields_and_defaults() {
        let settings = SftSettings::default();
        let rows = sft_setting_rows(&settings);
        assert_eq!(rows.len(), 44);
        let labels: Vec<&str> = rows.iter().map(|(label, _)| *label).collect();
        assert_eq!(labels[0], "Base checkpoint");
        assert_eq!(labels[8], "Max steps");
        assert_eq!(labels[9], "Epochs");
        assert_eq!(labels[10], "Early stop patience");
        assert_eq!(labels[11], "Batch size");
        assert_eq!(labels[20], "LoRA rank");
        assert_eq!(labels[24], "LoRA layers");
        assert_eq!(labels[25], "MoE aux-loss");
        assert_eq!(labels[26], "Micro-batch");
        assert_eq!(labels[27], "Gradient checkpointing");
        assert_eq!(labels[28], "DPO preferences JSONL");
        assert_eq!(labels[29], "DPO output directory");
        assert_eq!(labels[30], "DPO init adapter");
        assert_eq!(labels[31], "DPO max steps");
        assert_eq!(labels[32], "DPO resume");
        assert_eq!(labels[33], "DPO batch size");
        assert_eq!(labels[34], "DPO max sequence length");
        assert_eq!(labels[35], "DPO learning rate");
        assert_eq!(labels[36], "DPO beta");
        assert_eq!(labels[37], "DPO save every");
        assert_eq!(labels[38], "DPO log every");
        assert_eq!(labels[39], "DPO epochs");
        assert_eq!(labels[40], "DPO early stop patience");
        assert_eq!(labels[41], "DPO validation JSONL");
        assert_eq!(labels[42], "DPO validation every");
        assert_eq!(labels[43], "DPO validation batches");
        assert_eq!(rows[9].1, "0");
        assert_eq!(rows[10].1, "0");
        assert_eq!(rows[26].1, "Auto");
        assert_eq!(rows[27].1, "false");
        assert_eq!(rows[30].1, "Auto (latest SFT adapter)");
        assert_eq!(rows[34].1, "Model max");
        assert_eq!(rows[31].1, "100");
        assert_eq!(rows[33].1, "4");
        assert_eq!(rows[36].1, "0.1");
        assert_eq!(rows[39].1, "0");
        assert_eq!(rows[40].1, "0");
        assert_eq!(rows[42].1, "100");
        assert_eq!(rows[43].1, "Full split");
        assert!(rows.iter().all(|(label, _)| !label.contains("kernel")));
        assert_eq!(settings.lora_rank, 8);
        assert_eq!(settings.lora_targets, "all");
        assert_eq!(settings.lora_layers, "all");
        assert_eq!(settings.micro_batch_size, 0);
        assert!(!settings.gradient_checkpointing);
        assert_eq!(sft_setting_groups().len(), 4);
        assert_eq!(sft_setting_groups()[3].title, "DPO");
        assert_eq!(
            sft_setting_groups()[3].indices,
            &[28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43]
        );
        assert_eq!(settings.dpo_data, "data/dpo_preferences.jsonl");
        assert_eq!(settings.dpo_output, "target/octox_sft_dpo");
        assert_eq!(settings.dpo_max_seq_len, 0);
        assert_eq!(settings.dpo_beta, 0.1);
        assert_eq!(settings.dpo_validation_interval, 100);
    }

    fn write_fake_sft_adapter(dir: &std::path::Path, lora: &LoraConfig) {
        std::fs::create_dir_all(dir).unwrap();
        let metadata = AdapterMetadata {
            format_version: 1,
            base_model_sha256: "base-sha".into(),
            base_checkpoint_identity: None,
            tokenizer_sha256: None,
            model_config: ModelConfigRecord {
                vocab_size: 8,
                d_model: 4,
                n_heads: 2,
                seq_len: 8,
                d_ff: 8,
                n_layers: 1,
                pad_token_id: 0,
                tie_weights: true,
                moe_enabled: false,
                moe_experts: 1,
                moe_start_layer: 0,
            },
            lora: lora.clone(),
            created_unix_seconds: 1,
            tensor_count: 0,
            parameter_count: 0,
            weights_bytes: 0,
            weights_sha256: String::new(),
            training: None,
        };
        std::fs::write(
            dir.join("adapter.json"),
            serde_json::to_vec_pretty(&metadata).unwrap(),
        )
        .unwrap();
        std::fs::write(dir.join("adapter.bin"), b"fake").unwrap();
    }

    #[test]
    fn builds_dpo_cli_args_with_latest_or_explicit_sft_adapter() {
        let root = std::env::temp_dir().join(format!(
            "octox_dpo_tui_chain_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let sft_out = root.join("sft_out");
        let lora = sft_lora_config(&SftSettings::default()).unwrap();
        let older = sft_out.join("adapters/adapter-000003");
        let newer = sft_out.join("adapters/adapter-000007");
        write_fake_sft_adapter(&older, &lora);
        write_fake_sft_adapter(&newer, &lora);

        let mut settings = SftSettings::default();
        settings.output = sft_out.display().to_string();
        settings.dpo_output = root.join("dpo_out").display().to_string();
        settings.dpo_data = root.join("prefs.jsonl").display().to_string();
        assert_eq!(latest_sft_adapter(&settings.output).unwrap(), newer);
        assert_eq!(resolve_dpo_init_adapter(&settings).unwrap(), newer);

        let args = dpo_cli_args(&settings).unwrap();
        assert_eq!(args[0], "dpo");
        assert!(args.windows(2).any(|w| w[0] == "--init-adapter"
            && w[1] == newer.display().to_string()));
        assert!(args.windows(2).any(|w| w == ["--dpo-beta", "0.1"]));
        assert!(args.windows(2).any(|w| w == ["--max-steps", "100"]));
        assert!(args.windows(2).any(|w| w == ["--batch-size", "4"]));
        assert!(args.windows(2).any(|w| w == ["--lora-rank", "8"]));
        assert!(args.windows(2).any(|w| w == ["--lora-layers", "all"]));
        assert!(!args.iter().any(|arg| arg == "--resume"));

        settings.dpo_init_adapter = older.display().to_string();
        let explicit = dpo_cli_args(&settings).unwrap();
        assert!(explicit.windows(2).any(|w| w[0] == "--init-adapter"
            && w[1] == older.display().to_string()));

        // A different shared LoRA config cannot chain into this adapter.
        settings.dpo_init_adapter.clear();
        settings.lora_rank = 16;
        let error = dpo_cli_args(&settings).unwrap_err();
        assert!(error.contains("different LoRA config"), "{error}");
        assert!(
            dpo_init_adapter_preflight(&settings, &newer)
                .unwrap_err()
                .contains("different LoRA config")
        );
        settings.lora_rank = 8;

        // Missing SFT adapter is reported instead of launching a base-reference DPO.
        settings.output = root.join("empty_sft").display().to_string();
        let error = dpo_cli_args(&settings).unwrap_err();
        assert!(error.contains("no SFT adapter found"), "{error}");

        // Resume lets the trainer reuse the adapter recorded in dpo_run.json,
        // so no --init-adapter is forced from the (possibly newer) SFT output.
        settings.dpo_resume = "target/octox_sft_dpo/dpo/dpo-000050".into();
        let resumed = dpo_cli_args(&settings).unwrap();
        assert!(resumed
            .windows(2)
            .any(|w| w == ["--resume", "target/octox_sft_dpo/dpo/dpo-000050"]));
        assert!(!resumed.iter().any(|arg| arg == "--init-adapter"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn dpo_tui_validation_edits_and_output_preflight() {
        let root = std::env::temp_dir().join(format!(
            "octox_dpo_tui_preflight_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let fake_adapter = root.join("sft_out/adapters/adapter-000010");
        write_fake_sft_adapter(
            &fake_adapter,
            &sft_lora_config(&SftSettings::default()).unwrap(),
        );
        let mut settings = SftSettings::default();
        settings.output = root.join("sft_out").display().to_string();
        assert!(validate_dpo_settings(&settings).is_ok());
        assert!(dpo_cli_args(&settings).is_ok());

        apply_sft_setting_value(&mut settings, 28, "data/prefs.jsonl").unwrap();
        assert_eq!(settings.dpo_data, "data/prefs.jsonl");
        assert!(apply_sft_setting_value(&mut settings, 28, "").is_err());
        apply_sft_setting_value(&mut settings, 29, "target/my_dpo").unwrap();
        assert_eq!(settings.dpo_output, "target/my_dpo");
        assert!(apply_sft_setting_value(&mut settings, 29, "").is_err());
        apply_sft_setting_value(&mut settings, 31, "25").unwrap();
        assert_eq!(settings.dpo_max_steps, 25);
        assert!(apply_sft_setting_value(&mut settings, 31, "0").is_err());
        apply_sft_setting_value(&mut settings, 33, "2").unwrap();
        assert!(apply_sft_setting_value(&mut settings, 33, "0").is_err());
        apply_sft_setting_value(&mut settings, 34, "0").unwrap();
        assert_eq!(settings.dpo_max_seq_len, 0);
        assert!(apply_sft_setting_value(&mut settings, 34, "2").is_err());
        apply_sft_setting_value(&mut settings, 35, "0.0002").unwrap();
        assert!(apply_sft_setting_value(&mut settings, 35, "0").is_err());
        apply_sft_setting_value(&mut settings, 36, "0.2").unwrap();
        assert!(apply_sft_setting_value(&mut settings, 36, "0").is_err());
        assert!(apply_sft_setting_value(&mut settings, 37, "0").is_err());
        assert!(apply_sft_setting_value(&mut settings, 38, "0").is_err());
        apply_sft_setting_value(&mut settings, 30, &fake_adapter.display().to_string())
            .unwrap();
        assert_eq!(
            settings.dpo_init_adapter,
            fake_adapter.display().to_string()
        );
        // DPO epochs override max steps; validation options are passed through.
        apply_sft_setting_value(&mut settings, 31, "0").unwrap_err();
        apply_sft_setting_value(&mut settings, 39, "2").unwrap();
        apply_sft_setting_value(&mut settings, 31, "0").unwrap();
        assert_eq!(settings.dpo_max_steps, 0);
        assert_eq!(settings.dpo_epochs, 2);
        apply_sft_setting_value(&mut settings, 42, "0").unwrap_err();
        apply_sft_setting_value(&mut settings, 40, "1").unwrap_err();
        apply_sft_setting_value(&mut settings, 41, "data/prefs_val.jsonl").unwrap();
        apply_sft_setting_value(&mut settings, 40, "1").unwrap();
        apply_sft_setting_value(&mut settings, 42, "50").unwrap();
        apply_sft_setting_value(&mut settings, 43, "4").unwrap();
        assert_eq!(settings.dpo_validation_interval, 50);
        assert_eq!(settings.dpo_validation_batches, 4);
        let args = dpo_cli_args(&settings).unwrap();
        assert!(args.windows(2).any(|w| w == ["--epochs", "2"]));
        assert!(args.windows(2).any(|w| w == ["--max-steps", "0"]));
        assert!(args.windows(2).any(|w| w == ["--early-stop-patience", "1"]));
        assert!(args.windows(2).any(|w| w == ["--validation-interval", "50"]));
        assert!(args.windows(2).any(|w| w == ["--validation-batches", "4"]));
        assert!(
            args.windows(2)
                .any(|w| w == ["--validation-data", "data/prefs_val.jsonl"])
        );

        let mut invalid = SftSettings::default();
        invalid.dpo_beta = 0.0;
        assert!(validate_dpo_values(&invalid).is_err());
        assert!(validate_dpo_settings(&invalid).is_err());
        invalid = SftSettings::default();
        invalid.dpo_batch_size = 0;
        assert!(validate_dpo_settings(&invalid).is_err());

        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let dpo_base = root.join("dpo_out");
        assert_eq!(allocate_posttrain_output_dir(&dpo_base).unwrap(), dpo_base);
        assert_eq!(
            allocate_posttrain_output_dir(&dpo_base).unwrap(),
            root.join("dpo_out_001")
        );
        let mut preflight = SftSettings::default();
        preflight.dpo_output = dpo_base.display().to_string();
        assert!(dpo_output_preflight(&preflight).is_ok());
        preflight.dpo_resume = "target/octox_sft_dpo/dpo/dpo-000050".into();
        let error = dpo_output_preflight(&preflight).unwrap_err();
        assert!(error.contains("dpo_run.json"), "{error}");
        std::fs::write(dpo_base.join("dpo_run.json"), "{}").unwrap();
        assert!(dpo_output_preflight(&preflight).is_ok());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn counts_dpo_steps_per_epoch_and_validates_preferences() {
        let path =
            std::env::temp_dir().join(format!("octox_dpo_tui_steps_{}.jsonl", std::process::id()));
        std::fs::write(
            &path,
            concat!(
                "{\"prompt\":\"p1\",\"chosen\":\"good\",\"rejected\":\"bad\"}\n",
                "\n",
                "{\"prompt\":\"p2\",\"chosen\":\"a\",\"rejected\":\"b\"}\n",
                "{\"prompt\":\"p3\",\"chosen\":\"c\",\"rejected\":\"d\"}\n",
            ),
        )
        .unwrap();
        let steps = dpo_steps_per_epoch(path.to_str().unwrap(), 2).unwrap();
        assert_eq!(steps, 2);
        assert!(dpo_steps_per_epoch(path.to_str().unwrap(), 4).is_err());
        assert!(dpo_steps_per_epoch(path.to_str().unwrap(), 0).is_err());

        std::fs::write(
            &path,
            "{\"prompt\":\"p\",\"chosen\":\"good\",\"rejected\":\"  \"}\n",
        )
        .unwrap();
        let error = dpo_steps_per_epoch(path.to_str().unwrap(), 1).unwrap_err();
        assert!(error.contains("rejected must be nonempty"), "{error}");
        std::fs::write(&path, "not json\n").unwrap();
        assert!(dpo_steps_per_epoch(path.to_str().unwrap(), 1)
            .unwrap_err()
            .contains("invalid JSON"));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn dpo_monitor_reads_dpo_metrics_and_labels_dpo() {
        let dir =
            std::env::temp_dir().join(format!("octox_dpo_monitor_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut metrics = String::new();
        for (step, loss) in [0.6931, 0.62, 0.55, 0.48, 0.4].into_iter().enumerate() {
            metrics.push_str(&format!(
                "{{\"step\":{},\"epoch\":0,\"dpo_loss\":{loss},\"reward_margin\":0.1,\"dpo_accuracy\":0.5,\"elapsed_seconds\":{}}}\n",
                step + 1,
                step + 1
            ));
        }
        std::fs::write(dir.join("metrics.jsonl"), metrics).unwrap();
        let (live, losses) = live_metrics(&dir);
        assert_eq!(live.step, 5);
        assert_eq!(live.train_loss, Some(0.4));
        assert_eq!(losses.len(), 5);

        let mut terminal = Terminal::new(TestBackend::new(100, 30)).unwrap();
        let mut hits = ScreenHits::default();
        terminal
            .draw(|frame| {
                hits = render_training_monitor(
                    frame,
                    std::process::id(),
                    Some(&dir),
                    std::time::Instant::now(),
                    10,
                    5,
                    false,
                    None,
                    None,
                    ActiveKind::Dpo,
                );
            })
            .unwrap();
        let text = buffer_text(&terminal);
        assert!(text.contains("DPO TRAINING MONITOR"), "missing DPO monitor title");
        assert!(text.contains("DPO loss"), "missing DPO loss label");
        assert!(text.contains("Output / dpo"), "missing DPO output label");
        assert_eq!(hits.buttons.len(), 1);
        assert_eq!(hits.buttons[0].action, "detach");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sft_resource_estimate_rejects_non_lowrank_base() {
        let path =
            std::env::temp_dir().join(format!("octox_sft_tui_nonlowrank_{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(
            path.join("run.json"),
            r#"{
                "vocab_size": 8192,
                "d_model": 2048,
                "heads": 32,
                "d_ff": 8192,
                "sequence_length": 512,
                "layers": 4,
                "tie_weights": true,
                "matrix_kernel": "octonion",
                "lowrank_rank": 64
            }"#,
        )
        .unwrap();
        let mut settings = SftSettings::default();
        settings.base_checkpoint = path.display().to_string();
        let error = sft_resource_estimate(&settings).unwrap_err();
        assert!(error.contains("lowrank"), "{error}");
        let _ = std::fs::remove_dir_all(path);
    }
}

#[cfg(test)]
mod checkpoint_name_tests {
    use super::checkpoint_step;

    #[test]
    fn accepts_checkpoint_names_with_numeric_suffixes() {
        assert_eq!(checkpoint_step("checkpoint-001000"), Some(1000));
        assert_eq!(checkpoint_step("checkpoint-001000_000"), Some(1000));
        assert_eq!(checkpoint_step("checkpoint-001000_12"), Some(1000));
    }

    #[test]
    fn rejects_unrelated_or_malformed_checkpoint_names() {
        assert_eq!(checkpoint_step("checkpoint-"), None);
        assert_eq!(checkpoint_step("checkpoint-final"), None);
        assert_eq!(checkpoint_step("checkpoint-1000x"), None);
        assert_eq!(checkpoint_step("other-001000"), None);
    }
}

#[cfg(test)]
mod monitor_tests {
    use super::{
        GpuLiveSnapshot, LiveMetrics, SystemRamSnapshot, format_gpu_status_lines, parse_meminfo,
        parse_nvidia_smi_gpu, parse_nvidia_smi_process_vram,
    };

    #[test]
    fn parses_valid_nvidia_smi_gpu_output() {
        let out = "1234, 8192, 6958, 73\n";
        assert_eq!(
            parse_nvidia_smi_gpu(out),
            Some((Some(1234), Some(8192), Some(6958), Some(73)))
        );
    }

    #[test]
    fn handles_missing_and_na_nvidia_smi_gpu_fields() {
        assert_eq!(
            parse_nvidia_smi_gpu("1234, 8192, [N/A], [Not Supported]\n"),
            Some((Some(1234), Some(8192), None, None))
        );
        assert_eq!(
            parse_nvidia_smi_gpu("N/A, [N/A], [Unknown Error], N/A\n"),
            None
        );
        assert_eq!(parse_nvidia_smi_gpu(""), None);
        assert_eq!(parse_nvidia_smi_gpu("   \n\n"), None);
        assert_eq!(parse_nvidia_smi_gpu("bad, data, here, now"), None);
    }

    #[test]
    fn parses_nvidia_smi_process_vram_for_target_pid() {
        let out = "\
101, 250
202, 436
bad line
202, 10
303, [N/A]
";
        assert_eq!(parse_nvidia_smi_process_vram(out, 202), Some(446));
        assert_eq!(parse_nvidia_smi_process_vram(out, 101), Some(250));
        assert_eq!(parse_nvidia_smi_process_vram(out, 303), None);
        assert_eq!(parse_nvidia_smi_process_vram(out, 999), None);
        assert_eq!(parse_nvidia_smi_process_vram("", 202), None);
    }

    #[test]
    fn parses_meminfo_and_calculates_used_ram() {
        let raw = "\
MemTotal:       16384000 kB
MemFree:         2048000 kB
MemAvailable:    6144000 kB
";
        assert_eq!(
            parse_meminfo(raw),
            Some(SystemRamSnapshot {
                total_kib: 16384000,
                available_kib: 6144000,
                used_kib: 10240000,
            })
        );

        let clamped = "MemTotal: 1000 kB\nMemAvailable: 1200 kB\n";
        assert_eq!(
            parse_meminfo(clamped),
            Some(SystemRamSnapshot {
                total_kib: 1000,
                available_kib: 1000,
                used_kib: 0,
            })
        );

        assert_eq!(parse_meminfo("MemTotal: 1000 kB\n"), None);
        assert_eq!(parse_meminfo("MemAvailable: 500 kB\n"), None);
        assert_eq!(parse_meminfo(""), None);
    }

    #[test]
    fn formats_gpu_status_lines_distinguishing_total_and_process_vram() {
        let metrics = LiveMetrics {
            cuda_process_mib: Some(436),
            cuda_used_mib: Some(1800),
            cuda_free_mib: Some(6392),
            ..Default::default()
        };

        let live = GpuLiveSnapshot {
            used_mib: Some(2100),
            total_mib: Some(8192),
            free_mib: Some(6092),
            utilization_pct: Some(84),
            process_vram_mib: Some(440),
            available: true,
        };
        let (total_line, proc_line) = format_gpu_status_lines(Some(live), &metrics);
        assert!(total_line.contains("2100 MiB / 8192 MiB"));
        assert!(total_line.contains("free 6092 MiB"));
        assert!(total_line.contains("Util: 84%"));
        assert!(total_line.contains("nvidia-smi"));
        assert!(proc_line.contains("440 MiB"));
        assert!(proc_line.contains("nvidia-smi"));
        assert!(!proc_line.contains("2100"));

        // Fallback to metrics.jsonl when nvidia-smi is unavailable.
        let (fb_total, fb_proc) = format_gpu_status_lines(None, &metrics);
        assert!(fb_total.contains("1800 MiB / 8192 MiB"));
        assert!(fb_total.contains("free 6392 MiB"));
        assert!(fb_total.contains("Util: N/A"));
        assert!(fb_total.contains("metrics.jsonl fallback"));
        assert!(fb_proc.contains("436 MiB"));
        assert!(fb_proc.contains("metrics.jsonl fallback"));

        // Both unavailable -> N/A without crashing.
        let empty_metrics = LiveMetrics::default();
        let (na_total, na_proc) = format_gpu_status_lines(None, &empty_metrics);
        assert!(na_total.contains("N/A / N/A"));
        assert!(na_total.contains("Util: N/A"));
        assert_eq!(na_proc, "Training process VRAM: N/A");
    }
}

fn main() {
    let mut args = env::args().skip(1);
    let first = args.next();
    if first.as_deref() == Some("--cli-internal") {
        if let Err(error) = trainer::run_with_args(args.collect()) {
            eprintln!("octox: {error}");
            std::process::exit(1);
        }
        return;
    }
    if first.is_none() || first.as_deref() == Some("--tui") {
        if let Err(error) = tui() {
            eprintln!("octox TUI: {error}");
            std::process::exit(1);
        }
        return;
    }
    if first.as_deref() == Some("--help") || first.as_deref() == Some("-h") {
        println!(
            "OctoX Model Studio
Run octox for the Ratatui interface, or pass trainer flags directly.
Commands:
  octox sft ...        LoRA supervised fine-tuning / `octox sft merge ...`
  octox sft dpo ...    LoRA DPO post-training (`octox dpo ...` also works)
  octox generate ...   Greedy generation from --package or --checkpoint [--adapter]"
        );
        return;
    }
    if first.as_deref() == Some("sft") {
        if let Err(error) = octox::sft::cli::run_sft_args(args.collect()) {
            eprintln!("octox sft: {error}");
            std::process::exit(1);
        }
        return;
    }
    if first.as_deref() == Some("dpo") {
        if let Err(error) = octox::sft::cli::run_dpo_args(args.collect()) {
            eprintln!("octox dpo: {error}");
            std::process::exit(1);
        }
        return;
    }
    if first.as_deref() == Some("generate") {
        if let Err(error) = octox::sft::cli::run_generate_args(args.collect()) {
            eprintln!("octox generate: {error}");
            std::process::exit(1);
        }
        return;
    }
    let mut forwarded = vec![first.unwrap()];
    forwarded.extend(args);
    if let Err(error) = trainer::run_with_args(forwarded) {
        eprintln!("octox: {error}");
        std::process::exit(1);
    }
}
