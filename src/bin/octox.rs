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
    event::{self, Event, KeyCode, KeyEventKind, KeyModifiers},
    execute,
    terminal::{
        Clear as TerminalClear, ClearType, EnterAlternateScreen, LeaveAlternateScreen,
        disable_raw_mode, enable_raw_mode,
    },
};
use octox::{
    data::wiki::{BOS_ID, EOS_ID, PAD_ID},
    models::generation::{
        greedy_generate_with_adapter, load_adapter_for_checkpoint, load_inference_checkpoint,
    },
    sft::adapter::AdapterMetadata,
    sft::lora::{LoraConfig, TargetModule},
    sft::trainer::SFT_MICRO_BATCH_SIZE,
};
use ratatui::{
    Frame, Terminal,
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Clear, List, ListItem, ListState, Paragraph, Wrap},
};
use tokenizers::Tokenizer;

const BG_DARK: Color = Color::Rgb(22, 22, 26);
const BG_PANEL: Color = Color::Rgb(30, 30, 36);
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
    kernel: String,
    matrix_kernel: String,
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
            kernel: "dense_fp16_cublas".into(),
            matrix_kernel: "octonion".into(),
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
        }
    }
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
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
    batch_size: usize,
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
            batch_size: 4,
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

    // Matrix-kernel parameter counts reflect the implementation selected for every projection.
    let matrix_linear = |input: u64, output: u64| {
        if settings.matrix_kernel == "lowrank" {
            settings_lowrank_parameter_count(input, output, rank)
        } else {
            8 * (output / 8) * (input / 8)
        }
    };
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
                && (settings.matrix_kernel != "lowrank"
                    || config
                        .get("lowrank_rank")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(64)
                        == settings.lowrank_rank as u64)
                && config.get("tie_weights").and_then(|v| v.as_bool()) == Some(settings.tied)
                && config
                    .get("gradient_checkpointing")
                    .and_then(|v| v.as_bool())
                    == Some(settings.checkpoint)
                && config
                    .get("matrix_kernel")
                    .and_then(|v| v.as_str())
                    .unwrap_or("octonion")
                    == settings.matrix_kernel.as_str()
                && config
                    .get("lowrank_cpu_offload")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
                    == settings.lowrank_cpu_offload
                && config
                    .get("octonion_forward_kernel")
                    .and_then(|v| v.as_str())
                    == Some(settings.kernel.as_str())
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
fn toggle(settings: &mut Settings, selected: usize) {
    match selected {
        9 => {
            settings.kernel = match settings.kernel.as_str() {
                "dense_fp16_cublas" => "dense_fp16".into(),
                "dense_fp16" => "dense_bf16_cublas".into(),
                "dense_bf16_cublas" => "dense_bf16".into(),
                "dense_bf16" => "baseline".into(),
                _ => "dense_fp16_cublas".into(),
            }
        }
        10 => {
            if settings.matrix_kernel == "octonion" {
                settings.matrix_kernel = "lowrank".into();
            } else {
                settings.matrix_kernel = "octonion".into();
                settings.lowrank_cpu_offload = false;
            }
        }
        11 => {
            if settings.matrix_kernel == "lowrank" {
                settings.lowrank_cpu_offload = !settings.lowrank_cpu_offload;
            }
        }
        12 => settings.tied = !settings.tied,
        13 => settings.checkpoint = !settings.checkpoint,
        14 => settings.moe = !settings.moe,
        18 => settings.offload_gpu_ckpt = !settings.offload_gpu_ckpt,
        _ => {}
    }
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
        ("Octonion forward kernel / precision", s.kernel.clone()),
        ("Matrix kernel", s.matrix_kernel.clone()),
        (
            "LowRank CPU offload",
            if s.lowrank_cpu_offload && s.moe {
                "ON (Demand-Paged MoE)".into()
            } else if s.lowrank_cpu_offload {
                "ON".into()
            } else if s.matrix_kernel == "lowrank" {
                "OFF".into()
            } else {
                "OFF (requires lowrank)".into()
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
    ]
}
fn edit_setting(
    settings: &mut Settings,
    index: usize,
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
) -> io::Result<()> {
    let rows = setting_rows(settings);
    let Some((label, current)) = rows.get(index) else {
        return Ok(());
    };
    if (9..19).contains(&index) && index != 15 && index != 16 && index != 17 {
        toggle(settings, index);
        return Ok(());
    }
    let mut value = current.clone();
    loop {
        terminal.draw(|frame| {
            let area = centered_rect(70, 7, frame.area());
            frame.render_widget(Clear, area);
            let block = Block::default()
                .title(Span::styled(
                    format!(" Edit {label} "),
                    Style::default()
                        .fg(ACCENT_RED_BRIGHT)
                        .add_modifier(Modifier::BOLD),
                ))
                .borders(Borders::ALL)
                .border_style(Style::default().fg(ACCENT_RED))
                .style(Style::default().bg(BG_PANEL).fg(FG_WHITE));
            let paragraph = Paragraph::new(vec![
                Line::from(Span::styled(value.as_str(), Style::default().fg(FG_WHITE))),
                Line::from(Span::styled(
                    "Enter: apply   Esc: cancel",
                    Style::default().fg(FG_MUTED),
                )),
            ])
            .block(block);
            frame.render_widget(paragraph, area);
            frame.set_cursor_position((area.x + 1 + value.chars().count() as u16, area.y + 2));
        })?;
        if let Event::Key(key) = event::read()? {
            if key.kind != KeyEventKind::Press {
                continue;
            }
            match key.code {
                KeyCode::Esc => break,
                KeyCode::Enter => {
                    match index {
                        0 => settings.data = value,
                        1 => settings.output = value,
                        2 => {
                            if let Ok(v) = value.parse() {
                                settings.batch = v;
                            }
                        }
                        3 => {
                            if let Ok(v) = value.parse() {
                                settings.epochs = v;
                            }
                        }
                        4 => {
                            if let Ok(v) = value.parse() {
                                settings.lr = v;
                            }
                        }
                        5 => {
                            if let Ok(v) = value.parse() {
                                settings.warmup = v;
                            }
                        }
                        6 => {
                            if let Ok(v) = value.parse() {
                                settings.val_interval = v;
                            }
                        }
                        7 => {
                            if let Ok(v) = value.parse() {
                                settings.val_batches = v;
                            }
                        }
                        8 => {
                            if let Ok(v) = value.parse() {
                                settings.seed = v;
                            }
                        }
                        15 => {
                            if let Ok(v) = value.parse::<usize>() {
                                if (2..=16).contains(&v) {
                                    settings.moe_experts = v;
                                }
                            }
                        }
                        16 => {
                            if let Ok(v) = value.parse::<usize>() {
                                settings.moe_start_layer = v;
                            }
                        }
                        17 => {
                            let trimmed = value.trim();
                            if trimmed.eq_ignore_ascii_case("auto") {
                                settings.offload_vram_budget_mib = 0;
                            } else if let Ok(v) = trimmed.parse::<usize>() {
                                settings.offload_vram_budget_mib = v;
                            }
                        }
                        19 => {
                            if let Ok(v) = value.trim().parse::<usize>() {
                                if v > 0 {
                                    settings.d_model = v;
                                }
                            }
                        }
                        20 => {
                            if let Ok(v) = value.trim().parse::<usize>() {
                                if v > 0 {
                                    settings.n_heads = v;
                                }
                            }
                        }
                        21 => {
                            if let Ok(v) = value.trim().parse::<usize>() {
                                if v > 0 {
                                    settings.d_ff = v;
                                }
                            }
                        }
                        22 => {
                            if let Ok(v) = value.trim().parse::<usize>() {
                                if v > 0 {
                                    settings.n_layers = v;
                                }
                            }
                        }
                        23 => {
                            if let Ok(v) = value.trim().parse::<usize>() {
                                if v > 0 {
                                    settings.lowrank_rank = v;
                                }
                            }
                        }
                        _ => {}
                    }
                    break;
                }
                KeyCode::Backspace => {
                    value.pop();
                }
                KeyCode::Char(ch) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    value.push(ch)
                }
                _ => {}
            }
        }
    }
    Ok(())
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
) {
    let area = frame.area();
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(6),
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
                    Style::default()
                        .bg(BG_SELECTED)
                        .fg(FG_WHITE)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(FG_WHITE)
                };
                ListItem::new(Line::from(spans)).style(style)
            })
            .collect()
    };
    let mut state = ListState::default();
    if !entries.is_empty() {
        state.select(Some(selected.min(entries.len() - 1)));
    }
    frame.render_stateful_widget(
        List::new(items)
            .block(themed_block(Span::styled(
                " CHECKPOINTS ",
                Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
            )))
            .highlight_symbol("› "),
        list_area,
        &mut state,
    );
    frame.render_widget(
        Paragraph::new(vec![
            Line::from(Span::styled(
                message,
                Style::default().fg(ACCENT_RED_BRIGHT),
            )),
            Line::from(Span::styled(
                "↑/↓ Select  Enter/R Resume  D Delete  F Refresh  Esc Back",
                Style::default().fg(FG_MUTED),
            )),
        ])
        .block(
            Block::default()
                .borders(Borders::TOP)
                .border_style(Style::default().fg(BORDER_GRAY))
                .style(Style::default().bg(BG_DARK)),
        ),
        outer[2],
    );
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
    loop {
        terminal
            .draw(|frame| {
                render_checkpoint_manager(frame, output_dir, &entries, selected, &message)
            })
            .map_err(|e| e.to_string())?;
        if !event::poll(Duration::from_millis(200)).map_err(|e| e.to_string())? {
            continue;
        }
        let Event::Key(key) = event::read().map_err(|e| e.to_string())? else {
            continue;
        };
        if key.kind != KeyEventKind::Press {
            continue;
        }
        match key.code {
            KeyCode::Esc | KeyCode::Char('q') | KeyCode::Char('Q') => return Ok(None),
            KeyCode::Enter | KeyCode::Char('r') | KeyCode::Char('R') if !entries.is_empty() => {
                let item = &entries[selected.min(entries.len() - 1)];
                let path = output_dir.join(&item.name);
                let has_bpk = path.join("model.bpk").is_file() && path.join("optimizer.bpk").is_file();
                let has_bin = path.join("model.bin").is_file() && path.join("optimizer.bin").is_file();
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
                let confirmed = loop {
                    terminal
                        .draw(|frame| {
                            let area = centered_rect(76, 8, frame.area());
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
                            frame.render_widget(
                                Paragraph::new(vec![
                                    Line::from(format!("Delete {} ({})?", checkpoint_name, size)),
                                    Line::from("This removes its model and optimizer state."),
                                    Line::from("Y: delete permanently    Any other key: cancel"),
                                ])
                                .block(block)
                                .wrap(Wrap { trim: true }),
                                area,
                            );
                        })
                        .map_err(|e| e.to_string())?;
                    if let Event::Key(confirm) = event::read().map_err(|e| e.to_string())? {
                        if confirm.kind != KeyEventKind::Press {
                            continue;
                        }
                        break matches!(confirm.code, KeyCode::Char('y') | KeyCode::Char('Y'));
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

fn transcript_scroll_bounds(area: Rect, transcript: &str) -> (usize, usize) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(5),
            Constraint::Length(5),
            Constraint::Length(3),
        ])
        .split(area);
    let inner_width = chunks[1].width.saturating_sub(2) as usize;
    let inner_height = chunks[1].height.saturating_sub(2) as usize;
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
            } else if line == "[EOS]" {
                Line::from(Span::styled(line, Style::default().fg(FG_MUTED)))
            } else {
                Line::from(Span::styled(line, Style::default().fg(FG_GRAY)))
            }
        })
        .collect()
}

fn render_inference_playground(
    frame: &mut Frame,
    checkpoint: &str,
    transcript: &str,
    input: &str,
    status: &str,
    scroll_offset: u16,
    auto_scroll: bool,
) {
    let area = frame.area();
    frame.render_widget(Block::default().style(Style::default().bg(BG_DARK)), area);
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(5),
            Constraint::Length(5),
            Constraint::Length(3),
        ])
        .split(area);
    let (max_scroll, _) = transcript_scroll_bounds(area, transcript);
    let effective_scroll = if auto_scroll {
        max_scroll
    } else {
        (scroll_offset as usize).min(max_scroll)
    } as u16;
    frame.render_widget(
        Paragraph::new(brand_header("INFERENCE PLAYGROUND")).block(
            Block::default()
                .borders(Borders::BOTTOM)
                .border_style(Style::default().fg(ACCENT_RED))
                .style(Style::default().bg(BG_DARK)),
        ),
        chunks[0],
    );
    let title_text = if max_scroll == 0 {
        format!(" MODEL: {checkpoint} ")
    } else if auto_scroll {
        format!(" MODEL: {checkpoint} · LIVE [{effective_scroll}/{max_scroll}] ")
    } else {
        format!(" MODEL: {checkpoint} · SCROLL [{effective_scroll}/{max_scroll}] ")
    };
    frame.render_widget(
        Paragraph::new(styled_transcript(transcript))
            .wrap(Wrap { trim: false })
            .scroll((effective_scroll, 0))
            .block(themed_block(Span::styled(
                title_text,
                Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
            ))),
        chunks[1],
    );
    frame.render_widget(
        Paragraph::new(Span::styled(input, Style::default().fg(FG_WHITE)))
            .wrap(Wrap { trim: false })
            .block(
                Block::default()
                    .title(Span::styled(
                        " PROMPT (Enter to generate) ",
                        Style::default()
                            .fg(ACCENT_RED_BRIGHT)
                            .add_modifier(Modifier::BOLD),
                    ))
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(ACCENT_RED))
                    .style(Style::default().bg(BG_PANEL).fg(FG_WHITE)),
            ),
        chunks[2],
    );
    frame.render_widget(
        Paragraph::new(vec![
            Line::from(Span::styled(
                status,
                Style::default().fg(ACCENT_RED_BRIGHT),
            )),
            Line::from(Span::styled(
                "↑/↓ PgUp/PgDn Home/End Scroll  Enter Generate  Esc Back",
                Style::default().fg(FG_MUTED),
            )),
        ])
        .block(
            Block::default()
                .borders(Borders::TOP)
                .border_style(Style::default().fg(BORDER_GRAY))
                .style(Style::default().bg(BG_DARK)),
        ),
        chunks[3],
    );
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
        .and_then(|name| name.strip_prefix("adapter-"))
        .and_then(|suffix| suffix.parse::<usize>().ok())
        .unwrap_or(0)
}

fn inference_adapter_search_dirs(
    main_output: &Path,
    sft_output: Option<&Path>,
) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(output) = sft_output.filter(|path| !path.as_os_str().is_empty()) {
        dirs.push(output.to_path_buf());
    }
    let parent = main_output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if let Ok(entries) = fs::read_dir(parent) {
        for entry in entries.flatten() {
            if !entry.file_type().map(|kind| kind.is_dir()).unwrap_or(false) {
                continue;
            }
            let path = entry.path();
            if path.join("sft_run.json").is_file() || path.join("adapters").is_dir() {
                dirs.push(path);
            }
        }
    }
    if main_output.join("adapters").is_dir() || main_output.join("adapter.json").is_file() {
        dirs.push(main_output.to_path_buf());
    }
    dirs.sort();
    dirs.dedup();
    dirs
}

fn collect_adapter_candidates(search_dirs: &[PathBuf]) -> Vec<InferenceAdapterCandidate> {
    let mut adapter_dirs = Vec::new();
    for dir in search_dirs {
        if dir.join("adapter.json").is_file() && dir.join("adapter.bin").is_file() {
            adapter_dirs.push(dir.clone());
        }
        let adapters_dir = dir.join("adapters");
        let Ok(entries) = fs::read_dir(&adapters_dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir()
                || !path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("adapter-"))
            {
                continue;
            }
            if path.join("adapter.json").is_file() && path.join("adapter.bin").is_file() {
                adapter_dirs.push(path);
            }
        }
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
    loop {
        terminal
            .draw(|frame| {
                let chunks = Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([
                        Constraint::Length(3),
                        Constraint::Min(4),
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
                                .bg(BG_SELECTED)
                                .add_modifier(Modifier::BOLD)
                        } else {
                            Style::default().fg(FG_WHITE)
                        };
                        ListItem::new(row.as_str()).style(style)
                    })
                    .collect::<Vec<_>>();
                let mut state = ListState::default();
                state.select(Some(selected));
                frame.render_stateful_widget(
                    List::new(items)
                        .block(themed_block(Span::styled(
                            " SELECT ",
                            Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
                        )))
                        .highlight_symbol("› "),
                    chunks[1],
                    &mut state,
                );
                frame.render_widget(
                    Paragraph::new(Span::styled(
                        "↑/↓ Select   Enter Confirm   Esc Back",
                        Style::default().fg(FG_MUTED),
                    ))
                    .block(
                        Block::default()
                            .borders(Borders::TOP)
                            .border_style(Style::default().fg(BORDER_GRAY))
                            .style(Style::default().bg(BG_DARK)),
                    ),
                    chunks[2],
                );
            })
            .map_err(|e| e.to_string())?;
        if !event::poll(Duration::from_millis(200)).map_err(|e| e.to_string())? {
            continue;
        }
        let Event::Key(key) = event::read().map_err(|e| e.to_string())? else {
            continue;
        };
        if key.kind != KeyEventKind::Press {
            continue;
        }
        match key.code {
            KeyCode::Esc | KeyCode::Char('q') | KeyCode::Char('Q') => return Ok(None),
            KeyCode::Up => selected = selected.saturating_sub(1),
            KeyCode::Down => selected = (selected + 1).min(rows.len() - 1),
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
    let search_dirs = inference_adapter_search_dirs(
        Path::new(&settings.output),
        (!sft_output.as_os_str().is_empty()).then_some(sft_output.as_path()),
    );
    let mut fine_tuned: Vec<FineTunedInferenceChoice> = Vec::new();
    for adapter_candidate in collect_adapter_candidates(&search_dirs) {
        'find_base: for run in &runs {
            for entry in &run.checkpoints {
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
        let Some(selection) = choose_inference_item(
            terminal,
            "INFERENCE PLAYGROUND · SELECT MODEL",
            &model_rows,
        )?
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
        let checkpoint_rows = run
            .checkpoints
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
        let chosen = &run.checkpoints[checkpoint_index];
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
    let mut input = String::new();
    let mut scroll_offset: u16 = 0;
    let mut auto_scroll = true;
    let mut last_max_scroll: usize = 0;
    let mut last_page_size: usize = 10;
    let mut status = if loaded_adapter.is_some() {
        "Inference ready with base + LoRA adapter. Use Alpaca-style prompts for SFT responses."
            .to_string()
    } else {
        "Inference ready with base only (no adapter).".to_string()
    };
    loop {
        terminal
            .draw(|frame| {
                let (max_scroll, page_size) = transcript_scroll_bounds(frame.area(), &transcript);
                last_max_scroll = max_scroll;
                last_page_size = page_size;
                if auto_scroll {
                    scroll_offset = max_scroll.min(u16::MAX as usize) as u16;
                } else {
                    scroll_offset = (scroll_offset as usize).min(max_scroll).min(u16::MAX as usize) as u16;
                }
                render_inference_playground(
                    frame,
                    &checkpoint_label,
                    &transcript,
                    &input,
                    &status,
                    scroll_offset,
                    auto_scroll,
                )
            })
            .map_err(|e| e.to_string())?;
        if !event::poll(Duration::from_millis(200)).map_err(|e| e.to_string())? {
            continue;
        }
        let Event::Key(key) = event::read().map_err(|e| e.to_string())? else {
            continue;
        };
        if key.kind != KeyEventKind::Press {
            continue;
        }
        match key.code {
            KeyCode::Esc => break,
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
            KeyCode::Backspace => {
                input.pop();
            }
            KeyCode::Enter => {
                let prompt = input.trim().to_owned();
                if prompt.is_empty() {
                    continue;
                }
                input.clear();
                let encoding = tokenizer
                    .encode(prompt.as_str(), false)
                    .map_err(|e| e.to_string())?;
                let available = checkpoint
                    .run
                    .sequence_length
                    .saturating_sub(encoding.len().saturating_add(1));
                if available == 0 {
                    status = format!(
                        "Prompt is too long for the {}-token context.",
                        checkpoint.run.sequence_length
                    );
                    continue;
                }
                let max_new_tokens = available.min(48);
                status = format!("Generating up to {max_new_tokens} tokens...");
                auto_scroll = true;
                terminal
                    .draw(|frame| {
                        let (max_scroll, page_size) =
                            transcript_scroll_bounds(frame.area(), &transcript);
                        last_max_scroll = max_scroll;
                        last_page_size = page_size;
                        scroll_offset = max_scroll.min(u16::MAX as usize) as u16;
                        render_inference_playground(
                            frame,
                            &checkpoint_label,
                            &transcript,
                            &input,
                            &status,
                            scroll_offset,
                            auto_scroll,
                        )
                    })
                    .map_err(|e| e.to_string())?;
                match greedy_generate_with_adapter(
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
                ) {
                    Ok(generation) => {
                        transcript.push_str("PROMPT\n");
                        transcript.push_str(&prompt);
                        transcript.push_str("\n\nGENERATION\n");
                        transcript.push_str(&generation.text);
                        transcript.push_str(if generation.stopped_on_eos {
                            "\n\n[EOS]\n\n"
                        } else {
                            "\n\n"
                        });
                        auto_scroll = true;
                        status = format!("Generated {} tokens.", generation.token_ids.len());
                    }
                    Err(error) => status = format!("Generation failed: {error}"),
                }
            }
            KeyCode::Char(ch) if !key.modifiers.contains(KeyModifiers::CONTROL) => input.push(ch),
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
    ]
}

fn edit_value_modal(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    label: &str,
    initial: &str,
) -> io::Result<Option<String>> {
    let mut value = initial.to_owned();
    loop {
        terminal.draw(|frame| {
            let area = centered_rect(70, 7, frame.area());
            frame.render_widget(Clear, area);
            let block = Block::default()
                .title(Span::styled(
                    format!(" Edit {label} "),
                    Style::default()
                        .fg(ACCENT_RED_BRIGHT)
                        .add_modifier(Modifier::BOLD),
                ))
                .borders(Borders::ALL)
                .border_style(Style::default().fg(ACCENT_RED))
                .style(Style::default().bg(BG_PANEL).fg(FG_WHITE));
            let paragraph = Paragraph::new(vec![
                Line::from(Span::styled(value.as_str(), Style::default().fg(FG_WHITE))),
                Line::from(Span::styled(
                    "Enter: apply   Esc: cancel",
                    Style::default().fg(FG_MUTED),
                )),
            ])
            .block(block);
            frame.render_widget(paragraph, area);
            frame.set_cursor_position((area.x + 1 + value.chars().count() as u16, area.y + 2));
        })?;
        if let Event::Key(key) = event::read()? {
            if key.kind != KeyEventKind::Press {
                continue;
            }
            match key.code {
                KeyCode::Esc => return Ok(None),
                KeyCode::Enter => return Ok(Some(value)),
                KeyCode::Backspace => {
                    value.pop();
                }
                KeyCode::Char(ch) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    value.push(ch)
                }
                _ => {}
            }
        }
    }
}

fn edit_sft_setting(
    settings: &mut SftSettings,
    index: usize,
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
) -> io::Result<()> {
    let rows = sft_setting_rows(settings);
    let Some((label, current)) = rows.get(index) else {
        return Ok(());
    };
    let current = if matches!(index, 5) && settings.validation_batches == 0 {
        "0".to_owned()
    } else {
        current.clone()
    };
    let Some(value) = edit_value_modal(terminal, &format!("SFT · {label}"), &current)? else {
        return Ok(());
    };
    let trimmed = value.trim();
    match index {
        0 => settings.base_checkpoint = trimmed.to_owned(),
        1 => settings.tokenizer = trimmed.to_owned(),
        2 => settings.data = trimmed.to_owned(),
        3 => settings.validation_data = trimmed.to_owned(),
        4 => {
            if let Ok(v) = trimmed.parse::<usize>() {
                if v > 0 {
                    settings.validation_interval = v;
                }
            }
        }
        5 => {
            if let Ok(v) = trimmed.parse::<usize>() {
                settings.validation_batches = v;
            }
        }
        6 => settings.output = trimmed.to_owned(),
        7 => settings.resume = trimmed.to_owned(),
        8 => {
            if let Ok(v) = trimmed.parse::<usize>() {
                if v > 0 {
                    settings.max_steps = v;
                }
            }
        }
        9 => {
            if let Ok(v) = trimmed.parse::<usize>() {
                if v > 0 {
                    settings.batch_size = v;
                }
            }
        }
        10 => {
            if let Ok(v) = trimmed.parse::<usize>() {
                settings.max_seq_len = v;
            }
        }
        11 => {
            if let Ok(v) = trimmed.parse::<f64>() {
                if v.is_finite() && v > 0.0 {
                    settings.learning_rate = v;
                }
            }
        }
        12 => {
            if let Ok(v) = trimmed.parse::<f32>() {
                if v.is_finite() && v >= 0.0 {
                    settings.weight_decay = v;
                }
            }
        }
        13 => {
            if let Ok(v) = trimmed.parse::<f32>() {
                if v.is_finite() && (0.0..1.0).contains(&v) {
                    settings.beta_2 = v;
                }
            }
        }
        14 => {
            if let Ok(v) = trimmed.parse::<f32>() {
                if v.is_finite() && v > 0.0 {
                    settings.grad_clip = v;
                }
            }
        }
        15 => {
            if let Ok(v) = trimmed.parse::<u64>() {
                settings.seed = v;
            }
        }
        16 => {
            if let Ok(v) = trimmed.parse::<usize>() {
                if v > 0 {
                    settings.save_every = v;
                }
            }
        }
        17 => {
            if let Ok(v) = trimmed.parse::<usize>() {
                if v > 0 {
                    settings.log_every = v;
                }
            }
        }
        18 => {
            if let Ok(v) = trimmed.parse::<usize>() {
                if v > 0 {
                    settings.lora_rank = v;
                }
            }
        }
        19 => {
            if let Ok(v) = trimmed.parse::<f32>() {
                if v.is_finite() && v >= 0.0 {
                    settings.lora_alpha = v;
                }
            }
        }
        20 => {
            if let Ok(v) = trimmed.parse::<f64>() {
                if v.is_finite() && (0.0..1.0).contains(&v) {
                    settings.lora_dropout = v;
                }
            }
        }
        21 => settings.lora_targets = trimmed.to_owned(),
        22 => settings.lora_layers = trimmed.to_owned(),
        _ => {}
    }
    Ok(())
}

fn sft_cli_args(settings: &SftSettings) -> Result<Vec<String>, String> {
    let required = |value: &str, name: &str| -> Result<String, String> {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            Err(format!("set {name} first"))
        } else {
            Ok(trimmed.to_owned())
        }
    };
    let base_checkpoint = required(&settings.base_checkpoint, "Base checkpoint")?;
    let tokenizer = required(&settings.tokenizer, "Tokenizer")?;
    let data = required(&settings.data, "Training JSONL")?;
    let output = required(&settings.output, "Output directory")?;
    if settings.max_steps == 0 {
        return Err("Max steps must be positive".into());
    }
    if settings.batch_size == 0 {
        return Err("Batch size must be positive".into());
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
    if settings.validation_interval == 0 {
        return Err("Validation every must be positive".into());
    }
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
        "--batch-size".to_owned(),
        settings.batch_size.to_string(),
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
        lora_layers.to_owned(),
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
    Ok((records / batch_size).max(1))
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

fn sft_output_preflight(settings: &SftSettings) -> Result<(), String> {
    let output = Path::new(settings.output.trim());
    if !settings.resume.trim().is_empty() || !output.join("sft_run.json").is_file() {
        return Ok(());
    }
    let has_adapter = fs::read_dir(output.join("adapters"))
        .ok()
        .map(|entries| {
            entries.filter_map(Result::ok).any(|entry| {
                entry.path().is_dir()
                    && entry
                        .file_name()
                        .to_str()
                        .is_some_and(|name| name.starts_with("adapter-"))
            })
        })
        .unwrap_or(false);
    Err(format!(
        "{} already has sft_run.json; use a new Output directory or set Resume adapter (saved adapters: {})",
        output.display(),
        if has_adapter { "yes" } else { "none yet" }
    ))
}

fn launch_sft_from_tui(
    settings: &SftSettings,
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
) -> Result<String, String> {
    let args = sft_cli_args(settings)?;
    ensure_no_active_training()?;
    sft_output_preflight(settings)?;
    let steps_per_epoch = sft_steps_per_epoch(settings.data.trim(), settings.batch_size)?;
    save_sft_settings(settings)?;
    let log_dir = Path::new(settings.output.trim());
    fs::create_dir_all(log_dir)
        .map_err(|e| format!("could not create output directory {}: {e}", log_dir.display()))?;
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
    let session = ActiveTraining {
        pid: child.id(),
        output: settings.output.trim().to_owned(),
        total_steps: settings.max_steps,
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
    let run_dir = if base_path.join("model.bin").is_file() || base_path.join("model.bpk").is_file() {
        base_path
            .parent()
            .ok_or_else(|| "base checkpoint directory has no parent run directory".to_owned())?
    } else {
        base_path
    };
    let run_path = run_dir.join("run.json");
    let raw = fs::read_to_string(&run_path)
        .map_err(|e| format!("{}: {e}", run_path.display()))?;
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
        .unwrap_or("octonion")
        .to_ascii_lowercase();
    if kernel != "lowrank" && kernel != "octonion" {
        return Err(format!("run.json has unknown matrix_kernel '{kernel}'"));
    }
    let lowrank_rank = run
        .get("lowrank_rank")
        .and_then(|value| value.as_u64())
        .unwrap_or(64);
    if kernel == "lowrank" && lowrank_rank == 0 {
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
        if kernel == "lowrank" {
            estimate_mul(lowrank_rank, input + output)
        } else {
            if input % 8 != 0 || output % 8 != 0 {
                return Err("octonion base requires d_model/d_ff multiples of 8".into());
            }
            estimate_mul(8, estimate_mul(output / 8, input / 8)?)
        }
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
            TargetModule::Q
            | TargetModule::K
            | TargetModule::V
            | TargetModule::O => estimate_mul(lora_rank, 2 * d_model),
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

    let micro_batch = SFT_MICRO_BATCH_SIZE
        .min(settings.batch_size)
        .max(1);
    let seq = seq_len as u64;
    let per_token_working = estimate_mul(8, d_model)? + estimate_mul(2, d_ff)? + estimate_mul(heads, seq)?;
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
                format!(
                    "System RAM ~{} RSS (est.)",
                    human_bytes(estimate.ram_bytes)
                ),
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
                "FP32 + checkpointing; actual varies with batch seq and CUDA allocator.",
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
                "Runs always use single-example micro-batches with gradient accumulation.",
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
) {
    let area = frame.area();
    frame.render_widget(Block::default().style(Style::default().bg(BG_DARK)), area);
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(8),
            Constraint::Length(3),
        ])
        .split(area);
    frame.render_widget(
        Paragraph::new(brand_header("SFT · LORA TRAINING")).block(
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

    let rows = sft_setting_rows(settings);
    let items: Vec<ListItem> = rows
        .iter()
        .enumerate()
        .map(|(i, (name, value))| {
            let is_sel = i == selected;
            let row_style = if is_sel {
                Style::default()
                    .fg(FG_WHITE)
                    .bg(BG_SELECTED)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(FG_GRAY).bg(BG_PANEL)
            };
            let display_value = if value.is_empty() && matches!(i, 3 | 7) {
                "(none)".to_owned()
            } else {
                value.clone()
            };
            let val_style = if is_sel {
                row_style
            } else {
                Style::default().fg(FG_WHITE).bg(BG_PANEL)
            };
            ListItem::new(Line::from(vec![
                Span::styled(format!(" {:<26} ", name), row_style),
                Span::styled(display_value, val_style),
            ]))
            .style(row_style)
        })
        .collect();
    let mut list_state = ListState::default();
    list_state.select(Some(selected));
    frame.render_stateful_widget(
        List::new(items)
            .block(themed_block(Span::styled(
                " SFT / LORA CONFIGURATION ",
                Style::default()
                    .fg(ACCENT_RED_BRIGHT)
                    .add_modifier(Modifier::BOLD),
            )))
            .highlight_style(
                Style::default()
                    .bg(BG_SELECTED)
                    .fg(FG_WHITE)
                    .add_modifier(Modifier::BOLD),
            )
            .highlight_symbol("› "),
        columns[0],
        &mut list_state,
    );

    let right = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(46), Constraint::Percentage(54)])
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

    let command = match sft_cli_args(settings) {
        Ok(args) => format!("octox {}", format_command(&args)),
        Err(error) => format!("Incomplete configuration: {error}"),
    };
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
    let tokenizer = if settings.tokenizer.trim().is_empty() {
        "<tokenizer>"
    } else {
        settings.tokenizer.trim()
    };
    let commands = vec![
        Line::from(Span::styled(
            "TRAIN",
            Style::default()
                .fg(ACCENT_RED_BRIGHT)
                .add_modifier(Modifier::BOLD),
        )),
        Line::from(Span::styled(command, Style::default().fg(FG_WHITE))),
        Line::from(""),
        Line::from(Span::styled(
            "BASE + ADAPTER INFERENCE",
            Style::default()
                .fg(ACCENT_RED_BRIGHT)
                .add_modifier(Modifier::BOLD),
        )),
        Line::from(Span::styled(
            format!(
                "octox generate --checkpoint {checkpoint} --tokenizer {tokenizer} --adapter {output}/adapters/adapter-NNNNNN --prompt \"...\" --max-new-tokens 128"
            ),
            Style::default().fg(FG_GRAY),
        )),
        Line::from(""),
        Line::from(Span::styled(
            "MERGE (LowRank base only)",
            Style::default()
                .fg(ACCENT_RED_BRIGHT)
                .add_modifier(Modifier::BOLD),
        )),
        Line::from(Span::styled(
            format!(
                "octox sft merge --base-checkpoint {checkpoint} --adapter {output}/adapters/adapter-NNNNNN --output {output}_merged"
            ),
            Style::default().fg(FG_GRAY),
        )),
        Line::from(""),
        Line::from(Span::styled(
            "CPU-offload paged SFT is not implemented; runs use standard Burn CUDA.",
            Style::default().fg(FG_MUTED),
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

    let footer = Paragraph::new(vec![
        Line::from(Span::styled(
            status,
            Style::default().fg(ACCENT_RED_BRIGHT),
        )),
        Line::from(Span::styled(
            "↑/↓ Navigate  Enter Edit  S Start SFT  Esc Back",
            Style::default().fg(FG_MUTED),
        )),
    ])
    .block(
        Block::default()
            .borders(Borders::TOP)
            .border_style(Style::default().fg(BORDER_GRAY))
            .style(Style::default().bg(BG_DARK)),
    );
    frame.render_widget(footer, outer[2]);
}

fn sft_training_screen(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    main: &Settings,
) -> Result<(), String> {
    let mut settings = load_sft_settings(main);
    let mut selected = 0usize;
    let mut status = "Configure LoRA SFT, then press S to start. Esc returns.".to_string();
    loop {
        terminal
            .draw(|frame| render_sft_screen(frame, &settings, selected, &status))
            .map_err(|e| e.to_string())?;
        if !event::poll(Duration::from_millis(200)).map_err(|e| e.to_string())? {
            continue;
        }
        let Event::Key(key) = event::read().map_err(|e| e.to_string())? else {
            continue;
        };
        if key.kind != KeyEventKind::Press {
            continue;
        }
        match key.code {
            KeyCode::Esc => {
                let _ = save_sft_settings(&settings);
                return Ok(());
            }
            KeyCode::Up => selected = selected.saturating_sub(1),
            KeyCode::Down => {
                selected = (selected + 1).min(sft_setting_rows(&settings).len().saturating_sub(1));
            }
            KeyCode::Enter => {
                edit_sft_setting(&mut settings, selected, terminal).map_err(|e| e.to_string())?;
                let _ = save_sft_settings(&settings);
                status = "Setting saved.".into();
            }
            KeyCode::Char('s') | KeyCode::Char('S') => {
                status = match launch_sft_from_tui(&settings, terminal) {
                    Ok(message) => message,
                    Err(error) => format!("SFT failed: {error}"),
                };
            }
            _ => {}
        }
    }
}

fn render(frame: &mut Frame, settings: &Settings, selected: usize, message: &str) {
    let area = frame.area();
    frame.render_widget(Block::default().style(Style::default().bg(BG_DARK)), area);
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Length(3),
            Constraint::Min(8),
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
            vec![
                Line::from(Span::styled(
                    format!("Total params      {}", fmt(parameters)),
                    Style::default().fg(FG_WHITE).add_modifier(Modifier::BOLD),
                )),
                Line::from(Span::styled(
                    format!("Active params/tok {}", fmt(active_parameters)),
                    Style::default().fg(ACCENT_RED_BRIGHT),
                )),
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
                    format!(
                        "Kernel / Rank     {}{}",
                        settings.matrix_kernel,
                        if settings.matrix_kernel == "lowrank" {
                            format!(" (r={})", settings.lowrank_rank)
                        } else {
                            String::new()
                        }
                    ),
                    Style::default().fg(FG_GRAY),
                )),
                Line::from(Span::styled(
                    format!(
                        "Vocab / Ctx       {} / {}",
                        fmt(d.vocab),
                        fmt(d.seq)
                    ),
                    Style::default().fg(FG_GRAY),
                )),
                Line::from(Span::styled(
                    format!(
                        "LM embeddings     {}",
                        if settings.tied { "TIED" } else { "UNTIED" }
                    ),
                    Style::default().fg(FG_MUTED),
                )),
            ]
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
    let config_rows = setting_rows(settings);
    let items: Vec<ListItem> = config_rows
        .iter()
        .enumerate()
        .map(|(i, (name, value))| {
            let is_sel = i == selected;
            let row_style = if is_sel {
                Style::default()
                    .fg(FG_WHITE)
                    .bg(BG_SELECTED)
                    .add_modifier(Modifier::BOLD)
            } else if i >= 19 {
                Style::default().fg(FG_WHITE).bg(BG_PANEL)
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
            ListItem::new(Line::from(vec![
                Span::styled(format!(" {:<34} ", name), row_style),
                Span::styled(value.as_str(), val_style),
            ]))
            .style(row_style)
        })
        .collect();
    let mut list_state = ListState::default();
    list_state.select(Some(selected));
    frame.render_stateful_widget(
        List::new(items)
            .block(themed_block(Span::styled(
                " TRAINING & MODEL CONFIGURATION ",
                Style::default().fg(ACCENT_RED_BRIGHT).add_modifier(Modifier::BOLD),
            )))
            .highlight_style(
                Style::default()
                    .bg(BG_SELECTED)
                    .fg(FG_WHITE)
                    .add_modifier(Modifier::BOLD),
            )
            .highlight_symbol("› "),
        config_area,
        &mut list_state,
    );

    let footer = Paragraph::new(vec![
        Line::from(Span::styled(
            message,
            Style::default().fg(ACCENT_RED_BRIGHT),
        )),
        Line::from(Span::styled(
            "↑/↓ Navigate  Enter Edit  Space Toggle  S Start  A Attach  C Checkpoints  I Inference  L SFT LoRA  Q Quit",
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
) {
    let area = frame.area();
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Length(11),
            Constraint::Length(5),
            Constraint::Min(5),
            Constraint::Length(2),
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
            "Raw loss: {:>9}     AVG100: {:>9}     Validation: {:>9}",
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
    frame.render_widget(
        Paragraph::new(Span::styled(
            if done {
                "Training process exited. Press any key to return."
            } else {
                "Monitoring live metrics · press Q to detach (training continues)."
            },
            Style::default().fg(FG_GRAY),
        )),
        chunks[4],
    );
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
    loop {
        let run_dir = match kind {
            ActiveKind::Pretrain => newest_run_dir(root, start_wall),
            ActiveKind::Sft => Some(root.to_path_buf()),
        };
        let status = child.try_wait().map_err(|e| e.to_string())?;
        let done = status.is_some();
        let gpu_live = gpu_poller.snapshot();
        terminal
            .draw(|frame| {
                render_training_monitor(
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
                )
            })
            .map_err(|e| e.to_string())?;
        if done {
            if event::poll(Duration::from_millis(250)).map_err(|e| e.to_string())? {
                let _ = event::read().map_err(|e| e.to_string())?;
                break;
            }
        } else if event::poll(Duration::from_millis(250)).map_err(|e| e.to_string())? {
            if let Event::Key(key) = event::read().map_err(|e| e.to_string())? {
                if key.kind == KeyEventKind::Press
                    && matches!(key.code, KeyCode::Char('q') | KeyCode::Char('Q'))
                {
                    break;
                }
            }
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
    loop {
        let run_dir = match session.kind {
            ActiveKind::Pretrain => newest_run_dir(root, std::time::UNIX_EPOCH),
            ActiveKind::Sft => Some(root.to_path_buf()),
        };
        let done = !process_is_running(session.pid, session.kind);
        let gpu_live = gpu_poller.snapshot();
        terminal
            .draw(|frame| {
                render_training_monitor(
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
                )
            })
            .map_err(|e| e.to_string())?;
        if event::poll(Duration::from_millis(250)).map_err(|e| e.to_string())? {
            if let Event::Key(key) = event::read().map_err(|e| e.to_string())? {
                if key.kind == KeyEventKind::Press
                    && matches!(key.code, KeyCode::Char('q') | KeyCode::Char('Q'))
                {
                    break;
                }
            }
        }
        if done {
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
    let d = data_info(&settings.data)?;
    if resume_from.is_none() && !(1..=64).contains(&settings.batch) {
        return Err("batch size must be 1..=64".into());
    }
    if !(1..=100).contains(&settings.epochs) {
        return Err("epochs must be 1..=100".into());
    }
    if resume_from.is_none() && (!settings.lr.is_finite() || settings.lr <= 0.0) {
        return Err("learning rate must be positive".into());
    }
    if resume_from.is_none()
        && (settings.kernel == "dense_fp16_cublas" || settings.kernel == "dense_bf16_cublas")
        && !cfg!(feature = "cublas-gemm")
    {
        return Err("binary lacks cublas-gemm feature".into());
    }
    if resume_from.is_none() {
        if settings.d_model == 0
            || settings.n_heads == 0
            || settings.d_ff == 0
            || settings.n_layers == 0
        {
            return Err("Model dimensions (d_model, n_heads, d_ff, n_layers) must be > 0".into());
        }
        if settings.d_model % settings.n_heads != 0 {
            return Err(format!(
                "d_model ({}) must be divisible by n_heads ({})",
                settings.d_model, settings.n_heads
            ));
        }
        if settings.lowrank_rank == 0
            || settings.lowrank_rank > settings.d_model.min(settings.d_ff)
        {
            return Err(format!(
                "lowrank_rank ({}) must be in 1..={}",
                settings.lowrank_rank,
                settings.d_model.min(settings.d_ff)
            ));
        }
    }
    if resume_from.is_none()
        && settings.moe
        && (!(2..=16).contains(&settings.moe_experts)
            || settings.moe_start_layer >= settings.n_layers)
    {
        return Err("MoE requires 2..=16 experts and a valid first layer".into());
    }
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
        settings.matrix_kernel.clone(),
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
    let mut forward_kernel = settings.kernel.clone();
    let mut dw_kernel = if settings.kernel.contains("bf16") {
        "dense_bf16".to_string()
    } else if settings.kernel.contains("fp16") {
        "dense_fp16".to_string()
    } else {
        "baseline".to_string()
    };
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
        forward_kernel = string("octonion_forward_kernel")?;
        dw_kernel = string("octonion_dw_kernel")?;
        let saved_matrix_kernel = config
            .get("matrix_kernel")
            .and_then(|v| v.as_str())
            .unwrap_or("octonion");
        if settings.matrix_kernel != saved_matrix_kernel {
            return Err(format!(
                "checkpoint uses Matrix kernel '{saved_matrix_kernel}'; select the same Matrix kernel before resuming"
            ));
        }
        args.extend(["--matrix-kernel".into(), saved_matrix_kernel.to_owned()]);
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
    cmd.arg(exe)
        .args(args)
        .env("OCTOX_OCTONION_FORWARD_KERNEL", &forward_kernel)
        .env("OCTOX_OCTONION_DW_KERNEL", &dw_kernel);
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
            TerminalClear(ClearType::All),
            MoveTo(0, 0),
            LeaveAlternateScreen
        );
        let _ = disable_raw_mode();
    }
}
fn tui() -> Result<(), String> {
    let mut settings = fs::read_to_string("target/octox_tui.json")
        .ok()
        .and_then(|raw| serde_json::from_str::<Settings>(&raw).ok())
        .unwrap_or_default();
    let mut selected = 0usize;
    let mut message =
        if read_active_training()
            .is_some_and(|session| process_is_running(session.pid, session.kind))
        {
            "Training is active in background. Press A to reattach to its monitor.".to_string()
        } else {
            "Ready. Select a setting to configure your training run.".to_string()
        };
    let _guard = TuiGuard::enter()?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = ratatui::Terminal::new(backend).map_err(|e| e.to_string())?;
    loop {
        terminal
            .draw(|frame| render(frame, &settings, selected, &message))
            .map_err(|e| e.to_string())?;
        if !event::poll(Duration::from_millis(200)).map_err(|e| e.to_string())? {
            continue;
        }
        let Event::Key(key) = event::read().map_err(|e| e.to_string())? else {
            continue;
        };
        if key.kind != KeyEventKind::Press {
            continue;
        }
        match key.code {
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
                    Ok(()) => message = "Returned from SFT LoRA Training.".into(),
                    Err(error) => message = format!("SFT screen unavailable: {error}"),
                }
            }
            KeyCode::Char('c') | KeyCode::Char('C') => {
                let manifest_path = Path::new(&settings.data).join("manifest.json");
                let manifest_raw = fs::read_to_string(&manifest_path)
                    .map_err(|e| format!("{}: {e}", manifest_path.display()))?;
                let manifest: serde_json::Value =
                    serde_json::from_str(&manifest_raw).map_err(|e| e.to_string())?;
                let tokenizer_sha256 = manifest
                    .get("tokenizer_sha256")
                    .and_then(|value| value.as_str())
                    .ok_or("dataset manifest has no tokenizer SHA-256")?;
                match checkpoint_manager(
                    &mut terminal,
                    Path::new(&settings.output),
                    tokenizer_sha256,
                )? {
                    Some(checkpoint_path) => {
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
                    None => message = "Returned from Checkpoint Manager.".into(),
                }
            }
            KeyCode::Char('s') | KeyCode::Char('S') => {
                save(&settings);
                match launch(&settings, &mut terminal, None) {
                    Ok(()) => message = "Training completed successfully.".into(),
                    Err(error) => message = error,
                }
            }
            KeyCode::Up => selected = selected.saturating_sub(1),
            KeyCode::Down => {
                selected = (selected + 1).min(setting_rows(&settings).len().saturating_sub(1));
            }
            KeyCode::Enter => {
                edit_setting(&mut settings, selected, &mut terminal).map_err(|e| e.to_string())?;
                save(&settings);
                message = "Setting saved.".into();
            }
            KeyCode::Char(' ') => {
                toggle(&mut settings, selected);
                save(&settings);
            }
            KeyCode::Left | KeyCode::Right if selected == 9 => {
                toggle(&mut settings, selected);
                save(&settings);
            }
            _ => {}
        }
    }
    Ok(())
}
#[cfg(test)]
mod sft_tui_tests {
    use super::{
        ActiveKind, ActiveTraining, SftSettings, discover_compatible_adapters, format_command,
        inference_adapter_search_dirs, log_tail, sft_cli_args, sft_output_preflight,
        sft_resource_estimate, sft_steps_per_epoch,
    };
    use octox::sft::cli::SFT_EXAMPLE_JSONL;

    #[test]
    fn rejects_reusing_sft_output_without_resume_adapter() {
        let path = std::env::temp_dir().join(format!(
            "octox_sft_tui_output_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("sft_run.json"), "{}").unwrap();
        let mut settings = SftSettings::default();
        settings.output = path.display().to_string();
        let error = sft_output_preflight(&settings).unwrap_err();
        assert!(error.contains("already has sft_run.json"));
        assert!(error.contains("saved adapters: none yet"));
        assert!(error.contains("Resume adapter"));

        settings.resume = "target/octox_run_sft/adapters/adapter-000100".into();
        assert!(sft_output_preflight(&settings).is_ok());
        settings.resume.clear();
        std::fs::remove_file(path.join("sft_run.json")).unwrap();
        assert!(sft_output_preflight(&settings).is_ok());
        let _ = std::fs::remove_dir_all(path);
    }

    #[test]
    fn estimates_sft_resources_from_base_run_config() {
        let path = std::env::temp_dir().join(format!(
            "octox_sft_tui_estimate_{}",
            std::process::id()
        ));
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
        assert_eq!(estimate.micro_batch, 1);
        assert_eq!(estimate.effective_batch, 8);
        assert_eq!(estimate.lora_layer_count, 4);
        assert_eq!(estimate.lora_target_count, 6);
        let gib = 1024u64 * 1024 * 1024;
        assert!(
            estimate.vram_peak_bytes > gib
                && estimate.vram_peak_bytes < (2 * gib),
            "unexpected VRAM estimate {}",
            estimate.vram_peak_bytes
        );
        assert!(
            estimate.ram_bytes > 400 * 1024 * 1024
                && estimate.ram_bytes < 800 * 1024 * 1024
        );

        // Restricting layers/targets reduces adapter estimates; invalid model
        // sequence or missing base metadata returns a readable error.
        settings.lora_layers = "0,2-3".into();
        settings.lora_targets = "q,k".into();
        let smaller = sft_resource_estimate(&settings).unwrap();
        assert_eq!(smaller.lora_layer_count, 3);
        assert_eq!(smaller.lora_target_count, 2);
        assert!(smaller.lora_params < estimate.lora_params);

        settings.max_seq_len = 1024;
        assert!(sft_resource_estimate(&settings)
            .unwrap_err()
            .contains("3..=512"));
        settings.max_seq_len = 0;
        settings.base_checkpoint = path.join("missing").display().to_string();
        assert!(sft_resource_estimate(&settings)
            .unwrap_err()
            .contains("run.json"));
        let _ = std::fs::remove_dir_all(path);
    }

    #[test]
    fn reports_last_nonempty_log_lines_for_failed_launch() {
        let path = std::env::temp_dir().join(format!(
            "octox_sft_tui_log_{}.log",
            std::process::id()
        ));
        std::fs::write(&path, "first\n\nsecond line  \nthird\n").unwrap();
        assert_eq!(
            log_tail(&path, 2).as_deref(),
            Some("second line | third")
        );
        let _ = std::fs::remove_file(&path);
        assert_eq!(log_tail(&path, 2), None);
    }

    #[test]
    fn counts_sft_steps_per_epoch_from_jsonl() {
        let path = std::env::temp_dir().join(format!(
            "octox_sft_tui_steps_{}.jsonl",
            std::process::id()
        ));
        std::fs::write(
            &path,
            "{\"output\":\"a\"}\n\n{\"output\":\"b\"}\n{\"output\":\"c\"}\n",
        )
        .unwrap();
        let steps = sft_steps_per_epoch(path.to_str().unwrap(), 2).unwrap();
        assert_eq!(steps, 1);
        assert!(sft_steps_per_epoch(path.to_str().unwrap(), 4).is_err());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn active_training_session_supports_pretrain_and_sft_kinds() {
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
        assert!(args.windows(2).any(|w| w == ["--validation-data", "data/val.jsonl"]));
        assert!(
            args.windows(2)
                .any(|w| w == ["--resume", "target/octox_sft/adapters/adapter-000100"])
        );
        assert!(args.windows(2).any(|w| w == ["--lora-layers", "0,2-3"]));
        assert!(
            args.windows(2)
                .any(|w| w == ["--validation-interval", "1000"])
        );
        assert!(
            args.windows(2)
                .any(|w| w == ["--validation-batches", "0"])
        );
        assert!(format_command(&args).starts_with("sft --base-checkpoint "));

        let mut invalid = SftSettings::default();
        invalid.validation_interval = 0;
        assert!(sft_cli_args(&invalid).unwrap_err().contains("Validation every"));
    }

    #[test]
    fn sft_cli_args_rejects_missing_or_invalid_configuration() {
        let mut settings = SftSettings::default();
        settings.base_checkpoint.clear();
        assert!(sft_cli_args(&settings).unwrap_err().contains("Base checkpoint"));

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
        for (step, base_sha) in [(10usize, "base-sha"), (20usize, "base-sha"), (30, "other-base")]
        {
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
            inference_adapter_search_dirs(&main_output, Some(sft_output.as_path()));
        assert!(search_dirs.contains(&sft_output));
        let found = discover_compatible_adapters(&search_dirs, "base-sha", Some("token-sha"));
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].step, 20);
        assert_eq!(found[1].step, 10);
        assert!(found.iter().all(|candidate| candidate
            .path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with("adapter-"))));
        assert!(discover_compatible_adapters(&search_dirs, "base-sha", Some("wrong-token"))
            .is_empty());
        let _ = std::fs::remove_dir_all(root);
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
