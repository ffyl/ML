#[path = "octox_train.rs"]
mod trainer;

use std::{
    env, fs,
    io,
    path::Path,
    process::{Command, Stdio},
    time::Duration,
};

use crossterm::{
    event::{self, Event, KeyCode, KeyEventKind, KeyModifiers},
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use burn::prelude::Device;
use octox::{data::wiki::{BOS_ID, EOS_ID, PAD_ID}, models::generation::{greedy_generate, load_inference_checkpoint}};
use tokenizers::Tokenizer;
use ratatui::{
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Clear, List, ListItem, ListState, Paragraph, Wrap},
    Frame, Terminal,
};

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct Settings {
    data: String, output: String, batch: usize, epochs: usize, lr: f64,
    warmup: usize, val_interval: usize, val_batches: usize, seed: u64,
    tied: bool, checkpoint: bool, kernel: String,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            data: "data/processed/wiki_en".into(),
            output: "target/octox_run".into(),
            batch: 16, epochs: 1, lr: 0.001, warmup: 500,
            val_interval: 1000, val_batches: 32, seed: 12345,
            tied: true, checkpoint: true, kernel: "dense_fp16_cublas".into(),
        }
    }
}

struct DataInfo {
    tokens: u64, validation: u64, windows: u64, docs: u64, vocab: u64, seq: u64,
}
fn field(v: &serde_json::Value, path: &[&str]) -> u64 {
    path.iter().try_fold(v, |x, k| x.get(*k))
        .and_then(|x| x.as_u64()).unwrap_or(0)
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
    };
    if d.tokens == 0 || d.windows == 0 {
        return Err("manifest has no training tokens/windows".into());
    }
    Ok(d)
}
fn last_speed() -> Option<f64> {
    let mut found = None;
    for entry in fs::read_dir("target").ok()?.flatten() {
        let path = entry.path().join("metrics.jsonl");
        if let Ok(content) = fs::read_to_string(path) {
            for line in content.lines().rev().take(30) {
                if let Ok(value) = serde_json::from_str::<serde_json::Value>(line) {
                    if let Some(rate) = value.get("targets_per_second")
                        .and_then(|x| x.as_f64()).filter(|x| *x > 0.0) {
                        found = Some(rate);
                        break;
                    }
                }
            }
        }
    }
    found
}
fn fmt(n: u64) -> String {
    let raw = n.to_string();
    let mut out = String::new();
    for (i, ch) in raw.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 { out.push(','); }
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
        9 => settings.kernel = match settings.kernel.as_str() {
            "dense_fp16_cublas" => "dense_fp16".into(),
            "dense_fp16" => "baseline".into(),
            _ => "dense_fp16_cublas".into(),
        },
        10 => settings.tied = !settings.tied,
        11 => settings.checkpoint = !settings.checkpoint,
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
        ("Validation batches", if s.val_batches == 0 { "Full split".into() } else { s.val_batches.to_string() }),
        ("Random seed", s.seed.to_string()),
        ("Forward kernel", s.kernel.clone()),
        ("Tied embeddings", if s.tied { "ON" } else { "OFF" }.into()),
        ("Activation checkpointing", if s.checkpoint { "BALANCED" } else { "OFF" }.into()),
    ]
}
fn edit_setting(settings: &mut Settings, index: usize, terminal: &mut Terminal<CrosstermBackend<io::Stdout>>) -> io::Result<()> {
    let rows = setting_rows(settings);
    let Some((label, current)) = rows.get(index) else { return Ok(()); };
    if index >= 9 {
        toggle(settings, index);
        return Ok(());
    }
    let mut value = current.clone();
    loop {
        terminal.draw(|frame| {
            let area = centered_rect(70, 7, frame.area());
            frame.render_widget(Clear, area);
            let block = Block::default().title(format!(" Edit {label} "))
                .borders(Borders::ALL).border_style(Style::default().fg(Color::Cyan));
            let paragraph = Paragraph::new(vec![
                Line::from(value.as_str()),
                Line::from(Span::styled("Enter: apply   Esc: cancel", Style::default().fg(Color::DarkGray))),
            ]).block(block);
            frame.render_widget(paragraph, area);
            frame.set_cursor_position((area.x + 1 + value.chars().count() as u16, area.y + 2));
        })?;
        if let Event::Key(key) = event::read()? {
            if key.kind != KeyEventKind::Press { continue; }
            match key.code {
                KeyCode::Esc => break,
                KeyCode::Enter => {
                    match index {
                        0 => settings.data = value,
                        1 => settings.output = value,
                        2 => if let Ok(v) = value.parse() { settings.batch = v; },
                        3 => if let Ok(v) = value.parse() { settings.epochs = v; },
                        4 => if let Ok(v) = value.parse() { settings.lr = v; },
                        5 => if let Ok(v) = value.parse() { settings.warmup = v; },
                        6 => if let Ok(v) = value.parse() { settings.val_interval = v; },
                        7 => if let Ok(v) = value.parse() { settings.val_batches = v; },
                        8 => if let Ok(v) = value.parse() { settings.seed = v; },
                        _ => {}
                    }
                    break;
                }
                KeyCode::Backspace => { value.pop(); }
                KeyCode::Char(ch) if !key.modifiers.contains(KeyModifiers::CONTROL) => value.push(ch),
                _ => {}
            }
        }
    }
    Ok(())
}
fn centered_rect(percent_x: u16, height: u16, area: Rect) -> Rect {
    let vertical = Layout::default().direction(Direction::Vertical)
        .constraints([Constraint::Length(height.min(area.height)), Constraint::Min(0)])
        .split(Rect::new(area.x, area.y + area.height.saturating_sub(height) / 2, area.width, height.min(area.height)));
    let width = area.width.saturating_mul(percent_x) / 100;
    Rect::new(area.x + area.width.saturating_sub(width) / 2, vertical[0].y, width, vertical[0].height)
}

#[derive(Clone)]
struct CheckpointEntry { step: usize, size_bytes: u64, is_best: bool }

fn directory_size(path: &Path) -> io::Result<u64> {
    let mut total = 0u64;
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        if kind.is_symlink() { continue; }
        if kind.is_dir() { total = total.saturating_add(directory_size(&entry.path())?); }
        else if kind.is_file() { total = total.saturating_add(entry.metadata()?.len()); }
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
    metrics.lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter_map(|row| {
            let step = usize::try_from(row.get("step")?.as_u64()?).ok()?;
            let loss = row.get("validation_loss")?.as_f64()?;
            loss.is_finite().then_some((step, loss))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(step, _)| step)
}

fn checkpoint_entries(output_dir: &Path) -> io::Result<Vec<CheckpointEntry>> {
    if !output_dir.is_dir() { return Ok(Vec::new()); }
    let best = best_checkpoint_step(output_dir);
    let mut entries = Vec::new();
    for entry in fs::read_dir(output_dir)? {
        let entry = entry?;
        if !entry.file_type()?.is_dir() { continue; }
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue; };
        let Some(step) = name.strip_prefix("checkpoint-").and_then(|v| v.parse::<usize>().ok()) else { continue; };
        entries.push(CheckpointEntry { step, size_bytes: directory_size(&entry.path())?, is_best: best == Some(step) });
    }
    entries.sort_by_key(|entry| entry.step);
    Ok(entries)
}

fn human_bytes(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["B", "KiB", "MiB", "GiB"];
    let mut value = bytes as f64;
    let mut unit = 0usize;
    while value >= 1024.0 && unit < UNITS.len() - 1 { value /= 1024.0; unit += 1; }
    format!("{value:.2} {}", UNITS[unit])
}

fn render_checkpoint_manager(frame: &mut Frame, output_dir: &Path, entries: &[CheckpointEntry], selected: usize, message: &str) {
    let area = frame.area();
    let outer = Layout::default().direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(6), Constraint::Length(3)]).split(area);
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(" OCTOX ", Style::default().fg(Color::Magenta).add_modifier(Modifier::BOLD)),
            Span::raw("CHECKPOINT MANAGER"),
        ])).block(Block::default().borders(Borders::BOTTOM)), outer[0]);

    let total = entries.iter().fold(0u64, |sum, item| sum.saturating_add(item.size_bytes));
    let content = Layout::default().direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(3)]).split(outer[1]);
    let info = vec![
        Line::from(vec![Span::styled("Output: ", Style::default().fg(Color::Cyan)), Span::raw(output_dir.display().to_string())]),
        Line::from(format!("Checkpoints: {}    Total size: {}", entries.len(), human_bytes(total))),
    ];
    frame.render_widget(Paragraph::new(info).block(Block::default().title(" STORAGE ").borders(Borders::ALL)), content[0]);
    let list_area = content[1];
    let items = if entries.is_empty() {
        vec![ListItem::new("No checkpoints found in this output directory.")]
    } else {
        entries.iter().enumerate().map(|(index, item)| {
            let mut spans = vec![
                Span::raw(format!("checkpoint-{:06}", item.step)),
                Span::raw(format!("    {}", human_bytes(item.size_bytes))),
            ];
            if item.is_best { spans.push(Span::styled("    BEST", Style::default().fg(Color::Green).add_modifier(Modifier::BOLD))); }
            let style = if index == selected { Style::default().bg(Color::Cyan).fg(Color::Black).add_modifier(Modifier::BOLD) } else { Style::default() };
            ListItem::new(Line::from(spans)).style(style)
        }).collect()
    };
    let mut state = ListState::default();
    if !entries.is_empty() { state.select(Some(selected.min(entries.len() - 1))); }
    frame.render_stateful_widget(List::new(items).block(Block::default().title(" CHECKPOINTS ").borders(Borders::ALL)).highlight_symbol("› "), list_area, &mut state);
    frame.render_widget(
        Paragraph::new(vec![
            Line::from(Span::styled(message, Style::default().fg(Color::Yellow))),
            Line::from(Span::styled("↑/↓ Select  D Delete  R Refresh  Esc Back", Style::default().fg(Color::DarkGray))),
        ]).block(Block::default().borders(Borders::TOP)), outer[2]);
}

fn checkpoint_manager(terminal: &mut Terminal<CrosstermBackend<io::Stdout>>, output_dir: &Path) -> Result<(), String> {
    let mut selected = 0usize;
    let mut message = "Best checkpoint is protected from manual deletion.".to_string();
    let mut entries = checkpoint_entries(output_dir).map_err(|e| e.to_string())?;
    loop {
        terminal.draw(|frame| render_checkpoint_manager(frame, output_dir, &entries, selected, &message)).map_err(|e| e.to_string())?;
        if !event::poll(Duration::from_millis(200)).map_err(|e| e.to_string())? { continue; }
        let Event::Key(key) = event::read().map_err(|e| e.to_string())? else { continue; };
        if key.kind != KeyEventKind::Press { continue; }
        match key.code {
            KeyCode::Esc | KeyCode::Char('q') | KeyCode::Char('Q') => break,
            KeyCode::Up => selected = selected.saturating_sub(1),
            KeyCode::Down => selected = (selected + 1).min(entries.len().saturating_sub(1)),
            KeyCode::Char('r') | KeyCode::Char('R') => {
                entries = checkpoint_entries(output_dir).map_err(|e| e.to_string())?;
                selected = selected.min(entries.len().saturating_sub(1));
                message = "Checkpoint list refreshed.".into();
            }
            KeyCode::Char('d') | KeyCode::Char('D') if !entries.is_empty() => {
                let item = &entries[selected.min(entries.len() - 1)];
                if item.is_best { message = "Refusing to delete the best-validation checkpoint.".into(); continue; }
                let step = item.step;
                let size = human_bytes(item.size_bytes);
                let path = output_dir.join(format!("checkpoint-{step:06}"));
                let mut confirmed = false;
                loop {
                    terminal.draw(|frame| {
                        let area = centered_rect(76, 8, frame.area());
                        frame.render_widget(Clear, area);
                        let block = Block::default().title(" Confirm checkpoint deletion ").borders(Borders::ALL).border_style(Style::default().fg(Color::Red));
                        frame.render_widget(Paragraph::new(vec![
                            Line::from(format!("Delete checkpoint-{:06} ({})?", step, size)),
                            Line::from("This removes its model and optimizer state."),
                            Line::from("Y: delete permanently    Any other key: cancel"),
                        ]).block(block).wrap(Wrap { trim: true }), area);
                    }).map_err(|e| e.to_string())?;
                    if let Event::Key(confirm) = event::read().map_err(|e| e.to_string())? {
                        if confirm.kind != KeyEventKind::Press { continue; }
                        confirmed = matches!(confirm.code, KeyCode::Char('y') | KeyCode::Char('Y'));
                        break;
                    }
                }
                if confirmed {
                    let metadata = fs::symlink_metadata(&path).map_err(|e| e.to_string())?;
                    if !metadata.is_dir() || metadata.file_type().is_symlink() {
                        message = "Refusing to remove a non-directory checkpoint path.".into();
                    } else {
                        fs::remove_dir_all(&path).map_err(|e| e.to_string())?;
                        let summary_path = output_dir.join("summary.json");
                        if let Ok(raw) = fs::read_to_string(&summary_path) {
                            if let Ok(mut summary) = serde_json::from_str::<serde_json::Value>(&raw) {
                                if let Some(inventory) = summary.get_mut("checkpoint_inventory").and_then(|v| v.as_array_mut()) {
                                    inventory.retain(|item| item.get("step").and_then(|v| v.as_u64()) != Some(step as u64));
                                    if let Ok(updated) = serde_json::to_vec_pretty(&summary) {
                                        let _ = fs::write(&summary_path, updated);
                                    }
                                }
                            }
                        }
                        message = format!("Deleted checkpoint-{:06}; freed approximately {}.", step, size);
                        entries = checkpoint_entries(output_dir).map_err(|e| e.to_string())?;
                        selected = selected.min(entries.len().saturating_sub(1));
                    }
                } else { message = "Deletion cancelled.".into(); }
            }
            _ => {}
        }
    }
    Ok(())
}


fn render_inference_playground(
    frame: &mut Frame,
    checkpoint: &str,
    transcript: &str,
    input: &str,
    status: &str,
) {
    let area = frame.area();
    let chunks = Layout::default().direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(5), Constraint::Length(5), Constraint::Length(3)])
        .split(area);
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(" OCTOX ", Style::default().fg(Color::Magenta).add_modifier(Modifier::BOLD)),
            Span::raw("INFERENCE PLAYGROUND"),
        ])).block(Block::default().borders(Borders::BOTTOM)),
        chunks[0],
    );
    frame.render_widget(
        Paragraph::new(transcript).wrap(Wrap { trim: false })
            .block(Block::default().title(format!(" MODEL: {checkpoint} ")).borders(Borders::ALL)),
        chunks[1],
    );
    frame.render_widget(
        Paragraph::new(input).wrap(Wrap { trim: false })
            .block(Block::default().title(" PROMPT (Enter to generate) ").borders(Borders::ALL)),
        chunks[2],
    );
    frame.render_widget(
        Paragraph::new(vec![
            Line::from(Span::styled(status, Style::default().fg(Color::Yellow))),
            Line::from(Span::styled("Type prompt  Enter Generate  Esc Back", Style::default().fg(Color::DarkGray))),
        ]).block(Block::default().borders(Borders::TOP)),
        chunks[3],
    );
}

fn inference_playground(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    settings: &Settings,
) -> Result<(), String> {
    let entries = checkpoint_entries(Path::new(&settings.output)).map_err(|e| e.to_string())?;
    if entries.is_empty() {
        return Err(format!("no checkpoints found in {}", settings.output));
    }
    let chosen = entries.iter().find(|entry| entry.is_best)
        .or_else(|| entries.last()).ok_or("no usable checkpoint")?;
    let checkpoint_path = Path::new(&settings.output).join(format!("checkpoint-{:06}", chosen.step));
    let checkpoint_label = format!("checkpoint-{:06}", chosen.step);

    terminal.draw(|frame| {
        let area = frame.area();
        frame.render_widget(Clear, area);
        frame.render_widget(
            Paragraph::new(format!("Loading {checkpoint_label} onto CUDA device 0..."))
                .block(Block::default().title(" OCTOX INFERENCE ").borders(Borders::ALL)),
            area,
        );
    }).map_err(|e| e.to_string())?;

    let device = Device::cuda(0);
    let checkpoint = load_inference_checkpoint(&checkpoint_path, &device).map_err(|e| e.to_string())?;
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

    let mut transcript = format!(
        "Loaded {}\nModel tensors: {}\nGreedy decoding; max context: {} tokens.\n\n",
        checkpoint.checkpoint_identity,
        checkpoint.model_parameter_tensor_count,
        checkpoint.run.sequence_length,
    );
    let mut input = String::new();
    let mut status = "Inference ready. This is raw causal generation, not instruction-tuned chat.".to_string();
    loop {
        terminal.draw(|frame| render_inference_playground(
            frame, &checkpoint_label, &transcript, &input, &status,
        )).map_err(|e| e.to_string())?;
        if !event::poll(Duration::from_millis(200)).map_err(|e| e.to_string())? { continue; }
        let Event::Key(key) = event::read().map_err(|e| e.to_string())? else { continue; };
        if key.kind != KeyEventKind::Press { continue; }
        match key.code {
            KeyCode::Esc => break,
            KeyCode::Backspace => { input.pop(); }
            KeyCode::Enter => {
                let prompt = input.trim().to_owned();
                if prompt.is_empty() { continue; }
                input.clear();
                let encoding = tokenizer.encode(prompt.as_str(), false).map_err(|e| e.to_string())?;
                let available = checkpoint.run.sequence_length.saturating_sub(encoding.len().saturating_add(1));
                if available == 0 {
                    status = format!("Prompt is too long for the {}-token context.", checkpoint.run.sequence_length);
                    continue;
                }
                let max_new_tokens = available.min(48);
                status = format!("Generating up to {max_new_tokens} tokens...");
                terminal.draw(|frame| render_inference_playground(
                    frame, &checkpoint_label, &transcript, &input, &status,
                )).map_err(|e| e.to_string())?;
                match greedy_generate(
                    &checkpoint.model,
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
                        transcript.push_str(if generation.stopped_on_eos { "\n\n[EOS]\n\n" } else { "\n\n" });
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

fn render(frame: &mut Frame, settings: &Settings, selected: usize, message: &str) {
    let area = frame.area();
    let outer = Layout::default().direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3), Constraint::Length(3),
            Constraint::Min(8), Constraint::Length(3),
        ]).split(area);

    let header = Paragraph::new(Line::from(vec![
        Span::styled(" OCTOX ", Style::default().fg(Color::Magenta).add_modifier(Modifier::BOLD)),
        Span::styled("MODEL STUDIO", Style::default().fg(Color::Gray)),
        Span::raw("                                      "),
        Span::styled("v0.3  RATATUI", Style::default().fg(Color::DarkGray)),
    ])).block(Block::default().borders(Borders::BOTTOM));
    frame.render_widget(header, outer[0]);

    let project = Paragraph::new(vec![
        Line::from(vec![Span::styled("Dataset  ", Style::default().fg(Color::Cyan)), Span::raw(settings.data.as_str())]),
        Line::from(vec![Span::styled("Output   ", Style::default().fg(Color::Cyan)), Span::raw(settings.output.as_str())]),
    ]).block(Block::default().title(" PROJECT ").borders(Borders::ALL));
    frame.render_widget(project, outer[1]);

    let body = Layout::default().direction(Direction::Vertical)
        .constraints([Constraint::Percentage(44), Constraint::Percentage(56)]).split(outer[2]);
    let columns = Layout::default().direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)]).split(body[0]);

    let dataset = match data_info(&settings.data) {
        Ok(d) => vec![
            Line::from(format!("Train tokens       {}", fmt(d.tokens))),
            Line::from(format!("Validation tokens  {}", fmt(d.validation))),
            Line::from(format!("Documents          {}", fmt(d.docs))),
            Line::from(format!("Vocabulary         {}", fmt(d.vocab))),
            Line::from(format!("Windows            {}", fmt(d.windows))),
            Line::from(format!("Sequence length    {}", fmt(d.seq))),
        ],
        Err(e) => vec![
            Line::styled("Dataset not ready", Style::default().fg(Color::Red)),
            Line::from(e),
            Line::from("Expected manifest.json in dataset directory"),
        ],
    };
    frame.render_widget(
        Paragraph::new(dataset).block(Block::default().title(" DATASET OVERVIEW ").borders(Borders::ALL)).wrap(Wrap { trim: true }),
        columns[0],
    );

    let estimate = match data_info(&settings.data) {
        Ok(d) => {
            let updates = d.windows.div_ceil(settings.batch.max(1) as u64) * settings.epochs as u64;
            let eta = last_speed().map(|rate| format!("{:.1} min", d.tokens as f64 * settings.epochs as f64 / rate / 60.0))
                .unwrap_or_else(|| "not calibrated".into());
            vec![
                Line::from(format!("Epochs             {}", settings.epochs)),
                Line::from(format!("Batch size         {}", settings.batch)),
                Line::from(format!("Optimizer updates  ~{}", fmt(updates))),
                Line::from(format!("Total train tokens {}", fmt(d.tokens.saturating_mul(settings.epochs as u64)))),
                Line::from(format!("Estimated ETA      {eta}")),
            ]
        }
        Err(_) => vec![Line::from("Training estimate unavailable")],
    };
    frame.render_widget(
        Paragraph::new(estimate).block(Block::default().title(" TRAINING ESTIMATE ").borders(Borders::ALL)).wrap(Wrap { trim: true }),
        columns[1],
    );

    let config_area = body[1];
    let config_rows = setting_rows(settings);
    let items: Vec<ListItem> = config_rows.iter().enumerate().map(|(i, (name, value))| {
        let style = if i == selected {
            Style::default().fg(Color::Black).bg(Color::Cyan).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(Color::White)
        };
        ListItem::new(Line::from(vec![
            Span::styled(format!(" {:<25} ", name), style),
            Span::styled(value.as_str(), style),
        ])).style(style)
    }).collect();
    let mut list_state = ListState::default();
    list_state.select(Some(selected));
    frame.render_stateful_widget(
        List::new(items).block(Block::default().title(" TRAINING CONFIGURATION ").borders(Borders::ALL))
            .highlight_style(Style::default().bg(Color::Cyan).fg(Color::Black))
            .highlight_symbol("› "),
        config_area, &mut list_state,
    );

    let footer = Paragraph::new(vec![
        Line::from(Span::styled(message, Style::default().fg(Color::Green))),
        Line::from(Span::styled("↑/↓ Navigate  Enter Edit  Space Toggle  ←/→ Kernel  S Start  C Checkpoints  I Inference  Q Quit",
            Style::default().fg(Color::DarkGray))),
    ]).block(Block::default().borders(Borders::TOP));
    frame.render_widget(footer, outer[3]);
}
fn launch(settings: &Settings) -> Result<(), String> {
    let d = data_info(&settings.data)?;
    if !(1..=64).contains(&settings.batch) { return Err("batch size must be 1..=64".into()); }
    if !(1..=100).contains(&settings.epochs) { return Err("epochs must be 1..=100".into()); }
    if !settings.lr.is_finite() || settings.lr <= 0.0 { return Err("learning rate must be positive".into()); }
    if settings.kernel == "dense_fp16_cublas" && !cfg!(feature = "cublas-gemm") {
        return Err("binary lacks cublas-gemm feature".into());
    }
    println!("Planned optimizer updates: ~{}", d.windows.div_ceil(settings.batch as u64) * settings.epochs as u64);
    println!("Training tokens per epoch: {}", d.tokens);
    println!("Output: {}", settings.output);
    println!("Press Enter to start, Ctrl+C to cancel...");
    let mut line = String::new();
    let _ = io::stdin().read_line(&mut line);
    let exe = env::current_exe().map_err(|e| e.to_string())?;
    let mut args = vec![
        "--cli-internal".into(), "--data-dir".into(), settings.data.clone(),
        "--output-dir".into(), settings.output.clone(), "--epochs".into(), settings.epochs.to_string(),
        "--batch-size".into(), settings.batch.to_string(), "--lr".into(), settings.lr.to_string(),
        "--warmup-steps".into(), settings.warmup.to_string(), "--validation-interval".into(),
        settings.val_interval.to_string(), "--validation-batches".into(), settings.val_batches.to_string(),
        "--seed".into(), settings.seed.to_string(),
    ];
    if settings.tied { args.push("--tie-weights".into()); }
    if settings.checkpoint { args.extend(["--gradient-checkpointing".into(), "balanced".into()]); }
    let status = Command::new(exe).args(args)
        .env("OCTOX_OCTONION_FORWARD_KERNEL", &settings.kernel)
        .status().map_err(|e| format!("failed to launch trainer: {e}"))?;
    if !status.success() { return Err(format!("trainer exited with {status}")); }
    println!("\nTraining completed. Press Enter to exit.");
    let _ = io::stdin().read_line(&mut String::new());
    Ok(())
}
struct TuiGuard;
impl TuiGuard {
    fn enter() -> Result<Self, String> {
        enable_raw_mode().map_err(|e| e.to_string())?;
        execute!(io::stdout(), EnterAlternateScreen).map_err(|e| e.to_string())?;
        Ok(Self)
    }
}
impl Drop for TuiGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen);
    }
}
fn tui() -> Result<(), String> {
    let mut settings = fs::read_to_string("target/octox_tui.json").ok()
        .and_then(|raw| serde_json::from_str::<Settings>(&raw).ok()).unwrap_or_default();
    let mut selected = 0usize;
    let mut message = "Ready. Select a setting to configure your training run.".to_string();
    let _guard = TuiGuard::enter()?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = ratatui::Terminal::new(backend).map_err(|e| e.to_string())?;
    loop {
        terminal.draw(|frame| render(frame, &settings, selected, &message))
            .map_err(|e| e.to_string())?;
        if !event::poll(Duration::from_millis(200)).map_err(|e| e.to_string())? { continue; }
        let Event::Key(key) = event::read().map_err(|e| e.to_string())? else { continue; };
        if key.kind != KeyEventKind::Press { continue; }
        match key.code {
            KeyCode::Char('q') | KeyCode::Char('Q') => { save(&settings); break; }
            KeyCode::Char('i') | KeyCode::Char('I') => {
                match inference_playground(&mut terminal, &settings) {
                    Ok(()) => message = "Returned from Inference Playground.".into(),
                    Err(error) => message = format!("Inference unavailable: {error}"),
                }
            }
            KeyCode::Char('c') | KeyCode::Char('C') => {
                checkpoint_manager(&mut terminal, Path::new(&settings.output))?;
                message = "Returned from Checkpoint Manager.".into();
            }
            KeyCode::Char('s') | KeyCode::Char('S') => {
                save(&settings);
                drop(terminal);
                drop(_guard);
                let result = launch(&settings);
                return result;
            }
            KeyCode::Up => selected = selected.saturating_sub(1),
            KeyCode::Down => selected = (selected + 1).min(11),
            KeyCode::Enter => {
                edit_setting(&mut settings, selected, &mut terminal).map_err(|e| e.to_string())?;
                save(&settings);
                message = "Setting saved.".into();
            }
            KeyCode::Char(' ') => { toggle(&mut settings, selected); save(&settings); }
            KeyCode::Left | KeyCode::Right if selected == 9 => { toggle(&mut settings, selected); save(&settings); }
            _ => {}
        }
    }
    Ok(())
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
        println!("OctoX Model Studio\nRun octox for the Ratatui interface, or pass trainer flags directly.");
        return;
    }
    let mut forwarded = vec![first.unwrap()];
    forwarded.extend(args);
    if let Err(error) = trainer::run_with_args(forwarded) {
        eprintln!("octox: {error}");
        std::process::exit(1);
    }
}
