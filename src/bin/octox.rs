#[path = "octox_train.rs"]
mod trainer;

use std::{
    env, fs,
    io::{self, Read, Write},
    path::Path,
    process::{Command, Stdio},
};

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct Settings {
    data: String, output: String, batch: usize, epochs: usize, lr: f64,
    warmup: usize, val_interval: usize, val_batches: usize, seed: u64,
    tied: bool, checkpoint: bool, kernel: String,
}
impl Default for Settings {
    fn default() -> Self {
        Self { data:"data/processed/wiki_en".into(), output:"target/octox_run".into(),
            batch:16, epochs:1, lr:0.001, warmup:500, val_interval:1000,
            val_batches:32, seed:12345, tied:true, checkpoint:true,
            kernel:"dense_fp16_cublas".into() }
    }
}
struct DataInfo { tokens:u64, validation:u64, windows:u64, docs:u64, vocab:u64, seq:u64 }
fn field(v:&serde_json::Value, path:&[&str])->u64 {
    path.iter().try_fold(v, |x,k| x.get(*k)).and_then(|x|x.as_u64()).unwrap_or(0)
}
fn data_info(path:&str)->Result<DataInfo,String>{
    let p=Path::new(path).join("manifest.json");
    let raw=fs::read_to_string(&p).map_err(|e|format!("{}: {e}",p.display()))?;
    let v:serde_json::Value=serde_json::from_str(&raw).map_err(|e|e.to_string())?;
    let d=DataInfo{tokens:field(&v,&["train","content_token_count"]),
        validation:field(&v,&["validation","content_token_count"]),
        windows:field(&v,&["train","window_count"]),
        docs:field(&v,&["train","document_count"]),
        vocab:field(&v,&["vocabulary_size"]),
        seq:field(&v,&["windowing","sequence_length"])};
    if d.tokens==0 || d.windows==0 { return Err("manifest has no training tokens/windows".into()); }
    Ok(d)
}
fn last_speed()->Option<f64>{
    let mut found=None;
    for e in fs::read_dir("target").ok()?.flatten(){
        let p=e.path().join("metrics.jsonl");
        if let Ok(s)=fs::read_to_string(p){
            for line in s.lines().rev().take(30){
                if let Ok(v)=serde_json::from_str::<serde_json::Value>(line){
                    if let Some(n)=v.get("targets_per_second").and_then(|x|x.as_f64()).filter(|x|*x>0.0){found=Some(n);break;}
                }
            }
        }
    }
    found
}

struct RawTerminal { saved: String }
impl RawTerminal {
    fn enter() -> Result<Self,String> {
        let saved=Command::new("stty").arg("-g").stdin(Stdio::inherit()).output()
            .map_err(|e|format!("cannot query terminal mode: {e}"))?;
        if !saved.status.success(){return Err("stty requires an interactive terminal".into());}
        let saved=String::from_utf8_lossy(&saved.stdout).trim().to_owned();
        let status=Command::new("stty").args(["raw","-echo"]).status()
            .map_err(|e|e.to_string())?;
        if !status.success(){return Err("failed to enable raw terminal mode".into());}
        print!("\x1b[?1049h\x1b[?25l");
        let _=io::stdout().flush();
        Ok(Self{saved})
    }
}
impl Drop for RawTerminal {
    fn drop(&mut self) {
        let _=Command::new("stty").arg(&self.saved).status();
        print!("\x1b[?25h\x1b[?1049l");
        let _=io::stdout().flush();
    }
}
#[derive(PartialEq)]
enum Key { Up, Down, Left, Right, Enter, Space, Quit, Start, Other }
fn read_key()->io::Result<Key>{
    let mut b=[0u8;1];io::stdin().read_exact(&mut b)?;
    Ok(match b[0]{
        b'q'|b'Q'=>Key::Quit,b's'|b'S'=>Key::Start,b' '=>Key::Space,b'\r'|b'\n'=>Key::Enter,
        0x1b=>{
            let mut seq=[0u8;2];
            if io::stdin().read_exact(&mut seq).is_ok()&&seq[0]==b'['{
                match seq[1]{b'A'=>Key::Up,b'B'=>Key::Down,b'C'=>Key::Right,b'D'=>Key::Left,_=>Key::Other}
            }else{Key::Other}
        },
        _=>Key::Other
    })
}
fn clear(){print!("\x1b[2J\x1b[H");}
fn save(s:&Settings){
    let _=fs::create_dir_all("target");
    if let Ok(v)=serde_json::to_vec_pretty(s){let _=fs::write("target/octox_tui.json",v);}
}
fn edit_value<T:std::str::FromStr+std::fmt::Display>(label:&str,old:T)->T{
    print!("\x1b[?1049l\x1b[?25h\r\n{label} [{old}]: ");let _=io::stdout().flush();
    let mut line=String::new();
    if io::stdin().read_line(&mut line).is_err()||line.trim().is_empty(){return old;}
    line.trim().parse().unwrap_or(old)
}
fn edit_text(label:&str,old:&str)->String{
    print!("\x1b[?1049l\x1b[?25h\r\n{label} [{old}]: ");let _=io::stdout().flush();
    let mut line=String::new();
    if io::stdin().read_line(&mut line).is_err()||line.trim().is_empty(){old.into()}else{line.trim().into()}
}
fn toggle(s:&mut Settings,selected:usize){
    match selected{10=>s.tied=!s.tied,11=>s.checkpoint=!s.checkpoint,_=>{}}
}
fn edit_selected(s:&mut Settings,selected:usize){
    match selected{
        0=>s.data=edit_text("Dataset directory",&s.data),
        1=>s.output=edit_text("Output directory",&s.output),
        2=>s.batch=edit_value("Batch size",s.batch),
        3=>s.epochs=edit_value("Epochs",s.epochs),
        4=>s.lr=edit_value("Learning rate",s.lr),
        5=>s.warmup=edit_value("Warmup steps",s.warmup),
        6=>s.val_interval=edit_value("Validation interval",s.val_interval),
        7=>s.val_batches=edit_value("Validation batches (0 = full split)",s.val_batches),
        8=>s.seed=edit_value("Random seed",s.seed),
        9=>s.kernel=match s.kernel.as_str(){"dense_fp16_cublas"=>"dense_fp16","dense_fp16"=>"baseline",_=>"dense_fp16_cublas"}.into(),
        10|11=>toggle(s,selected),_=>{}
    }
}
fn terminal_size() -> (usize, usize) {
    let output = Command::new("stty").arg("size").output().ok();
    if let Some(output) = output {
        if output.status.success() {
            let value = String::from_utf8_lossy(&output.stdout);
            let mut parts = value.split_whitespace();
            if let (Some(rows), Some(cols)) = (parts.next(), parts.next()) {
                if let (Ok(rows), Ok(cols)) = (rows.parse::<usize>(), cols.parse::<usize>()) {
                    return (rows.max(12), cols.max(40));
                }
            }
        }
    }
    (30, 100)
}
fn fit(value: &str, width: usize) -> String {
    if width == 0 { return String::new(); }
    let value = value.chars().take(width).collect::<String>();
    format!("{value:<width$}")
}
fn panel(title: &str, lines: &[String], width: usize) -> Vec<String> {
    let width = width.max(12);
    let inner = width - 2;
    let title = format!(" {} ", title);
    let mut top = String::from("┌");
    let title_len = title.chars().count().min(inner);
    top.push_str(&title.chars().take(title_len).collect::<String>());
    top.push_str(&"─".repeat(inner.saturating_sub(title_len)));
    top.push('┐');
    let mut out = vec![top];
    for line in lines {
        out.push(format!("│{}│", fit(line, inner)));
    }
    out.push(format!("└{}┘", "─".repeat(inner)));
    out
}
fn side_by_side(left: &[String], right: &[String], gap: usize) -> Vec<String> {
    let height = left.len().max(right.len());
    let left_width = left.iter().map(|x| x.chars().count()).max().unwrap_or(0);
    (0..height).map(|i| {
        let l = left.get(i).cloned().unwrap_or_else(|| " ".repeat(left_width));
        let r = right.get(i).cloned().unwrap_or_default();
        format!("{}{}{}", l, " ".repeat(gap), r)
    }).collect()
}
fn draw(s:&Settings,selected:usize,message:&str){
    let (rows, cols) = terminal_size();
    let width = cols.saturating_sub(2).max(38);
    let mut out: Vec<String> = Vec::new();
    let title = " OCTOX MODEL STUDIO ";
    let version = "v0.2 TUI";
    let header = format!("{}{}", title, format!("{:>width$}", version, width=width.saturating_sub(title.len())));
    out.push(header);
    out.push("─".repeat(width));
    out.push(format!("  Training workspace: OctoX    Dataset: {}", truncate(&s.data, width.saturating_sub(42))));
    out.push(format!("  Output: {}", truncate(&s.output, width.saturating_sub(12))));
    out.push(String::new());

    let info = data_info(&s.data);
    let mut dataset_lines = Vec::new();
    let mut estimate_lines = Vec::new();
    match info {
        Ok(d) => {
            dataset_lines = vec![
                format!("Train tokens   {:>14}", fmt(d.tokens)),
                format!("Validation     {:>14}", fmt(d.validation)),
                format!("Documents      {:>14}", fmt(d.docs)),
                format!("Vocabulary     {:>14}", fmt(d.vocab)),
                format!("Windows        {:>14}", fmt(d.windows)),
                format!("Sequence len.  {:>14}", fmt(d.seq)),
            ];
            let updates = d.windows.div_ceil(s.batch.max(1) as u64) * s.epochs as u64;
            estimate_lines = vec![
                format!("Epochs         {:>12}", s.epochs),
                format!("Batch size     {:>12}", s.batch),
                format!("Updates        {:>12}", fmt(updates)),
                format!("Total tokens   {:>12}", fmt(d.tokens.saturating_mul(s.epochs as u64))),
                format!("Tied weights   {:>12}", if s.tied {"ON"} else {"OFF"}),
                format!("Checkpointing  {:>12}", if s.checkpoint {"BALANCED"} else {"OFF"}),
            ];
            if let Some(rate) = last_speed() {
                estimate_lines.push(format!("ETA            {:>9.1} min", d.tokens as f64 * s.epochs as f64 / rate / 60.0));
            } else {
                estimate_lines.push("ETA            not calibrated".into());
            }
        }
        Err(e) => {
            dataset_lines = vec!["Dataset not ready".into(), truncate(&e, 28)];
            estimate_lines = vec!["Training estimate unavailable".into(), "Check manifest.json".into()];
        }
    }
    if width >= 70 {
        let gap = 2;
        let panel_width = (width - gap) / 2;
        let left = panel("DATASET OVERVIEW", &dataset_lines, panel_width);
        let right = panel("TRAINING ESTIMATE", &estimate_lines, width - panel_width - gap);
        out.extend(side_by_side(&left, &right, gap));
    } else {
        out.extend(panel("DATASET OVERVIEW", &dataset_lines, width));
        out.extend(panel("TRAINING ESTIMATE", &estimate_lines, width));
    }
    out.push(String::new());

    let names = [
        "Dataset directory", "Output directory", "Batch size", "Epochs",
        "Learning rate", "Warmup steps", "Validation interval", "Validation batches",
        "Random seed", "Forward kernel", "Tied embeddings", "Activation checkpointing",
    ];
    let values = [
        s.data.clone(), s.output.clone(), s.batch.to_string(), s.epochs.to_string(),
        s.lr.to_string(), s.warmup.to_string(), s.val_interval.to_string(),
        format!("{}{}", s.val_batches, if s.val_batches == 0 {" (full split)"} else {""}),
        s.seed.to_string(), s.kernel.clone(),
        (if s.tied {"ON"} else {"OFF"}).into(),
        (if s.checkpoint {"BALANCED"} else {"OFF"}).into(),
    ];
    let mut config_lines = Vec::new();
    if width >= 100 {
        let col_width = (width - 3) / 2;
        for i in 0..6 {
            let make = |idx: usize| {
                let marker = if selected == idx { "›" } else { " " };
                format!("{marker} {:<23} {}", names[idx], truncate(&values[idx], col_width.saturating_sub(27)))
            };
            config_lines.push(format!("{}   {}", fit(&make(i), col_width), make(i + 6)));
        }
    } else {
        for i in 0..names.len() {
            let marker = if selected == i { "›" } else { " " };
            config_lines.push(format!("{marker} {:<23} {}", names[i], values[i]));
        }
    }
    let visible = if width >= 100 { 6 } else { rows.saturating_sub(out.len() + 8).clamp(3, 12) };
    let visible = visible.min(config_lines.len());
    let start = if selected >= visible { (selected + 1 - visible).min(config_lines.len() - visible) } else { 0 };
    let end = (start + visible).min(config_lines.len());
    let mut shown = config_lines[start..end].to_vec();
    if start > 0 { shown.insert(0, format!("… {} earlier settings …", start)); }
    if end < config_lines.len() { shown.push(format!("… {} more settings …", config_lines.len() - end)); }
    out.extend(panel("TRAINING CONFIGURATION", &shown, width));
    out.push(String::new());
    out.push(truncate(message, width));
    out.push("↑/↓ Navigate   Enter Edit   Space Toggle   ←/→ Kernel   S Start   Q Quit".into());

    clear();
    for line in out.into_iter().take(rows.saturating_sub(1)) {
        println!("{line}");
    }
    let _=io::stdout().flush();
}
fn truncate(s:&str,n:usize)->String{if s.chars().count()<=n{s.into()}else{format!("{}…",s.chars().take(n.saturating_sub(1)).collect::<String>())}}
fn fmt(n:u64)->String{let s=n.to_string();let mut out=String::new();for (i,c) in s.chars().rev().enumerate(){if i>0&&i%3==0{out.push(',');}out.push(c);}out.chars().rev().collect()}
fn launch(s:&Settings)->Result<(),String>{
    let d=data_info(&s.data)?;
    if !(1..=64).contains(&s.batch){return Err("batch size must be 1..=64".into());}
    if !(1..=100).contains(&s.epochs){return Err("epochs must be 1..=100".into());}
    if !s.lr.is_finite()||s.lr<=0.0{return Err("learning rate must be positive".into());}
    if s.kernel=="dense_fp16_cublas"&&!cfg!(feature="cublas-gemm"){return Err("binary lacks cublas-gemm feature".into());}
    println!("\x1b[?1049l\x1b[?25h\r\nPlanned optimizer updates: ~{}",d.windows.div_ceil(s.batch as u64)*s.epochs as u64);
    println!("Training tokens per epoch: {}",d.tokens);
    println!("Output: {}",s.output);
    println!("Press Enter to start, Ctrl+C to cancel...");let _=io::stdout().flush();
    let mut line=String::new();let _=io::stdin().read_line(&mut line);
    let exe=env::current_exe().map_err(|e|e.to_string())?;
    let mut a=vec!["--cli-internal".into(),"--data-dir".into(),s.data.clone(),
        "--output-dir".into(),s.output.clone(),"--epochs".into(),s.epochs.to_string(),
        "--batch-size".into(),s.batch.to_string(),"--lr".into(),s.lr.to_string(),
        "--warmup-steps".into(),s.warmup.to_string(),"--validation-interval".into(),
        s.val_interval.to_string(),"--validation-batches".into(),s.val_batches.to_string(),
        "--seed".into(),s.seed.to_string()];
    if s.tied{a.push("--tie-weights".into());}
    if s.checkpoint{a.extend(["--gradient-checkpointing".into(),"balanced".into()]);}
    let status=Command::new(exe).args(a).env("OCTOX_OCTONION_FORWARD_KERNEL",&s.kernel)
        .status().map_err(|e|format!("failed to launch trainer: {e}"))?;
    if !status.success(){return Err(format!("trainer exited with {status}"));}
    println!("\nTraining completed. Press Enter to return to OctoX Studio.");let _=io::stdin().read_line(&mut String::new());
    Ok(())
}
fn tui()->Result<(),String>{
    let mut s=fs::read_to_string("target/octox_tui.json").ok()
        .and_then(|raw|serde_json::from_str::<Settings>(&raw).ok()).unwrap_or_default();
    let mut selected=0usize;
    let mut message=String::from("  Ready. Select a setting to configure your training run.");
    let mut raw=RawTerminal::enter()?;
    loop{
        draw(&s,selected,&message);
        match read_key().map_err(|e|e.to_string())?{
            Key::Up=>selected=selected.saturating_sub(1),
            Key::Down=>selected=(selected+1).min(11),
            Key::Enter=>{drop(raw);edit_selected(&mut s,selected);save(&s);raw=RawTerminal::enter()?;message="  Setting updated and saved.".into();},
            Key::Space=>{toggle(&mut s,selected);save(&s);message="  Toggle updated.".into();},
            Key::Left|Key::Right if selected==9=>{s.kernel=match s.kernel.as_str(){"dense_fp16_cublas"=>"dense_fp16","dense_fp16"=>"baseline",_=>"dense_fp16_cublas"}.into();save(&s);},
            Key::Start=>{drop(raw);let result=launch(&s);raw=RawTerminal::enter()?;message=match result{Ok(())=>"  Training process finished.".into(),Err(e)=>format!("  \x1b[31m{e}\x1b[0m")};},
            Key::Quit=>{save(&s);return Ok(())},_=>{}
        }
    }
}
fn main(){
    let mut a=env::args().skip(1);let first=a.next();
    if first.as_deref()==Some("--cli-internal"){
        if let Err(e)=trainer::run_with_args(a.collect()){eprintln!("octox: {e}");std::process::exit(1);}return;
    }
    if first.is_none()||first.as_deref()==Some("--tui"){
        if let Err(e)=tui(){eprintln!("octox TUI: {e}");std::process::exit(1);}return;
    }
    if first.as_deref()==Some("--help")||first.as_deref()==Some("-h"){
        println!("OctoX Model Studio\nRun octox for the interactive terminal interface, or pass existing trainer flags directly.");return;
    }
    let mut args=vec![first.unwrap()];args.extend(a);
    if let Err(e)=trainer::run_with_args(args){eprintln!("octox: {e}");std::process::exit(1);}
}
