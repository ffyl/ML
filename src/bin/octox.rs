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
fn draw(s:&Settings,selected:usize,message:&str){
    clear();
    println!("\x1b[38;5;141m  ██████╗  ██████╗████████╗ ██████╗ ██╗  ██╗\x1b[0m");
    println!("\x1b[38;5;141m  ██╔═══██╗██╔════╝╚══██╔══╝██╔═══██╗╚██╗██╔╝\x1b[0m");
    println!("\x1b[38;5;141m  ██║   ██║██║        ██║   ██║   ██║ ╚███╔╝ \x1b[0m");
    println!("\x1b[38;5;141m  ██║   ██║██║        ██║   ██║   ██║ ██╔██╗ \x1b[0m");
    println!("\x1b[38;5;141m  ╚██████╔╝╚██████╗   ██║   ╚██████╔╝██╔╝ ██╗\x1b[0m");
    println!("\x1b[38;5;141m   ╚═════╝  ╚═════╝   ╚═╝    ╚═════╝ ╚═╝  ╚═╝\x1b[0m");
    println!("  \x1b[90mOCTOX MODEL STUDIO\x1b[0m                                      \x1b[90mv0.1 TUI\x1b[0m");
    println!("  ┌─ PROJECT ──────────────────────────────────────────────────────────────┐");
    println!("  │  Training workspace     \x1b[1mOctoX\x1b[0m                                        │");
    println!("  │  Dataset                {:<48}│",truncate(&s.data,48));
    println!("  │  Output                 {:<48}│",truncate(&s.output,48));
    println!("  └────────────────────────────────────────────────────────────────────────┘");
    println!("  ┌─ DATASET OVERVIEW ───────────────────┐ ┌─ TRAINING ESTIMATE ────────────┐");
    match data_info(&s.data){
        Ok(d)=>{
            println!("  │ Train tokens  {:>16} │ │ Epochs             {:>12} │",fmt(d.tokens),s.epochs);
            println!("  │ Validation    {:>16} │ │ Batch size         {:>12} │",fmt(d.validation),s.batch);
            println!("  │ Documents     {:>16} │ │ Updates (approx.)  {:>12} │",fmt(d.docs),fmt(d.windows.div_ceil(s.batch as u64)*s.epochs as u64));
            println!("  │ Vocabulary    {:>16} │ │ Tokens total       {:>12} │",fmt(d.vocab),fmt(d.tokens.saturating_mul(s.epochs as u64)));
            println!("  │ Windows       {:>16} │ │ Seq. length        {:>12} │",fmt(d.windows),d.seq);
            if let Some(rate)=last_speed(){println!("  │ \x1b[32mDataset ready\x1b[0m                   │ │ ETA               {:>10.1}m │",d.tokens as f64*s.epochs as f64/rate/60.0);}
            else{println!("  │ \x1b[32mDataset ready\x1b[0m                   │ │ ETA          not calibrated │");}
        },
        Err(e)=>{
            println!("  │ \x1b[31mDataset not ready\x1b[0m               │ │ Estimate unavailable          │");
            println!("  │ {:<34} │ │ Check manifest.json           │",truncate(&e,34));
            println!("  │                                      │ │                                │");
            println!("  │                                      │ │                                │");
            println!("  │                                      │ │                                │");
            println!("  │                                      │ │                                │");
        }
    }
    println!("  └──────────────────────────────────────┘ └────────────────────────────────┘");
    println!("  ┌─ TRAINING CONFIGURATION ────────────────────────────────────────────────┐");
    let rows=[
        ("Dataset directory",s.data.clone()),
        ("Output directory",s.output.clone()),
        ("Batch size",s.batch.to_string()),
        ("Epochs",s.epochs.to_string()),
        ("Learning rate",s.lr.to_string()),
        ("Warmup steps",s.warmup.to_string()),
        ("Validation interval",s.val_interval.to_string()),
        ("Validation batches",format!("{}{}",s.val_batches,if s.val_batches==0{" (full split)"}else{""})),
        ("Random seed",s.seed.to_string()),
        ("Forward kernel",s.kernel.clone()),
        ("Tied embeddings",(if s.tied{"ON"}else{"OFF"}).into()),
        ("Activation checkpointing",(if s.checkpoint{"BALANCED"}else{"OFF"}).into()),
    ];
    for (i,(name,value)) in rows.iter().enumerate(){
        let marker=if i==selected{"\x1b[7m >"}else{"  "};
        let end=if i==selected{"\x1b[0m"}else{""};
        println!("  │{marker} {:<27} {:<43}│{end}",name,truncate(value,43));
    }
    println!("  └────────────────────────────────────────────────────────────────────────┘");
    println!("  {message}");
    println!("  \x1b[90m↑/↓ Navigate   Enter Edit   Space Toggle   ←/→ Kernel   S Start   Q Quit\x1b[0m");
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
