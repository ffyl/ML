#[path = "octox_train.rs"]
mod trainer;

use std::{env, fs, io::{self, Write}, path::Path, process::Command};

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
fn clear(){print!("\x1b[2J\x1b[H");let _=io::stdout().flush();}
fn pause(){println!();print!("Press Enter...");let _=io::stdout().flush();let mut s=String::new();let _=io::stdin().read_line(&mut s);}
fn edit<T:std::str::FromStr+std::fmt::Display>(label:&str,old:T)->T{
    print!("{label} [{old}]: ");let _=io::stdout().flush();let mut s=String::new();
    if io::stdin().read_line(&mut s).is_err()||s.trim().is_empty(){return old;}
    s.trim().parse().unwrap_or_else(|_|{println!("Invalid value; keeping previous.");old})
}
fn edit_text(label:&str,old:&str)->String{
    print!("{label} [{old}]: ");let _=io::stdout().flush();let mut s=String::new();
    if io::stdin().read_line(&mut s).is_err()||s.trim().is_empty(){old.into()}else{s.trim().into()}
}
fn render(s:&Settings){
    clear();
    println!("\x1b[1;36m╔══════════════════════════════════════════════════════════════╗");
    println!("║                         O C T O X                            ║");
    println!("║              Unified model training console                 ║");
    println!("╚══════════════════════════════════════════════════════════════╝\x1b[0m\n");
    match data_info(&s.data){
        Ok(d)=>{
            let steps=d.windows.div_ceil(s.batch as u64);
            let tokens=d.tokens.saturating_mul(s.epochs as u64);
            println!("\x1b[1;32m DATASET READY \x1b[0m  {}",s.data);
            println!("  Train tokens: {:>12}   Validation tokens: {:>12}",d.tokens,d.validation);
            println!("  Documents:    {:>12}   Vocabulary:         {:>12}",d.docs,d.vocab);
            println!("  Train windows:{:>12}   Sequence length:    {:>12}",d.windows,d.seq);
            println!("\n\x1b[1;33m TRAINING PLAN \x1b[0m");
            println!("  Epochs: {}   Updates/epoch: ~{}   Total tokens: {}",s.epochs,steps,tokens);
            if let Some(rate)=last_speed(){println!("  Last observed throughput: {:.0} targets/s   Rough ETA: {:.1} min",rate,tokens as f64/rate/60.0);}
            else{println!("  ETA: not calibrated yet (will be estimated after first run)");}
        },
        Err(e)=>println!("\x1b[1;31m DATASET NOT READY \x1b[0m  {e}\n  Select a directory containing manifest.json."),
    }
    println!("\n\x1b[1;33m CONFIGURATION \x1b[0m");
    println!(" [1] Dataset directory       {}",s.data);
    println!(" [2] Output directory        {}",s.output);
    println!(" [3] Batch size              {}",s.batch);
    println!(" [4] Epochs                  {}",s.epochs);
    println!(" [5] Learning rate           {}",s.lr);
    println!(" [6] Warmup steps            {}",s.warmup);
    println!(" [7] Validation interval     {}",s.val_interval);
    println!(" [8] Validation batches      {} (0 = full split)",s.val_batches);
    println!(" [9] Random seed             {}",s.seed);
    println!(" [T] Tied embeddings         {}",if s.tied{"ON"}else{"OFF"});
    println!(" [C] Activation checkpoint  {}",if s.checkpoint{"BALANCED"}else{"OFF"});
    println!(" [K] Forward kernel          {}",s.kernel);
    println!("\n\x1b[1;32m [S] START TRAINING \x1b[0m      [Q] Quit\n");
    print!("Select: ");let _=io::stdout().flush();
}
fn launch(s:&Settings)->Result<(),String>{
    let d=data_info(&s.data)?;
    if !(1..=64).contains(&s.batch){return Err("batch size must be 1..=64".into());}
    if !(1..=100).contains(&s.epochs){return Err("epochs must be 1..=100".into());}
    if !s.lr.is_finite()||s.lr<=0.0{return Err("learning rate must be positive".into());}
    if s.kernel=="dense_fp16_cublas"&&!cfg!(feature="cublas-gemm"){return Err("binary lacks cublas-gemm feature".into());}
    println!("Planned optimizer updates: ~{}",d.windows.div_ceil(s.batch as u64)*s.epochs as u64);
    println!("Training tokens per epoch: {}",d.tokens);
    println!("Output: {}",s.output);pause();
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
    Ok(())
}
fn tui()->Result<(),String>{
    let mut s=fs::read_to_string("target/octox_tui.json").ok()
        .and_then(|raw|serde_json::from_str::<Settings>(&raw).ok()).unwrap_or_default();
    loop{
        render(&s);let mut c=String::new();
        io::stdin().read_line(&mut c).map_err(|e|e.to_string())?;
        match c.trim().to_ascii_lowercase().as_str(){
            "1"=>s.data=edit_text("Dataset directory",&s.data),
            "2"=>s.output=edit_text("Output directory",&s.output),
            "3"=>s.batch=edit("Batch size",s.batch),
            "4"=>s.epochs=edit("Epochs",s.epochs),
            "5"=>s.lr=edit("Learning rate",s.lr),
            "6"=>s.warmup=edit("Warmup steps",s.warmup),
            "7"=>s.val_interval=edit("Validation interval",s.val_interval),
            "8"=>s.val_batches=edit("Validation batches (0=full)",s.val_batches),
            "9"=>s.seed=edit("Random seed",s.seed),
            "t"=>s.tied=!s.tied,"c"=>s.checkpoint=!s.checkpoint,
            "k"=>{println!("1) dense_fp16_cublas  2) dense_fp16  3) baseline");let mut x=String::new();let _=io::stdin().read_line(&mut x);s.kernel=match x.trim(){"1"=>"dense_fp16_cublas","2"=>"dense_fp16","3"=>"baseline",_=>s.kernel.as_str()}.into();},
            "s"=>{clear();match launch(&s){Ok(())=>println!("\nTraining completed."),Err(e)=>println!("\n\x1b[1;31mTraining error: {e}\x1b[0m")};pause();},
            "q"=>return Ok(()),_=>{}
        }
        let _=fs::create_dir_all("target");
        if let Ok(saved)=serde_json::to_vec_pretty(&s){let _=fs::write("target/octox_tui.json",saved);}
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
        println!("OctoX unified trainer\nRun octox for the interactive menu, or pass existing octox_train flags directly.");return;
    }
    let mut args=vec![first.unwrap()];args.extend(a);
    if let Err(e)=trainer::run_with_args(args){eprintln!("octox: {e}");std::process::exit(1);}
}
