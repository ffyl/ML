fn dataset_identity(
    data_dir: &Path,
    manifest: &octox::data::wiki::DatasetManifest,
) -> AppResult<DatasetIdentity> {
    let manifest_sha256 = fs::read_to_string(data_dir.join("manifest.sha256"))?
        .trim()
        .to_owned();
    if manifest_sha256.len() != 64 || !manifest_sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return Err("dataset manifest.sha256 is not a valid SHA-256 digest".into());
    }
    Ok(DatasetIdentity {
        source_sha256: manifest.source_sha256.clone(),
        train_artifact_sha256: manifest.train.artifact_sha256.clone(),
        validation_artifact_sha256: manifest.validation.artifact_sha256.clone(),
        manifest_sha256,
        tokenizer_sha256: manifest.tokenizer_sha256.clone(),
    })
}

fn create_output_dir(path: &Path) -> AppResult<PathBuf> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let name = path
        .file_name()
        .ok_or("output directory must have a final path component")?
        .to_string_lossy();
    fs::create_dir_all(parent)?;
    for suffix in 0_u64.. {
        let candidate = if suffix == 0 {
            path.to_path_buf()
        } else {
            parent.join(format!("{name}_{suffix:03}"))
        };
        match fs::create_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error.into()),
        }
    }
    unreachable!("the u64 suffix range is finite")
}

fn write_run_config(path: &Path, config: &RunConfig) -> AppResult<()> {
    let file = OpenOptions::new().write(true).create_new(true).open(path)?;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut writer, config)?;
    writer.flush()?;
    Ok(())
}

fn default_octonion_forward_kernel() -> String {
    // Prefer the same-stream cuBLAS GEMM path when it is compiled in.
    if cfg!(feature = "cublas-gemm") {
        "dense_fp16_cublas".to_owned()
    } else {
        "dense_fp16".to_owned()
    }
}

fn default_octonion_dw_kernel() -> String {
    // dW uses the dedicated dense FP16 contraction kernel, not cuBLAS forward GEMM.
    "dense_fp16".to_owned()
}

