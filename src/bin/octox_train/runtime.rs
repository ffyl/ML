fn gradient_norm<M: Module>(
    model: &M,
    gradients: &Gradients,
    allowed_missing_parameter_ids: &HashSet<u64>,
) -> AppResult<f32> {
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
    if visitor.squared_norm.is_none() {
        return Err("no trainable parameters received gradients".into());
    }
    let squared_norm = visitor
        .squared_norm
        .ok_or("model has no floating-point parameters")?;
    Ok(read_float_scalar(squared_norm.sqrt())?)
}

fn command_output(arguments: &[&str]) -> Result<String, String> {
    let output = Command::new("nvidia-smi")
        .args(arguments)
        .output()
        .map_err(|error| format!("nvidia-smi unavailable: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "nvidia-smi {} failed: {}",
            arguments.join(" "),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    String::from_utf8(output.stdout)
        .map_err(|error| format!("nvidia-smi returned non-UTF-8 output: {error}"))
}

fn optional_command_output(program: &str, arguments: &[&str]) -> Option<String> {
    let output = Command::new(program).args(arguments).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let output = String::from_utf8(output.stdout).ok()?;
    let output = output.trim().to_owned();
    (!output.is_empty()).then_some(output)
}

fn runtime_versions() -> RuntimeVersions {
    let cuda = optional_command_output(
        "nvidia-smi",
        &["--query-gpu=name,driver_version", "--format=csv,noheader"],
    )
    .and_then(|line| {
        let mut fields = line.split(',').map(str::trim);
        Some((fields.next()?.to_owned(), fields.next()?.to_owned()))
    });
    let cuda_toolkit = optional_command_output("nvcc", &["--version"]).and_then(|output| {
        let release = output.split("release ").nth(1)?.split(',').next()?;
        Some(release.to_owned())
    });
    RuntimeVersions {
        git_commit: optional_command_output("git", &["rev-parse", "HEAD"]),
        rustc: optional_command_output("rustc", &["--version"]),
        cuda_toolkit,
        cuda_driver: cuda.as_ref().map(|(_, driver)| driver.clone()),
        cuda_device: cuda.map(|(device, _)| device),
        cudarc_override: std::env::var("CUDARC_CUDA_VERSION").ok(),
    }
}

fn utc_timestamp() -> AppResult<String> {
    let output = Command::new("date")
        .args(["--utc", "+%Y-%m-%dT%H:%M:%SZ"])
        .output()?;
    if !output.status.success() {
        return Err(format!(
            "date failed while recording the run start timestamp: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )
        .into());
    }
    Ok(String::from_utf8(output.stdout)?.trim().to_owned())
}

fn memory_snapshot() -> MemorySnapshot {
    let mut snapshot = MemorySnapshot::default();
    match command_output(&[
        "--query-compute-apps=pid,used_memory",
        "--format=csv,noheader,nounits",
    ]) {
        Ok(output) => {
            for line in output.lines() {
                let mut fields = line.split(',').map(str::trim);
                let Some(pid) = fields.next().and_then(|value| value.parse::<u32>().ok()) else {
                    continue;
                };
                if pid == std::process::id() {
                    snapshot.process_memory_mib =
                        fields.next().and_then(|value| value.parse::<u64>().ok());
                    break;
                }
            }
            if snapshot.process_memory_mib.is_none() && snapshot.error.is_none() {
                snapshot.error = Some(format!(
                    "nvidia-smi did not report process {}",
                    std::process::id()
                ));
            }
        }
        Err(error) => snapshot.error = Some(error),
    }

    match command_output(&[
        "--query-gpu=memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ]) {
        Ok(output) => {
            if let Some(line) = output.lines().next() {
                let mut fields = line.split(',').map(str::trim);
                snapshot.device_used_mib = fields.next().and_then(|value| value.parse().ok());
                snapshot.device_free_mib = fields.next().and_then(|value| value.parse().ok());
            }
        }
        Err(error) => {
            snapshot.error = Some(match snapshot.error.take() {
                Some(previous) => format!("{previous}; {error}"),
                None => error,
            })
        }
    }
    snapshot
}

