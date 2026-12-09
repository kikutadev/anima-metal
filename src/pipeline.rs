use super::*;

pub(crate) fn stage(name: &str, argv: &[&str]) -> Result<Value> {
    let t = Instant::now();
    let result = std::process::Command::new(std::env::current_exe()?)
        .arg(name)
        .args(argv)
        .stderr(std::process::Stdio::inherit())
        .output()?;
    ensure!(result.status.success(), "{name} failed: {}", result.status);
    let mut v: Value = serde_json::from_slice(&result.stdout).context("invalid stage report")?;
    v["wall_seconds"] = json!(t.elapsed().as_secs_f64());
    eprintln!("{name}: {:.3}s", t.elapsed().as_secs_f64());
    Ok(v)
}
pub(crate) fn parse_seeds(s: &str) -> Result<Vec<u64>> {
    let seeds = s
        .split(',')
        .map(str::parse::<u64>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    ensure!(
        !seeds.is_empty() && seeds.len() <= 32,
        "batch must contain 1–32 seeds"
    );
    let unique: std::collections::HashSet<_> = seeds.iter().collect();
    ensure!(unique.len() == seeds.len(), "duplicate seed");
    Ok(seeds)
}
pub(crate) fn valid_image_extent(width: usize, height: usize) -> bool {
    width <= 4096 && height <= 4096
}
pub(crate) fn validate_generate_inputs(args: &[String]) -> Result<(usize, usize, usize)> {
    let width: usize = args[6].parse()?;
    let height: usize = args[7].parse()?;
    let steps: usize = args[8].parse()?;
    config::validate_dimensions(width, height, steps)?;
    for input in &args[..6] {
        ensure!(Path::new(input).is_file(), "missing input: {input}");
    }
    Ok((width, height, steps))
}
pub(crate) fn encode_negative(args: &[String], scratch: &Path) -> Result<Option<Value>> {
    let cfg = backend_config::guidance(&Environment::capture())?;
    let Some(path) = std::env::var_os("ANIMA_NEG_PROMPT") else {
        ensure!(
            cfg == 1.,
            "CFG>1 requires --negative-prompt=FILE (may contain empty text)"
        );
        return Ok(None);
    };
    let settings = NagSettings::from_env()?;
    if cfg == 1. && !settings.active() {
        return Ok(None);
    }
    let path = Path::new(&path);
    ensure!(path.is_file(), "negative prompt file missing");
    let dst = scratch.join("negative.bf16");
    let dst = dst.to_str().context("negative context path")?;
    let r = stage(
        "encode",
        &[
            &args[0],
            &args[1],
            &args[3],
            &args[4],
            path.to_str().context("negative prompt path")?,
            dst,
        ],
    )?;
    std::env::set_var("ANIMA_NEG_CONTEXT", dst);
    Ok(Some(json!({"prompt":fs::read_to_string(path)?,"encode":r})))
}
pub(crate) fn generate(args: &[String]) -> Result<()> {
    ensure!(args.len()==11 || args.len()==12, "usage: anima-metal generate QWEN DIT VAE QWEN_TOKENIZER_JSON T5_TOKENIZER_JSON PROMPT_FILE WIDTH HEIGHT STEPS SEED OUTPUT_PNG [NOISE_F32]");
    let (width, height, steps) = validate_generate_inputs(args)?;
    DenoiseOptions::from_env(width, height, steps, false, args.len() == 12)?;
    let _: u64 = args[9].parse()?;
    let output = Path::new(&args[10]);
    ensure!(
        output.extension().and_then(|s| s.to_str()) == Some("png"),
        "output must end in .png"
    );
    ensure!(!output.exists(), "output already exists");
    let sidecar = output.with_extension("json");
    let retained = if std::env::var("ANIMA_KEEP_LATENT").as_deref() == Ok("1") {
        let path = output.with_extension("f32");
        ensure!(!path.exists(), "retained latent already exists");
        Some(path)
    } else {
        None
    };
    ensure!(
        sidecar != output && !sidecar.exists(),
        "report already exists or conflicts with output"
    );
    let dir = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(dir)?;
    let scratch = tempfile::Builder::new()
        .prefix(".anima-metal-")
        .tempdir_in(dir)?;
    let context = scratch.path().join("context.bf16");
    let latent = scratch.path().join("latent.f32");
    let image = scratch.path().join("result.png");
    let context = context.to_str().context("non-UTF8 path")?;
    let latent = latent.to_str().context("non-UTF8 path")?;
    let image = image.to_str().context("non-UTF8 path")?;
    let start = Instant::now();
    let text = stage(
        "encode",
        &[&args[0], &args[1], &args[3], &args[4], &args[5], context],
    )?;
    let negative_text = encode_negative(args, scratch.path())?;
    let mut d = vec![
        args[1].as_str(),
        context,
        &args[6],
        &args[7],
        &args[8],
        &args[9],
        latent,
    ];
    if args.len() == 12 {
        d.push(&args[11]);
    }
    let denoise = stage("denoise", &d)?;
    if let Some(path) = &retained {
        // Same output filesystem: a hard link neither duplicates the latent
        // nor overwrites an existing file; survives VAE failure and tempdir cleanup.
        fs::hard_link(latent, path)
            .with_context(|| format!("retain latent: {}", path.display()))?;
        eprintln!("latent retained: {}", path.display());
    }
    let vae = match stage("decode", &[&args[2], latent, &args[6], &args[7], image]) {
        Ok(v) => v,
        Err(e) => {
            if retained.is_some() {
                let report = json!({"backend":"rust-metal","status":"decode_failed","error":e.to_string(),"width":args[6].parse::<u32>()?,"height":args[7].parse::<u32>()?,"steps":args[8].parse::<u32>()?,"seed":args[9].parse::<u64>()?,"prompt":fs::read_to_string(&args[5])?,"elapsed_seconds":start.elapsed().as_secs_f64(),"latent_retained":true,"text":text,"negative_text":negative_text,"denoise":denoise});
                use std::io::Write;
                let mut f = fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&sidecar)?;
                f.write_all(&serde_json::to_vec_pretty(&report)?)?;
            }
            return Err(e);
        }
    };
    let peak = [
        &text,
        &denoise,
        &vae,
        negative_text
            .as_ref()
            .map(|x| &x["encode"])
            .unwrap_or(&Value::Null),
    ]
    .iter()
    .filter_map(|v| v["memory"]["peak_physical_footprint_bytes"].as_u64())
    .max();
    let report = json!({"backend":"rust-metal","width":args[6].parse::<u32>()?,"height":args[7].parse::<u32>()?,"steps":args[8].parse::<u32>()?,"seed":args[9].parse::<u64>()?,"prompt":fs::read_to_string(&args[5])?,"total_seconds":start.elapsed().as_secs_f64(),"latent_retained":retained.is_some(),"peak_stage_physical_footprint_bytes":peak,"text":text,"negative_text":negative_text,"denoise":denoise,"vae":vae});
    fs::rename(image, output)?;
    fs::write(sidecar, serde_json::to_vec_pretty(&report)?)?;
    println!("{}", report);
    Ok(())
}
pub(crate) fn generate_batch(args: &[String]) -> Result<()> {
    ensure!(args.len()==11,"usage: anima-metal generate-batch QWEN DIT VAE QWEN_TOKENIZER T5_TOKENIZER PROMPT WIDTH HEIGHT STEPS SEEDS OUTPUT_DIRECTORY");
    let (width, height, steps) = validate_generate_inputs(args)?;
    DenoiseOptions::from_env(width, height, steps, true, false)?;
    let seeds = parse_seeds(&args[9])?;
    let dir = Path::new(&args[10]);
    ensure!(!dir.exists(), "batch output directory already exists");
    fs::create_dir_all(dir)?;
    let scratch = tempfile::Builder::new()
        .prefix(".anima-metal-")
        .tempdir_in(dir)?;
    let context = scratch.path().join("context.bf16");
    let context = context.to_str().context("non-UTF8 path")?;
    let root = scratch.path().to_str().context("non-UTF8 path")?;
    let start = Instant::now();
    let text = stage(
        "encode",
        &[&args[0], &args[1], &args[3], &args[4], &args[5], context],
    )?;
    let negative_text = encode_negative(args, scratch.path())?;
    let denoise = stage(
        "denoise-batch",
        &[
            &args[1], context, &args[6], &args[7], &args[8], &args[9], root,
        ],
    )?;
    let keep = std::env::var("ANIMA_KEEP_LATENT").as_deref() == Ok("1");
    if keep {
        // New output directory: retain every completed latent before any decode.
        for seed in &seeds {
            fs::hard_link(
                scratch.path().join(format!("{seed}.f32")),
                dir.join(format!("{seed}.f32")),
            )?;
        }
    }
    let mut images = Vec::new();
    let mut peak = [
        &text,
        &denoise,
        negative_text
            .as_ref()
            .map(|x| &x["encode"])
            .unwrap_or(&Value::Null),
    ]
    .iter()
    .filter_map(|v| v["memory"]["peak_physical_footprint_bytes"].as_u64())
    .max();
    for seed in seeds {
        let latent = scratch.path().join(format!("{seed}.f32"));
        let image = scratch.path().join(format!("{seed}.png"));
        let result = stage(
            "decode",
            &[
                &args[2],
                latent.to_str().context("latent path")?,
                &args[6],
                &args[7],
                image.to_str().context("image path")?,
            ],
        );
        let vae = match result {
            Ok(v) => v,
            Err(e) => {
                if keep {
                    let report = json!({"backend":"rust-metal","mode":"sequential-resident","status":"decode_failed","failed_seed":seed,"width":width,"height":height,"steps":steps,"prompt":fs::read_to_string(&args[5])?,"elapsed_seconds":start.elapsed().as_secs_f64(),"latent_retained":true,"error":e.to_string(),"text":text,"negative_text":negative_text,"denoise":denoise,"images":images});
                    fs::write(dir.join("report.json"), serde_json::to_vec_pretty(&report)?)?;
                }
                return Err(e);
            }
        };
        peak = peak.max(vae["memory"]["peak_physical_footprint_bytes"].as_u64());
        let name = format!("{seed}.png");
        fs::rename(image, dir.join(&name))?;
        fs::remove_file(latent)?;
        images.push(json!({"seed":seed,"file":name,"vae":vae}));
    }
    let report = json!({"backend":"rust-metal","mode":"sequential-resident","latent_retained":keep,"width":width,"height":height,"steps":steps,"prompt":fs::read_to_string(&args[5])?,"total_seconds":start.elapsed().as_secs_f64(),"peak_stage_physical_footprint_bytes":peak,"text":text,"negative_text":negative_text,"denoise":denoise,"images":images});
    fs::write(dir.join("report.json"), serde_json::to_vec_pretty(&report)?)?;
    println!("{report}");
    Ok(())
}
// Actual first-block weights; same input, output layout and normalization
// for all four kernels. Rotate order to reduce load drift.
