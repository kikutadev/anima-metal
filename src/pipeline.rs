use super::*;

fn stage(name: &str, argv: &[&str], negative_context: Option<&Path>) -> Result<Value> {
    let t = Instant::now();
    let mut command = std::process::Command::new(std::env::current_exe()?);
    command
        .arg(name)
        .args(argv)
        .stderr(std::process::Stdio::inherit());
    command.env_remove("ANIMA_NEG_CONTEXT");
    if let Some(path) = negative_context {
        command.env("ANIMA_NEG_CONTEXT", path);
    }
    let result = command.output()?;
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
/// All generation entry points share validation, stage execution and publication.
struct Generation<'a> {
    qwen: &'a str,
    dit: &'a str,
    vae: &'a str,
    qwen_tokenizer: &'a str,
    t5_tokenizer: &'a str,
    prompt: String,
    negative: Option<String>,
    width: usize,
    height: usize,
    steps: usize,
    seeds: Vec<u64>,
    output: &'a Path,
    noise: Option<&'a str>,
    batch: bool,
    keep: bool,
}

fn path_str(path: &Path) -> Result<&str> {
    path.to_str().context("non-UTF8 path")
}

fn require_new(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
        Ok(_) => bail!("output already exists: {}", path.display()),
    }
}

fn publish_report(path: &Path, report: &Value) -> Result<()> {
    use std::io::Write;
    let mut tmp = tempfile::NamedTempFile::new_in(parent_dir(path))?;
    tmp.write_all(&serde_json::to_vec_pretty(report)?)?;
    tmp.persist_noclobber(path)?;
    Ok(())
}

fn parent_dir(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

fn stage_peak(report: &Value) -> Option<u64> {
    report["memory"]["peak_physical_footprint_bytes"].as_u64()
}

impl<'a> Generation<'a> {
    fn parse(args: &'a [String], batch: bool, env: &Environment) -> Result<Self> {
        ensure!(args.len()==11 || (!batch && args.len()==12),
            "usage: generate QWEN DIT VAE QWEN_TOKENIZER T5_TOKENIZER PROMPT WIDTH HEIGHT STEPS SEED OUTPUT [NOISE]; generate-batch uses SEEDS OUTPUT_DIRECTORY");
        let (width, height, steps) = (args[6].parse()?, args[7].parse()?, args[8].parse()?);
        let options = DenoiseOptions::parse(env, width, height, steps, batch, args.len() == 12)?;
        let backend = BackendOptions::parse(env)?;
        options.validate_backend(&backend, width, height)?;
        let seeds = if batch {
            parse_seeds(&args[9])?
        } else {
            vec![args[9].parse()?]
        };
        for input in &args[..6] {
            ensure!(Path::new(input).is_file(), "missing input: {input}");
        }
        let prompt = fs::read_to_string(&args[5])?;
        let negative = match env.var("ANIMA_NEG_PROMPT").ok() {
            Some(path) if backend.guidance > 1. || NagSettings::parse(env)?.active() => {
                let content = fs::read_to_string(&path).context("negative prompt file")?;
                Some(content)
            }
            _ => {
                ensure!(
                    backend.guidance == 1.,
                    "CFG>1 requires --negative-prompt=FILE (may contain empty text)"
                );
                None
            }
        };
        // Validate CFG policy before any stage, with the same predicate as denoise.
        crate::denoise::validate_guidance(&options, &backend, negative.is_some())?;
        if let Some(noise) = args.get(11) {
            crate::denoise::read_external_noise(Path::new(noise), width / 8 * height / 8 * 16)?;
        }
        let output = Path::new(&args[10]);
        let keep = env.var("ANIMA_KEEP_LATENT").as_deref() == Ok("1");
        require_new(output)?;
        if !batch {
            ensure!(
                output.extension().and_then(|s| s.to_str()) == Some("png"),
                "output must end in .png"
            );
            require_new(&output.with_extension("json"))?;
            if keep {
                require_new(&output.with_extension("f32"))?;
            }
        }
        Ok(Self {
            qwen: &args[0],
            dit: &args[1],
            vae: &args[2],
            qwen_tokenizer: &args[3],
            t5_tokenizer: &args[4],
            prompt,
            negative,
            width,
            height,
            steps,
            seeds,
            output,
            noise: args.get(11).map(String::as_str),
            batch,
            keep,
        })
    }
    fn report_path(&self) -> std::path::PathBuf {
        if self.batch {
            self.output.join("report.json")
        } else {
            self.output.with_extension("json")
        }
    }
    fn image_path(&self, seed: u64) -> std::path::PathBuf {
        if self.batch {
            self.output.join(format!("{seed}.png"))
        } else {
            self.output.to_owned()
        }
    }
    fn encode(&self, prompt: &str, output: &Path) -> Result<Value> {
        stage(
            "encode",
            &[
                self.qwen,
                self.dit,
                self.qwen_tokenizer,
                self.t5_tokenizer,
                prompt,
                path_str(output)?,
            ],
            None,
        )
    }
    fn run(&self) -> Result<()> {
        let dir = if self.batch {
            fs::create_dir_all(parent_dir(self.output))?;
            fs::create_dir(self.output)?;
            self.output
        } else {
            let dir = parent_dir(self.output);
            fs::create_dir_all(dir)?;
            dir
        };
        let scratch = tempfile::Builder::new()
            .prefix(".anima-metal-")
            .tempdir_in(dir)?;
        let root = scratch.path();
        let start = Instant::now();
        // Use a frozen snapshot, so the report always records the actual prompt.
        let positive = root.join("positive.txt");
        fs::write(&positive, &self.prompt)?;
        let context = root.join("context.bf16");
        let text = self.encode(path_str(&positive)?, &context)?;
        let negative_context = root.join("negative.bf16");
        let negative_text = if let Some(prompt) = &self.negative {
            let path = root.join("negative.txt");
            fs::write(&path, prompt)?;
            Some(json!({"prompt":prompt,"encode":self.encode(path_str(&path)?,&negative_context)?}))
        } else {
            None
        };
        let width = self.width.to_string();
        let height = self.height.to_string();
        let steps = self.steps.to_string();
        let seeds = self
            .seeds
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let single_latent = root.join("latent.f32");
        let target = if self.batch { root } else { &single_latent };
        let mut args = vec![
            self.dit,
            path_str(&context)?,
            &width,
            &height,
            &steps,
            &seeds,
            path_str(target)?,
        ];
        if let Some(noise) = self.noise {
            args.push(noise);
        }
        let denoise = stage(
            if self.batch {
                "denoise-batch"
            } else {
                "denoise"
            },
            &args,
            negative_text.as_ref().map(|_| negative_context.as_path()),
        )?;
        let latent_for = |seed: u64| {
            if self.batch {
                root.join(format!("{seed}.f32"))
            } else {
                single_latent.clone()
            }
        };
        // Retain all completed latents before attempting any decode.
        if self.keep {
            for &seed in &self.seeds {
                fs::hard_link(
                    latent_for(seed),
                    self.image_path(seed).with_extension("f32"),
                )?;
            }
        }
        let mut peak = stage_peak(&text).max(stage_peak(&denoise)).max(
            negative_text
                .as_ref()
                .and_then(|v| stage_peak(&v["encode"])),
        );
        let mut report = json!({"backend":"rust-metal","width":self.width,"height":self.height,"steps":self.steps,
            "prompt":self.prompt,"latent_retained":self.keep,"text":text,"negative_text":negative_text,"denoise":denoise});
        if self.batch {
            report["mode"] = json!("sequential-resident");
            report["images"] = json!([]);
        } else {
            report["seed"] = json!(self.seeds[0]);
        }
        for &seed in &self.seeds {
            let latent = latent_for(seed);
            let image = root.join(format!("{seed}.png"));
            let vae = match stage(
                "decode",
                &[
                    self.vae,
                    path_str(&latent)?,
                    &width,
                    &height,
                    path_str(&image)?,
                ],
                None,
            ) {
                Ok(v) => v,
                Err(e) => {
                    if self.keep {
                        report["status"] = json!("decode_failed");
                        report["error"] = json!(e.to_string());
                        report["elapsed_seconds"] = json!(start.elapsed().as_secs_f64());
                        if self.batch {
                            report["failed_seed"] = json!(seed);
                        }
                        publish_report(&self.report_path(), &report)?;
                    }
                    return Err(e);
                }
            };
            peak = peak.max(stage_peak(&vae));
            let output = self.image_path(seed);
            fs::hard_link(&image, &output)
                .with_context(|| format!("publish {}", output.display()))?;
            fs::remove_file(&image)?;
            fs::remove_file(latent)?;
            if self.batch {
                report["images"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"seed":seed,"file":format!("{seed}.png"),"vae":vae}));
            } else {
                report["vae"] = vae;
            }
        }
        report["total_seconds"] = json!(start.elapsed().as_secs_f64());
        report["peak_stage_physical_footprint_bytes"] = json!(peak);
        publish_report(&self.report_path(), &report)?;
        println!("{report}");
        Ok(())
    }
}

pub(crate) fn generate(args: &[String]) -> Result<()> {
    Generation::parse(args, false, &Environment::capture())?.run()
}
pub(crate) fn generate_batch(args: &[String]) -> Result<()> {
    Generation::parse(args, true, &Environment::capture())?.run()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn publication_never_clobbers() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("report.json");
        publish_report(&path, &json!({"original":true}))?;
        assert!(publish_report(&path, &json!({"replacement":true})).is_err());
        assert_eq!(
            serde_json::from_slice::<Value>(&fs::read(&path)?)?,
            json!({"original":true})
        );
        #[cfg(unix)]
        {
            let link = dir.path().join("dangling");
            std::os::unix::fs::symlink(dir.path().join("absent"), &link)?;
            assert!(require_new(&link).is_err());
        }
        Ok(())
    }
}
