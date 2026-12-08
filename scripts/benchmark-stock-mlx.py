#!/usr/bin/env python3
"""Compare unmodified MFlux CLI and Anima Metal, including model load and PNG save.
Run on an idle Apple Silicon Mac. Provide a local Anima upstream snapshot containing
Turbo v1.1, Qwen and VAE. MFlux resolves its own tokenizers normally.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def measure(command, output, name):
    with (output / f"{name}.stdout").open("w") as stdout, (output / f"{name}.stderr").open("w") as stderr:
        started = time.monotonic()
        proc = subprocess.run(["/usr/bin/time", "-l", *map(str, command)], stdout=stdout, stderr=stderr,
                              env={k:v for k,v in os.environ.items() if not k.startswith("ANIMA_")})
    log = (output / f"{name}.stderr").read_text(errors="replace")
    data = {"exit_code":proc.returncode,"elapsed_seconds":time.monotonic()-started}
    for key, pattern in (("wall_seconds",r"([\d.]+) real"),
                         ("maximum_rss_bytes",r"(\d+)\s+maximum resident set size"),
                         ("time_peak_footprint_bytes",r"(\d+)\s+peak memory footprint")):
        match = re.search(pattern, log)
        if match:
            data[key] = float(match[1]) if key=="wall_seconds" else int(match[1])
    return data

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("exe","snapshot","qwen_tokenizer","t5_tokenizer","prompt","output"):
        p.add_argument(arg,type=Path)
    p.add_argument("--mflux",default="mflux-generate-anima")
    p.add_argument("--width",type=int,default=1024)
    p.add_argument("--height",type=int,default=1280)
    p.add_argument("--steps",type=int,default=8)
    p.add_argument("--seed",type=int,default=42117)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--mlx-first",action="store_true")
    p.add_argument("--mlx-quantize",type=int,choices=(4,5,6,8))
    p.add_argument("--rust-mlp-bits",type=int,choices=(4,8,16),default=16)
    a=p.parse_args()
    if min(a.width,a.height,a.steps,a.repeats)<1 or a.width%16 or a.height%16:
        p.error("positive sizes divisible by 16; positive steps and repeats")
    # Quantized comparisons are practical configurations, not bit-equivalent:
    # MFlux quantizes eligible transformer layers; native quantizes MLP only.
    root=a.snapshot.resolve()/"split_files"
    dit=root/"diffusion_models/anima-turbo-v1.1.safetensors"
    qwen=root/"text_encoders/qwen_3_06b_base.safetensors"
    vae=root/"vae/qwen_image_vae.safetensors"
    for f in (a.exe,dit,qwen,vae,a.qwen_tokenizer,a.t5_tokenizer,a.prompt):
        if not f.is_file():
            p.error(f"missing {f}")
    prompt=a.prompt.read_text().strip()
    if not prompt:
        p.error("empty prompt")
    a.output.mkdir()
    result={"device":subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
            "system_memory_bytes":int(subprocess.check_output(["sysctl","-n","hw.memsize"])),
            "checkpoint":dit.name,"checkpoint_sha256":sha(dit),"prompt_sha256":sha(a.prompt),
            "effective_prompt_sha256":hashlib.sha256(prompt.encode()).hexdigest(),
            "native_binary_sha256":sha(a.exe),"text_encoder_sha256":sha(qwen),"vae_sha256":sha(vae),
            "native_preset":"exact","width":a.width,"height":a.height,
            "steps":a.steps,"seed":a.seed,"guidance":1,"mlx_quantize":a.mlx_quantize,
            "rust_mlp_bits":a.rust_mlp_bits,"rng":"different random streams",
            "memory_metric":"MFlux process peak physical footprint from time -l; native largest sequential stage from pipeline JSON; not system peak",
            "runs":[]}
    def save():
        (a.output/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    for i in range(a.repeats):
        order=("mlx","rust") if (i%2==0)==a.mlx_first else ("rust","mlx")
        for name in order:
            label=f"{name}-{i}"
            image=a.output/f"{label}.png"
            if name=="mlx":
                command=[a.mflux,"--model",a.snapshot,"--base-model","anima-turbo","--prompt-file",a.prompt,
                         "--seed",a.seed,"--width",a.width,"--height",a.height,"--steps",a.steps,"--guidance",1,
                         "--output",image,"--make-conf"]
                if a.mlx_quantize is not None:
                    command.extend(["--quantize",a.mlx_quantize])
            else:
                command=[a.exe,"generate",qwen,dit,vae,a.qwen_tokenizer,a.t5_tokenizer,a.prompt,
                         a.width,a.height,a.steps,a.seed,image]
                command.extend(["--preset=exact", f"--mlp-bits={a.rust_mlp_bits}"])
                if max(a.width,a.height)>=2048:
                    command.extend(["--block-chunk=1","--mlp-rows=4096"])
            print(f"{label}: {a.width}x{a.height}",flush=True)
            run=measure(command,a.output,label)
            run.update(backend=name,repeat=i)
            if run["exit_code"]==0 and image.is_file():
                run["image_sha256"]=sha(image)
                if name=="rust":
                    d=json.loads(image.with_suffix(".json").read_text())
                    run["peak_physical_footprint_bytes"]=d["peak_stage_physical_footprint_bytes"]
                    run["pipeline_seconds"]=d["total_seconds"]
                    denoise=d["denoise"]
                    run["denoise_seconds"]=denoise["denoise_seconds"]
                    run["setup_seconds"]=denoise["setup_seconds"]
                    keys=("mlp_bits","block_chunk","mlp_rows","fused_gelu","fused_residual","direct_attention",
                          "direct_v","large_mlp_tiles","reuse_encoder","self_attention_pv","sampler",
                          "context_tokens","self_attention_simdgroups")
                    run["effective_settings"]={key:denoise[key] for key in keys}
                    run["execution_metrics"]=denoise["execution_metrics"]
                    if (denoise["mlp_bits"]!=a.rust_mlp_bits or
                        not all(denoise[key] for key in ("fused_gelu","fused_residual","direct_attention",
                                                        "direct_v","large_mlp_tiles","reuse_encoder")) or
                        denoise["self_attention_pv"]!="fp32"):
                        raise RuntimeError(f"unexpected native settings: {run['effective_settings']}")
                else:
                    d=json.loads(image.with_suffix(".metadata.json").read_text())
                    run["peak_physical_footprint_bytes"]=run["time_peak_footprint_bytes"]
                    run["mflux_version"]=d.get("mflux_version")
                    run["precision"]=d.get("precision")
                    run["reported_quantize"]=d.get("quantize")
                    run["generation_seconds"]=d.get("generation_time_seconds")
                    if d.get("quantize")!=a.mlx_quantize:
                        raise RuntimeError(f"unexpected MLX quantization: {d.get('quantize')}")
                if d.get("prompt", "").strip()!=prompt or any(d.get(k)!=getattr(a,k) for k in ("width","height","steps","seed")):
                    raise RuntimeError(f"unexpected prompt or generation dimensions: {label}")
                if name=="mlx" and d.get("guidance")!=1:
                    raise RuntimeError(f"unexpected MLX guidance: {d.get('guidance')}")
            result["runs"].append(run)
            save()
            print(json.dumps(run),flush=True)
    if any(r["exit_code"]!=0 or "image_sha256" not in r for r in result["runs"]):
        raise SystemExit(1)
if __name__=="__main__":
    main()
