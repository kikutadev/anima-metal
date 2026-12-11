"""Native Anima process lifecycle, command construction and image transport."""
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent.parent

def binary():
    path = Path(os.environ.get("ANIMA_METAL_BIN", ROOT / "target/release/anima-metal")).expanduser().resolve()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise RuntimeError(f"Missing or non-executable Anima Metal binary: {path}")
    return path

def file_signature(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

def engine():
    paths = [Path(os.environ.get("ANIMA_METAL_QWEN_TOKENIZER", ROOT / "assets/qwen-tokenizer.json")),
             Path(os.environ.get("ANIMA_METAL_T5_TOKENIZER", ROOT / "assets/t5-tokenizer.json"))]
    paths = [p.expanduser().resolve() for p in paths]
    for p in paths:
        if not p.is_file():
            raise RuntimeError(f"Missing Anima Metal asset: {p}; see installation instructions.")
    return [binary(), *paths]

def validate(width, height, steps, seed, cfg, sampler, count, loras):
    if not (16 <= width <= 4096 and 16 <= height <= 4096 and width % 16 == height % 16 == 0):
        raise ValueError("Anima dimensions must be multiples of 16, up to 4096.")
    if not 1 <= steps <= 100 or not 1 <= count <= 32 or not 0 <= seed <= 2**64-count:
        raise ValueError("Invalid steps, batch count or seed range.")
    if not math.isfinite(cfg) or not 1 <= cfg <= 30 or sampler not in ("euler", "er_sde"):
        raise ValueError("Invalid CFG or sampler.")
    for path, scale in loras:
        if not Path(path).is_file() or not math.isfinite(scale) or not -4 <= scale <= 4:
            raise ValueError("Invalid LoRA path or scale.")

def command(binary, qwen, dit, vae, qt, tt, positive, negative, output,
            width, height, steps, seed, cfg, sampler, count, loras):
    validate(width, height, steps, seed, cfg, sampler, count, loras)
    seeds = ",".join(str(seed+i) for i in range(count))
    cmd = [str(binary), "generate" if count == 1 else "generate-batch",
           *map(str, (qwen, dit, vae, qt, tt, positive, width, height, steps, seeds, output)),
           "--preset=exact", "--mlp-bits=16", f"--sampler={sampler}", f"--cfg={cfg}"]
    if cfg > 1:
        cmd.append(f"--negative-prompt={negative}")
    for path, scale in loras:
        cmd.extend((f"--lora={path}", f"--lora-scale={scale}"))
    return cmd

def child_env():
    return {k:v for k,v in os.environ.items() if not k.startswith("ANIMA_")}

def run(cmd, log, interrupted, progress, total):
    # Anima generates through separate encode, denoise and decode processes.
    # Cancel only the owned process group, including descendant stages.
    with log.open("wb") as stream:
        proc = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True, env=child_env())
        offset, pending, completed = 0, b"", 0
        try:
            while True:
                interrupted()
                with log.open("rb") as reader:
                    reader.seek(offset)
                    pending += reader.read()
                    offset = reader.tell()
                lines = pending.split(b"\n")
                pending = lines.pop()
                for line in lines:
                    if line.startswith(b"decoded "):
                        try:
                            done,expected=map(int,line[8:].split(b"/"))
                            if expected==total and 1<=done<=total:
                                progress(done,total)
                        except ValueError:
                            pass
                        continue
                    try:
                        row = json.loads(line)
                    except (ValueError, UnicodeError):
                        continue
                    if isinstance(row, dict) and isinstance(row.get("step"), int) and "sigma" in row:
                        completed += 1
                        progress(min(completed, total), total)
                try:
                    status = proc.wait(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass
                except ProcessLookupError:
                    pass
                finally:
                    # The group can outlive its leader (native subprocess stages).
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
    if status:
        with log.open("rb") as reader:
            reader.seek(max(0, log.stat().st_size-8192))
            raise RuntimeError(f"Anima Metal failed ({status}): {reader.read().decode(errors='replace')}")
    progress(total, total)

def generate(qwen, dit, vae, positive, negative, width, height, steps, seed, cfg, sampler, count, loras,
             interrupted, progress):
    import numpy as np
    from PIL import Image
    import torch
    from comfy.latent_formats import Wan21
    binary, qt, tt = engine()
    with tempfile.TemporaryDirectory(prefix="anima-metal-comfy-") as tmp:
        root = Path(tmp)
        pos, neg = root/"positive.txt", root/"negative.txt"
        pos.write_text(positive, encoding="utf-8")
        neg.write_text(negative, encoding="utf-8")
        output = root/("result.png" if count == 1 else "batch")
        cmd = command(binary, qwen, dit, vae, qt, tt, pos, neg, output, width, height,
                      steps, seed, cfg, sampler, count, loras)
        cmd.append("--keep-latent")
        run(cmd, root/"engine.log", interrupted, progress, steps*count)
        files = [output] if count == 1 else [output/f"{seed+i}.png" for i in range(count)]
        images = []
        for file in files:
            with Image.open(file) as im:
                if im.size != (width, height):
                    raise RuntimeError(f"Unexpected Anima output size: {im.size}")
                images.append(np.asarray(im.convert("RGB"), dtype=np.float32)/255.0)
        # The native sampler emits normalized, channel-major flow latents.
        # Comfy's Anima MODEL and Qwen VAE use unnormalized Wan21 samples
        # with a singleton temporal axis; do not expose internal layout.
        latents = []
        for file in files:
            latents.append(read_native_latent(file.with_suffix(".f32"), width, height))
        samples = Wan21().process_out(torch.from_numpy(np.stack(latents)))
        return torch.from_numpy(np.stack(images)), {"samples": samples}

def read_native_latent(path, width, height):
    import numpy as np
    expected = 16 * (height // 8) * (width // 8)
    if path.stat().st_size != expected * 4:
        raise RuntimeError(f"Invalid Anima latent byte length: {path.name}")
    raw = np.fromfile(path, dtype="<f4")
    if raw.size != expected or not np.isfinite(raw).all():
        raise RuntimeError("Invalid Anima latent values")
    return raw.reshape(16, 1, height // 8, width // 8)

def decode_batch(vae,samples,interrupted,progress):
    """Consume Comfy's unnormalized Wan21 latent; no PNG round-trip."""
    import numpy as np
    import torch
    if not isinstance(samples,torch.Tensor) or samples.ndim!=5 or tuple(samples.shape[1:3])!=(16,1):
        raise ValueError("Expected single-frame Wan21 [batch,16,1,h,w] latent")
    count,_,_,h,w=samples.shape
    validate(w*8,h*8,1,0,1.0,"euler",count,[])
    if count*h*w*64>16*1024*1024:
        raise ValueError("Decode batch exceeds 16 Mi pixels")
    if not samples.is_floating_point():
        raise ValueError("Expected floating point latent")
    raw=samples.detach().cpu().float().contiguous().numpy().astype("<f4",copy=False)
    if not np.isfinite(raw).all() or np.abs(raw).max()>65504:
        raise ValueError("Nonfinite or out-of-range VAE latent")
    with tempfile.TemporaryDirectory(prefix="anima-metal-vae-") as d:
        root=Path(d);source=root/"latent.f32";output=root/"rgb.f32"
        raw.tofile(source)
        run([str(binary()),"decode-batch",str(vae),str(source),str(w*8),str(h*8),str(count),str(output),"--vae-reuse"],
            root/"decode.log",interrupted,progress,count)
        if output.stat().st_size!=count*h*w*64*3*4:
            raise RuntimeError("Invalid native VAE output size")
        result=np.fromfile(output,dtype="<f4").reshape(count,h*8,w*8,3)
        if not np.isfinite(result).all() or result.min()<0 or result.max()>1:
            raise RuntimeError("Invalid native VAE RGB values")
        return torch.from_numpy(result)
