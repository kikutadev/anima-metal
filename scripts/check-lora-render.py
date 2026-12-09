#!/usr/bin/env python3
"""Native Base + CFG + multiple LoRA smoke, no external inference engine.
Arguments: QWEN DIT VAE QWEN_TOKENIZER T5_TOKENIZER. Run from repository root.
"""
import hashlib
import json
import pathlib
import random
import struct
import subprocess
import sys
import tempfile


def adapter(path, seed):
    rng = random.Random(seed)
    header, payload = {}, bytearray()
    stem = "blocks.0.self_attn.q_proj."
    for suffix, shape in [("lora_down.weight",[2,2048]),("lora_up.weight",[2048,2])]:
        data = b"".join(struct.pack("<f",rng.uniform(-0.2,0.2)) for _ in range(shape[0]*shape[1]))
        header[stem+suffix] = {"dtype":"F32","shape":shape,"data_offsets":[len(payload),len(payload)+len(data)]}
        payload.extend(data)
    h=json.dumps(header).encode()
    h+=b" "*(-len(h)%8)
    path.write_bytes(struct.pack("<Q",len(h))+h+payload)


def main():
    q, dit, vae, qt, tt = [str(pathlib.Path(x).resolve()) for x in sys.argv[1:]]
    exe="target/release/anima-metal"
    with tempfile.TemporaryDirectory(prefix="anima-lora-smoke-") as tmp:
        p=pathlib.Path(tmp)
        prompt,negative=p/"prompt.txt",p/"negative.txt"
        prompt.write_text("1girl, silver hair, winter coat, snow, illustration")
        negative.write_text("low quality, blurry")
        a,b=p/"a.safetensors",p/"b.safetensors"
        adapter(a,12); adapter(b,13)
        context,ncontext=p/"positive.bf16",p/"negative.bf16"
        for text, dst in [(prompt,context),(negative,ncontext)]:
            subprocess.run([exe,"encode",q,dit,qt,tt,str(text),str(dst)],check=True,stdout=subprocess.DEVNULL)
        common=["--preset=exact","--mlp-bits=16","--sampler=euler"]
        hashes={}
        for name, opts in [
            ("base",[]),
            ("zero",[f"--lora={a}","--lora-scale=0",f"--lora={b}","--lora-scale=0"]),
            ("same_cfg",["--cfg=4.5",f"--nag-context={context}"]),
            ("cfg",["--cfg=4.5",f"--nag-context={ncontext}"]),
            ("both",["--cfg=4.5",f"--nag-context={ncontext}",f"--lora={a}","--lora-scale=0.5",f"--lora={b}","--lora-scale=0.8"]),
        ]:
            latent=p/(name+".f32")
            result=subprocess.run([exe,"denoise",dit,str(context),"256","256","2","42",str(latent)]+common+opts,check=True,capture_output=True,text=True)
            report=json.loads(result.stdout)
            assert report["cfg"]==(4.5 if name in ("same_cfg","cfg","both") else 1.)
            if name in ("zero","both"):
                assert len(report["lora"])==2 and all(x["visited_targets"]==1 for x in report["lora"])
            hashes[name]=hashlib.sha256(latent.read_bytes()).hexdigest()
            print(name,hashes[name],report["lora"],flush=True)
        assert hashes["base"]==hashes["zero"]==hashes["same_cfg"]
        assert len({hashes["base"],hashes["cfg"],hashes["both"]})==3
        subprocess.run([exe,"decode",vae,str(p/"both.f32"),"256","256",str(p/"both.png")],check=True,stdout=subprocess.DEVNULL)
        assert (p/"both.png").read_bytes().startswith(b"\x89PNG")
        # The public generate command must also propagate adapters and negative
        # text through subprocess stages; exercise the other sampler at a
        # larger shape. This is a functional test, not an artwork quality test.
        png=p/"pipeline.png"
        subprocess.run([exe,"generate",q,dit,vae,qt,tt,str(prompt),"1024","1280","2","42",str(png),
                        "--preset=exact","--mlp-bits=16","--sampler=er_sde","--cfg=4.5",
                        f"--negative-prompt={negative}",f"--lora={a}","--lora-scale=0.5",
                        f"--lora={b}","--lora-scale=0.8"],check=True,stdout=subprocess.DEVNULL)
        report=json.loads(png.with_suffix(".json").read_text())
        assert report["denoise"]["cfg"]==4.5 and report["denoise"]["sampler"]=="er_sde"
        assert len(report["denoise"]["lora"])==2 and report["negative_text"]["prompt"]==negative.read_text()
        assert png.read_bytes().startswith(b"\x89PNG")
        print("PASS",flush=True)


if __name__=="__main__":
    main()
