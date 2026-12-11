#!/usr/bin/env python3
"""Run an isolated real ComfyUI server against the native Anima workflow."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser()
    for arg in ("comfy","qwen","dit","vae","qwen_tokenizer","t5_tokenizer"):
        p.add_argument(arg,type=Path)
    p.add_argument("--adapter",type=Path,action="append",default=[])
    p.add_argument("--steps",type=int,default=2)
    p.add_argument("--width",type=int,default=256)
    p.add_argument("--height",type=int,default=256)
    p.add_argument("--stock-vae",action="store_true",help="Decode the native LATENT output with ordinary Comfy VAE nodes")
    p.add_argument("--registration-only",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    comfy=args.comfy.resolve()
    with tempfile.TemporaryDirectory(prefix="anima-comfy-qa-") as tmp:
        root=Path(tmp)
        links=[("custom_nodes/anima_metal",ROOT/"comfyui_anima_metal")]
        for group,file in [("text_encoders",args.qwen),("diffusion_models",args.dit),("vae",args.vae),*(("loras",a) for a in args.adapter)]:
            links.append((f"models/{group}/{file.name}",file.resolve()))
        for path,target in links:
            link=root/path
            link.parent.mkdir(parents=True,exist_ok=True)
            link.symlink_to(target)
        with socket.socket() as s:
            s.bind(("127.0.0.1",0))
            port=s.getsockname()[1]
        url=f"http://127.0.0.1:{port}"
        def request(path,body=None):
            req=urllib.request.Request(url+path,data=None if body is None else json.dumps(body).encode(),headers={"Content-Type":"application/json"})
            with urllib.request.urlopen(req,timeout=10) as r: return json.load(r)
        env={**os.environ,"ANIMA_METAL_BIN":str(ROOT/"target/release/anima-metal"),"ANIMA_METAL_QWEN_TOKENIZER":str(args.qwen_tokenizer.resolve()),"ANIMA_METAL_T5_TOKENIZER":str(args.t5_tokenizer.resolve())}
        with (out/"comfy.log").open("wb") as log:
            proc=subprocess.Popen([sys.executable,str(comfy/"main.py"),"--base-directory",str(root),"--output-directory",str(out),"--listen","127.0.0.1","--port",str(port),"--cpu","--disable-all-custom-nodes","--whitelist-custom-nodes","anima_metal"],cwd=comfy,env=env,stdout=log,stderr=subprocess.STDOUT)
            try:
                for _ in range(90):
                    if proc.poll() is not None: raise RuntimeError("ComfyUI exited; see log")
                    try:
                        info=request("/object_info")
                        break
                    except OSError: time.sleep(1)
                else: raise RuntimeError("ComfyUI startup timeout")
                assert "AnimaMetalGenerate" in info and "AnimaMetalLoRA" in info
                schema=info["AnimaMetalGenerate"]["input"]["required"]
                for field,file in [("dit",args.dit),("qwen",args.qwen),("vae",args.vae)]:
                    assert file.name in schema[field][0], (field,schema[field])
                for a in args.adapter:
                    assert a.name in info["AnimaMetalLoRA"]["input"]["required"]["lora_name"][0]
                if args.registration_only:
                    print("PASS: actual ComfyUI node registration and model discovery",flush=True)
                    return
                assert info["AnimaMetalGenerate"]["output"][:2] == ["IMAGE","LATENT"]
                def render(name,count,scale=None,stock_vae=False):
                    graph=json.loads((ROOT/"comfyui_anima_metal/workflows/generate-api.json").read_text())
                    graph["1"]["inputs"].update(dit=args.dit.name,qwen=args.qwen.name,vae=args.vae.name,
                       width=args.width,height=args.height,steps=args.steps,batch_count=count)
                    graph["2"]["inputs"]["filename_prefix"]=name
                    prev=None
                    if scale is not None:
                        for i,a in enumerate(args.adapter,3):
                            inputs={"lora_name":a.name,"strength":scale}
                            if prev is not None: inputs["previous"]=[prev,0]
                            prev=str(i)
                            graph[prev]={"class_type":"AnimaMetalLoRA","inputs":inputs}
                        graph["1"]["inputs"]["loras"]=[prev,0]
                    if stock_vae:
                        graph["100"]={"class_type":"VAELoader","inputs":{"vae_name":args.vae.name}}
                        graph["101"]={"class_type":"VAEDecode","inputs":{"vae":["100",0],"samples":["1",1]}}
                        graph["102"]={"class_type":"SaveImage","inputs":{"images":["101",0],"filename_prefix":name+"_stock_vae"}}
                    pid=request("/prompt",{"prompt":graph})["prompt_id"]
                    while True:
                        if proc.poll() is not None: raise RuntimeError("ComfyUI exited; see log")
                        result=request("/history/"+pid).get(pid)
                        if result:
                            (out/(name+".json")).write_text(json.dumps(result,indent=2))
                            if not result["status"]["completed"] or result["status"]["status_str"]!="success":
                                raise RuntimeError(f"Graph failed: {name}")
                            hashes=[]
                            for entry in result["outputs"]["2"]["images"]:
                                path=out/entry["subfolder"]/entry["filename"]
                                with Image.open(path) as im:
                                    assert im.size==(args.width,args.height)
                                    hashes.append(hashlib.sha256(im.convert("RGB").tobytes()).hexdigest())
                            assert len(hashes)==count
                            if stock_vae:
                                import numpy as np
                                native = result["outputs"]["2"]["images"]
                                stock = result["outputs"]["102"]["images"]
                                assert len(native)==len(stock)==count
                                for a,b in zip(native,stock):
                                    with Image.open(out/a["subfolder"]/a["filename"]) as im:
                                        x=np.asarray(im.convert("RGB"),dtype=np.float32)
                                    with Image.open(out/b["subfolder"]/b["filename"]) as im:
                                        y=np.asarray(im.convert("RGB"),dtype=np.float32)
                                    assert x.shape==y.shape==(args.height,args.width,3)
                                    mae=float(np.abs(x-y).mean())
                                    print("stock VAE MAE /255",mae,flush=True)
                            print(name,hashes,flush=True)
                            return hashes
                        time.sleep(1)
                base=render("base",1,stock_vae=args.stock_vae)
                batch=render("batch",2)
                assert batch[0]==base[0] and batch[0]!=batch[1], "batch first-seed parity failed"
                if args.adapter:
                    zero=render("zero",1,0)
                    active=render("active",1,0.8)
                    assert zero==base and active!=base, "LoRA zero/active regression failed"
                print("PASS",flush=True)
            finally:
                proc.terminate()
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()

if __name__=="__main__": main()
