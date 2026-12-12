"""Compare actual text adapter weights and output bytes on the two wire formats."""
import argparse,json,subprocess,tempfile
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
p.add_argument("baseline")
p.add_argument("candidate")
p.add_argument("dit")
p.add_argument("lora")
a=p.parse_args()
rng=np.random.default_rng(127)
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    raw=rng.normal(0,.1,(1,81,1024)).astype("<f4")
    w=raw.view("<u4")
    words=((w+np.uint32(0x7fff)+(w>>16&1))>>16).astype("<u2")
    compact=root/"source.bf16";wide=root/"source.f32"
    words.tofile(compact);(words.astype("<u4")<<16).view("<f4").tofile(wide)
    tok=root/"tokens.json";tok.write_text(json.dumps({"ids":list(range(1,65)),"weights":[1.0 if i%3 else .8 for i in range(64)]}))
    for scale in (0.,.65):
        results=[]
        for exe,mode,source in [(a.baseline,"adapt-context",wide),(a.candidate,"adapt-context-bf16",compact)]:
            out=root/f"{mode}.bf16"
            r=subprocess.run([exe,mode,a.dit,str(source),str(tok),str(out),f"--lora={a.lora}",f"--lora-scale={scale}"],capture_output=True,text=True)
            assert r.returncode==0,r.stderr[-4000:]
            results.append(out.read_bytes())
        assert results[0]==results[1]
        print("scale",scale,"exact",len(results[0]),"output bytes; source",wide.stat().st_size,"->",compact.stat().st_size,flush=True)
    for bad in (bytes(1),np.full(1024,0x7f80,dtype="<u2").tobytes()):
        compact.write_bytes(bad)
        out=root/"bad.bf16"
        r=subprocess.run([a.candidate,"adapt-context-bf16",a.dit,str(compact),str(tok),str(out)],capture_output=True)
        assert r.returncode and not out.exists()
print("PASS compact text input and actual LoRA output parity")
