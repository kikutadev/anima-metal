"""Real Comfy VAEDecode with a mocked native child, checks raw transport."""
import sys
from pathlib import Path
from unittest.mock import patch
comfy=Path(sys.argv[1]).resolve()
sys.argv=[sys.argv[0],"--cpu"]
sys.path[:0]=[str(comfy),str(Path(__file__).resolve().parents[1])]
import comfy.options
comfy.options.enable_args_parsing()
import torch,numpy as np,nodes
from comfyui_anima_metal import client
from comfyui_anima_metal.nodes import NativeDecodeVAE
vae=NativeDecodeVAE(Path(__file__))
latent=torch.arange(2*16*4*6,dtype=torch.float32).reshape(2,16,1,4,6)/256
calls=[]
def fake(cmd,log,interrupted,progress,total):
    assert cmd[1]=="decode-batch" and cmd[4:7]==["48","32","2"]
    raw=np.fromfile(cmd[3],dtype="<f4").reshape(latent.shape)
    assert np.array_equal(raw,latent.numpy())
    np.full((2,32,48,3),.25,dtype="<f4").tofile(cmd[7])
    calls.append(total)
with patch.object(client,"run",side_effect=fake):
    out=nodes.VAEDecode().decode(vae,{"samples":latent})[0]
    assert tuple(out.shape)==(2,32,48,3) and torch.all(out==.25)
    for bad in (latent[:,:,:,:3],latent.repeat(1,1,2,1,1),latent*float("nan")):
        try:vae.decode(bad)
        except ValueError:pass
        else:raise AssertionError("invalid latent accepted")
assert calls==[2]
for method in (vae.encode,vae.decode_tiled):
    try:method(None)
    except ValueError:pass
    else:raise AssertionError("unsupported operation accepted")
print("PASS standard VAEDecode socket, direct raw latent and RGB, preflight, decode-only contract")
