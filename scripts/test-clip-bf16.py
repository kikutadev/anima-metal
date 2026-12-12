"""Actual Comfy model loader, compact text transport and file identity checks."""
import sys,tempfile,json
from pathlib import Path
from unittest.mock import patch
comfy,dit=map(lambda p:Path(p).resolve(),sys.argv[1:3])
sys.argv=[sys.argv[0],"--cpu"]
sys.path[:0]=[str(comfy),str(Path(__file__).resolve().parents[1])]
import comfy.options
comfy.options.enable_args_parsing()
import torch,numpy as np
from comfyui_anima_metal import native_model as n,adapters
model=n.load_model(str(dit),())
before=adapters.signature(model)
n.check_patcher(model,wrapped=True)
with patch.object(n,"source_identity",return_value=("changed",)):
    try:n.check_patcher(model,wrapped=True)
    except ValueError as e:assert "reload MODEL" in str(e)
    else:raise AssertionError("stale MODEL accepted")
hidden=torch.arange(3*1024,dtype=torch.float32).reshape(1,3,1024)/300
def run(command,*args,**kwargs):
    assert command[1]=="adapt-context-bf16"
    raw=np.fromfile(command[3],dtype="<i2")
    assert np.array_equal(raw,hidden.to(torch.bfloat16).view(torch.int16).numpy().reshape(-1))
    Path(command[5]).write_bytes(bytes(512*1024*2))
with patch.object(n.client,"run",side_effect=run):
    assert n.adapt_clip(model.model.native_source,hidden,torch.tensor([1,2]),torch.tensor([1.,.8])).shape==(1,512,1024)
assert adapters.signature(model)==before
print("PASS compact stock CLIP hidden-state transport and source identity")
