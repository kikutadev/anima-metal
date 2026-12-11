#!/usr/bin/env python3
"""Real standard Comfy loader checks; no DiT allocation or GPU inference."""
import argparse
import sys
from pathlib import Path
import torch
from safetensors.torch import load_file

p=argparse.ArgumentParser()
p.add_argument("comfy",type=Path)
p.add_argument("checkpoint",type=Path)
p.add_argument("files",type=Path,nargs="+")
a=p.parse_args()
sys.argv=[sys.argv[0],"--cpu"]
sys.path[:0]=[str(a.comfy.resolve()),str(Path(__file__).resolve().parents[1])]
import comfy.options
comfy.options.enable_args_parsing()
from comfy import sd
from comfyui_anima_metal import native_model,adapters
model=native_model.load_model(str(a.checkpoint),())
for file in a.files:
    weights=load_file(str(file))
    targets=adapters.validate_raw_adapter(model.model,weights)
    active,_=sd.load_lora_for_models(model,None,weights,.65,0.)
    zero,_=sd.load_lora_for_models(model,None,weights,0.,0.)
    assert not model.get_attachment(adapters.KEY) and not zero.get_attachment(adapters.KEY)
    with adapters.effective_source(active) as (_,stack):
        exported=load_file(stack[-1][0])
        assert len(exported)==len(weights)
        pairs={".lora_A.weight":".lora_down.weight",".lora_B.weight":".lora_up.weight",
               ".lora_A.default.weight":".lora_down.weight",".lora_B.default.weight":".lora_up.weight",
               ".lora_A":".lora_down.weight",".lora_B":".lora_up.weight",
               ".lora_down.weight":".lora_down.weight",".lora_up.weight":".lora_up.weight",".alpha":".alpha"}
        for key,value in weights.items():
            suffix=next(s for s in pairs if key.endswith(s))
            name=model.model.anima_native_aliases[key[:-len(suffix)]].removesuffix(".weight")+pairs[suffix]
            torch.testing.assert_close(value.float(),exported[name].float(),rtol=0,atol=0)
        assert len(targets)==len({k.removesuffix(".lora_down.weight") for k in exported if k.endswith(".lora_down.weight")})
    assert not Path(stack[-1][0]).exists()
    for bad in (dict(weights,orphan=torch.ones(1)),{k:v for k,v in weights.items() if k!=next(k for k in weights if k.endswith((".lora_up.weight",".lora_B.weight",".lora_B.default.weight",".lora_B")))}):
        try:sd.load_lora_for_models(model,None,bad,.65,0.)
        except ValueError:pass
        else:raise AssertionError("invalid adapter accepted")
    print(file.name,len(targets),"targets;",len(weights),"exact tensors; zero/invalid/cleanup PASS",flush=True)
