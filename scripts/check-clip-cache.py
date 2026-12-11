#!/usr/bin/env python3
"""Test sampling-scoped exact stock CLIP adaptation cache without GPU."""
import sys
from pathlib import Path
from unittest.mock import patch
comfy=Path(sys.argv[1]).resolve()
sys.argv=[sys.argv[0],"--cpu"]
sys.path[:0]=[str(comfy),str(Path(__file__).resolve().parents[1])]
import comfy.options
comfy.options.enable_args_parsing()
import torch
from comfyui_anima_metal import native_model as n
calls=[]
def adapt(source,hidden,ids,weights):
    calls.append(source)
    return torch.full((1,512,1024),float(hidden.sum()+ids.sum()+weights.sum()))
with patch.object(n,"adapt_clip",adapt):
    cache=n.ClipContextCache(("dit",(("lora",.5),)))
    a=torch.zeros(1,2,1024);ids=torch.tensor([1,2]);w=torch.ones(2)
    first=cache.get(a,ids,w)
    second=cache.get(a.clone(),ids.int(),None)
    assert torch.equal(first,second) and len(calls)==1 and cache.hits==1
    first.zero_();second.zero_()
    assert cache.get(a,ids,w).sum()!=0
    cache.get(a,ids,torch.tensor([1.,2.]))
    cache.get(a,torch.tensor([2,1]),w)
    assert len(cache.entries)==2 and len(calls)==3
    cache.get(a,ids,w)
    assert len(calls)==4
    a[0,0,0]=1
    cache.get(a,ids,w)
    assert len(calls)==5
    for bad in (torch.tensor([-1,2]),torch.tensor([32128,2])):
        try:cache.get(a,bad,w)
        except ValueError:pass
        else:raise AssertionError("invalid vocabulary accepted")
    other=n.ClipContextCache(("dit",(("lora",.8),)))
    other.get(a,ids,w)
    assert len(calls)==6 and calls[-1]!=calls[0]
print("PASS exact cache hit, changed weights/ids/hidden, eviction, input validation, mutation and adapter isolation")
