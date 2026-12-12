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

# New temporary adapter filenames do not invalidate the same semantic stack.
with patch.object(n,"adapt_clip",adapt):
    cache=n.ClipContextCache()
    a=torch.zeros(1,2,1024);ids=torch.tensor([1,2]);w=torch.ones(2)
    cache.begin(("dit",(("tmp-one",.5),)),("identity",1))
    before=len(calls)
    expected=cache.get(a,ids,w)
    cache.end()
    assert cache.source is None
    cache.begin(("dit",(("tmp-two",.5),)),("identity",1))
    assert torch.equal(cache.get(a,ids,w),expected)
    assert len(calls)==before+1 and cache.hits==1
    cache.end()
    cache.begin(("dit",(("tmp-three",.5),)),("identity",2))
    cache.get(a,ids,w)
    assert len(calls)==before+2
    cache.end()
    for _ in range(2):
        cache.begin(("dit",()),None)
        cache.get(a,ids,w);cache.end()
        assert not cache.entries
    assert len(calls)==before+4
from types import SimpleNamespace
from comfyui_anima_metal import adapters
f=torch.ones(1)
model=SimpleNamespace(model=SimpleNamespace(native_file_identity=("source",)),get_attachment=lambda k:(("group",.5,{"factor":f}),))
before=adapters.cache_identity(model)
f.add_(1)
assert before!=adapters.cache_identity(model)
with torch.inference_mode():
    f=torch.ones(1)
assert adapters.cache_identity(model) is None
print("PASS cross-session identity, temporary export path independence and mutation invalidation")
