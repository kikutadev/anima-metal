"""Comfy flow MODEL using a sampling-scoped native Metal predictor."""
from pathlib import Path
from threading import Lock
import tempfile
import json
import logging

import numpy as np
import torch
from comfy import model_base, model_management, supported_models
from comfy.patcher_extension import WrapperExecutor, WrappersMP, get_all_wrappers
from safetensors import safe_open
from . import client, adapters
from .predictor import Predictor

KEY = "anima_metal"

class NativeDiffusion(torch.nn.Module):
    dtype = torch.bfloat16

    def forward(self, x, timesteps, context=None, control=None, transformer_options=None, **kwargs):
        options = transformer_options or {}
        def missing(*args, **kwargs):
            raise RuntimeError("Native Anima diffusion requires its sampler wrapper")
        wrappers = get_all_wrappers(WrappersMP.DIFFUSION_MODEL, options)
        return WrapperExecutor.new_class_executor(missing,self,wrappers).execute(
            x,timesteps,context,control,options,**kwargs)

class NativeAnima(model_base.Anima):
    def extra_conds(self, **kwargs):
        if getattr(self,"native_clip_cache",None) is None:
            raise RuntimeError("Anima conditioning requires an active sampling session")
        if kwargs.get("t5xxl_ids") is not None:
            if kwargs.get("anima_native_source") is not None:
                raise ValueError("Ambiguous native and raw CLIP conditioning")
            kwargs["cross_attn"] = self.native_clip_cache.get(kwargs["cross_attn"],
                                               kwargs.pop("t5xxl_ids"),kwargs.pop("t5xxl_weights",None))
        elif kwargs.get("anima_native_source") != self.native_active_signature:
            raise ValueError("Use Anima CLIPTextEncode or Anima Metal Text Encode with the same MODEL")
        return super().extra_conds(**kwargs)

def adapter_args(loras):
    return [flag for path,scale in loras for flag in (f"--lora={path}",f"--lora-scale={scale}")]

def source_identity(source):
    path,loras=source
    return (client.file_signature(client.binary()),client.file_signature(path),
            tuple((client.file_signature(p),scale) for p,scale in loras))

def check_patcher(patcher, wrapped=False):
    from comfy.model_sampling import ModelSamplingDiscreteFlow
    if not isinstance(patcher.model, NativeAnima):
        raise ValueError("Expected Anima Metal MODEL")
    if patcher.model.native_file_identity!=source_identity(patcher.model.native_source):
        raise ValueError("Anima MODEL files changed; reload MODEL")
    for key in ("patches","hook_patches","weight_wrapper_patches","injections","additional_models"):
        if getattr(patcher,key,None):
            raise ValueError(f"Unsupported MODEL modification: {key}")
    objects = patcher.object_patches
    if objects and (set(objects)!={"model_sampling"} or
                    not isinstance(objects["model_sampling"],ModelSamplingDiscreteFlow) or
                    objects["model_sampling"].multiplier!=1):
        raise ValueError("Only Anima flow sampling shift patches are supported")
    options = patcher.model_options
    transform = options.get("transformer_options",{})
    if options.get("model_function_wrapper") or transform.get("patches") or transform.get("patches_replace"):
        raise ValueError("Unsupported MODEL function or transformer patch")
    for table in (patcher.wrappers,transform.get("wrappers",{})):
        for kind, groups in table.items():
            if groups and (not wrapped or kind not in ("outer_sample","diffusion_model") or set(groups)!={KEY}):
                raise ValueError("Unsupported MODEL wrapper")

def load_model(path, loras):
    # Reject wrong model family/layout without materializing the DiT.
    path = str(Path(path).resolve())
    with safe_open(path,framework="pt",device="cpu") as f:
        names = set(f.keys())
        prefix = next((p for p in ("net.","model.diffusion_model.") if p+"blocks.0.self_attn.q_proj.weight" in names),None)
        if prefix is None:
            raise ValueError("Expected native Anima BF16 checkpoint")
        for name,shape in [("blocks.0.self_attn.q_proj.weight",[2048,2048]),
                           ("blocks.27.self_attn.q_proj.weight",[2048,2048]),
                           ("x_embedder.proj.1.weight",[2048,68]),
                           ("llm_adapter.embed.weight",[32128,1024])]:
            info=f.get_slice(prefix+name)
            if info.get_dtype()!="BF16" or info.get_shape()!=shape:
                raise ValueError(f"Unsupported Anima weight: {name}")
        shapes={}
        for key in names:
            if not key.startswith(prefix) or not key.endswith(".weight"):
                continue
            stem=key.removeprefix(prefix)
            if not (stem.startswith(("blocks.","llm_adapter.blocks.")) or stem=="llm_adapter.out_proj.weight"):
                continue
            info=f.get_slice(key)
            shape=info.get_shape()
            if len(shape)==2 and info.get_dtype()=="BF16":
                shapes["diffusion_model."+stem]=tuple(shape)
    loras = tuple((str(Path(p).resolve()),float(s)) for p,s in loras)
    client.validate(256,256,1,0,1.0,"euler",1,loras)
    binary = client.binary()
    config=supported_models.Anima({"image_model":"anima","disable_unet_model_creation":True})
    device=model_management.get_torch_device()
    config.set_inference_dtype(torch.bfloat16,None,device=device)
    model=NativeAnima(config,device=torch.device("cpu"))
    model.diffusion_model=NativeDiffusion()
    model.native_source=(path,loras)
    model.native_file_identity=source_identity(model.native_source)
    model.native_active_source=None
    model.native_active_signature=None
    model.native_clip_cache=None
    model.anima_native_weight_shapes=shapes
    model.anima_native_aliases=adapters.native_aliases(shapes)
    adapters.install_keys()
    adapters.install_strict_loader()
    patcher=adapters.NativePatcher(model,device,torch.device("cpu"))
    lock=Lock()
    active=None
    clip_cache=ClipContextCache()

    def outer(executor,*args,**kwargs):
        nonlocal active
        current=executor.class_obj.model_patcher
        check_patcher(current,wrapped=True)
        if not lock.acquire(blocking=False):
            raise RuntimeError("Concurrent sampling of the same Anima MODEL is unsupported")
        try:
            with adapters.effective_source(current) as source:
                model.native_active_source=source
                model.native_active_signature=adapters.signature(current)
                clip_cache.begin(source,adapters.cache_identity(current))
                model.native_clip_cache=clip_cache
                command=[str(binary),"predict-server",source[0],*adapter_args(source[1])]
                with Predictor(command).session() as predictor:
                    active=predictor
                    return executor(*args,**kwargs)
        finally:
            active=None
            model.native_active_source=None
            model.native_active_signature=None
            if model.native_clip_cache is not None:
                logging.info("Anima stock CLIP adaptation cache hits: %d",model.native_clip_cache.hits)
            clip_cache.end()
            model.native_clip_cache=None
            lock.release()

    def diffusion(executor,x,timesteps,context,control,options,**kwargs):
        if active is None:
            raise RuntimeError("Anima predictor session is not active")
        if control is not None or options.get("patches") or options.get("patches_replace") or any(v is not None for v in kwargs.values()):
            raise ValueError("ControlNet and transformer modifications are not supported by native Anima")
        if x.ndim!=5 or x.shape[1:3]!=(16,1) or not all(2<=d<=512 and d%2==0 for d in x.shape[-2:]):
            raise ValueError("Expected single-frame Wan21 latent with image dimensions divisible by 16")
        if context is None or context.ndim!=3 or context.shape[0]!=x.shape[0] or context.shape[2]!=1024 or not 1<=context.shape[1]<=4096 or timesteps.numel()!=x.shape[0]:
            raise ValueError("Invalid Anima conditioning shape")
        times=timesteps.detach().cpu().float().reshape(-1).tolist()
        return torch.cat([active.evaluate(x[i:i+1],t,context[i:i+1]) for i,t in enumerate(times)],dim=0)

    patcher.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE,KEY,outer)
    patcher.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL,KEY,diffusion)
    return patcher

def read_context(output):
    words=np.fromfile(output,dtype="<i2")
    if not 512*1024<=words.size<=4096*1024 or words.size%1024:
        raise RuntimeError("Invalid native text context")
    tensor=torch.from_numpy(words).view(torch.bfloat16).reshape(1,-1,1024)
    if not torch.isfinite(tensor).all():
        raise RuntimeError("Nonfinite text context")
    return tensor

class ClipContextCache:
    """At most two exact CPU contexts, shared by consecutive identical stacks."""
    def __init__(self,source=None):
        self.source=source
        self.identity=None
        self.entries=[]
        self.hits=0

    def begin(self,source,identity):
        if identity is None or identity!=self.identity:
            self.entries.clear()
        self.source=source
        self.identity=identity
        self.hits=0

    def end(self):
        # Export paths live only within effective_source. Never retain them.
        self.source=None
        if self.identity is None:self.entries.clear()

    def get(self,hidden,ids,weights):
        if self.source is None:raise RuntimeError("Anima CLIP adaptation outside sampling")
        # Match the actual wire conversion, not object identity. Preserve
        # signed zeros and compare all bytes, including the token weights.
        hidden,ids,weights=clip_inputs(hidden,ids,weights)
        key=(tuple(hidden.shape),hidden.view(torch.int16).numpy().tobytes(),
             tuple(ids.shape),ids.numpy().tobytes(),weights.numpy().tobytes())
        for i,(stored,result) in enumerate(self.entries):
            if stored==key:
                self.entries.insert(0,self.entries.pop(i))
                self.hits+=1
                return result.clone()
        result=adapt_clip(self.source,hidden,ids,weights)
        self.entries.insert(0,(key,result.clone()))
        del self.entries[2:]
        return result


def clip_inputs(hidden,ids,weights):
    if hidden.ndim!=3 or hidden.shape[0]!=1 or hidden.shape[2]!=1024 or not 1<=hidden.shape[1]<=4096:
        raise ValueError("Expected single Anima Qwen hidden-state sequence")
    if ids.ndim!=1 or not 1<=ids.numel()<=4096 or ids.dtype not in (torch.int32,torch.int64):
        raise ValueError("Invalid Anima T5 token IDs")
    hidden=hidden.detach().cpu().to(torch.bfloat16).contiguous()
    ids=ids.detach().cpu().to(torch.int64).contiguous()
    weights=(torch.ones(ids.numel()) if weights is None else weights.detach().cpu().float().contiguous())
    if weights.shape!=ids.shape or not torch.isfinite(weights).all() or not torch.isfinite(hidden).all() or not ((ids>=0)&(ids<32128)).all():
        raise ValueError("Invalid Anima T5 context values")
    return hidden,ids,weights


def adapt_clip(source,hidden,ids,weights):
    dit,loras=source
    hidden,ids,weights=clip_inputs(hidden,ids,weights)
    binary=client.binary()
    with tempfile.TemporaryDirectory(prefix="anima-clip-adapter-") as d:
        root=Path(d)
        raw=root/"source.bf16"
        hidden.view(torch.int16).numpy().astype("<i2",copy=False).tofile(raw)
        tokens=root/"tokens.json"
        tokens.write_text(json.dumps({"ids":ids.cpu().tolist(),"weights":weights.cpu().float().tolist()},allow_nan=False))
        output=root/"context.bf16"
        command=[str(binary),"adapt-context-bf16",dit,str(raw),str(tokens),str(output),*adapter_args(loras)]
        client.run(command,root/"adapter.log",model_management.throw_exception_if_processing_interrupted,lambda *_:None,1)
        return read_context(output)

def encode(model,qwen,prompt):
    check_patcher(model,wrapped=True)
    binary,qt,tt=client.engine()
    with adapters.effective_source(model) as (dit,loras), tempfile.TemporaryDirectory(prefix="anima-conditioning-") as d:
        root=Path(d)
        source=root/"prompt.txt";source.write_text(prompt,encoding="utf-8")
        output=root/"context.bf16"
        command=[str(binary),"encode",str(qwen),dit,str(qt),str(tt),str(source),str(output),*adapter_args(loras)]
        model_management.unload_all_models()
        model_management.soft_empty_cache()
        client.run(command,root/"encode.log",model_management.throw_exception_if_processing_interrupted,lambda *_:None,1)
        tensor=read_context(output)
    return [[tensor,{"anima_native_source":adapters.signature(model)}]]
