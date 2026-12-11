"""Clone-local ordinary Comfy LoRA patches for weightless Anima MODELs."""
import contextlib
import functools
import math
from pathlib import Path
import tempfile
import uuid

import torch
from comfy import model_patcher
from safetensors.torch import save_file

KEY = "anima_metal_lora_groups"

def install_keys():
    from comfy import lora
    original = lora.model_lora_keys_unet
    if getattr(original,"_anima_native_keys",False):
        return
    @functools.wraps(original)
    def discover(model,key_map=None):
        result = original(model,{} if key_map is None else key_map)
        for name in getattr(model,"anima_native_weight_shapes",{}):
            stem=name.removeprefix("diffusion_model.").removesuffix(".weight")
            for alias in (stem,"diffusion_model."+stem,"net."+stem,"model.diffusion_model."+stem,
                          "base_model.model."+stem,"base_model.model.diffusion_model."+stem,
                          "lora_unet_"+stem.replace(".","_")):
                if alias in result and result[alias]!=name:
                    raise ValueError(f"Conflicting Anima LoRA alias: {alias}")
                result[alias]=name
        return result
    discover._anima_native_keys=True
    lora.model_lora_keys_unet=discover

class NativePatcher(model_patcher.ModelPatcher):
    def clone_has_same_weights(self,clone,*args,**kwargs):
        if self.get_attachment(KEY) or clone.get_attachment(KEY):
            if self.patches_uuid!=clone.patches_uuid:
                return False
        return super().clone_has_same_weights(clone,*args,**kwargs)

    def add_patches(self,patches,strength_patch=1.0,strength_model=1.0):
        from comfy.weight_adapter.lora import LoRAAdapter
        if not math.isfinite(strength_patch) or abs(strength_patch)>4 or strength_model!=1:
            raise ValueError("Native Anima supports finite LoRA strength in [-4,4]")
        shapes=self.model.anima_native_weight_shapes
        tensors,accepted={},[]
        for key,patch in patches.items():
            name=key if isinstance(key,str) else key[0]
            if not name.startswith("diffusion_model."):
                continue
            if not isinstance(key,str) or name not in shapes:
                raise ValueError(f"Unsupported native LoRA target: {name}")
            if type(patch) is not LoRAAdapter:
                raise ValueError(f"Unsupported native LoRA type: {type(patch).__name__}")
            up,down,alpha,mid,dora,reshape=patch.weights
            if any(v is not None for v in (mid,dora,reshape)):
                raise ValueError("Native Anima supports ordinary LoRA with two-dimensional factors, not LoHa/LoKr/DoRA/mid/reshape")
            out_dim,in_dim=shapes[name]
            if down.ndim!=2 or up.ndim!=2 or not 1<=down.shape[0]<=256 or tuple(down.shape[1:])!=(in_dim,) or tuple(up.shape)!=(out_dim,down.shape[0]):
                raise ValueError(f"Unsupported native LoRA shape: {name}")
            stem=name.removesuffix(".weight")
            for suffix,v in ((".lora_down.weight",down),(".lora_up.weight",up)):
                if v.dtype not in (torch.float16,torch.bfloat16,torch.float32):
                    raise ValueError("Unsupported native LoRA dtype")
                tensors[stem+suffix]=v.detach()
            if alpha is not None:
                if not math.isfinite(float(alpha)):
                    raise ValueError("Nonfinite native LoRA alpha")
                tensors[stem+".alpha"]=torch.tensor(float(alpha),dtype=torch.float32)
            accepted.append(key)
        if tensors and strength_patch!=0:
            group=(uuid.uuid4().hex,float(strength_patch),tensors)
            self.set_attachments(KEY,(self.get_attachment(KEY) or ())+(group,))
            self.patches_uuid=uuid.uuid4()
        return accepted

def signature(patcher):
    return patcher.model.native_source,tuple(g[0] for g in patcher.get_attachment(KEY) or ())

@contextlib.contextmanager
def effective_source(patcher):
    dit,loras=patcher.model.native_source
    groups=patcher.get_attachment(KEY) or ()
    if not groups:
        yield dit,loras
        return
    with tempfile.TemporaryDirectory(prefix="anima-metal-loras-") as d:
        extra=[]
        for i,(_,strength,tensors) in enumerate(groups):
            path=Path(d)/f"{i}.safetensors"
            save_file({k:v.detach().cpu().contiguous().clone() for k,v in tensors.items()},str(path))
            extra.append((str(path),strength))
        yield dit,loras+tuple(extra)
