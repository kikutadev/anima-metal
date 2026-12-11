"""ComfyUI node contracts; native model execution stays in client.py."""
import folder_paths
import comfy.model_management as model_management
from comfy.utils import ProgressBar
from . import client, native_model

def _signature(kind, name):
    return client.file_signature(folder_paths.get_full_path_or_raise(kind,name))

class AnimaMetalModel:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"dit":(folder_paths.get_filename_list("diffusion_models"),)},
                "optional":{"loras":("ANIMA_METAL_LORAS",)}}
    RETURN_TYPES=("MODEL",)
    FUNCTION="load"
    CATEGORY="Anima Metal"
    @classmethod
    def IS_CHANGED(cls,dit,**kwargs):
        return (_signature("diffusion_models",dit),client.file_signature(client.binary()))
    def load(self,dit,loras=()):
        return (native_model.load_model(folder_paths.get_full_path_or_raise("diffusion_models",dit),loras),)

class AnimaMetalTextEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"model":("MODEL",),"qwen":(folder_paths.get_filename_list("text_encoders"),),
                           "text":("STRING",{"multiline":True,"default":""})}}
    RETURN_TYPES=("CONDITIONING",)
    FUNCTION="encode"
    CATEGORY="Anima Metal"
    @classmethod
    def IS_CHANGED(cls,qwen,**kwargs):
        return (_signature("text_encoders",qwen),*(client.file_signature(p) for p in client.engine()))
    def encode(self,model,qwen,text):
        return (native_model.encode(model,folder_paths.get_full_path_or_raise("text_encoders",qwen),text),)


class AnimaMetalLoRA:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"lora_name": (folder_paths.get_filename_list("loras"),),
                             "strength": ("FLOAT", {"default": 0.8, "min": -4., "max": 4., "step": 0.05})},
                "optional": {"previous": ("ANIMA_METAL_LORAS",)}}
    RETURN_TYPES = ("ANIMA_METAL_LORAS",)
    FUNCTION = "append"
    CATEGORY = "Anima Metal"
    @classmethod
    def IS_CHANGED(cls,lora_name,**kwargs):
        return _signature("loras",lora_name)
    def append(self, lora_name, strength, previous=()):
        return ((*previous, (folder_paths.get_full_path_or_raise("loras", lora_name), strength)),)

class AnimaMetalGenerate:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "dit": (folder_paths.get_filename_list("diffusion_models"),),
            "qwen": (folder_paths.get_filename_list("text_encoders"),),
            "vae": (folder_paths.get_filename_list("vae"),),
            "positive": ("STRING", {"multiline": True, "default": "1girl, solo, illustration"}),
            "negative": ("STRING", {"multiline": True, "default": "low quality, blurry"}),
            "width": ("INT", {"default": 768, "min": 16, "max": 4096, "step": 16}),
            "height": ("INT", {"default": 1024, "min": 16, "max": 4096, "step": 16}),
            "steps": ("INT", {"default": 30, "min": 1, "max": 100}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 2**64-1}),
            "cfg": ("FLOAT", {"default": 4.5, "min": 1., "max": 30., "step": 0.1}),
            "sampler": (["er_sde", "euler"],),
            "batch_count": ("INT", {"default": 1, "min": 1, "max": 32})},
            "optional": {"loras": ("ANIMA_METAL_LORAS",)}}
    RETURN_TYPES = ("IMAGE", "LATENT")
    RETURN_NAMES = ("image", "latent")
    FUNCTION = "generate"
    CATEGORY = "Anima Metal"
    @classmethod
    def IS_CHANGED(cls,dit,qwen,vae,**kwargs):
        return (_signature("diffusion_models",dit),_signature("text_encoders",qwen),
                _signature("vae",vae),*(client.file_signature(p) for p in client.engine()))
    def generate(self, dit, qwen, vae, positive, negative, width, height, steps, seed, cfg, sampler, batch_count, loras=()):
        dit, qwen, vae = (folder_paths.get_full_path_or_raise(k, v) for k,v in
                          [("diffusion_models", dit),("text_encoders", qwen),("vae", vae)])
        client.validate(width,height,steps,seed,cfg,sampler,batch_count,loras)
        model_management.unload_all_models()
        model_management.soft_empty_cache()
        bar = ProgressBar(steps*batch_count)
        return client.generate(qwen,dit,vae,positive,negative,width,height,steps,seed,cfg,sampler,batch_count,loras,
                                model_management.throw_exception_if_processing_interrupted,bar.update_absolute)

class NativeDecodeVAE:
    def __init__(self,path):
        self.path=str(path)
        self.signature=(client.file_signature(path),client.file_signature(client.binary()))

    def decode(self,samples):
        if self.signature!=(client.file_signature(self.path),client.file_signature(client.binary())):
            raise ValueError("Anima VAE files changed; reload VAE")
        model_management.unload_all_models()
        model_management.soft_empty_cache()
        bar=ProgressBar(samples.shape[0])
        return client.decode_batch(self.path,samples,model_management.throw_exception_if_processing_interrupted,
                                   bar.update_absolute)

    def encode(self,*args,**kwargs):
        raise ValueError("Anima Metal VAE is decode-only")

    def decode_tiled(self,*args,**kwargs):
        raise ValueError("Use ordinary VAEDecode with Anima Metal VAE")

    def temporal_compression_decode(self):
        return 4

    def spacial_compression_decode(self):
        return 8


class AnimaMetalVAELoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"vae_name":(folder_paths.get_filename_list("vae"),)}}
    RETURN_TYPES=("VAE",)
    FUNCTION="load"
    CATEGORY="Anima Metal"
    @classmethod
    def IS_CHANGED(cls,vae_name,**kwargs):
        return (_signature("vae",vae_name),client.file_signature(client.binary()))
    def load(self,vae_name):
        return (NativeDecodeVAE(folder_paths.get_full_path_or_raise("vae",vae_name)),)
