from .nodes import AnimaMetalGenerate, AnimaMetalLoRA, AnimaMetalModel, AnimaMetalTextEncode, AnimaMetalVAELoader

NODE_CLASS_MAPPINGS = {"AnimaMetalGenerate": AnimaMetalGenerate, "AnimaMetalLoRA": AnimaMetalLoRA, "AnimaMetalModel": AnimaMetalModel, "AnimaMetalTextEncode": AnimaMetalTextEncode, "AnimaMetalVAELoader": AnimaMetalVAELoader}
NODE_DISPLAY_NAME_MAPPINGS = {"AnimaMetalGenerate": "Anima Metal Generate", "AnimaMetalLoRA": "Anima Metal LoRA", "AnimaMetalModel": "Anima Metal Model", "AnimaMetalTextEncode": "Anima Metal Text Encode", "AnimaMetalVAELoader": "Anima Metal VAE Loader (Decode Only)"}
