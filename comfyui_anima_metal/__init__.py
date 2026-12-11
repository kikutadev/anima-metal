from .nodes import AnimaMetalGenerate, AnimaMetalLoRA, AnimaMetalModel, AnimaMetalTextEncode

NODE_CLASS_MAPPINGS = {"AnimaMetalGenerate": AnimaMetalGenerate, "AnimaMetalLoRA": AnimaMetalLoRA, "AnimaMetalModel": AnimaMetalModel, "AnimaMetalTextEncode": AnimaMetalTextEncode}
NODE_DISPLAY_NAME_MAPPINGS = {"AnimaMetalGenerate": "Anima Metal Generate", "AnimaMetalLoRA": "Anima Metal LoRA", "AnimaMetalModel": "Anima Metal Model", "AnimaMetalTextEncode": "Anima Metal Text Encode"}
