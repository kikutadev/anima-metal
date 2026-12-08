"""Optional one-time conversion of the official T5 tokenizer; not used by inference."""
import argparse
from pathlib import Path
from transformers import T5Tokenizer
p = argparse.ArgumentParser()
p.add_argument("snapshot", type=Path, help="Local google/t5-v1_1-xxl tokenizer snapshot")
p.add_argument("output", type=Path)
a = p.parse_args()
a.output.parent.mkdir(parents=True, exist_ok=True)
T5Tokenizer.from_pretrained(str(a.snapshot), local_files_only=True).backend_tokenizer.save(str(a.output))
