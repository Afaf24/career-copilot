"""Merge the trained LoRA adapter into the base model and convert it to GGUF (Q8_0) for Ollama.

Run on Linux or Google Colab (about 8 GB of RAM needed):
    pip install -q peft transformers torch gguf sentencepiece protobuf
    python merge_and_convert.py <folder containing adapter_config.json>
Then copy the GGUF file to the laptop and register it:
    ollama create career-copilot-ft -f finetune/model/Modelfile
"""
import glob
import json
import os
import shutil
import subprocess
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

adapter = sys.argv[1] if len(sys.argv) > 1 else None
if adapter is None:
    hits = [os.path.dirname(h) for h in glob.glob("/content/**/adapter_config.json", recursive=True)]
    adapter = hits[0] if hits else None
if adapter is None or not os.path.exists(os.path.join(adapter, "adapter_config.json")):
    raise SystemExit("Pass the folder that contains adapter_config.json")

cfg = json.load(open(os.path.join(adapter, "adapter_config.json")))
base_name = cfg["base_model_name_or_path"]
print("adapter:", adapter, "| base model:", base_name, "| LoRA rank:", cfg.get("r"))

use_cuda = torch.cuda.is_available()
base = AutoModelForCausalLM.from_pretrained(
    base_name,
    torch_dtype=torch.float16 if use_cuda else torch.float32,
    device_map={"": 0} if use_cuda else None,
)
model = PeftModel.from_pretrained(base, adapter).merge_and_unload().to(torch.float16)

merged = "merged_model"
shutil.rmtree(merged, ignore_errors=True)
model.save_pretrained(merged, safe_serialization=True)
AutoTokenizer.from_pretrained(base_name).save_pretrained(merged)

if not os.path.exists("llama.cpp"):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", "llama.cpp"], check=True)
out = "career-copilot-q8.gguf"
subprocess.run([sys.executable, "llama.cpp/convert_hf_to_gguf.py", merged, "--outfile", out, "--outtype", "q8_0"], check=True)
print("done:", out, round(os.path.getsize(out) / 1e6), "MB")
