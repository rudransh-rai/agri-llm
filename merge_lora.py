"""Merge a LoRA adapter into the full-precision base model, one tensor at a time.

Low-memory: never holds the whole model in RAM (works on a 7 GB RAM PC). For each weight
W that has a LoRA pair (A, B):  W' = W + (alpha / r) * B @ A.  Output is a normal Hugging Face
model folder that convert_hf_to_gguf.py, vLLM, TGI, etc. can load.

Run:  .venv\\Scripts\\python.exe merge_lora.py --adapter out/agri-qwen3-4b-lora-v2 --out out/merged-v2
"""
import argparse
import json
import os
import shutil

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

p = argparse.ArgumentParser()
p.add_argument("--base", default="Qwen/Qwen3-4B-Instruct-2507")
p.add_argument("--adapter", required=True)
p.add_argument("--out", required=True)
args = p.parse_args()

base_dir = snapshot_download(args.base, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "merges.txt", "vocab.json"])
cfg = json.load(open(os.path.join(args.adapter, "adapter_config.json")))
scale = cfg["lora_alpha"] / cfg["r"]
dev = "cuda" if torch.cuda.is_available() else "cpu"

# Load the (small) adapter fully: key "base_model.model.<module>.lora_A.weight" -> module name "<module>"
lora = {}
with safe_open(os.path.join(args.adapter, "adapter_model.safetensors"), "pt") as f:
    for k in f.keys():
        mod = k.replace("base_model.model.", "", 1)
        part = "A" if ".lora_A." in mod else "B"
        mod = mod.split(".lora_")[0]
        lora.setdefault(mod, {})[part] = f.get_tensor(k)
print(f"adapter: {len(lora)} LoRA modules, scale {scale}")

os.makedirs(args.out, exist_ok=True)
merged = 0
shards = sorted(x for x in os.listdir(base_dir) if x.endswith(".safetensors"))
for shard in shards:
    out = {}
    with safe_open(os.path.join(base_dir, shard), "pt") as f:
        meta = f.metadata()
        for k in f.keys():
            t = f.get_tensor(k)
            mod = k[: -len(".weight")] if k.endswith(".weight") else None
            if mod in lora:
                a = lora[mod]["A"].to(dev, torch.float32)
                b = lora[mod]["B"].to(dev, torch.float32)
                t = (t.to(dev, torch.float32) + scale * (b @ a)).to(t.dtype).cpu()
                merged += 1
            out[k] = t.contiguous()
    save_file(out, os.path.join(args.out, shard), metadata=meta or {"format": "pt"})
    print(f"wrote {shard} ({len(out)} tensors)")
    del out

if merged != len(lora):
    raise SystemExit(f"only merged {merged}/{len(lora)} LoRA modules - key names did not match")

for name in os.listdir(base_dir):
    if not name.endswith(".safetensors"):
        shutil.copy(os.path.join(base_dir, name), os.path.join(args.out, name))
print(f"merged {merged} modules into {args.out}")
