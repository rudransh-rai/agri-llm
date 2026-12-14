"""Ask several adapters (and optionally the base model) the same questions, side by side.

Run:  .venv\\Scripts\\python.exe -X utf8 test_model.py --adapters out/agri-qwen3-4b-lora out/agri-qwen3-4b-lora-v2 > logs\\test.md
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit"
SYSTEM = (
    "You are KrishiMitra, a helpful agriculture assistant for farmers. "
    "Answer clearly and practically. Reply in the same language and style as the user: "
    "English, Hindi, or Hinglish (Hindi written in Roman script)."
)
QUESTIONS = [
    # the six v1 was tested on
    "What type of soil is best for growing cotton?",
    "Which crops should I grow in the Rabi season in Punjab?",
    "काली मिट्टी में खरीफ के मौसम में कौन सी फसल उगानी चाहिए?",
    "गेहूं की बुवाई का सही समय क्या है?",
    "Bhai, meri zameen ki mitti sandy hai, kaunsi fasal lagaun?",
    "Kharif season mein dhaan ki kheti kab shuru karni chahiye?",
    # new, phrased differently from the training templates
    "My field has red soil and I have little water. What can I plant this monsoon?",
    "क्या मैं गेहूं खरीफ में लगा सकता हूँ?",
    "Mere paas domat mitti hai, rabi mein kya lagana sahi rahega?",
    "How do I control aphids in mustard?",  # general knowledge, outside the crop table
]

p = argparse.ArgumentParser()
p.add_argument("--adapters", nargs="+", required=True)
p.add_argument("--with_base", action="store_true")
args = p.parse_args()

base = AutoModelForCausalLM.from_pretrained(BASE, device_map={"": 0}, dtype=torch.float16, low_cpu_mem_usage=True)
names = [f"v{i + 1}" if len(args.adapters) > 1 else "fine-tuned" for i in range(len(args.adapters))]
model = PeftModel.from_pretrained(base, args.adapters[0], adapter_name=names[0])
for n, path in zip(names[1:], args.adapters[1:]):
    model.load_adapter(path, adapter_name=n)
toks = {n: AutoTokenizer.from_pretrained(path) for n, path in zip(names, args.adapters)}
model.eval()


def ask(q, name):
    tok = toks.get(name, toks[names[-1]])
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(0)
    with torch.no_grad():
        if name == "base":
            with model.disable_adapter():
                out = model.generate(ids, max_new_tokens=220, do_sample=False, repetition_penalty=1.1)
        else:
            model.set_adapter(name)
            out = model.generate(ids, max_new_tokens=220, do_sample=False, repetition_penalty=1.1)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


for q in QUESTIONS:
    print(f"## Q: {q}\n")
    for n in names + (["base"] if args.with_base else []):
        print(f"**{n}:**\n{ask(q, n)}\n")
    print("---\n", flush=True)
