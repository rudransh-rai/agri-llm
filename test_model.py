"""Ask the base model and the fine-tuned model the same questions, side by side.

Run:  .venv\\Scripts\\python.exe -X utf8 test_model.py  > logs\\test.md
"""
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit"
ADAPTER = "out/agri-qwen3-4b-lora"
SYSTEM = (
    "You are KrishiMitra, a helpful agriculture assistant for farmers. "
    "Answer clearly and practically. Reply in the same language and style as the user: "
    "English, Hindi, or Hinglish (Hindi written in Roman script)."
)
QUESTIONS = [
    "What type of soil is best for growing cotton?",
    "Which crops should I grow in the Rabi season in Punjab?",
    "काली मिट्टी में खरीफ के मौसम में कौन सी फसल उगानी चाहिए?",
    "गेहूं की बुवाई का सही समय क्या है?",
    "Bhai, meri zameen ki mitti sandy hai, kaunsi fasal lagaun?",
    "Kharif season mein dhaan ki kheti kab shuru karni chahiye?",
]

tok = AutoTokenizer.from_pretrained(ADAPTER)
base = AutoModelForCausalLM.from_pretrained(BASE, device_map={"": 0}, dtype=torch.float16, low_cpu_mem_usage=True)
model = PeftModel.from_pretrained(base, ADAPTER)
model.eval()


def ask(q, use_adapter):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(0)
    with torch.no_grad():
        if use_adapter:
            out = model.generate(ids, max_new_tokens=220, do_sample=False, repetition_penalty=1.1)
        else:
            with model.disable_adapter():
                out = model.generate(ids, max_new_tokens=220, do_sample=False, repetition_penalty=1.1)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


for q in QUESTIONS:
    print(f"## Q: {q}\n")
    print(f"**Fine-tuned:**\n{ask(q, True)}\n")
    print(f"**Base Qwen3-4B:**\n{ask(q, False)}\n")
    print("---\n", flush=True)
