"""QLoRA fine-tune of Qwen3-4B-Instruct-2507 on the agriculture mix.

Sized for an RTX 3050 6 GB + ~7 GB system RAM: 4-bit base weights,
LoRA on all linear layers, gradient checkpointing, 8-bit paged optimizer.
Run:  .venv\\Scripts\\python.exe train.py   (add --max_steps 20 for a smoke test)
"""
import argparse

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

BASE = "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit"  # pre-quantized: small download, low RAM at load

p = argparse.ArgumentParser()
p.add_argument("--max_steps", type=int, default=-1)
p.add_argument("--epochs", type=float, default=1.0)
p.add_argument("--max_len", type=int, default=768)
p.add_argument("--out", default="out/agri-qwen3-4b-lora")
p.add_argument("--bs", type=int, default=2, help="per-device batch size")
p.add_argument("--accum", type=int, default=8, help="gradient accumulation steps")
p.add_argument("--no_gc", action="store_true", help="disable gradient checkpointing (faster, more VRAM)")
p.add_argument("--train", default="data/train.jsonl")
p.add_argument("--eval", default="data/eval.jsonl")
p.add_argument("--init_adapter", default=None, help="continue training this LoRA adapter (e.g. v1) instead of a new one")
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--eval_steps", type=int, default=200)
args = p.parse_args()

# Plain ChatML, same as Qwen3-4B-Instruct-2507 / Ollama. Unsloth's copy of the template inserts an empty
# <think></think> block before every assistant answer, which v1 learned to print; this removes it.
CHATML = (
    "{%- for m in messages %}{{- '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>\\n' }}{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"
)
tok = AutoTokenizer.from_pretrained(BASE)
tok.chat_template = CHATML
model = AutoModelForCausalLM.from_pretrained(
    BASE,
    device_map={"": 0},
    dtype=torch.float16,   # RTX 30-series supports bf16 too, but fp16 matches the 4-bit compute dtype
    low_cpu_mem_usage=True,
    attn_implementation="sdpa",
)
model.config.use_cache = False

ds = load_dataset("json", data_files={"train": args.train, "eval": args.eval})
ds = ds.remove_columns(["source"])

lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

cfg = SFTConfig(
    output_dir=args.out,
    num_train_epochs=args.epochs,
    max_steps=args.max_steps,
    per_device_train_batch_size=args.bs,
    gradient_accumulation_steps=args.accum,  # effective batch = bs * accum
    per_device_eval_batch_size=2,
    learning_rate=args.lr,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    optim="paged_adamw_8bit",
    fp16=True,
    gradient_checkpointing=not args.no_gc,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    max_length=args.max_len,
    completion_only_loss=True,           # learn only the assistant answers
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=args.eval_steps,
    save_strategy="steps",
    save_steps=args.eval_steps,
    save_total_limit=2,
    report_to="none",
    dataloader_num_workers=0,            # Windows-safe
)

if args.init_adapter:
    from peft import PeftModel, prepare_model_for_kbit_training
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=not args.no_gc)
    model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    peft_cfg = None
else:
    peft_cfg = lora

trainer = SFTTrainer(
    model=model, args=cfg, processing_class=tok,
    train_dataset=ds["train"], eval_dataset=ds["eval"], peft_config=peft_cfg,
)
trainer.model.print_trainable_parameters()
import glob, os
has_ckpt = bool(glob.glob(os.path.join(args.out, "checkpoint-*")))
if has_ckpt:
    print("resuming from latest checkpoint in", args.out)
trainer.train(resume_from_checkpoint=has_ckpt or None)
trainer.save_model(args.out)
tok.save_pretrained(args.out)
print("saved adapter to", args.out)
