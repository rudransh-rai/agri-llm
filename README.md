# agri-llm - KrishiMitra

QLoRA fine-tune of **Qwen3-4B-Instruct-2507** into an agriculture assistant that answers in
**English, Hindi and Hinglish**, sized to train on an RTX 3050 6 GB laptop GPU and serve locally through Ollama.

## Data (downloaded from Hugging Face, not committed)

| Source | Language | Used |
|---|---|---|
| [KisanVaani/agriculture-qa-english-only](https://huggingface.co/datasets/KisanVaani/agriculture-qa-english-only) | English | ~2,100 (rest are duplicates) |
| [argilla/farming](https://huggingface.co/datasets/argilla/farming) | English (detailed) | all (~1.7k) |
| [me-nabi/hindikrishi-farmer-advisory-dataset](https://huggingface.co/datasets/me-nabi/hindikrishi-farmer-advisory-dataset) | Hindi | 3,500 |
| [DSMJ910/hinglish-instruct-10k](https://huggingface.co/datasets/DSMJ910/hinglish-instruct-10k) | Hinglish (general chat, for style) | 2,500 |

Raw parquet files go in `data/raw/`.

## Steps

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe prepare.py              # -> data/train.jsonl, data/eval.jsonl
.venv\Scripts\python.exe train.py --max_steps 20 # smoke test
.venv\Scripts\python.exe train.py                # full run -> out/agri-qwen3-4b-lora
```

## Status

- [x] Datasets selected and downloaded
- [x] Data prep and training scripts
- [x] Training environment verified (torch 2.6 cu124, transformers 4.57, peft 0.22, trl 1.20)
- [x] Smoke test: 20 steps OK, loss 1.31 -> 1.02, ~55 s/step at batch 2x8, 5.7/6 GB VRAM, adapter 126 MB
- [x] Full fine-tune: 598 steps (1 epoch) in 7.4 h; train loss 1.31 -> ~0.72; eval loss 0.930 (step 200) -> 0.878 (step 400), eval token accuracy 75.6% -> 76.5%. Adapter: out/agri-qwen3-4b-lora (126 MB)

Speed on RTX 3050 6 GB (effective batch 16): batch 2x8 ~55 s/step at 5.7 GB; batch 1x16 ~55 s/step at 4.3 GB
(GPU-compute bound, not memory); without gradient checkpointing -> out of memory. Full 9.5k examples ~ 9 h.
- [ ] Export LoRA to GGUF, serve with Ollama (OpenAI-compatible API on `localhost:11434`)

## Prepared data

9,561 train / 200 eval examples: Hindi 3,419, Hinglish 2,456, KisanVaani 2,034, argilla 1,652.
