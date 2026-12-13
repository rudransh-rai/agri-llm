# agri-llm — KrishiMitra

QLoRA fine-tune of **Qwen3-4B-Instruct-2507** into an agriculture assistant that answers in
**English, Hindi and Hinglish**, sized to train on an RTX 3050 6 GB laptop GPU and serve locally through Ollama.

## Data (downloaded from Hugging Face, not committed)

| Source | Language | Used |
|---|---|---|
| [KisanVaani/agriculture-qa-english-only](https://huggingface.co/datasets/KisanVaani/agriculture-qa-english-only) | English | 4,500 |
| [argilla/farming](https://huggingface.co/datasets/argilla/farming) | English (detailed) | all (~1.7k) |
| [me-nabi/hindikrishi-farmer-advisory-dataset](https://huggingface.co/datasets/me-nabi/hindikrishi-farmer-advisory-dataset) | Hindi | 3,500 |
| [DSMJ910/hinglish-instruct-10k](https://huggingface.co/datasets/DSMJ910/hinglish-instruct-10k) | Hinglish (general chat, for style) | 2,500 |

Raw parquet files go in `data/raw/`.

## Steps

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\python.exe -m pip install "transformers>=4.51,<5" peft trl accelerate bitsandbytes datasets pandas pyarrow
.venv\Scripts\python.exe prepare.py              # -> data/train.jsonl, data/eval.jsonl
.venv\Scripts\python.exe train.py --max_steps 20 # smoke test
.venv\Scripts\python.exe train.py                # full run -> out/agri-qwen3-4b-lora
```

## Status

- [x] Datasets selected and downloaded
- [x] Data prep and training scripts
- [ ] Training environment verified
- [ ] Smoke test
- [ ] Full fine-tune
- [ ] Export LoRA to GGUF, serve with Ollama (OpenAI-compatible API on `localhost:11434`)
