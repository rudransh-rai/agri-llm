# agri-llm - KrishiMitra

QLoRA fine-tune of **Qwen3-4B-Instruct-2507** into an agriculture assistant that answers in
**English, Hindi and Hinglish**, sized to train on an RTX 3050 6 GB laptop GPU and serve locally through Ollama.

## Data (downloaded from Hugging Face; raw copies in `data/raw`)

| Source | Language | Used |
|---|---|---|
| [KisanVaani/agriculture-qa-english-only](https://huggingface.co/datasets/KisanVaani/agriculture-qa-english-only) | English | ~2,100 (rest are duplicates) |
| [argilla/farming](https://huggingface.co/datasets/argilla/farming) | English (detailed) | all (~1.7k) |
| [me-nabi/hindikrishi-farmer-advisory-dataset](https://huggingface.co/datasets/me-nabi/hindikrishi-farmer-advisory-dataset) | Hindi | 3,500 |
| [DSMJ910/hinglish-instruct-10k](https://huggingface.co/datasets/DSMJ910/hinglish-instruct-10k) | Hinglish (general chat, for style) | 2,500 |

Raw parquet files go in `data/raw/`. `argilla/farming` declares no license, so its raw file is not included here; download it from the link above.

## Steps

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe prepare.py              # -> data/train.jsonl, data/eval.jsonl
.venv\Scripts\python.exe train.py --max_steps 20 # smoke test
.venv\Scripts\python.exe train.py                # full run -> out/agri-qwen3-4b-lora
```

## Using it in your app

1. Ollama must be running with `krishimitra:v2` (`ollama create krishimitra:v2 -f Modelfile`).
2. Start the API (optional key for when it is exposed beyond your PC):

```powershell
$env:KRISHIMITRA_API_KEY = "choose-a-long-random-secret"   # optional
.venv\Scripts\python.exe server.py --port 8000
```

3. Call it like OpenAI:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="choose-a-long-random-secret")
r = client.chat.completions.create(model="krishimitra", messages=[{"role": "user", "content": "gehun kab boyein?"}])
print(r.choices[0].message.content)
```

**Test chat UI:** `.venv\Scripts\streamlit run chat_app.py`, then open http://localhost:8501 (set the API URL and key in the sidebar; the key is read from `.env` if present).

**Google Colab (T4 GPU):** open [colab/krishimitra_colab.ipynb](https://colab.research.google.com/github/rudransh-rai/agri-llm/blob/main/colab/krishimitra_colab.ipynb), pick a T4 runtime, Run all. Tested 2026-12-20: setup ~6 min, answers in 1-2 s (vs 6-12 s on the RTX 3050 laptop).

**From your PC (free):** [deploy/local/README.md](deploy/local/README.md): Cloudflare quick tunnel, public HTTPS, API key.
**Cloud GPU:** [deploy/gcp/README.md](deploy/gcp/README.md): Google Cloud VM with a T4 GPU, HTTPS, API key; one command.

or simply `POST /ask` with `{"question": "..."}` -> `{"answer": "...", "facts_used": true}`.

How grounding works: questions naming a crop, soil or season (and asking about timing, soil, water or what to grow) get verified facts from `crops.py` added to the prompt. Other questions (pests, fertilizer, general) go to the model as-is, so treat pesticide names and doses as unverified. To cover more crops, add rows to `CROPS` in `crops.py`; no retraining needed.

## Status

- [x] Datasets selected and downloaded
- [x] Data prep and training scripts
- [x] Training environment verified (torch 2.6 cu124, transformers 4.57, peft 0.22, trl 1.20)
- [x] Smoke test: 20 steps OK, loss 1.31 -> 1.02, ~55 s/step at batch 2x8, 5.7/6 GB VRAM, adapter 126 MB
- [x] Full fine-tune: 598 steps (1 epoch) in 7.4 h; train loss 1.31 -> ~0.72; eval loss 0.930 (step 200) -> 0.878 (step 400), eval token accuracy 75.6% -> 76.5%. Adapter: out/agri-qwen3-4b-lora (126 MB)

Speed on RTX 3050 6 GB (effective batch 16): batch 2x8 ~55 s/step at 5.7 GB; batch 1x16 ~55 s/step at 4.3 GB
(GPU-compute bound, not memory); without gradient checkpointing -> out of memory. Full 9.5k examples ~ 9 h.
- [x] v1 tested (`results/test_v1.md`): Hinglish style much better, but wrong sowing months/seasons on crop questions, "contact KVK" habit in Hindi, empty `<think></think>` prefix
- [x] v1 LoRA converted to GGUF (`out/agri-lora-f16.gguf`, 63 MB)
- [ ] Ollama: current Ollama no longer accepts LoRA `ADAPTER`s, so the adapter has to be merged into full fp16 weights and converted to GGUF
- [x] v2 data: `crops.py` reference table (34 crops, 7 soils, kharif/rabi/zaid) -> `gen_crop_data.py` -> 1,242 EN/HI/Hinglish Q&A incl. "can I grow X in Y?" corrections; `prepare_v2.py` mixes in 1,400 replayed v1 examples with KVK endings trimmed -> 2,542 train / 100 eval
- [x] Training fix: plain ChatML template (no empty think block); `train.py --init_adapter` continues from v1
- [x] v2 training: 159 steps in 2.0 h, train loss 0.95 -> ~0.60, eval loss 0.929 -> 0.785, eval token accuracy 76.4% -> 79.2%. Adapter: out/agri-qwen3-4b-lora-v2
- [x] v2 tested vs v1 (`results/test_v2.md`): no think tags or KVK endings; correct wheat/rice sowing months, cotton soils, Rabi crops in Punjab, "wheat in kharif? no". Still wrong on some soil+season combos (black soil kharif list, loamy soil for rabi) -> needs table grounding at inference or more data
- [x] `merge_lora.py`: low-RAM LoRA merge into fp16 shards (one tensor at a time)
- [x] v2 merged (`out/merged-v2`, fp16, 7.6 GB) -> GGUF q8_0 (`out/krishimitra-v2-q8_0.gguf`, 4.3 GB) -> Ollama `krishimitra:v2` via `Modelfile` (ChatML, temp 0.3). OpenAI-compatible API at `http://localhost:11434/v1/chat/completions`, ~8-14 s per answer on the RTX 3050
- [x] Everything in this repo: raw + processed data (`data/`), v1 and v2 adapters with checkpoints (`out/`, via Git LFS), logs, results
- [x] Full merged model (fp16 safetensors) + q8_0 GGUF + model card on Hugging Face (private): https://huggingface.co/Rudranxh/krishimitra-qwen3-4b
- [x] Grounded answers: `krishimitra.py` finds crops/soils/seasons/state/"little water" in EN/HI/Hinglish questions, adds the matching `crops.py` facts (in the user's language) to the prompt; `server.py` serves it as an OpenAI-compatible API. Test: `results/test_grounded.md` (all 12 crop answers now match the table; v2 alone got several wrong)

## v2

```powershell
.venv\Scripts\python.exe gen_crop_data.py
.venv\Scripts\python.exe prepare_v2.py
.venv\Scripts\python.exe train.py --train data/train_v2.jsonl --eval data/eval_v2.jsonl --init_adapter out/agri-qwen3-4b-lora --out out/agri-qwen3-4b-lora-v2 --bs 1 --accum 16 --lr 1e-4 --epochs 1 --eval_steps 50
```

`crops.py` can also be used directly by apps as a lookup table for crop / soil / season facts.

## Prepared data

9,561 train / 200 eval examples: Hindi 3,419, Hinglish 2,456, KisanVaani 2,034, argilla 1,652.
