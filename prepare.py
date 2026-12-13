"""Build a mixed English / Hindi / Hinglish agriculture chat dataset.

Reads parquet files from data/raw, writes data/train.jsonl and data/eval.jsonl
in TRL's conversational prompt/completion format.
"""
import glob
import json
import random
import re

import pandas as pd

random.seed(42)

SYSTEM = (
    "You are KrishiMitra, a helpful agriculture assistant for farmers. "
    "Answer clearly and practically. Reply in the same language and style as the user: "
    "English, Hindi, or Hinglish (Hindi written in Roman script)."
)

# How many examples to take from each source (None = all).
TAKE = {
    "kisanvaani": 4500,   # English agri Q&A (short answers)
    "argilla": None,      # English agri Q&A (long, detailed answers)
    "hindikrishi": 3500,  # Hindi agri advisory
    "hinglish": 2500,     # Hinglish general chat, teaches the Roman-Hindi style
}


def load(prefix):
    files = sorted(glob.glob(f"data/raw/{prefix}_*.parquet"))
    if not files:
        raise SystemExit(f"missing parquet for {prefix}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def clean(s):
    if not isinstance(s, str):
        return ""
    return re.sub(r"[ \t]+", " ", s).strip()


def pairs_from(df, q_col, a_col, extra_q=None):
    out = []
    for _, r in df.iterrows():
        q = clean(r[q_col])
        if extra_q and clean(r.get(extra_q, "")):
            q = f"{q}\n\n{clean(r[extra_q])}"
        a = clean(r[a_col])
        if len(q) >= 8 and len(a) >= 15:
            out.append((q, a))
    return out


def dedupe(pairs):
    seen, out = set(), []
    for q, a in pairs:
        k = q.lower()
        if k not in seen:
            seen.add(k)
            out.append((q, a))
    return out


def take(pairs, n):
    random.shuffle(pairs)
    return pairs if n is None else pairs[:n]


sources = {
    "kisanvaani": pairs_from(load("KisanVaani_agriculture-qa-english-only"), "question", "answers"),
    "argilla": pairs_from(load("argilla_farming"), "instruction", "response"),
    "hindikrishi": pairs_from(load("me-nabi_hindikrishi-farmer-advisory-dataset"), "instruction", "output", extra_q="input"),
    "hinglish": pairs_from(load("DSMJ910_hinglish-instruct-10k"), "user_message", "assistant_response"),
}

rows = []
for name, pairs in sources.items():
    pairs = take(dedupe(pairs), TAKE[name])
    print(f"{name:12s} {len(pairs):6d}")
    for q, a in pairs:
        rows.append({
            "source": name,
            "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
            "completion": [{"role": "assistant", "content": a}],
        })

random.shuffle(rows)
n_eval = max(200, len(rows) // 50)
for path, part in (("data/eval.jsonl", rows[:n_eval]), ("data/train.jsonl", rows[n_eval:])):
    with open(path, "w", encoding="utf-8") as f:
        for r in part:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {path}: {len(part)}")
