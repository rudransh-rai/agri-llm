"""Build the v2 training mix: crop/soil/season Q&A + a replay sample of the v1 data.

- data/crops_v2.jsonl (from gen_crop_data.py) is the new focus.
- A smaller sample of v1 data is replayed so the model keeps its general farming knowledge.
- The templated Hindi ending "contact your nearest KVK" is removed from most replayed answers.
Writes data/train_v2.jsonl and data/eval_v2.jsonl.
"""
import json
import random
import re

random.seed(7)

REPLAY = {"kisanvaani": 300, "argilla": 300, "hindikrishi": 450, "hinglish": 350}
KEEP_KVK = 0.1  # keep the KVK line in only 10% of Hindi answers

KVK = re.compile(r"\s*[^।.!?]*(KVK|कृषि विज्ञान केंद्र|कृषि विभाग|नजदीकी|निकटतम)[^।.!?]*(संपर्क|सलाह)[^।.!?]*[।.!?]?\s*$")


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


crops = load("data/crops_v2.jsonl")
v1 = load("data/train.jsonl")

replay, trimmed = [], 0
for src, n in REPLAY.items():
    pool = [r for r in v1 if r["source"] == src]
    random.shuffle(pool)
    for r in pool[:n]:
        a = r["completion"][0]["content"]
        if src == "hindikrishi" and random.random() > KEEP_KVK:
            new = KVK.sub("", a).strip()
            if new != a and len(new) > 20:
                r["completion"][0]["content"] = new
                trimmed += 1
        replay.append(r)

random.shuffle(crops)
eval_rows = crops[:60] + replay[:40]
train_rows = crops[60:] + replay[40:]
random.shuffle(train_rows)

for path, rows in (("data/train_v2.jsonl", train_rows), ("data/eval_v2.jsonl", eval_rows)):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            r = {k: v for k, v in r.items() if k in ("source", "prompt", "completion")}
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {path}: {len(rows)}")
print(f"crops_v2: {len(crops)}  replay: {len(replay)}  KVK endings removed: {trimmed}")
