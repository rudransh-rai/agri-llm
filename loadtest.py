"""Measure how the KrishiMitra API copes with simultaneous users.

Usage: python loadtest.py [--url http://127.0.0.1:8000] [--levels 1 2 4 8]
Reads the API key from .env. Each "user" sends one question at the same moment; we record how long each waits.
"""
import argparse
import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

QUESTIONS = ["gehun kab boyein?", "Which crops suit black soil in kharif?", "आलू कितने दिन में तैयार होता है?",
             "Can I grow rice in summer?", "Moongfali ke liye kaunsi mitti sahi hai?", "सरसों की बुवाई कब करें?",
             "What should I plant in zaid with loamy soil?", "Bhai, laal mitti mein kya lagaun?"]


def key():
    for line in Path(__file__).with_name(".env").read_text(encoding="utf-8").splitlines():
        if line.startswith("KRISHIMITRA_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("no KRISHIMITRA_API_KEY in .env")


def one(url, k, q):
    t = time.time()
    req = urllib.request.Request(f"{url}/ask", json.dumps({"question": q}).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {k}"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            ok = r.status == 200 and bool(json.load(r).get("answer"))
    except Exception:
        ok = False
    return time.time() - t, ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2, 4, 8])
    a = ap.parse_args()
    k = key()
    print("| users at once | all OK | fastest wait | average wait | slowest wait | answers/min |")
    print("|---|---|---|---|---|---|")
    for n in a.levels:
        t0 = time.time()
        with ThreadPoolExecutor(n) as ex:
            res = list(ex.map(lambda i: one(a.url, k, QUESTIONS[i % len(QUESTIONS)]), range(n)))
        wall = time.time() - t0
        waits = [w for w, _ in res]
        print(f"| {n} | {sum(ok for _, ok in res)}/{n} | {min(waits):.1f} s | {statistics.mean(waits):.1f} s | "
              f"{max(waits):.1f} s | {n / wall * 60:.1f} |", flush=True)
