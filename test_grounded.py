"""Compare krishimitra:v2 alone vs grounded with crops.py facts (krishimitra.ask), via Ollama.

Usage: python test_grounded.py > results/test_grounded.md
"""
import json
import urllib.request

from krishimitra import MODEL, OLLAMA_URL, SYSTEM, ask

QUESTIONS = [
    "What type of soil is best for growing cotton?",
    "Which crops should I grow in the Rabi season in Punjab?",
    "काली मिट्टी में खरीफ के मौसम में कौन सी फसल उगानी चाहिए?",
    "गेहूं की बुवाई का सही समय क्या है?",
    "Bhai, meri zameen ki mitti sandy hai, kaunsi fasal lagaun?",
    "Kharif season mein dhaan ki kheti kab shuru karni chahiye?",
    "My field has red soil and I have little water. What can I plant this monsoon?",
    "क्या मैं गेहूं खरीफ में लगा सकता हूँ?",
    "Mere paas domat mitti hai, rabi mein kya lagana sahi rahega?",
    "How do I control aphids in mustard?",
    "chane ki buvai kab karein aur kis mitti mein?",
    "Can I grow potato in summer?",
]


def plain(q):
    body = json.dumps({"model": MODEL, "stream": False, "options": {"temperature": 0.2},
                       "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]}).encode()
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["message"]["content"].strip()


if __name__ == "__main__":
    for q in QUESTIONS:
        print(f"## Q: {q}\n\n**v2 alone:**\n{plain(q)}\n\n**v2 + crops.py facts:**\n{ask(q)}\n\n---\n", flush=True)
