"""KrishiMitra with grounded answers.

The fine-tuned model writes the answer, but crop facts (seasons, sowing/harvest months, soils, pH,
water, states) come from the verified table in crops.py. For each question we:
  1. find the crops, soils and seasons it mentions (English, Hindi or Hinglish names),
  2. pull the matching rows from crops.py into a short facts block,
  3. send facts + question to the model with an instruction to use only those facts.
Questions that mention no crop/soil/season (pests, fertilizer, general advice) go to the model as-is.

Usage:
  python krishimitra.py "gehun kab boyein?"          # one question, prints the answer
  python krishimitra.py --facts "black soil kharif"   # just show the facts that would be used
  from krishimitra import ask; ask("...")              # from your own code
"""
import argparse
import json
import os
import re
import urllib.request

from crops import CROPS, MONTHS_EN, MONTHS_HI, SEASONS, SOILS, STATES_HI, WATER

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MODEL = os.environ.get("KRISHIMITRA_MODEL", "krishimitra:v2")

SYSTEM = ("You are KrishiMitra, a helpful agriculture assistant for farmers. Answer clearly and practically. "
          "Reply in the same language and style as the user: English, Hindi, or Hinglish (Hindi written in Roman script).")

GROUNDING = ("\n\nVERIFIED FACTS for this question are listed below. Use them for every crop name, season, "
             "sowing/harvest month, soil, pH and water need you mention. Do not add crops, months or soils that are "
             "not in the facts, and do not contradict them. If the facts say a crop does not fit a soil or season, say "
             "so clearly and suggest the crops the facts list instead. Answer in 3-6 sentences, in the user's language.\n\n")

# ---------- name matching ----------
# Extra spellings people actually type, on top of the en/hi/hing names in crops.py.
EXTRA_CROP = {
    "rice": ["paddy", "chawal", "dhan", "dhaan", "chaawal", "चावल"],
    "wheat": ["gehu", "gehun", "gehoon", "genhu", "kanak", "गेहूँ", "गेंहू", "गेहू"],
    "maize": ["corn", "makai", "makka", "makke", "मकई", "मक्के"],
    "bajra": ["pearl millet", "bajri"],
    "jowar": ["sorghum", "jwar", "juar"],
    "ragi": ["finger millet", "mandua", "nachni", "मडुआ", "नाचनी"],
    "cotton": ["kapas", "narma"],
    "soybean": ["soya", "soyabean", "सोया"],
    "groundnut": ["peanut", "moongfali", "mungfali", "moongphali", "मूँगफली"],
    "arhar": ["tur", "toor", "tuar", "pigeon pea", "तूर", "तुअर"],
    "moong": ["mung", "green gram", "मूँग"],
    "urad": ["black gram", "udad", "उड़द", "उडद"],
    "til": ["sesame", "teel", "तील"],
    "sugarcane": ["ganna", "ikh", "ईख"],
    "jute": ["patsan", "पटसन"],
    "turmeric": ["haldi"],
    "chilli": ["chili", "mirchi", "mirch", "मिर्ची"],
    "okra": ["bhindi", "lady finger", "ladyfinger"],
    "barley": ["jau", "jaun"],
    "gram": ["chana", "chane", "chickpea", "channa", "chick pea", "चने"],
    "mustard": ["sarson", "sarso", "rai", "सरसो", "राई"],
    "lentil": ["masoor", "masur", "मसुर"],
    "pea": ["peas", "matar", "mattar"],
    "potato": ["aloo", "alu", "aaloo", "आलु"],
    "onion": ["pyaz", "pyaaz", "kanda", "प्याज़"],
    "garlic": ["lahsun", "lehsun", "lasun"],
    "coriander": ["dhaniya", "dhania", "धनियाँ"],
    "cumin": ["jeera", "jira", "zeera"],
    "linseed": ["alsi", "flax", "flaxseed", "tisi", "तीसी"],
    "watermelon": ["tarbooj", "tarbuj", "तरबुज"],
    "muskmelon": ["kharbooja", "kharbuja", "melon", "खरबुजा"],
    "cucumber": ["kheera", "khira", "खिरा"],
    "bottlegourd": ["lauki", "ghiya", "dudhi", "bottle gourd", "घिया"],
    "sunflower": ["surajmukhi"],
}
EXTRA_SOIL = {
    "alluvial": ["alluvial", "jalodh", "jaloḍh", "जलोढ़", "जलोढ", "kachhar", "कछार"],
    "black": ["black", "kaali", "kali", "regur", "काली", "रेगुर"],
    "red": ["red", "laal", "lal", "लाल"],
    "laterite": ["laterite", "लेटराइट"],
    "sandy": ["sandy", "sand", "retili", "reteli", "retil", "balui", "baloo", "रेतीली", "बलुई", "बालू", "रेत"],
    "loamy": ["loamy", "loam", "domat", "domet", "dumat", "दोमट"],
    "clayey": ["clay", "clayey", "chikni", "matiyar", "matiyaar", "चिकनी", "मटियार"],
}
EXTRA_SEASON = {
    "kharif": ["kharif", "khareef", "khareef", "monsoon", "barsaat", "barsat", "baarish", "खरीफ", "बरसात", "मानसून"],
    "rabi": ["rabi", "rabbi", "winter", "sardi", "sardiyon", "thand", "रबी", "सर्दी", "सर्दियों", "ठंड"],
    "zaid": ["zaid", "zayad", "jayad", "summer", "garmi", "garmiyon", "जायद", "ज़ायद", "गर्मी", "गर्मियों"],
}
# a soil word only counts as a soil if a soil word (mitti/soil/zameen) is near, e.g. "red soil", "kaali mitti"
SOIL_WORDS = r"(soil|mitti|mati|matti|zameen|jameen|land|मिट्टी|मिटटी|माटी|ज़मीन|जमीन)"


def _clean(name):
    """'arhar (pigeon pea / tur)' -> ['arhar', 'pigeon pea', 'tur']"""
    return [p.strip() for p in re.split(r"[()/]", name) if p.strip()]


def _pattern(words):
    alts = sorted({w.lower() for w in words}, key=len, reverse=True)
    latin = [re.escape(w) for w in alts if w.isascii()]
    deva = [re.escape(w) for w in alts if not w.isascii()]
    parts = []
    if latin:
        parts.append(r"\b(?:" + "|".join(latin) + r")s?\b")
    if deva:  # \b does not work with Devanagari matras; require no letter right before
        parts.append(r"(?<![\u0900-\u097F])(?:" + "|".join(deva) + r")")
    return re.compile("|".join(parts), re.I)


CROP_RX = {c["key"]: _pattern(_clean(c["en"]) + _clean(c["hi"]) + _clean(c["hing"]) + EXTRA_CROP.get(c["key"], []))
           for c in CROPS}
SEASON_RX = {k: _pattern(v) for k, v in EXTRA_SEASON.items()}
SOIL_RX = {k: re.compile("(?:" + _pattern(v).pattern + r")[\s\-]*(?:\w+\s+){0,1}" + SOIL_WORDS, re.I)
           for k, v in EXTRA_SOIL.items()}
SOIL_ONLY = {"alluvial", "laterite", "sandy", "loamy", "clayey"}  # these words mean soil even without "soil"
BY_KEY = {c["key"]: c for c in CROPS}


def find_entities(text):
    t = text.lower()
    crops = [k for k, rx in CROP_RX.items() if rx.search(t)]
    seasons = [k for k, rx in SEASON_RX.items() if rx.search(t)]
    soils = [k for k, rx in SOIL_RX.items() if rx.search(t)]
    soils += [k for k in SOIL_ONLY if k not in soils and _pattern(EXTRA_SOIL[k]).search(t)]
    # "chana" also says "gram"; "green gram" is moong, not chana
    if "moong" in crops and "gram" in crops and not re.search(r"\b(chana|channa|chickpea|चना)\b", t):
        crops.remove("gram")
    if "urad" in crops and "gram" in crops and not re.search(r"\b(chana|channa|chickpea|चना)\b", t):
        crops.remove("gram")
    return crops, soils, seasons


# ---------- facts (written in the user's language so the model copies correct names) ----------
LI = {"en": 0, "hi": 1, "hing": 2}


HING_WORDS = re.compile(
    r"\b(kya|hai|hain|ho|hota|hoti|mein|mai|me|kaun|kaunsi|konsi|kab|kaise|kyun|ki|ka|ke|ko|se|par|aur|nahi|"
    r"mitti|fasal|faslein|kheti|khet|zameen|paani|pani|lagaun|lagayein|lagana|lagaye|boyein|boye|bona|ugayein|ugaye|"
    r"buvai|katai|bhai|yaar|meri|mera|mere|kar|karein|karu|karna|chahiye|sakte|sakta|sahi|kis|paas|achha|accha|acchi)\b", re.I)
EN_WORDS = re.compile(r"\b(the|is|are|what|which|how|when|can|i|my|in|of|for|to|do|does|should|best|grow|soil|and)\b", re.I)


def detect_lang(text):
    if re.search(r"[\u0900-\u097F]", text):
        return "hi"
    h, e = len(HING_WORDS.findall(text)), len(EN_WORDS.findall(text))
    return "hing" if h and h >= e else "en"


def _months(rng, lang):
    a, b = rng
    m = MONTHS_HI if lang == "hi" else MONTHS_EN
    return f"{m[a-1]}–{m[b-1]}"


def crop_fact(c, lang):
    se = lambda k: SEASONS[k][lang]
    lines = [f"* {c[lang]}"]
    verb = "transplanting" if c["kind"] == "transplant" else "sowing"
    for s, rng in c["sow"].items():
        h = c["harvest"].get(s)
        lines.append(f"  - {se(s)}: {verb} {_months(rng, lang)}" + (f", harvest {_months(h, lang)}" if h else ""))
    other = [se(s) for s in ("kharif", "rabi", "zaid") if s not in c["sow"]]
    if other and c["key"] != "sugarcane":
        lines.append(f"  - NOT grown in: {', '.join(other)}")
    lines.append(f"  - duration: {c['days']}")
    lines.append(f"  - best soils: {', '.join(SOILS[s][lang] for s in c['soils'])}")
    lines.append(f"  - soil pH: {c['ph'][0]}–{c['ph'][1]}; water need: {WATER[c['water']][LI[lang]]}")
    lines.append(f"  - main states: {', '.join(STATES_HI[x] if lang == 'hi' else x for x in c['states'])}")
    lines.append(f"  - tip: {c['tip_' + lang]}")
    return "\n".join(lines)


LOW_WATER = re.compile(r"(little|less|low|no|scarce|limited)\s+(water|rain|irrigation)|\b(kam|thoda)\s+(paani|pani|barish|baarish)\b|कम\s*(पानी|बारिश)|सूखा|\bdry\b|\bsookha\b", re.I)
# a question that names only a crop gets table facts only if it is about timing/soil/season/water/where/duration
CROP_TOPIC = re.compile(
    r"\b(when|time|month|season|sow|sowing|plant|planting|grow|growing|harvest|soil|ph|water|irrigat|state|where|"
    r"days|duration|kab|samay|time|mahine|mausam|buvai|buai|bona|boyein|boye|lagaun|lagayein|lagana|ugayein|ugana|"
    r"katai|mitti|paani|pani|kahan|kitne din|tayyar)\w*|"
    r"कब|समय|महीन|मौसम|बुवाई|बोए|बोन|लगा|उगा|कटाई|मिट्टी|पानी|कहाँ|कितने दिन|तैयार", re.I)


def find_context(text):
    states = [en for en, hi in STATES_HI.items() if re.search(r"\b" + en + r"\b", text, re.I) or hi in text]
    return states, bool(LOW_WATER.search(text))


def crops_for(soil=None, season=None, low_water=False):
    fit = [c for c in CROPS if (not soil or soil in c["soils"]) and (not season or season in c["sow"])]
    if low_water:
        fit = [c for c in fit if c["water"] != "high"]
        fit.sort(key=lambda c: c["water"] != "low")
    return fit


def build_facts(text, lang=None):
    crops, soils, seasons = find_entities(text)
    if crops and not (soils or seasons) and not CROP_TOPIC.search(text):
        return ""  # e.g. pests/disease/fertilizer for a crop: let the model answer on its own
    if not (crops or soils or seasons):
        return ""
    lang = lang or detect_lang(text)
    states, low_water = find_context(text)
    out = []
    if low_water:
        out.append("* Farmer has little water: prefer low-water crops; avoid high-water crops like rice and sugarcane")
    for k in crops[:4]:
        out.append(crop_fact(BY_KEY[k], lang))
    for s in soils[:2]:
        out.append(f"* {SOILS[s][lang]}: {SOILS[s]['desc_' + lang]}")
    for s in seasons[:2]:
        if "desc_" + lang in SEASONS[s]:
            out.append(f"* {SEASONS[s][lang]}: {SEASONS[s]['desc_' + lang]}")
    for k in crops[:4]:  # suitability checks
        c = BY_KEY[k]
        for s in soils[:2]:
            out.append(f"* {c[lang]} + {SOILS[s][lang]}: {'SUITABLE' if s in c['soils'] else 'NOT one of its best soils'}")
        for s in seasons[:2]:
            out.append(f"* {c[lang]} + {SEASONS[s][lang]}: {'YES, grown in this season' if s in c['sow'] else 'NO, not grown in this season'}")
    if soils or seasons:  # "what should I grow" lists
        for so in (soils[:2] or [None]):
            for se in (seasons[:2] or [None]):
                fit = crops_for(so, se, low_water)
                label = " + ".join(x for x in [SOILS[so][lang] if so else "", SEASONS[se][lang] if se else ""] if x)
                if not fit:
                    out.append(f"* Crops suited to {label}: none of the crops in the table")
                    continue
                if states:
                    st = [c for c in fit if set(states) & set(c["states"])]
                    rest = [c for c in fit if c not in st]
                    where = ", ".join(STATES_HI[x] if lang == "hi" else x for x in states)
                    if st:
                        out.append(f"* Crops suited to {label} that are major crops in {where}: {', '.join(c[lang] for c in st[:8])}")
                    out.append(f"* Other crops suited to {label} (less common in {where}): {', '.join(c[lang] for c in rest[:6])}")
                else:
                    out.append(f"* Crops suited to {label}: {', '.join(c[lang] for c in fit[:10])}")
    out.append("* Exact dates vary by region and variety; farmers should also follow their state agriculture department.")
    return "\n".join(out)


def build_messages(question, history=None):
    # facts go in the user turn, right before the question: the 4B model follows them much more
    # closely there than in the system prompt (in the system prompt it still mixed in memorised months/soils)
    facts = build_facts(question)
    user = f"{GROUNDING.strip()}\n\n{facts}\n\nQuestion: {question}" if facts else question
    return [{"role": "system", "content": SYSTEM}] + list(history or []) + [{"role": "user", "content": user}]


def ask(question, history=None, temperature=0.2):
    body = json.dumps({"model": MODEL, "messages": build_messages(question, history), "stream": False,
                       "options": {"temperature": temperature}}).encode()
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["message"]["content"].strip()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--facts", action="store_true", help="only print the facts block")
    a = ap.parse_args()
    if a.facts:
        print(find_entities(a.question), "\n" + (build_facts(a.question) or "(no facts: plain model answer)"))
    else:
        print(ask(a.question))
