"""Generate crop / soil / season Q&A in English, Hindi and Hinglish from crops.py.

Writes data/crops_v2.jsonl in the same prompt/completion format as prepare.py.
Every answer is built from the reference table, so facts stay consistent.
"""
import json
import random

from crops import CROPS, MONTHS_EN, MONTHS_HI, SEASONS, SOILS, STATES_HI, WATER, main_seasons

SYSTEM = (  # must match prepare.py and the app's system prompt
    "You are KrishiMitra, a helpful agriculture assistant for farmers. "
    "Answer clearly and practically. Reply in the same language and style as the user: "
    "English, Hindi, or Hinglish (Hindi written in Roman script)."
)

random.seed(1234)
LANGS = ("en", "hi", "hing")
MAIN = ("kharif", "rabi", "zaid")

CAVEAT = {
    "en": "Exact dates vary by region and variety, so also follow your state agriculture department's advice.",
    "hi": "सटीक समय क्षेत्र और किस्म के अनुसार बदलता है, इसलिए अपने राज्य के कृषि विभाग की सलाह भी देखें।",
    "hing": "Exact time area aur variety ke hisaab se badalta hai, isliye apne state ke krishi vibhag ki salah bhi dekh lo.",
}


# ---------- small helpers ----------
def months(rng, lang):
    a, b = rng
    names = MONTHS_HI if lang == "hi" else MONTHS_EN
    return names[a - 1] if a == b else f"{names[a - 1]}–{names[b - 1]}"


def join(items, lang):
    items = list(items)
    if len(items) == 1:
        return items[0]
    word = {"en": "and", "hi": "और", "hing": "aur"}[lang]
    return ", ".join(items[:-1]) + f" {word} " + items[-1]


def name(c, lang):
    return c[lang]


def soil(k, lang):
    return SOILS[k][lang]


def season(k, lang):
    return SEASONS[k][lang]


def states(c, lang):
    s = c["states"]
    return join([STATES_HI[x] for x in s] if lang == "hi" else s, lang)


def cap(s):
    return s[0].upper() + s[1:]


def sowing_sentence(c, lang):
    parts = []
    for s, rng in c["sow"].items():
        m = months(rng, lang)
        if lang == "en":
            verb = "transplanted" if c["kind"] == "transplant" else "sown"
            parts.append(f"in the {season(s, lang)} season it is {verb} in {m}" if s in MAIN
                         else f"for {season(s, lang)} it is planted in {m}")
        elif lang == "hi":
            verb = "रोपाई" if c["kind"] == "transplant" else "बुवाई"
            parts.append(f"{season(s, lang)} में इसकी {verb} {m} में की जाती है" if s in MAIN
                         else f"{season(s, lang)} गन्ने की बुवाई {m} में की जाती है")
        else:
            verb = "ropai" if c["kind"] == "transplant" else "buvai"
            parts.append(f"{season(s, lang)} mein iski {verb} {m} mein hoti hai" if s in MAIN
                         else f"{season(s, lang)} ganne ki buvai {m} mein hoti hai")
    body = join(parts, lang)
    if lang == "en":
        return f"For {name(c, lang)}, {body}."
    if lang == "hi":
        return f"{name(c, lang)}: {body}।"
    return f"{cap(name(c, lang))}: {body}."


def harvest_sentence(c, lang):
    if not c["harvest"]:
        return {"en": f"The crop takes {c['days']} to mature.",
                "hi": f"फसल तैयार होने में {c['days'].replace('months', 'महीने')} लगते हैं।",
                "hing": f"Fasal tayyar hone mein {c['days'].replace('months', 'mahine')} lagte hain."}[lang]
    hs = [(s, months(r, lang)) for s, r in c["harvest"].items()]
    days_hi = c["days"].replace("days", "दिन").replace("months", "महीने").replace("about", "लगभग").replace(
        "from transplanting", "रोपाई से").replace("to first picking", "पहली तुड़ाई तक")
    days_hing = c["days"].replace("days", "din").replace("months", "mahine").replace("about", "lagbhag").replace(
        "from transplanting", "ropai se").replace("to first picking", "pehli todai tak")
    if lang == "en":
        h = join([f"{m} ({s} crop)" if len(hs) > 1 else m for s, m in hs], lang)
        return f"It takes {c['days']} and is harvested in {h}."
    if lang == "hi":
        h = join([f"{m} ({season(s, lang)} फसल)" if len(hs) > 1 else m for s, m in hs], lang)
        return f"यह {days_hi} में तैयार होती है और इसकी कटाई {h} में होती है।"
    h = join([f"{m} ({season(s, lang)} fasal)" if len(hs) > 1 else m for s, m in hs], lang)
    return f"Ye {days_hing} mein tayyar hoti hai aur iski katai {h} mein hoti hai."


def soil_sentence(c, lang):
    s = join([soil(k, lang) for k in c["soils"]], lang)
    lo, hi_ = c["ph"]
    return {"en": f"{cap(name(c, lang))} grows best in {s}, with a soil pH of about {lo}–{hi_}.",
            "hi": f"{name(c, lang)} के लिए {s} सबसे उपयुक्त है, और मिट्टी का pH लगभग {lo}–{hi_} होना चाहिए।",
            "hing": f"{cap(name(c, lang))} ke liye {s} best hai, aur mitti ka pH lagbhag {lo}–{hi_} hona chahiye."}[lang]


def water_sentence(c, lang):
    w = WATER[c["water"]]
    return {"en": f"Its water requirement is {w[0]}.",
            "hi": f"इसकी पानी की जरूरत {w[1]} है।",
            "hing": f"Isko {w[2]} paani chahiye."}[lang]


def tip(c, lang):
    return c[f"tip_{lang}"]


def season_list_sentence(c, lang):
    ms = main_seasons(c)
    if not ms:  # sugarcane
        return {"en": f"{cap(name(c, lang))} is a year-long crop, planted in spring (February–March) or autumn (October).",
                "hi": f"{name(c, lang)} लगभग साल भर की फसल है, जिसे बसंत (फ़रवरी–मार्च) या शरद (अक्टूबर) में लगाया जाता है।",
                "hing": f"{cap(name(c, lang))} lagbhag saal bhar ki fasal hai, jo basant (February–March) ya sharad (October) mein lagayi jaati hai."}[lang]
    s = join([season(k, lang) for k in ms], lang)
    return {"en": f"{cap(name(c, lang))} is a {s} crop.",
            "hi": f"{name(c, lang)} {s} की फसल है।",
            "hing": f"{cap(name(c, lang))} {s} ki fasal hai."}[lang]


# ---------- question templates (several phrasings each) ----------
Q = {
    "soil": {
        "en": ["What type of soil is best for {c}?", "Which soil is suitable for growing {c}?", "What kind of soil does {c} need?"],
        "hi": ["{c} के लिए कौन सी मिट्टी सबसे अच्छी है?", "{c} की खेती के लिए उपयुक्त मिट्टी कौन सी है?", "{c} किस मिट्टी में अच्छी तरह होती है?"],
        "hing": ["{c} ke liye kaunsi mitti best hai?", "{c} ki kheti ke liye kaisi mitti chahiye?", "Bhai {c} lagana hai, kaunsi mitti sahi rahegi?"],
    },
    "season": {
        "en": ["Which season is {c} grown in?", "Is {c} a kharif or rabi crop?"],
        "hi": ["{c} किस मौसम की फसल है?", "{c} खरीफ की फसल है या रबी की?"],
        "hing": ["{c} kis season ki fasal hai?", "{c} kharif ki fasal hai ya rabi ki?"],
    },
    "sow": {
        "en": ["When should I sow {c}?", "What is the right time for sowing {c}?", "What is the best planting time for {c}?"],
        "hi": ["{c} की बुवाई कब करनी चाहिए?", "{c} बोने का सही समय क्या है?", "{c} की बुवाई का उचित समय बताइए।"],
        "hing": ["{c} ki buvai kab karni chahiye?", "{c} bone ka sahi time kya hai?", "Yaar {c} kab lagaun?"],
    },
    "harvest": {
        "en": ["How long does {c} take to be ready for harvest?", "When is {c} harvested?"],
        "hi": ["{c} की फसल कितने दिन में तैयार होती है?", "{c} की कटाई कब होती है?"],
        "hing": ["{c} ki fasal kitne din mein tayyar hoti hai?", "{c} ki katai kab hoti hai?"],
    },
    "ph": {
        "en": ["What soil pH is suitable for {c}?"],
        "hi": ["{c} के लिए मिट्टी का pH कितना होना चाहिए?"],
        "hing": ["{c} ke liye mitti ka pH kitna hona chahiye?"],
    },
    "water": {
        "en": ["How much water does {c} need?", "Does {c} need a lot of irrigation?"],
        "hi": ["{c} को कितने पानी की जरूरत होती है?", "क्या {c} को ज्यादा सिंचाई चाहिए?"],
        "hing": ["{c} ko kitna paani chahiye?", "Kya {c} ko zyada sinchai chahiye?"],
    },
    "states": {
        "en": ["Where is {c} mainly grown in India?", "Which states grow the most {c}?"],
        "hi": ["भारत में {c} की खेती सबसे ज्यादा कहाँ होती है?", "{c} की खेती मुख्य रूप से किन राज्यों में होती है?"],
        "hing": ["India mein {c} ki kheti sabse zyada kahan hoti hai?", "{c} kin states mein zyada ugaya jaata hai?"],
    },
    "full": {
        "en": ["I want to grow {c}. Tell me the season, soil and sowing time.", "Give me basic guidance for growing {c}."],
        "hi": ["मुझे {c} की खेती करनी है। मौसम, मिट्टी और बुवाई का समय बताइए।", "{c} की खेती की बुनियादी जानकारी दीजिए।"],
        "hing": ["Mujhe {c} ki kheti karni hai, season, mitti aur buvai ka time batao.", "{c} ki kheti ke baare mein basic jaankari do."],
    },
    "soil_yes_no": {
        "en": ["Can I grow {c} in {s}?", "Is {s} good for {c}?"],
        "hi": ["क्या {s} में {c} की खेती कर सकते हैं?", "क्या {c} के लिए {s} ठीक है?"],
        "hing": ["Kya {s} mein {c} laga sakte hain?", "{s} mein {c} hoga kya?"],
    },
    "season_yes_no": {
        "en": ["Can I sow {c} in the {s} season?"],
        "hi": ["क्या {c} को {s} में बो सकते हैं?"],
        "hing": ["Kya {c} {s} mein bo sakte hain?"],
    },
}


def qname(c, lang):
    """Crop name as a user would type it (drop the bracketed alias sometimes)."""
    n = c[lang]
    if "(" in n and random.random() < 0.5:
        n = n.split("(")[0].strip()
    return n


def ask(kind, lang, **kw):
    return random.choice(Q[kind][lang]).format(**kw)


def crops_for(soil_key=None, season_key=None):
    out = []
    for c in CROPS:
        if soil_key and soil_key not in c["soils"]:
            continue
        if season_key and season_key not in c["sow"]:
            continue
        out.append(c)
    return out


# ---------- generation ----------
rows = []


def add(q, a, kind):
    rows.append({"source": "crops_v2", "kind": kind,
                 "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
                 "completion": [{"role": "assistant", "content": a}]})


for c in CROPS:
    for lang in LANGS:
        nm = lambda: qname(c, lang)  # noqa: E731
        add(ask("soil", lang, c=nm()), f"{soil_sentence(c, lang)} {water_sentence(c, lang)} {tip(c, lang)}", "soil")
        add(ask("season", lang, c=nm()), f"{season_list_sentence(c, lang)} {sowing_sentence(c, lang)} {harvest_sentence(c, lang)}", "season")
        add(ask("sow", lang, c=nm()), f"{sowing_sentence(c, lang)} {tip(c, lang)} {CAVEAT[lang]}", "sow")
        add(ask("harvest", lang, c=nm()), f"{harvest_sentence(c, lang)} {sowing_sentence(c, lang)}", "harvest")
        add(ask("ph", lang, c=nm()), soil_sentence(c, lang), "ph")
        add(ask("water", lang, c=nm()), f"{water_sentence(c, lang)} {tip(c, lang)}", "water")
        st = {"en": f"{cap(name(c, lang))} is mainly grown in {states(c, lang)}.",
              "hi": f"{name(c, lang)} की खेती मुख्य रूप से {states(c, lang)} में होती है।",
              "hing": f"{cap(name(c, lang))} ki kheti mainly {states(c, lang)} mein hoti hai."}[lang]
        add(ask("states", lang, c=nm()), f"{st} {soil_sentence(c, lang)}", "states")
        add(ask("full", lang, c=nm()),
            "\n".join([season_list_sentence(c, lang), sowing_sentence(c, lang), soil_sentence(c, lang),
                       water_sentence(c, lang), harvest_sentence(c, lang), tip(c, lang), CAVEAT[lang]]), "full")

        # soil yes / no
        good = random.choice(c["soils"])
        bad_opts = [k for k in SOILS if k not in c["soils"]]
        for sk, ok in [(good, True)] + ([(random.choice(bad_opts), False)] if bad_opts else []):
            q = ask("soil_yes_no", lang, c=nm(), s=soil(sk, lang))
            if ok:
                a = {"en": f"Yes. {cap(soil(sk, lang))} is suitable for {name(c, lang)}.",
                     "hi": f"हाँ, {soil(sk, lang)} {name(c, lang)} के लिए उपयुक्त है।",
                     "hing": f"Haan, {soil(sk, lang)} {name(c, lang)} ke liye sahi hai."}[lang]
                a += f" {soil_sentence(c, lang)} {tip(c, lang)}"
            else:
                alt = [x for x in crops_for(sk, main_seasons(c)[0] if main_seasons(c) else None) if x is not c][:4]
                a = {"en": f"{cap(soil(sk, lang))} is not ideal for {name(c, lang)}.",
                     "hi": f"{soil(sk, lang)} {name(c, lang)} के लिए आदर्श नहीं है।",
                     "hing": f"{cap(soil(sk, lang))} {name(c, lang)} ke liye ideal nahi hai."}[lang]
                a += f" {soil_sentence(c, lang)}"
                if alt:
                    alts = join([name(x, lang) for x in alt], lang)
                    a += {"en": f" In {soil(sk, lang)} you could consider {alts} instead.",
                          "hi": f" {soil(sk, lang)} में आप इसकी जगह {alts} उगा सकते हैं।",
                          "hing": f" {cap(soil(sk, lang))} mein iski jagah {alts} laga sakte ho."}[lang]
            add(q, a, "soil_yes_no")

        # wrong season -> correct it
        wrong = [s for s in MAIN if s not in c["sow"]]
        if wrong and main_seasons(c):
            ws = random.choice(wrong)
            q = ask("season_yes_no", lang, c=nm(), s=season(ws, lang))
            a = {"en": f"No, {name(c, lang)} is not sown in the {season(ws, lang)} season.",
                 "hi": f"नहीं, {name(c, lang)} {season(ws, lang)} में नहीं बोई जाती।",
                 "hing": f"Nahi, {name(c, lang)} {season(ws, lang)} mein nahi boya jaata."}[lang]
            a += f" {season_list_sentence(c, lang)} {sowing_sentence(c, lang)}"
            alt = crops_for(season_key=ws)[:5]
            alts = join([name(x, lang) for x in alt], lang)
            a += {"en": f" Typical {season(ws, lang)} crops are {alts}.",
                  "hi": f" {season(ws, lang)} की प्रमुख फसलें {alts} हैं।",
                  "hing": f" {cap(season(ws, lang))} ki main faslein {alts} hain."}[lang]
            add(q, a, "season_yes_no")

# season -> crops
SQ = {
    "en": ["Which crops are grown in the {s} season?", "What should I plant in {s}?"],
    "hi": ["{s} के मौसम में कौन सी फसलें बोई जाती हैं?", "{s} में कौन सी फसल लगाएं?"],
    "hing": ["{s} season mein kaunsi faslein lagti hain?", "{s} mein kya bo sakte hain?"],
}
for sk in MAIN:
    cs = crops_for(season_key=sk)
    low = [c for c in cs if c["water"] == "low"]
    for lang in LANGS:
        for qt in SQ[lang]:
            a = SEASONS[sk][f"desc_{lang}"] + " "
            a += {"en": f"Common {season(sk, lang)} crops: {join([name(c, lang) for c in cs], lang)}.",
                  "hi": f"प्रमुख {season(sk, lang)} फसलें: {join([name(c, lang) for c in cs], lang)}।",
                  "hing": f"Main {season(sk, lang)} faslein: {join([name(c, lang) for c in cs], lang)}."}[lang]
            if low:
                a += {"en": f" If water is limited, prefer {join([name(c, lang) for c in low], lang)}.",
                      "hi": f" अगर पानी कम है तो {join([name(c, lang) for c in low], lang)} बेहतर विकल्प हैं।",
                      "hing": f" Agar paani kam hai toh {join([name(c, lang) for c in low], lang)} better options hain."}[lang]
            add(qt.format(s=season(sk, lang)), a, "season_list")

# soil -> crops
OQ = {
    "en": ["Which crops grow well in {s}?", "What can I grow in {s}?"],
    "hi": ["{s} में कौन सी फसलें उगा सकते हैं?", "{s} के लिए कौन सी फसलें अच्छी हैं?"],
    "hing": ["{s} mein kaunsi faslein achhi hoti hain?", "Meri zameen mein {s} hai, kya ugaun?"],
}
for sk in SOILS:
    for lang in LANGS:
        by_season = [(s, crops_for(sk, s)) for s in MAIN]
        lines = [SOILS[sk][f"desc_{lang}"]]
        for s, cs in by_season:
            if cs:
                lines.append(f"{cap(season(s, lang))}: {join([name(c, lang) for c in cs], lang)}")
        for qt in OQ[lang]:
            add(qt.format(s=soil(sk, lang)), "\n".join(lines), "soil_list")

# soil + season -> crops
CQ = {
    "en": ["I have {s}. What should I grow in the {z} season?", "Which {z} crops suit {s}?"],
    "hi": ["{s} में {z} के मौसम में कौन सी फसल उगानी चाहिए?", "मेरे खेत में {s} है, {z} में क्या बोऊं?"],
    "hing": ["{s} mein {z} mein kaunsi fasal lagaun?", "Bhai mere khet mein {s} hai, {z} mein kya boun?"],
}
for sk in SOILS:
    for z in MAIN:
        cs = crops_for(sk, z)
        for lang in LANGS:
            q = random.choice(CQ[lang]).format(s=soil(sk, lang), z=season(z, lang))
            if cs:
                det = [f"{name(c, lang)} ({months(c['sow'][z], lang)})" for c in cs]
                a = {"en": f"For {soil(sk, lang)} in the {season(z, lang)} season, suitable crops are: {join(det, lang)} (sowing months in brackets).",
                     "hi": f"{soil(sk, lang)} में {season(z, lang)} के मौसम के लिए उपयुक्त फसलें हैं: {join(det, lang)} (कोष्ठक में बुवाई का समय)।",
                     "hing": f"{cap(soil(sk, lang))} mein {season(z, lang)} ke liye sahi faslein: {join(det, lang)} (bracket mein buvai ka time)."}[lang]
                lows = [c for c in cs if c["water"] == "low"]
                if lows and len(cs) > 1:
                    a += {"en": f" With limited irrigation, {join([name(c, lang) for c in lows], lang)} are the safer choice.",
                          "hi": f" कम सिंचाई में {join([name(c, lang) for c in lows], lang)} ज्यादा सुरक्षित विकल्प हैं।",
                          "hing": f" Kam sinchai ho toh {join([name(c, lang) for c in lows], lang)} zyada safe option hain."}[lang]
            else:
                a = {"en": f"Few common {season(z, lang)} field crops suit {soil(sk, lang)}. {SOILS[sk]['desc_en']}",
                     "hi": f"{soil(sk, lang)} में {season(z, lang)} की आम फसलें कम ही उपयुक्त हैं। {SOILS[sk]['desc_hi']}",
                     "hing": f"{cap(soil(sk, lang))} mein {season(z, lang)} ki common faslein kam hi suit karti hain. {SOILS[sk]['desc_hing']}"}[lang]
            add(q, a, "soil_season")

random.shuffle(rows)
with open("data/crops_v2.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

from collections import Counter  # noqa: E402
print("total", len(rows))
print(Counter(r["kind"] for r in rows))
