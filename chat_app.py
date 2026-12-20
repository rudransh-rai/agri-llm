"""KrishiMitra test chat UI (Streamlit). Talks to the KrishiMitra API (server.py), locally or via the public tunnel URL.

Run:  .venv\\Scripts\\streamlit run chat_app.py
The API key is entered in the sidebar (hidden). If a .env file with KRISHIMITRA_API_KEY exists, it is used by default.
"""
import os
import time
from pathlib import Path

import requests
import streamlit as st

st.set_page_config(page_title="KrishiMitra Chat", page_icon="🌾", layout="centered")


def env_key():
    f = Path(__file__).with_name(".env")
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.startswith("KRISHIMITRA_API_KEY="):
                return line.split("=", 1)[1].strip()
    return os.environ.get("KRISHIMITRA_API_KEY", "")


# ---------- sidebar: connection ----------
with st.sidebar:
    st.header("🔌 Connection")
    base = st.text_input("API URL", value=os.environ.get("KRISHIMITRA_URL", "http://127.0.0.1:8000"),
                         help="Local: http://127.0.0.1:8000, or your public https://....trycloudflare.com address")
    base = base.strip().rstrip("/")
    key = st.text_input("API key", value=env_key(), type="password",
                        help="Pre-filled from .env if present. Never share it.").strip()
    temp = st.slider("Temperature", 0.0, 1.0, 0.2, 0.1, help="Lower = more consistent answers")
    keep_history = st.toggle("Send chat history", value=True,
                             help="Lets follow-up questions refer to earlier messages")

    if st.button("Check connection", use_container_width=True):
        try:
            h = requests.get(f"{base}/health", timeout=10).json()
            st.success(f"Online: {h.get('model')}")
            # An empty /ask body costs nothing: 401 = key rejected, 400 = key accepted.
            if not key:
                st.warning("Enter your API key above, then check again")
            else:
                r = requests.post(f"{base}/ask", json={}, timeout=10,
                                  headers={"Authorization": f"Bearer {key}"})
                if r.status_code == 401:
                    st.error("Your API key is NOT accepted. Copy the key from the latest output of "
                             "the key cell in Colab (each run makes a new key).")
                else:
                    st.success("Your API key is accepted ✅")
        except Exception as e:
            st.error(f"Cannot reach the API: {e}")

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("Answers marked 📚 used verified facts from the crop table. "
               "🤖 means the model answered alone (pests, fertilizer…), so double-check those.")

# ---------- header + live stats ----------
st.title("🌾 KrishiMitra")
host = os.environ.get("KRISHIMITRA_HOST_LABEL", "")
st.caption("Ask about crops, soils and seasons in English, हिंदी or Hinglish." + (f"  ·  Running on **{host}**" if host else ""))

if "messages" not in st.session_state:
    st.session_state.messages = []
if "stats" not in st.session_state:
    st.session_state.stats = []  # (seconds, grounded) per answered question


@st.cache_data(ttl=20, show_spinner=False)
def api_status(url):
    try:
        return requests.get(f"{url}/health", timeout=5).json().get("status") == "ok"
    except Exception:
        return False


stats = st.session_state.stats
c1, c2, c3, c4 = st.columns(4)
c1.metric("API", "🟢 Online" if api_status(base) else "🔴 Offline")
c2.metric("Questions", len(stats))
c3.metric("Avg answer time", f"{sum(s for s, _ in stats) / len(stats):.1f} s" if stats else "–")
c4.metric("Verified facts", f"{100 * sum(g for _, g in stats) // len(stats)}%" if stats else "–")
if not key:
    st.info("🔑 Enter your API key in the sidebar to start chatting.")

EXAMPLES = ["गेहूं की बुवाई का सही समय क्या है?", "Bhai, kaali mitti mein rabi mein kya lagaun?",
            "Which crops suit red soil with little water in kharif?", "Can I grow rice in summer?"]
if not st.session_state.messages:
    st.write("Try one:")
    cols = st.columns(2)
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 2].button(ex, key=f"ex{i}", use_container_width=True):
            st.session_state.pending = ex
            st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar="🧑‍🌾" if m["role"] == "user" else "🌾"):
        st.markdown(m["content"])
        if m.get("meta"):
            st.caption(m["meta"])

prompt = st.chat_input("Type your question…") or st.session_state.pop("pending", None)
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑‍🌾"):
        st.markdown(prompt)

    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages
               if not m["content"].startswith("❌")]
    if not keep_history:
        history = history[-1:]
    with st.chat_message("assistant", avatar="🌾"):
        with st.spinner("Thinking…"):
            t0 = time.time()
            try:
                r = requests.post(f"{base}/v1/chat/completions", timeout=300,
                                  headers={"Authorization": f"Bearer {key}"},
                                  json={"model": "krishimitra", "messages": history, "temperature": temp})
                if r.status_code == 401:
                    answer, meta = "❌ **Invalid API key.** Use the key from the **latest** output of the key cell in Colab (each run of that cell makes a new key and restarts the API).", ""
                elif r.status_code != 200:
                    answer, meta = f"❌ API error {r.status_code}: {r.text[:300]}", ""
                else:
                    data = r.json()
                    answer = data["choices"][0]["message"]["content"]
                    grounded = data.get("krishimitra", {}).get("facts_used")
                    secs = time.time() - t0
                    st.session_state.stats.append((secs, bool(grounded)))
                    meta = f"{'📚 verified crop facts' if grounded else '🤖 model only'} · {secs:.1f} s"
            except requests.exceptions.RequestException as e:
                answer, meta = f"❌ Could not reach the API at `{base}`: {e}", ""
        st.markdown(answer)
        if meta:
            st.caption(meta)
    st.session_state.messages.append({"role": "assistant", "content": answer, "meta": meta})
    st.rerun()  # refresh the stats row

if st.session_state.messages:
    transcript = "\n\n".join(f"{'You' if m['role'] == 'user' else 'KrishiMitra'}: {m['content']}"
                             for m in st.session_state.messages)
    st.sidebar.download_button("Download chat", transcript, "krishimitra_chat.txt", use_container_width=True)
