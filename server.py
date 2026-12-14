"""OpenAI-compatible API for KrishiMitra with crops.py grounding (standard library only).

Your apps call this instead of Ollama directly. It adds the verified crop/soil/season facts to each
question, then forwards to Ollama (krishimitra:v2).

Run:
  python server.py                       # http://localhost:8000
  set KRISHIMITRA_API_KEY=some-secret    # (optional) require "Authorization: Bearer some-secret"
  python server.py --host 0.0.0.0 --port 8000

Endpoints:
  POST /v1/chat/completions   OpenAI format: {"model": "...", "messages": [...], "temperature": 0.2}
  POST /ask                   simple: {"question": "..."} -> {"answer": "...", "facts_used": true}
  GET  /health
Streaming is not supported; "stream": true is answered as a normal response.
"""
import argparse
import hmac
import json
import os
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import krishimitra as km

API_KEY = os.environ.get("KRISHIMITRA_API_KEY", "")


def chat(messages, temperature=0.2):
    """messages: OpenAI-style list. The last user message gets grounded; earlier turns are kept as history."""
    msgs = [m for m in messages if m.get("role") in ("user", "assistant")]
    if not msgs or msgs[-1]["role"] != "user":
        raise ValueError("last message must be from the user")
    question = msgs[-1]["content"]
    history = msgs[:-1][-6:]  # keep the last 3 exchanges
    facts = km.build_facts(question)
    return km.ask(question, history=history, temperature=temperature), bool(facts)


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def _authorized(self):
        if not API_KEY:
            return True
        got = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        return hmac.compare_digest(got, API_KEY)

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, {"status": "ok", "model": km.MODEL})
        if self.path == "/v1/models":
            return self._send(200, {"object": "list", "data": [{"id": km.MODEL, "object": "model"}]})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._authorized():
            return self._send(401, {"error": {"message": "invalid API key"}})
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n > 100_000:
                return self._send(413, {"error": {"message": "request too large"}})
            body = json.loads(self.rfile.read(n) or b"{}")
            temp = float(body.get("temperature", 0.2))
            if self.path == "/ask":
                answer, grounded = chat([{"role": "user", "content": str(body["question"])}], temp)
                return self._send(200, {"answer": answer, "facts_used": grounded})
            if self.path == "/v1/chat/completions":
                answer, grounded = chat(body.get("messages", []), temp)
                return self._send(200, {
                    "id": "chatcmpl-" + uuid.uuid4().hex[:12], "object": "chat.completion",
                    "created": int(time.time()), "model": km.MODEL,
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": answer}}],
                    "krishimitra": {"facts_used": grounded},
                })
            self._send(404, {"error": {"message": "not found"}})
        except (KeyError, ValueError, json.JSONDecodeError) as e:
            self._send(400, {"error": {"message": f"bad request: {e}"}})
        except Exception as e:  # Ollama down, timeout, etc.
            self._send(502, {"error": {"message": f"model backend error: {e}"}})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    print(f"KrishiMitra API on http://{a.host}:{a.port}  (model {km.MODEL}, API key {'ON' if API_KEY else 'off'})")
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()
