#!/usr/bin/env python3
"""Minimal OpenAI-compatible /v1/chat/completions server for a local HF causal LM.

Stdlib HTTP only (no fastapi/uvicorn). Wraps transformers on the best available
device (MPS > CPU). Purpose: drive rollout/grade_rollout.py --endpoint against a
locally cached model to smoke-test the full ②→⑥ pipeline.

Usage:
  python3 rollout/local_openai_server.py \
      --model ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/<sha> \
      --port 8791
Then:
  PYTHONPATH=. python3 rollout/grade_rollout.py --endpoint http://127.0.0.1:8791 --model local
"""
import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_LOCK = threading.Lock()
_CFG = {}


def load_model(model_path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if dev == "mps" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype)
    model.to(dev).eval()
    _CFG.update(model=model, tok=tok, dev=dev, torch=torch)
    print(f"[server] loaded {model_path} on {dev} ({dtype})", flush=True)


def generate(messages, temperature, max_tokens):
    torch = _CFG["torch"]
    tok, model, dev = _CFG["tok"], _CFG["model"], _CFG["dev"]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to(dev)
    do_sample = temperature and temperature > 0
    with _LOCK, torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=int(max_tokens),
            do_sample=bool(do_sample),
            temperature=float(temperature) if do_sample else None,
            top_p=1.0,
            pad_token_id=tok.eos_token_id,
        )
    new_tokens = out[0][inputs["input_ids"].shape[-1]:]
    return tok.decode(new_tokens, skip_special_tokens=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            return self._send(200, {"object": "list", "data": [{"id": "local", "object": "model"}]})
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.endswith("/chat/completions"):
            return self._send(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n) or b"{}")
        try:
            text = generate(
                req.get("messages", []),
                req.get("temperature", 0.8),
                req.get("max_tokens", 2048),
            )
        except Exception as e:  # surface error to harness
            return self._send(500, {"error": str(e)})
        return self._send(200, {
            "id": "local-0",
            "object": "chat.completion",
            "model": req.get("model", "local"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": "stop"}],
        })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8791)
    a = ap.parse_args()
    load_model(a.model)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"[server] listening http://{a.host}:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
