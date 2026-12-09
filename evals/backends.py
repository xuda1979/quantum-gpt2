"""Generation backends. Each implements ``generate(messages) -> str`` (text).

A backend is the *only* place that touches a model. The harness passes the
benchmark's chat ``messages``; the backend returns decoded assistant text.

Registered kinds:

  hf       Local transformers causal LM, optionally with a PEFT/LoRA adapter.
           Greedy by default (do_sample=False) but can sample (temperature>0)
           for pass@k / diversity measurement. Device defaults to npu:0 on the
           ASI box, falls back to mps/cuda/cpu otherwise.
  openai   Any OpenAI-compatible /v1/chat/completions endpoint (remote ASI
           server or rollout/local_openai_server.py).
  stub     Deterministic offline backend: emits each task's canonical solution
           (kind="reference") or its starter template (kind="template"). Used
           as the pipeline negative/positive control — no model required.

The stub dispatches per-task, so ``make_backend('stub', kind=...)`` ignores
``messages`` and instead looks up the task by its user prompt. To keep the
harness uniform (backend only sees ``messages``), the stub is built with a
``prompt_to_task`` map supplied by the caller.

``make_backend`` returns ``(generate, meta)`` where ``meta`` is a dict of
provenance fields stamped into the result envelope.
"""
import os
import threading


class _StubBackend:
    """Emits canonical/template code keyed by the user prompt."""

    def __init__(self, kind, prompt_to_code):
        if kind not in ("reference", "template"):
            raise ValueError("stub kind must be 'reference' or 'template'")
        self.kind = kind
        self._map = prompt_to_code  # user prompt -> {"reference"/"template": code}

    def generate(self, messages):
        prompt = _last_user(messages)
        row = self._map.get(prompt)
        if row is None:
            return ""
        return "```python\n" + row[self.kind].strip() + "\n```"

    def meta(self):
        return {"backend": "stub", "stub_kind": self.kind}


class _HFBackend:
    def __init__(self, model, adapter=None, device=None, max_new_tokens=1024,
                 temperature=0.0, top_p=1.0, dtype="bf16", trust_remote_code=True):
        self.model_path = model
        self.adapter = adapter
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.dtype_name = dtype
        self.trust_remote_code = trust_remote_code
        self._lock = threading.Lock()
        self._ready = False

    def _load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        dev = self.device or _auto_device(torch)
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16,
                 "fp32": torch.float32}[self.dtype_name]
        # bf16/fp16 only make sense on an accelerator; on CPU force fp32.
        if dev == "cpu" and dtype is not torch.float32:
            dtype = torch.float32
        tok = AutoTokenizer.from_pretrained(self.model_path,
                                            trust_remote_code=self.trust_remote_code)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        base = _from_pretrained(
            self.model_path, dtype=dtype,
            trust_remote_code=self.trust_remote_code, low_cpu_mem_usage=True,
        ).to(dev).eval()
        model = base
        if self.adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(base, self.adapter).to(dev).eval()
        self._torch, self._tok, self._model, self._dev = torch, tok, model, dev
        self._chatted = getattr(tok, "chat_template", None) is not None
        self._ready = True
        print(f"[eval-hf] loaded {self.model_path}"
              + (f" + {self.adapter}" if self.adapter else "")
              + f" on {dev} ({self.dtype_name})", flush=True)

    def generate(self, messages):
        if not self._ready:
            self._load()
        torch, tok, model, dev = self._torch, self._tok, self._model, self._dev
        if self._chatted:
            prompt = tok.apply_chat_template(messages, add_generation_prompt=True,
                                             tokenize=False)
        else:
            # Non-chat tokenizer: join user content only (matches box_baseline_14b).
            prompt = "\n\n".join(m["content"] for m in messages if m["role"] == "user")
        inputs = tok(prompt, return_tensors="pt").to(dev)
        do_sample = self.temperature and self.temperature > 0
        kwargs = dict(
            max_new_tokens=self.max_new_tokens,
            do_sample=bool(do_sample),
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        if do_sample:
            kwargs["temperature"] = float(self.temperature)
            kwargs["top_p"] = float(self.top_p)
        with self._lock, torch.no_grad():
            out = model.generate(**inputs, **kwargs)
        new_tokens = out[0][inputs["input_ids"].shape[-1]:]
        return tok.decode(new_tokens, skip_special_tokens=True)

    def meta(self):
        return {"backend": "hf", "model": self.model_path,
                "adapter": self.adapter or None,
                "device": self.device or "auto",
                "max_new_tokens": self.max_new_tokens,
                "temperature": self.temperature, "top_p": self.top_p}


class _OpenAIBackend:
    def __init__(self, endpoint, model, temperature=0.8, max_tokens=2048,
                 api_key=None, timeout=120):
        self.endpoint = endpoint
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_key = api_key
        self.timeout = timeout

    def generate(self, messages):
        import urllib.request
        url = self.endpoint.rstrip("/")
        if not url.endswith("/chat/completions"):
            url = url + "/v1/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        import json
        payload = json.dumps({
            "model": self.model, "temperature": self.temperature,
            "max_tokens": self.max_tokens, "messages": messages,
        }).encode()
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.load(r)
        return data["choices"][0]["message"]["content"]

    def meta(self):
        return {"backend": "openai", "endpoint": self.endpoint,
                "model": self.model, "temperature": self.temperature,
                "max_tokens": self.max_tokens}


def _last_user(messages):
    for m in reversed(messages):
        if m.get("role") == "user":
            return m["content"]
    return None


def _auto_device(torch):
    if hasattr(torch, "npu") and torch.npu.is_available():
        return "npu:0"
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _from_pretrained(path, *, dtype, **kwargs):
    """``AutoModelForCausalLM.from_pretrained`` with a version-robust dtype.

    transformers >=5 renamed the ``torch_dtype`` kwarg to ``dtype`` (the old
    name still works but warns, and may be removed). Older 4.x only accepts
    ``torch_dtype``. Try the new name, fall back to the legacy one.
    """
    from transformers import AutoModelForCausalLM
    try:
        return AutoModelForCausalLM.from_pretrained(path, dtype=dtype, **kwargs)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, **kwargs)


def make_backend(kind, **kwargs):
    """Return ``(generate_fn, meta_dict)`` for a backend kind."""
    if kind == "stub":
        b = _StubBackend(kwargs.pop("kind_"), kwargs.pop("prompt_to_code"))
    elif kind == "hf":
        b = _HFBackend(**kwargs)
    elif kind == "openai":
        b = _OpenAIBackend(**kwargs)
    else:
        raise ValueError(f"unknown backend {kind!r}; choose hf/openai/stub")
    return b.generate, b.meta()
