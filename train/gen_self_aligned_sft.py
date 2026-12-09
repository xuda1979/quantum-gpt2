#!/usr/bin/env python3
"""Generate self-aligned SFT targets: ⑤d c60 greedy outputs for all 12.

For the 10 passing problems, SFT on the model's OWN greedy output (which we
know passes at 10/12) instead of the canonical reference. v2's failure was
SFTing the passing 10 against CANONICAL answers whose style differs from the
model's passing style -> destabilized their greedy solutions (ghz3 3527).
Self-aligned targets (model's own passing text) should be near-lossless.

For w3/deutsch_jozsa (FAIL), keep canonical reference (the only passing form).
Output: jsonl {pid, passed, text} where text = full greedy completion text
(post-chat decode, skip_special_tokens), verified by run_candidate.

Usage on ASI1:
    python3 /tmp/gen_self_sft.py > /tmp/gen_self_sft.log 2>&1
"""
import json
import os
import sys

sys.path.insert(0, "/root/software/quantum-gpt2")

import problems.dataset as D
from grader.runner import run_candidate
from rollout.grade_rollout import extract_code, make_prompt

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "/root/work/filestorage/Qwen2.5-14B"
ADAPTER = "/root/work/quantum-gpt2/sapo_phase5d_out/v0-20261202-212832/checkpoint-60"

dev = "npu:0"
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
if tok.pad_token_id is None:
    tok.pad_token_id = tok.eos_token_id
base = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, trust_remote_code=True,
    low_cpu_mem_usage=True,
).to(dev).eval()
model = PeftModel.from_pretrained(base, ADAPTER).to(dev).eval()
print(f"[gen-self-sft] loaded {ADAPTER}", flush=True)

rows = []
for prob in D.PROBLEMS:
    pid = prob["id"]
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": make_prompt(prob)}],
        add_generation_prompt=True, tokenize=False,
    )
    inputs = tok(prompt, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
    text = tok.decode(out[0][inputs["input_ids"].shape[-1]:],
                      skip_special_tokens=True)
    code = extract_code(text)
    res = run_candidate(code, prob, timeout=30)
    ok = bool(res["passed"])
    rows.append({"id": pid, "passed": ok, "reason": res.get("reason", ""),
                 "gen_chars": len(text), "text": text})
    print(f"  {pid:<22} {'PASS' if ok else 'FAIL'}  "
          f"{res.get('reason','')[:60]}  gen={len(text)}", flush=True)

with open("/root/work/quantum-gpt2/sft_self_data.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"[gen-self-sft] wrote {len(rows)} rows -> sft_self_data.jsonl", flush=True)
print("done", flush=True)
