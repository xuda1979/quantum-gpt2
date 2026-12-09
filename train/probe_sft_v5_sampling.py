#!/usr/bin/env python3
"""Sample probe for SFT v5 checkpoint on w3 + deutsch_jozsa.

Goal: is the canonical form imprinted cleanly under sampling? v1 exact-matched
canonical but with junk tails (unclosed fence, imports); v5 is lr 3e-5/40 steps
2-problem so it should be stronger. Sample each problem 3x (T=0.7), extract +
grade, print per-sample verdict + head. No 12-problem eval here.

Usage on ASI1:
    python3 /tmp/probe_v5.py > /tmp/sftv5_sample.log 2>&1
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
ADAPTER = "/root/work/quantum-gpt2/sft_v5_out/v0-20261202-225833/checkpoint-40"

dev = "npu:0"
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
if tok.pad_token_id is None:
    tok.pad_token_id = tok.eos_token_id
base = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, trust_remote_code=True,
    low_cpu_mem_usage=True,
).to(dev).eval()
model = PeftModel.from_pretrained(base, ADAPTER).to(dev).eval()
print(f"[probe-v5] loaded {ADAPTER}", flush=True)

for pid in ("w3", "deutsch_jozsa"):
    prob = D.get(pid)
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": make_prompt(prob)}],
        add_generation_prompt=True, tokenize=False,
    )
    for i in range(3):
        inputs = tok(prompt, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=400,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        text = tok.decode(out[0][inputs["input_ids"].shape[-1]:],
                          skip_special_tokens=True)
        code = extract_code(text)
        res = run_candidate(code, prob, timeout=30)
        print(f"--- {pid} sample{i} {'PASS' if res['passed'] else 'FAIL'}"
              f" reason={res.get('reason','')[:60]} gen={len(text)}", flush=True)
        print("  head:", text[:220].replace("\n", "\\n"), flush=True)
print("done", flush=True)
