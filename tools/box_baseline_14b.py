#!/usr/bin/env python3
"""Phase-2 baseline: Qwen2.5-14B greedy single-pass 0-shot on the frozen IBM-12.

Runs INSIDE the ASI box (torch + torch_npu). Loads the base model on NPU,
generates one completion per frozen problem prompt (grade_rollout.make_prompt),
extracts the fenced code, and grades it with the frozen grader.

Usage (on the box):
    python3 /root/software/quantum-gpt2/tools/box_baseline_14b.py \
        --model /root/work/filestorage/Qwen2.5-14B \
        --out /root/software/quantum-gpt2/results/baseline_qwen25_14b_dev.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")

import problems.dataset as D
from grader.runner import run_candidate
from rollout.grade_rollout import extract_code, make_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--smoke", type=int, default=0, help="run only first N problems (0 = all)")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = a.device
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    use_chat = getattr(tok, "chat_template", None) is not None
    print(f"[baseline] chat_template={'yes' if use_chat else 'no'}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, trust_remote_code=True, low_cpu_mem_usage=True
    ).to(dev).eval()
    print(f"[baseline] loaded {a.model} on {dev}", flush=True)

    per = []
    passed = 0
    probs = D.PROBLEMS if not a.smoke else D.PROBLEMS[:a.smoke]
    for prob in probs:
        prompt = make_prompt(prob)
        if use_chat:
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                tokenize=False,
            )
        inputs = tok(prompt, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=a.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        new_tokens = out[0][inputs["input_ids"].shape[-1]:]
        text = tok.decode(new_tokens, skip_special_tokens=True)
        code = extract_code(text)
        res = run_candidate(code, prob, timeout=30)
        ok = bool(res["passed"])
        passed += ok
        per.append({"id": prob["id"], "mode": prob["mode"], "passed": ok,
                    "reason": res.get("reason", ""), "gen_chars": len(text),
                    "raw_tail": text[-200:]})
        print(f"  {prob['id']:<22} {'PASS' if ok else 'FAIL'}  {res.get('reason','')[:80]}"
              f"  gen={len(text)}", flush=True)

    n = len(probs)
    result = {"model": a.model, "device": dev, "stub": "qwen25-14b-greedy-chat",
              "chat_template": use_chat,
              "passed": passed, "total": n, "rate": passed / n if n else 0.0,
              "per_problem": per}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nPASS RATE: {passed}/{n} = {result['rate']*100:.1f}%  -> {a.out}", flush=True)
    return 0 if result["rate"] == 1.0 else 1


if __name__ == "__main__":
    sys.exit(main())
