#!/usr/bin/env python3
"""Box-side eval of a Qwen2.5-14B + LoRA adapter on the frozen IBM qhe139.
Same frozen protocol as box_baseline_qhe139.py (chat template -> greedy
completion -> extract -> fail-closed grade), but loads a PEFT adapter.

Usage (on the box):
    python3 tools/box_eval_adapter_qhe139.py \
        --model /root/work/filestorage/Qwen2.5-14B \
        --adapter /root/work/quantum-gpt2/sft_phase4_out/v1-*/checkpoint-12 \
        --style hard_instruction \
        --out /root/work/quantum-gpt2/results/eval_adapter_qhe139_hard.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")

from grader import qhe139_runner as R  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--style", required=True, choices=list(R.STYLE_FILES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--task-start", type=int, default=0)
    ap.add_argument("--task-count", type=int, default=0, help="0 = all")
    a = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = R.load_rows(a.style)
    n = len(rows)
    start = a.task_start
    count = n if a.task_count == 0 else min(a.task_count, n - start)
    sl = rows[start : start + count]

    dev = a.device
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    base = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
        low_cpu_mem_usage=True,
    ).to(dev).eval()
    model = PeftModel.from_pretrained(base, a.adapter).to(dev).eval()
    print(f"[adapter-eval139] {a.model} + {a.adapter} on {dev} style={a.style}", flush=True)

    per = []
    passed = 0
    workdir = os.environ.get("QHE139_WORKDIR") or os.path.join(
        os.path.dirname(R.__file__), "_qhe139_work")
    os.makedirs(workdir, exist_ok=True)
    for i, row in enumerate(sl):
        prompt = R.build_user_prompt(row, a.style)
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": R.SYS_PROMPT},
             {"role": "user", "content": prompt}],
            add_generation_prompt=True, tokenize=False,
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
        code = R.extract_code(text, row, a.style)
        res = R.run_candidate(code, row, a.style, workdir=workdir)
        ok = bool(res["passed"])
        passed += ok
        per.append({"task_id": row["task_id"], "entry_point": row["entry_point"],
                    "passed": ok, "stderr_tail": res["stderr_tail"],
                    "gen_chars": len(text), "code_chars": len(code),
                    "gen_text": text, "code_text": code})
        print(f"  {i+1}/{len(sl)} {row['task_id']:<20} {'PASS' if ok else 'FAIL'}  "
              f"running {passed}", flush=True)

    result = {"model": a.model, "adapter": a.adapter, "device": dev, "style": a.style,
              "stub": "qwen25-14b-adapter-greedy-chat-qhe139",
              "passed": passed, "total": len(sl), "rate": passed / len(sl),
              "per_task": per}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nPASS RATE: {passed}/{len(sl)} = {result['rate']*100:.1f}%  -> {a.out}", flush=True)
    return 0 if result["rate"] == 1.0 else 1


if __name__ == "__main__":
    sys.exit(main())
