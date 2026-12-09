#!/usr/bin/env python3
"""Box-side: generate self-aligned SFT targets for the frozen qhe139 set.

For each task in the style:
  - if the baseline envelope says PASS -> re-run greedy generation with the
    CURRENT model (base or the given warm-start adapter) and record the model's
    OWN passing text as the target (style-preserving; prevents forgetting)
  - if FAIL -> target = frozen canonical_solution

Writes {"task_id": ..., "style": ..., "passed": bool, "target": str} jsonl.
This mirrors gen_self_aligned_sft.py from the IBM-12 work (v6 recipe).

Usage (on the box):
    python3 tools/gen_self_aligned_sft_qhe139.py \
        --model /root/work/filestorage/Qwen2.5-14B \
        --style hard_instruction \
        --envelope /root/software/quantum-gpt2/results/baseline_qwen25_14b_qhe139_hard.json \
        --out /root/software/quantum-gpt2/train/out/qhe139_self_targets_hard_instruction.jsonl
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
    ap.add_argument("--style", required=True, choices=list(R.STYLE_FILES))
    ap.add_argument("--envelope", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    a = ap.parse_args()

    rows = R.load_rows(a.style)
    env = json.load(open(a.envelope))
    by_id = {r["task_id"]: bool(r["passed"]) for r in env.get("per_task", [])}
    # only replay tasks the envelope marks PASS; everything else = canonical
    pass_ids = [r["task_id"] for r in rows if by_id.get(r["task_id"])]
    print(f"[gen-self-aligned] {a.style}: {len(pass_ids)} PASS tasks to replay, "
          f"{len(rows) - len(pass_ids)} FAIL -> canonical", flush=True)

    model = None
    tok = None
    dev = None
    if pass_ids:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dev = a.device
        tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        base = AutoModelForCausalLM.from_pretrained(
            a.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
            low_cpu_mem_usage=True,
        ).to(dev).eval()
        model = base
        if a.adapter:
            model = PeftModel.from_pretrained(base, a.adapter).to(dev).eval()
        print(f"[gen-self-aligned] loaded {a.model} + {a.adapter or '(base)'} on {dev}",
              flush=True)

    out_rows = []
    for row in rows:
        if by_id.get(row["task_id"]):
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
            out_rows.append({"task_id": row["task_id"], "style": a.style,
                             "passed": True, "target": text,
                             "gen_chars": len(text)})
            print(f"  {row['task_id']}: own text {len(text)} chars", flush=True)
        else:
            out_rows.append({"task_id": row["task_id"], "style": a.style,
                             "passed": False,
                             "target": row["canonical_solution"],
                             "gen_chars": None})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[gen-self-aligned] wrote {len(out_rows)} -> {a.out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
