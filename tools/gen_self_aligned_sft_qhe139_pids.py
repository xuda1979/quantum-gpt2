#!/usr/bin/env python3
"""Variant of gen_self_aligned_sft_qhe139.py that takes a pass-ids file.

Same semantics: PASS tasks -> replay own greedy text; FAIL -> canonical.
The pass-ids file is a JSON list of task_ids (from the baseline envelope).
This avoids needing the full envelope (useful when the envelope lives on
another box).

Usage (on the box):
    python3 tools/gen_self_aligned_sft_qhe139_pids.py \
        --model /root/work/filestorage/Qwen2.5-14B \
        --style hard_instruction \
        --pass-ids /root/software/quantum-gpt2/train/out/pass_ids_hard_instruction.json \
        --out /root/software/quantum-gpt2/train/out/qhe139_self_targets_hard.jsonl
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
    ap.add_argument("--pass-ids", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    a = ap.parse_args()

    rows = R.load_rows(a.style)
    pass_ids = set(json.load(open(a.pass_ids)))
    # only replay tasks marked PASS (limit to tasks present in this style)
    replay = [r for r in rows if r["task_id"] in pass_ids]
    print(f"[gen-self-aligned-pids] {a.style}: {len(replay)} replay, "
          f"{len(rows) - len(replay)} canonical", flush=True)

    model = None
    tok = None
    dev = None
    if replay:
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
        print(f"[gen-self-aligned-pids] loaded model on {dev}", flush=True)

    out_rows = []
    for row in rows:
        if row["task_id"] in pass_ids:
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
    print(f"[gen-self-aligned-pids] wrote {len(out_rows)} -> {a.out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
