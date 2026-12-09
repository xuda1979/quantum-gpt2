#!/usr/bin/env python3
"""Phase-2 baseline: Qwen2.5-14B greedy single-pass 0-shot on the frozen
IBM Qiskit HumanEval 139 benchmark (problems/qhe139/, dual style).

Runs INSIDE the ASI box (torch + torch_npu). Loads the base model on NPU,
generates ONE greedy completion per task via the qhe139 frozen prompt builder
(chat template, system prompt), extracts the fenced code, and grades it with
the frozen qhe139_runner (fail-closed). Journaled per task (crash-safe resume).

Usage (on the box):
    python3 /root/software/quantum-gpt2/tools/box_baseline_qhe139.py \
        --model /root/work/filestorage/Qwen2.5-14B \
        --style hard_instruction \
        --out /root/software/quantum-gpt2/results/baseline_qwen25_14b_qhe139_hard.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")

from grader import qhe139_runner as R  # noqa: E402


def journal_load(p):
    done = {}
    if not os.path.isfile(p):
        return done
    for ln in open(p):
        ln = ln.strip()
        if not ln:
            continue
        try:
            rec = json.loads(ln)
            done[rec["task_id"]] = rec
        except (json.JSONDecodeError, KeyError):
            continue
    return done


def journal_append(p, rec):
    with open(p, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--style", required=True, choices=list(R.STYLE_FILES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--task-start", type=int, default=0)
    ap.add_argument("--task-count", type=int, default=0, help="0 = all remaining")
    a = ap.parse_args()

    import torch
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
    print(f"[qhe139-baseline] {a.model} on {dev} style={a.style} slice=({start},{count})",
          flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
        low_cpu_mem_usage=True,
    ).to(dev).eval()
    print(f"[qhe139-baseline] model loaded", flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    journal = a.out.replace(".json", ".journal.jsonl")
    done = journal_load(journal)

    per, passed = [], 0
    workdir = os.path.join(os.path.dirname(R.__file__), "_qhe139_work")
    os.makedirs(workdir, exist_ok=True)
    for i, row in enumerate(sl):
        tid = row["task_id"]
        prior = done.get(tid)
        if prior is not None:
            ok = bool(prior["passed"])
            per.append(prior)
        else:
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
            rec = {"task_id": tid, "entry_point": row["entry_point"],
                   "difficulty": row["difficulty_scale"], "passed": ok,
                   "stderr_tail": res["stderr_tail"], "dt_exec_s": res["dt_s"],
                   "gen_chars": len(text), "code_chars": len(code),
                   "gen_text": text, "code_text": code}
            per.append(rec)
            journal_append(journal, rec)
        passed += int(ok)
        print(f"  {i+1}/{count} {tid:<20} {'PASS' if ok else 'FAIL'}  "
              f"running {passed}", flush=True)

    result = {"model": a.model, "device": dev, "style": a.style, "stub":
              "qwen25-14b-greedy-chat-qhe139", "passed": passed,
              "total": len(per), "rate": passed / len(per) if per else 0.0,
              "task_slice": [start, start + count], "per_task": per}
    with open(a.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nPASS RATE: {passed}/{len(per)} = {result['rate']*100:.1f}%   -> {a.out}",
          flush=True)
    return 0 if result["rate"] == 1.0 else 1


if __name__ == "__main__":
    sys.exit(main())
