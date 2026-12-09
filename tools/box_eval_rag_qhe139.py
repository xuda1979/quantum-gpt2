#!/usr/bin/env python3
"""RAG-augmented held-out eval for qhe139.

Leakage discipline:
- Retrieval corpus = train/out/synthetic_modern_corpus.jsonl ONLY (zero IBM text).
- Query = held-out qhe139 prompt (eval side, query only, never indexed/trained).
- The frozen eval side (build_user_prompt / extract_code / run_candidate) is
  untouched: we only PREPEND retrieved synthetic worked examples to the user
  message before applying the chat template.

Usage:
  python3 tools/box_eval_rag_qhe139.py --model <base> --adapter <ckpt|""> \
      --style hard_instruction --out results/rag_*.json [--k 5] [--task-count 0]
If --adapter is empty/"" the base model is evaluated with no adapter.
"""
import os
import sys
import json
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from grader import qhe139_runner as R  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CORPUS = os.path.join(ROOT, "train/out/synthetic_modern_corpus.jsonl")
HELDOUT_IDS = os.path.join(ROOT, "train/out/split_heldout_ids.json")


def load_corpus():
    docs = []
    with open(CORPUS) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            msgs = row.get("messages", [])
            user = next((m["content"] for m in msgs if m["role"] == "user"), "")
            asst = next((m["content"] for m in msgs if m["role"] == "assistant"), "")
            if user and asst:
                docs.append({"user": user, "assistant": asst})
    return docs


def build_index(docs):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(
        token_pattern=r"[A-Za-z_][A-Za-z0-9_./]+", sublinear_tf=True
    )
    mat = vec.fit_transform([d["user"] for d in docs])
    return vec, mat


def retrieve(vec, mat, docs, query, k):
    from sklearn.metrics.pairwise import cosine_similarity
    q = vec.transform([query])
    sims = cosine_similarity(q, mat)[0]
    idx = sims.argsort()[::-1][:k]
    return [(docs[i], float(sims[i])) for i in idx]


def rag_block(hits, k):
    parts = [f"Related worked examples from a synthetic Qiskit reference corpus "
             f"(retrieved top-{k}; may or may not be applicable):"]
    for n, (d, s) in enumerate(hits, 1):
        parts.append(f"\n--- Example {n} (similarity {s:.3f}) ---\n"
                     f"Task: {d['user']}\n\nSolution:\n```python\n{d['assistant'].strip()}\n```")
    parts.append("\n--- End examples. Now solve the actual task below. ---\n")
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default="", help="LoRA ckpt dir, or '' for base")
    ap.add_argument("--style", required=True, choices=list(R.STYLE_FILES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--task-count", type=int, default=0, help="0 = all held-out")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    held = set(json.load(open(HELDOUT_IDS)))
    rows = [r for r in R.load_rows(a.style) if r["task_id"] in held]
    rows.sort(key=lambda r: r["task_id"])
    if a.task_count:
        rows = rows[:a.task_count]
    print(f"[rag-eval] held-out rows={len(rows)} style={a.style} k={a.k}", flush=True)

    docs = load_corpus()
    vec, mat = build_index(docs)
    print(f"[rag-eval] corpus docs={len(docs)} vocab={len(vec.vocabulary_)}", flush=True)

    dev = a.device
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    base = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
        low_cpu_mem_usage=True,
    ).to(dev).eval()
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(base, a.adapter).to(dev).eval()
    else:
        model = base

    workdir = os.environ.get("QHE139_WORKDIR") or os.path.join(
        os.path.dirname(R.__file__), "_qhe139_work")
    os.makedirs(workdir, exist_ok=True)

    per = []
    passed = 0
    for i, row in enumerate(rows):
        base_prompt = R.build_user_prompt(row, a.style)
        hits = retrieve(vec, mat, docs, base_prompt, a.k)
        user_msg = rag_block(hits, a.k) + "\n" + base_prompt
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": R.SYS_PROMPT},
             {"role": "user", "content": user_msg}],
            add_generation_prompt=True, tokenize=False,
        )
        inputs = tok(prompt, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=a.max_new_tokens, do_sample=False,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
            )
        new_tokens = out[0][inputs["input_ids"].shape[-1]:]
        text = tok.decode(new_tokens, skip_special_tokens=True)
        code = R.extract_code(text, row, a.style)
        res = R.run_candidate(code, row, a.style, workdir=workdir)
        ok = bool(res["passed"])
        passed += ok
        per.append({
            "task_id": row["task_id"], "entry_point": row["entry_point"],
            "passed": ok, "stderr_tail": res["stderr_tail"],
            "topk": [{"sim": round(s, 4), "user": d["user"][:120]} for d, s in hits],
            "gen_chars": len(text), "code_chars": len(code),
            "code_text": code,
        })
        print(f"  {i+1}/{len(rows)} {row['task_id']:<20} {'PASS' if ok else 'FAIL'}  "
              f"running {passed}", flush=True)

    result = {
        "model": a.model, "adapter": a.adapter, "device": dev, "style": a.style,
        "stub": "qwen25-14b-rag-greedy-chat-qhe139", "k": a.k,
        "corpus": os.path.relpath(CORPUS, ROOT),
        "heldout_only": True, "passed": passed, "total": len(rows),
        "rate": passed / len(rows), "per_task": per,
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nRAG PASS RATE: {passed}/{len(rows)} = {result['rate']*100:.1f}% -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
