#!/usr/bin/env python3
"""DEPRECATED shim — RAG-augmented held-out eval, re-expressed on ``evals``.

Kept as a thin wrapper (same CLI + leakage discipline). The RAG logic is now a
``generate`` decorator over a normal backend, so slicing/resume/result-writing
come from the unified harness instead of a copy.

Leakage discipline (unchanged):
  * retrieval corpus = train/out/synthetic_modern_corpus.jsonl ONLY (zero IBM text)
  * query = held-out qhe139 prompt (eval side, query only)
  * the frozen eval side (build_user_prompt / extract_code / run_candidate) is
    untouched; we only PREPEND retrieved worked examples to the user message.

Old:
    python3 tools/box_eval_rag_qhe139.py --model M --adapter A --style S --out O -k 5
New: still the same CLI, now delegating to evals under the hood.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(ROOT, "train/out/synthetic_modern_corpus.jsonl")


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
    vec = TfidfVectorizer(token_pattern=r"[A-Za-z_][A-Za-z0-9_./]+", sublinear_tf=True)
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default="", help="LoRA ckpt dir, or '' for base")
    ap.add_argument("--style", required=True, choices=["qhe_completion", "hard_instruction"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--task-count", type=int, default=0, help="0 = all held-out")
    a = ap.parse_args(argv)

    from evals.benchmarks import get_benchmark
    from evals.backends import make_backend
    from evals.harness import run_eval

    docs = load_corpus()
    vec, mat = build_index(docs)
    print(f"[rag-eval] corpus docs={len(docs)} vocab={len(vec.vocabulary_)} "
          f"k={a.k}", flush=True)

    generate0, meta = make_backend(
        "hf", model=a.model, adapter=(a.adapter or None), device=a.device,
        max_new_tokens=a.max_new_tokens, temperature=0.0)

    def generate(messages):
        user = next((m["content"] for m in messages if m["role"] == "user"), "")
        hits = retrieve(vec, mat, docs, user, a.k)
        aug = rag_block(hits, a.k) + "\n" + user
        new_msgs = [dict(m, content=(aug if m["role"] == "user" else m["content"]))
                    for m in messages]
        return generate0(new_msgs)

    meta = {**meta, "stub": "qwen25-14b-rag-greedy-chat-qhe139", "k": a.k,
            "corpus": os.path.relpath(CORPUS, ROOT), "heldout_only": True}
    bench = get_benchmark("qhe139", style=a.style, split="heldout")
    result = run_eval(bench, generate, out=a.out, meta=meta,
                      rows_kwargs={"task_count": a.task_count})
    print(f"\nRAG PASS RATE: {result['passed']}/{result['total']} -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
