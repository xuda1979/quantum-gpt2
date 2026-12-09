#!/usr/bin/env python3
"""Evaluation-driven knowledge-SFT dataset harness (reusable CLI).

Usage
-----
One-command round (this is all a new adapter needs):

    python3 -m train.knowledge_harness.harness run \
        --eval results/eval_<adapter>_hard.json results/eval_<adapter>_qhe.json \
        --kb   train/knowledge_harness/kb_qiskit_1x_to_2x.jsonl \
        --out  train/out/knowledge_dataset_<adapter>.jsonl \
        --receipt results/knowledge_dataset_<adapter>_receipt.json \
        --runner local            # or shell:... / http:http://127.0.0.1:PORT

Stages (each also runnable alone):
    classify  eval envelope(s) -> failure records + class histogram
    attest    KB facts         -> verified facts (answers executed)
    emit      verified facts + failures -> SFT rows
    overlap   SFT rows         -> IBM n-gram verdict

`run` chains them and writes a single receipt (adapter id, input sha256,
class histogram, KB sha256, verified/dropped facts, row counts, overlap
verdict, row sha256) for §4 evidence and cross-round comparability.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

from . import classify, emit, kb, overlap, runner

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
DEFAULT_KB = os.path.join(HERE, "kb_qiskit_1x_to_2x.jsonl")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _histogram(failures) -> dict:
    h: dict[str, int] = {}
    for f in failures:
        h[f.cls] = h.get(f.cls, 0) + 1
    return dict(sorted(h.items(), key=lambda kv: -kv[1]))


def cmd_classify(args) -> int:
    failures = classify.load_eval(args.eval)
    out = {
        "n_failures": len(failures),
        "histogram": _histogram(failures),
        "knowledge_failures": sum(f.is_knowledge for f in failures),
        "records": [f.as_dict() for f in failures],
    }
    if args.out:
        _dump(out, args.out)
    else:
        print(json.dumps({k: out[k] for k in
                          ("n_failures", "histogram", "knowledge_failures")}, indent=2))
    return 0


def cmd_attest(args) -> int:
    facts = kb.load_kb(args.kb)
    r = runner.build_runner(args.runner)
    verified, drops = kb.attest(facts, r)
    out = {"kb": args.kb, "kb_sha256": kb.kb_sha256(args.kb),
           "runner": args.runner, "n_facts": len(facts),
           "n_verified": len(verified), "n_dropped": len(drops), "drops": drops,
           "verified_ids": [f.id for f in verified]}
    if args.out:
        _dump(out, args.out)
    else:
        print(json.dumps(out, indent=2))
    return 0 if not drops else 1


def cmd_emit(args) -> int:
    failures = classify.load_eval(args.eval)
    facts_all = kb.load_kb(args.kb)
    r = runner.build_runner(args.runner)
    verified, drops = kb.attest(facts_all, r)
    cfg = emit.EmitConfig(families=tuple(args.families),
                          include_all_facts=args.include_all_facts)
    rows, stats = emit.emit(verified, failures, cfg)
    ov = overlap.check(rows)
    out = {"n_rows": len(rows), "stats": stats, "overlap": ov,
           "attest_drops": drops}
    if args.out:
        emit.write_jsonl(rows, args.out)
        print(f"wrote {len(rows)} rows -> {args.out}", file=sys.stderr)
    if args.receipt:
        _dump(out, args.receipt)
    else:
        print(json.dumps({"n_rows": len(rows), "stats": stats,
                          "overlap_verdict": ov["verdict"]}, indent=2))
    return 0


def cmd_overlap(args) -> int:
    rows = [json.loads(l) for l in open(args.dataset) if l.strip()]
    out = overlap.check(rows)
    out["self_dedup"] = overlap.self_dedup(rows)
    print(json.dumps(out, indent=2))
    return 0 if out["verdict"] == "COMPLIANT_NO_PROBLEM_LEAKAGE" else 1


def cmd_run(args) -> int:
    evals = list(args.eval)
    failures = classify.load_eval(evals)
    facts_all = kb.load_kb(args.kb)
    r = runner.build_runner(args.runner)
    verified, attest_drops = kb.attest(facts_all, r)
    cfg = emit.EmitConfig(families=tuple(args.families),
                          include_all_facts=args.include_all_facts)
    rows, emit_stats = emit.emit(verified, failures, cfg)
    ov = overlap.check(rows)
    dedup = overlap.self_dedup(rows)

    adapter = args.adapter or "unknown"
    receipt = {
        "adapter_id": adapter,
        "inputs": [{"path": p, "sha256": _sha256(p)} for p in evals],
        "kb": {"path": args.kb, "sha256": kb.kb_sha256(args.kb)},
        "runner": args.runner,
        "failures": {"n": len(failures), "histogram": _histogram(failures),
                     "knowledge_failures": sum(f.is_knowledge for f in failures)},
        "attest": {"n_facts": len(facts_all), "n_verified": len(verified),
                   "n_dropped": len(attest_drops), "drops": attest_drops},
        "emit": emit_stats,
        "overlap": ov,
        "self_dedup": dedup,
        "dataset": {"path": args.out, "n_rows": len(rows),
                    "sha256": None},
    }
    emit.write_jsonl(rows, args.out)
    receipt["dataset"]["sha256"] = _sha256(args.out)
    if args.receipt:
        _dump(receipt, args.receipt)
        print(f"receipt -> {args.receipt}", file=sys.stderr)

    print(json.dumps({
        "adapter_id": adapter,
        "failures": receipt["failures"]["histogram"],
        "n_verified_facts": len(verified),
        "n_rows": len(rows),
        "overlap_verdict": ov["verdict"],
        "dataset": args.out,
    }, indent=2))
    ok = (ov["verdict"] == "COMPLIANT_NO_PROBLEM_LEAKAGE"
          and not dedup["duplicates"] and len(rows) > 0)
    return 0 if ok else 1


def _dump(obj: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--kb", default=DEFAULT_KB)
        sp.add_argument("--runner", default="local",
                        help="local | shell:<cmd> | http:<url>")

    c = sub.add_parser("classify"); c.add_argument("--eval", nargs="+", required=True)
    c.add_argument("--out"); c.set_defaults(func=cmd_classify)
    a = sub.add_parser("attest"); common(a); a.add_argument("--out")
    a.set_defaults(func=cmd_attest)
    e = sub.add_parser("emit")
    e.add_argument("--eval", nargs="+", required=True); common(e)
    e.add_argument("--out", required=True); e.add_argument("--receipt")
    e.add_argument("--families", nargs="+", default=["rewrite", "qa"])
    e.add_argument("--include-all-facts", action="store_true")
    e.set_defaults(func=cmd_emit)
    o = sub.add_parser("overlap"); o.add_argument("--dataset", required=True)
    o.set_defaults(func=cmd_overlap)
    r = sub.add_parser("run")
    r.add_argument("--eval", nargs="+", required=True); common(r)
    r.add_argument("--out", required=True); r.add_argument("--receipt")
    r.add_argument("--adapter", default="")
    r.add_argument("--families", nargs="+", default=["rewrite", "qa"])
    r.add_argument("--include-all-facts", action="store_true")
    r.set_defaults(func=cmd_run)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
