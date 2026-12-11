#!/usr/bin/env python3
"""Keep a verified SFT dataset in sync with the evaluation report of a checkpoint.

This is the dataset-side service of the loop:

    evaluation report (round_report_<id>.json/.md)
        -> is there a train-ready SFT dataset for THIS checkpoint?
            yes + sha matches receipt  -> nothing to do
            missing / stale / tampered -> rebuild via train/build_sft_dataset.py

The receipt written by ``build_sft_dataset`` is the contract: it names the
dataset path, row count, sha256, per-source counts, dedupe/attest drops and the
IBM n-gram overlap verdict. "Ensured" means: the dataset file exists, its row
count and sha256 equal the receipt, and ``train_ready`` is true.

Inputs it can discover for a checkpoint id (first match wins):
  train/out/knowledge_dataset_<id>_best.jsonl
  train/out/knowledge_dataset_<id>.jsonl
plus the always-on compliant corpora:
  train/out/synthetic_modern_corpus.jsonl
  train/out/migration_pair_corpus.jsonl  (optional)

Usage:
    python3 tools/ensure_sft_dataset.py --adapter-id c40 --check-only
    python3 tools/ensure_sft_dataset.py --adapter-id c40
    python3 tools/ensure_sft_dataset.py --scan            # every receipt found

Exit code 0 when every targeted checkpoint has a verified dataset, 1 otherwise.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

SYNTH = os.path.join(REPO, "train/out/synthetic_modern_corpus.jsonl")
MIGRATION = os.path.join(REPO, "train/out/migration_pair_corpus.jsonl")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _count_rows(path: str) -> int:
    n = 0
    with open(path, "rb") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def _paths(tag: str) -> dict:
    return {
        "receipt": os.path.join(REPO, f"results/sft_dataset_{tag}_receipt.json"),
        "dataset": os.path.join(REPO, f"train/out/sft_dataset_{tag}.jsonl"),
        "knowledge": [
            os.path.join(REPO, f"train/out/knowledge_dataset_{tag}_best.jsonl"),
            os.path.join(REPO, f"train/out/knowledge_dataset_{tag}.jsonl"),
        ],
    }


def verify(tag: str) -> dict:
    """Return {'status': 'exists'|'missing'|'stale', ...} for one checkpoint."""
    p = _paths(tag)
    out = {"checkpoint": tag, **{k: v for k, v in p.items() if k != "knowledge"}}
    if not os.path.isfile(p["receipt"]):
        return {**out, "status": "missing", "reason": "receipt_absent"}
    try:
        rcpt = json.load(open(p["receipt"]))
    except Exception as e:  # noqa: BLE001
        return {**out, "status": "stale", "reason": f"receipt_unreadable:{e}"}
    ds = rcpt.get("dataset") or {}
    path = ds.get("path") or p["dataset"]
    if not os.path.isabs(path):
        path = os.path.join(REPO, path)
    out["dataset"] = path
    if not os.path.isfile(path):
        return {**out, "status": "stale", "reason": "dataset_absent_in_receipt_path"}
    n_rows = _count_rows(path)
    sha = _sha256(path)
    problems = []
    if n_rows != ds.get("n_rows"):
        problems.append(f"rows {n_rows}!={ds.get('n_rows')}")
    if sha != ds.get("sha256"):
        problems.append(f"sha {sha[:16]}!={str(ds.get('sha256'))[:16]}")
    if not rcpt.get("train_ready"):
        problems.append("receipt train_ready=false")
    verdict = (rcpt.get("overlap") or {}).get("verdict")
    if verdict != "COMPLIANT_NO_PROBLEM_LEAKAGE":
        problems.append(f"overlap={verdict}")
    out.update({
        "status": "stale" if problems else "exists",
        "n_rows": n_rows,
        "sha256": sha,
        "receipt_train_ready": bool(rcpt.get("train_ready")),
        "overlap_verdict": verdict,
    })
    if problems:
        out["reason"] = "; ".join(problems)
    return out


def _nonempty_file(p):
    try:
        return os.path.isfile(p) and os.path.getsize(p) > 0
    except OSError:
        return False


def sources_for(tag: str) -> tuple[list[str], str]:
    """Return (sources, provenance).

    If a receipt already records the exact source list, reproduce from THAT so a
    rerun is byte-identical to what was verified (otherwise a heuristic rebuild
    silently changes the dataset, e.g. c40 134 -> 148 rows). Only when there is
    no receipt do we fall back to discovery.

    Sources are admitted only when non-empty: a zero-byte corpus makes
    build_sft_dataset.py reject the build (train_ready=false, rc=1) forever,
    deadlocking the SFT branch on that tag.
    """
    receipt = _paths(tag)["receipt"]
    if os.path.isfile(receipt):
        try:
            rcpt = json.load(open(receipt))
            recorded = [s.get("path") for s in rcpt.get("sources", [])]
            recorded = [s if os.path.isabs(s) else os.path.join(REPO, s)
                        for s in recorded if s]
            recorded = [s for s in recorded if _nonempty_file(s)]
            if recorded:
                return recorded, "receipt"
        except Exception:  # noqa: BLE001
            pass
    srcs = [SYNTH]
    if _nonempty_file(MIGRATION):
        srcs.append(MIGRATION)
    for k in _paths(tag)["knowledge"]:
        if _nonempty_file(k):
            srcs.append(k)
            break
    return [s for s in srcs if _nonempty_file(s)], "discovery"


def _load_receipt(tag: str):
    p = _paths(tag)["receipt"]
    if not os.path.isfile(p):
        return None
    try:
        return json.load(open(p))
    except Exception:  # noqa: BLE001
        return None


def _recorded_sources_unchanged(rcpt) -> bool:
    """True when every source the receipt was built from still has its recorded
    sha256. This is what licenses an attest-skip rebuild: if the inputs are
    byte-identical and the original build dropped zero rows at attest, then
    recomputing without the (dependency-heavy) execution gate reproduces the
    same rows exactly."""
    for s in rcpt.get("sources", []):
        p = s.get("path")
        want = s.get("sha256")
        if not p or not want:
            return False
        ap = p if os.path.isabs(p) else os.path.join(REPO, p)
        if not os.path.isfile(ap) or _sha256(ap) != want:
            return False
    return bool(rcpt.get("sources"))


def rebuild(tag: str) -> dict:
    srcs, provenance = sources_for(tag)
    if not srcs:
        return {"status": "error", "reason": "no_sources_found", "checkpoint": tag}
    rcpt = _load_receipt(tag)
    # Reproduce with the execution gate skipped ONLY when it is provably a
    # no-op: the original receipt dropped 0 rows at attest AND every source is
    # byte-identical to what was attested. Otherwise we must run attest=fail
    # (needs a grader-capable interpreter) to keep the leak/execute guarantee.
    attest_n = ((rcpt or {}).get("attest") or {}).get("n_dropped")
    skip_attest = (attest_n == 0 and rcpt is not None
                   and _recorded_sources_unchanged(rcpt))
    attest_arg = "skip" if skip_attest else "fail"
    want_sha = ((rcpt or {}).get("dataset") or {}).get("sha256")

    p = _paths(tag)
    cmd = [sys.executable, os.path.join(REPO, "train/build_sft_dataset.py")]
    for s in srcs:
        cmd += ["--source", s]
    cmd += ["--out", p["dataset"], "--receipt", p["receipt"],
            "--attest", attest_arg, "--runner", "local"]
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    res = {"checkpoint": tag, "sources_provenance": provenance,
           "attest_mode": attest_arg,
           "cmd": cmd, "returncode": proc.returncode,
           "stdout_tail": proc.stdout[-2000:], "stderr_tail": proc.stderr[-2000:]}
    if proc.returncode != 0:
        return {**res, "status": "error", "reason": "build_failed"}
    res.update(verify(tag))
    res["status"] = "rebuilt" if res.get("status") == "exists" else res.get("status", "error")
    # Acceptance gate: a rebuild that claims 'exists' must equal the artifact we
    # previously verified. A differing sha means the inputs drifted under us, so
    # we refuse to treat the new file as the verified best-checkpoint dataset.
    if res.get("status") == "rebuilt" and want_sha and res.get("sha256") != want_sha:
        res["status"] = "error"
        res["reason"] = (f"sha {str(res.get('sha256'))[:16]} != verified "
                         f"{str(want_sha)[:16]} under unchanged sources")
    return res


def ensure(tag: str, *, check_only: bool = False, force: bool = False) -> dict:
    v = verify(tag)
    if v["status"] == "exists" and not force:
        return {**v, "action": "none"}
    if check_only:
        return {**v, "action": "would_rebuild"}
    r = rebuild(tag)
    r["action"] = "rebuild"
    return r


import re

_TRUE_TABLE_ROW = re.compile(r"^\|\s*([A-Za-z][\w-]*)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|")


def _styles_from_md(path: str) -> dict:
    """Parse the '## TRUE evaluation' table from a round_report_*.md.

    Rows look like:  | hard_instruction | 25 | 139 | 18.0% | 24 | 1 | 0 |
    We scope to the TRUE-evaluation section and require cells 2 and 3 to be
    integers, which excludes the SAPO problem table (its 2nd cell is a task_id).
    """
    styles = {}
    section = None
    for line in open(path, encoding="utf-8"):
        s = line.rstrip("\n")
        if s.startswith("## "):
            section = s[3:].strip().lower()
            continue
        if not (section and section.startswith("true evaluation")):
            continue
        m = _TRUE_TABLE_ROW.match(s)
        if m:
            name, passed, total = m.group(1), int(m.group(2)), int(m.group(3))
            styles[name] = {"passed": passed, "total": total}
    return styles


def _styles_from_report(path: str) -> tuple[dict, str | None]:
    """Return (styles, adapter_path) from a round report, json or md."""
    if path.endswith(".json"):
        try:
            rep = json.load(open(path))
        except Exception:  # noqa: BLE001
            return {}, None
        styles = (rep.get("true_eval") or {}).get("styles") or {}
        return styles, (rep.get("adapter") or {}).get("path")
    return _styles_from_md(path), None


def best_from_reports() -> dict | None:
    """Return the checkpoint designated best by the evaluation *reports*.

    The round report (round_report_<tag>.json or .md) is the canonical artifact
    declaring a checkpoint's TRUE score across prompt styles. We rank by total
    TRUE passes over the styles the report covers, preferring reports with full
    dual-style coverage so a single-style number (e.g. qhe-only 52) cannot
    masquerade as the overall best. This is "based on the evaluation report for
    the so-far best checkpoint".
    """
    rd = os.path.join(REPO, "results")
    names = os.listdir(rd) if os.path.isdir(rd) else []
    # Prefer the .json variant when both exist, else fall back to .md.
    by_tag: dict[str, str] = {}
    for fn in names:
        if not fn.startswith("round_report_"):
            continue
        if fn.endswith(".json"):
            by_tag[fn[len("round_report_"):-len(".json")]] = os.path.join(rd, fn)
        elif fn.endswith(".md"):
            tag = fn[len("round_report_"):-len(".md")]
            by_tag.setdefault(tag, os.path.join(rd, fn))
    cands = []
    for tag, path in by_tag.items():
        styles, adapter = _styles_from_report(path)
        if not styles:
            continue
        total = sum(int(s.get("passed") or 0) for s in styles.values())
        qhe = int((styles.get("qhe_completion") or {}).get("passed") or 0)
        cands.append({"tag": tag, "total": total, "n_styles": len(styles),
                      "qhe": qhe,
                      "styles": {k: v.get("passed") for k, v in styles.items()},
                      "adapter": adapter, "report": os.path.basename(path)})
    if not cands:
        return None
    cands.sort(key=lambda c: (c["total"], c["n_styles"], c["qhe"]), reverse=True)
    best = cands[0]
    best["ranked"] = cands
    return best


def discover_tags() -> list[str]:
    """Checkpoint ids that have an evaluation report or a dataset receipt."""
    tags = set()
    rd = os.path.join(REPO, "results")
    for fn in os.listdir(rd) if os.path.isdir(rd) else []:
        if fn.startswith("round_report_") and fn.endswith((".json", ".md")):
            base = fn[len("round_report_"):].rsplit(".", 1)[0]
            tags.add(base)
        if fn.startswith("sft_dataset_") and fn.endswith("_receipt.json"):
            tags.add(fn[len("sft_dataset_"):-len("_receipt.json")])
        if fn.startswith("eval_") and fn.endswith(".json"):
            # eval_<id>_hard.json / eval_<id>_qhe.json
            stem = fn[len("eval_"):-len(".json")]
            for suf in ("_hard", "_qhe"):
                if stem.endswith(suf):
                    tags.add(stem[: -len(suf)])
    return sorted(t for t in tags if t and t not in ("dryrun", "refpass"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter-id", default="", help="checkpoint id (required unless --scan/--best)")
    ap.add_argument("--scan", action="store_true", help="ensure every discovered checkpoint")
    ap.add_argument("--best", action="store_true",
                    help="ensure only the best checkpoint named by the round reports")
    ap.add_argument("--check-only", action="store_true", help="report, do not build")
    ap.add_argument("--force", action="store_true", help="rebuild even when verified")
    a = ap.parse_args(argv)

    if a.best:
        b = best_from_reports()
        if not b:
            print(json.dumps({"ok": False, "reason": "no_round_reports"}, indent=2))
            return 1
        tags = [b["tag"]]
    elif a.scan:
        tags = discover_tags()
    elif a.adapter_id:
        tags = [a.adapter_id]
    else:
        ap.error("need --adapter-id, --scan or --best")

    results = [ensure(t, check_only=a.check_only, force=a.force) for t in tags]
    ok = all(r.get("status") in ("exists", "rebuilt") for r in results)
    print(json.dumps({"ok": ok, "results": results}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
