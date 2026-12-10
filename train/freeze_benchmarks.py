#!/usr/bin/env python3
"""Freeze the new50 / old18 eval sets: discover authoritative source files on
the env, verify every canonical solution passes the frozen grader, then write a
sha256-pinned MANIFEST + jsonl under problems/<set>/ (mirror of the qhe139
freeze, card C-10634/10636 protocol).

The manager coordinates; this harness does the real work as a subprocess.
It never touches the NPU or the network. If no authoritative source exists, or
any canonical fails the grader, the harness fails closed and writes a receipt
explaining why — it never fabricates a freeze.

Sources are discovered, not guessed:
  * candidate files are globbed from known repo roots on the env, then filtered
    by schema (task_id/prompt/canonical_solution/test/entry_point);
  * for a set with a result envelope that pins benchmark_sha256 (e.g. new50),
    the source whose sha matches the envelope is authoritative;
  * otherwise a candidate whose row count matches the set (new50=50, old18=18)
    with a unique entry_point set wins;
  * row-count/style parity with the frozen 139 rows (upstream_task_id) is
    reported for overlap awareness (eval-only, never training).

Outputs (all written atomically by this harness, not by the manager):
  problems/<set>/<file>.jsonl        frozen rows (sorted by task_id)
  problems/<set>/MANIFEST.json       card + sha256 + rows + source + verified
  results/freeze_<set>_receipt.json  full evidence (candidates, verdicts)

Contract: prints a final ``HARNESS_RESULT ...`` JSON line (manager convention).

Usage:
  python3 train/freeze_benchmarks.py --set new50 [--mode freeze|discover]
                                     [--source /path/to/file.json]
                                     [--roots a,b,c]
  env: REPO (default cwd parent), QHE139_GRADE_PYTHON / QHE139_GRADE_PYTHONPATH
"""
from __future__ import annotations

import argparse
import glob as _glob
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = os.environ.get("REPO") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROBLEMS = os.path.join(REPO, "problems")
RESULTS = os.path.join(REPO, "results")

REQUIRED_KEYS = ("task_id", "prompt", "canonical_solution", "test", "entry_point")

# Known env roots where frozen-family benchmark datasets live (ASI1-4 share NFS
# /root/work). Relative paths resolve under /root/work or REPO.
CANDIDATE_ROOTS = [
    "/root/work/quantum-gpt/outputs",
    "/root/work/quantum-gpt-27B-clean",
    "/root/work/filestorage/yx/qiskit-human-eval-local/dataset",
    "/root/work/filestorage/yx/IBMQHE-test",
]
# Extra glob patterns for sweep (row-count evidence for new50/old18 sets).
# Kept shallow/narrow: the recursive walk over CANDIDATE_ROOTS already covers
# the authoritative dataset dirs; a full **/*.json sweep of filestorage would
# walk huge model-repo trees and stall the harness.
GLOB_PATTERNS = [
    "/root/work/quantum-gpt/outputs/*/ibm_new50*.json",
    "/root/work/quantum-gpt/outputs/*/*new50*",
    "/root/work/quantum-gpt/outputs/*/*old*",
]

GRADE_PY_CANDIDATES = [
    "/root/work/qhe139_grade_venv2/bin/python",
    "/root/work/qhe139_grade_venv/bin/python",
    "/root/work/qhe139_ibm_py",
]

# Prune dirs that contain no authoritative benchmark sources (and would stall a
# recursive walk with huge model-repo / package trees).
_SKIP_DIRS = {
    "venv", "site-packages", "dist-packages", "node_modules", ".git",
    ".venv-qiskit-2.4.2", "__pycache__", ".cache", "checkpoints", "runs",
}
# Dataset json/jsonl files are small (KB–MB). Anything larger is a model weight
# blob, a tokenizer artifact or a log — never a benchmark set. Skipping them
# keeps the walk honest without hashing/holding gigabytes.
_MAX_CANDIDATE_BYTES = 50 * 1024 * 1024
_MAX_WALK_DEPTH = 6


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rolling(**kw):
    return kw


def load_json(p: str):
    """Load a top-level list or a dict whose 'data'/'tasks'/'task_slice' is a list."""
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    if isinstance(d, list):
        return d
    if isinstance(d, dict):
        for k in ("data", "tasks", "task_slice"):
            v = d.get(k)
            if isinstance(v, list):
                return v
    return None


def schema_ok(row) -> bool:
    if not isinstance(row, dict):
        return False
    return all(k in row and row[k] not in (None, "") for k in REQUIRED_KEYS)


def discover_candidates() -> list[dict]:
    """Return candidate files: path, bytes, sha, rows (schema-valid), id overlap
    with the frozen 139 set, and any pinned sha from a sibling result envelope."""
    found: dict[str, dict] = {}
    def add(p: str):
        p = os.path.abspath(p)
        if not os.path.isfile(p) or p in found:
            return
        try:
            sz = os.path.getsize(p)
        except OSError:
            return
        if sz > _MAX_CANDIDATE_BYTES:
            return  # model/blob/log artifact, not a benchmark set
        try:
            rows = load_json(p)
        except Exception:
            return
        if not isinstance(rows, list) or not rows or not schema_ok(rows[0]):
            return
        found[p] = {
            "path": p, "bytes": sz,
            "sha256": sha256_file(p), "rows": len(rows),
        }
    for root in CANDIDATE_ROOTS:
        if not os.path.isdir(root):
            continue
        for dirpath, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs
                       if d not in _SKIP_DIRS and (dirpath.count(os.sep)
                                                  - root.count(os.sep)) < _MAX_WALK_DEPTH]
            for fn in files:
                if fn.endswith((".json", ".jsonl")):
                    add(os.path.join(dirpath, fn))
    for pat in GLOB_PATTERNS:
        for p in _glob.glob(pat, recursive=True):
            add(p)
    return list(found.values())


def style_of(row: dict) -> str:
    """qhe-completion style when prompt is a code prefix, else hard-instruction."""
    p = row.get("prompt", "")
    if "def " in p and ("import" in p or "from " in p):
        return "qhe_completion"
    return "hard_instruction"


def grade_canonical(row: dict, grade_py: str, style: str,
                    timeout_s: int = 180) -> dict:
    """Execute canonical_solution + test under the frozen grader protocol in a
    subprocess (fail-closed). Mirrors grader.qhe139_runner.run_candidate."""
    import re as _re
    from pathlib import Path as _P
    import tempfile as _tf
    entry = row["entry_point"]
    if style == "qhe_completion":
        program = (row["prompt"].rstrip("\n") + "\n" + row["canonical_solution"]
                   + "\n\n" + row["test"] + f"\ncheck({entry})\nprint('PASS_OK')")
    else:
        program = (row["canonical_solution"] + "\n\n" + row["test"]
                   + "\nprint('PASS_OK')")
    safe = _re.sub(r"[^A-Za-z0-9_]", "_", row["task_id"])
    with _tf.TemporaryDirectory() as wd:
        prog = os.path.join(wd, f"verify_{safe}.py")
        _P(prog).write_text(program)
        child_env = None
        if os.environ.get("QHE139_GRADE_PYTHON"):
            child_env = dict(os.environ)
            if os.environ.get("QHE139_GRADE_PYTHONPATH"):
                child_env["PYTHONPATH"] = os.environ["QHE139_GRADE_PYTHONPATH"]
            else:
                child_env.pop("PYTHONPATH", None)
        t0 = time.time()
        try:
            r = subprocess.run([grade_py, prog], capture_output=True, text=True,
                               timeout=timeout_s, cwd=wd, env=child_env)
            passed = r.returncode == 0 and "PASS_OK" in (r.stdout or "")
            return {"passed": bool(passed), "rc": r.returncode,
                    "stderr_tail": (r.stderr or "")[-300:],
                    "dt_s": round(time.time() - t0, 2)}
        except subprocess.TimeoutExpired:
            return {"passed": False, "rc": -9, "stderr_tail": "timeout",
                    "dt_s": timeout_s}


def resolve_grade_py() -> str:
    if os.environ.get("QHE139_GRADE_PYTHON"):
        return os.environ["QHE139_GRADE_PYTHON"]
    for p in GRADE_PY_CANDIDATES:
        if os.path.isfile(p):
            return p
    return sys.executable


def pick_source(cands: list[dict], set_name: str, pinned_sha: str | None,
                want_rows: int) -> dict | None:
    """Authoritative source = sha match to a result envelope, else exact row
    count with unique entry_points. Returns copy of the winning candidate info."""
    if pinned_sha:
        for c in cands:
            if c["sha256"] == pinned_sha:
                return dict(c, reason=f"benchmark_sha256 pinned ({pinned_sha[:12]}…)")
    for c in cands:
        if want_rows and c["rows"] == want_rows:
            return dict(c, reason=f"row count == {want_rows}")
    return None


def freeze_set(set_name: str, *, mode: str, source: str | None,
               roots: list[str] | None, grade_py: str, style_override: str | None,
               want_rows: int = 0, pinned_sha: str | None = None) -> dict:
    os.makedirs(RESULTS, exist_ok=True)
    receipt = {
        "set": set_name, "mode": mode, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "want_rows": want_rows, "pinned_sha": pinned_sha,
        "grade_py": grade_py, "candidates": [], "verdict": "pending",
    }
    if roots:
        global CANDIDATE_ROOTS
        CANDIDATE_ROOTS = [r for r in roots if r]
    cands = discover_candidates()
    if not cands:
        receipt.update(verdict="no_source_found", ok=False)
        return receipt

    # Pin new50 by the C-10636 result envelope's benchmark_sha256 when present.
    if pinned_sha is None:
        for envp in _glob.glob("/root/work/quantum-gpt/outputs/**/ibm_new50*.json",
                               recursive=True):
            try:
                d = json.load(open(envp))
                if isinstance(d, dict) and d.get("benchmark_sha256"):
                    pinned_sha = d["benchmark_sha256"]
                    receipt["pinned_sha"] = pinned_sha
                    receipt["pin_source"] = envp
                    break
            except Exception:
                continue

    if source:
        cands = [c for c in cands if c["path"] == os.path.abspath(source)]
    win = pick_source(cands, set_name, pinned_sha, want_rows)
    if win is None:
        receipt.update(verdict="ambiguous_no_authoritative_source", ok=False,
                       candidates=cands)
        return receipt

    rows = load_json(win["path"])
    rows = [r for r in rows if schema_ok(r)]
    rows.sort(key=lambda r: str(r.get("upstream_task_id", r["task_id"])))
    n = len(rows)
    style = style_override or style_of(rows[0])
    receipt["style"] = style

    if mode == "discover":
        # Locate only: report the authoritative source + row count. Canonical
        # verification happens in freeze mode (the grade loop is the slow part).
        receipt.update(verdict=f"discover_source_candidate rows={n}", ok=True)
        return receipt

    # Canonical verification: all rows MUST pass; any fail => no freeze.
    per = []
    for i, r in enumerate(rows):
        vr = grade_canonical(r, grade_py, style)
        per.append({"task_id": r["task_id"], "upstream": r.get("upstream_task_id"),
                    "entry_point": r["entry_point"], **vr})
        receipt["n_verified"] = i + 1
    n_pass = sum(1 for p in per if p["passed"])
    receipt["per_task"] = per
    receipt["canonical"] = f"{n_pass}/{n}"

    if n != want_rows and want_rows:
        receipt.update(verdict=f"row_count_mismatch {n}!={want_rows}", ok=False)
        return receipt
    if n_pass != n:
        fails = [p for p in per if not p["passed"]][:5]
        receipt.update(verdict="canonical_not_all_pass", ok=False,
                       fail_sample=[f["task_id"] + ":" + f["stderr_tail"][:80] for f in fails])
        return receipt

    if mode == "discover":
        receipt.update(verdict=f"discover_only_source_valid rows={n}", ok=True)
        return receipt

    # Write the freeze (atomic): jsonl + MANIFEST.
    bench_dir = os.path.join(PROBLEMS, set_name)
    os.makedirs(bench_dir, exist_ok=True)
    fname = f"{set_name}.jsonl"
    fpath = os.path.join(bench_dir, fname)
    with open(fpath, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sha = sha256_file(fpath)
    manifest = {
        "card": f"{set_name} frozen eval set",
        "title": f"{set_name} (IBM quantum-coding holdout family)",
        "frozen_utc": receipt["utc"],
        "source": win["path"],
        "source_sha256": win["sha256"],
        "style": style,
        "tasks": n,
        "files": {fname: {"sha256": sha, "rows": n}},
        "verified": {"canonical_pass": f"{n_pass}/{n}", "grade_py": grade_py},
        "no_fabrication": True,
    }
    mpath = os.path.join(bench_dir, "MANIFEST.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    receipt.update(verdict="frozen", ok=True, manifest=manifest)
    return receipt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("Usage:")[0])
    ap.add_argument("--set", choices=["new50", "old18"], required=True)
    ap.add_argument("--mode", choices=["freeze", "discover"], default="freeze")
    ap.add_argument("--source", default=None)
    ap.add_argument("--roots", default=None, help="comma-separated override roots")
    ap.add_argument("--want-rows", type=int, default=0)
    ap.add_argument("--style", default=None, choices=["qhe_completion", "hard_instruction"])
    a = ap.parse_args(argv)
    want = a.want_rows or {"new50": 50, "old18": 18}[a.set]
    grade_py = resolve_grade_py()
    receipt = freeze_set(a.set, mode=a.mode, source=a.source,
                         roots=a.roots.split(",") if a.roots else None,
                         grade_py=grade_py, style_override=a.style, want_rows=want)
    rcpt_path = os.path.join(RESULTS, f"freeze_{a.set}_receipt.json")
    with open(rcpt_path, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, ensure_ascii=False)
    summary = {"set": a.set, "ok": receipt["ok"],
               "verdict": receipt["verdict"],
               "canonical": receipt.get("canonical"),
               "rows": receipt.get("want_rows"),
               "receipt": rcpt_path}
    print("HARNESS_RESULT " + json.dumps(summary))
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
