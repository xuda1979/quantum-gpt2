"""Stage 5: §4 leakage gate -- n-gram overlap between emitted rows and the
frozen IBM benchmark (both styles: prompt + canonical_solution).

Verdict is fail-closed: any overlap at >= `hard_n` triggers NON_COMPLIANT.
Short n (8) is reported for trend visibility only, because ordinary Qiskit
import lines are shared vocabulary, not task leakage.
"""

from __future__ import annotations

import json
import os
import re
from typing import Iterable

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
BENCH_DIR = os.path.join(REPO, "problems", "qhe139")
IBM_FILES = (
    "qiskit_humaneval_139_hard_instruction.jsonl",
    "qiskit_humaneval_139_qhe_completion.jsonl",
)

_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text or "")


def ngrams(toks: list[str], n: int) -> Iterable[tuple[str, ...]]:
    for i in range(len(toks) - n + 1):
        yield tuple(toks[i:i + n])


def load_ibm_texts(bench_dir: str = BENCH_DIR) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for fn in IBM_FILES:
        p = os.path.join(bench_dir, fn)
        if not os.path.exists(p):
            continue
        for line in open(p):
            if not line.strip():
                continue
            row = json.loads(line)
            for field in ("prompt", "canonical_solution", "test"):
                if row.get(field):
                    out.append((f"{row['task_id']}:{field}", row[field]))
    return out


def _row_texts(row: dict) -> list[str]:
    msgs = row.get("messages") or []
    return [m.get("content", "") for m in msgs]


def check(
    rows: list[dict],
    bench_dir: str = BENCH_DIR,
    bands: tuple[int, ...] = (8, 10, 13),
    hard_n: int = 10,
) -> dict:
    ibm = load_ibm_texts(bench_dir)
    index: dict[int, set[tuple[str, ...]]] = {
        n: set() for n in bands
    }
    for _label, text in ibm:
        toks = tokens(text)
        for n in bands:
            index[n].update(ngrams(toks, n))

    hits: dict[int, int] = {n: 0 for n in bands}
    hit_examples: dict[int, list[str]] = {n: [] for n in bands}
    bad_rows: list[str] = []
    for row in rows:
        row_hard = False
        for text in _row_texts(row):
            toks = tokens(text)
            for n in bands:
                for g in ngrams(toks, n):
                    if g in index[n]:
                        hits[n] += 1
                        if len(hit_examples[n]) < 5:
                            hit_examples[n].append(" ".join(g)[:120])
                        if n >= hard_n:
                            row_hard = True
                        break
        if row_hard:
            bad_rows.append(row.get("id", "<no-id>"))

    verdict = "COMPLIANT_NO_PROBLEM_LEAKAGE" if not bad_rows else "NON_COMPLIANT"
    return {
        "verdict": verdict,
        "hard_n": hard_n,
        "bands": {str(n): hits[n] for n in bands},
        "hit_examples": {str(n): hit_examples[n] for n in bands},
        "offending_rows": bad_rows,
        "ibm_fields_checked": len(ibm),
    }


def self_dedup(rows: list[dict]) -> dict:
    """Ensure emitted rows are unique (by id and by full content)."""
    ids, seen, dups = set(), set(), []
    for r in rows:
        rid = r.get("id")
        body = json.dumps(r.get("messages"), sort_keys=True)
        if rid in ids or body in seen:
            dups.append(rid)
        ids.add(rid)
        seen.add(body)
    return {"duplicates": dups, "unique_rows": len(rows) - len(dups)}
