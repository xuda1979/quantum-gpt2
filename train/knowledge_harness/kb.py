"""Stage 3: the knowledge base.

A knowledge base (KB) is a JSONL file of *attested facts* about API-surface
knowledge. It is the human-curated, growing part of the harness: each new
adapter round adds the facts its failures reveal; nothing is derived from
benchmark text.

Fact schema (one JSON object per line):

    id            stable fact id (dedupe key across rounds)
    cls           knowledge class this fact addresses
    symbol        the API symbol / import under discussion
    legacy        a wrong (Qiskit-1.x) code snippet shown in the *user* prompt
    answer        the correct modern snippet (assistant target); must execute
    rule          one-line statement of the fact ("execute removed: use ...")
    new_import    the import line that replaces the removed one (may be "")
    tags          list[str] for retrieval / reporting

`attest()` executes every fact's `answer` through a Runner and drops (never
silently keeps) any fact whose answer fails to run. This is the same
fail-closed discipline as the eval graders: unverified answers never reach SFT.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict


@dataclass
class Fact:
    id: str
    cls: str
    symbol: str
    legacy: str
    answer: str
    rule: str
    new_import: str = ""
    tags: list | None = None

    def as_dict(self) -> dict:
        d = asdict(self)
        d["tags"] = d.get("tags") or []
        return d


def load_kb(path: str) -> list[Fact]:
    facts = []
    for line in open(path):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        d = json.loads(line)
        facts.append(Fact(**{k: d[k] for k in
                             ("id", "cls", "symbol", "legacy", "answer", "rule")
                             if k in d},
                          new_import=d.get("new_import", ""),
                          tags=d.get("tags")))
    seen = set()
    for f in facts:
        if f.id in seen:
            raise SystemExit(f"duplicate fact id: {f.id}")
        seen.add(f.id)
    return facts


def attest(facts: list[Fact], runner, timeout_s: int = 90) -> tuple[list[Fact], list[dict]]:
    """Return (verified_facts, drops). A fact passes only if its answer runs."""
    verified, drops = [], []
    for f in facts:
        ok, detail = runner.run_python(f.answer, timeout_s=timeout_s)
        if ok:
            verified.append(f)
        else:
            drops.append({"fact_id": f.id, "reason": "answer_failed_to_execute",
                          "detail": detail})
    return verified, drops


def kb_sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
