"""Stage 4: emit SFT rows from attested facts, targeted by failure evidence.

The emitter is *evaluation-driven*: it does not dump the whole KB. It selects
the facts whose symbol/class is implicated by a given round's failures, so the
dataset always reflects "what this adapter currently gets wrong", which is the
whole point of re-running the harness per adapter.

Two row families are produced (identical schema to
`train/out/synthetic_modern_corpus.jsonl`: messages[] + id + synthetic +
source + reference_verified):

  rewrite   prompt shows the legacy (1.x) snippet, asks for the 2.x rewrite;
            answer = the attested modern snippet.  (mirrors how the model
            actually fails: it emits legacy code)
  qa        prompt states the rule as a knowledge question ("In Qiskit 2.x,
            how do you ...? It was `X` in 1.x."); answer = the snippet.

Rows are de-duplicated and (by the caller) passed through the IBM n-gram gate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from .kb import Fact

SYSTEM = (
    "You are an expert Qiskit programmer. Use the modern Qiskit 2.x API. "
    "Return only runnable Python code."
)
SOURCE = "train/knowledge_harness (eval-driven; NO IBM data)"


@dataclass
class EmitConfig:
    families: tuple[str, ...] = ("rewrite", "qa")
    max_rows_per_fact: int = 2
    include_all_facts: bool = False  # if False, only failure-targeted facts


def _targeted(facts: list[Fact], failures) -> list[Fact]:
    """Select facts implicated by this round's failures.

    A fact is targeted if any failure's evidence references its symbol, its
    class matches and the symbol appears in the stderr, or (fallback) the class
    matches and the KB has few enough facts that we widen. Kept deliberately
    simple and auditable.
    """
    fail_classes = {f.cls for f in failures if f.is_knowledge}
    fail_blob = " ".join(f.stderr_tail for f in failures)
    selected = []
    for fact in facts:
        sym = fact.symbol
        if sym and sym in fail_blob:
            selected.append((fact, "symbol_in_stderr"))
        elif fact.cls in fail_classes:
            selected.append((fact, "class_match"))
    return selected


def _row(rid: str, user: str, answer: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ],
        "id": rid,
        "synthetic": True,
        "source": SOURCE,
        "reference_verified": True,
    }


def emit(facts: list[Fact], failures, cfg: EmitConfig = EmitConfig()) -> tuple[list[dict], dict]:
    if cfg.include_all_facts:
        chosen = [(f, "include_all") for f in facts]
    else:
        chosen = _targeted(facts, failures)

    rows: list[dict] = []
    stats = {"targeted_facts": len(chosen), "by_reason": {}, "rows_by_family": {}}
    for fact, reason in chosen:
        stats["by_reason"][reason] = stats["by_reason"].get(reason, 0) + 1
        made = 0
        if "rewrite" in cfg.families:
            user = (
                f"Rewrite the following legacy Qiskit (1.x) code using the modern "
                f"Qiskit 2.x API. It fails because `{fact.symbol}` changed. "
                f"Fact: {fact.rule}\n\n```python\n{fact.legacy}```\n"
            )
            rows.append(_row(f"kh_rewrite_{fact.id}", user, fact.answer))
            stats["rows_by_family"]["rewrite"] = stats["rows_by_family"].get("rewrite", 0) + 1
            made += 1
        if "qa" in cfg.families and made < cfg.max_rows_per_fact:
            user = (
                f"In Qiskit 2.x, how do you correctly use `{fact.symbol}`? "
                f"{fact.rule}\nShow a minimal runnable example."
            )
            rows.append(_row(f"kh_qa_{fact.id}", user, fact.answer))
            stats["rows_by_family"]["qa"] = stats["rows_by_family"].get("qa", 0) + 1
    return rows, stats


def write_jsonl(rows: list[dict], path: str) -> None:
    import os
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
