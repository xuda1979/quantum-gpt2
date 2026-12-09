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
    """Select facts implicated by this round's failures, by symbol evidence.

    A fact is targeted iff its `symbol` literally occurs in at least one
    knowledge failure's stderr. This is the *discriminating* rule: two adapters
    that fail on different symbols get different fact sets even when they share
    failure classes (which they nearly always do). Correctness still depends on
    the failure's class matching the fact (a symbol may appear in an unrelated
    traceback frame), so we also require the class to be a knowledge class --
    the classifier already guarantees that for every fact's `cls`.

    We deliberately do NOT fall back to "emit every fact of a class that had
    any failure": at 17+ facts per fat class that floods the KB back into every
    round and erases the per-adapter signal. Failures whose symbol is not in
    the KB are instead *reported* (see `uncovered` in emit stats) so the human
    knows exactly which symbols to add next round -- the honest growth path.
    """
    by_symbol: dict[str, list[Fact]] = {}
    for fact in facts:
        if fact.symbol:
            by_symbol.setdefault(fact.symbol, []).append(fact)

    chosen: dict[str, tuple[Fact, str]] = {}
    for f in failures:
        if not f.is_knowledge:
            continue
        for sym, flist in by_symbol.items():
            if sym and sym in f.stderr_tail:
                for fact in flist:
                    chosen[fact.id] = (fact, "symbol_in_stderr")
    return list(chosen.values())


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

    # Surface knowledge failures whose symbol is not pinned by any KB fact so
    # the operator knows which symbols to add next round (the growth path).
    uncovered = []
    if not cfg.include_all_facts:
        symbols = [f.symbol for f in facts if f.symbol]
        for fl in failures:
            if fl.is_knowledge and not any(s in fl.stderr_tail for s in symbols):
                uncovered.append({"task_id": fl.task_id, "cls": fl.cls,
                                  "evidence": fl.evidence, "stderr_tail": fl.stderr_tail})

    rows: list[dict] = []
    stats = {"targeted_facts": len(chosen), "by_reason": {}, "rows_by_family": {},
             "uncovered_failures": len(uncovered), "uncovered": uncovered[:50]}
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
