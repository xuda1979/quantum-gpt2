"""Optional RAG overlay: prepend a websearch-derived knowledge paragraph to a
problem's chat ``messages`` before generation.

This is the eval/training-side adapter for
``train.knowledge_harness.websearch``. It is *opt-in* and fail-soft: if the
search/processing step yields nothing, the original messages are returned
unchanged, so an offline run behaves exactly like the plain harness.

Usage:

    from evals.supplement import make_supplementer
    inject = make_supplementer(max_words=180)          # or None -> passthrough
    ...
    text = generate(inject(benchmark, task))

The paragraph is inserted into the last user message, above the problem
statement, with an explicit instruction to use it for current-API correctness.
It never contains benchmark answer code (public docs only).
"""
from __future__ import annotations

import os
import sys

from train.knowledge_harness.websearch import format_supplement

BLOCK_HEADER = "Relevant reference notes"


def _problem_text(messages) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            return m.get("content", "")
    return ""


def make_supplementer(*, max_words: int = 180, query: str | None = None,
                      enabled: bool = True, cache_dir: str | None = None):
    """Return ``inject(messages) -> messages`` or a passthrough if disabled.

    ``cache_dir`` (optional): on-disk JSON cache keyed by the problem text, so a
    repeated eval or a training epoch reuses the same paragraph instead of
    re-searching (deterministic + cheap).
    """
    if not enabled:
        return lambda messages: messages

    cache: dict[str, str] = {}
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)

    def _lookup(problem: str) -> str:
        if problem in cache:
            return cache[problem]
        block = ""
        if cache_dir:
            import hashlib
            import json
            key = hashlib.sha256(problem.encode()).hexdigest()[:16]
            path = os.path.join(cache_dir, f"ws_{key}.json")
            if os.path.isfile(path):
                try:
                    block = json.load(open(path)).get("block", "")
                    cache[problem] = block
                    return block
                except Exception:  # noqa: BLE001
                    pass
        try:
            block = format_supplement(problem, query=query, max_words=max_words)
        except Exception as e:  # noqa: BLE001 - never break eval
            print(f"[supplement] disabled for this task: {type(e).__name__}: {e}",
                  file=sys.stderr)
            block = ""
        cache[problem] = block
        if cache_dir and block:
            import json
            key = hashlib.sha256(problem.encode()).hexdigest()[:16]
            path = os.path.join(cache_dir, f"ws_{key}.json")
            try:
                json.dump({"problem_sha": key, "block": block}, open(path, "w"))
            except Exception:  # noqa: BLE001
                pass
        return block

    def inject(messages):
        problem = _problem_text(messages)
        block = _lookup(problem)
        if not block or BLOCK_HEADER not in block:
            return messages
        merged = []
        injected = False
        for m in messages:
            if not injected and m.get("role") == "user" and \
                    m.get("content", "") == problem:
                merged.append({"role": "user",
                               "content": block + "\n\n" + problem})
                injected = True
            else:
                merged.append(m)
        return merged

    return inject
