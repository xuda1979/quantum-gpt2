"""Stage 2: deterministic, LLM-free failure classification.

Reads an adapter-eval envelope (`.json` or `.jsonl`) and turns each *failed*
task into a normalized record with a knowledge *class*. Classes isolate the
part of the failure that is *hard knowledge* (API surface facts) from the part
that is reasoning/logic (semantic assertions).

Knowledge classes  -> eligible for SFT emission:
    removed_api_import   Name no longer importable (`from qiskit import execute`)
    removed_api_call     Module missing on import (`qiskit.test`, `qiskit.opflow`)
    kwarg_error          wrong/renamed keyword argument
    attribute_error      attribute no longer present on an object
    name_error           bare NameError
    type_error           TypeError (wrong argument types / arity)
    syntax_error         SyntaxError / IndentationError
    truncation           output cut mid-statement (unterminated string / '(')

Non-knowledge classes (reported, never emitted):
    assertion_semantic   AssertionError / wrong output == logic, not facts
    timeout              EXEC_TIMEOUT
    other                anything else

The private `_extract_kind` helper is intentionally string-only: eval
envelopes store a `stderr_tail` (last ~400 chars), not a live traceback, so
classification must survive on the tail alone.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict, field
from typing import Iterable

KNOWLEDGE_CLASSES = frozenset({
    "removed_api_import", "removed_api_call", "kwarg_error",
    "attribute_error", "name_error", "type_error",
    "syntax_error", "truncation",
})
NON_KNOWLEDGE_CLASSES = frozenset({"assertion_semantic", "timeout", "other"})
ALL_CLASSES = KNOWLEDGE_CLASSES | NON_KNOWLEDGE_CLASSES

# Qiskit 1.x symbols removed/relocated in 2.x. Used to decide whether an
# import failure is a *knowledge* gap (a real removed symbol) versus a plain
# typo / missing optional dependency (-> "other").
REMOVED_1X_SYMBOLS = (
    "execute", "Unroller", "Aer", "BasicAer", "FakeKyoto", "FakeCairo",
    "FakeProvider", "fake_provider", "providers.aer", "opflow", "qiskit.test",
    "qiskit.tools", "qiskit.extensions", "qiskit.circuit.random",
    "IfElseOp", "ForLoop", "ALAPSchedule", "ASAPSchedule", "Sampler",
    "Estimator", "UnitaryGate.control", "qiskit.qasm.qasm2",
)

_ERR_RE = re.compile(r"(?P<exc>[A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Timeout))\b")
_MISSING = re.compile(
    r"(?:No module named '?(?P<mod>[^'\"\s]+)'?|cannot import name '?(?P<name>[^'\"\s]+)'?)"
)


@dataclass
class FailureRecord:
    task_id: str
    style: str
    passed: bool
    exc_type: str
    cls: str
    is_knowledge: bool
    stderr_tail: str
    evidence: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


def _extract_kind(stderr: str) -> tuple[str, dict]:
    """Return (exception-type-string, extra-evidence)."""
    s = stderr or ""
    if "EXEC_TIMEOUT" in s or "Timeout" in s:
        return "Timeout", {}
    exc = ""
    for m in _ERR_RE.finditer(s):
        exc = m.group("exc")
    ev: dict = {}
    mm = _MISSING.search(s)
    if mm:
        if mm.group("mod"):
            ev["missing_module"] = mm.group("mod")
        if mm.group("name"):
            ev["missing_name"] = mm.group("name")
    # wrong/missing keyword argument
    kw = re.search(r"(?:unexpected keyword argument|got an unexpected keyword argument) '([^']+)'", s)
    if kw:
        ev["kwarg"] = kw.group(1)
    attr = re.search(r"module '([^']+)' has no attribute '([^']+)'", s)
    if attr:
        ev["module"], ev["attribute"] = attr.group(1), attr.group(2)
    else:
        a2 = re.search(r"has no attribute '([^']+)'", s)
        if a2:
            ev["attribute"] = a2.group(1)
    nme = re.search(r"name '([^']+)' is not defined", s)
    if nme:
        ev["name"] = nme.group(1)
    return exc or "<none>", ev


def _classify_one(stderr: str) -> tuple[str, dict]:
    exc, ev = _extract_kind(stderr)
    blob = " ".join([stderr or "", *
                     [str(v) for v in ev.values() if isinstance(v, str)]])
    has_removed = any(sym in blob for sym in REMOVED_1X_SYMBOLS)
    if exc == "Timeout":
        return "timeout", ev
    if exc in ("ImportError", "ModuleNotFoundError"):
        # a removed 1.x symbol => real knowledge gap; otherwise a typo/optional dep
        if not has_removed:
            return "other", ev
        # missing whole module (qiskit.test) -> removed_api_call;
        # missing a name from an existing module (from qiskit import execute) -> import
        return ("removed_api_call" if exc == "ModuleNotFoundError"
                else "removed_api_import"), ev
    if exc in ("AttributeError",):
        return "attribute_error", ev
    if exc in ("NameError",):
        return "name_error", ev
    if exc in ("TypeError",):
        return "kwarg_error" if "keyword argument" in blob else "type_error", ev
    if exc in ("SyntaxError", "IndentationError"):
        # unterminated constructs are truncation symptoms, not grammar lessons
        if any(t in blob for t in ("unterminated", "never closed",
                                   "unexpected EOF", "was never closed")):
            return "truncation", ev
        return "syntax_error", ev
    if exc in ("AssertionError",):
        return "assertion_semantic", ev
    return "other", ev


def records_from_envelope(envelope: dict) -> list[FailureRecord]:
    """Normalize every *failed* task in one eval envelope."""
    style = envelope.get("style") or envelope.get("stub") or "unknown"
    out: list[FailureRecord] = []
    for t in envelope.get("per_task", []):
        if t.get("passed"):
            continue
        cls, ev = _classify_one(t.get("stderr_tail", ""))
        out.append(FailureRecord(
            task_id=t.get("task_id", ""),
            style=style,
            passed=False,
            exc_type=_extract_kind(t.get("stderr_tail", ""))[0],
            cls=cls,
            is_knowledge=cls in KNOWLEDGE_CLASSES,
            stderr_tail=t.get("stderr_tail", ""),
            evidence=ev,
        ))
    return out


def _iter_envelopes(path: str) -> Iterable[dict]:
    with open(path) as f:
        head = f.read(1)
        f.seek(0)
        if head == "[":
            for env in json.load(f):
                yield env
        elif head == "{":
            try:
                obj = json.load(f)
                if "per_task" in obj:
                    yield obj
                    return
            except json.JSONDecodeError:
                pass
            f.seek(0)
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    if "per_task" in obj:
                        yield obj
        else:
            raise SystemExit(f"unrecognized eval file: {path}")


def load_eval(paths: Iterable[str]) -> list[FailureRecord]:
    recs: list[FailureRecord] = []
    for p in paths:
        for env in _iter_envelopes(p):
            recs.extend(records_from_envelope(env))
    return recs
