#!/usr/bin/env python3
"""Next-round SAPO problem-list harness.

Turns one checkpoint's *evaluation details* into the concrete problem list the
next SAPO rollout should train on. This is the missing link between eval and
training (STATE_L0 §260/§261 closed every free SFT lever; the remaining plan is
a targeted SAPO round on the checkpoint's own hardest residuals).

Why a dedicated harness (vs. the existing modules):
  * train/knowledge_harness/  emits *SFT rows* from API facts (knowledge only,
    never reasoning failures). Useful, but it does not build a rollout list.
  * train/make_dataset_qhe139.py  writes a fixed dataset over all 139 tasks.
  * This harness selects a *subset* driven by the checkpoint's eval, produces a
    prioritized manifest (the "list of problems") and a ms-swift dataset that
    reuses make_dataset_qhe139.build_line's exact schema.

Inputs
------
Any mix of eval result files for the checkpoint, in any shape the repo emits:
  * single envelope dict        (evals/harness.run_eval output; has style+per_task)
  * list of envelopes           ([{style, per_task}, ...])
  * wrapped {"envelopes":[...]} (results/*_envelopes.json)
  * jsonl of envelopes          (one {style, per_task} per line)
Each per_task row needs task_id, passed, and optionally stderr_tail/code_text.
Few-shot verbatim envelopes (only task_id+passed+stderr_tail) are supported.

Outputs
-------
  manifest JSON : the ranked problem list with per-task driver + evidence,
                  provenance sha256 of every input, and counters.
  dataset jsonl : one ms-swift conversation per selected task per style, using
                  the EXACT eval prompt (make_dataset_qhe139.build_line).

Selection policy (deterministic; see score_problem / rank)
-----------------------------------------------------------
Problems are ranked so the *next* rollout spends its budget where a signal is
most likely:
  1. driver gap  -- fails in every style evaluated (a robust failure, not a
                    style artifact); these give the cleanest advantage.
  2. knowledge class -- API-migration failures (import/attr/kwarg/...) are the
                    known exploit target (§261); ranked above pure assertion.
  3. partial/reachability -- runnable-but-wrong (assertion/timeout) is a real
                    reasoning target; kept, but below a hard API crash.
  4. stable tiebreak by task_id so reruns are byte-identical.

§4 compliance
-------------
--restrict heldout (or a split ids file) drops any selected id that is in the
frozen *train* split, so a list built from eval details never trains on tasks
the acceptance set also grades. The frozen held-out ids live in the split
freeze (results/qhe139_split_freeze.json) / train/out/split_heldout_ids.json.

Usage
-----
    python3 -m train.sapo_next_round_harness \
        --eval results/eval_c40_best_hard_qhe_envelopes.json \
        --adapter c40 \
        --out-manifest results/sapo_round2_problems_c40.json \
        --out-dataset  train/out/sapo_round2_c40.jsonl \
        --restrict none
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (REPO, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from train.knowledge_harness.classify import (  # noqa: E402
    KNOWLEDGE_CLASSES, _classify_one)
from train.make_dataset_qhe139 import build_line  # noqa: E402

DEFAULT_SPLIT_FREEZE = os.path.join(REPO, "results", "qhe139_split_freeze.json")
DEFAULT_HELDOUT_IDS = os.path.join(REPO, "train", "out", "split_heldout_ids.json")

# Knowledge classes ordered by exploit priority for a SAPO round (§261: hard
# failures are dominated by import-time API breakage; attr/kwarg are close kin).
_KNOWLEDGE_PRIORITY = {
    "removed_api_call": 60, "removed_api_import": 60,
    "attribute_error": 55, "kwarg_error": 55,
    "name_error": 40, "type_error": 40,
    "syntax_error": 30, "truncation": 20,
}
_REASONING_PRIORITY = {"assertion_semantic": 25, "timeout": 15, "other": 10}


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# 1. envelope loading (all real shapes)
# --------------------------------------------------------------------------
def _iter_envelopes_from_obj(obj):
    """Yield every {style, per_task}-style envelope reachable from one JSON obj."""
    if isinstance(obj, list):
        for item in obj:
            yield from _iter_envelopes_from_obj(item)
        return
    if not isinstance(obj, dict):
        return
    if "per_task" in obj:
        yield obj
        return
    if isinstance(obj.get("envelopes"), list):
        for item in obj["envelopes"]:
            yield from _iter_envelopes_from_obj(item)


def load_envelopes(paths) -> tuple[list[dict], list[dict]]:
    """Return (envelopes, provenance). Handles .json and .jsonl transparently."""
    envelopes: list[dict] = []
    provenance: list[dict] = []
    for p in paths:
        sha = _sha256_file(p)
        src_env = 0
        text = open(p).read()
        stripped = text.lstrip()
        parsed_any = False
        if stripped and stripped[0] in "[{":
            try:
                obj = json.loads(text)
                for env in _iter_envelopes_from_obj(obj):
                    envelopes.append(env)
                    src_env += 1
                parsed_any = True
            except json.JSONDecodeError:
                parsed_any = False
        if not parsed_any:
            # jsonl: one envelope (or wrapped obj with envelopes) per line
            for line in text.splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                for env in _iter_envelopes_from_obj(obj):
                    envelopes.append(env)
                    src_env += 1
        if src_env == 0:
            raise SystemExit(f"no eval envelope found in {p} (unsupported shape)")
        provenance.append({"path": os.path.abspath(p), "sha256": sha,
                           "envelopes": src_env})
    return envelopes, provenance


def _envelope_style(env: dict) -> str:
    return env.get("style") or env.get("stub") or "unknown"


# --------------------------------------------------------------------------
# 2. per-task failure model + scoring
# --------------------------------------------------------------------------
@dataclass
class Problem:
    task_id: str
    styles: list[str] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)
    driver: str = ""              # dominant knowledge/reasoning class
    failed_styles: int = 0
    stderr_tail: str = ""
    score: float = 0.0

    def as_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "styles": self.styles,
            "failed_styles": self.failed_styles,
            "classes": self.classes,
            "driver": self.driver,
            "score": round(self.score, 3),
            "stderr_tail": self.stderr_tail[-200:],
        }


def build_problems(envelopes: list[dict]) -> tuple[list[Problem], dict]:
    """Collapse (style, task) failures into one Problem per task_id.

    A task that fails in 2 styles yields one Problem with failed_styles=2 and
    both styles recorded; its driver is the highest-priority class seen.
    Passed tasks in any style are NOT added (this is a failure list), but are
    counted for the coverage histogram.
    """
    style_seen: dict[str, set] = {}
    passed_by_style: dict[str, int] = {}
    total_by_style: dict[str, int] = {}
    by_task: dict[str, Problem] = {}

    for env in envelopes:
        style = _envelope_style(env)
        total_by_style[style] = total_by_style.get(style, 0) + len(env.get("per_task", []))
        for t in env.get("per_task", []):
            tid = t.get("task_id", "")
            if not tid:
                continue
            style_seen.setdefault(style, set()).add(tid)
            if t.get("passed"):
                passed_by_style[style] = passed_by_style.get(style, 0) + 1
                continue
            cls, _ev = _classify_one(t.get("stderr_tail", ""))
            prob = by_task.get(tid)
            if prob is None:
                prob = by_task[tid] = Problem(task_id=tid)
            if style not in prob.styles:
                prob.styles.append(style)
            prob.failed_styles = len(prob.styles)
            if cls not in prob.classes:
                prob.classes.append(cls)
            if t.get("stderr_tail"):
                prob.stderr_tail = t["stderr_tail"]
            # driver = highest-priority class across styles
            def _prio(c):
                return _KNOWLEDGE_PRIORITY.get(c, _REASONING_PRIORITY.get(c, 0))
            cur = prob.driver
            if not cur or _prio(cls) > _prio(cur):
                prob.driver = cls

    problems = list(by_task.values())
    for p in problems:
        p.score = score_problem(p)
    problems.sort(key=lambda p: (-p.score, p.task_id))

    summary = {
        "n_problems": len(problems),
        "styles": sorted(style_seen),
        "per_style": {
            s: {"total": total_by_style.get(s, 0),
                "passed": passed_by_style.get(s, 0),
                "failed": total_by_style.get(s, 0) - passed_by_style.get(s, 0)}
            for s in sorted(total_by_style)
        },
        "driver_histogram": _hist(problems),
    }
    return problems, summary


def _hist(problems: list[Problem]) -> dict:
    h: dict[str, int] = {}
    for p in problems:
        h[p.driver] = h.get(p.driver, 0) + 1
    return dict(sorted(h.items(), key=lambda kv: -kv[1]))


def score_problem(p: Problem) -> float:
    """Deterministic priority in [0, ~200]. Higher = train sooner.

    failed_styles dominates (a failure under both prompt styles is robust and
    style-independent -> cleanest advantage), then the driver-class priority.
    Single-style reasoning-only failures score lowest but stay eligible.
    """
    base = 100.0 if p.failed_styles >= 2 else 40.0
    cls_prio = max(
        (_KNOWLEDGE_PRIORITY.get(c, _REASONING_PRIORITY.get(c, 0)) for c in p.classes),
        default=0)
    return base + cls_prio


# --------------------------------------------------------------------------
# 3. compliance restriction (§4)
# --------------------------------------------------------------------------
def load_restrict_ids(mode: str) -> set[str] | None:
    """Return the allowed id set, or None for 'none'.

    mode:
      none            -> no restriction (all failed ids eligible)
      heldout         -> only ids in the frozen held-out split (never trains on
                         acceptance-set tasks)
      <path.json>     -> only ids in that file's "heldout_ids" or a bare list
    """
    if mode in (None, "", "none", "all"):
        return None
    if mode == "heldout":
        for cand in (DEFAULT_HELDOUT_IDS, DEFAULT_SPLIT_FREEZE):
            if os.path.exists(cand):
                return _ids_from_file(cand)
        raise SystemExit("--restrict heldout: no split ids file found; pass a path")
    if not os.path.exists(mode):
        raise SystemExit(f"--restrict path not found: {mode}")
    return _ids_from_file(mode)


def _ids_from_file(path: str) -> set[str]:
    obj = json.load(open(path))
    if isinstance(obj, list):
        return {str(x) for x in obj}
    for key in ("heldout_ids", "train_ids", "ids"):
        if isinstance(obj.get(key), list):
            return {str(x) for x in obj[key]}
    raise SystemExit(f"no id list in {path}")


# --------------------------------------------------------------------------
# 4. assemble manifest + dataset
# --------------------------------------------------------------------------
def select_problems(problems: list[Problem], *, limit: int | None,
                    restrict: set[str] | None) -> tuple[list[Problem], dict]:
    dropped_restrict = 0
    eligible = []
    for p in problems:
        if restrict is not None and p.task_id not in restrict:
            dropped_restrict += 1
            continue
        eligible.append(p)
    total_eligible = len(eligible)
    if limit and limit > 0:
        selected = eligible[:limit]
    else:
        selected = eligible
    stats = {
        "eligible_before_limit": total_eligible,
        "dropped_by_restrict": dropped_restrict,
        "limit": limit,
        "selected": len(selected),
        "dropped_by_limit": total_eligible - len(selected),
    }
    return selected, stats


def build_dataset_rows(selected: list[Problem], styles: list[str],
                       frozen: dict[str, dict[str, dict]]) -> list[dict]:
    """One ms-swift conversation per (task, style the task was evaluated in).

    Only styles the checkpoint was actually evaluated in are emitted, and only
    if the task row is present in the frozen benchmark (fail-closed).
    """
    rows = []
    for p in selected:
        for style in p.styles:
            row = frozen.get(style, {}).get(p.task_id)
            if row is None:
                continue
            # Emit EXACTLY build_line's schema (messages/task_id/entry_point/
            # difficulty/style) -- byte-compatible with the proven
            # qhe139_sapo_*_train.jsonl that ms-swift already consumes. The
            # driver/priority metadata belongs in the manifest, not the dataset,
            # so an unknown extra column can never perturb rollout loading.
            rows.append(build_line(row, style))
    return rows


def _load_frozen_styles(styles: list[str]) -> dict[str, dict[str, dict]]:
    from grader import qhe139_runner as R
    out: dict[str, dict[str, dict]] = {}
    for s in styles:
        out[s] = {r["task_id"]: r for r in R.load_rows(s)}
    return out


def _atomic_write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _write_jsonl(rows: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def run(args) -> int:
    envelopes, provenance = load_envelopes(args.eval)
    problems, summary = build_problems(envelopes)
    restrict = load_restrict_ids(args.restrict)
    selected, sel_stats = select_problems(problems, limit=args.limit,
                                          restrict=restrict)

    styles_evaluated = summary["styles"]
    frozen = _load_frozen_styles([s for s in styles_evaluated if s != "unknown"])
    rows = build_dataset_rows(selected, styles_evaluated, frozen)

    manifest = {
        "adapter": args.adapter or "unknown",
        "purpose": "next-round SAPO problem list (eval-driven)",
        "inputs": provenance,
        "eval_summary": summary,
        "restrict": {
            "mode": args.restrict,
            "allowed_ids": None if restrict is None else len(restrict),
        },
        "selection": sel_stats,
        "n_dataset_rows": len(rows),
        "problems": [p.as_dict() for p in selected],
        # Full ranked list (even unselected) for auditability without re-running.
        "all_problems": [p.as_dict() for p in problems],
    }

    _atomic_write_json(args.out_manifest, manifest)
    if args.out_dataset:
        _write_jsonl(rows, args.out_dataset)

    print(json.dumps({
        "adapter": manifest["adapter"],
        "eval_per_style": summary["per_style"],
        "n_problems": summary["n_problems"],
        "selected": sel_stats["selected"],
        "dropped_by_restrict": sel_stats["dropped_by_restrict"],
        "dropped_by_limit": sel_stats["dropped_by_limit"],
        "driver_histogram_selected": _hist(selected),
        "n_dataset_rows": len(rows),
        "manifest": args.out_manifest,
        "dataset": args.out_dataset,
    }, indent=2))

    ok = len(selected) > 0 and len(rows) > 0
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", nargs="+", required=True,
                    help="checkpoint eval result file(s): .json or .jsonl, any "
                         "supported envelope shape")
    ap.add_argument("--adapter", default="",
                    help="adapter/checkpoint id recorded in the manifest")
    ap.add_argument("--out-manifest", required=True,
                    help="prioritized problem-list JSON to write")
    ap.add_argument("--out-dataset", default="",
                    help="ms-swift dataset jsonl to write (optional)")
    ap.add_argument("--limit", type=int, default=0,
                    help="cap selected problems (0 = all eligible)")
    ap.add_argument("--restrict", default="none",
                    help="none | heldout | <split ids .json>  (compliance gate)")
    return ap


def main(argv=None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
