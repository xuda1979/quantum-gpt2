#!/usr/bin/env python3
"""Manager CLI — one entry point for the whole harness stack.

    python3 -m manager status                 # inventory + target/split facts
    python3 -m manager selfcheck [--fast]      # real-time zero-bug gate
    python3 -m manager plan   --adapter-id c40 [--adapter PATH]
                                              # show the parallel wave plan
    python3 -m manager round  --adapter-id c40 [--adapter PATH] [--dry]
                                              # run one eval->data round
    python3 -m manager run    --harness eval_qhe139 --spec '{json}'
                                              # run any single registered harness

Exit code mirrors success so a supervisor / CI / the host loop can gate on it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def _model_default() -> str:
    return os.environ.get("QG_BASE_MODEL", "/root/work/filestorage/Qwen2.5-14B")


def cmd_status(a) -> int:
    from manager.registry import HARNESSES
    from grader import qhe139_runner as R
    from evals.benchmarks import _split_ids
    styles = {s: len(R.load_rows(s)) for s in R.STYLE_FILES}
    try:
        held = len(_split_ids("heldout"))
        train = len(_split_ids("train"))
    except Exception as e:  # noqa: BLE001
        held = train = f"ERR:{e}"
    print(json.dumps({
        "harnesses": {n: {"group": h.group, "resources": list(h.resources),
                          "exclusive": h.exclusive, "est_min": list(h.est_min),
                          "summary": h.summary}
                      for n, h in sorted(HARNESSES.items())},
        "benchmarks": {"qhe139_rows_by_style": styles,
                       "split_train": train, "split_heldout": held},
        "targets": {"qhe139": "139/139", "hard_139": "139/139",
                    "new_50": "unresolved — no local dataset found",
                    "old_18": "unresolved — no local dataset found"},
        "model": _model_default(),
        "grade_python": os.environ.get("QHE139_GRADE_PYTHON", "(default sys.executable)"),
    }, indent=2))
    return 0


def cmd_selfcheck(a) -> int:
    from manager.selfcheck import main as sc_main
    return sc_main([] if not a.fast else ["--fast"])


def cmd_plan(a) -> int:
    from manager.pipeline import build_round_plan
    from manager.scheduler import plan_waves
    plan = build_round_plan(adapter=a.adapter or "", adapter_id=a.adapter_id,
                            model=a.model, dry=a.dry,
                            do_knowledge=(not a.no_knowledge))
    waves = plan_waves(plan["jobs"])
    print(json.dumps({"waves": waves,
                      "jobs": {j.name: {"resources": list(j.resources),
                                        "exclusive": j.exclusive,
                                        "depends_on": list(j.depends_on),
                                        "argv": j.argv}
                               for j in plan["jobs"]},
                      "artifacts": plan["artifacts"]}, indent=2))
    return 0


def cmd_round(a) -> int:
    from manager.pipeline import run_round
    out = run_round(adapter=a.adapter or "", adapter_id=a.adapter_id,
                    model=a.model, dry=a.dry, stub=a.stub,
                    do_knowledge=(not a.no_knowledge))
    print(json.dumps(out, indent=2))
    return 0 if out["ok"] else 1


def cmd_run(a) -> int:
    from manager.registry import get
    from manager.scheduler import Job, run_plan
    spec = json.loads(a.spec) if a.spec else {}
    h = get(a.harness)
    j = Job(name=a.harness, argv=h.build_argv(spec),
            resources=h.resources, exclusive=h.exclusive)
    res = run_plan([j])
    print(json.dumps([r.summary() for r in res], indent=2))
    return 0 if res and res[0].ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="manager", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status").set_defaults(func=cmd_status)

    sc = sub.add_parser("selfcheck")
    sc.add_argument("--fast", action="store_true", help="skip the 139-task stub pipeline")
    sc.set_defaults(func=cmd_selfcheck)

    def _round_args(sp):
        sp.add_argument("--adapter", default="", help="adapter checkpoint dir")
        sp.add_argument("--adapter-id", default="c40", help="short id for filenames")
        sp.add_argument("--model", default=_model_default())
        sp.add_argument("--dry", action="store_true", help="use stub backend (no model)")
        sp.add_argument("--stub", default="reference",
                        choices=["reference", "template"],
                        help="dry-mode stub: reference=all-pass, template=all-fail")
        sp.add_argument("--no-knowledge", action="store_true")

    p = sub.add_parser("plan")
    _round_args(p)
    p.set_defaults(func=cmd_plan)

    r = sub.add_parser("round")
    _round_args(r)
    r.set_defaults(func=cmd_round)

    run = sub.add_parser("run")
    run.add_argument("--harness", required=True)
    run.add_argument("--spec", default="{}", help="JSON spec for build_argv")
    run.set_defaults(func=cmd_run)

    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
