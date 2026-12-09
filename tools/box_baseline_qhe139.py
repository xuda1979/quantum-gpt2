#!/usr/bin/env python3
"""DEPRECATED shim — superseded by the unified harness (``python3 -m evals``).

Kept as a thin wrapper so existing ASI-box invocations keep working unchanged.
It maps the old CLI onto ``evals`` with identical frozen semantics.

Old:
    python3 tools/box_baseline_qhe139.py --model M --style hard_instruction --out O
New (use directly):
    python3 -m evals --benchmark qhe139 --style hard_instruction \\
        --model M --out O
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--style", required=True, choices=["qhe_completion", "hard_instruction"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--task-start", type=int, default=0)
    ap.add_argument("--task-count", type=int, default=0, help="0 = all remaining")
    a = ap.parse_args(argv)

    from evals.cli import main as evals_main
    args = [
        "--benchmark", "qhe139", "--style", a.style, "--split", "all",
        "--model", a.model, "--out", a.out,
        "--max-new-tokens", str(a.max_new_tokens),
        "--task-start", str(a.task_start), "--task-count", str(a.task_count),
    ]
    if a.device:
        args += ["--device", a.device]
    return evals_main(args)


if __name__ == "__main__":
    sys.exit(main())
