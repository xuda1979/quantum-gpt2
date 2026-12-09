#!/usr/bin/env python3
"""DEPRECATED shim — superseded by the unified harness (``python3 -m evals``).

Thin wrapper preserving the old CLI; identical frozen semantics via ``evals``.

Old:
    python3 tools/box_baseline_14b.py --model M --out O [--smoke N]
New:
    python3 -m evals --benchmark ibm12 --model M --out O [--task-count N]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--smoke", type=int, default=0, help="run only first N problems (0 = all)")
    a = ap.parse_args(argv)

    from evals.cli import main as evals_main
    args = [
        "--benchmark", "ibm12", "--model", a.model, "--out", a.out,
        "--max-new-tokens", str(a.max_new_tokens),
        "--task-count", str(a.smoke),
    ]
    if a.device:
        args += ["--device", a.device]
    return evals_main(args)


if __name__ == "__main__":
    sys.exit(main())
