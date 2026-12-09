#!/usr/bin/env python3
"""ASI4 SFT launch harness — bug-free, fail-fast, self-verifying.

Supersedes the one-off `sft_qhe139_corpus_only_14b.py`. Trains Qwen2.5-14B LoRA
on the SYNTHETIC modern-API corpus only (hard leak guard), then verifies the run
actually worked instead of trusting a green spinner:

  preflight  : base model + tokenizer + corpus leak guard + Ascend stack
  train      : swift sft_main in-process (never the CLI; keeps config in-proc)
  verify     : finite loss & grad_norm, checkpoint written, adapter moved
  contract   : one `HARNESS_RESULT {...}` JSON line on the last line

Modes:
  --dry-run          run ONLY preflight (fast wiring check, no GPU)
  --smoke            short run (default 2 steps) + all verification asserts
  (default)          full run with the given --steps

Usage on ASI4:
  python3 train/harness_sft.py \
      --model /root/work/filestorage/Qwen2.5-14B \
      --steps 200 --output-dir /root/work/quantum-gpt2/sft_harness_out
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (REPO, HERE, "/root/work/ms-swift"):
    if p not in sys.path:
        sys.path.insert(0, p)

import harness_common as H  # noqa: E402

DEFAULT_CORPUS = os.path.join(REPO, "train", "out", "synthetic_modern_corpus.jsonl")


def load_corpus(path):
    """Hard leak guard: every row must be synthetic AND reference_verified, so
    no frozen IBM benchmark text can ever enter training."""
    H.require_file(path, "SFT corpus", min_bytes=2)
    rows = []
    with open(path) as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            rid = r.get("id")
            if r.get("synthetic") is not True:
                raise H.HarnessError(f"non-synthetic corpus row (leak): {rid}")
            if r.get("reference_verified") is not True:
                raise H.HarnessError(f"unverified corpus row: {rid}")
            msgs = r.get("messages") or []
            roles = {m.get("role") for m in msgs}
            if not {"user", "assistant"} <= roles:
                raise H.HarnessError(f"row missing user/assistant turns: {rid}")
            rows.append(r)
    if not rows:
        raise H.HarnessError(f"corpus has no usable rows: {path!r}")
    return rows


def write_swift_dataset(rows, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    dst = os.path.join(output_dir, "corpus_only_sft.jsonl")
    with open(dst, "w") as f:
        for r in rows:
            f.write(json.dumps({"messages": r["messages"]},
                               ensure_ascii=False) + "\n")
    return dst


def build_args(a, dataset_path):
    args = [
        "--model", a.model,
        "--dataset", dataset_path,
        "--split_dataset_ratio", "0",
    ]
    args += H.lora_flags()
    args += H.common_train_flags()
    args += [
        "--learning_rate", str(a.lr),
        "--num_train_epochs", "1",
        "--max_steps", str(a.steps),
        "--save_strategy", "steps",
        "--save_steps", str(a.save_steps),
        "--output_dir", a.output_dir,
    ]
    return args


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="/root/work/filestorage/Qwen2.5-14B")
    ap.add_argument("--corpus", default=DEFAULT_CORPUS)
    ap.add_argument("--output-dir", default="/root/work/quantum-gpt2/sft_harness_out")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--smoke", action="store_true",
                    help="2-step run + full verification asserts")
    ap.add_argument("--dry-run", action="store_true",
                    help="preflight only, no training")
    a = ap.parse_args(argv)

    if a.smoke:
        a.steps = min(a.steps, 2) if a.steps != 200 else 2
        a.save_steps = min(a.save_steps, a.steps)

    # ---- preflight ------------------------------------------------------- #
    H.log("preflight: base model + tokenizer")
    minfo = H.check_model_dir(a.model)
    H.log(f"  model ok: {minfo}")
    H.log("preflight: synthetic corpus leak guard")
    rows = load_corpus(a.corpus)
    H.log(f"  corpus ok: {len(rows)} synthetic rows")
    if not a.dry_run:
        H.log("preflight: training stack (torch_npu if ASCEND present)")
        ninfo = H.check_torch_npu()
        H.log(f"  stack ok: {ninfo}")

    if a.dry_run:
        H.log("dry-run complete: wiring valid, training skipped")
        H.emit_result(True, "sft", mode="dry-run",
                      rows=len(rows), model=minfo)
        return 0

    # ---- train ----------------------------------------------------------- #
    dataset_path = write_swift_dataset(rows, a.output_dir)
    args = build_args(a, dataset_path)
    H.log(f"launch: sft_main {len(rows)} rows, {a.steps} steps @ lr={a.lr}")
    H.log("args: " + " ".join(args))
    from swift.pipelines.train.sft import sft_main  # noqa: E402
    sft_main(args)

    # ---- verify ---------------------------------------------------------- #
    H.log("verify: finite loss/grad + checkpoint + adapter update")
    try:
        summary = H.finalize(a.output_dir)
    except H.HarnessError as e:
        H.emit_result(False, "sft", error=str(e), output_dir=a.output_dir)
        raise
    H.log(f"verified: {summary}")
    H.emit_result(True, "sft", rows=len(rows), steps=a.steps,
                  mode=("smoke" if a.smoke else "full"), **summary)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except H.HarnessError as e:
        print(f"[harness] FAILED: {e}", flush=True)
        sys.exit(3)
