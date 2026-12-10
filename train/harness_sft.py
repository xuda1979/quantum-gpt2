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
      --output-dir /root/work/quantum-gpt2/sft_harness_out

Defaults encode the verified §4-compliant low-dose recipe (lr 1e-5 x 40 steps,
STATE_L0 §7: c40 hard 24/139 qhe 51/139, no degradation). The high-dose
lr 1e-4 x 200 recipe was judged catastrophic and must not be a default.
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
    if a.adapters:
        # Warm-start from an existing LoRA (e.g. the best c40 adapter) so the
        # generated SFT dataset trains ON TOP of the best checkpoint rather
        # than from base. swift picks these LoRA weights over a fresh init.
        args += ["--adapters", a.adapters]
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
    ap.add_argument("--lr", type=float, default=1e-5,
                    help="verified low-dose recipe (STATE_L0 §7); high-dose "
                         "1e-4 was catastrophic — override deliberately")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--save-steps", type=int, default=10)
    ap.add_argument("--smoke", action="store_true",
                    help="2-step run + full verification asserts")
    ap.add_argument("--dry-run", action="store_true",
                    help="preflight only, no training")
    ap.add_argument("--adapters", default="",
                    help="warm-start from an existing LoRA checkpoint dir (e.g. "
                         "the best c40 adapter); trains the dataset on top of it")
    ap.add_argument("--resume", default="",
                    help="resume from a checkpoint-N dir written by this "
                         "harness (AGENT §5④: recover at least one step with "
                         "continuous step/data progress)")
    a = ap.parse_args(argv)

    if a.smoke:
        a.steps = min(a.steps, 2) if a.steps != 200 else 2
        a.save_steps = min(a.save_steps, a.steps)

    resumed_from = None
    if a.resume:
        resumed_from = H.require_dir(a.resume, "resume checkpoint dir")
        H.require_file(os.path.join(resumed_from, "trainer_state.json"),
                       "resume checkpoint trainer_state.json")
        resume_gs = H.checkpoint_global_step(resumed_from)
        if resume_gs < 1:
            raise H.HarnessError(
                f"resume checkpoint has global_step={resume_gs}: nothing to "
                f"resume from")
        # continue for at least one step past the checkpoint; make sure a
        # checkpoint lands at the new max_steps (HF saves only when
        # global_step % save_steps == 0, and the final linear-decay step
        # updates little — so save every remaining step if needed)
        a.steps = max(a.steps, resume_gs + 1)
        a.save_steps = max(1, min(a.save_steps, a.steps - resume_gs))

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
    if resumed_from:
        # HF-standard full-state resume: weights + optimizer + scheduler +
        # RNG + data position restored; swift makes this take precedence over
        # --adapters for LoRA weights (tuner.py:389).
        args += ["--resume_from_checkpoint", resumed_from]
    H.log(f"launch: sft_main {len(rows)} rows, {a.steps} steps @ lr={a.lr}"
          + (f" (resume from {resumed_from})" if resumed_from else ""))
    H.log("args: " + " ".join(args))
    from swift.pipelines.train.sft import sft_main  # noqa: E402
    sft_main(args)

    # ---- verify ---------------------------------------------------------- #
    H.log("verify: finite loss/grad + checkpoint + adapter update")
    try:
        expect_gs = (H.checkpoint_global_step(resumed_from) + 1
                     if resumed_from else None)
        summary = H.finalize(a.output_dir, expect_global_step=expect_gs)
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
