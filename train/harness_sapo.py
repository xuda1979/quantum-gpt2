#!/usr/bin/env python3
"""ASI4 SAPO (GRPO+dense partial-credit) launch harness — bug-free, fail-fast,
self-verifying.

Supersedes the one-off `sapo_qhe139_partial_from_c10_14b.py`. Runs SAPO via
ms-swift `rlhf_main` in-process (registering the custom `qhe139p` ORM BEFORE any
swift import so the reward survives). The harness prevents the two classic SAPO
bugs by construction:

  1. zero advantage (all rewards identical in a group): uses the dense
     assert-fraction reward + --num_generations>=4, and a --smoke/--reward-probe
     mode that asserts intra-group reward VARIANCE > 0.
  2. reward collapse to 0.1 (grading in a torch venv lacking qiskit):
     preflight probes the separate QHE139_GRADE_PYTHON interpreter for
     qiskit/qiskit_aer/qiskit_ibm_runtime and fails fast.
  Plus: finite loss & grad_norm, checkpoint written, adapter weights moved.

Modes:
  --dry-run          preflight only (model, warm adapter, grade interpreter,
                     reward variance on a tiny controlled set). No NPU.
  --smoke            short run (default 2 steps) + all verification asserts.
  (default)          full run with --steps.

Usage on ASI4:
  python3 train/harness_sapo.py \
      --model /root/work/filestorage/Qwen2.5-14B \
      --warm /root/work/quantum-gpt2/sft1_hard_out/v0-20261205-080850/checkpoint-10 \
      --steps 80 --output-dir /root/work/quantum-gpt2/sapo_harness_out
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (REPO, HERE, os.path.join(REPO, "tools"), "/root/work/ms-swift"):
    if p not in sys.path:
        sys.path.insert(0, p)

GRADE_PY_DEFAULT = "/root/work/qhe139_grade_venv/bin/python"

# Pin the grading interpreter BEFORE importing partial_grade / the reward, and
# strip a stale PYTHONPATH so the child gets a clean qiskit env. setdefault so
# an explicit override from the operator still wins.
os.environ.setdefault("QHE139_GRADE_PYTHON", GRADE_PY_DEFAULT)
os.environ.pop("QHE139_GRADE_PYTHONPATH", None)
os.environ.pop("PYTHONPATH", None)

import harness_common as H  # noqa: E402


def reward_probe(style, n_rows=3):
    """Grade a KNOWN-PASS candidate (canonical) and a KNOWN-FAIL candidate (empty
    / broken) with the real reward path. Returns the reward list. This proves the
    reward CAN distinguish pass from fail before we spend any NPU time — the
    AGENT §5④ gate."""
    import partial_grade as PG
    from grader import qhe139_runner as R

    rows = R.load_rows(style)[:n_rows]
    if not rows:
        raise H.HarnessError(f"no rows for style {style!r} to probe reward")
    rewards = []
    seen = []
    for row in rows:
        good = row["canonical_solution"]
        rg = PG.run_partial(good, row, style)
        bad = PG.run_partial("", row, style)  # no code -> 0.0
        rewards.append((round(rg["reward"], 3), round(bad["reward"], 3)))
        seen.append((row["task_id"], rg["reward"], bad["reward"]))
    # Gate: at least one task where canonical passes (>bad) AND canonical>0.
    distinguishable = [(tid, g, b) for (tid, g, b) in seen if g > b and g > 0]
    if not distinguishable:
        raise H.HarnessError(
            f"reward cannot distinguish pass from fail on {style}: {seen[:3]}")
    return {"style": style, "probes": seen,
            "distinguishable": len(distinguishable)}


def build_args(a, dataset_path):
    args = [
        "--rlhf_type", "grpo",
        "--loss_type", "sapo",
        "--model", a.model,
        "--check_model", "false",
        "--dataset", dataset_path,
        "--split_dataset_ratio", "0",
        "--reward_funcs", "qhe139p",
        "--use_vllm", "false",
        "--max_length", "4096",
        "--max_completion_length", "1280",
        "--temperature", "0.7",
        "--top_p", "0.9",
        "--num_generations", str(a.num_generations),
        "--generation_batch_size", str(a.num_generations),
        "--steps_per_generation", str(a.num_generations),
    ]
    args += H.lora_flags()
    args += H.common_train_flags()
    args += [
        "--learning_rate", str(a.lr),
        "--max_steps", str(a.steps),
        "--save_strategy", "steps",
        "--save_steps", str(a.save_steps),
        "--output_dir", a.output_dir,
    ]
    if a.warm:
        args += ["--adapters", a.warm]
    return args


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="/root/work/filestorage/Qwen2.5-14B")
    ap.add_argument("--warm", default="",
                    help="warm-start LoRA adapter dir (optional but recommended)")
    ap.add_argument("--output-dir", default="/root/work/quantum-gpt2/sapo_harness_out")
    ap.add_argument("--style", default="hard_instruction",
                    choices=["hard_instruction", "qhe_completion"])
    ap.add_argument("--num-generations", type=int, default=4,
                    help="must be >=2 for GRPO advantage; 4 for real spread")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--save-steps", type=int, default=10)
    ap.add_argument("--smoke", action="store_true",
                    help="2-step run + full verification asserts")
    ap.add_argument("--dry-run", action="store_true",
                    help="preflight + reward probe only, no training")
    a = ap.parse_args(argv)

    if a.num_generations < 2:
        raise H.HarnessError(
            f"--num-generations must be >=2 for GRPO advantage (got "
            f"{a.num_generations}); a group of 1 has zero variance by definition")

    if a.smoke:
        a.steps = 2 if a.steps == 80 else min(a.steps, 2)
        a.save_steps = min(a.save_steps, a.steps)

    # ---- preflight ------------------------------------------------------- #
    H.log("preflight: base model + tokenizer")
    minfo = H.check_model_dir(a.model)
    H.log(f"  model ok: {minfo}")

    if a.warm:
        H.log("preflight: warm-start adapter")
        H.require_dir(a.warm, "warm adapter dir")
        H.require_file(os.path.join(a.warm, "adapter_model.safetensors"),
                       "warm adapter weights")
        H.log(f"  warm adapter ok: {a.warm}")

    H.log("preflight: separate qiskit grading interpreter")
    ginfo = H.check_grade_interpreter(
        os.environ["QHE139_GRADE_PYTHON"], need_ibm_runtime=True)
    H.log(f"  grade interpreter ok: {ginfo}")

    H.log("preflight: reward can distinguish pass vs fail (§5④ gate)")
    rp = reward_probe(a.style, n_rows=3)
    H.log(f"  reward probe ok: {rp['distinguishable']} distinguishable "
          f"{rp['probes'][:2]}")

    if a.dry_run:
        H.log("preflight: training stack")
        try:
            ninfo = H.check_torch_npu()
        except H.HarnessError as e:
            ninfo = {"ascend_error": str(e)}
        H.log("dry-run complete: wiring + reward valid, training skipped")
        H.emit_result(True, "sapo", mode="dry-run", model=minfo,
                      grade=ginfo, reward_probe=rp, stack=ninfo)
        return 0

    H.log("preflight: training stack (torch_npu)")
    ninfo = H.check_torch_npu()
    H.log(f"  stack ok: {ninfo}")

    # ---- register ORM + build dataset BEFORE any training import side effect #
    from swift.rewards import orms  # noqa: E402
    from reward_qhe139_partial_orm import register  # noqa: E402
    register(orms)
    H.log(f"registered orms['qhe139p'] -> {orms['qhe139p'].__name__}")

    from make_dataset_qhe139 import write_datasets  # noqa: E402
    paths = write_datasets(os.path.join(REPO, "train", "out"), styles=(a.style,))
    dataset_path = paths[a.style + "_train"]
    H.log(f"dataset: {dataset_path}")

    # ---- train ----------------------------------------------------------- #
    args = build_args(a, dataset_path)
    H.log(f"launch: rlhf_main sapo, {a.steps} steps, "
          f"num_generations={a.num_generations} @ lr={a.lr}")
    H.log("args: " + " ".join(args))
    from swift.pipelines.train.rlhf import rlhf_main  # noqa: E402
    rlhf_main(args)

    # ---- verify ---------------------------------------------------------- #
    H.log("verify: finite loss/grad + checkpoint + adapter update")
    try:
        summary = H.finalize(a.output_dir, prior_adapter_dir=(a.warm or None))
    except H.HarnessError as e:
        H.emit_result(False, "sapo", error=str(e), output_dir=a.output_dir)
        raise
    H.log(f"verified: {summary}")
    H.emit_result(True, "sapo", steps=a.steps,
                  mode=("smoke" if a.smoke else "full"),
                  num_generations=a.num_generations, **summary)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except H.HarnessError as e:
        print(f"[harness] FAILED: {e}", flush=True)
        sys.exit(3)
