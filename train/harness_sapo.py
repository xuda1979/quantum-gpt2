#!/usr/bin/env python3
"""ASI4 SAPO (GRPO+dense partial-credit) launch harness — bug-free, fail-fast,
self-verifying, §4-compliant (synthetic-only).

Supersedes the one-off `sapo_qhe139_partial_from_c10_14b.py`. Runs SAPO via
ms-swift `rlhf_main` in-process (registering the custom `synthrun` ORM BEFORE
any swift import so the reward survives). §4 compliance: BOTH the prompts and
the reward come from the purely synthetic modern-API corpus
(train/out/synthetic_modern_corpus.jsonl — zero IBM-139 text, canonicals, or
per-task results); STATE_L0 §17/§69 rule the earlier train==eval-on-IBM-139
dataset a leak, so it is never read here.

The harness prevents the two classic SAPO bugs by construction:

  1. zero advantage (all rewards identical in a group): the `synthrun` ORM
     gives dense tiers (0.0 / 0.1 / 0.4 / 0.6 / 0.8 / 1.0) by execution outcome
     + modern-API style, uses --num_generations>=4, and --dry-run/--smoke
     preflight asserts the reward distinguishes a known-pass synthetic
     reference (verified executable, modern API -> 1.0) from a known-fail
     empty submission (-> 0.0).
  2. reward collapse (grading in a torch venv lacking qiskit): preflight
     probes the separate QHE139_GRADE_PYTHON interpreter for qiskit and fails
     fast.
Plus: finite loss & grad_norm, checkpoint written, adapter weights moved.

Modes:
  --dry-run          preflight only (model, warm adapter, grade interpreter,
                     reward pass/fail pair). No NPU.
  --smoke            short run (default 2 steps) + all verification asserts.
  (default)          full run with --steps.

Usage on ASI4:
  python3 train/harness_sapo.py \
      --model /root/work/filestorage/Qwen2.5-14B \
      --warm /root/work/quantum-gpt2/sft_harness_out/v0-20261209-083158/checkpoint-2 \
      --steps 80 --output-dir /root/work/quantum-gpt2/sapo_synth_out
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (REPO, HERE, os.path.join(REPO, "tools"), "/root/work/ms-swift"):
    if p not in sys.path:
        sys.path.insert(0, p)

GRADE_PY_DEFAULT = "/root/work/qhe139_ibm_py"  # §259 canonical aligned interpreter

# Pin the grading interpreter BEFORE importing the reward, and strip a stale
# PYTHONPATH so the child gets a clean qiskit env (the wrapper re-prepends the
# venv site-packages itself). setdefault so an explicit override from the
# operator still wins.
os.environ.setdefault("QHE139_GRADE_PYTHON", GRADE_PY_DEFAULT)
os.environ.pop("QHE139_GRADE_PYTHONPATH", None)
os.environ.pop("PYTHONPATH", None)

import harness_common as H  # noqa: E402


def reward_probe(n_rows=3):
    """Grade the synthetic corpus reference (KNOWN-PASS: verified executable,
    modern API -> 1.0) and empty code (KNOWN-FAIL -> 0.0) through the real
    reward path. Proves the reward CAN distinguish pass from fail before we
    spend any NPU time — the AGENT §5④ gate — using zero IBM data."""
    import reward_synth_run_orm as SR

    try:
        idx = SR._build_index(os.environ.get("SYNTH_CORPUS_PATH",
                                             SR.DEFAULT_CORPUS))
    except ValueError as e:
        raise H.HarnessError(str(e))
    tasks = list(idx.values())[:n_rows]
    if not tasks:
        raise H.HarnessError("synthetic corpus has no rows to probe reward")
    rewards, seen = [], []
    for t in tasks:
        good = SR.extract_candidate_code(t["reference"])
        rg = SR.synth_reward(good, t["entry"])
        rb = SR.synth_reward("", t["entry"])  # no code -> 0.0
        rewards.append((round(rg[0], 3), round(rb[0], 3)))
        seen.append((t["id"], rg[0], rb[0], rg[1].get("tier")))
    distinguishable = [(tid, g, b) for (tid, g, b, _) in seen
                       if g > b and g > 0]
    if not distinguishable:
        raise H.HarnessError(
            "reward cannot distinguish pass from fail on synthetic corpus: "
            f"{seen[:3]}")
    return {"probes": seen, "distinguishable": len(distinguishable)}


def write_grpo_dataset(output_dir, corpus_path):
    """Prompt-only GRPO jsonl from the synthetic corpus, with the same hard
    leak guard as the SFT harness (synthetic=True + reference_verified=True on
    every row, so no IBM benchmark text can enter training)."""
    H.require_file(corpus_path, "synthetic SAPO corpus", min_bytes=2)
    os.makedirs(output_dir, exist_ok=True)
    rows = []
    with open(corpus_path) as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("synthetic") is not True:
                raise H.HarnessError(
                    f"non-synthetic corpus row (leak): {r.get('id')}")
            if r.get("reference_verified") is not True:
                raise H.HarnessError(f"unverified corpus row: {r.get('id')}")
            msgs = [m for m in (r.get("messages") or [])
                    if m.get("role") in ("system", "user")]
            if not any(m.get("role") == "user" for m in msgs):
                raise H.HarnessError(f"row missing user turn: {r.get('id')}")
            rows.append({"messages": msgs})
    if not rows:
        raise H.HarnessError(f"corpus has no usable rows: {corpus_path!r}")
    dst = os.path.join(output_dir, "synth_grpo_prompts.jsonl")
    with open(dst, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return dst, len(rows)


def build_args(a, dataset_path):
    args = [
        "--rlhf_type", "grpo",
        "--loss_type", "sapo",
        "--model", a.model,
        "--check_model", "false",
        "--dataset", dataset_path,
        "--split_dataset_ratio", "0",
        "--reward_funcs", "synthrun",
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
    ap.add_argument("--output-dir",
                    default="/root/work/quantum-gpt2/sapo_synth_out")
    ap.add_argument("--num-generations", type=int, default=4,
                    help="must be >=2 for GRPO advantage; 4 for real spread")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--save-steps", type=int, default=10)
    ap.add_argument("--smoke", action="store_true",
                    help="2-step run + full verification asserts")
    ap.add_argument("--dry-run", action="store_true",
                    help="preflight + reward probe only, no training")
    ap.add_argument("--resume", default="",
                    help="resume from a checkpoint-N dir written by this "
                         "harness (AGENT §5④: recover at least one step with "
                         "continuous step/data progress)")
    a = ap.parse_args(argv)

    if a.num_generations < 2:
        raise H.HarnessError(
            f"--num-generations must be >=2 for GRPO advantage (got "
            f"{a.num_generations}); a group of 1 has zero variance by definition")

    if a.smoke:
        a.steps = 2 if a.steps == 80 else min(a.steps, 2)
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
        # global_step % save_steps == 0)
        a.steps = max(a.steps, resume_gs + 1)
        a.save_steps = max(1, min(a.save_steps, a.steps - resume_gs))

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

    H.log("preflight: reward can distinguish pass vs fail (§5④ gate, synthetic)")
    rp = reward_probe(n_rows=3)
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
    import reward_synth_run_orm as SR  # noqa: E402
    SR.register(orms)
    H.log(f"registered orms['synthrun'] -> {orms['synthrun'].__name__}")

    corpus_path = os.environ.get("SYNTH_CORPUS_PATH", SR.DEFAULT_CORPUS)
    dataset_path, n_rows = write_grpo_dataset(a.output_dir, corpus_path)
    H.log(f"dataset: {dataset_path} ({n_rows} synthetic prompt rows)")

    # ---- train ----------------------------------------------------------- #
    args = build_args(a, dataset_path)
    if resumed_from:
        args += ["--resume_from_checkpoint", resumed_from]
    H.log(f"launch: rlhf_main sapo, {a.steps} steps, "
          f"num_generations={a.num_generations} @ lr={a.lr}")
    H.log("args: " + " ".join(args))
    from swift.pipelines.train.rlhf import rlhf_main  # noqa: E402
    rlhf_main(args)

    # ---- verify ---------------------------------------------------------- #
    H.log("verify: finite loss/grad + checkpoint + adapter update")
    try:
        expect_gs = (H.checkpoint_global_step(resumed_from) + 1
                     if resumed_from else None)
        summary = H.finalize(a.output_dir, prior_adapter_dir=(a.warm or None),
                             expect_global_step=expect_gs)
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
