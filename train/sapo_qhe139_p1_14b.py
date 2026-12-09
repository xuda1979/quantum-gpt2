#!/usr/bin/env python3
"""Phase-P1 SAPO on the frozen IBM Qiskit HumanEval 139 benchmark (14B).

First training leg on the qhe139 set. Starts from a warm-start adapter if one
is given (self-aligned SFT from sft_qhe139_warmstart_14b.py), else from base.

Style is an explicit argument so the two prompt styles can be trained
separately (they have different distributions; sibling C-10610 showed the
champion's gain is style-locked — matching training to the eval style).

Same proven ms-swift recipe as the IBM-12 legs:
  grpo/sapo, custom ORM reward (qhe139), lora r16/alpha32, bf16,
  gen 4, save every 12, lr 2e-5, 60 steps.

Usage on ASI1:
    python3 /root/software/quantum-gpt2/train/sapo_qhe139_p1_14b.py <style>
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (REPO, HERE, "/root/work/ms-swift"):
    if p not in sys.path:
        sys.path.insert(0, p)

STYLE = sys.argv[1] if len(sys.argv) > 1 else "hard_instruction"
assert STYLE in ("hard_instruction", "qhe_completion"), STYLE

# 1) Register the custom ORM BEFORE swift.rewards.orms is frozen.
from swift.rewards import orms  # noqa: E402
from reward_qhe139_orm import register  # noqa: E402
register(orms)
print(f"[sapo-qhe139-p1] registered orms['qhe139'] -> {orms['qhe139'].__name__}",
      flush=True)

# 2) Generate the frozen 139-line dataset for this style (train==val==139).
from make_dataset_qhe139 import write_datasets  # noqa: E402
paths = write_datasets(os.path.join(REPO, "train", "out"), styles=(STYLE,))
print(f"[sapo-qhe139-p1] dataset: {paths[STYLE + '_train']}", flush=True)

# Optional warm-start adapter (self-aligned SFT), e.g.
#   /root/work/quantum-gpt2/sft_qhe139_out/v0-*/checkpoint-30
WARM = os.environ.get("QHE139_WARM_ADAPTER")
if WARM:
    print(f"[sapo-qhe139-p1] continuing from warm-start {WARM}", flush=True)

args = [
    "--rlhf_type", "grpo",
    "--loss_type", "sapo",
    "--model", "/root/work/filestorage/Qwen2.5-14B",
    "--check_model", "false",
    "--dataset", paths[STYLE + "_train"],
    "--split_dataset_ratio", "0",
    "--reward_funcs", "qhe139",
    "--use_vllm", "false",
    "--max_length", "4096",
    "--max_completion_length", "1536",
    "--num_generations", "4",
    "--generation_batch_size", "4",
    "--steps_per_generation", "4",
    "--tuner_type", "lora",
    "--target_modules", "all-linear",
    "--lora_rank", "16",
    "--lora_alpha", "32",
    "--lora_dropout", "0.05",
    "--torch_dtype", "bfloat16",
    "--per_device_train_batch_size", "1",
    "--gradient_accumulation_steps", "1",
    "--gradient_checkpointing", "false",
    "--learning_rate", "2e-5",
    "--max_steps", os.environ.get("QHE139_MAX_STEPS", "60"),
    "--logging_steps", "1",
    "--save_strategy", "steps",
    "--save_steps", "12",
    "--eval_strategy", "no",
    "--dataloader_num_workers", "1",
    "--dataset_num_proc", "1",
    "--report_to", "none",
    "--output_dir", f"/root/work/quantum-gpt2/sapo_qhe139_{STYLE}_out",
]
if WARM:
    args.insert(4, "--adapters")
    args.insert(5, WARM)
print(f"[sapo-qhe139-p1] invoking swift rlhf: {' '.join(args)}", flush=True)
from swift.pipelines.train.rlhf import rlhf_main  # noqa: E402
rlhf_main(args)
