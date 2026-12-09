#!/usr/bin/env python3
"""Phase⑤ (formal train) SAPO run on ASI1.

Scales phase④ (train/sapo_phase4_14b.py): from 12 steps to 60 (5 epochs of
the 12-problem set at batch=1, num_generations=2), lr 1e-5 -> 5e-5 (phase④
lora_B stayed ~1e-4 at 1e-5; 5e-5 targets a visible B·A weight change).

Same wiring as phase④ (ORM registration + in-process rlhf_main + frozen
12-problem dataset). Checkpoints every 12 steps -> eval externally with
tools/box_eval_adapter_14b.py; dev must exceed the 8/12 baseline to count
as an improvement (STATE_L0 阶段⑤判据).

Usage on ASI1:
    python3 /root/software/quantum-gpt2/train/sapo_phase5_14b.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (REPO, HERE, "/root/work/ms-swift"):
    if p not in sys.path:
        sys.path.insert(0, p)

# 1) Register the custom ORM BEFORE swift.rewards.orms is frozen.
from swift.rewards import orms  # noqa: E402
from reward_qiskit_orm import register  # noqa: E402
register(orms)
print(f"[sapo-phase5] registered orms['qiskit'] -> {orms['qiskit'].__name__}",
      flush=True)

# 2) Generate the frozen 12-line dataset (train==val==12, see make_dataset.py).
from make_dataset import write_datasets  # noqa: E402
paths = write_datasets(os.path.join(REPO, "train", "out"))
print(f"[sapo-phase5] dataset: {paths['train']}", flush=True)

# 3) Run swift rlhf: SAPO loss, 60 steps, save every 12, no vLLM.
args = [
    "--rlhf_type", "grpo",
    "--loss_type", "sapo",
    "--model", "/root/work/filestorage/Qwen2.5-14B",
    "--check_model", "false",
    "--dataset", paths["train"],
    "--split_dataset_ratio", "0",
    "--reward_funcs", "qiskit",
    "--use_vllm", "false",
    "--max_length", "2048",
    "--max_completion_length", "1024",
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
    "--learning_rate", "5e-5",
    "--max_steps", "60",
    "--logging_steps", "1",
    "--save_strategy", "steps",
    "--save_steps", "12",
    "--eval_strategy", "no",
    "--dataloader_num_workers", "1",
    "--dataset_num_proc", "1",
    "--report_to", "none",
    "--output_dir", "/root/work/quantum-gpt2/sapo_phase5_out",
]
print(f"[sapo-phase5] invoking swift rlhf: {' '.join(args)}", flush=True)
# NOTE: in-process rlhf_main (NOT swift.cli.main) keeps the ORM registered.
from swift.pipelines.train.rlhf import rlhf_main  # noqa: E402
rlhf_main(args)
