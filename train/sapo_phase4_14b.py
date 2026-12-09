#!/usr/bin/env python3
"""Phase④ (small-scale train) SAPO run on ASI1.

Extends the phase③ smoke (train/sapo_smoke_14b.py) to a small real run:
   - 12 frozen problems (train==val==12, adjudicated)
   - num_generations=2, per-step on-policy rollout
   - max_steps=12 (one pass over the problem set at batch=1), save every 6
   - same ORM registration + in-process rlhf_main (phase③ lessons)

Acceptance (STATE_L0 阶段④判据): recoverable checkpoints + dev eval >= 8/12
base; run the paired box-side eval (tools/box_eval_adapter_14b.py) on the
final checkpoint.

Usage on ASI1:
    python3 /root/software/quantum-gpt2/train/sapo_phase4_14b.py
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
register(orms)  # adds orms['qiskit'] = QiskitGraderORM (idempotent)
print(f"[sapo-phase4] registered orms['qiskit'] -> {orms['qiskit'].__name__}",
      flush=True)

# 2) Generate the frozen 12-line dataset (train==val==12, see make_dataset.py).
from make_dataset import write_datasets  # noqa: E402
paths = write_datasets(os.path.join(REPO, "train", "out"))
print(f"[sapo-phase4] dataset: {paths['train']}", flush=True)

# 3) Run swift rlhf: SAPO loss, 12 steps, save every 6, no vLLM.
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
    "--num_generations", "2",
    "--generation_batch_size", "2",
    "--steps_per_generation", "2",
    "--tuner_type", "lora",
    "--target_modules", "all-linear",
    "--lora_rank", "16",
    "--lora_alpha", "32",
    "--lora_dropout", "0.05",
    "--torch_dtype", "bfloat16",
    "--per_device_train_batch_size", "1",
    "--gradient_accumulation_steps", "1",
    "--gradient_checkpointing", "false",
    "--learning_rate", "1e-5",
    "--max_steps", "12",
    "--logging_steps", "1",
    "--save_strategy", "steps",
    "--save_steps", "6",
    "--eval_strategy", "no",
    "--dataloader_num_workers", "1",
    "--dataset_num_proc", "1",
    "--report_to", "none",
    "--output_dir", "/root/work/quantum-gpt2/sapo_phase4_out",
]
print(f"[sapo-phase4] invoking swift rlhf: {' '.join(args)}", flush=True)
# NOTE: in-process rlhf_main (NOT swift.cli.main) keeps the ORM registered.
from swift.pipelines.train.rlhf import rlhf_main  # noqa: E402
rlhf_main(args)
