#!/usr/bin/env python3
"""Phase③ (train-link verification) SAPO 1-step smoke on ASI1.

Registers the custom Qiskit-grader ORM (train/reward_qiskit_orm.py) into
swift.rewards.orms under the name 'qiskit', then runs `swift rlhf` with
SAPO loss on the frozen 12-line dataset for exactly 1 optimizer step.

Objective (STATE_L0 阶段③判据): confirm trainable + a recoverable
checkpoint is saved, end-to-end on the box (14B LoRA bf16, 1 NPU, HF
rollout, no vLLM). The 1-step loss/checkpoint proves the chain
   dataset -> template encode -> rollout -> qiskit ORM reward -> SAPO loss
works before committing to a real training run.

Usage on ASI1:
    python3 /root/software/quantum-gpt2/train/sapo_smoke_14b.py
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
print(f"[sapo-smoke] registered orms['qiskit'] -> {orms['qiskit'].__name__}",
      flush=True)

# 2) Generate the frozen 12-line dataset (train==val==12, see make_dataset.py).
from make_dataset import write_datasets  # noqa: E402
paths = write_datasets(os.path.join(REPO, "train", "out"))
print(f"[sapo-smoke] dataset: {paths['train']}", flush=True)

# 3) Run swift rlhf with SAPO loss, 1 step, no vLLM.
from swift.cli.main import cli_main  # noqa: E402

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
    "--max_steps", "1",
    "--logging_steps", "1",
    "--save_strategy", "steps",
    "--save_steps", "1",
    "--eval_strategy", "no",
    "--dataloader_num_workers", "1",
    "--dataset_num_proc", "1",
    "--report_to", "none",
    "--output_dir", "/root/work/quantum-gpt2/sapo_smoke_out",
]
print(f"[sapo-smoke] invoking swift rlhf: {' '.join(args)}", flush=True)
# NOTE: must call rlhf_main in-process (NOT swift.cli.main which re-execs a
# subprocess and loses the ORM registration above).
from swift.pipelines.train.rlhf import rlhf_main  # noqa: E402
rlhf_main(args)
