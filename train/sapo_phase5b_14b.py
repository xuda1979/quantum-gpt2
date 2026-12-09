#!/usr/bin/env python3
"""Phase⑤b (formal train, continuation) SAPO run on ASI1.

Continues phase⑤ (train/sapo_phase5_14b.py) from its best checkpoint (c60,
dev 9/12) using the verified --adapters mechanism (ms-swift tuner.py:383-389:
`tuner.from_pretrained(model, adapters[0], is_trainable=True)` loads the
trained LoRA as the INITIAL trainable weights with a fresh lr schedule, so
learning continues instead of resuming a zeroed lr schedule).

Changes vs phase⑤:
   - --adapters <phase5 c60 ckpt>  (trained LoRA init, fresh lr 3e-5)
   - reward_qiskit_orm 渐近 reward: runnable-code bonus + per-case fraction
     (STATE_L0 动作①-sanctioned; does NOT touch the frozen grader/eval)
   - max_steps 60 (15 more rollouts ≈ +1.25 frozen-set epochs), save every 12
   - batch stays batch=1, num_generations=4 (same memory/gradient shape)

Usage on ASI1:
    python3 /root/software/quantum-gpt2/train/sapo_phase5b_14b.py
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
print(f"[sapo-phase5b] registered orms['qiskit'] -> {orms['qiskit'].__name__}",
      flush=True)

# 2) Generate the frozen 12-line dataset (train==val==12, see make_dataset.py).
from make_dataset import write_datasets  # noqa: E402
paths = write_datasets(os.path.join(REPO, "train", "out"))
print(f"[sapo-phase5b] dataset: {paths['train']}", flush=True)

C60 = "/root/work/quantum-gpt2/sapo_phase5_out/v0-20261202-171026/checkpoint-60"

# 3) Run swift rlhf: SAPO loss, 60 steps, save every 12, continue from c60 LoRA.
args = [
    "--rlhf_type", "grpo",
    "--loss_type", "sapo",
    "--model", "/root/work/filestorage/Qwen2.5-14B",
    "--adapters", C60,               # trained LoRA initial weights (fresh lr)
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
    "--learning_rate", "3e-5",
    "--max_steps", "60",
    "--logging_steps", "1",
    "--save_strategy", "steps",
    "--save_steps", "12",
    "--eval_strategy", "no",
    "--dataloader_num_workers", "1",
    "--dataset_num_proc", "1",
    "--report_to", "none",
    "--output_dir", "/root/work/quantum-gpt2/sapo_phase5b_out",
]
print(f"[sapo-phase5b] invoking swift rlhf: {' '.join(args)}", flush=True)
# NOTE: in-process rlhf_main (NOT swift.cli.main) keeps the ORM registered.
from swift.pipelines.train.rlhf import rlhf_main  # noqa: E402
rlhf_main(args)
