#!/usr/bin/env python3
"""Phase⑤d SAPO continuation after the SFT warm-start.

Continues from train/sapo_sft_warmstart_14b.py (v3 surgical: 2-problem
canonical SFT @1e-5/20 steps). The warm-start reshaped the two hard problems:

   - w3: degenerate 2278-char repeated circuit -> NON-degenerate 256-char
     (still wrong, but the rollout now samples diverse candidates, giving
     SAPO a real reward gradient where before all samples were uniformly
     degenerate -> group-mean advantage ~0).
   - deutsch_jozsa: full D-J sandwich changed toward minimal-oracle form.

SAPO then polishes these (and re-confirms the preserved 10) under the frozen
grader reward. Same recipe as ⑤c minus repetition_penalty (w3 no longer needs
it after the warm-start) and continuing from the SFT adapter.

Usage on ASI1:
    python3 /root/software/quantum-gpt2/train/sapo_phase5d_14b.py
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
print(f"[sapo-phase5d] registered orms['qiskit'] -> {orms['qiskit'].__name__}",
      flush=True)

# 2) Generate the frozen 12-line dataset (train==val==12, see make_dataset.py).
from make_dataset import write_datasets  # noqa: E402
paths = write_datasets(os.path.join(REPO, "train", "out"))
print(f"[sapo-phase5d] dataset: {paths['train']}", flush=True)

SFTV3C20 = ("/root/work/quantum-gpt2/sapo_phase5c_sft_v3_out/"
            "v0-20261202-211348/checkpoint-20")

# 3) Run swift rlhf: SAPO loss, 60 steps, save every 12, continue from SFT c20.
args = [
    "--rlhf_type", "grpo",
    "--loss_type", "sapo",
    "--model", "/root/work/filestorage/Qwen2.5-14B",
    "--adapters", SFTV3C20,            # SFT warm-started LoRA (fresh lr)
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
    "--learning_rate", "2e-5",
    "--max_steps", "60",
    "--logging_steps", "1",
    "--save_strategy", "steps",
    "--save_steps", "12",
    "--eval_strategy", "no",
    "--dataloader_num_workers", "1",
    "--dataset_num_proc", "1",
    "--report_to", "none",
    "--output_dir", "/root/work/quantum-gpt2/sapo_phase5d_out",
]
print(f"[sapo-phase5d] invoking swift rlhf: {' '.join(args)}", flush=True)
# NOTE: in-process rlhf_main (NOT swift.cli.main) keeps the ORM registered.
from swift.pipelines.train.rlhf import rlhf_main  # noqa: E402
rlhf_main(args)
