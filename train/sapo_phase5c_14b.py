#!/usr/bin/env python3
"""Phase⑤c (formal train, continuation) SAPO run on ASI1.

Continues phase⑤b (train/sapo_phase5b_14b.py, best c60: dev 10/12) with two
rollout knobs to break the two remaining failures:

  1. w3 (3-qubit W-state): greedy emits a DEGENERATE repeated circuit
     (~2280 chars of repeating cx/h blocks) and all 4 rollout samples were
     uniformly degenerate -> group-mean advantage ~0 -> no learning signal.
     -> --repetition_penalty 1.1 penalizes repeated tokens so samples
        diversify and the W-state decomposition can be discovered.
  2. deutsch_jozsa: model over-engineers (full H-oracle-H measure sandwich)
     while the expected answer is the minimal CX(0,n) oracle. Runnable but
     0 cases pass -> 0.3 partial credit. Continuation + diverse samples
     should drive it toward the minimal form.

Also caps --max_completion_length 1024 -> 512 (all 12 reference circuits are
<= ~450 chars; caps degenerate ballooning and saves rollout compute).

Everything else identical to phase⑤b: lambda --adapters phase5b c60 (trained
LoRA init), partial reward, batch=1, num_generations=4, lr 3e-5, 60 steps,
save every 12.

Usage on ASI1:
    python3 /root/software/quantum-gpt2/train/sapo_phase5c_14b.py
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
print(f"[sapo-phase5c] registered orms['qiskit'] -> {orms['qiskit'].__name__}",
      flush=True)

# 2) Generate the frozen 12-line dataset (train==val==12, see make_dataset.py).
from make_dataset import write_datasets  # noqa: E402
paths = write_datasets(os.path.join(REPO, "train", "out"))
print(f"[sapo-phase5c] dataset: {paths['train']}", flush=True)

C5B60 = "/root/work/quantum-gpt2/sapo_phase5b_out/v0-20261202-182157/checkpoint-60"

# 3) Run swift rlhf: SAPO loss, 60 steps, save every 12, continue from 5b c60.
args = [
    "--rlhf_type", "grpo",
    "--loss_type", "sapo",
    "--model", "/root/work/filestorage/Qwen2.5-14B",
    "--adapters", C5B60,               # phase5b trained LoRA (fresh lr)
    "--check_model", "false",
    "--dataset", paths["train"],
    "--split_dataset_ratio", "0",
    "--reward_funcs", "qiskit",
    "--use_vllm", "false",
    "--max_length", "2048",
    "--max_completion_length", "512",  # cap degenerate ballooning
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
    "--repetition_penalty", "1.1",     # break w3 degenerate loop
    "--max_steps", "60",
    "--logging_steps", "1",
    "--save_strategy", "steps",
    "--save_steps", "12",
    "--eval_strategy", "no",
    "--dataloader_num_workers", "1",
    "--dataset_num_proc", "1",
    "--report_to", "none",
    "--output_dir", "/root/work/quantum-gpt2/sapo_phase5c_out",
]
print(f"[sapo-phase5c] invoking swift rlhf: {' '.join(args)}", flush=True)
# NOTE: in-process rlhf_main (NOT swift.cli.main) keeps the ORM registered.
from swift.pipelines.train.rlhf import rlhf_main  # noqa: E402
rlhf_main(args)
