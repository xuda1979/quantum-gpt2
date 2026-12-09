#!/usr/bin/env python3
"""Phase⑤e SAPO continuation from SFT v6 self-aligned (11/12).

SFT v6 (self-aligned: canonical targets for w3 + deutsch_jozsa, model's own
passing greedy text for the other 10; lr 3e-5/40 steps from ⑤d c60) produced
the first 11/12: deutsch_jozsa PASS (canonical `if balanced: qc.cx(0,n)`
imprinted and survived), all 10 preserved (self-targets kept their style),
and ONLY w3 FAILS -- but runnable and close:

    qc.ry(np.arccos(1/sqrt(3)), 0)      # dropped the 2*
    qc.cx(0, 1)
    qc.cry(np.arccos(1/sqrt(2)), 0, 2)  # control 0 not 1, dropped 2*

vs canonical ry(2*arccos(1/sqrt(3))),0 / cx(0,1) / cry(2*arccos(1/sqrt(2))),1,2.

Unlike the pre-warm-start degenerate w3 (all samples uniform -> group-mean
advantage ~0), v6's w3 is RUNNABLE and one small mutation from the answer:
the partial reward (0.3 base + 0.7*case fraction) now gives a real gradient.
SAPO ⑤e polishes w3 while re-confirming the other 11. Same recipe as ⑤d
(lr 2e-5, 60 steps, save every 12) continuing from v6 c30.

Usage on ASI1:
    python3 /root/software/quantum-gpt2/train/sapo_phase5e_14b.py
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
print(f"[sapo-phase5e] registered orms['qiskit'] -> {orms['qiskit'].__name__}",
      flush=True)

# 2) Generate the frozen 12-line dataset (train==val==12, see make_dataset.py).
from make_dataset import write_datasets  # noqa: E402
paths = write_datasets(os.path.join(REPO, "train", "out"))
print(f"[sapo-phase5e] dataset: {paths['train']}", flush=True)

SFTV6C30 = ("/root/work/quantum-gpt2/sft_v6_out/"
            "v1-20261203-005735/checkpoint-30")

# 3) Run swift rlhf: SAPO loss, 60 steps, save every 12, continue from v6 c30.
args = [
    "--rlhf_type", "grpo",
    "--loss_type", "sapo",
    "--model", "/root/work/filestorage/Qwen2.5-14B",
    "--adapters", SFTV6C30,            # v6 self-aligned LoRA c30 (fresh lr)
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
    "--output_dir", "/root/work/quantum-gpt2/sapo_phase5e_out",
]
print(f"[sapo-phase5e] invoking swift rlhf: {' '.join(args)}", flush=True)
# NOTE: in-process rlhf_main (NOT swift.cli.main) keeps the ORM registered.
from swift.pipelines.train.rlhf import rlhf_main  # noqa: E402
rlhf_main(args)
