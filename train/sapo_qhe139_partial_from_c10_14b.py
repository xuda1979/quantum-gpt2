#!/usr/bin/env python3
"""SAPO (dense partial-credit reward) from c10 on qhe139 hard.

Fixes the zero-variance problem of the 3-level reward: uses qhe139p ORM
(assert-fraction partial credit) + num_generations=4 so GRPO groups have real
intra-group spread. Starts from the SFT'd c10 adapter so it trains from an
already modern-API-aware policy.

Usage on ASI1:
    QHE139_MAX_STEPS=80 setsid python3 train/sapo_qhe139_partial_from_c10_14b.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (REPO, HERE, os.path.join(REPO, "tools"), "/root/work/ms-swift"):
    if p not in sys.path:
        sys.path.insert(0, p)

# The reward subprocess must run in a qiskit-complete interpreter. The swift
# venv has qiskit_aer but lacks qiskit_ibm_runtime/pylatexenc, so grading there
# would collapse every reward to 0.1. Pin the verified eval env: a fresh venv
# on shared NFS (qiskit 2.6.2 + aer 0.18.4 + ibm-runtime 0.52.1), selftest
# PARTIAL_SELFTEST_OK. (The old qhe139_env is a dangling 3.11.13 symlink.)
os.environ.setdefault("QHE139_GRADE_PYTHON", "/root/work/qhe139_grade_venv/bin/python")
os.environ.pop("QHE139_GRADE_PYTHONPATH", None)
os.environ.pop("PYTHONPATH", None)

STYLE = os.environ.get("QHE139_STYLE", "hard_instruction")
WARM = os.environ.get(
    "QHE139_WARM_ADAPTER",
    "/root/work/quantum-gpt2/sft1_hard_out/v0-20261205-080850/checkpoint-10",
)
MAX_STEPS = os.environ.get("QHE139_MAX_STEPS", "80")
OUT = os.environ.get(
    "QHE139_OUT", "/root/work/quantum-gpt2/sapo_qhe139_hard_partial_out")

from swift.rewards import orms  # noqa: E402
from reward_qhe139_partial_orm import register  # noqa: E402
register(orms)
print(f"[sapo-partial] registered orms['qhe139p'] -> {orms['qhe139p'].__name__}",
      flush=True)

from make_dataset_qhe139 import write_datasets  # noqa: E402
paths = write_datasets(os.path.join(REPO, "train", "out"), styles=(STYLE,))
print(f"[sapo-partial] dataset: {paths[STYLE + '_train']}", flush=True)
print(f"[sapo-partial] warm-start adapter: {WARM}", flush=True)
assert os.path.isfile(os.path.join(WARM, "adapter_model.safetensors")), WARM

args = [
    "--rlhf_type", "grpo",
    "--loss_type", "sapo",
    "--model", "/root/work/filestorage/Qwen2.5-14B",
    "--adapters", WARM,
    "--check_model", "false",
    "--dataset", paths[STYLE + "_train"],
    "--split_dataset_ratio", "0",
    "--reward_funcs", "qhe139p",
    "--use_vllm", "false",
    "--max_length", "4096",
    "--max_completion_length", "1280",
    "--temperature", "0.7",
    "--top_p", "0.9",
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
    "--gradient_checkpointing", "true",
    "--learning_rate", "2e-5",
    "--max_steps", MAX_STEPS,
    "--logging_steps", "1",
    "--save_strategy", "steps",
    "--save_steps", "10",
    "--eval_strategy", "no",
    "--dataloader_num_workers", "1",
    "--dataset_num_proc", "1",
    "--report_to", "none",
    "--output_dir", OUT,
]
print(f"[sapo-partial] invoking swift rlhf", flush=True)
from swift.pipelines.train.rlhf import rlhf_main  # noqa: E402
rlhf_main(args)
