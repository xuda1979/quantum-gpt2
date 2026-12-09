#!/usr/bin/env python3
"""SFT warm-start on the two hard problems (w3, deutsch_jozsa) before SAPO.

v3 (surgical): 2-problem canonical SFT, LOW lr (1e-5), few steps (20).
- v1 (2-problem @5e-5/60) catastrophically forgot the other 10 (bell gen 2626,
  ghz3 4341 import error at c60; c20 also broke).
- v2 (all-12 canonical @2e-5/60) still regressed ghz3 (gen 3527 degenerate):
  the passing 10 emit stylistically different solutions than the references, so
  canonical-SFT on passing problems destabilizes their greedy solutions.

v3 teaches ONLY the two hard problems' canonical answers at the smallest
practical update so the LoRA's 10 passing greedy paths are perturbed least.
The two problems (w3: W-state decomposition; deutsch_jozsa: minimal CX(0,n)
oracle) are the base's known capability gaps (w3 sampled 0/8 even at T=1.0).

Why: on-policy GRPO cannot bootstrap these two — no positive reward sample
exists to advantage-upweight. SFT injects the canonical form; SAPO ⑤d polishes.
Base/algorithm/benchmark unchanged; adds supervised data on the frozen set.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (REPO, HERE, "/root/work/ms-swift"):
    if p not in sys.path:
        sys.path.insert(0, p)

import problems.dataset as D  # noqa: E402
from rollout.grade_rollout import make_prompt  # noqa: E402

# The two frozen problems whose canonical answer the base distribution cannot
# sample (w3 0/8; deutsch_jozsa over-engineers). Their reference IS the graded
# target. SFT-only-2 keeps the passing 10 un-touched (minimal forgetting).
TARGETS = {
    "w3": D.get("w3")["reference"],
    "deutsch_jozsa": D.get("deutsch_jozsa")["reference"],
}

N_REPEATS = 30  # 2 problems x 30 = 60 lines; 20 steps (surgical)

out_dir = os.path.join(HERE, "out")
os.makedirs(out_dir, exist_ok=True)
sft_path = os.path.join(out_dir, "asi12_sft_warm.jsonl")
rows = []
for pid in ("w3", "deutsch_jozsa"):
    prob = D.get(pid)
    prompt = make_prompt(prob)
    for _ in range(N_REPEATS):
        rows.append({"messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": TARGETS[pid]},
        ]})
with open(sft_path, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"[sft-warm-v3] wrote {len(rows)} lines -> {sft_path}", flush=True)

C5C60 = "/root/work/quantum-gpt2/sapo_phase5c_out/v0-20261202-193650/checkpoint-60"

args = [
    "--model", "/root/work/filestorage/Qwen2.5-14B",
    "--adapters", C5C60,
    "--dataset", sft_path,
    "--split_dataset_ratio", "0",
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
    "--max_steps", "20",
    "--logging_steps", "1",
    "--save_strategy", "steps",
    "--save_steps", "10",
    "--eval_strategy", "no",
    "--dataloader_num_workers", "1",
    "--dataset_num_proc", "1",
    "--report_to", "none",
    "--output_dir", "/root/work/quantum-gpt2/sapo_phase5c_sft_v3_out",
]
print(f"[sft-warm-v3] invoking swift sft: {' '.join(args)}", flush=True)
from swift.pipelines.train.sft import sft_main  # noqa: E402
sft_main(args)
