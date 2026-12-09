#!/usr/bin/env python3
"""Self-aligned SFT (v6) on the frozen 12: canonical for the 2, self-greedy for the 10.

Targets come from train/gen_self_aligned_sft.py which just replayed ⑤d c60's
greedy pass:
  - 10 passing problems -> target = model's OWN passing greedy text
    (style-preserving; v2's failure was canonical-vs-style mismatch ->
    SFTing passing 10 against canonical references queered their greedy paths)
  - w3 + deutsch_jozsa (FAIL) -> target = canonical reference (only passing form)

Dataset file sft_self_data.jsonl has {"id","passed","reason","gen_chars","text"}.
We build messages: user=make_prompt(prob), assistant=text (or canonical if !passed).
Then SFT @3e-5/40 steps from ⑤d c60, output sft_v6_out.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
# Env repaired (2026-12-03): python 3.11.13 global now carries pandas,
# json_repair, datasets 3.6.0 + pyarrow 18.1; venv 4.0.0 clash removed.
for p in (REPO, HERE, "/root/work/ms-swift"):
    if p not in sys.path:
        sys.path.insert(0, p)

import problems.dataset as D  # noqa: E402
from rollout.grade_rollout import make_prompt  # noqa: E402

SRC = "/root/work/quantum-gpt2/sft_self_data.jsonl"
out_dir = os.path.join(HERE, "out")
os.makedirs(out_dir, exist_ok=True)
dst = os.path.join(out_dir, "asi12_sft_v6_self.jsonl")

rows = []
with open(SRC) as f:
    for line in f:
        r = json.loads(line)
        prob = D.get(r["id"])
        if r["passed"]:
            target = r["text"]
        else:
            target = prob["reference"]
        rows.append({"messages": [
            {"role": "user", "content": make_prompt(prob)},
            {"role": "assistant", "content": target},
        ]})
with open(dst, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"[sft-v6] wrote {len(rows)} lines -> {dst}", flush=True)

C5D60 = "/root/work/quantum-gpt2/sapo_phase5d_out/v0-20261202-212832/checkpoint-60"

args = [
    "--model", "/root/work/filestorage/Qwen2.5-14B",
    "--adapters", C5D60,
    "--dataset", dst,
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
    "--learning_rate", "3e-5",
    "--max_steps", "40",
    "--logging_steps", "1",
    "--save_strategy", "steps",
    "--save_steps", "10",
    "--eval_strategy", "no",
    "--dataloader_num_workers", "1",
    "--dataset_num_proc", "1",
    "--report_to", "none",
    "--output_dir", "/root/work/quantum-gpt2/sft_v6_out",
]
print(f"[sft-v6] invoking swift sft: {' '.join(args)}", flush=True)
from swift.pipelines.train.sft import sft_main  # noqa: E402
sft_main(args)
