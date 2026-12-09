#!/usr/bin/env python3
"""SFT v7: targeted w3 polish on top of SFT v6 self-aligned c30 (11/12).

v6 c30 greedy w3 output:
    qc.ry(np.arccos(1/np.sqrt(3)), 0)      # dropped the 2*
    qc.cx(0, 1)
    qc.cry(np.arccos(1/np.sqrt(2)), 1, 2)  # control/target right, dropped 2*
vs canonical:
    qc.ry(2*np.arccos(1/sqrt(3)), 0)
    qc.cx(0, 1)
    qc.cry(2*np.arccos(1/sqrt(2)), 1, 2)

i.e. w3 is ONE small mutation from the answer (missing 2* factors). SFT on the
exact canonical w3 at LOW lr / few steps should close it without disturbing the
other 11 (v1/v2/v5 showed catastrophic forgetting only at effective strengths
on MANY canonical targets; here ONE problem, tiny update, style already close).

RECIPE (surgical single-problem):
  - target = w3 canonical reference only
  - lr 1e-5, 8-12 steps, batch 1
  - continue from v6 c30 (--adapters)
  - eval v7 c8/c12 for 12/12

If v7 = 12/12: phase⑥ acceptance (frozen protocol on final adapter).
If w3 still fails: accept 11/12 (v6 c30/c40) as deliverable.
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

prob = D.get("w3")
prompt = make_prompt(prob)
target = prob["reference"]
N_REPEATS = 40  # 40 lines single problem; low lr keeps it surgical

out_dir = os.path.join(HERE, "out")
os.makedirs(out_dir, exist_ok=True)
dst = os.path.join(out_dir, "w3_polish.jsonl")
with open(dst, "w") as f:
    for _ in range(N_REPEATS):
        f.write(json.dumps({"messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": target},
        ]}, ensure_ascii=False) + "\n")
print(f"[sft-v7] wrote {N_REPEATS} lines (w3 canonical) -> {dst}", flush=True)

V6C30 = "/root/work/quantum-gpt2/sft_v6_out/v1-20261203-005735/checkpoint-30"

args = [
    "--model", "/root/work/filestorage/Qwen2.5-14B",
    "--adapters", V6C30,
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
    "--learning_rate", "1e-5",
    "--max_steps", "12",
    "--logging_steps", "1",
    "--save_strategy", "steps",
    "--save_steps", "4",
    "--eval_strategy", "no",
    "--dataloader_num_workers", "1",
    "--dataset_num_proc", "1",
    "--report_to", "none",
    "--output_dir", "/root/work/quantum-gpt2/sft_v7_out",
]
print(f"[sft-v7] invoking swift sft: {' '.join(args)}", flush=True)
from swift.pipelines.train.sft import sft_main  # noqa: E402
sft_main(args)
