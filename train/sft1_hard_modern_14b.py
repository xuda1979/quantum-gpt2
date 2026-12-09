#!/usr/bin/env python3
"""SFT-1 (surgical, hard_instruction): own-text for the 22 currently-passing
tasks + 18 synthetic modern-API problems (§4-compliant, NO IBM text).

L0 §186 action: target = keep the 22 passers (own greedy text, style-preserving)
while teaching modern Qiskit 2.x simulator/execution idioms from the synthetic
corpus. Low dose: <=10 steps, LR <=3e-5. Continue from hard SAPO v2-134001 c36.

Inputs (on the box):
  /root/work/quantum-gpt2/sft1_targets_own22.jsonl   (own-text targets, 22)
  /root/work/quantum-gpt2/synthetic_modern_corpus.jsonl (18 synthetic rows)
  /root/work/quantum-gpt2/grader/qhe139_runner.py    (frozen prompt builder)
  /root/work/quantum-gpt2/problems/qhe139/           (frozen 139 set)

Usage (on the box):
    python3 train/sft1_hard_modern_14b.py \
        --model /root/work/filestorage/Qwen2.5-14B \
        --adapters /root/work/quantum-gpt2/sapo_qhe139_hard_instruction_out/v2-*/checkpoint-36
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (REPO, HERE, "/root/work/ms-swift"):
    if p not in sys.path:
        sys.path.insert(0, p)

# NPU host: register torch_npu BEFORE any transformers arg parsing/validation.
# Without this (and without the Ascend driver lib64 in LD_LIBRARY_PATH) the
# trainer sees no device and rejects bf16 ("Your setup doesn't support bf16/gpu").
if "ASCEND_TOOLKIT_HOME" in os.environ:
    import torch_npu  # noqa: E402
    import torch  # noqa: E402
    print(f"[sft1] torch_npu registered: npu_avail={torch.npu.is_available()} "
          f"count={torch.npu.device_count()}", flush=True)

from grader import qhe139_runner as R  # noqa: E402


def build_dataset(style, targets_path, corpus_path, out_path):
    """40 rows: 22 own-text (frozen qhe139 hard prompts) + 18 synthetic."""
    rows = R.load_rows(style)
    row_by_id = {r["task_id"]: r for r in rows}
    own_by_id = {}
    for ln in open(targets_path):
        if ln.strip():
            t = json.loads(ln)
            own_by_id[t["task_id"]] = t
    written_own = 0
    with open(out_path, "w") as f:
        for tid, t in own_by_id.items():
            row = row_by_id[tid]
            msg = {"messages": [
                {"role": "system", "content": R.SYS_PROMPT},
                {"role": "user", "content": R.build_user_prompt(row, style)},
                {"role": "assistant", "content": t["target"]},
            ]}
            f.write(json.dumps(msg, ensure_ascii=False) + "\n")
            written_own += 1
        for ln in open(corpus_path):
            if not ln.strip():
                continue
            c = json.loads(ln)
            assert c.get("synthetic") and c.get("reference_verified"), "corpus row not verified"
            f.write(json.dumps({"messages": c["messages"]}, ensure_ascii=False) + "\n")
    print(f"[sft1] {written_own} own + corpus rows -> {out_path}", flush=True)
    return written_own


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--targets", default="/root/work/quantum-gpt2/sft1_targets_own22.jsonl")
    ap.add_argument("--corpus", default="/root/work/quantum-gpt2/synthetic_modern_corpus.jsonl")
    ap.add_argument("--output-dir", default="/root/work/quantum-gpt2/sft1_hard_out")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--save-steps", type=int, default=5)
    ap.add_argument("--device", default="npu:0")
    a = ap.parse_args()

    os.makedirs(a.output_dir, exist_ok=True)
    dst = os.path.join(a.output_dir, "sft1_hard_own22_plus_synth18.jsonl")
    n_own = build_dataset("hard_instruction", a.targets, a.corpus, dst)

    args = [
        "--model", a.model,
        "--adapters", a.adapters,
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
        "--gradient_checkpointing", "true",
        "--learning_rate", str(a.lr),
        "--max_steps", str(a.max_steps),
        "--logging_steps", "1",
        "--save_strategy", "steps",
        "--save_steps", str(a.save_steps),
        "--eval_strategy", "no",
        "--dataloader_num_workers", "1",
        "--dataset_num_proc", "1",
        "--report_to", "none",
        "--output_dir", a.output_dir,
    ]
    print(f"[sft1] swift sft ({n_own}+corpus rows, {a.max_steps} steps @ {a.lr})", flush=True)
    from swift.pipelines.train.sft import sft_main  # noqa: E402
    sft_main(args)


if __name__ == "__main__":
    sys.exit(main())
