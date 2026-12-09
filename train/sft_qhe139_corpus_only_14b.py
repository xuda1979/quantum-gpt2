#!/usr/bin/env python3
"""COMPLIANT SFT: train Qwen2.5-14B on the synthetic modern-API corpus ONLY.

Hard rule: the frozen IBM-139 benchmark is EVAL-ONLY. Nothing from it enters
training (no prompts, no canonical, no per-task results, no own-text targets).
This script reads ONLY train/out/synthetic_modern_corpus.jsonl, whose every
row is synthetic + reference_verified (see make_synthetic_modern_corpus.py).

Starts from the BASE model (fresh LoRA), not from any IBM-derived adapter.

Usage (on ASI4):
    python3 train/sft_qhe139_corpus_only_14b.py \
        --model /root/work/filestorage/Qwen2.5-14B \
        --steps 200 \
        --output-dir /root/work/quantum-gpt2/sft_qhe_corpus_out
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

if "ASCEND_TOOLKIT_HOME" in os.environ:
    import torch_npu  # noqa: E402
    import torch  # noqa: E402
    print(f"[sft-corpus] torch_npu: npu_avail={torch.npu.is_available()} "
          f"count={torch.npu.device_count()}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/work/filestorage/Qwen2.5-14B")
    ap.add_argument("--corpus", default="/root/work/quantum-gpt2/train/out/synthetic_modern_corpus.jsonl")
    ap.add_argument("--output-dir", default="/root/work/quantum-gpt2/sft_qhe_corpus_out")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--save-steps", type=int, default=50)
    a = ap.parse_args()

    # Hard leak guard: refuse if any corpus row is not synthetic/verified.
    rows = []
    with open(a.corpus) as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            assert r.get("synthetic") is True, f"non-synthetic row: {r.get('id')}"
            assert r.get("reference_verified") is True, f"unverified row: {r.get('id')}"
            rows.append(r)
    print(f"[sft-corpus] {len(rows)} synthetic rows (leak guard passed)", flush=True)

    os.makedirs(a.output_dir, exist_ok=True)
    dst = os.path.join(a.output_dir, "corpus_only_sft.jsonl")
    with open(dst, "w") as f:
        for r in rows:
            f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")

    args = [
        "--model", a.model,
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
        "--num_train_epochs", "1",
        "--max_steps", str(a.steps),
        "--logging_steps", "1",
        "--save_strategy", "steps",
        "--save_steps", str(a.save_steps),
        "--eval_strategy", "no",
        "--dataloader_num_workers", "1",
        "--dataset_num_proc", "1",
        "--report_to", "none",
        "--output_dir", a.output_dir,
    ]
    print(f"[sft-corpus] swift sft: {len(rows)} rows, {a.steps} steps @ {a.lr}", flush=True)
    from swift.pipelines.train.sft import sft_main  # noqa: E402
    sft_main(args)


if __name__ == "__main__":
    sys.exit(main())
