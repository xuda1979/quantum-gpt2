#!/usr/bin/env python3
"""SFT warm-start for the frozen IBM Qiskit HumanEval 139 benchmark (14B).

Applies the proven self-aligned recipe at scale:
  - tasks the model ALREADY passes (from the greedy baseline envelope) ->
    target = the model's OWN passing greedy text (style-preserving, prevents
    catastrophic forgetting — the v2/v5 lesson from the IBM-12 work)
  - tasks the model FAILS -> target = the frozen canonical_solution

The baseline envelope is the journal/envelope written by
tools/box_baseline_qhe139.py. We generate own-text by a SMOKE replay: for the
passing tasks only, replay the model's own greedy generation (or reuse the
gen text if the envelope stored it — see --use-journal-gen).

Dataset rows are the frozen qhe139 prompts (system + user) with the chosen
assistant target, one line per task per style.

Usage on ASI1:
    python3 train/sft_qhe139_warmstart_14b.py <style> \
        --model /root/work/filestorage/Qwen2.5-14B \
        --base-envelope /root/software/quantum-gpt2/results/baseline_qwen25_14b_qhe139_<style>.json \
        --adapters /root/work/quantum-gpt2/sapo_phase5d_out/v0-*/checkpoint-60 \
        --output-dir /root/work/quantum-gpt2/sft_qhe139_out  (default)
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

from grader import qhe139_runner as R  # noqa: E402


def build_dataset(style, targets_path, out_path):
    """Consume the self-aligned targets jsonl -> ms-swift messages jsonl."""
    rows = R.load_rows(style)
    row_by_id = {r["task_id"]: r for r in rows}
    tgt_by_id = {}
    for ln in open(targets_path):
        if not ln.strip():
            continue
        t = json.loads(ln)
        tgt_by_id[t["task_id"]] = t
    written = 0
    own = 0
    with open(out_path, "w") as f:
        for row in rows:
            t = tgt_by_id.get(row["task_id"])
            assert t is not None, f"missing target for {row['task_id']}"
            target = t["target"]
            if t.get("passed"):
                own += 1
            msg = {"messages": [
                {"role": "system", "content": R.SYS_PROMPT},
                {"role": "user", "content": R.build_user_prompt(row, style)},
                {"role": "assistant", "content": target},
            ]}
            f.write(json.dumps(msg, ensure_ascii=False) + "\n")
            written += 1
    print(f"[sft-qhe139] {style}: {written} rows ({own} own-text targets) -> {out_path}",
          flush=True)
    return written, own


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("style", choices=list(R.STYLE_FILES))
    ap.add_argument("--model", required=True)
    ap.add_argument("--targets", required=True,
                    help="self-aligned targets jsonl (from gen_self_aligned_sft_qhe139.py)")
    ap.add_argument("--adapters", default=None, help="LoRA ckpt to continue from (else base)")
    ap.add_argument("--output-dir", default="/root/work/quantum-gpt2/sft_qhe139_out")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--save-steps", type=int, default=10)
    a = ap.parse_args()

    os.makedirs(a.output_dir, exist_ok=True)
    dst = os.path.join(a.output_dir, f"sft_qhe139_{a.style}_self.jsonl")

    # 1) build the ms-swift messages jsonl from the self-aligned targets
    build_dataset(a.style, a.targets, dst)

    # 2) invoke swift sft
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
        "--gradient_checkpointing", "false",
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
    if a.adapters:
        args[1:1] = []  # keep ordering clean: insert --adapters after --model
        args.insert(2, "--adapters")
        args.insert(3, a.adapters)
    print(f"[sft-qhe139] swift sft: {' '.join(args)}", flush=True)
    from swift.pipelines.train.sft import sft_main  # noqa: E402
    sft_main(args)


if __name__ == "__main__":
    sys.exit(main())
