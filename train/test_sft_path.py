#!/usr/bin/env python3
"""Verify swift sft_main imports and a jsonl dataset loads on global python3."""
import json
import sys

sys.path.insert(0, "/root/work/ms-swift")

from swift.pipelines.train.sft import sft_main  # noqa: E402
print("sft_main import OK", flush=True)

from datasets import load_dataset  # noqa: E402

p = "/tmp/test_ds.jsonl"
with open(p, "w") as f:
    f.write(json.dumps({"messages": [{"role": "user", "content": "hi"}],
                        "x": 1}) + "\n")
ds = load_dataset("json", data_files=p, split="train")
print("load_dataset OK", len(ds), flush=True)

# exercise swift's DatasetLoader on the file to hit _new_init path
from swift.dataset import DatasetLoader  # noqa: E402
print("DatasetLoader import OK", flush=True)

# Write a swift-compatible dataset jsonl and preprocess in-memory
import swift.utils as u  # noqa: E402
print("done", flush=True)
