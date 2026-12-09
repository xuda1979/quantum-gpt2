"""Regression tests for the SAPO training dataset generator.

The training input for the 12-problem IBM benchmark must use the EXACT same
prompt the eval sends to the model (rollout.grade_rollout.make_prompt), so the
policy trains under the evaluation distribution. It must serialize as ms-swift
GRPO jsonl: one {"messages":[{"role":"user","content":...}]} object per line.
"""
import json
import os
import sys

import problems.dataset as D
from rollout.grade_rollout import make_prompt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "train"))
import make_dataset  # noqa: E402


def test_build_line_uses_eval_prompt_without_leak():
    for prob in D.PROBLEMS:
        line = make_dataset.build_line(prob)
        assert set(line.keys()) == {"messages"}
        (msg,) = line["messages"]
        assert set(msg.keys()) == {"role", "content"}
        assert msg["role"] == "user"
        # training prompt == eval prompt, byte-for-byte
        assert msg["content"] == make_prompt(prob)
        # the reference solution must NEVER appear in the training input
        assert prob["reference"] not in msg["content"]


def test_write_datasets_produces_valid_jsonl():
    out = make_dataset.write_datasets(out_dir=make_dataset._TMP_OUT)
    for path in (out["train"], out["val"]):
        assert os.path.isfile(path), path
        with open(path) as f:
            rows = [json.loads(l) for l in f if l.strip()]
        assert len(rows) == len(D.PROBLEMS)
        ids_in_file = set()
        for row in rows:
            (msg,) = row["messages"]
            content = msg["content"]
            # each problem appears exactly once (train == val == 12 problems)
            hits = [p for p in D.PROBLEMS if make_prompt(p) == content]
            assert len(hits) == 1
            ids_in_file.add(hits[0]["id"])
        assert ids_in_file == set(D.ids())
