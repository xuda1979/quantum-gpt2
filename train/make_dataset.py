"""Generate ms-swift SAPO GRPO jsonl datasets for the 12-problem IBM benchmark.

Each training line uses the EXACT same prompt the eval sends to the model
(rollout.grade_rollout.make_prompt), so the policy trains under the evaluation
distribution. One ms-swift conversation per problem:

    {"messages": [{"role": "user", "content": <make_prompt(prob)>}]}

A single sample is a full do-everything prompt: the spec, the starter and the
"Return ONLY the complete Python module..." instruction. The reference solution
is intentionally excluded and is only used by the grading reward at rollout.

Deliberate design decision (see STATE_L0.md, phase-③ note): train == val == 12
(no holdout). Acceptance (AGENT_INSTRUCTIONS_v2 §验收) is defined as the frozen
12-problem set passing 100%, so the policy must be trained on the full set it
will be evaluated on; the reward signal already comes from the frozen grader at
rollout. Consequently the dev score is a frozen-set masterytracker, NOT a
generalization claim; generalization to unseen problems is out of scope until a
held-out eval is explicitly requested.
"""
import json
import os

import problems.dataset as D
from rollout.grade_rollout import make_prompt

HERE = os.path.dirname(os.path.abspath(__file__))
_TMP_OUT = os.path.join(HERE, "out")  # test hook only


def build_line(prob):
    """One ms-swift jsonl row for a problem (prompt-identical to eval)."""
    return {"messages": [{"role": "user", "content": make_prompt(prob)}]}


def write_datasets(out_dir=None):
    """Write train + val jsonl (12 lines each; train == val == the benchmark
    problem set, by design — see module docstring). Returns {train, val} paths."""
    out_dir = out_dir or HERE
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for split in ("train", "val"):
        path = os.path.join(out_dir, f"asi12_sapo_{split}.jsonl")
        with open(path, "w") as f:
            for prob in D.PROBLEMS:
                f.write(json.dumps(build_line(prob), ensure_ascii=False) + "\n")
        paths[split] = path
    return paths


if __name__ == "__main__":
    out = write_datasets()
    for split, path in out.items():
        with open(path) as f:
            n = sum(1 for l in f if l.strip())
        print(f"{split}: {path} ({n} lines)")
