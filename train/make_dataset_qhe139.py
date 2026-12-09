"""Generate ms-swift SAPO GRPO / SFT jsonl datasets for the frozen IBM Qiskit
HumanEval 139 benchmark (problems/qhe139/).

Each training line uses the EXACT same prompt the eval sends to the model
(qhe139_runner.build_user_prompt(row, style), including the system prompt),
so the policy trains under the evaluation distribution. One ms-swift
conversation per task per style:

    {"messages": [{"role": "system", "content": SYS_PROMPT},
                  {"role": "user", "content": build_user_prompt(row, style)}]}

The canonical solution is intentionally excluded; it is only used by the
grading reward at rollout (for SFT warm-start datasets we ALSO provide a
normal form that includes canonical/self targets, used by self-aligned SFT).

Design note (extends STATE_L0.md phase-③ decision): train == val == the 139
frozen tasks. Acceptance is the frozen 139-set passing 100%, so the policy is
trained on the full set it will be evaluated on; the reward signal comes from
the frozen grader at rollout.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from grader import qhe139_runner as R  # noqa: E402


def build_line(row, style):
    return {
        "messages": [
            {"role": "system", "content": R.SYS_PROMPT},
            {"role": "user", "content": R.build_user_prompt(row, style)},
        ],
        "task_id": row["task_id"],
        "entry_point": row["entry_point"],
        "difficulty": row["difficulty_scale"],
        "style": style,
    }


def write_datasets(out_dir, styles=("hard_instruction", "qhe_completion")):
    out_dir = out_dir or HERE
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for style in styles:
        rows = R.load_rows(style)
        for split in ("train", "val"):
            path = os.path.join(out_dir, f"qhe139_sapo_{style}_{split}.jsonl")
            with open(path, "w") as f:
                for row in rows:
                    f.write(json.dumps(build_line(row, style),
                                       ensure_ascii=False) + "\n")
            paths[f"{style}_{split}"] = path
    return paths


if __name__ == "__main__":
    out = write_datasets(os.path.join(HERE, "out"))
    for split, path in out.items():
        with open(path) as f:
            n = sum(1 for l in f if l.strip())
        print(f"{split}: {path} ({n} lines)")
