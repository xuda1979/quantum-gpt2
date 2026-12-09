"""Benchmark registry: what to evaluate, and how to grade it.

A ``Benchmark`` owns the parts of the protocol that are specific to a task set:
the rows/tasks, the chat messages handed to the model, how model text is
extracted into a gradeable artifact, and how a candidate is graded. It MUST
delegate grading to the frozen grader modules so verdicts are byte-identical to
the previous one-off scripts.

Two benchmarks are registered:

  qhe139    IBM Qiskit HumanEval 139 (problems/qhe139), dual prompt style
            (``qhe_completion`` / ``hard_instruction``), optional all/train/heldout
            split from ``results/qhe139_split_freeze.json``.
  ibm12     The original 12-problem dev set (problems/dataset.py).
"""
import json
import os
from dataclasses import dataclass, field

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLIT_FREEZE = os.path.join(REPO, "results", "qhe139_split_freeze.json")


@dataclass
class Task:
    """Uniform view over a benchmark row."""
    task_id: str
    entry_point: str
    difficulty: str
    raw: dict = field(repr=False, default_factory=dict)


class Benchmark:
    name = "benchmark"

    def rows(self, **selectors) -> list:
        raise NotImplementedError

    def messages(self, task: Task) -> list:
        """Chat messages for the model (system/user roles)."""
        raise NotImplementedError

    def extract_code(self, text: str, task: Task) -> str:
        raise NotImplementedError

    def grade(self, code: str, task: Task, *, timeout: float | None = None,
              workdir: str | None = None) -> dict:
        """Return dict(passed, reason, stderr_tail, dt_exec_s, ...)."""
        raise NotImplementedError

    def stub_code(self, task: Task, kind: str) -> str:
        """Reference (must pass) or template (must fail) code for offline stub."""
        raise NotImplementedError

    def result_meta(self) -> dict:
        """Extra fields to stamp into the result envelope."""
        return {}


class Qhe139Benchmark(Benchmark):
    """IBM Qiskit HumanEval 139 — delegates to grader.qhe139_runner."""

    name = "qhe139"

    def __init__(self, style: str = "hard_instruction", split: str = "all"):
        from grader import qhe139_runner as R
        if style not in R.STYLE_FILES:
            raise ValueError(f"unknown style {style!r}; choose {list(R.STYLE_FILES)}")
        if split not in ("all", "train", "heldout"):
            raise ValueError(f"unknown split {split!r}")
        self.style = style
        self.split = split
        self._R = R

    def rows(self, *, task_start=0, task_count=0, ids=None) -> list:
        R = self._R
        raw = R.load_rows(self.style)
        if self.split != "all":
            keep = _split_ids(self.split)
            raw = [r for r in raw if r["task_id"] in keep]
            raw.sort(key=lambda r: r["task_id"])
        if ids:
            want = set(ids)
            raw = [r for r in raw if r["task_id"] in want]
        n = len(raw)
        start = max(0, task_start)
        count = n if not task_count else min(task_count, n - start)
        raw = raw[start:start + count]
        return [Task(r["task_id"], r["entry_point"],
                     r.get("difficulty_scale", ""), r) for r in raw]

    def messages(self, task: Task) -> list:
        return [{"role": "system", "content": self._R.SYS_PROMPT},
                {"role": "user", "content": self._R.build_user_prompt(task.raw, self.style)}]

    def extract_code(self, text: str, task: Task) -> str:
        return self._R.extract_code(text, task.raw, self.style)

    def grade(self, code, task, *, timeout=None, workdir=None):
        res = self._R.run_candidate(code, task.raw, self.style,
                                    timeout_s=timeout, workdir=workdir)
        return {"passed": bool(res["passed"]),
                "reason": "pass" if res["passed"] else (res.get("stderr_tail") or "fail"),
                "stderr_tail": res.get("stderr_tail", ""),
                "dt_exec_s": res.get("dt_s")}

    def stub_code(self, task: Task, kind: str) -> str:
        row = task.raw
        if kind == "reference":
            if self.style == "qhe_completion":
                # canonical_solution is a *body fragment* (indented statements,
                # sometimes with a leading newline) meant to be appended after
                # the prompt prefix. A real model emits the COMPLETE function
                # (prefix + body). Join with exactly one newline so a fragment
                # that lacks a leading "\n" (e.g. /150) is not glued onto the
                # docstring line — this mirrors the frozen grader's own
                # dry_run, which assembles `prompt + "\n" + canonical_solution`.
                return (row["prompt"].rstrip("\n") + "\n"
                        + row["canonical_solution"].lstrip("\n"))
            return row["canonical_solution"]
        # Negative control: a stub that cannot pass. qhe139 rows carry no
        # starter template, so synthesize a stub that defines the entry point
        # returning None — the frozen check() asserts will reject it.
        return f"def {row['entry_point']}(*args, **kwargs):\n    return None\n"

    def result_meta(self):
        return {"style": self.style, "split": self.split}


class Ibm12Benchmark(Benchmark):
    """The original 12-problem dev set — delegates to grader.runner."""

    name = "ibm12"

    def rows(self, *, task_start=0, task_count=0, ids=None) -> list:
        import problems.dataset as D
        probs = D.PROBLEMS
        if ids:
            want = set(ids)
            probs = [p for p in probs if p["id"] in want]
        n = len(probs)
        start = max(0, task_start)
        count = n if not task_count else min(task_count, n - start)
        probs = probs[start:start + count]
        return [Task(p["id"], "build", p.get("mode", ""), p) for p in probs]

    def messages(self, task: Task) -> list:
        from rollout.grade_rollout import make_prompt
        return [{"role": "user", "content": make_prompt(task.raw)}]

    def extract_code(self, text: str, task: Task) -> str:
        from rollout.grade_rollout import extract_code
        return extract_code(text)

    def grade(self, code, task, *, timeout=30, workdir=None):
        from grader.runner import run_candidate
        res = run_candidate(code, task.raw, timeout=timeout)
        return {"passed": bool(res["passed"]),
                "reason": res.get("reason", ""),
                "stderr_tail": res.get("detail", "")[-400:],
                "dt_exec_s": None}

    def stub_code(self, task: Task, kind: str) -> str:
        row = task.raw
        return row["reference"] if kind == "reference" else row["template"]


_BENCHMARKS = {"qhe139": Qhe139Benchmark, "ibm12": Ibm12Benchmark}


def _split_ids(which: str) -> set:
    d = json.load(open(SPLIT_FREEZE))
    return set(d["train_ids"] if which == "train" else d["heldout_ids"])


def list_benchmarks() -> list:
    return sorted(_BENCHMARKS)


def get_benchmark(name: str, **kwargs) -> Benchmark:
    try:
        cls = _BENCHMARKS[name]
    except KeyError:
        raise ValueError(f"unknown benchmark {name!r}; choose {list_benchmarks()}")
    return cls(**kwargs)
