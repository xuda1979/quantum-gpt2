"""ms-swift custom reward for the IBM-quantum-coding benchmark.

The reward IS the benchmark grader: a completion is scored by
grader.runner.run_candidate against the problem matched by the prompt.
Reference-grade code scores 1.0; anything failing the grader scores 0.0.

Adapter contract (ms-swift custom reward func):
    def custom(data, completions, **kwargs) -> list[float]
To look the problem up we map the data prompt to its id via a hash of the
complete prompt (exact string match, keep it cheap).
"""
import hashlib

import problems.dataset as D
from grader.runner import run_candidate
from rollout.grade_rollout import extract_code, make_prompt

# prompt sha256 -> problem id (all 12, built once at import)
_PROMPT_2_ID = {
    hashlib.sha256(make_prompt(p).encode("utf-8")).hexdigest(): p["id"]
    for p in D.PROBLEMS
}


def _id_for_prompt(prompt: str) -> str | None:
    return _PROMPT_2_ID.get(hashlib.sha256(prompt.encode("utf-8")).hexdigest())


def grade_completion(prompt: str, completion: str) -> float:
    """Grade one completion with the benchmark grader. 1.0 iff it passes.

    Matches the eval path: rollout.grade_rollout.py extracts the fenced code
    block from the raw completion before grader.runner.run_candidate grades it.
    """
    pid = _id_for_prompt(prompt)
    if pid is None:
        return 0.0  # prompt not in the 12-problem set: no reward
    prob = D.get(pid)
    code = extract_code(completion)
    if not code:
        return 0.0  # nothing runnable in the completion
    try:
        res = run_candidate(code, prob)
        return 1.0 if res["passed"] else 0.0
    except Exception:
        return 0.0


def custom(data, completions, **kwargs):
    """ms-swift adapter: one float per completion, in [0, 1]."""
    scores = []
    for sample, comp in zip(data, completions):
        prompt = sample["messages"][-1]["content"]
        scores.append(grade_completion(prompt, comp))
    return scores
