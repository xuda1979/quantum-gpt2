"""Regression tests for the SAPO benchmark-grading reward function.

The reward must be the benchmark grader itself: a completion is good iff the
grader says it passes. Reference implementations score 1.0, the starter
template (incomplete stub) scores 0.0, malformed output scores 0.0.
"""
import os
import sys

import problems.dataset as D
from rollout.grade_rollout import extract_code, make_prompt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "train"))
import sapo_reward  # noqa: E402


def _ref_code(pid):
    return D.get(pid)["reference"]


def _tpl_code(pid):
    return D.get(pid)["template"]


def test_reference_scores_full_marks_every_problem():
    # the grader contract: reference == 1.00 (this is what a trained adapter
    # must reproduce); grading the reference is the positive control
    for pid in D.ids():
        prompt = make_prompt(D.get(pid))
        score = sapo_reward.grade_completion(prompt, _ref_code(pid))
        assert score == 1.0, pid


def test_fenced_completion_matches_eval_parity():
    # the eval (rollout.grade_rollout.py) runs extract_code(completion) BEFORE
    # grading; a model that answers with prose + a fenced code block must get
    # the same reward the eval would give it (this is how LLM output arrives)
    for pid in D.ids():
        prompt = make_prompt(D.get(pid))
        completion = (
            "Here is the implementation:\n```python\n"
            + _ref_code(pid) + "\n```\n"
        )
        assert extract_code(completion) == _ref_code(pid).strip(), pid
        score = sapo_reward.grade_completion(prompt, completion)
        assert score == 1.0, pid


def test_template_stub_scores_zero():
    pid = "bell"  # representative stub; grader self-test proves all 12 are broken
    score = sapo_reward.grade_completion(
        make_prompt(D.get(pid)), _tpl_code(pid))
    assert score == 0.0


def test_malformed_completion_scores_zero():
    pid = "bell"
    score = sapo_reward.grade_completion(
        make_prompt(D.get(pid)), "this is not python: def build( :")
    assert score == 0.0


def test_custom_adapter_returns_scores_for_batch():
    # ms-swift calls reward_func(data, completions) and expects one float per
    # completion; membership must be decided by the prompt -> problem id
    pairs = []
    for pid in D.ids()[:3]:
        pairs += [(make_prompt(D.get(pid)), _ref_code(pid)),
                  (make_prompt(D.get(pid)), _tpl_code(pid))]
    data = [{"messages": [{"role": "user", "content": p}]} for p, _ in pairs]
    completions = [c for _, c in pairs]
    scores = sapo_reward.custom(data, completions)
    assert len(scores) == len(pairs)
    assert all(isinstance(s, float) and 0.0 <= s <= 1.0 for s in scores)
    # references must all pass, templates all fail, within the same batch
    assert scores[0::2] == [1.0, 1.0, 1.0]
    assert scores[1::2] == [0.0, 0.0, 0.0]
