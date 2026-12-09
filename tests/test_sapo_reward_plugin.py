"""Regression tests for the ms-swift 4.6.x reward plugin (name: ibm_quantum).

v4.6.x mechanics (verified from ms-swift 4.6.1 wheel source):
- swift.rlhf_trainers.grpo_trainer._prepare_rewards resolves every
  --reward_funcs string through the orms registry; a bare string that is not
  in orms raises ValueError ("reward_function ... is not implemented").
- swift.rl_core.grpo_algorithm.compute_rewards_per_func calls
      output = reward_func(completions, **reward_kwargs)
  i.e. completions is the FIRST positional arg, and the per-sample prompt sits
  in the batched 'messages' kwarg column
  (RowPreprocessor.rows_to_batched(to_reward_row(sample))), so
  prompt_i = kwargs['messages'][i][-1]['content'].
The plugin therefore must be callable as IBMQuantumGrader()(completions,
messages=[...]) and must reuse the grader-backed grade_completion.
"""
import os
import sys

import problems.dataset as D
from rollout.grade_rollout import make_prompt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "train"))
import sapo_reward_plugin  # noqa: E402


def _pairs():
    """(prompt, reference|template) for the first 3 problems, alternating."""
    items = []
    for pid in D.ids()[:3]:
        items += [(make_prompt(D.get(pid)), D.get(pid)["reference"]),
                  (make_prompt(D.get(pid)), D.get(pid)["template"])]
    return items


def test_plugin_registers_under_reward_name():
    # --reward_funcs <name> resolves iff orms[name] exists after plugin import
    assert sapo_reward_plugin.REGISTERED_NAME in sapo_reward_plugin.orms
    assert (sapo_reward_plugin.orms[sapo_reward_plugin.REGISTERED_NAME]
            is sapo_reward_plugin.IBMQuantumGrader)


def test_v461_call_shape_scores_reference_1_and_template_0():
    # completions positional, prompts from the batched messages kwarg column
    pairs = _pairs()
    completions = [c for _, c in pairs]
    messages = [[{"role": "user", "content": p}] for p, _ in pairs]
    grader = sapo_reward_plugin.IBMQuantumGrader()
    scores = grader(completions, messages=messages)
    assert len(scores) == len(pairs)
    assert all(isinstance(s, float) and 0.0 <= s <= 1.0 for s in scores)
    assert scores[0::2] == [1.0, 1.0, 1.0]  # references pass the grader
    assert scores[1::2] == [0.0, 0.0, 0.0]  # templates fail it


def test_v461_call_shape_fenced_completion_scores_1():
    # eval-parity: a fenced block must grade like the eval grades it
    pid = "bell"
    completion = ("Here is the implementation:\n```python\n"
                  + D.get(pid)["reference"] + "\n```\n")
    scores = sapo_reward_plugin.IBMQuantumGrader()(
        [completion],
        messages=[[{"role": "user", "content": make_prompt(D.get(pid))}]])
    assert scores == [1.0]


def test_v461_malformed_completion_scores_zero():
    pid = "bell"
    scores = sapo_reward_plugin.IBMQuantumGrader()(
        ["this is not python: def build( :"],
        messages=[[{"role": "user", "content": make_prompt(D.get(pid))}]])
    assert scores == [0.0]


def test_v461_unknown_prompt_scores_zero():
    scores = sapo_reward_plugin.IBMQuantumGrader()(
        ["print('hi')"],
        messages=[[{"role": "user", "content": "unrelated question"}]])
    assert scores == [0.0]
