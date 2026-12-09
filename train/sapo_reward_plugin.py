"""ms-swift 4.5.x/4.6.x reward plugin: the IBM-quantum benchmark grader (name: ibm_quantum).

Wire-up (verified from both the 4.5.2 and 4.6.1 wheel sources under /tmp/msswift*/
when unpacked; identical contract across both):
- swift.rlhf_trainers.grpo_trainer._prepare_rewards resolves every
  --reward_funcs string through the orms registry (swift/rewards/orm.py);
  a bare string missing from orms raises ValueError ("reward_function ... is not
  implemented in swift.rewards"). So the grader must be REGISTERED into orms at
  plugin import time.
- external_plugins are imported in the base-args __post_init__ (_import_external_plugins,
  base_args.py), BEFORE any reward resolution, in both versions.
- swift.rl_core.grpo_algorithm.compute_rewards_per_func invokes
      reward_func(completions, **reward_kwargs)
  completions FIRST positional; the per-sample prompt comes from the batched
  'messages' column (rows_to_batched(to_reward_row(sample))), i.e.
  prompt_i = kwargs['messages'][i][-1]['content'].
- Class-based ORMs are instantiated with args=args and called back per batch;
  the ORM base class example is exactly `def __call__(self, completions, **kwargs)`.

Launch:
  --external_plugins <this file> --reward_funcs ibm_quantum --reward_weights 1.0
  (import_external_file inserts the plugin dir into sys.path and the worker
  init replays the import, so grade_completion's imports must resolve from the
  shipped repo subtree / PYTHONPATH on the box.)
"""
import os
import sys

# Resolve siblings regardless of how the plugin is loaded (import_external_file
# inserts only the plugin's own dir; the repo root carries problems/ grader/
# rollout/ so grade_completion's imports need it on sys.path too).
_PY_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (_PY_DIR, os.path.dirname(_PY_DIR)):  # train/ then repo root
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sapo_reward  # noqa: E402  (reuses grade_completion, the verified grader path)

try:
    from swift.rewards import orms  # noqa: F401
    from swift.rewards.orm import ORM

    _SWIFT_AVAILABLE = True
except Exception:  # local dev box without ms-swift installed (macOS)
    _SWIFT_AVAILABLE = False

    class ORM:  # identical contract; tests exercise the call shape, not swift
        def __init__(self, args=None, **kwargs):
            self.args = args

        def __call__(self, **kwargs):
            raise NotImplementedError


class IBMQuantumGrader(ORM):
    """Grades completions with the benchmark grader; 1.0 iff the extracted
    code passes the problem's test. Signature matches v4.6.x: completions first,
    per-sample prompts in the batched 'messages' kwarg column."""

    def __init__(self, args=None, **kwargs):
        super().__init__(args, **kwargs)

    def __call__(self, completions, messages=None, **kwargs):
        if messages is None:
            messages = [None] * len(completions)
        scores = []
        for comp, msgs in zip(completions, messages):
            prompt = None
            if isinstance(msgs, (list, tuple)) and msgs:
                last = msgs[-1]
                if isinstance(last, dict):
                    prompt = last.get("content")
            if not isinstance(prompt, str):
                scores.append(0.0)  # no prompt to match: no reward
            else:
                scores.append(sapo_reward.grade_completion(prompt, comp))
        return scores


REGISTERED_NAME = "ibm_quantum"

if _SWIFT_AVAILABLE:
    orms[REGISTERED_NAME] = IBMQuantumGrader  # resolved by --reward_funcs
else:
    # local-dev registry mirror so the tests assert on the same contract
    orms = {REGISTERED_NAME: IBMQuantumGrader}
