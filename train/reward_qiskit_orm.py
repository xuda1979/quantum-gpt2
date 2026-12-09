"""ms-swift 4.5 ORM reward for the frozen IBM-12 Qiskit benchmark.

Registers a custom outcome reward model under the name ``qiskit`` in
``swift.rewards.orms`` so ``--reward_funcs qiskit`` resolves on this build
(ms-swift 4.5.0.dev0; the built-in dict lives in
``swift/rewards/orm.py:459`` and only knows toolbench/math/...).

Call convention (swift/rl_core/grpo_algorithm.py:63):
    reward_func(completions, **reward_kwargs)
where ``completions[i]`` is the generated assistant text for sample i and
``reward_kwargs['messages'][i][-1]['content']`` is the prompt (which is
exactly ``rollout.grade_rollout.make_prompt(prob)``). Dataset `extra`
columns are also flattened into reward_kwargs.

The reward is the frozen grader verdict under the eval distribution:
    extract_code(completion) -> run_candidate(code, prob) -> passed?
    1.0 if passed else 0.0
This mirrors grade_rollout exactly (see STATE_L0.md "SAPO custom reward
must extract_code before grading to match the eval").

PARTIAL REWARD (phase⑤b, STATE_L0 动作①-sanctioned 渐近奖励):
the frozen eval verdict is binary, so a 0/1 reward has no resolution and the
policy drifts toward non-runnable styles (phase⑤ regression: model wrote
`from qiskit.extensions import RYGate`, removed in qiskit 2.x -> import error,
while base wrote the runnable `qiskit.circuit.library`). The eval/grader is
FROZEN; this only changes the training signal, preserving the eval ordering:

    reward =
        0.0    no extractable code (prose answer, nothing to grade)
        0.1    code runs fail (import/exec error, no callable build, timeout)
        1.0    full pass  (res["passed"]) -- identical to the frozen eval
        else   0.3 + 0.7 * (passed_cases / total_cases)   (runnable near-miss)

Monotone: anything the eval grades FAIL is strictly < 1.0, and runnable
near-misses grade higher than non-runnable code, so SAPO's group-mean
advantage pushes toward runnable and toward passing more cases.
"""
import os
import sys

from swift.rewards.orm import ORM  # noqa: E402  (swift import after PYTHONPATH)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

# Partial-reward weights (see module docstring).
_R_NO_CODE = 0.0
_R_NOT_RUNNABLE = 0.1
_R_PASS = 1.0
_R_CASE_BASE = 0.3   # runnable but 0 cases pass -> 0.3
_R_CASE_SCALE = 0.7  # +0.7 * fraction -> full runnable pass is 1.0



class QiskitGraderORM(ORM):
    """Grade each completion with the frozen grader (run_candidate)."""

    def __init__(self, args=None, **kwargs):
        super().__init__(args, **kwargs)
        self._id_by_prompt = None
        self._diag_done = False

    def _prompt_index(self):
        if self._id_by_prompt is None:
            import problems.dataset as D
            from rollout.grade_rollout import make_prompt
            self._id_by_prompt = {make_prompt(p): p["id"] for p in D.PROBLEMS}
        return self._id_by_prompt

    def __call__(self, completions, **kwargs):
        from grader.runner import run_candidate
        from problems.dataset import get as prob_get
        from rollout.grade_rollout import extract_code

        idx = self._prompt_index()
        messages = kwargs.get("messages") or []
        rewards = []
        prompts = []
        for i, text in enumerate(completions):
            # NOTE: `messages[i]` is the FULL conversation [user, assistant]
            # (to_reward_row flattens self.messages), and `completions[i]` is
            # messages[i][-1] (the assistant text). So the prompt is the FIRST
            # user message, not the last one. Take the LAST user message to be
            # robust to system turns being inserted by the template.
            prompt = None
            if i < len(messages):
                for msg in reversed(messages[i] or []):
                    if msg.get("role") == "user":
                        prompt = msg["content"]
                        break
            prompts.append(prompt)
            prob_id = idx.get(prompt) if prompt else None
            if prob_id is None:
                # Unknown prompt: fail closed (0) rather than mis-grade.
                rewards.append(_R_NO_CODE)
                continue
            code = extract_code(text)
            if not code:
                rewards.append(_R_NO_CODE)
                continue
            try:
                res = run_candidate(code, prob_get(prob_id), timeout=30)
            except Exception:
                rewards.append(_R_NOT_RUNNABLE)
                continue
            if res.get("passed"):
                rewards.append(_R_PASS)
                continue
            # Runnable but not fully passing: partial credit by reason.
            reason = res.get("reason", "")
            per_case = res.get("per_case") or []
            if reason in ("import/exec error", "no callable build()",
                          "timeout", "no output", "unparseable grader output"):
                rewards.append(_R_NOT_RUNNABLE)
                continue
            # runnable near-miss: 0.3 + 0.7 * (passed/total) cases
            if reason == "case mismatch" and per_case:
                n_ok = sum(1 for c in per_case if c.get("passed"))
                rewards.append(_R_CASE_BASE
                               + _R_CASE_SCALE * (n_ok / len(per_case)))
                continue
            rewards.append(_R_NOT_RUNNABLE)
        # First-call diagnostic: how many prompts matched + reward histogram.
        # Without this, a silent 0/batch is indistinguishable from a real
        # all-zero grade. Prints ONCE per training process.
        if not self._diag_done:
            n_prompt = sum(1 for p in prompts if p is not None)
            n_match = sum(1 for p in prompts
                          if (p is not None and p in self._prompt_index()))
            from collections import Counter
            hist = Counter(rewards)
            print(f"[QiskitGraderORM] first call: n={len(rewards)} "
                  f"prompts={n_prompt} matched={n_match} "
                  f"hist={dict(hist)}", flush=True)
            if n_match < n_prompt:
                for p in prompts:
                    if p is not None and p not in self._prompt_index():
                        print(f"[QiskitGraderORM] UNMATCHED prompt head: "
                              f"{p[:120]!r}", flush=True)
                        break
            self._diag_done = True
        return rewards


def register(orms_dict, name="qiskit"):
    """Idempotent registration into a swift.rewards.orms mapping."""
    if name not in orms_dict:
        orms_dict[name] = QiskitGraderORM
    return orms_dict


if __name__ == "__main__":
    # Self-test: mimic the GRPO reward call shape.
    #   kwargs['messages'][i] = FULL conversation [user, assistant]
    #   completions[i]       = messages[i][-1] = assistant text
    import problems.dataset as D
    from rollout.grade_rollout import make_prompt
    p = D.PROBLEMS[0]
    prompt = make_prompt(p)
    good = ("```python\nfrom qiskit import QuantumCircuit\n\n"
            "def build():\n    qc = QuantumCircuit(2)\n    qc.h(0)\n"
            "    qc.cx(0, 1)\n    return qc\n```")
    # Prose answer without a fence: extract_code falls back to the prose
    # itself -> graded as import/exec error -> 0.1 floor. Same as eval.
    bad = "I don't know."
    empty = "   \n\n  "
    # Non-runnable code: deprecated import path (phase⑤ regression shape).
    not_runnable = ("```python\nfrom qiskit import QuantumCircuit\n"
                    "from qiskit.extensions import RYGate\n\n"
                    "def build(a, b):\n    qc = QuantumCircuit(2)\n"
                    "    return qc\n```")
    orm = QiskitGraderORM()
    idx = orm._prompt_index()
    assert len(idx) == len(D.PROBLEMS), "prompt index incomplete"
    # GRPO-style call: messages = full conv, completions = assistant text
    conv_good = [{"role": "user", "content": prompt},
                 {"role": "assistant", "content": good}]
    conv_bad = [{"role": "user", "content": prompt},
                {"role": "assistant", "content": bad}]
    conv_nr = [{"role": "user", "content": prompt},
               {"role": "assistant", "content": not_runnable}]
    # also with an injected system turn (robustness: last-user scan)
    conv_sys = [{"role": "system", "content": "You are a helper."},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": good}]
    r1 = orm([good], messages=[conv_good])[0]
    r2 = orm([bad], messages=[conv_bad])[0]
    conv_empty = [{"role": "user", "content": prompt},
                  {"role": "assistant", "content": empty}]
    r_empty = orm([empty], messages=[conv_empty])[0]
    r3 = orm([good], messages=[conv_sys])[0]
    r4 = orm([not_runnable], messages=[conv_nr])[0]
    print(f"good: {r1}  bad(prose): {r2}  empty: {r_empty}  "
          f"good+sys: {r3}  not-runnable: {r4}")
    assert r1 == _R_PASS, f"good expected 1.0, got {r1}"
    assert r2 == _R_NOT_RUNNABLE, f"prose expected 0.1, got {r2}"
    assert r_empty == _R_NO_CODE, f"empty expected 0.0, got {r_empty}"
    assert r3 == _R_PASS, f"good+sys expected 1.0, got {r3}"
    assert r4 == _R_NOT_RUNNABLE, f"not-runnable expected 0.1, got {r4}"
    # monotone ordering: runnable near-miss >= not-runnable floor
    assert _R_NOT_RUNNABLE < _R_PASS
    print("ORM_SELFTEST_OK (partial reward enabled)")
