"""ms-swift ORM reward for the frozen IBM Qiskit HumanEval 139 benchmark.

Registers a custom outcome reward model under the name ``qhe139`` so
``--reward_funcs qhe139`` resolves on this ms-swift build (same mechanism as
reward_qiskit_orm.py, which did it for the frozen IBM-12).

Call convention (swift rl_core):
    reward_func(completions, **reward_kwargs)
where ``completions[i]`` is the generated assistant text for sample i and
``reward_kwargs['messages'][i][-1]['content']`` is the prompt. The training
prompt is exactly ``qhe139_runner.build_user_prompt(row, style)`` (frozen
in this repo), so we can map prompt -> task row -> run_candidate.

Reward shape (mirrors the frozen qhe139 eval; fail-closed, monotone):
    0.0    no extractable code
    0.1    code present but not runnable (import/exec error, timeout, no entry)
    1.0    full pass (candidate passes the task's frozen check())
(There is no per-case granularity: each qhe139 task's `test` is a single
check() body, so runnable-but-wrong == 0.1, full pass == 1.0.)

SYS_PROMPT + build_user_prompt must EXACTLY match the eval script so the
graded distribution == eval distribution (see STATE_L0.md on reward/eval
parity).
"""
import os
import sys

try:
    from swift.rewards.orm import ORM  # noqa: E402  (swift on the box)
except ImportError:
    ORM = object  # standalone / local self-test fallback

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

_R_NO_CODE = 0.0
_R_NOT_RUNNABLE = 0.1
_R_PASS = 1.0


def _index():
    """style -> {prompt: row} using the frozen prompt builder."""
    from grader import qhe139_runner as R
    idx = {}
    for style in R.STYLE_FILES:
        for row in R.load_rows(style):
            idx.setdefault(style, {})[R.build_user_prompt(row, style)] = row
    return idx


class Qhe139GraderORM(ORM):
    def __init__(self, args=None, **kwargs):
        if ORM is not object:
            super().__init__(args, **kwargs)
        self._idx = None
        self._diag_done = False

    def _index(self):
        if self._idx is None:
            self._idx = _index()
        return self._idx

    def _match(self, prompt):
        """Find the row (and style) whose frozen prompt equals `prompt`."""
        for style, m in self._index().items():
            row = m.get(prompt)
            if row is not None:
                return row, style
        return None, None

    def __call__(self, completions, **kwargs):
        from grader import qhe139_runner as R

        messages = kwargs.get("messages") or []
        rewards = []
        matched = 0
        for i, text in enumerate(completions):
            prompt = None
            if i < len(messages):
                for msg in reversed(messages[i] or []):
                    if msg.get("role") == "user":
                        prompt = msg["content"]
                        break
            if prompt is None:
                rewards.append(_R_NO_CODE)
                continue
            row, style = self._match(prompt)
            if row is None:
                rewards.append(_R_NO_CODE)
                continue
            matched += 1
            code = R.extract_code(text, row, style)
            if not code.strip():
                rewards.append(_R_NO_CODE)
                continue
            try:
                res = R.run_candidate(code, row, style)
            except Exception:
                rewards.append(_R_NOT_RUNNABLE)
                continue
            rewards.append(_R_PASS if res.get("passed") else _R_NOT_RUNNABLE)
        if not self._diag_done:
            from collections import Counter
            hist = Counter(rewards)
            print(f"[Qhe139GraderORM] first call: n={len(rewards)} "
                  f"matched={matched}/{len(completions)} hist={dict(hist)}",
                  flush=True)
            if matched < len(completions):
                for p_ in (kwargs.get("messages") or [{}]):
                    pass
            self._diag_done = True
        return rewards


def register(orms_dict, name="qhe139"):
    if name not in orms_dict:
        orms_dict[name] = Qhe139GraderORM
    return orms_dict


if __name__ == "__main__":
    # Local self-test (no swift machinery): grade known good/bad candidates.
    from grader import qhe139_runner as R
    rows = R.load_rows("hard_instruction")
    row = rows[0]
    prompt = R.build_user_prompt(row, "hard_instruction")
    good = "```python\n" + row["canonical_solution"] + "\n```"
    bad = "```python\ndef create_quantum_circuit(n_qubits):\n    return None\n```"
    empty = ""
    orm = Qhe139GraderORM()
    conv_good = [{"role": "user", "content": prompt},
                 {"role": "assistant", "content": good}]
    conv_bad = [{"role": "user", "content": prompt},
                {"role": "assistant", "content": bad}]
    conv_empty = [{"role": "user", "content": prompt},
                  {"role": "assistant", "content": empty}]
    r_g = orm([good], messages=[conv_good])[0]
    r_b = orm([bad], messages=[conv_bad])[0]
    r_e = orm([empty], messages=[conv_empty])[0]
    print(f"good: {r_g}  bad: {r_b}  empty: {r_e}")
    assert r_g == _R_PASS, f"canonical expected 1.0, got {r_g}"
    assert r_b == _R_NOT_RUNNABLE, f"none-return expected 0.1, got {r_b}"
    assert r_e == _R_NO_CODE, f"empty expected 0.0, got {r_e}"
    print("QHE139_ORM_SELFTEST_OK")
