"""Partial-credit ms-swift ORM for qhe139 — dense GRPO signal.

Same call convention and prompt->row matching as reward_qhe139_orm.py, but the
per-candidate reward comes from tools/partial_grade.run_partial: 0.0 no code,
0.1 not runnable, 0.2..1.0 by fraction of asserts passed, exactly 1.0 on full
frozen pass. This gives GRPO groups real intra-group variance (the 3-level
0/0.1/1.0 reward left 51/54 steps with zero std).

Registers under name "qhe139p".
"""
import os
import sys

try:
    from swift.rewards.orm import ORM  # noqa: E402
except ImportError:
    ORM = object

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (REPO, os.path.join(REPO, "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from grader import qhe139_runner as R  # noqa: E402


def _index():
    idx = {}
    for style in R.STYLE_FILES:
        for row in R.load_rows(style):
            idx.setdefault(style, {})[R.build_user_prompt(row, style)] = row
    return idx


class Qhe139PartialORM(ORM):
    def __init__(self, args=None, **kwargs):
        if ORM is not object:
            super().__init__(args, **kwargs)
        self._idx = None
        self._diag = False

    def _index(self):
        if self._idx is None:
            self._idx = _index()
        return self._idx

    def _match(self, prompt):
        for style, m in self._index().items():
            row = m.get(prompt)
            if row is not None:
                return row, style
        return None, None

    def __call__(self, completions, **kwargs):
        import partial_grade as PG

        messages = kwargs.get("messages") or []
        rewards = []
        for i, text in enumerate(completions):
            prompt = None
            if i < len(messages):
                for msg in reversed(messages[i] or []):
                    if msg.get("role") == "user":
                        prompt = msg["content"]
                        break
            if prompt is None:
                rewards.append(0.0)
                continue
            row, style = self._match(prompt)
            if row is None:
                rewards.append(0.0)
                continue
            code = R.extract_code(text, row, style)
            if not code.strip():
                rewards.append(0.0)
                continue
            try:
                res = PG.run_partial(code, row, style)
                rewards.append(float(res["reward"]))
            except Exception:
                rewards.append(0.1)
        if not self._diag:
            from collections import Counter
            hist = Counter(round(r, 2) for r in rewards)
            print(f"[Qhe139PartialORM] first call: n={len(rewards)} "
                  f"hist={dict(sorted(hist.items()))}", flush=True)
            self._diag = True
        return rewards


def register(orms_dict, name="qhe139p"):
    if name not in orms_dict:
        orms_dict[name] = Qhe139PartialORM
    return orms_dict
