"""Partial-credit grading for qhe139 — dense reward signal for SAPO.

Problem it solves: the frozen qhe139 test for most tasks is a `check()` body
with several `assert`s. The fail-closed grader collapses every runnable-but-
wrong candidate to a single 0.1, so GRPO groups get zero variance (all 0.1)
and advantage ~0 (observed: only 3/54 steps had reward variance with
num_generations=2). 109/139 hard tests have >=2 asserts and 43 have loops, so
there IS a real per-assert signal to extract.

This module instruments a task's `test` source with a counter: each `assert`
becomes a counted check (truthy -> pass, falsy/exception -> fail), and the
program prints `__PC_MARK__ p f` at the end. It reuses the frozen grader's
program-assembly (prompt prefix for qhe_completion) and subprocess/timeout
protocol, so full-pass (1.0) is still exactly the frozen criterion.

Reward shape (monotone, fail-closed):
    0.0   no extractable code
    0.1   not runnable (import/syntax/name error before any check)
    0.2..1.0  runnable: 0.2 + 0.8 * p/(p+f)   (p+f>0)
    1.0   full frozen pass (returncode 0 and PASS_OK) — overrides partial
"""
import ast
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from grader import qhe139_runner as R  # noqa: E402

MARK = "__PC_MARK__"

_PRELUDE = """__PC_P = 0
__PC_F = 0
def __pc_test(v):
    global __PC_P, __PC_F
    if v:
        __PC_P += 1
    else:
        __PC_F += 1
def __pc_fail():
    global __PC_F
    __PC_F += 1
"""


class _AssertTransformer(ast.NodeTransformer):
    """Replace `assert EXPR[, msg]` with a counted try/except check."""

    def visit_Assert(self, node):
        test_expr = node.test
        instr = ast.Expr(value=ast.Call(
            func=ast.Name(id="__pc_test", ctx=ast.Load()),
            args=[test_expr], keywords=[]))
        handler = ast.ExceptHandler(
            type=ast.Name(id="Exception", ctx=ast.Load()), name=None,
            body=[ast.Expr(value=ast.Call(
                func=ast.Name(id="__pc_fail", ctx=ast.Load()),
                args=[], keywords=[]))])
        try_node = ast.Try(body=[instr], handlers=[handler],
                           orelse=[], finalbody=[])
        return ast.copy_location(try_node, node)


def instrument_test(test_src):
    """Return (instrumented_source) with asserts replaced by counted checks.

    Falls back to the original source unchanged if it can't be parsed (the
    caller then gets marks=0 and only the frozen pass signal).
    """
    try:
        tree = ast.parse(test_src)
    except SyntaxError:
        return test_src
    tree = _AssertTransformer().visit(tree)
    ast.fix_missing_locations(tree)
    try:
        body = ast.unparse(tree)
    except Exception:  # noqa: BLE001
        return test_src
    return body


def build_partial_program(code, row, style):
    entry = row["entry_point"]
    inst_test = instrument_test(row["test"])
    epilogue = f"\nprint('{MARK}', __PC_P, __PC_F)\n"
    head = _PRELUDE
    if style == "qhe_completion":
        program = (
            head
            + row["prompt"] + "\n" + code + "\n\n"
            + inst_test + f"\ncheck({entry})\nprint('PASS_OK')" + epilogue
        )
    else:
        program = (head + code + "\n\n" + inst_test
                   + "\nprint('PASS_OK')" + epilogue)
    return program


def _parse_mark(stdout):
    m = re.findall(rf"{MARK}\s+(\d+)\s+(\d+)", stdout or "")
    if not m:
        return None
    p, f = m[-1]
    return int(p), int(f)


_NOT_RUNNABLE = re.compile(
    r"ModuleNotFoundError|ImportError|SyntaxError|IndentationError|"
    r"NameError: name .* is not defined|^exec error",
    re.MULTILINE)


def run_partial(code, row, style, timeout_s=None, workdir=None):
    """Return dict(passed, reward, p, f, runnable, returncode, stderr_tail)."""
    t0 = time.time()
    ts = timeout_s or R.PER_TASK_TIMEOUT_S
    program = build_partial_program(code, row, style)
    wd = workdir or R.tempdir_for()
    safe = re.sub(r"[^A-Za-z0-9_]", "_", row["task_id"])
    prog = os.path.join(wd, f"pctrl_{safe}.py")
    Path(prog).write_text(program)
    grade_py = os.environ.get("QHE139_GRADE_PYTHON") or sys.executable
    child_env = None
    if os.environ.get("QHE139_GRADE_PYTHON"):
        child_env = dict(os.environ)
        pp = os.environ.get("QHE139_GRADE_PYTHONPATH")
        if pp is not None:
            child_env["PYTHONPATH"] = pp
        else:
            child_env.pop("PYTHONPATH", None)
    try:
        r = subprocess.run([grade_py, prog], capture_output=True, text=True,
                           timeout=ts, cwd=wd, env=child_env)
        returncode = r.returncode
        stdout, stderr = r.stdout or "", r.stderr or ""
    except subprocess.TimeoutExpired:
        return {"passed": False, "reward": 0.1, "p": 0, "f": 0,
                "runnable": False, "returncode": None,
                "stderr_tail": "EXEC_TIMEOUT", "dt_s": round(time.time() - t0, 2)}

    marks = _parse_mark(stdout)
    # Instrumented asserts never raise, so "PASS_OK printed" is NOT sufficient:
    # full frozen pass == clean exit AND every executed check passed (f==0, p>0).
    full_pass = (returncode == 0) and bool(marks) and marks[1] == 0 and marks[0] > 0
    if full_pass:
        reward, passed, p, f = 1.0, True, marks[0], marks[1]
    elif marks and (marks[0] + marks[1]) > 0:
        p, f = marks
        reward, passed = round(0.2 + 0.8 * p / (p + f), 4), False
    else:
        not_runnable = bool(_NOT_RUNNABLE.search(stderr))
        reward = 0.1 if not_runnable else 0.2
        passed, p, f = False, 0, 0
    return {
        "passed": passed, "reward": reward, "p": p, "f": f,
        "runnable": not (reward <= 0.1),
        "returncode": returncode, "stdout_tail": stdout[-200:],
        "stderr_tail": stderr[-400:], "dt_s": round(time.time() - t0, 2),
    }


if __name__ == "__main__":
    # Self-test: canonical -> 1.0; a patched partial should be between; None
    # returning -> <1.0 with p+f==0.
    rows = R.load_rows("hard_instruction")
    wd = R.tempdir_for()
    n_full = n_partial = n_low = 0
    for row in rows[:8]:
        canon = row["canonical_solution"]
        r = run_partial(canon, row, "hard_instruction", workdir=wd)
        assert r["passed"] and r["reward"] == 1.0, (row["task_id"], r)
        n_full += 1
        # degrade: append a deliberately wrong assert to the *code* won't help;
        # instead mutate canonical to return None to get a low reward.
        bad = "def %s(*a, **k):\n    return None\n" % row["entry_point"]
        rb = run_partial(bad, row, "hard_instruction", workdir=wd)
        assert rb["reward"] < 1.0, (row["task_id"], rb)
        n_low += 1
    print(f"PARTIAL_SELFTEST_OK full={n_full} low={n_low}")
