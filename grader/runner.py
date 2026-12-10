"""Execute a candidate `build` implementation and grade it against a problem.

Sandboxing: candidates run in a subprocess with a wall-clock timeout. We do not
claim OS-level isolation (no container/network jail available in this repo); the
threat model is a well-behaved-but-wrong model, not an adversary.

Public API:
    run_candidate(source, problem) -> dict(passed, reason, per_case)
"""
import json
import os
import signal
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

_GRADE_SNIPPET = r'''
import json, sys, traceback
sys.path.insert(0, {repo!r})
from problems.dataset import get
import grader.qcheck as Q

prob = get({pid!r})
src_path = {src!r}
ns = {{}}
fail = None
try:
    code = open(src_path).read()
    exec(compile(code, "candidate.py", "exec"), ns)
except Exception:
    print(json.dumps({{"passed": False, "reason": "import/exec error",
                      "detail": traceback.format_exc(limit=3),
                      "per_case": []}}))
    sys.exit(0)

if "build" not in ns or not callable(ns["build"]):
    print(json.dumps({{"passed": False, "reason": "no callable build()",
                      "detail": "", "per_case": []}}))
    sys.exit(0)

ref_ns = {{}}
exec(compile(prob["reference"], "reference.py", "exec"), ref_ns)
ref = ref_ns["build"]
cmp = {{"statevector": Q.statevector_equiv,
        "unitary": Q.unitary_equiv,
        "dist": Q.bitstring_dist_equiv}}[prob["mode"]]

per_case = []
ok = True
for args in prob["cases"]:
    rec = {{"args": args}}
    try:
        cand = ns["build"](*args)
        gold = ref(*args)
        good = bool(cmp(cand, gold))
        rec["passed"] = good
        if not good:
            rec["detail"] = "mismatch (mode=%s)" % prob["mode"]
    except Exception:
        rec["passed"] = False
        rec["detail"] = traceback.format_exc(limit=2)
    per_case.append(rec)
    ok = ok and rec["passed"]

print(json.dumps({{"passed": ok,
                  "reason": "all cases pass" if ok else "case mismatch",
                  "detail": "", "per_case": per_case}}))
'''


# ASI4's grading venv — the same default train/harness_sapo.py pins. Used when
# neither QHE139_GRADE_PYTHON nor GRADE_PYTHON is set and the current
# interpreter lacks qiskit; without it a box whose default python lacks qiskit
# grades every candidate "no output" (the exact SELFTEST failure seen on ASI4,
# where /usr/local/python3.11.13 has no qiskit).
GRADE_PY_DEFAULT = "/root/work/qhe139_grade_venv/bin/python"

_qiskit_ok_cache: dict = {}


def _has_qiskit(py: str) -> bool:
    """True if ``py`` can import a compliant qiskit stack (cached per path)."""
    if py not in _qiskit_ok_cache:
        try:
            r = subprocess.run([py, "-c", "import qiskit, qiskit_aer"],
                               capture_output=True, timeout=90)
            _qiskit_ok_cache[py] = r.returncode == 0
        except Exception:
            _qiskit_ok_cache[py] = False
    return bool(_qiskit_ok_cache[py])


def _grade_interpreter():
    """Interpreter that runs the grading subprocess.

    Honors ``QHE139_GRADE_PYTHON`` (optionally with
    ``QHE139_GRADE_PYTHONPATH``), then ``GRADE_PYTHON``/``GRADE_PYTHONPATH`` —
    the same contract grader/qhe139_runner uses — so a box whose generation venv
    lacks a compliant qiskit can grade in a separate qiskit-enabled venv without
    the ad-hoc subprocess monkeypatch the delivery notes previously required.
    When neither env var is set and the current interpreter has no qiskit, falls
    back to the aligned venv if present. Returns ``(python, env_or_None)``.
    """
    py = os.environ.get("QHE139_GRADE_PYTHON") or os.environ.get("GRADE_PYTHON")
    env = dict(os.environ)
    if py:
        pp = os.environ.get("QHE139_GRADE_PYTHONPATH") or os.environ.get("GRADE_PYTHONPATH")
        if pp is not None:
            env["PYTHONPATH"] = pp
        else:
            env.pop("PYTHONPATH", None)
        return py, env
    if not _has_qiskit(sys.executable):
        if os.path.isfile(GRADE_PY_DEFAULT):
            py = GRADE_PY_DEFAULT
            env.pop("PYTHONPATH", None)
            return py, env
    return sys.executable, None


def run_candidate(source, problem, timeout=30):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(source)
        src_path = f.name
    try:
        snippet = _GRADE_SNIPPET.format(repo=REPO, pid=problem["id"], src=src_path)
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as g:
            g.write(snippet)
            grader_path = g.name
        py, child_env = _grade_interpreter()
        try:
            proc = subprocess.run(
                [py, grader_path],
                capture_output=True, text=True, timeout=timeout,
                cwd=REPO, env=child_env,
            )
        except subprocess.TimeoutExpired:
            return {"passed": False, "reason": "timeout",
                    "detail": f"exceeded {timeout}s", "per_case": []}
        except OSError as e:
            # Fail closed if the grading interpreter is missing/not executable.
            return {"passed": False, "reason": "grade interpreter error",
                    "detail": f"GRADE_INTERPRETER_ERROR: {e}", "per_case": []}
        finally:
            os.unlink(grader_path)
        out = (proc.stdout or "").strip().splitlines()
        if not out:
            return {"passed": False, "reason": "no output",
                    "detail": (proc.stderr or "")[-2000:], "per_case": []}
        try:
            return json.loads(out[-1])
        except json.JSONDecodeError:
            return {"passed": False, "reason": "unparseable grader output",
                    "detail": (proc.stdout or "")[-2000:], "per_case": []}
    finally:
        os.unlink(src_path)


if __name__ == "__main__":
    # Self-test: every reference implementation must score 100%, and a
    # deliberately broken one must fail. This is the grader's own unit test.
    import problems.dataset as D
    allok = True
    print(f'{"problem":<22} {"ref":<6} {"broken":<7}')
    for p in D.PROBLEMS:
        ref_res = run_candidate(p["reference"], p)
        broken_res = run_candidate(p["template"], p)  # starter = incomplete
        ref_ok = ref_res["passed"]
        broken_ok = not broken_res["passed"]
        allok = allok and ref_ok and broken_ok
        print(f"{p['id']:<22} {str(ref_ok):<6} {str(broken_ok):<7}"
              + ("" if ref_ok else f"  <-- REF FAILED: {ref_res['reason']}"))
    print("\nSELFTEST:", "PASS" if allok else "FAIL")
    sys.exit(0 if allok else 1)
