#!/usr/bin/env python3
"""Fail-closed grader for the frozen IBM Qiskit HumanEval 139 benchmark
(problems/qhe139/, dual prompt style), ported from the sibling repo's
C-10609 runner (harness/scripts/c10609_ibm_qiskit_humaneval_eval.py).

Protocol (matches the sibling envelope + the workspace frozen-eval rules):
  - Frozen style file sha256 verified against problems/qhe139/MANIFEST.json.
  - per-task exec in a subprocess with a hard wall-clock timeout (180s).
  - qhe_completion style (HumanEval protocol): `prompt` is the code PREFIX
    (imports + signature); candidate is the completion; test defines check()
    but does not call it -> we append `check(entry_point)` + PASS marker.
  - hard_instruction style: candidate is a standalone program defining the
    entry function; test defines AND calls check(entry) -> we append PASS
    marker only.
  - score: passed = (returncode == 0) and "PASS_OK" in stdout. Fail-closed:
    any exec error / timeout = FAIL, никогда a guess.

Public API:
    load_rows(style) -> list[dict]           (freeze-verified)
    build_user_prompt(row, style) -> str
    extract_code(text, row, style) -> str
    run_candidate(code, row, style, timeout_s=180) -> dict(passed, ...)
    grade_all(...) -> dict envelope          (used by box eval / offline work)
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
# ASI4's aligned grading venv — the same default harness_sapo.py pins. Used when
# neither QHE139_GRADE_PYTHON nor GRADE_PYTHON is set and the current
# interpreter itself lacks qiskit; without it a box whose default python lacks
# qiskit grades every candidate FAIL (the 0/139 stub failure seen on ASI4).
GRADE_PY_DEFAULT = "/root/work/qhe139_ibm_py"  # §259 canonical aligned interpreter
# §259 aligned grading env: when grading with the aligned venv and no explicit
# QHE139_GRADE_PYTHONPATH is given, the child gets venv site-packages + the
# compat shim so the frozen qiskit-2.6.1-era references reproduce (the shim
# unifies the dual SamplerOptions class and restores the 1024 default shots;
# without it /31 /40 and exact-count assertions FAIL -> 123/139, not the
# 137/139 aarch64 ceiling that only /33 /132 miss).
ALIGNED_SITE = "/root/work/qhe139_grade_venv/lib/python3.11/site-packages"
ALIGNED_SHIM = "/root/work/qhe139_shim"

_grade_py_resolved: str | None = None


def resolve_grade_python() -> str:
    """Pick the interpreter that actually grades a candidate.

    Honors ``QHE139_GRADE_PYTHON`` then ``GRADE_PYTHON``; when neither is set and
    the running interpreter can import qiskit, use it (unchanged behavior).
    Otherwise fall back to the aligned venv (GRADE_PY_DEFAULT) if present — the
    same contract harness_sapo.py pins via setdefault — so a generation venv
    without qiskit still grades correctly. Cached per process: the qiskit
    availability probe is one ~2s subprocess, and 139 task-grades share it.
    """
    global _grade_py_resolved
    if _grade_py_resolved is not None:
        return _grade_py_resolved
    py = os.environ.get("QHE139_GRADE_PYTHON") or os.environ.get("GRADE_PYTHON")
    if not py:
        try:
            ok = subprocess.run([sys.executable, "-c",
                                 "import qiskit, qiskit_aer"],
                                capture_output=True, timeout=90).returncode == 0
        except Exception:
            ok = False
        py = sys.executable if ok or not os.path.isfile(GRADE_PY_DEFAULT) \
            else GRADE_PY_DEFAULT
    _grade_py_resolved = py
    return py


def aligned_child_env() -> dict:
    """Env for a grading subprocess driven by the aligned interpreter.

    Honors an explicit ``QHE139_GRADE_PYTHONPATH``/``GRADE_PYTHONPATH`` (the
    §259 recipe hands site-packages + shim that way, and the operator may
    override); when none is given, compose the venv site-packages + the compat
    shim and enable the shim guard so the frozen qiskit-2.6.1-era references
    grade at the 137/139 aarch64 ceiling instead of 123/139.
    """
    env = dict(os.environ)
    pp = os.environ.get("QHE139_GRADE_PYTHONPATH") or os.environ.get("GRADE_PYTHONPATH")
    env["PYTHONPATH"] = pp if pp is not None \
        else os.pathsep.join([ALIGNED_SITE, ALIGNED_SHIM])
    env["QHE139_COMPAT_SHIM"] = os.environ.get("QHE139_COMPAT_SHIM", "1")
    return env
BENCH_DIR = os.path.join(REPO, "problems", "qhe139")
MANIFEST = os.path.join(BENCH_DIR, "MANIFEST.json")
STYLE_FILES = {
    "qhe_completion": "qiskit_humaneval_139_qhe_completion.jsonl",
    "hard_instruction": "qiskit_humaneval_139_hard_instruction.jsonl",
}
PER_TASK_TIMEOUT_S = 180

SYS_PROMPT = (
    "You are an expert quantum computing programmer. Write correct, "
    "idiomatic Python using the Qiskit SDK. Return only the final Python "
    "code unless the task explicitly asks for an explanation."
)


def shaftsha(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_rows(style: str) -> list[dict]:
    man = json.loads(open(MANIFEST).read())
    fn = STYLE_FILES[style]
    p = os.path.join(BENCH_DIR, fn)
    expect = man["files"][fn]["sha256"]
    actual = shaftsha(p)
    if actual != expect:
        raise SystemExit(f"FREEZE DRIFT {fn}: manifest {expect} != disk {actual}")
    rows = [json.loads(ln) for ln in open(p) if ln.strip()]
    if len(rows) != man["files"][fn]["rows"]:
        raise SystemExit(f"FREEZE DRIFT {fn}: rows {len(rows)} != manifest {man['files'][fn]['rows']}")
    return rows


def build_user_prompt(row: dict, style: str) -> str:
    if style == "qhe_completion":
        return (
            "Complete the following Python function for a Qiskit quantum "
            "computing task. Return the COMPLETE function definition "
            "(including any needed imports and the original signature).\n\n"
            "```python\n" + row["prompt"] + "\n```\n\n"
            "Return only the final Python code."
        )
    return row["prompt"] + "\n\nReturn only the final Python code, in a ```python code block."


def extract_code(text: str, row: dict, style: str) -> str:
    fences = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if fences:
        return max(fences, key=len).strip()
    return text.strip()


def build_program(code: str, row: dict, style: str) -> str:
    entry = row["entry_point"]
    if style == "qhe_completion":
        # prompt prefix + candidate completion + test def + our check call
        return (
            row["prompt"]
            + "\n"
            + code
            + "\n\n"
            + row["test"]
            + f"\ncheck({entry})\nprint('PASS_OK')"
        )
    return code + "\n\n" + row["test"] + "\nprint('PASS_OK')"


def run_candidate(code: str, row: dict, style: str,
                  timeout_s: int | None = None, workdir: str | None = None) -> dict:
    t0 = time.time()
    ts = timeout_s or PER_TASK_TIMEOUT_S
    program = build_program(code, row, style)
    wd = workdir or tempdir_for()
    safe = re.sub(r"[^A-Za-z0-9_]", "_", row["task_id"])
    prog = os.path.join(wd, f"prog_{safe}.py")
    Path(prog).write_text(program)
    # Optional decoupled grading interpreter: when the generation venv lacks
    # qiskit (e.g. an NPU torch venv), point QHE139_GRADE_PYTHON at a separate
    # qiskit-enabled interpreter and QHE139_GRADE_PYTHONPATH at its package dir.
    # Defaults resolve to a qiskit-capable interpreter (self if present, else
    # the aligned venv), so a box whose default python lacks qiskit still grades
    # correctly.
    grade_py = resolve_grade_python()
    child_env = None
    if os.environ.get("QHE139_GRADE_PYTHON") or os.environ.get("GRADE_PYTHON"):
        child_env = dict(os.environ)
        pp = os.environ.get("QHE139_GRADE_PYTHONPATH") or os.environ.get("GRADE_PYTHONPATH")
        if pp is not None:
            child_env["PYTHONPATH"] = pp
        else:
            child_env.pop("PYTHONPATH", None)
    else:
        # Fallback grading interpreter chosen by the resolver. When it is the
        # §259 aligned venv, compose the venv's site-packages + the compat shim
        # so the frozen qiskit-2.6.1-era references grade at the 137/139
        # aarch64 ceiling instead of 123/139. When the resolver kept the
        # invoking interpreter (it already has qiskit), leave its env untouched.
        child_env = aligned_child_env() \
            if os.path.realpath(grade_py) == os.path.realpath(GRADE_PY_DEFAULT) \
            else None
    try:
        r = subprocess.run(
            [grade_py, prog], capture_output=True, text=True,
            timeout=ts, cwd=wd, env=child_env,
        )
        passed = (r.returncode == 0) and ("PASS_OK" in r.stdout)
        return {
            "passed": passed, "returncode": r.returncode,
            "stdout_tail": (r.stdout or "")[-200:],
            "stderr_tail": (r.stderr or "")[-400:],
            "dt_s": round(time.time() - t0, 2),
        }
    except subprocess.TimeoutExpired:
        return {"passed": False, "returncode": None,
                "stderr_tail": "EXEC_TIMEOUT", "dt_s": round(time.time() - t0, 2)}
    except OSError as e:
        # Fail closed if the grading interpreter is missing/not executable
        # (e.g. a stale QHE139_GRADE_PYTHON): never let infra abort the run.
        return {"passed": False, "returncode": None,
                "stderr_tail": f"GRADE_INTERPRETER_ERROR: {e}",
                "dt_s": round(time.time() - t0, 2)}


def tempdir_for() -> str:
    d = os.path.join(HERE, "_qhe139_work")
    os.makedirs(d, exist_ok=True)
    return d


def grade_all(style: str, dry_run: bool = False) -> dict:
    """Grade every task in a style: canonical (dry) or given code list."""
    rows = load_rows(style)
    workdir = tempdir_for()
    per, passed = [], 0
    for row in rows:
        code = row["canonical_solution"] if dry_run else row.get("code", "")
        res = run_candidate(code, row, style, workdir=workdir)
        ok = bool(res["passed"])
        passed += ok
        per.append({"task_id": row["task_id"], "entry_point": row["entry_point"],
                    "difficulty": row["difficulty_scale"], "passed": ok,
                    "stderr_tail": res["stderr_tail"], "dt_s": res["dt_s"]})
        print(f"  {row['task_id']:<20} {'PASS' if ok else 'FAIL'}  {res['stderr_tail'][:60]}", flush=True)
    print(f"\n{style}: {passed}/{len(rows)}" + (" canonical" if dry_run else ""), flush=True)
    return {"style": style, "dry_run": dry_run, "passed": passed,
            "total": len(rows), "rate": passed / len(rows), "per_task": per}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", choices=list(STYLE_FILES), required=True)
    ap.add_argument("--dry-run", action="store_true", help="exec all canonical solutions")
    a = ap.parse_args()
    env = grade_all(a.style, dry_run=a.dry_run)
    raise SystemExit(0 if env["rate"] == 1.0 else 1)
