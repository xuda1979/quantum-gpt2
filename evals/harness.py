"""Core evaluation driver: slice -> (resume) -> generate -> extract -> grade.

Design invariants (all regression-tested in tests/test_eval_harness.py):

  * Grading delegates to the benchmark, which delegates to the frozen graders,
    so any ``passed`` verdict is identical to the legacy scripts.
  * Fail-closed: a generation exception, empty output, extraction miss or grader
    crash records ``passed=False`` with a captured reason; one bad task never
    aborts the run.
  * Crash-safe resume: every task is appended to ``<out>.journal.jsonl`` with an
    fsync. Re-running the same ``--out`` skips completed task_ids, so a killed
    139-task run continues where it stopped.
  * Per-run workdir isolation: each process gets its own scratch dir, so two
    concurrent evals never overwrite each other's ``prog_<id>.py`` (the bug
    that used to corrupt concurrent qhe139 runs).
  * Atomic result write: the final JSON is written to a temp file then
    ``os.replace``d, so a reader never sees a half-written result.
"""
import json
import os
import tempfile
import time
import uuid

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _journal_load(path):
    done = {}
    if not os.path.isfile(path):
        return done
    for ln in open(path):
        ln = ln.strip()
        if not ln:
            continue
        try:
            rec = json.loads(ln)
            done[rec["task_id"]] = rec
        except (json.JSONDecodeError, KeyError):
            continue
    return done


def _journal_append(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _fresh_workdir():
    """Unique scratch dir per process -> no cross-run file collisions."""
    base = os.environ.get("QHE139_WORKDIR") or os.path.join(REPO, "grader", "_qhe139_work")
    os.makedirs(base, exist_ok=True)
    d = os.path.join(base, f"run_{os.getpid()}_{uuid.uuid4().hex[:8]}")
    os.makedirs(d, exist_ok=True)
    return d


def _atomic_write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)),
                               prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def run_eval(benchmark, generate, *, out=None, timeout=None, resume=True,
             meta=None, verbose=True, rows_kwargs=None):
    """Evaluate ``benchmark`` by generating code with ``generate`` and grading.

    Args:
        benchmark: an evals.Benchmark instance (e.g. get_benchmark('qhe139', ...)).
        generate:  callable(messages) -> str.
        out:       result JSON path. When set, enables resume + atomic write.
        timeout:   per-task grading timeout (seconds); benchmark default if None.
        resume:    if True and ``out`` set, skip task_ids already in the journal.
        meta:      extra provenance fields for the envelope.
        verbose:   stream per-task lines to stdout.
        rows_kwargs: passed to benchmark.rows(...) (task_start/task_count/ids).

    Returns the result envelope dict.
    """
    rows_kwargs = rows_kwargs or {}
    tasks = benchmark.rows(**rows_kwargs)
    if not tasks:
        raise ValueError("benchmark selected zero tasks")

    journal = (out.replace(".json", ".journal.jsonl") if out else None)
    done = _journal_load(journal) if (journal and resume) else {}
    workdir = _fresh_workdir()
    t0 = time.time()

    per, passed = [], 0
    for i, task in enumerate(tasks):
        prior = done.get(task.task_id) if resume else None
        if prior is not None:
            rec = prior
            ok = bool(rec["passed"])
        else:
            gen_error = None
            try:
                text = generate(benchmark.messages(task))
            except Exception as e:  # noqa: BLE001 - fail closed, never abort
                text, gen_error = "", f"{type(e).__name__}: {e}"
            code = benchmark.extract_code(text, task) if text else ""
            try:
                res = benchmark.grade(code, task, timeout=timeout, workdir=workdir)
            except Exception as e:  # noqa: BLE001
                res = {"passed": False, "reason": f"grader crashed: {type(e).__name__}: {e}",
                       "stderr_tail": "", "dt_exec_s": None}
            ok = bool(res["passed"])
            rec = {"task_id": task.task_id, "entry_point": task.entry_point,
                   "difficulty": task.difficulty, "passed": ok,
                   "reason": res.get("reason", ""),
                   "stderr_tail": res.get("stderr_tail", ""),
                   "dt_exec_s": res.get("dt_exec_s"),
                   "gen_chars": len(text or ""), "code_chars": len(code or ""),
                   "gen_error": gen_error, "gen_text": text, "code_text": code}
            if journal:
                _journal_append(journal, rec)
        per.append(rec)
        passed += int(ok)
        if verbose:
            tag = "PASS" if ok else "FAIL"
            extra = "" if ok else f"  {str(rec.get('reason', ''))[:70]}"
            print(f"  {i + 1}/{len(tasks)} {task.task_id:<22} {tag}{extra}", flush=True)

    n = len(per)
    date = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    result = {
        **(meta or {}),
        **benchmark.result_meta(),
        "passed": passed, "total": n,
        "rate": passed / n if n else 0.0,
        "rows_kwargs": rows_kwargs,
        "wall_s": round(time.time() - t0, 1),
        "completed_utc": date,
        "per_task": per,
    }
    if out:
        _atomic_write_json(out, result)
    if verbose:
        print(f"\nPASS RATE: {passed}/{n} = {result['rate'] * 100:.1f}%"
              + (f"   -> {out}" if out else ""), flush=True)
    return result
