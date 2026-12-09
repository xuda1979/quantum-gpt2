"""Regression tests for the manager's resource-aware parallel scheduler.

These pin the operator's steering: run several harnesses at once *when
appropriate*. 'Appropriate' = resources fit; NPU-bound jobs (cap 1) serialize,
CPU/network jobs overlap with them, exclusive jobs wait for an empty machine,
and dependency order is always respected.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from manager.scheduler import Job, plan_waves, run_plan  # noqa: E402


def _j(name, res=("cpu",), excl=False, deps=(), argv=None):
    return Job(name, argv or ["true"], resources=res, exclusive=excl,
               depends_on=deps)


def test_npu_jobs_serialize_cpu_overlaps():
    jobs = [_j("eval_hard", ("npu",)), _j("eval_qhe", ("npu",)),
            _j("next_round", ("cpu",)), _j("knowledge", ("cpu",))]
    w = plan_waves(jobs)
    # first wave: one NPU job + both CPU jobs
    assert len([n for n in w[0] if n.startswith("eval_")]) == 1
    assert "next_round" in w[0] and "knowledge" in w[0]
    # the second eval waits for the NPU
    assert w[1] == ["eval_qhe"] or w[1] == ["eval_hard"]
    assert len(w) == 2


def test_exclusive_waits_for_empty_machine():
    jobs = [_j("eval", ("npu",)), _j("train", ("npu",), excl=True)]
    w = plan_waves(jobs)
    assert w[0] == ["eval"] and w[1] == ["train"]


def test_dependency_order_respected():
    jobs = [_j("eval", ("npu",)), _j("next_round", ("cpu",), deps=("eval",))]
    w = plan_waves(jobs)
    assert w == [["eval"], ["next_round"]]


def test_cycle_raises():
    jobs = [_j("a", deps=("b",)), _j("b", deps=("a",))]
    try:
        plan_waves(jobs)
    except ValueError:
        return
    raise AssertionError("cycle should raise")


def test_run_plan_executes_and_captures_rc():
    jobs = [
        _j("ok", argv=[sys.executable, "-c", "print('hi')"]),
        _j("fail", argv=[sys.executable, "-c", "raise SystemExit(3)"]),
    ]
    res = {r.name: r for r in run_plan(jobs, stream=False)}
    assert res["ok"].ok and res["ok"].rc == 0
    assert not res["fail"].ok and res["fail"].rc == 3


def test_run_plan_skips_on_failed_dependency():
    jobs = [
        _j("bad", argv=[sys.executable, "-c", "raise SystemExit(1)"]),
        _j("child", deps=("bad",), argv=[sys.executable, "-c", "print('x')"]),
    ]
    res = {r.name: r for r in run_plan(jobs, stream=False)}
    assert not res["bad"].ok
    assert not res["child"].ok and "dep failed" in res["child"].skipped_reason


def test_nonzero_rc_with_artifact_still_satisfies_deps(tmp_path):
    """An eval that exits rc=1 (partial pass) but wrote its envelope must NOT
    be treated as a failed dependency: the downstream data job still runs.

    This is the real bug the manager surfaced: evals encode pass-rate in the
    exit code, so rc=1 with passed<total is normal, not infrastructure failure.
    """
    marker = tmp_path / "eval.json"
    # eval writes its artifact then exits nonzero (simulating 138/139)
    ev = [sys.executable, "-c",
          f"open({str(marker)!r},'w').write('{{\"passed\":138,\"total\":139}}');"
          "raise SystemExit(1)"]
    child = [sys.executable, "-c", "print('ran')"]
    jobs = [
        Job("eval", ev, resources=("npu",), produces=(str(marker),)),
        Job("child", child, depends_on=("eval",)),
    ]
    res = {r.name: r for r in run_plan(jobs, stream=False)}
    assert res["eval"].rc == 1
    assert res["eval"].produced          # artifact exists -> produced
    assert res["child"].ok               # dependent ran, not skipped


def test_nonzero_rc_without_artifact_blocks_deps(tmp_path):
    """A job that exits nonzero and wrote no artifact IS a failure: skip deps."""
    bad = [sys.executable, "-c", "raise SystemExit(1)"]
    child = [sys.executable, "-c", "print('ran')"]
    jobs = [
        Job("bad", bad, produces=(str(tmp_path / "missing.json"),)),
        Job("child", child, depends_on=("bad",)),
    ]
    res = {r.name: r for r in run_plan(jobs, stream=False)}
    assert not res["bad"].produced
    assert not res["child"].ok and "dep failed" in res["child"].skipped_reason


def test_parallel_wallclock_less_than_serial():
    """Two independent 0.4s sleepers in a 2-cpu machine finish together."""
    import time
    slp = [sys.executable, "-c", "import time;time.sleep(0.4)"]
    jobs = [_j("a", argv=slp), _j("b", argv=slp)]
    t0 = time.time()
    res = run_plan(jobs, capacity={"cpu": 2}, stream=False)
    dt = time.time() - t0
    assert all(r.ok for r in res)
    assert dt < 0.75, f"did not run in parallel ({dt:.2f}s)"
