#!/usr/bin/env python3
"""Resource-aware parallel job scheduler.

The operator's steering: *run multiple harnesses at the same time when
appropriate.* "Appropriate" is decided by resources, not by a fixed limit:

  * an NPU-bound job (any eval / training) needs the single device (cap 1),
    so two of them never overlap — but they do overlap freely with CPU data
    builds and network attest jobs;
  * a training job is ``exclusive`` and holds the whole machine;
  * a job whose resource set no longer fits free capacity waits for a running
    job to release it.

This is a tiny deterministic bin-pack with dependency ordering, not a thread
pool over an unbounded list. Every job is a subprocess (see registry docstring)
so failures and env mutations cannot cross-contaminate.

Public API:
    Job(name, spec, argv, resources, exclusive, depends_on)
    Scheduler(capacity={"npu":1,"cpu":8,"net":4})
    run_plan(jobs) -> list[JobResult]      # executes respecting deps+resources
    plan_waves(jobs) -> list[list[str]]    # pure scheduling preview (no exec)
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_CAPACITY = {"npu": 1, "cpu": 8, "net": 4}


@dataclass
class Job:
    name: str
    argv: list
    resources: tuple = ("cpu",)
    exclusive: bool = False
    depends_on: tuple = ()
    env: dict = field(default_factory=dict)
    est_min: float = 1.0
    cwd: str = REPO
    # Artifacts whose existence proves the job did its work even when it exits
    # nonzero. Eval harnesses encode pass-rate in the exit code (rc=1 when some
    # tasks fail), which is *not* an infrastructure failure: the JSON envelope
    # is still fully written. Dependents must run whenever the artifact exists,
    # else partial-pass rounds would skip the very data steps they need.
    produces: tuple = ()

    def needs(self) -> dict:
        d = {r: 1 for r in self.resources}
        return d


@dataclass
class JobResult:
    name: str
    rc: int | None
    ok: bool
    dt_s: float
    stdout_tail: str
    stderr_tail: str
    skipped_reason: str = ""
    produced: bool = False

    def summary(self) -> dict:
        return {"job": self.name, "ok": self.ok, "produced": self.produced,
                "rc": self.rc, "dt_s": round(self.dt_s, 1),
                "reason": self.skipped_reason or ("" if self.ok else self.stderr_tail[-160:])}


def _fits(capacity: dict, used: dict, job: Job) -> bool:
    if job.exclusive:
        return sum(used.values()) == 0 and all(capacity.get(k, 0) >= 1
                                               for k in job.resources)
    for r in job.resources:
        if used.get(r, 0) + 1 > capacity.get(r, 0):
            return False
    return True


def _reserve(used: dict, job: Job):
    for r in job.resources:
        used[r] = used.get(r, 0) + 1


def _release(used: dict, job: Job):
    for r in job.resources:
        used[r] = used.get(r, 0) - 1


def _topo_ok(job: Job, done: set, names: set) -> bool:
    return all(d in done for d in job.depends_on)


def plan_waves(jobs: list[Job], capacity: dict | None = None) -> list[list[str]]:
    """Dry-run preview: partition jobs into sequential waves of parallel sets.

    Pure function of (deps, resources) — no execution, no IO. Used by the CLI
    ``plan`` command and by tests to assert the parallelism the scheduler would
    exploit without burning real device time.
    """
    cap = dict(capacity or DEFAULT_CAPACITY)
    remaining = list(jobs)
    done: set = set()
    waves: list[list[str]] = []
    while remaining:
        wave, used = [], {}
        for job in list(remaining):
            if not _topo_ok(job, done, set(j.name for j in jobs)):
                continue
            if _fits(cap, used, job):
                wave.append(job.name)
                _reserve(used, job)
        if not wave:
            # dependency cycle or a job that can never fit
            stuck = [j.name for j in remaining]
            raise ValueError(f"cannot schedule (cycle or capacity): {stuck}")
        waves.append(wave)
        for name in wave:
            done.add(name)
        remaining = [j for j in remaining if j.name not in done]
    return waves


def run_plan(jobs: list[Job], capacity: dict | None = None,
             stream: bool = True) -> list[JobResult]:
    """Execute jobs respecting dependencies and resource capacity.

    Two+ jobs run concurrently iff their resources fit and deps are met — the
    exact "run several harnesses at once when appropriate" behavior. A job
    whose dependency failed is skipped (not run). Results are returned in
    completion order.
    """
    cap = dict(capacity or DEFAULT_CAPACITY)
    pending = {job.name: job for job in jobs}
    results: dict[str, JobResult] = {}
    used: dict = {}
    lock = threading.Lock()
    threads: list[threading.Thread] = []
    failed_deps: set = set()

    def _produced(job: Job) -> bool:
        """True when every declared artifact exists (job did its work).

        An eval that exits rc=1 with passed<total still wrote its envelope; the
        nonzero rc is a pass-rate signal, not infrastructure failure, so
        dependents must still run. When a job declares no artifacts we fall
        back to rc==0.
        """
        if not job.produces:
            return False
        return all(os.path.exists(p) for p in job.produces)

    def _run(job: Job):
        t0 = time.time()
        env = dict(os.environ)
        env.update(job.env or {})
        try:
            p = subprocess.run(job.argv, cwd=job.cwd, env=env,
                               capture_output=True, text=True)
            rc, out, err = p.returncode, p.stdout or "", p.stderr or ""
        except OSError as e:
            rc, out, err = 127, "", f"OSError: {e}"
        dt = time.time() - t0
        ok = rc == 0
        produced = _produced(job) or ok
        res = JobResult(job.name, rc, ok, dt, out[-2000:], err[-2000:],
                        produced=produced)
        if stream:
            tag = "OK " if res.ok else ("ART" if res.produced else "ERR")
            print(f"[sched] {tag} {job.name}  ({res.dt_s:.1f}s)",
                  file=sys.stderr, flush=True)
        with lock:
            results[job.name] = res
            _release(used, job)
            if not produced:
                failed_deps.add(job.name)

    if stream:
        waves = plan_waves(jobs, cap)
        for i, wave in enumerate(waves):
            print(f"[sched] wave {i + 1}: {', '.join(wave)}",
                  file=sys.stderr, flush=True)

    while pending:
        launched = False
        for name in list(pending):
            job = pending[name]
            # skip if a dependency failed
            bad = [d for d in job.depends_on if d in failed_deps]
            if bad:
                results[name] = JobResult(name, None, False, 0.0, "", "",
                                          skipped_reason=f"dep failed: {bad}")
                with lock:
                    pending.pop(name)
                launched = True
                continue
            if not _topo_ok(job, set(results), set(j.name for j in jobs)):
                continue
            with lock:
                if not _fits(cap, used, job):
                    continue
                _reserve(used, job)
                pending.pop(name)
            t = threading.Thread(target=_run, args=(job,), daemon=True)
            threads.append(t)
            t.start()
            launched = True
        if not launched and not pending:
            break
        if not launched:
            # everything left is blocked waiting on a running job: wait one tick
            if not any(t.is_alive() for t in threads):
                # nothing running and nothing launchable -> deadlock
                for name, job in list(pending.items()):
                    results[name] = JobResult(
                        name, None, False, 0.0, "", "",
                        skipped_reason="unschedulable (cycle/capacity)")
                    pending.pop(name)
                break
            time.sleep(0.05)

    for t in threads:
        t.join()
    order = [r for r in results.values()]
    return order
