"""Unified, reusable evaluation harness for the quantum coding benchmarks.

Before this package, the evaluation was spread across five near-duplicate box
scripts (``tools/box_{baseline,eval_adapter}_14b.py`` and
``tools/box_{baseline,eval_adapter,rag}_qhe139.py``) that each re-implemented
model loading, chat templating, greedy decoding, task slicing, prompt building,
code extraction, grading and result-JSON writing. Diverging copies meant
protocol drift (the 12-task grader hardcoded ``sys.executable`` and needed a
per-run ``/tmp`` monkeypatch, and the qhe139 workdir collided under concurrent
runs).

This package factors the invariant protocol out once:

    Benchmark  -> what to evaluate (tasks, prompts, code extraction, grading)
    Generator  -> how to produce code (HF+Peft, OpenAI endpoint, oracle/stub)
    run_eval   -> slice, resume, fail-closed grade, atomic result write

The frozen grader modules (``grader.qhe139_runner``, ``grader.runner``,
``rollout.grade_rollout``) remain the single source of grading truth; this
package only calls them. Default behavior is therefore byte-identical to the
old scripts, while gaining split/slicing/sampling flexibility, crash-safe
resume, per-run workdir isolation and atomic writes.

Public API::

    from evals import run_eval, get_benchmark, make_backend
"""
from evals.benchmarks import get_benchmark, list_benchmarks
from evals.backends import make_backend
from evals.harness import run_eval

__all__ = ["run_eval", "get_benchmark", "list_benchmarks", "make_backend"]
