#!/usr/bin/env python3
"""Registry of every harness the manager can coordinate.

Each entry answers three questions the manager needs to schedule work
correctly *and* in parallel (the operator's steering):

  * how do I invoke it?          -> ``build_argv(spec)`` returns the argv list
  * what does it cost / hold?    -> ``resources`` (subset of npu/net/cpu) and
                                    ``exclusive`` (must run alone)
  * is it wired correctly?       -> ``probe_argv(spec)`` is a cheap, side-effect
                                    free check used by selfcheck

Execution model — every harness runs as a **subprocess** with a controlled
environment. That is a hard rule, not an optimization: several harnesses
(``train.harness_sapo``, ``train.sapo_websearch_harness``) set process-wide
``QHE139_GRADE_PYTHON`` state. Importing them in the manager's own interpreter
would leak that state into unrelated jobs — the exact cross-test bug that once
made canonical solutions grade 0/139. A subprocess boundary isolates it by
construction.

Resources:
  npu  -> the single Ascend device (capacity 1); any HF-generate or training job
  net  -> outbound websearch / attest (shared, capacity configurable)
  cpu  -> a CPU-only grading / data job (shared)

Two harnesses are safe to run together iff their resource needs fit the free
capacity and neither is ``exclusive``. So the two qhe139 eval *styles* cannot
run concurrently on one NPU (each loads a 14B model), but a CPU data-build or a
network attest absolutely can run beside an NPU eval — that is the parallelism.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Callable

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass(frozen=True)
class Harness:
    name: str
    group: str                     # eval | train | data | rag | grade
    summary: str
    resources: tuple               # subset of ("npu", "net", "cpu")
    exclusive: bool                # must hold the whole machine
    build_argv: Callable[[dict], list]
    probe_argv: Callable[[dict], list]
    est_min: tuple = (0.1, 5.0)    # (low, high) wall-clock estimate, minutes
    needs_grade_venv: bool = False
    writes: tuple = ()             # human hint: artifact files it produces


def _py(*args):
    """``python -m`` style argv for an in-repo module (PATH-independent)."""
    return [sys.executable, *args]


def _evals_argv(spec: dict) -> list:
    a = ["-m", "evals", "--benchmark", spec.get("benchmark", "qhe139")]
    if spec.get("benchmark", "qhe139") == "qhe139":
        a += ["--style", spec.get("style", "hard_instruction")]
        a += ["--split", spec.get("split", "all")]
    if spec.get("stub"):
        a += ["--stub", spec["stub"]]
    else:
        a += ["--model", spec.get("model", "/root/work/filestorage/Qwen2.5-14B")]
        if spec.get("adapter"):
            a += ["--adapter", spec["adapter"]]
        a += ["--device", spec.get("device", "npu:0")]
    a += ["--max-new-tokens", str(spec.get("max_new_tokens", 1024))]
    a += ["--temperature", str(spec.get("temperature", 0.0))]
    if spec.get("ws_supplement"):
        a += ["--ws-supplement"]
    if spec.get("out"):
        a += ["--out", spec["out"]]
    if spec.get("no_resume"):
        a += ["--no-resume"]
    a += ["--quiet"]
    return _py(*a)


def _evals_probe_argv(spec: dict) -> list:
    """A 1-task stub run: proves benchmark load + grade wiring with no model."""
    probe = dict(spec, stub="reference", benchmark=spec.get("benchmark", "qhe139"),
                 task_count=1, out="")
    a = ["-m", "evals", "--benchmark", probe["benchmark"]]
    if probe["benchmark"] == "qhe139":
        a += ["--style", probe.get("style", "hard_instruction")]
    a += ["--stub", "reference", "--task-count", "1", "--quiet"]
    return _py(*a)


def _sft_argv(spec: dict) -> list:
    a = [os.path.join("train", "harness_sft.py"),
         "--corpus", spec.get("corpus", os.path.join("train", "out", "synthetic_modern_corpus.jsonl")),
         "--output-dir", spec["output_dir"],
         "--steps", str(spec.get("steps", 60)),
         "--save-steps", str(spec.get("save_steps", 10)),
         "--lr", str(spec.get("lr", 1e-5))]
    if spec.get("smoke"):
        a += ["--smoke"]
    if spec.get("dry_run"):
        a += ["--dry-run"]
    return _py(*a)


def _sft_probe_argv(spec: dict) -> list:
    return _py(os.path.join("train", "harness_sft.py"),
               "--corpus", spec.get("corpus", os.path.join("train", "out", "synthetic_modern_corpus.jsonl")),
               "--dry-run")


def _sapo_argv(spec: dict) -> list:
    a = [os.path.join("train", "harness_sapo.py"),
         "--output-dir", spec["output_dir"],
         "--steps", str(spec.get("steps", 80)),
         "--num-generations", str(spec.get("num_generations", 4)),
         "--lr", str(spec.get("lr", 2e-5))]
    if spec.get("warm"):
        a += ["--warm", spec["warm"]]
    if spec.get("smoke"):
        a += ["--smoke"]
    if spec.get("dry_run"):
        a += ["--dry-run"]
    return _py(*a)


def _build_sft_argv(spec: dict) -> list:
    a = [os.path.join("train", "build_sft_dataset.py")]
    for src in spec["sources"]:
        a += ["--source", src]
    a += ["--out", spec["out"]]
    if spec.get("receipt"):
        a += ["--receipt", spec["receipt"]]
    a += ["--attest", spec.get("attest", "fail")]
    a += ["--runner", spec.get("runner", "local")]
    if spec.get("ibm_dir"):
        a += ["--ibm-dir", spec["ibm_dir"]]
    return _py(*a)


def _build_sft_probe_argv(spec: dict) -> list:
    # Side-effect-free: --help proves imports + argparse without reading a
    # corpus or attesting a single answer.
    return _py(os.path.join("train", "build_sft_dataset.py"), "--help")


def _regrade_argv(spec: dict) -> list:
    # tools/regrade_aligned.py takes the stored eval envelope and output path
    # positionally; re-grades captured code_text under the aligned grader venv
    # so TRUE verdicts are separated from infrastructure (STATE_L0 §259).
    return _py(os.path.join("tools", "regrade_aligned.py"),
               spec["eval"], spec["out"])


def _regrade_probe_argv(spec: dict) -> list:
    # regrade_aligned.py takes its two paths positionally (no argparse), so
    # `--help` would IndexError. Prove it parses without running a regrade.
    tool = os.path.join("tools", "regrade_aligned.py")
    if os.path.isfile(os.path.join(REPO, tool)):
        return _py("-m", "py_compile", tool)
    return _py("-c", "print('regrade tool not in this checkout')")


def _report_argv(spec: dict) -> list:
    a = ["-m", "manager.report",
         "--adapter-id", spec.get("adapter_id", "adapter"),
         "--out", spec["out"]]
    if spec.get("eval"):
        a += ["--eval", *spec["eval"]]
    if spec.get("next_round"):
        a += ["--next-round", spec["next_round"]]
    if spec.get("knowledge"):
        a += ["--knowledge", spec["knowledge"]]
    if spec.get("sft_dataset"):
        a += ["--sft-dataset", spec["sft_dataset"]]
    return _py(*a)


def _report_probe_argv(spec: dict) -> list:
    return _py("-m", "manager.report", "--help")


def _ensure_sft_argv(spec: dict) -> list:
    a = [os.path.join("tools", "ensure_sft_dataset.py")]
    if spec.get("scan"):
        a += ["--scan"]
    elif spec.get("adapter_id"):
        a += ["--adapter-id", spec["adapter_id"]]
    if spec.get("check_only"):
        a += ["--check-only"]
    if spec.get("force"):
        a += ["--force"]
    return _py(*a)


def _ensure_sft_probe_argv(spec: dict) -> list:
    # Side-effect-free: --help proves imports + argparse without touching a
    # dataset or rebuilding anything.
    return _py(os.path.join("tools", "ensure_sft_dataset.py"), "--help")


def _next_round_argv(spec: dict) -> list:
    a = ["-m", "train.sapo_next_round_harness",
         "--eval", *spec["eval"],
         "--out-manifest", spec["out_manifest"],
         "--restrict", spec.get("restrict", "none")]
    if spec.get("adapter"):
        a += ["--adapter", spec["adapter"]]
    if spec.get("out_dataset"):
        a += ["--out-dataset", spec["out_dataset"]]
    return _py(*a)


def _next_round_probe_argv(spec: dict) -> list:
    return _py("-m", "train.sapo_next_round_harness", "--help")


def _knowledge_argv(spec: dict) -> list:
    a = ["-m", "train.knowledge_harness.harness", "run",
         "--eval", *spec["eval"],
         "--out", spec["out"],
         "--runner", spec.get("runner", "local")]
    if spec.get("kb"):
        a += ["--kb", spec["kb"]]
    if spec.get("adapter"):
        a += ["--adapter", spec["adapter"]]
    if spec.get("receipt"):
        a += ["--receipt", spec["receipt"]]
    return _py(*a)


def _knowledge_probe_argv(spec: dict) -> list:
    return _py("-m", "train.knowledge_harness.harness", "--help")


def _sapo_rollout_argv(spec: dict) -> list:
    """Rollout half: sample candidates from the current best adapter over the
    SAPO problem list. NPU generation + optional network search; NOT exclusive,
    so it can overlap a CPU data build."""
    a = [os.path.join("train", "sapo_rollout_harness.py"),
         "--output-dir", spec["output_dir"],
         "--style", spec.get("style", "hard_instruction"),
         "--adapter", spec["adapter"],
         "--num-generations", str(spec.get("num_generations", 5)),
         "--rounds", str(spec.get("rounds", 1))]
    if spec.get("npu") not in (None, ""):
        a += ["--npu", str(spec["npu"])]
    if spec.get("problem_list"):
        a += ["--problem-list", spec["problem_list"]]
        a += ["--restrict", spec.get("restrict", "heldout")]
    if spec.get("batch_problems"):
        a += ["--batch-problems", str(spec["batch_problems"])]
    if spec.get("no_supplement"):
        a += ["--no-supplement"]
    if spec.get("dry_run"):
        a += ["--dry-run"]
    return _py(*a)


def _sapo_rollout_probe_argv(spec: dict) -> list:
    # Side-effect free: --help proves imports + argparse with no NPU/network.
    return _py(os.path.join("train", "sapo_rollout_harness.py"), "--help")


def _sapo_train_argv(spec: dict) -> list:
    """Training half: score the batch + SAPO update. Exclusive NPU."""
    roll = spec["rollout"]
    a = [os.path.join("train", "sapo_train_harness.py"),
         "--output-dir", spec["output_dir"],
         "--warm", spec["warm"],
         "--rollout", *(roll if isinstance(roll, (list, tuple)) else [roll]),
         "--steps", str(spec.get("steps", 40)),
         "--save-steps", str(spec.get("save_steps", 10)),
         "--lr", str(spec.get("lr", 1e-5))]
    if spec.get("style"):
        a += ["--style", spec["style"]]
    if spec.get("npu") not in (None, ""):
        a += ["--npu", str(spec["npu"])]
    if spec.get("batch_problems"):
        a += ["--batch-problems", str(spec["batch_problems"])]
    if spec.get("micro_batch"):
        a += ["--micro-batch", str(spec["micro_batch"])]
    if spec.get("dry_run"):
        a += ["--dry-run"]
    return _py(*a)


def _sapo_train_probe_argv(spec: dict) -> list:
    return _py(os.path.join("train", "sapo_train_harness.py"), "--help")


def _freeze_argv(spec: dict) -> list:
    a = [os.path.join("train", "freeze_benchmarks.py"),
         "--set", spec.get("set", "new50"),
         "--mode", spec.get("mode", "freeze"),
         "--want-rows", str(spec.get("want_rows", 0))]
    if spec.get("source"):
        a += ["--source", spec["source"]]
    if spec.get("roots"):
        a += ["--roots", ",".join(spec["roots"])]
    return _py(*a)


def _freeze_probe_argv(spec: dict) -> list:
    # Cheap, side-effect free: --help proves imports + argparse without touching
    # the env's dataset files or grading a single task.
    return _py(os.path.join("train", "freeze_benchmarks.py"), "--help")


HARNESSES: dict[str, Harness] = {
    h.name: h for h in [
        Harness(
            name="eval_qhe139", group="eval",
            summary="Evaluate the frozen 139-set in one prompt style (HF+adapter greedy, or stub).",
            resources=("npu",), exclusive=False,
            build_argv=_evals_argv, probe_argv=_evals_probe_argv,
            est_min=(30.0, 45.0),
            writes=("results/eval_*.json",)),
        Harness(
            name="eval_ibm12", group="eval",
            summary="Evaluate the 12-problem dev set.",
            resources=("npu",), exclusive=False,
            build_argv=lambda s: _evals_argv(dict(s, benchmark="ibm12")),
            probe_argv=_evals_probe_argv, est_min=(3.0, 8.0),
            writes=("results/eval_*.json",)),
        Harness(
            name="train_sft", group="train",
            summary="Compliant synthetic-corpus LoRA SFT (harness_sft, in-process swift).",
            resources=("npu",), exclusive=True,
            build_argv=_sft_argv, probe_argv=_sft_probe_argv,
            est_min=(5.0, 30.0), writes=("sft_harness_out/",)),
        Harness(
            name="train_sapo", group="train",
            summary="SAPO GRPO with dense partial-credit reward (harness_sapo).",
            resources=("npu",), exclusive=True, needs_grade_venv=True,
            build_argv=_sapo_argv, probe_argv=_sapo_argv,  # --dry-run given via spec
            est_min=(20.0, 90.0), writes=("sapo_harness_out/",)),
        Harness(
            name="sapo_rollout", group="train",
            summary="SAPO rollout: sample N candidates from the current best "
                    "adapter over the problem list (grounded, inspectable batch).",
            resources=("npu", "net"), exclusive=False, needs_grade_venv=True,
            build_argv=_sapo_rollout_argv, probe_argv=_sapo_rollout_probe_argv,
            est_min=(10.0, 60.0),
            writes=("*/candidates.jsonl", "*/manifest.json")),
        Harness(
            name="sapo_train", group="train",
            summary="SAPO training: score a rollout batch (frozen partial grader) "
                    "+ group-advantage adapter update (exclusive NPU).",
            resources=("npu",), exclusive=True, needs_grade_venv=True,
            build_argv=_sapo_train_argv, probe_argv=_sapo_train_probe_argv,
            est_min=(20.0, 90.0), writes=("sapo_train_out/",)),
        Harness(
            name="next_round", group="data",
            summary="Eval details -> prioritized next-round SAPO problem list + dataset.",
            resources=("cpu",), exclusive=False,
            build_argv=_next_round_argv, probe_argv=_next_round_probe_argv,
            est_min=(0.1, 2.0),
            writes=("results/sapo_round*_problems*.json", "train/out/sapo_round*.jsonl")),
        Harness(
            name="build_sft_dataset", group="data",
            summary="Assemble+validate multi-corpus SFT dataset: schema/leak guard, dedupe, attest, IBM 10-gram gate, receipt.",
            resources=("cpu",), exclusive=False,
            build_argv=_build_sft_argv, probe_argv=_build_sft_probe_argv,
            est_min=(0.5, 15.0),
            writes=("train/out/sft_dataset_*.jsonl", "results/sft_dataset_*_receipt.json")),
        Harness(
            name="ensure_sft_dataset", group="data",
            summary="Maintainer: ensure every checkpoint with an eval report has a "
                    "verified SFT dataset (verify rows+sha vs receipt, rebuild from "
                    "receipt sources only when missing/stale/tampered).",
            resources=("cpu",), exclusive=False,
            build_argv=_ensure_sft_argv, probe_argv=_ensure_sft_probe_argv,
            est_min=(0.1, 15.0),
            writes=("train/out/sft_dataset_*.jsonl", "results/sft_dataset_*_receipt.json")),
        Harness(
            name="regrade", group="grade",
            summary="Re-grade stored code_text under the aligned grader venv -> TRUE verdicts (zero NPU, §259).",
            resources=("cpu",), exclusive=False,
            build_argv=_regrade_argv, probe_argv=_regrade_probe_argv,
            est_min=(0.5, 20.0),
            writes=("results/regrade_*.json",)),
        Harness(
            name="report", group="report",
            summary="Bundle TRUE eval + SAPO problem list + failure classes into a round report (JSON+MD).",
            resources=("cpu",), exclusive=False,
            build_argv=_report_argv, probe_argv=_report_probe_argv,
            est_min=(0.1, 2.0),
            writes=("results/round_report_*.json", "results/round_report_*.md")),
        Harness(
            name="knowledge", group="data",
            summary="Eval failures -> API-migration knowledge-SFT rows (classify/attest/emit).",
            resources=("cpu",), exclusive=False,
            build_argv=_knowledge_argv, probe_argv=_knowledge_probe_argv,
            est_min=(0.2, 5.0),
            writes=("train/out/knowledge_dataset_*.jsonl", "results/*_receipt.json")),
        Harness(
            name="freeze_benchmarks", group="data",
            summary="Freeze missing eval sets (new50/old18): discover authoritative source, verify canonical all-pass, write MANIFEST + jsonl.",
            resources=("cpu",), exclusive=False,
            build_argv=_freeze_argv, probe_argv=_freeze_probe_argv,
            est_min=(2.0, 25.0),
            writes=("problems/<set>/MANIFEST.json", "results/freeze_*_receipt.json")),
    ]
}


def get(name: str) -> Harness:
    try:
        return HARNESSES[name]
    except KeyError:
        raise KeyError(f"unknown harness {name!r}; choose {sorted(HARNESSES)}")


def list_harnesses() -> list[str]:
    return sorted(HARNESSES)
