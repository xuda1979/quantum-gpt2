#!/usr/bin/env python3
"""Round orchestration: turn a checkpoint into the next training round, using
the scheduler so independent stages overlap.

The canonical round (this is the loop the whole project runs on):

    eval(style=hard, adapter)  ─┐
    eval(style=qhe,  adapter)  ─┼─> next_round(problem list) ─┐
                               └─> knowledge(SFT rows)        ├─> (operator-gated) train
                                                              ┘

Why two evals: the two prompt styles are graded independently; a task that
fails BOTH is the cleanest SAPO target (sapo_next_round_harness ranks these
highest). They share the single NPU so they serialize, but next_round and
knowledge are CPU/network work and can start the moment their inputs exist —
the scheduler places them accordingly. In the *parallel* variant both evals
feed one round so `next_round` sees the union of failures.

``build_round_plan`` returns (jobs, artifacts) with no execution; ``run_round``
executes them through the scheduler. Training is NOT auto-launched (§5 needs
operator sign-off for a new round) — it is emitted as a ready-to-run job spec
so the operator can approve it.
"""
from __future__ import annotations

import os
import time

from manager.registry import get
from manager.scheduler import Job, run_plan

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def build_round_plan(*, adapter: str, adapter_id: str, model: str,
                     styles=("hard_instruction", "qhe_completion"),
                     results_dir="results", train_out="train/out",
                     do_knowledge: bool = True, dry: bool = False,
                     stub: str = "reference") -> dict:
    """Assemble the Jobs for one eval-driven round (no execution)."""
    tag = adapter_id or "adapter"
    jobs: list[Job] = []
    eval_outs = {}
    # Distinct NPU per style: the two 14B evals run concurrently (ASI4 has 6
    # NPUs; STATE_L0 §293 ran hard@npu:0 + qhe@npu:1 side by side). Real evals
    # need explicit device pinning, else concurrent jobs would both grab npu:0.
    style_devices = tuple(f"npu:{i}" for i in range(len(styles)))
    for i, style in enumerate(styles):
        short = "hard" if style == "hard_instruction" else "qhe"
        out = os.path.join(results_dir, f"eval_{tag}_{short}.json")
        eval_outs[style] = out
        spec = {"style": style, "adapter": adapter, "model": model,
                "out": out, "device": style_devices[i], "max_new_tokens": 1024,
                "temperature": 0.0, "no_resume": True}
        if dry:
            spec.update(stub=stub)
        h = get("eval_qhe139")
        jobs.append(Job(name=f"eval_{short}", argv=h.build_argv(spec),
                        resources=h.resources, exclusive=h.exclusive,
                        est_min=h.est_min[0], produces=(out,)))

    eval_files = list(eval_outs.values())
    nr_out = os.path.join(results_dir, f"sapo_round_{tag}_problems.json")
    nr_ds = os.path.join(train_out, f"sapo_round_{tag}.jsonl")
    nr_spec = {"eval": eval_files, "adapter": adapter_id,
               "out_manifest": nr_out, "out_dataset": nr_ds,
               "restrict": "none"}
    hnr = get("next_round")
    jobs.append(Job(name="next_round", argv=hnr.build_argv(nr_spec),
                    resources=hnr.resources, exclusive=hnr.exclusive,
                    depends_on=tuple(j.name for j in jobs),
                    est_min=hnr.est_min[0], produces=(nr_out, nr_ds)))

    # The next_round dataset is keyed to the frozen IBM-139 task ids and embeds
    # their prompts — it is a DIAGNOSTIC ranking of which tasks fail, NOT a
    # training corpus. Using it to train is train==eval (§4 violation; STATE_L0
    # §260 closed split-SAPO for exactly this reason). Label it as such so no
    # downstream consumer mistakes it for train-ready data.
    artifacts = {
        "eval": eval_outs,
        "next_round": {"manifest": nr_out, "dataset": nr_ds,
                       "role": "diagnostic_only",
                       "note": "IBM-139-id-keyed failure ranking — NOT for "
                               "training (§4). Use knowledge rows to train."},
    }

    if do_knowledge:
        k_out = os.path.join(train_out, f"knowledge_dataset_{tag}.jsonl")
        k_rcpt = os.path.join(results_dir, f"knowledge_dataset_{tag}_receipt.json")
        k_spec = {"eval": eval_files, "out": k_out, "receipt": k_rcpt,
                  "adapter": adapter_id, "runner": "local"}
        hk = get("knowledge")
        jobs.append(Job(name="knowledge", argv=hk.build_argv(k_spec),
                        resources=hk.resources, exclusive=hk.exclusive,
                        depends_on=tuple(j.name for j in jobs
                                         if j.name.startswith("eval_")),
                        est_min=hk.est_min[0], produces=(k_out, k_rcpt)))
        artifacts["knowledge"] = {"dataset": k_out, "receipt": k_rcpt,
                                  "role": "train_ready",
                                  "note": "synthetic KB facts, zero IBM text — "
                                          "§4-compliant SFT source"}

    # A ready (but NOT auto-run) training spec the operator can approve. It
    # trains on the §4-compliant knowledge dataset, never on the diagnostic
    # IBM-139 failure list.
    train_ready = {
        "harness": "train_sft",
        "spec": {"output_dir": os.path.join(REPO, f"sft_round_{tag}_out"),
                 "style": styles[0], "steps": 40},
        "dataset_for_review": artifacts.get("knowledge", {}).get("dataset", ""),
        "note": "§5: a new training round needs operator sign-off; trains on the "
                "compliant knowledge dataset (next_round list is diagnostic only).",
    }
    h_sft = get("train_sft")
    train_ready["argv_preview"] = h_sft.build_argv(train_ready["spec"])
    artifacts["train_ready"] = train_ready
    # Round capacity: the per-style evals each need their own NPU slot so they
    # run concurrently (ASI4 has 6; STATE_L0 §293 ran hard@npu:0+qhe@npu:1). A
    # single eval / non-round `manager run` still uses the global npu:1 default.
    capacity = {"npu": max(len(styles), 1), "cpu": 8, "net": 4}
    return {"jobs": jobs, "artifacts": artifacts, "capacity": capacity}


def _eval_all_pass(artifacts: dict) -> bool:
    """True iff every eval envelope exists and passed its whole set.

    When the model already passes everything, the downstream data harnesses
    correctly produce zero rows (nothing to train on this round). Their rc=1
    "0 rows" verdict must not be read as a pipeline crash — the round is a
    clean no-op, which is success for the *plumbing* check.
    """
    import json
    outs = artifacts.get("eval") or {}
    if not outs:
        return False
    for path in outs.values():
        try:
            d = json.load(open(path))
        except Exception:  # noqa: BLE001
            return False
        if d.get("passed") != d.get("total") or not d.get("total"):
            return False
    return True


def run_round(*, adapter: str, adapter_id: str, model: str,
              dry: bool = False, do_knowledge: bool = True,
              stub: str = "reference", capacity=None) -> dict:
    plan = build_round_plan(adapter=adapter, adapter_id=adapter_id,
                            model=model, do_knowledge=do_knowledge, dry=dry,
                            stub=stub)
    cap = plan.get("capacity") if capacity is None else capacity
    results = run_plan(plan["jobs"], capacity=cap)
    all_pass = _eval_all_pass(plan["artifacts"])
    # Success = every stage produced its artifact. rc alone is not the signal:
    # an eval that passes 138/139 exits rc=1 yet produced its envelope, and a
    # downstream data job that finds nothing to train on exits rc=1 yet wrote
    # its (empty) files — both are healthy pipeline stages, not crashes.
    ok = all(r.ok or r.produced for r in results)
    return {"results": [r.summary() for r in results],
            "artifacts": plan["artifacts"],
            "eval_all_pass": all_pass,
            "ok": ok}
