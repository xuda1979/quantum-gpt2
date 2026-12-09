"""Manager harness — coordinates every training/eval/data harness toward the
objective (Qwen2.5-14B adapter passing the frozen IBM quantum-coding sets 100%).

Before this package the harnesses were a flat pile of scripts each run by hand.
The manager adds the missing coordination layer:

    registry   inventory of every harness + its resource needs + a cheap probe
    scheduler  resource-aware PARALLEL runner (overlap CPU/network jobs with the
               single-NPU eval; serialize NPU jobs; gate exclusive training)
    selfcheck  real-time zero-bug gate (imports, freeze, controls, wiring, env)
    pipeline   one eval->next-round->knowledge(+train-ready) round

Hard rule: every harness runs as a subprocess, so a harness that mutates global
env (e.g. QHE139_GRADE_PYTHON at import) cannot poison the manager or a sibling
job — that class of leak once made canonical solutions grade 0/139.

CLI:  python3 -m manager {status,selfcheck,plan,round,run}
"""
from manager.registry import HARNESSES, get, list_harnesses
from manager.scheduler import Job, plan_waves, run_plan

__all__ = ["HARNESSES", "get", "list_harnesses", "Job", "plan_waves", "run_plan"]
