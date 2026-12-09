"""Evaluation-driven knowledge-SFT data harness (reusable across adapters/envs).

Pipeline (see STATE_L0 §261 for the motivating diagnosis):

    adapter eval results  ->  classify failures  ->  attest knowledge facts
                                                          |
                                 qiskit-1.x -> 2.x facts  ->  emit SFT rows
                                                                 |  (verified answers)
                                                             IBM n-gram gate

The harness targets *hard knowledge* (API surface: removed/renamed symbols,
signatures, idioms). Semantic/logic failures (`assertion`) are deliberately
classified and reported but never emitted -- that is reasoning, not knowledge.

Every stage is environment-agnostic:
  * input  = any eval envelope `.json` or `.jsonl` with `task_id`, `passed`,
             `stderr_tail` (optionally `code_text`).
  * answer verification runs through a pluggable `Runner` (local subprocess,
             a generic shell template, or an HTTP exec daemon such as Huanxin
             ASI*/localbox), so the same harness works on a laptop, ASI4, or a
             future training host.

CLI:  python3 -m train.knowledge_harness.harness --help
"""
__all__ = ["classify", "kb", "emit", "overlap", "runner", "harness"]
