# knowledge_harness — evaluation-driven knowledge-SFT dataset builder

Reusable harness that turns **adapter evaluation results** into a **high-quality
SFT dataset of API-surface "hard knowledge"** for the next training round.

It targets *knowledge* (removed/renamed Qiskit 1.x symbols, changed signatures,
idioms), **not** reasoning or logic: failures classified as `assertion_semantic`
(wrong output) are reported but never emitted.

## Why

STATE_L0 §261 diagnosed the compliant-best checkpoint's residual failures as
mostly `import_error` on removed Qiskit-1.x API (`execute`, `Unroller`,
`Sampler`/`Estimator` from `primitives`, `Aer` from `qiskit`, `FakeKyoto`,
`qiskit.test`/`tools`/`opflow`, ...). That is a *knowledge* gap, not capacity.
This harness automates the loop:

    new/better adapter -> re-evaluate (existing eval scripts) -> re-run harness
        -> fresh knowledge dataset for the next SFT round.

The knowledge base grows across rounds; nothing is ever derived from benchmark
text (IBM prompt/solution/reference stay eval-only, §4).

## Quick start (one round = one command)

```bash
python3 -m train.knowledge_harness.harness run \
    --eval results/eval_<adapter>_hard.json results/eval_<adapter>_qhe.json \
    --adapter <adapter-id> \
    --out     train/out/knowledge_dataset_<adapter>.jsonl \
    --receipt results/knowledge_dataset_<adapter>_receipt.json
# default --runner local ; KB defaults to the shipped qiskit 1.x->2.x facts
```

Output dataset schema is identical to `train/out/synthetic_modern_corpus.jsonl`
(`messages[]` + `id` + `synthetic` + `source` + `reference_verified`), so existing
SFT launchers consume it unchanged.

## Stages (each runnable alone)

| command | in -> out | guarantee |
|---|---|---|
| `classify` | eval envelope(s) -> failure records + histogram | deterministic, LLM-free; knowledge vs. non-knowledge class |
| `attest` | KB facts -> verified facts | every answer executed through a Runner; unverified dropped (fail-closed) |
| `emit` | verified facts + failures -> SFT rows | evidence-targeted: only facts implicated by this round's failures |
| `overlap` | SFT rows -> IBM n-gram verdict | fail-closed: any >=10-gram overlap with frozen IBM bench = NON_COMPLIANT |
| `run` | all of the above + receipt | one receipt with input sha256, histogram, KB sha256, drops, row counts, overlap verdict |

### Failure classes
- **knowledge (emitted):** `removed_api_import`, `removed_api_call`,
  `kwarg_error`, `attribute_error`, `name_error`, `type_error`,
  `syntax_error`, `truncation`
- **non-knowledge (reported only):** `assertion_semantic`, `timeout`, `other`

## Environment-flexible answer verification (Runner)

The step that *executes* each fact's answer is pluggable, so the same harness
runs on a laptop, ASI4, or a future training host with no code change:

```bash
--runner local                       # subprocess on current host
--runner 'shell:ssh $BOX python3 -'  # any shell template (remote python)
--runner 'http://127.0.0.1:20654'    # Huanxin/box exec daemon (POST /exec)
```

A runner only implements `run_python(source) -> (ok, detail)`. Unreachable
runner = verification FAIL (fail-closed), never a silent pass.

## Extending the knowledge base

Add JSONL lines to `train/knowledge_harness/kb_qiskit_1x_to_2x.jsonl`:

```json
{"id":"stable_id","cls":"removed_api_import","symbol":"Symbol",
 "legacy":"<1.x snippet shown in prompt>","answer":"<2.x snippet (executed)>",
 "rule":"one-line fact","new_import":"...","tags":["..."]}
```

Keep `legacy`/`answer` snippets **structurally diverse** from benchmark idioms:
trivial boilerplate like `QuantumCircuit(2); h; cx; measure_all()` will trip the
10-gram IBM overlap gate (by design). The gate caught exactly this during
development and the facts were diversified rather than the gate weakened.

## Tests

```bash
python3 -m pytest train/knowledge_harness/test_knowledge_harness.py -q
```
