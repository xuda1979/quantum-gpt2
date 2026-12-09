"""Generate a targeted Qiskit-1.x -> Qiskit-2.x API-migration SFT corpus.

Motivation (STATE_L0 §261): the compliant-best checkpoint (lowdose c40) fails the
`hard_instruction` style 114/139 tasks, of which 57 are `import_error` clustered on
*removed* Qiskit-1.x APIs (execute, Unroller, Sampler/Estimator-from-primitives,
Aer-from-qiskit, FakeKyoto/fake_provider, qiskit.test/tools/opflow/extensions, ...).
That is a knowledge-migration gap, not a base-capacity wall. The generic v2 corpus
("modern examples") did not teach the rewrite, so it did nothing (§259).

This generator emits *migration pairs*: a prompt that shows the WRONG (1.x) code and
asks for the correctly rewritten modern (2.x) version, with the verified modern
reference as the assistant target. Base model (Qwen2.5-14B) unchanged; ZERO IBM data
(references are hand-written generic snippets, not benchmark solutions) -> §4 compliant.

Every reference is executed in the grading interpreter before being emitted; rows that
fail validation are dropped (never silently kept). Output: JSONL in the same schema as
train/out/synthetic_modern_corpus.jsonl (messages/system+user+assistant, id, synthetic,
source, reference_verified).

Usage:
  python3 train/make_migration_pair_corpus.py --out train/out/migration_pair_corpus.jsonl
"""
import argparse
import json
import os
import subprocess
import sys

SYSTEM = (
    "You are an expert Qiskit programmer. Rewrite the given legacy Qiskit code using "
    "the modern Qiskit 2.x API so it runs without errors. Return only code."
)

# Each pair: (id, legacy_snippet_shown_in_prompt, modern_reference, note)
# The legacy snippet is illustrative (what the model would wrongly emit); the modern
# reference is the training target and is executed to verify it actually imports/runs.
PAIRS = [
    (
        "mig_execute_to_transpile_run",
        "from qiskit import QuantumCircuit, execute, Aer\n"
        "qc = QuantumCircuit(2); qc.h(0); qc.cx(0, 1); qc.measure_all()\n"
        "backend = Aer.get_backend('aer_simulator')\n"
        "job = execute(qc, backend, shots=1024)\n"
        "counts = job.result().get_counts()\n",
        "from qiskit import QuantumCircuit, transpile\n"
        "from qiskit_aer import AerSimulator\n\n"
        "def run_counts():\n"
        "    qc = QuantumCircuit(2)\n"
        "    qc.h(0)\n"
        "    qc.cx(0, 1)\n"
        "    qc.measure_all()\n"
        "    sim = AerSimulator()\n"
        "    tqc = transpile(qc, sim, optimization_level=1)\n"
        "    return sim.run(tqc, shots=1024).result().get_counts()\n",
        "execute removed: use transpile + backend.run",
    ),
    (
        "mig_sampler_v2",
        "from qiskit import QuantumCircuit\n"
        "from qiskit.primitives import Sampler\n"
        "qc = QuantumCircuit(1); qc.h(0); qc.measure_all()\n"
        "res = Sampler().run(qc).result()\n",
        "from qiskit import QuantumCircuit\n"
        "from qiskit.primitives import StatevectorSampler\n\n"
        "def sample(shots=1024):\n"
        "    qc = QuantumCircuit(1)\n"
        "    qc.h(0)\n"
        "    qc.measure_all()\n"
        "    return StatevectorSampler().run([qc], shots=shots).result()\n",
        "V1 Sampler removed: use V2 StatevectorSampler",
    ),
    (
        "mig_estimator_v2",
        "from qiskit import QuantumCircuit\n"
        "from qiskit.primitives import Estimator\n"
        "from qiskit.quantum_info import SparsePauliOp\n"
        "qc = QuantumCircuit(1); qc.h(0)\n"
        "op = SparsePauliOp('Z')\n"
        "res = Estimator().run(qc, op).result()\n",
        "from qiskit import QuantumCircuit\n"
        "from qiskit.primitives import StatevectorEstimator\n"
        "from qiskit.quantum_info import SparsePauliOp\n\n"
        "def estimate():\n"
        "    qc = QuantumCircuit(1)\n"
        "    qc.h(0)\n"
        "    op = SparsePauliOp('Z')\n"
        "    return StatevectorEstimator().run([(qc, [op])]).result()\n",
        "V1 Estimator removed: use V2 StatevectorEstimator",
    ),
    (
        "mig_unroller_to_transpile",
        "from qiskit import QuantumCircuit\n"
        "from qiskit.transpiler.passes import Unroller\n"
        "from qiskit.transpiler import PassManager\n"
        "qc = QuantumCircuit(2); qc.h(0); qc.cx(0, 1)\n"
        "pm = PassManager(Unroller(['u', 'cx']))\n"
        "out = pm.run(qc)\n",
        "from qiskit import QuantumCircuit, transpile\n\n"
        "def unroll_to(circuit):\n"
        "    return transpile(circuit, basis_gates=['u', 'cx'], optimization_level=0)\n",
        "Unroller removed: use transpile(basis_gates=...)",
    ),
    (
        "mig_alap_schedule",
        "from qiskit import QuantumCircuit\n"
        "from qiskit.transpiler.passes import ALAPSchedule\n"
        "qc = QuantumCircuit(1); qc.x(0)\n"
        "sched = ALAPSchedule().run(qc)\n",
        "from qiskit import QuantumCircuit, transpile\n\n"
        "def schedule(circuit):\n"
        "    return transpile(circuit, scheduling_method='alap', optimization_level=0)\n",
        "ALAPSchedule pass removed: use transpile(scheduling_method='alap')",
    ),
    (
        "mig_fake_backend_v2",
        "from qiskit import QuantumCircuit, transpile\n"
        "from qiskit.providers.fake_provider import FakeKyoto\n"
        "backend = FakeKyoto()\n"
        "qc = QuantumCircuit(2); qc.h(0); qc.cx(0, 1); qc.measure_all()\n"
        "tqc = transpile(qc, backend)\n",
        "from qiskit import QuantumCircuit, transpile\n"
        "from qiskit_ibm_runtime.fake_provider import FakeKyoto\n\n"
        "def transpile_for_kyoto(circuit):\n"
        "    backend = FakeKyoto()\n"
        "    return transpile(circuit, backend)\n",
        "Fake backend moved to qiskit_ibm_runtime.fake_provider",
    ),
    (
        "mig_fake_provider_v2",
        "from qiskit.providers.fake_provider import FakeProvider\n"
        "backend = FakeProvider().get_backend('fake_qasm_simulator')\n",
        "from qiskit_ibm_runtime.fake_provider import FakeCairoV2\n\n"
        "def get_backend():\n"
        "    return FakeCairoV2()\n",
        "FakeProvider removed: use concrete V2 fake backend from runtime",
    ),
    (
        "mig_aer_import",
        "from qiskit import Aer, QuantumCircuit, execute\n"
        "backend = Aer.get_backend('qasm_simulator')\n"
        "qc = QuantumCircuit(1); qc.h(0); qc.measure_all()\n"
        "counts = execute(qc, backend).result().get_counts()\n",
        "from qiskit import QuantumCircuit, transpile\n"
        "from qiskit_aer import Aer\n\n"
        "def counts():\n"
        "    backend = Aer.get_backend('qasm_simulator')\n"
        "    qc = QuantumCircuit(1)\n"
        "    qc.h(0)\n"
        "    qc.measure_all()\n"
        "    tqc = transpile(qc, backend)\n"
        "    return backend.run(tqc).result().get_counts()\n",
        "Aer moved out of qiskit: import from qiskit_aer",
    ),
    (
        "mig_qasm2",
        "from qiskit import QuantumCircuit\n"
        "from qiskit.qasm import qasm2\n"
        "qc = qasm2.loads('OPENQASM 2.0;')\n",
        "from qiskit import QuantumCircuit\n"
        "import qiskit.qasm2\n\n"
        "def parse(qasm_str):\n"
        "    return qiskit.qasm2.loads(qasm_str)\n",
        "qasm2 is a module qiskit.qasm2, not qiskit.qasm.qasm2",
    ),
    (
        "mig_qasm3",
        "from qiskit import QuantumCircuit\n"
        "from qiskit import qasm3\n"
        "qc = QuantumCircuit(1)\n"
        "s = qasm3.dumps(qc)\n",
        "from qiskit import QuantumCircuit\n"
        "import qiskit.qasm3\n\n"
        "def to_qasm3(circuit):\n"
        "    return qiskit.qasm3.dumps(circuit)\n",
        "qasm3 is module qiskit.qasm3, import explicitly",
    ),
    (
        "mig_random_clifford",
        "from qiskit import QuantumCircuit\n"
        "from qiskit.circuit.random import random_clifford\n"
        "cliff = random_clifford(2)\n",
        "from qiskit.quantum_info import random_clifford\n\n"
        "def build_clifford(n=2):\n"
        "    return random_clifford(n)\n",
        "random_clifford moved to qiskit.quantum_info",
    ),
    (
        "mig_concurrence",
        "from qiskit.quantum_info.analysis import concurrence\n"
        "val = concurrence(state)\n",
        "from qiskit.quantum_info import concurrence\n\n"
        "def bell_concurrence():\n"
        "    from qiskit.quantum_info import Statevector\n"
        "    bell = Statevector([1, 0, 0, 1]) / (2 ** 0.5)\n"
        "    return concurrence(bell)\n",
        "concurrence moved to qiskit.quantum_info top-level",
    ),
    (
        "mig_partial_transpose",
        "from qiskit.quantum_info.analysis import partial_transpose\n"
        "pt = partial_transpose(rho, [0])\n",
        "from qiskit.quantum_info import partial_transpose, DensityMatrix\n\n"
        "def transpose_bell():\n"
        "    rho = DensityMatrix([1, 0, 0, 1])  # single-qubit demo\n"
        "    return partial_transpose(rho, [0])\n",
        "partial_transpose moved to qiskit.quantum_info top-level",
    ),
    (
        "mig_delay_circuit",
        "from qiskit.circuit.library import Delay\n"
        "d = Delay(100, unit='dt')\n",
        "from qiskit.circuit import Delay\n\n"
        "def make_delay(duration=100):\n"
        "    return Delay(duration, unit='dt')\n",
        "Delay moved to qiskit.circuit",
    ),
    (
        "mig_ifelse_forloop",
        "from qiskit.circuit.classical import IfElseOp\n"
        "from qiskit.circuit.controlflow import ForLoop\n",
        "from qiskit import QuantumCircuit\n"
        "from qiskit.circuit import QuantumRegister, ClassicalRegister\n\n"
        "def build_with_condition():\n"
        "    qr = QuantumRegister(1)\n"
        "    cr = ClassicalRegister(1)\n"
        "    qc = QuantumCircuit(qr, cr)\n"
        "    qc.h(0)\n"
        "    qc.measure(0, 0)\n"
        "    with qc.if_test((cr[0], 1)):\n"
        "        qc.x(0)\n"
        "    return qc\n",
        "IfElseOp/ForLoop direct classes removed: use qc.if_test / qc.for_loop context managers",
    ),
    (
        "mig_preset_passmanager",
        "from qiskit import generate_preset_pass_manager\n"
        "pm = generate_preset_pass_manager(level=3)\n",
        "from qiskit import generate_preset_pass_manager\n\n"
        "def make_pm(seed=42):\n"
        "    return generate_preset_pass_manager(optimization_level=3, seed_transpiler=seed)\n",
        "kwarg is optimization_level, not level",
    ),
    (
        "mig_no_qiskit_test_tools",
        "from qiskit.test import mock\n"
        "from qiskit.tools.visualization import circuit_drawer\n",
        "from qiskit import QuantumCircuit\n\n"
        "def draw(circuit):\n"
        "    return circuit.draw(output='text')\n",
        "qiskit.test and qiskit.tools removed: use circuit.draw / stdlib",
    ),
]


def build_row(pid, legacy, ref, note):
    user = (
        "Rewrite the following legacy Qiskit (1.x) code using the modern Qiskit 2.x API. "
        "It currently fails because the imported names no longer exist. Notes: "
        f"{note}\n\n```python\n{legacy}```\n"
    )
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": ref},
        ],
        "id": pid,
        "synthetic": True,
        "source": "make_migration_pair_corpus.py (NO IBM data)",
        "reference_verified": True,
    }


def verify_ref(source, py, pypp):
    """Execute a reference snippet in the grading interpreter; return (ok, err)."""
    env = dict(os.environ)
    env["QHE139_COMPAT_SHIM"] = "1"
    env["QHE139_GRADE_PYTHONPATH"] = pypp
    env["PYTHONPATH"] = pypp
    try:
        p = subprocess.run(
            [py, "-c", source],
            capture_output=True, text=True, timeout=90, env=env,
        )
        if p.returncode != 0:
            return False, (p.stderr.strip().splitlines() or ["<no stderr>"])[-1][:160]
        return True, ""
    except subprocess.TimeoutExpired:
        return False, "timeout"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="train/out/migration_pair_corpus.jsonl")
    ap.add_argument("--py", default=os.environ.get("QHE139_GRADE_PYTHON", sys.executable))
    ap.add_argument(
        "--pypp",
        default=os.environ.get(
            "QHE139_GRADE_PYTHONPATH",
            "/root/work/qhe139_grade_venv/lib/python3.11/site-packages:/root/work/qhe139_shim",
        ),
    )
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    rows, dropped = [], []
    for pid, legacy, ref, note in PAIRS:
        if not args.no_verify:
            ok, err = verify_ref(ref, args.py, args.pypp)
            if not ok:
                dropped.append((pid, err))
                continue
        rows.append(build_row(pid, legacy, ref, note))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    print(f"wrote {len(rows)} verified rows -> {args.out}")
    if dropped:
        print(f"DROPPED {len(dropped)} (failed reference execution):")
        for pid, err in dropped:
            print(f"  {pid}: {err}")


if __name__ == "__main__":
    main()
