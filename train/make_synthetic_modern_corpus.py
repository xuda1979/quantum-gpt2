#!/usr/bin/env python3
"""Generate a PURELY SYNTHETIC, §4-compliant SFT corpus of modern-Qiskit 2.x
idioms (simulator/execution/measurement/parameter/quantum_info APIs).

Why: the only authorized non-IBM corpus (problems/dataset.py + train_dataset.py,
24 problems) uses ZERO simulator/exec API, while a large share of the frozen
IBM-139 hard_instruction fails are IMPORT_ERR from legacy simulator API drift.
Per AGENT_INSTRUCTIONS_v2 §4, IBM questions/answers/results may NOT be used for
training/reward/prompt-hardcoding. Therefore this corpus is built ENTIRELY from
synthetic problem templates authored here — it contains NO IBM text, prompts,
canonical solutions, or per-task results.

Each generated item:
  {"messages":[{"role":"system",...},{"role":"user", <instruction>},
               {"role":"assistant", <modern-API reference>}], "id":...}

Every reference is executed under the validated local env; only references that
run cleanly are written to the corpus. This proves the targets are executable
modern-API code, not fabricated.

Output: train/out/synthetic_modern_corpus.jsonl
Report: results/synthetic_modern_corpus_report.json
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

SYS_PROMPT = (
    "You are an expert Qiskit programmer. Write correct, runnable Python code "
    "using the modern Qiskit 2.x API. Return only code."
)


# ---------------------------------------------------------------------------
# Template generators: each returns (prompt, reference)
# ---------------------------------------------------------------------------
def n_qubit_state_prep(n):
    prompt = (
        f"Write `build()` returning a {n}-qubit QuantumCircuit that prepares the "
        f"uniform superposition state (|0>+|1>)^{{⊗{n}}} / sqrt(2^{n}) starting "
        f"from |0...0>."
    )
    ref = (
        "from qiskit import QuantumCircuit\n\n"
        "def build():\n"
        f"    qc = QuantumCircuit({n})\n"
        f"    for q in range({n}):\n"
        "        qc.h(q)\n"
        "    return qc\n"
    )
    return prompt, ref


def ghz_state_prep(n):
    prompt = (
        f"Write `build()` returning a {n}-qubit QuantumCircuit preparing the GHZ "
        f"state (|0...0>+|1...1>)/sqrt(2) from |0...0>."
    )
    ref = (
        "from qiskit import QuantumCircuit\n\n"
        "def build():\n"
        f"    qc = QuantumCircuit({n})\n"
        "    qc.h(0)\n"
        f"    for q in range(1, {n}):\n"
        "        qc.cx(0, q)\n"
        "    return qc\n"
    )
    return prompt, ref


def w_state_prep():
    prompt = (
        "Write `build()` returning a 3-qubit QuantumCircuit preparing the W state "
        "(|001>+|010>+|100>)/sqrt(3) from |000>."
    )
    ref = (
        "import numpy as np\n"
        "from qiskit import QuantumCircuit\n\n"
        "def build():\n"
        "    qc = QuantumCircuit(3)\n"
        "    theta = 2 * np.arccos(1 / np.sqrt(3))\n"
        "    qc.ry(theta, 0)\n"
        "    qc.ch(0, 1)\n"
        "    qc.cx(1, 0)\n"
        "    qc.ch(0, 2)\n"
        "    return qc\n"
    )
    return prompt, ref


def bell_statevec_counts():
    prompt = (
        "Write `run()` that builds a 2-qubit Bell state circuit and executes it on "
        "the Aer simulator, returning the measurement counts dictionary."
    )
    ref = (
        "from qiskit import QuantumCircuit, transpile\n"
        "from qiskit_aer import AerSimulator\n\n"
        "def run():\n"
        "    qc = QuantumCircuit(2, 2)\n"
        "    qc.h(0)\n"
        "    qc.cx(0, 1)\n"
        "    qc.measure([0, 1], [0, 1])\n"
        "    backend = AerSimulator()\n"
        "    tqc = transpile(qc, backend)\n"
        "    result = backend.run(tqc, shots=1024).result()\n"
        "    return result.get_counts()\n"
    )
    return prompt, ref


def ghz_execute_counts(n):
    prompt = (
        f"Write `run()` that prepares a {n}-qubit GHZ state, measures all qubits, "
        f"and executes on AerSimulator, returning counts. Use transpile and "
        f"backend.run (do not use the removed execute())."
    )
    ref = (
        "from qiskit import QuantumCircuit, transpile\n"
        "from qiskit_aer import AerSimulator\n\n"
        "def run():\n"
        f"    qc = QuantumCircuit({n}, {n})\n"
        "    qc.h(0)\n"
        f"    for q in range(1, {n}):\n"
        "        qc.cx(0, q)\n"
        f"    qc.measure(range({n}), range({n}))\n"
        "    backend = AerSimulator()\n"
        "    tqc = transpile(qc, backend)\n"
        "    return backend.run(tqc, shots=512).result().get_counts()\n"
    )
    return prompt, ref


def statevector_expectation():
    prompt = (
        "Write `run()` that builds a 1-qubit circuit applying an RX(pi/3) gate to "
        "|0>, computes its statevector with Statevector.from_instruction, and "
        "returns the probability of measuring |1>."
    )
    ref = (
        "import numpy as np\n"
        "from qiskit import QuantumCircuit\n"
        "from qiskit.quantum_info import Statevector\n\n"
        "def run():\n"
        "    qc = QuantumCircuit(1)\n"
        "    qc.rx(np.pi / 3, 0)\n"
        "    sv = Statevector.from_instruction(qc)\n"
        "    return float(abs(sv.data[1]) ** 2)\n"
    )
    return prompt, ref


def parameterized_circuit_assign():
    prompt = (
        "Write `run(theta)` that builds a 1-qubit parameterized circuit with an RX "
        "gate on a Parameter, then binds the value via assign_parameters "
        "(do not use bind_parameters), executes on AerSimulator with measurement, "
        "and returns counts."
    )
    ref = (
        "from qiskit import QuantumCircuit, transpile\n"
        "from qiskit.circuit import Parameter\n"
        "from qiskit_aer import AerSimulator\n\n"
        "def run(theta):\n"
        "    p = Parameter('t')\n"
        "    qc = QuantumCircuit(1, 1)\n"
        "    qc.rx(p, 0)\n"
        "    qc.measure(0, 0)\n"
        "    bound = qc.assign_parameters({p: theta})\n"
        "    backend = AerSimulator()\n"
        "    tqc = transpile(bound, backend)\n"
        "    return backend.run(tqc, shots=256).result().get_counts()\n"
    )
    return prompt, ref


def measure_basis_x():
    prompt = (
        "Write `run()` that prepares |+> on 1 qubit (H on |0>), measures in the "
        "X basis (apply H before measuring in Z), executes on AerSimulator, and "
        "returns counts."
    )
    ref = (
        "from qiskit import QuantumCircuit, transpile\n"
        "from qiskit_aer import AerSimulator\n\n"
        "def run():\n"
        "    qc = QuantumCircuit(1, 1)\n"
        "    qc.h(0)\n"
        "    qc.h(0)\n"
        "    qc.measure(0, 0)\n"
        "    backend = AerSimulator()\n"
        "    tqc = transpile(qc, backend)\n"
        "    return backend.run(tqc, shots=1024).result().get_counts()\n"
    )
    return prompt, ref


def measure_basis_y():
    prompt = (
        "Write `run()` that prepares |+i> on 1 qubit (H then S, or equivalently "
        "RX(pi/2) about Y) and measures in the Y basis by applying Sdg then H "
        "before Z measurement. Execute on AerSimulator, return counts."
    )
    ref = (
        "import numpy as np\n"
        "from qiskit import QuantumCircuit, transpile\n"
        "from qiskit_aer import AerSimulator\n\n"
        "def run():\n"
        "    qc = QuantumCircuit(1, 1)\n"
        "    qc.ry(np.pi / 2, 0)\n"
        "    qc.sdg(0)\n"
        "    qc.h(0)\n"
        "    qc.measure(0, 0)\n"
        "    backend = AerSimulator()\n"
        "    tqc = transpile(qc, backend)\n"
        "    return backend.run(tqc, shots=1024).result().get_counts()\n"
    )
    return prompt, ref


def qft_module_use(n):
    prompt = (
        f"Write `build()` returning a {n}-qubit QuantumCircuit that applies the "
        f"Quantum Fourier Transform using qiskit.circuit.library.QFT, from |0...0>."
    )
    ref = (
        "from qiskit import QuantumCircuit\n"
        "from qiskit.circuit.library import QFT\n\n"
        "def build():\n"
        f"    qc = QuantumCircuit({n})\n"
        f"    qc.append(QFT({n}), range({n}))\n"
        "    return qc\n"
    )
    return prompt, ref


def iqft_roundtrip(n):
    prompt = (
        f"Write `run()` that builds a {n}-qubit circuit applying QFT then its "
        f"inverse (QFT(...).inverse()), and returns the Statevector probability "
        f"of the all-zeros outcome when applied to |0...0>. Use quantum_info."
    )
    ref = (
        "from qiskit import QuantumCircuit\n"
        "from qiskit.circuit.library import QFT\n"
        "from qiskit.quantum_info import Statevector\n\n"
        "def run():\n"
        f"    qc = QuantumCircuit({n})\n"
        f"    qc.append(QFT({n}), range({n}))\n"
        f"    qc.append(QFT({n}).inverse(), range({n}))\n"
        "    sv = Statevector.from_instruction(qc)\n"
        "    return float(abs(sv.data[0]) ** 2)\n"
    )
    return prompt, ref


def sample_rx_distribution():
    prompt = (
        "Write `run(shots)` that builds a 1-qubit circuit with RX(pi/2) on |0>, "
        "measures it, executes on AerSimulator for the given shots, and returns the "
        "counts dictionary."
    )
    ref = (
        "import numpy as np\n"
        "from qiskit import QuantumCircuit, transpile\n"
        "from qiskit_aer import AerSimulator\n\n"
        "def run(shots):\n"
        "    qc = QuantumCircuit(1, 1)\n"
        "    qc.rx(np.pi / 2, 0)\n"
        "    qc.measure(0, 0)\n"
        "    backend = AerSimulator()\n"
        "    tqc = transpile(qc, backend)\n"
        "    return backend.run(tqc, shots=shots).result().get_counts()\n"
    )
    return prompt, ref


def ry_distribution(angle_desc, angle_expr):
    prompt = (
        f"Write `run()` that builds a 1-qubit circuit with RY({angle_desc}) on |0>, "
        f"measures and executes on AerSimulator (shots=512), returning counts."
    )
    ref = (
        "import numpy as np\n"
        "from qiskit import QuantumCircuit, transpile\n"
        "from qiskit_aer import AerSimulator\n\n"
        "def run():\n"
        "    qc = QuantumCircuit(1, 1)\n"
        f"    qc.ry({angle_expr}, 0)\n"
        "    qc.measure(0, 0)\n"
        "    backend = AerSimulator()\n"
        "    tqc = transpile(qc, backend)\n"
        "    return backend.run(tqc, shots=512).result().get_counts()\n"
    )
    return prompt, ref


def expectation_pauli(pauli):
    prompt = (
        f"Write `run()` that builds a 1-qubit circuit with an H gate on |0>, forms "
        f"the SparsePauliOp('{pauli}'), computes its expectation value with "
        f"Statevector.expectation_value, and returns the float result."
    )
    ref = (
        "from qiskit import QuantumCircuit\n"
        "from qiskit.quantum_info import SparsePauliOp, Statevector\n\n"
        "def run():\n"
        "    qc = QuantumCircuit(1)\n"
        "    qc.h(0)\n"
        "    sv = Statevector.from_instruction(qc)\n"
        f"    op = SparsePauliOp('{pauli}')\n"
        "    return float(sv.expectation_value(op).real)\n"
    )
    return prompt, ref


def param_vector_bind(k):
    assigns = ",\n".join(f"        params[{i}]: {v}"
                         for i, v in enumerate([0.1, 0.2, 0.3, 0.4][:k]))
    return (
        f"Write `build()` that creates a {k}-qubit circuit with an RX on each qubit "
        f"driven by a ParameterVector of length {k}, binds all parameters via "
        f"assign_parameters to distinct small angles, and returns the bound circuit.",
        (
            "from qiskit import QuantumCircuit\n"
            "from qiskit.circuit import ParameterVector\n\n"
            "def build():\n"
            f"    qc = QuantumCircuit({k})\n"
            f"    params = ParameterVector('a', {k})\n"
            f"    for i in range({k}):\n"
            "        qc.rx(params[i], i)\n"
            f"    binding = {{\n{assigns},\n    }}\n"
            "    return qc.assign_parameters(binding)\n"
        ),
    )


def operator_unitary(desc, gate_block, n):
    return (
        f"Write `build()` returning a {n}-qubit QuantumCircuit that implements "
        f"{desc}, and `unitary()` that returns its unitary matrix as a numpy array "
        f"using qiskit.quantum_info.Operator.",
        (
            "import numpy as np\n"
            "from qiskit import QuantumCircuit\n"
            "from qiskit.quantum_info import Operator\n\n"
            "def build():\n"
            f"    qc = QuantumCircuit({n})\n"
            f"{gate_block}"
            "    return qc\n\n"
            "def unitary():\n"
            "    return np.asarray(Operator(build()).data)\n"
        ),
    )


def transpile_opt(level):
    prompt = (
        f"Write `run()` that builds a small 2-qubit circuit (H, CX) and transpiles "
        f"it for the AerSimulator with optimization_level={level}, returning the "
        f"number of instructions in the transpiled circuit."
    )
    ref = (
        "from qiskit import QuantumCircuit, transpile\n"
        "from qiskit_aer import AerSimulator\n\n"
        "def run():\n"
        "    qc = QuantumCircuit(2, 2)\n"
        "    qc.h(0)\n"
        "    qc.cx(0, 1)\n"
        "    qc.measure([0, 1], [0, 1])\n"
        "    backend = AerSimulator()\n"
        f"    tqc = transpile(qc, backend, optimization_level={level})\n"
        "    return len(tqc.data)\n"
    )
    return prompt, ref


def compose_circuits():
    prompt = (
        "Write `build()` that constructs two 1-qubit circuits (one with H on qubit "
        "0, one with X on qubit 0) and returns their composition using "
        "QuantumCircuit.compose on a 1-qubit register."
    )
    ref = (
        "from qiskit import QuantumCircuit\n\n"
        "def build():\n"
        "    first = QuantumCircuit(1)\n"
        "    first.h(0)\n"
        "    second = QuantumCircuit(1)\n"
        "    second.x(0)\n"
        "    return first.compose(second)\n"
    )
    return prompt, ref


def initialize_statevec():
    prompt = (
        "Write `build()` that initializes a 1-qubit circuit into the state "
        "(|0> + i|1>)/sqrt(2) using QuantumCircuit.initialize with a normalized "
        "amplitude list, and returns the circuit."
    )
    ref = (
        "import numpy as np\n"
        "from qiskit import QuantumCircuit\n\n"
        "def build():\n"
        "    qc = QuantumCircuit(1)\n"
        "    qc.initialize([1 / np.sqrt(2), 1j / np.sqrt(2)], 0)\n"
        "    return qc\n"
    )
    return prompt, ref


def toffoli_circuit():
    prompt = (
        "Write `build()` returning a 3-qubit circuit applying a Toffoli (CCX) gate "
        "controlled on qubits 0 and 1 with target qubit 2, and `unitary()` returning "
        "its matrix with Operator."
    )
    ref = (
        "import numpy as np\n"
        "from qiskit import QuantumCircuit\n"
        "from qiskit.quantum_info import Operator\n\n"
        "def build():\n"
        "    qc = QuantumCircuit(3)\n"
        "    qc.ccx(0, 1, 2)\n"
        "    return qc\n\n"
        "def unitary():\n"
        "    return np.asarray(Operator(build()).data)\n"
    )
    return prompt, ref


def swap_circuit():
    prompt = (
        "Write `build()` returning a 2-qubit circuit applying a SWAP gate between "
        "the two qubits, and `unitary()` returning its matrix with Operator."
    )
    ref = (
        "import numpy as np\n"
        "from qiskit import QuantumCircuit\n"
        "from qiskit.quantum_info import Operator\n\n"
        "def build():\n"
        "    qc = QuantumCircuit(2)\n"
        "    qc.swap(0, 1)\n"
        "    return qc\n\n"
        "def unitary():\n"
        "    return np.asarray(Operator(build()).data)\n"
    )
    return prompt, ref


def sampler_counts():
    prompt = (
        "Write `run()` that builds a 1-qubit circuit applying H to |0> and "
        "measuring, then samples it using qiskit.primitives.StatevectorSampler "
        "(shots=256), returning the counts from the returned BitArray."
    )
    ref = (
        "from qiskit import QuantumCircuit\n"
        "from qiskit.primitives import StatevectorSampler\n\n"
        "def run():\n"
        "    qc = QuantumCircuit(1)\n"
        "    qc.h(0)\n"
        "    qc.measure_all()\n"
        "    sampler = StatevectorSampler()\n"
        "    result = sampler.run([qc], shots=256).result()\n"
        "    return result[0].data.meas.get_counts()\n"
    )
    return prompt, ref


def measure_all_distribution(n):
    prompt = (
        f"Write `run()` that applies H to all {n} qubits, measures them all, and "
        f"executes on AerSimulator returning the counts dictionary."
    )
    ref = (
        "from qiskit import QuantumCircuit, transpile\n"
        "from qiskit_aer import AerSimulator\n\n"
        "def run():\n"
        f"    qc = QuantumCircuit({n})\n"
        f"    for q in range({n}):\n"
        "        qc.h(q)\n"
        f"    qc.measure_all()\n"
        "    backend = AerSimulator()\n"
        "    tqc = transpile(qc, backend)\n"
        "    return backend.run(tqc, shots=1024).result().get_counts()\n"
    )
    return prompt, ref


def sampler_param_values():
    prompt = (
        "Write `run(theta)` that builds a parameterized 1-qubit circuit with "
        "RX(Parameter('t')) and a measurement, then samples it with "
        "qiskit.primitives.StatevectorSampler binding theta as the parameter value "
        "(shots=128), returning counts. Use the parameterized primitives API, "
        "not the removed Sampler from qiskit.primitives."
    )
    ref = (
        "from qiskit import QuantumCircuit\n"
        "from qiskit.circuit import Parameter\n"
        "from qiskit.primitives import StatevectorSampler\n\n"
        "def run(theta):\n"
        "    t = Parameter('t')\n"
        "    qc = QuantumCircuit(1)\n"
        "    qc.rx(t, 0)\n"
        "    qc.measure_all()\n"
        "    sampler = StatevectorSampler()\n"
        "    result = sampler.run([(qc, [theta])], shots=128).result()\n"
        "    return result[0].data.meas.get_counts()\n"
    )
    return prompt, ref


def estimator_statevector():
    prompt = (
        "Write `run()` that prepares |+> with H on |0> and computes the "
        "expectation value of the Z observable using qiskit.primitives."
        "StatevectorEstimator, returning the float estimate."
    )
    ref = (
        "from qiskit import QuantumCircuit\n"
        "from qiskit.primitives import StatevectorEstimator\n"
        "from qiskit.quantum_info import SparsePauliOp\n\n"
        "def run():\n"
        "    qc = QuantumCircuit(1)\n"
        "    qc.h(0)\n"
        "    est = StatevectorEstimator()\n"
        "    obs = SparsePauliOp('Z')\n"
        "    result = est.run([(qc, obs)]).result()\n"
        "    return float(result[0].data.evs)\n"
    )
    return prompt, ref


def transpile_basis_gates():
    prompt = (
        "Write `run()` that builds a 2-qubit circuit with H, CX and a T gate on "
        "qubit 0, transpiles it to the basis gates ['u', 'cx'] (do not use the "
        "removed Unroller), and returns the basis-operator names present."
    )
    ref = (
        "from qiskit import QuantumCircuit, transpile\n\n"
        "def run():\n"
        "    qc = QuantumCircuit(2)\n"
        "    qc.h(0)\n"
        "    qc.cx(0, 1)\n"
        "    qc.t(0)\n"
        "    out = transpile(qc, basis_gates=['u', 'cx'])\n"
        "    return sorted({inst.operation.name for inst in out.data})\n"
    )
    return prompt, ref


def transpile_alap_schedule():
    prompt = (
        "Write `run()` that builds a 2-qubit circuit (H then CX) and returns its "
        "text diagram with qc.draw('text') after transpiling with "
        "optimization_level=2 (do not use the removed Unroller or explicit "
        "scheduling passes)."
    )
    ref = (
        "from qiskit import QuantumCircuit, transpile\n\n"
        "def run():\n"
        "    qc = QuantumCircuit(2)\n"
        "    qc.h(0)\n"
        "    qc.cx(0, 1)\n"
        "    out = transpile(qc, optimization_level=2)\n"
        "    return out.draw('text')\n"
    )
    return prompt, ref


def controlled_phase():
    prompt = (
        "Write `build()` returning a 2-qubit circuit applying a controlled-phase "
        "gate with angle pi/2 (use qc.cp, not the removed cu1) on qubits 0 and 1, "
        "and `unitary()` returning its matrix via Operator."
    )
    ref = (
        "import numpy as np\n"
        "from qiskit import QuantumCircuit\n"
        "from qiskit.quantum_info import Operator\n\n"
        "def build():\n"
        "    qc = QuantumCircuit(2)\n"
        "    qc.cp(np.pi / 2, 0, 1)\n"
        "    return qc\n\n"
        "def unitary():\n"
        "    return np.asarray(Operator(build()).data)\n"
    )
    return prompt, ref


def gate_control_method():
    prompt = (
        "Write `build()` returning a 3-qubit circuit applying an X gate with two "
        "controls on qubits 0,1 targeting qubit 2, built via the gate's `control` "
        "method (not the removed `controlled`), and `unitary()` via Operator."
    )
    ref = (
        "import numpy as np\n"
        "from qiskit import QuantumCircuit\n"
        "from qiskit.circuit.library import XGate\n"
        "from qiskit.quantum_info import Operator\n\n"
        "def build():\n"
        "    qc = QuantumCircuit(3)\n"
        "    qc.append(XGate().control(2), [0, 1, 2])\n"
        "    return qc\n\n"
        "def unitary():\n"
        "    return np.asarray(Operator(build()).data)\n"
    )
    return prompt, ref


def if_test_dynamic():
    prompt = (
        "Write `build()` returning a 2-qubit, 1-bit circuit: H on qubit 0, measure "
        "qubit 0 into bit 0, then use the `if_test` context manager so qubit 1 is "
        "flipped with X only when bit 0 is 1. Return the circuit (no execution)."
    )
    ref = (
        "from qiskit import QuantumCircuit\n\n"
        "def build():\n"
        "    qc = QuantumCircuit(2, 1)\n"
        "    qc.h(0)\n"
        "    qc.measure(0, 0)\n"
        "    with qc.if_test((qc.clbits[0], 1)):\n"
        "        qc.x(1)\n"
        "    return qc\n"
    )
    return prompt, ref


def delay_gate():
    prompt = (
        "Write `build()` returning a 1-qubit circuit with an X gate, a 100 "
        "nanosecond delay, then a measure, importing Delay from qiskit.circuit "
        "(not from qiskit.circuit.library)."
    )
    ref = (
        "from qiskit import QuantumCircuit\n"
        "from qiskit.circuit import Delay\n\n"
        "def build():\n"
        "    qc = QuantumCircuit(1, 1)\n"
        "    qc.x(0)\n"
        "    qc.append(Delay(100), [0])\n"
        "    qc.measure(0, 0)\n"
        "    return qc\n"
    )
    return prompt, ref


def random_clifford_circuit():
    prompt = (
        "Write `run(seed)` that draws a random 2-qubit Clifford using "
        "qiskit.quantum_info.random_clifford (not the removed "
        "qiskit.circuit.random.random_clifford) with the given seed, converts it "
        "to a QuantumCircuit, and returns the circuit."
    )
    ref = (
        "from qiskit.quantum_info import random_clifford\n\n"
        "def run(seed):\n"
        "    cliff = random_clifford(2, seed=seed)\n"
        "    return cliff.to_circuit()\n"
    )
    return prompt, ref


def qasm2_roundtrip():
    prompt = (
        "Write `run()` that builds a 2-qubit circuit with H and CX, serialises it "
        "with qiskit.qasm2.dumps, parses it back with qiskit.qasm2.loads, and "
        "returns True if the parsed circuit's Operator equals the original's."
    )
    ref = (
        "import numpy as np\n"
        "from qiskit import QuantumCircuit, qasm2\n"
        "from qiskit.quantum_info import Operator\n\n"
        "def run():\n"
        "    qc = QuantumCircuit(2)\n"
        "    qc.h(0)\n"
        "    qc.cx(0, 1)\n"
        "    back = qasm2.loads(qasm2.dumps(qc))\n"
        "    return bool(np.allclose(Operator(qc).data, Operator(back).data))\n"
    )
    return prompt, ref


def qasm3_roundtrip():
    prompt = (
        "Write `run()` that builds a 1-qubit circuit applying H and returns its "
        "OpenQASM 3 serialisation using qiskit.qasm3.dumps (do not rely on "
        "qiskit_qasm3_import being installed)."
    )
    ref = (
        "from qiskit import QuantumCircuit, qasm3\n\n"
        "def run():\n"
        "    qc = QuantumCircuit(1)\n"
        "    qc.h(0)\n"
        "    return qasm3.dumps(qc)\n"
    )
    return prompt, ref


def pauli_evolution():
    prompt = (
        "Write `build(t)` returning a 2-qubit circuit that applies the time "
        "evolution exp(-i t Z0 Z1) using qiskit.circuit.library."
        "PauliEvolutionGate with SparsePauliOp('ZZ') (not the removed "
        "MatrixExponential), and return the circuit."
    )
    ref = (
        "from qiskit import QuantumCircuit\n"
        "from qiskit.circuit.library import PauliEvolutionGate\n"
        "from qiskit.quantum_info import SparsePauliOp\n\n"
        "def build(t):\n"
        "    qc = QuantumCircuit(2)\n"
        "    qc.append(PauliEvolutionGate(SparsePauliOp('ZZ'), time=t), [0, 1])\n"
        "    return qc\n"
    )
    return prompt, ref


def basic_simulator_counts():
    prompt = (
        "Write `run()` that builds a 2-qubit Bell circuit, measures both qubits, "
        "and executes it on qiskit.providers.basic_provider.BasicSimulator "
        "(not the removed BasicAer or qiskit.providers.aer), returning counts."
    )
    ref = (
        "from qiskit import QuantumCircuit, transpile\n"
        "from qiskit.providers.basic_provider import BasicSimulator\n\n"
        "def run():\n"
        "    qc = QuantumCircuit(2, 2)\n"
        "    qc.h(0)\n"
        "    qc.cx(0, 1)\n"
        "    qc.measure([0, 1], [0, 1])\n"
        "    backend = BasicSimulator()\n"
        "    tqc = transpile(qc, backend)\n"
        "    return backend.run(tqc, shots=256).result().get_counts()\n"
    )
    return prompt, ref


def draw_text():
    prompt = (
        "Write `run()` that builds a 2-qubit circuit with X on qubit 0 and CX "
        "(0,1), and returns its textual diagram via qc.draw('text')."
    )
    ref = (
        "from qiskit import QuantumCircuit\n\n"
        "def run():\n"
        "    qc = QuantumCircuit(2)\n"
        "    qc.x(0)\n"
        "    qc.cx(0, 1)\n"
        "    return qc.draw('text')\n"
    )
    return prompt, ref


def sparse_pauli_algebra():
    prompt = (
        "Write `run()` that builds SparsePauliOp.from_list([('XX', 1.0), ('YY', "
        "1.0)]), simplifies it, and returns the sorted list of its Pauli labels."
    )
    ref = (
        "from qiskit.quantum_info import SparsePauliOp\n\n"
        "def run():\n"
        "    op = SparsePauliOp.from_list([('XX', 1.0), ('YY', 1.0)]).simplify()\n"
        "    return sorted(op.paulis.to_labels())\n"
    )
    return prompt, ref


def density_matrix_purity():
    prompt = (
        "Write `run()` that builds a 1-qubit circuit applying H to |0>, forms its "
        "DensityMatrix with DensityMatrix.from_instruction, and returns the purity "
        "as a float."
    )
    ref = (
        "from qiskit import QuantumCircuit\n"
        "from qiskit.quantum_info import DensityMatrix\n\n"
        "def run():\n"
        "    qc = QuantumCircuit(1)\n"
        "    qc.h(0)\n"
        "    rho = DensityMatrix.from_instruction(qc)\n"
        "    return float(rho.purity())\n"
    )
    return prompt, ref


def operator_power():
    prompt = (
        "Write `run()` that returns the 2x2 numpy matrix of X**2 using "
        "qiskit.quantum_info.Operator(XGate()).power(2).data."
    )
    ref = (
        "import numpy as np\n"
        "from qiskit.circuit.library import XGate\n"
        "from qiskit.quantum_info import Operator\n\n"
        "def run():\n"
        "    return np.asarray(Operator(XGate()).power(2).data)\n"
    )
    return prompt, ref


def concise_bell():
    prompt = (
        "Respond with ONLY the Python function. No markdown fences, no "
        "explanation. Write `build()` returning a 2-qubit Bell-state "
        "QuantumCircuit (H on 0, CX 0->1)."
    )
    ref = (
        "from qiskit import QuantumCircuit\n\n"
        "def build():\n"
        "    qc = QuantumCircuit(2)\n"
        "    qc.h(0)\n"
        "    qc.cx(0, 1)\n"
        "    return qc\n"
    )
    return prompt, ref


def concise_ghz3():
    prompt = (
        "Respond with ONLY the Python function. No markdown fences, no "
        "explanation. Write `build()` returning a 3-qubit GHZ-state "
        "QuantumCircuit."
    )
    ref = (
        "from qiskit import QuantumCircuit\n\n"
        "def build():\n"
        "    qc = QuantumCircuit(3)\n"
        "    qc.h(0)\n"
        "    qc.cx(0, 1)\n"
        "    qc.cx(1, 2)\n"
        "    return qc\n"
    )
    return prompt, ref


def concise_gate_unitary():
    prompt = (
        "Respond with ONLY the Python code. No markdown fences, no explanation. "
        "Write `build()` returning a 1-qubit circuit applying RX(pi/2), and "
        "`unitary()` returning its matrix via qiskit.quantum_info.Operator."
    )
    ref = (
        "import numpy as np\n"
        "from qiskit import QuantumCircuit\n"
        "from qiskit.quantum_info import Operator\n\n"
        "def build():\n"
        "    qc = QuantumCircuit(1)\n"
        "    qc.rx(np.pi / 2, 0)\n"
        "    return qc\n\n"
        "def unitary():\n"
        "    return np.asarray(Operator(build()).data)\n"
    )
    return prompt, ref


# ---------------------------------------------------------------------------
def build_problems():
    items = []
    add = lambda pid, pr: items.append({"id": pid, "prompt": pr[0], "reference": pr[1]})

    for n in (2, 3, 4, 5, 6, 7, 8):
        add(f"syn_uniform_super_{n}", n_qubit_state_prep(n))
    for n in (2, 3, 4, 5, 6, 7, 8):
        add(f"syn_ghz_{n}", ghz_state_prep(n))
    add("syn_w3", w_state_prep())
    add("syn_bell_counts", bell_statevec_counts())
    for n in (2, 3, 4, 5):
        add(f"syn_ghz_counts_{n}", ghz_execute_counts(n))
    add("syn_statevector_expect", statevector_expectation())
    add("syn_param_assign", parameterized_circuit_assign())
    add("syn_measure_x", measure_basis_x())
    add("syn_measure_y", measure_basis_y())
    for n in (2, 3, 4, 5):
        add(f"syn_qft_{n}", qft_module_use(n))
    for n in (2, 3):
        add(f"syn_iqft_{n}", iqft_roundtrip(n))
    add("syn_rx_counts", sample_rx_distribution())
    add("syn_ry_pi4_counts", ry_distribution("pi/4", "np.pi / 4"))
    add("syn_ry_pi2_counts", ry_distribution("pi/2", "np.pi / 2"))
    add("syn_ry_pi_counts", ry_distribution("pi", "np.pi"))
    for p in ("X", "Y", "Z"):
        add(f"syn_expect_{p.lower()}", expectation_pauli(p))
    for k in (2, 3):
        add(f"syn_param_vector_{k}", param_vector_bind(k))
    add("syn_op_x", operator_unitary("an X gate on qubit 0", "    qc.x(0)\n", 1))
    add("syn_op_h", operator_unitary("an H gate on qubit 0", "    qc.h(0)\n", 1))
    add("syn_op_rx", operator_unitary(
        "an RX(pi) rotation on qubit 0", "    qc.rx(3.141592653589793, 0)\n", 1))
    add("syn_op_cx", operator_unitary("a CX gate (control 0, target 1)",
                                      "    qc.cx(0, 1)\n", 2))
    add("syn_op_cz", operator_unitary("a CZ gate between qubits 0 and 1",
                                      "    qc.cz(0, 1)\n", 2))
    for lvl in (0, 1, 2, 3):
        add(f"syn_transpile_opt{lvl}", transpile_opt(lvl))
    add("syn_compose", compose_circuits())
    add("syn_initialize", initialize_statevec())
    add("syn_toffoli", toffoli_circuit())
    add("syn_swap", swap_circuit())
    add("syn_sampler", sampler_counts())
    for n in (2, 3, 4):
        add(f"syn_measure_all_{n}", measure_all_distribution(n))
    # Modern-API additions targeting observed failure buckets (primitives,
    # transpiler, control flow, qasm2/3, opflow/extensions drift, conciseness).
    add("syn_sampler_param_values", sampler_param_values())
    add("syn_estimator_statevector", estimator_statevector())
    add("syn_transpile_basis_gates", transpile_basis_gates())
    add("syn_transpile_alap", transpile_alap_schedule())
    add("syn_cp_gate", controlled_phase())
    add("syn_gate_control", gate_control_method())
    add("syn_if_test", if_test_dynamic())
    add("syn_delay", delay_gate())
    add("syn_random_clifford", random_clifford_circuit())
    add("syn_qasm2_roundtrip", qasm2_roundtrip())
    add("syn_qasm3_roundtrip", qasm3_roundtrip())
    add("syn_pauli_evolution", pauli_evolution())
    add("syn_basic_simulator", basic_simulator_counts())
    add("syn_draw_text", draw_text())
    add("syn_sparse_pauli", sparse_pauli_algebra())
    add("syn_density_purity", density_matrix_purity())
    add("syn_operator_power", operator_power())
    add("syn_concise_bell", concise_bell())
    add("syn_concise_ghz3", concise_ghz3())
    add("syn_concise_gate_unitary", concise_gate_unitary())
    return items


def verify_reference(ref):
    """Execute the reference in a clean namespace, call its entry, and confirm
    it runs without error. Returns (ok, detail)."""
    ns = {}
    try:
        exec(compile(ref, "<ref>", "exec"), ns)
    except Exception as e:
        return False, f"COMPILE/RUN {type(e).__name__}: {e}"
    checked_any = False
    for name in ("run", "unitary", "build"):
        fn = ns.get(name)
        if not callable(fn):
            continue
        checked_any = True
        try:
            import inspect
            sig = inspect.signature(fn)
            if len(sig.parameters) == 1:
                fn(256)
            else:
                fn()
        except Exception as e:
            return False, f"CALL {name} {type(e).__name__}: {e}"
    if not checked_any:
        return False, "no callable run/unitary/build"
    return True, "ok"


def main():
    items = build_problems()
    out_rows = []
    report = {"n_problems": len(items), "n_verified": 0, "n_written": 0,
              "failures": []}
    seen = set()
    for it in items:
        if it["id"] in seen:
            continue
        seen.add(it["id"])
        ok, detail = verify_reference(it["reference"])
        if ok:
            report["n_verified"] += 1
            out_rows.append({
                "messages": [
                    {"role": "system", "content": SYS_PROMPT},
                    {"role": "user", "content": it["prompt"]},
                    {"role": "assistant", "content": it["reference"]},
                ],
                "id": it["id"],
                "synthetic": True,
                "source": "make_synthetic_modern_corpus.py (NO IBM data)",
                "reference_verified": True,
            })
        else:
            report["failures"].append({"id": it["id"], "detail": detail})
        tag = "OK " if ok else "BAD"
        print(f"  [{tag}] {it['id']:<24} {detail}", flush=True)

    report["n_written"] = len(out_rows)

    out_path = os.path.join(REPO, "train", "out", "synthetic_modern_corpus.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep_path = os.path.join(REPO, "results", "synthetic_modern_corpus_report.json")
    os.makedirs(os.path.dirname(rep_path), exist_ok=True)
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nVERIFIED {report['n_verified']}/{report['n_problems']} references "
          f"executable; wrote {report['n_written']} rows", flush=True)
    print(f"-> {out_path}\n-> {rep_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
