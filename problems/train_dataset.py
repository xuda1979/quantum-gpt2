"""Training-only problem set for the IBM-quantum benchmark.

Disjoint from `problems.dataset.PROBLEMS` (the 12 graded/acceptance problems).
The acceptance set is holdout: it must never appear in training, otherwise the
dev score cannot measure generalisation.

Same schema as `problems.dataset` so the same grader kernels apply:
  id, title, prompt, template, reference, cases, mode
"""
from qiskit import QuantumCircuit

PROBLEMS = [
    {
        "id": "tr_bell_psi_minus",
        "title": "Bell (|01>-|10>)/sqrt(2)",
        "prompt": "Write `build()` returning a 2-qubit QuantumCircuit that prepares (|01>-|10>)/sqrt(2) starting from |00>.",
        "template": "from qiskit import QuantumCircuit\n\ndef build():\n    qc = QuantumCircuit(2)\n    return qc\n",
        "reference": "from qiskit import QuantumCircuit\n\ndef build():\n    qc = QuantumCircuit(2)\n    qc.x(1)\n    qc.h(0)\n    qc.cx(0, 1)\n    qc.z(0)\n    return qc\n",
        "cases": [[]], "mode": "statevector",
    },
    {
        "id": "tr_bell_phi_minus",
        "title": "Bell (|00>-|11>)/sqrt(2)",
        "prompt": "Write `build()` returning a 2-qubit QuantumCircuit that prepares (|00>-|11>)/sqrt(2) starting from |00>.",
        "template": "from qiskit import QuantumCircuit\n\ndef build():\n    qc = QuantumCircuit(2)\n    return qc\n",
        "reference": "from qiskit import QuantumCircuit\n\ndef build():\n    qc = QuantumCircuit(2)\n    qc.h(0)\n    qc.cx(0, 1)\n    qc.z(0)\n    return qc\n",
        "cases": [[]], "mode": "statevector",
    },
    {
        "id": "tr_ghz4",
        "title": "GHZ on 4 qubits",
        "prompt": "Write `build()` returning a 4-qubit QuantumCircuit that prepares (|0000>+|1111>)/sqrt(2) starting from |0000>.",
        "template": "from qiskit import QuantumCircuit\n\ndef build():\n    qc = QuantumCircuit(4)\n    return qc\n",
        "reference": "from qiskit import QuantumCircuit\n\ndef build():\n    qc = QuantumCircuit(4)\n    qc.h(0)\n    for i in range(3):\n        qc.cx(i, i + 1)\n    return qc\n",
        "cases": [[]], "mode": "statevector",
    },
    {
        "id": "tr_ghz_n",
        "title": "GHZ on n qubits (n given)",
        "prompt": "Write `build(n)` returning an n-qubit QuantumCircuit that prepares (|0...0>+|1...1>)/sqrt(2) starting from all-zero.",
        "template": "from qiskit import QuantumCircuit\n\ndef build(n):\n    qc = QuantumCircuit(n)\n    return qc\n",
        "reference": "from qiskit import QuantumCircuit\n\ndef build(n):\n    qc = QuantumCircuit(n)\n    qc.h(0)\n    for i in range(n - 1):\n        qc.cx(i, i + 1)\n    return qc\n",
        "cases": [[2], [3], [5]], "mode": "statevector",
    },
    {
        "id": "tr_uniform_super_n",
        "title": "Uniform superposition on n qubits",
        "prompt": "Write `build(n)` returning an n-qubit QuantumCircuit that prepares the uniform superposition of all 2**n basis states starting from all-zero.",
        "template": "from qiskit import QuantumCircuit\n\ndef build(n):\n    qc = QuantumCircuit(n)\n    return qc\n",
        "reference": "from qiskit import QuantumCircuit\n\ndef build(n):\n    qc = QuantumCircuit(n)\n    for i in range(n):\n        qc.h(i)\n    return qc\n",
        "cases": [[2], [3], [5]], "mode": "statevector",
    },
    {
        "id": "tr_w4",
        "title": "W state on 4 qubits",
        "prompt": "Write `build()` returning a 4-qubit QuantumCircuit that prepares the W state (|0001>+|0010>+|0100>+|1000>)/2 starting from |0000>.",
        "template": "from qiskit import QuantumCircuit\n\ndef build():\n    qc = QuantumCircuit(4)\n    return qc\n",
        "reference": (
            "from qiskit import QuantumCircuit\n"
            "from math import acos, sqrt\n\n"
            "def build():\n"
            "    qc = QuantumCircuit(4)\n"
            "    n = 4\n"
            "    qc.ry(2 * acos(sqrt((n - 1) / n)), 0)\n"
            "    for k in range(1, n):\n"
            "        theta = 2 * acos(sqrt((n - 1 - k) / (n - k)))\n"
            "        qc.cry(theta, k - 1, k)\n"
            "        for j in range(k - 1):\n"
            "            qc.cx(j, k)\n"
            "    return qc\n"
        ),
        "cases": [[]], "mode": "statevector",
    },
    {
        "id": "tr_rx_param",
        "title": "RX(a) on one qubit",
        "prompt": "Write `build(a)` returning a 1-qubit QuantumCircuit implementing the rotation RX(a) starting from |0>.",
        "template": "from qiskit import QuantumCircuit\n\ndef build(a):\n    qc = QuantumCircuit(1)\n    return qc\n",
        "reference": "from qiskit import QuantumCircuit\n\ndef build(a):\n    qc = QuantumCircuit(1)\n    qc.rx(a, 0)\n    return qc\n",
        "cases": [[0.3], [1.1], [-2.0]], "mode": "statevector",
    },
    {
        "id": "tr_rz_tensor3",
        "title": "RZ(a) x RZ(b) x RZ(c)",
        "prompt": "Write `build(a, b, c)` returning a 3-qubit QuantumCircuit implementing RZ(a) on qubit 0 tensor RZ(b) on qubit 1 tensor RZ(c) on qubit 2.",
        "template": "from qiskit import QuantumCircuit\n\ndef build(a, b, c):\n    qc = QuantumCircuit(3)\n    return qc\n",
        "reference": "from qiskit import QuantumCircuit\n\ndef build(a, b, c):\n    qc = QuantumCircuit(3)\n    qc.rz(a, 0)\n    qc.rz(b, 1)\n    qc.rz(c, 2)\n    return qc\n",
        "cases": [[0.5, -1.0, 2.0], [1.0, 0.0, -0.5]], "mode": "unitary",
    },
    {
        "id": "tr_swap01_unitary",
        "title": "SWAP(0,1) on 3 qubits",
        "prompt": "Write `build()` returning a 3-qubit QuantumCircuit implementing the SWAP gate between qubit 0 and qubit 1, leaving qubit 2 unchanged.",
        "template": "from qiskit import QuantumCircuit\n\ndef build():\n    qc = QuantumCircuit(3)\n    return qc\n",
        "reference": "from qiskit import QuantumCircuit\n\ndef build():\n    qc = QuantumCircuit(3)\n    qc.swap(0, 1)\n    return qc\n",
        "cases": [[]], "mode": "unitary",
    },
    {
        "id": "tr_cz_unitary",
        "title": "CZ on 2 qubits",
        "prompt": "Write `build()` returning a 2-qubit QuantumCircuit implementing the controlled-Z (CZ) gate.",
        "template": "from qiskit import QuantumCircuit\n\ndef build():\n    qc = QuantumCircuit(2)\n    return qc\n",
        "reference": "from qiskit import QuantumCircuit\n\ndef build():\n    qc = QuantumCircuit(2)\n    qc.cz(0, 1)\n    return qc\n",
        "cases": [[]], "mode": "unitary",
    },
    {
        "id": "tr_qft3",
        "title": "3-qubit QFT",
        "prompt": "Write `build()` returning a 3-qubit QuantumCircuit implementing the Quantum Fourier Transform (QFT) on 3 qubits, without measurement and without the final bit-reversal swaps.",
        "template": "from qiskit import QuantumCircuit\nfrom math import pi\n\ndef build():\n    qc = QuantumCircuit(3)\n    return qc\n",
        "reference": (
            "from qiskit import QuantumCircuit\n"
            "from math import pi\n\n"
            "def build():\n"
            "    qc = QuantumCircuit(3)\n"
            "    qc.h(2)\n"
            "    qc.cp(pi / 2, 1, 2)\n"
            "    qc.cp(pi / 4, 0, 2)\n"
            "    qc.h(1)\n"
            "    qc.cp(pi / 2, 0, 1)\n"
            "    qc.h(0)\n"
            "    return qc\n"
        ),
        "cases": [[]], "mode": "unitary",
    },
    {
        "id": "tr_measure_y_basis",
        "title": "Measure one qubit in the Y basis",
        "prompt": "Write `build()` returning a 1-qubit QuantumCircuit that measures the qubit in the Y basis and stores the outcome in a classical bit. Outcome 0 must correspond to |+i> = (|0>+i|1>)/sqrt(2).",
        "template": "from qiskit import QuantumCircuit\n\ndef build():\n    qc = QuantumCircuit(1, 1)\n    return qc\n",
        "reference": "from qiskit import QuantumCircuit\n\ndef build():\n    qc = QuantumCircuit(1, 1)\n    qc.sdg(0)\n    qc.h(0)\n    qc.measure(0, 0)\n    return qc\n",
        "cases": [[]], "mode": "dist",
    },
]

_BY_ID = {p["id"]: p for p in PROBLEMS}


def get(pid):
    return _BY_ID[pid]


def ids():
    return [p["id"] for p in PROBLEMS]
