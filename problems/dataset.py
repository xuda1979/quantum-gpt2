"""Problem set for the IBM-quantum-coding benchmark.

Each problem is a self-contained spec:
  id        stable identifier
  title     short human label
  prompt    the text handed to the model (it must write `build`)
  template  starter code shown to the model
  reference a known-correct `build` implementation (grader ground truth AND
            the self-test fixture that must score 100%)
  cases     list of arg-tuples passed to build(); [] means build()
  mode      "statevector" | "unitary" | "dist"

The model must define `build(...)` returning a qiskit.QuantumCircuit.
Correctness is judged up to global phase by grader/qcheck.py.
"""

PROBLEMS = [
    {
        "id": "bell",
        "title": "Bell pair",
        "prompt": "Write `build()` returning a 2-qubit QuantumCircuit that prepares the Bell state (|00>+|11>)/sqrt(2) starting from |00>.",
        "template": "from qiskit import QuantumCircuit\n\ndef build():\n    qc = QuantumCircuit(2)\n    # TODO\n    return qc\n",
        "reference": "from qiskit import QuantumCircuit\n\ndef build():\n    qc = QuantumCircuit(2)\n    qc.h(0)\n    qc.cx(0, 1)\n    return qc\n",
        "cases": [[]], "mode": "statevector",
    },
    {
        "id": "ghz3",
        "title": "3-qubit GHZ",
        "prompt": "Write `build()` returning a 3-qubit QuantumCircuit preparing (|000>+|111>)/sqrt(2).",
        "template": "from qiskit import QuantumCircuit\n\ndef build():\n    qc = QuantumCircuit(3)\n    return qc\n",
        "reference": "from qiskit import QuantumCircuit\n\ndef build():\n    qc = QuantumCircuit(3)\n    qc.h(0)\n    qc.cx(0, 1)\n    qc.cx(1, 2)\n    return qc\n",
        "cases": [[]], "mode": "statevector",
    },
    {
        "id": "ghz_n",
        "title": "Parametric n-qubit GHZ",
        "prompt": "Write `build(n)` returning an n-qubit QuantumCircuit preparing (|0...0>+|1...1>)/sqrt(2) for n>=2.",
        "template": "from qiskit import QuantumCircuit\n\ndef build(n):\n    qc = QuantumCircuit(n)\n    return qc\n",
        "reference": "from qiskit import QuantumCircuit\n\ndef build(n):\n    qc = QuantumCircuit(n)\n    qc.h(0)\n    for i in range(1, n):\n        qc.cx(i - 1, i)\n    return qc\n",
        "cases": [[2], [3], [5]], "mode": "statevector",
    },
    {
        "id": "uniform_super",
        "title": "Uniform superposition over n qubits",
        "prompt": "Write `build(n)` returning an n-qubit QuantumCircuit preparing the uniform superposition over all 2^n basis states.",
        "template": "from qiskit import QuantumCircuit\n\ndef build(n):\n    qc = QuantumCircuit(n)\n    return qc\n",
        "reference": "from qiskit import QuantumCircuit\n\ndef build(n):\n    qc = QuantumCircuit(n)\n    for i in range(n):\n        qc.h(i)\n    return qc\n",
        "cases": [[2], [4]], "mode": "statevector",
    },
    {
        "id": "w3",
        "title": "3-qubit W state",
        "prompt": "Write `build()` returning a 3-qubit QuantumCircuit preparing the W state (|001>+|010>+|100>)/sqrt(3).",
        "template": "from qiskit import QuantumCircuit\nimport numpy as np\n\ndef build():\n    qc = QuantumCircuit(3)\n    return qc\n",
        "reference": "from qiskit import QuantumCircuit\nimport numpy as np\n\ndef build():\n    qc = QuantumCircuit(3)\n    theta = 2 * np.arccos(1 / np.sqrt(3))\n    qc.ry(theta, 0)\n    qc.cx(0, 1)\n    qc.cry(2 * np.arccos(1 / np.sqrt(2)), 1, 2)\n    return qc\n",
        "cases": [[]], "mode": "statevector",
    },
    {
        "id": "rx_param",
        "title": "Parametric RX rotation",
        "prompt": "Write `build(theta)` returning a 1-qubit QuantumCircuit implementing RX(theta).",
        "template": "from qiskit import QuantumCircuit\nimport numpy as np\n\ndef build(theta):\n    qc = QuantumCircuit(1)\n    return qc\n",
        "reference": "from qiskit import QuantumCircuit\nimport numpy as np\n\ndef build(theta):\n    qc = QuantumCircuit(1)\n    qc.rx(theta, 0)\n    return qc\n",
        "cases": [[0.5], [1.5707963267948966], [3.0]], "mode": "unitary",
    },
    {
        "id": "swap_unitary",
        "title": "SWAP from CX gates",
        "prompt": "Write `build()` returning a 2-qubit QuantumCircuit implementing SWAP using 3 CNOT gates.",
        "template": "from qiskit import QuantumCircuit\n\ndef build():\n    qc = QuantumCircuit(2)\n    return qc\n",
        "reference": "from qiskit import QuantumCircuit\n\ndef build():\n    qc = QuantumCircuit(2)\n    qc.cx(0, 1); qc.cx(1, 0); qc.cx(0, 1)\n    return qc\n",
        "cases": [[]], "mode": "unitary",
    },
    {
        "id": "qft2",
        "title": "2-qubit QFT unitary",
        "prompt": "Write `build()` returning a 2-qubit QuantumCircuit implementing the QFT (no swaps required, no measurements) as a unitary.",
        "template": "from qiskit import QuantumCircuit\nfrom qiskit.circuit.library import QFT\n\ndef build():\n    qc = QuantumCircuit(2)\n    return qc\n",
        "reference": "from qiskit import QuantumCircuit\nfrom qiskit.circuit.library import QFT\n\ndef build():\n    return QFT(2)\n",
        "cases": [[]], "mode": "unitary",
    },
    {
        "id": "deutsch_jozsa",
        "title": "Deutsch-Jozsa oracle query",
        "prompt": "Write `build(n, balanced)` returning a QuantumCircuit with n input qubits plus one ancilla (total n+1) that applies a Deutsch-Jozsa oracle: identity on inputs if not balanced, otherwise flips the ancilla for exactly half the inputs. Use a fixed but valid balanced function, e.g. f(x)=x_0.",
        "template": "from qiskit import QuantumCircuit\n\ndef build(n, balanced):\n    qc = QuantumCircuit(n + 1)\n    return qc\n",
        "reference": "from qiskit import QuantumCircuit\n\ndef build(n, balanced):\n    qc = QuantumCircuit(n + 1)\n    if balanced:\n        qc.cx(0, n)\n    return qc\n",
        "cases": [[3, True], [3, False]], "mode": "unitary",
    },
    {
        "id": "teleport_prep",
        "title": "Teleportation: Bell resource",
        "prompt": "Write `build()` returning a 3-qubit QuantumCircuit where qubit 0 holds the state to send, and qubits 1-2 share a Bell pair (|00>+|11>)/sqrt(2) on qubits 1,2. Leave qubit 0 in |0>.",
        "template": "from qiskit import QuantumCircuit\n\ndef build():\n    qc = QuantumCircuit(3)\n    return qc\n",
        "reference": "from qiskit import QuantumCircuit\n\ndef build():\n    qc = QuantumCircuit(3)\n    qc.h(1)\n    qc.cx(1, 2)\n    return qc\n",
        "cases": [[]], "mode": "statevector",
    },
    {
        "id": "unitary_synthesis_ry",
        "title": "Two-qubit product rotation",
        "prompt": "Write `build(a, b)` returning a 2-qubit QuantumCircuit implementing RY(a) on qubit 0 tensor RY(b) on qubit 1.",
        "template": "from qiskit import QuantumCircuit\n\ndef build(a, b):\n    qc = QuantumCircuit(2)\n    return qc\n",
        "reference": "from qiskit import QuantumCircuit\n\ndef build(a, b):\n    qc = QuantumCircuit(2)\n    qc.ry(a, 0)\n    qc.ry(b, 1)\n    return qc\n",
        "cases": [[0.3, 0.7], [1.0, 2.0]], "mode": "unitary",
    },
    {
        "id": "measure_all_basis",
        "title": "Measure in X basis",
        "prompt": "Write `build()` returning a 1-qubit QuantumCircuit that measures the qubit in the X basis and stores the outcome in a classical bit. Outcome 0 must correspond to |+>.",
        "template": "from qiskit import QuantumCircuit\n\ndef build():\n    qc = QuantumCircuit(1, 1)\n    return qc\n",
        "reference": "from qiskit import QuantumCircuit\n\ndef build():\n    qc = QuantumCircuit(1, 1)\n    qc.h(0)\n    qc.measure(0, 0)\n    return qc\n",
        "cases": [[]], "mode": "dist",
    },
]


_BY_ID = {p["id"]: p for p in PROBLEMS}


def get(pid):
    return _BY_ID[pid]


def ids():
    return [p["id"] for p in PROBLEMS]
