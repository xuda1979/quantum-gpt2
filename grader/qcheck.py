"""Verification kernels for the IBM-quantum benchmark grader.

All comparisons are up to global phase, which is the physically meaningful
equivalence for state preparation and unitary synthesis tasks.
"""
import numpy as np
from qiskit.quantum_info import Statevector, Operator


def _strip(circ):
    c = circ.copy()
    c.remove_final_measurements(inplace=True)
    return c


def _global_phase_equiv(a, b, atol=1e-6):
    a = np.asarray(a, dtype=complex).ravel()
    b = np.asarray(b, dtype=complex).ravel()
    if a.shape != b.shape:
        return False
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return na < 1e-12 and nb < 1e-12
    a, b = a / na, b / nb
    # find phase maximizing overlap
    overlap = np.vdot(a, b)
    if abs(overlap) < 1e-12:
        return False
    a_rot = a * (overlap / abs(overlap))
    return np.allclose(a_rot, b, atol=atol)


def statevector_equiv(circ_a, circ_b, atol=1e-6):
    """Compare two state-preparation circuits on |0...0>, up to global phase."""
    sa = Statevector(_strip(circ_a)).data
    sb = Statevector(_strip(circ_b)).data
    return _global_phase_equiv(sa, sb, atol=atol)


def unitary_equiv(circ_a, circ_b, atol=1e-6):
    """Compare two circuits as unitaries (full operator), up to global phase."""
    ua = Operator(_strip(circ_a)).data
    ub = Operator(_strip(circ_b)).data
    return _global_phase_equiv(ua, ub, atol=atol)


def bitstring_dist_equiv(circ_a, circ_b, atol=1e-6):
    """Compare measurement-outcome distributions (qubit order respected)."""
    sa = np.abs(Statevector(_strip(circ_a)).data) ** 2
    sb = np.abs(Statevector(_strip(circ_b)).data) ** 2
    return sa.shape == sb.shape and np.allclose(sa, sb, atol=atol)
