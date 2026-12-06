"""Brute force statevector simulator, used only to verify the analytical formula"""
from __future__ import annotations
import math
import numpy as np
from .circuit import Circuit

_P = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]),
      np.array([[1, 0], [0, -1]])]


def _rot(axis: int, t: float):
    c, s = math.cos(t / 2), math.sin(t / 2)
    return {1: np.array([[c, -1j * s], [-1j * s, c]]),
            2: np.array([[c, -s], [s, c]]),
            3: np.array([[c - 1j * s, 0], [0, c + 1j * s]])}[axis]


def statevector_expectation(circ: Circuit, obs: str, vals: dict) -> float:
    """<0|U† O U|0> by direct simulation (qubit 0 = first tensor axis)."""
    n = circ.n
    psi = np.zeros((2,) * n, complex)
    psi[(0,) * n] = 1
    for g in circ.gates:
        if g.kind == "r":
            M = _rot(g.axis, vals[circ.params[g.k]])
            psi = np.moveaxis(np.tensordot(M, psi, axes=([1], [g.q])), 0, g.q)
        else:
            sl = [slice(None)] * n
            sl[g.c] = 1
            if g.kind == "cz":
                sl[g.q] = 1
                psi[tuple(sl)] *= -1
            else:
                sub = psi[tuple(sl)]
                ax = g.q - (1 if g.q > g.c else 0)
                sub[...] = np.flip(sub, axis=ax).copy()
    phi = psi
    for q, ch in enumerate(obs):
        phi = np.moveaxis(np.tensordot(_P["IXYZ".index(ch)], phi, axes=([1], [q])), 0, q)
    return float(np.vdot(psi, phi).real)
