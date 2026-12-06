"""Heisenberg picture Pauli propagation"""
from __future__ import annotations
import math
from bisect import insort
from collections import defaultdict
from .circuit import Circuit
from .pauli import PAULI, EPS, TAB


class TermLimitExceeded(Exception):
    def __init__(self, peak):
        super().__init__(f"intermediate expansion exceeded the term limit ({peak})")
        self.peak = peak


def propagate(circ: Circuit, obs: str, fixed: dict | None = None, limit: int = 600_000):
    """Propagate observable `obs` backwards through the circuit.

    Working state: {(pauli_string, monomial): coeff}  meaning
        O_current = Σ coeff * monomial * pauli_string
    `monomial` is a sorted tuple of factor codes: 2k = cos(param k), 2k+1 = sin(param k).
    Gates are applied in REVERSE order (O -> g^† O g).  At the end <0|P|0> is 1 for
    I/Z-only strings and 0 otherwise.

    `fixed` maps parameter names to numbers, substituted immediately instead of kept
    symbolic.  Returns (terms, peak), terms = sorted [(monomial, coeff), ...]"""
    if len(obs) != circ.n:
        raise ValueError(f"observable has {len(obs)} letters but circuit has {circ.n} qubits")
    fixed = fixed or {}
    P0 = tuple(PAULI.index(c) for c in obs)
    terms = {(P0, ()): 1.0}
    peak = 1

    for g in reversed(circ.gates):
        new = defaultdict(float)

        if g.kind == "r":
            name = circ.params[g.k]
            is_fixed = name in fixed
            if is_fixed:
                cs, sn = math.cos(fixed[name]), math.sin(fixed[name])
            cc, ss = 2 * g.k, 2 * g.k + 1
            for (P, m), c in terms.items():
                a = P[g.q]
                if a == 0 or a == g.axis:          # commutes: unchanged
                    new[(P, m)] += c
                    continue
                a2, e = EPS[(a, g.axis)]           # anticommutes: splits in two
                P2 = P[:g.q] + (a2,) + P[g.q + 1:]
                if is_fixed:
                    new[(P, m)] += c * cs
                    new[(P2, m)] += e * c * sn
                else:
                    m1, m2 = list(m), list(m)
                    insort(m1, cc); insort(m2, ss)
                    new[(P, tuple(m1))] += c
                    new[(P2, tuple(m2))] += e * c
        else:                                      # CNOT/CZ: one term -> one term
            T = TAB[g.kind]
            for (P, m), c in terms.items():
                a2, b2, s = T[(P[g.c], P[g.q])]
                Pl = list(P); Pl[g.c] = a2; Pl[g.q] = b2
                new[(tuple(Pl), m)] += s * c

        terms = new
        peak = max(peak, len(terms))
        if peak > limit:
            raise TermLimitExceeded(peak)

    out = defaultdict(float)
    for (P, m), c in terms.items():
        if all(p in (0, 3) for p in P):
            out[m] += c
    result = sorted(((m, c) for m, c in out.items() if abs(c) > 1e-12), key=lambda t: t[0])
    return result, peak


def evaluate(terms, params, vals: dict) -> float:
    """Numerically evaluate Σ coeff * Π cos/sin(param) at the given parameter values"""
    total = 0.0
    for m, c in terms:
        p = c
        for code in m:
            v = vals[params[code >> 1]]
            p *= math.sin(v) if code & 1 else math.cos(v)
        total += p
    return total
