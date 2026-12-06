"""High level API: build an expression, check, expand, benchmark"""
from __future__ import annotations
import math
import time
from dataclasses import dataclass, field
from .circuit import Circuit, build_circuit
from .propagation import propagate, evaluate, TermLimitExceeded
from .weights import make_weights, mulberry32
from .statevector import statevector_expectation
from .formatting import format_expr, legend
from .harmonics import SHResult, sh_expand, sh_value, auto_lmax


@dataclass
class Expression:
    circ: Circuit
    obs: str
    terms: list
    peak: int
    vals: dict                 # all parameter values (trained weights and placeholder data)
    symbolic: bool
    ms: float
    sh: SHResult | None = field(default=None, repr=False)

    @property
    def params(self):
        return self.circ.params

    def text(self, **kw) -> str:
        return format_expr(self.terms, self.params, self.circ,
                           is_float=not self.symbolic, **kw)

    def latex(self, **kw) -> str:
        return format_expr(self.terms, self.params, self.circ, latex=True,
                           is_float=not self.symbolic, **kw)

    def legend(self, notation="short") -> str:
        return legend(self.circ, notation)

    def __call__(self, **overrides) -> float:
        """f evaluated with stored weights, override any parameter by keyword"""
        return evaluate(self.terms, self.params, {**self.vals, **overrides})

    def check(self, trials: int = 3, seed: int = 99) -> float:
        """Max |formula − statevector| over random parameter draws"""
        rnd, vals, err = mulberry32(seed), dict(self.vals), 0.0
        for _ in range(trials):
            for p in self.params:
                if self.symbolic or p in self.circ.data:
                    vals[p] = 2 * math.pi * rnd()
            err = max(err, abs(evaluate(self.terms, self.params, vals)
                               - statevector_expectation(self.circ, self.obs, vals)))
        return err

    def harmonics(self, lmax: int | None = None, theta="theta", phi="phi") -> SHResult:
        """Spherical harmonic expansion in the data parameters `theta`, `phi`"""
        if len(self.circ.data) != 2 or theta not in self.params or phi not in self.params:
            raise ValueError("need exactly two data parameters named theta and phi")
        iT, iP = self.params.index(theta), self.params.index(phi)
        L = max(1, min(12, lmax)) if lmax else auto_lmax(self.terms, iT)
        self.sh = sh_expand(self.terms, self.params, iT, iP, L)
        return self.sh

    def check_harmonics(self, samples: int = 30, seed: int = 77) -> float:
        """Max |series − statevector| over random points on the sphere"""
        assert self.sh is not None, "call harmonics() first"
        rnd, err = mulberry32(seed), 0.0
        for _ in range(samples):
            th, ph = math.acos(2 * rnd() - 1), 2 * math.pi * rnd()
            v = {**self.vals, "theta": th, "phi": ph}
            err = max(err, abs(sh_value(self.sh, self.params, v, th, ph)
                               - statevector_expectation(self.circ, self.obs, v)))
        return err


def build_expression(n, enc, ans, obs, repeats=1, symbolic=True, seed=1,
                     user_weights=None, limit=600_000) -> Expression:
    """entry point.  symbolic=True keeps every parameter symbolic;
    symbolic=False substitutes seeded (or user_weights) trained values"""
    circ = build_circuit(n, enc, ans, repeats)
    fixed, all_vals = make_weights(circ, seed, user_weights)
    t0 = time.perf_counter()
    terms, peak = propagate(circ, obs, {} if symbolic else fixed, limit)
    return Expression(circ, obs, terms, peak, all_vals, symbolic,
                      (time.perf_counter() - t0) * 1e3)


def benchmark(n, enc, ans, obs, max_repeats=8, symbolic=True, limit=600_000, seed=1):
    """Growth of the expression with ansatz depth.  Stops at the first limit hit"""
    rows = []
    for R in range(1, max_repeats + 1):
        circ = build_circuit(n, enc, ans, R)
        try:
            e = build_expression(n, enc, ans, obs, R, symbolic, seed, limit=limit)
            rows.append(dict(repeats=R, params=len(circ.params), gates=len(circ.gates),
                             peak=e.peak, terms=len(e.terms), ms=e.ms, status="ok"))
        except TermLimitExceeded as ex:
            rows.append(dict(repeats=R, params=len(circ.params), gates=len(circ.gates),
                             peak=ex.peak, terms=None, ms=None, status="limit hit"))
            break
    return rows
