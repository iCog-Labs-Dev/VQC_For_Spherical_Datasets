"""Spherical harmonic expansion  f(θ,φ) = Σ a_lm Y_lm(θ,φ)  of an expression"""
from __future__ import annotations
import math
from collections import defaultdict
from dataclasses import dataclass
import numpy as np
from .propagation import evaluate


def leg_norm(L: int, x):
    """Orthonormalised associated Legendre values P[l][m](x), vectorised over x.

    Real harmonics:  Y_l0 = P_l0;  Y_lm = √2 P_l|m| cos(|m|φ) (m>0);
                     Y_lm = √2 P_l|m| sin(|m|φ) (m<0).   (no Condon–Shortley phase)"""
    x = np.asarray(x, float)
    s = np.sqrt(np.maximum(0, 1 - x * x))
    P = [[None] * (l + 1) for l in range(L + 1)]
    P[0][0] = np.full_like(x, math.sqrt(1 / (4 * math.pi)))
    for m in range(1, L + 1):
        P[m][m] = math.sqrt((2 * m + 1) / (2 * m)) * s * P[m - 1][m - 1]
    for m in range(L):
        P[m + 1][m] = math.sqrt(2 * m + 3) * x * P[m][m]
    for m in range(L + 1):
        for l in range(m + 2, L + 1):
            a = math.sqrt((4 * l * l - 1) / (l * l - m * m))
            b = math.sqrt(((l - 1) ** 2 - m * m) / (4 * (l - 1) ** 2 - 1))
            P[l][m] = a * (x * P[l - 1][m] - b * P[l - 2][m])
    return P


@dataclass
class SHResult:
    L: int
    coefs: dict      # (l, m) -> list[(monomial, coeff)] : a_lm as a formula in the weights


def auto_lmax(terms, i_theta: int, cap: int = 12) -> int:
    """Highest power of cos θ / sin θ in any term (exact truncation degree)"""
    L = 1
    for m, _ in terms:
        L = max(L, sum(1 for code in m if code >> 1 == i_theta))
    return max(1, min(cap, L))


def sh_expand(terms, params, i_theta: int, i_phi: int, L: int,
              n_theta: int = 80, n_phi: int = 72) -> SHResult:
    """Project f onto real spherical harmonics up to degree L.

    Each term is coeff·W(weights)·cos^a θ sin^b θ·cos^c φ sin^d φ.  Group by (a,b,c,d):
        a_lm = Σ_groups [θ-integral] · [φ-integral] · W-polynomial.
    θ: Gauss–Legendre (exact, polynomial in cosθ/sinθ).  φ: trapezoid (exact for trig
    polynomials).  Weight polynomials stay symbolic."""
    cth, sth, cph, sph = 2 * i_theta, 2 * i_theta + 1, 2 * i_phi, 2 * i_phi + 1
    groups = {}
    for m, c in terms:
        a = b = cc = d = 0
        w = []
        for code in m:
            if code == cth: a += 1
            elif code == sth: b += 1
            elif code == cph: cc += 1
            elif code == sph: d += 1
            else: w.append(code)
        g = groups.setdefault((a, b, cc, d), defaultdict(float))
        g[tuple(w)] += c

    x, wq = np.polynomial.legendre.leggauss(n_theta)
    th = math.pi / 2 * (1 + x)                    # map [-1,1] -> [0,π]
    wt = wq * math.pi / 2 * np.sin(th)            # includes the sinθ Jacobian
    Pn = leg_norm(L, np.cos(th))
    ph = 2 * math.pi * np.arange(n_phi) / n_phi
    t_cache, p_cache = {}, {}

    def t_int(a, b, l, m):
        k = (a, b, l, m)
        if k not in t_cache:
            t_cache[k] = float(np.sum(wt * np.cos(th) ** a * np.sin(th) ** b * Pn[l][m]))
        return t_cache[k]

    def p_int(c, d, m):
        k = (c, d, m)
        if k not in p_cache:
            am = abs(m)
            y = 1.0 if m == 0 else math.sqrt(2) * (np.cos(am * ph) if m > 0 else np.sin(am * ph))
            p_cache[k] = float(np.sum(np.cos(ph) ** c * np.sin(ph) ** d * y) * 2 * math.pi / n_phi)
        return p_cache[k]

    coefs = {}
    for l in range(L + 1):
        for m in range(-l, l + 1):
            acc = defaultdict(float)
            for (a, b, c, d), ws in groups.items():
                v = t_int(a, b, l, abs(m)) * p_int(c, d, m)
                if abs(v) < 1e-13:
                    continue
                for w, coef in ws.items():
                    acc[w] += coef * v
            lst = sorted(((w, v) for w, v in acc.items() if abs(v) > 1e-10), key=lambda t: t[0])
            if lst:
                coefs[(l, m)] = lst
    return SHResult(L, coefs)


def sh_value(res: SHResult, params, vals, theta: float, phi: float) -> float:
    """Evaluate the (truncated) harmonic series at (theta, phi)"""
    P = leg_norm(res.L, [math.cos(theta)])
    f = 0.0
    for (l, m), lst in res.coefs.items():
        y = float(P[l][abs(m)][0])
        if m > 0: y *= math.sqrt(2) * math.cos(m * phi)
        elif m < 0: y *= math.sqrt(2) * math.sin(-m * phi)
        f += evaluate(lst, params, vals) * y
    return f


def sh_complex_coefs(res: SHResult, params, vals):
    """Numeric complex-basis (Condon–Shortley) coefficients from the real ones:
        a_lm = (-1)^m/√2 (A_cos − i A_sin),   a_l,-m = (-1)^m conj(a_lm)"""
    out = {}
    for l in range(res.L + 1):
        for m in range(0, l + 1):
            A = evaluate(res.coefs.get((l, m), []), params, vals)
            if m == 0:
                out[(l, 0)] = complex(A)
                continue
            B = evaluate(res.coefs.get((l, -m), []), params, vals)
            a = (-1) ** m / math.sqrt(2) * (A - 1j * B)
            out[(l, m)] = a
            out[(l, -m)] = (-1) ** m * a.conjugate()
    return out
