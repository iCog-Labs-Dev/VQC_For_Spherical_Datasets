"""Seeded random trained weights"""
from __future__ import annotations
import math
from .circuit import Circuit


def mulberry32(seed: int):
    """Mulberry32 PRNG -> callable returning floats in [0,1)."""
    a = seed & 0xFFFFFFFF
    M = 0xFFFFFFFF

    def rnd():
        nonlocal a
        a = (a + 0x6D2B79F5) & M
        t = ((a ^ (a >> 15)) * (1 | a)) & M
        t = (((t + (((t ^ (t >> 7)) * (61 | t)) & M)) & M) ^ t) & M
        return ((t ^ (t >> 14)) & M) / 4294967296
    return rnd


def make_weights(circ: Circuit, seed: int = 1, user: dict | None = None):
    rnd = mulberry32(seed)
    w = {p: 2 * math.pi * rnd() for p in circ.params}
    user = user or {}
    fixed = {p: float(user.get(p, w[p])) for p in circ.trainable}
    return fixed, {**w, **fixed}
