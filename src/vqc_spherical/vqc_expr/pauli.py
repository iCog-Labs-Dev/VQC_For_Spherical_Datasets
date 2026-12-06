"""Pauli algebra: how Clifford gates and rotations act on Pauli strings.

Paulis are ints: 0=I, 1=X, 2=Y, 3=Z.  A Pauli string on n qubits is a tuple of n ints.
"""
PAULI = "IXYZ"

# Conjugating P by a rotation about axis g (P anticommutes with g):
#     R_g(t)^† P R_g(t) = cos(t) * P + e * sin(t) * P2
# EPS[(P, g)] = (P2, e).   e.g. R_Z^† X R_Z = cos(t) X - sin(t) Y.
EPS = {(1, 2): (3, +1), (2, 3): (1, +1), (3, 1): (2, +1),
       (2, 1): (3, -1), (3, 2): (1, -1), (1, 3): (2, -1)}

# Hadamard conjugation: H P H = s * P'   ->  HG[P] = (P', s)
HG = {0: (0, 1), 1: (3, 1), 2: (2, -1), 3: (1, 1)}


def to_pauli(x: int, z: int) -> int:
    """(x-bit, z-bit) -> Pauli int:  (0,0)=I (1,0)=X (1,1)=Y (0,1)=Z"""
    return (2 if z else 1) if x else (3 if z else 0)


def cnot_action(a: int, b: int):
    """CNOT^† (a ⊗ b) CNOT for control Pauli a, target Pauli b -> (a', b', sign)

    Binary-symplectic rules:  X_c -> X_c X_t ,  Z_t -> Z_c Z_t."""
    xc, zc = int(a in (1, 2)), int(a in (2, 3))
    xt, zt = int(b in (1, 2)), int(b in (2, 3))
    sign = -1 if (xc & zt & (xt ^ zc ^ 1)) else 1
    return to_pauli(xc, zc ^ zt), to_pauli(xt ^ xc, zt), sign


def cz_action(a: int, b: int):
    """CZ = (I⊗H) CNOT (I⊗H): conjugate the target by H, apply CNOT, H again"""
    b1, s1 = HG[b]
    a2, b2, s2 = cnot_action(a, b1)
    b3, s3 = HG[b2]
    return a2, b3, s1 * s2 * s3


# Precomputed 4x4 lookup tables
TAB = {"cx": {(a, b): cnot_action(a, b) for a in range(4) for b in range(4)},
       "cz": {(a, b): cz_action(a, b) for a in range(4) for b in range(4)}}
