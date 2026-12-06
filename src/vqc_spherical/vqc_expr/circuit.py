"""Circuit model: gates, helpers and flattening of encoding plus repeated ansatz"""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class Gate:
    kind: str                 # 'r' (rotation), 'cx' or 'cz'
    q: int                    # target qubit (0 based)
    axis: int = 0             # rotation axis 1=X 2=Y 3=Z   (kind == 'r')
    name: str = ""            # parameter name              (kind == 'r')
    c: int = -1               # control qubit               (cx / cz)
    data: bool = False        # True -> parameter is a data feature even inside the ansatz
    k: int = -1               # parameter id, filled in by build_circuit


def RX(q, name): return Gate("r", q, 1, name)
def RY(q, name): return Gate("r", q, 2, name)
def RZ(q, name): return Gate("r", q, 3, name)
def CNOT(c, t):  return Gate("cx", t, c=c)
def CZ(c, t):    return Gate("cz", t, c=c)


def feature_pair(q: int, data: bool = False):
    """RY(theta) then RZ(phi): encodes a point on the sphere on qubit q.
    Use data=True inside the ansatz to *re-upload* the same feature"""
    return [Gate("r", q, 2, "theta", data=data), Gate("r", q, 3, "phi", data=data)]


def entangle(n: int, ring: bool = True, kind: str = "cx"):
    """Nearest neighbour entangling layer (ring or chain) of CNOT/CZ gates"""
    m = n if (ring and n > 2) else n - 1
    return [Gate(kind, (q + 1) % n, c=q) for q in range(m)]


@dataclass
class Circuit:
    n: int
    gates: list = field(default_factory=list)    # flat, resolved gate list
    params: list = field(default_factory=list)   # parameter names; index = parameter id
    data: set = field(default_factory=set)       # names that are data (not trainable)

    @property
    def trainable(self):
        return [p for p in self.params if p not in self.data]


def build_circuit(n: int, enc, ans, repeats: int = 1) -> Circuit:
    """Flatten encoding and `repeats` copies of the ansatz into one gate list

    Gates with the same name share one parameter id
    Encoding names are data
    Ansatz gates in repeat r>1 get the suffix 'r<r>' (fresh weights per repeat),
      unless flagged data=True (the same feature is re-uploaded)"""
    circ = Circuit(n)
    idx = {}

    def pk(name):
        if name not in idx:
            idx[name] = len(circ.params)
            circ.params.append(name)
        return idx[name]

    def emit(g, suffix, is_enc):
        if g.kind == "r":
            nm = g.name if g.data else g.name + suffix
            if is_enc or g.data:
                circ.data.add(nm)
            circ.gates.append(Gate("r", g.q, g.axis, nm, data=g.data, k=pk(nm)))
        else:
            circ.gates.append(Gate(g.kind, g.q, c=g.c))

    for g in enc:
        emit(g, "", True)
    for r in range(1, repeats + 1):
        for g in ans:
            emit(g, f"r{r}" if r > 1 else "", False)
    return circ
