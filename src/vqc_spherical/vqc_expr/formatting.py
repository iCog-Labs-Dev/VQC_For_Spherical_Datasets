"""Turn term lists into plain text or LaTeX formulas"""
from __future__ import annotations
import re
from .circuit import Circuit

_NAME_RE = re.compile(r"^([a-z]+)(\d+)(?:_(\d+))?(?:r(\d+))?$")


def weight_index(circ: Circuit):
    """w_1, w_2, ... numbering of trainable parameters in order of appearance"""
    return {p: i + 1 for i, p in enumerate(circ.trainable)}


def _factor(p, sin, latex, notation, widx):
    fn = "sin" if sin else "cos"
    if p in ("theta", "phi"):
        if latex:
            return f"\\{fn} \\" + ("theta" if p == "theta" else "varphi")
        return f"{fn}({'θ' if p == 'theta' else 'φ'})"
    w = widx.get(p)
    if notation == "short" and w is not None:            # c3 / s3
        return f"{'s' if sin else 'c'}_{{{w}}}" if latex else f"{'s' if sin else 'c'}{w}"
    nm = p
    if notation != "names" and w is not None:            # cos(w3)
        nm = f"w_{{{w}}}" if latex else f"w{w}"
    elif latex:                                          # ry1_2r3 -> \mathrm{ry}_{1,2}^{(3)}
        r = _NAME_RE.match(p)
        nm = (f"\\mathrm{{{r[1]}}}_{{{r[2]}{',' + r[3] if r[3] else ''}}}"
              f"{'^{(' + r[4] + ')}' if r[4] else ''}") if r else \
             f"\\mathrm{{{p.replace('_', chr(92) + '_')}}}"
    return f"\\{fn}\\,{nm}" if latex else f"{fn}({nm})"


def _num(c, is_float):
    if is_float:
        return f"{abs(c):.6g}"
    return f"{abs(round(c)) if abs(c - round(c)) < 1e-9 else abs(c):g}"


def format_expr(terms, params, circ: Circuit | None = None, latex: bool = False,
                max_terms: int | None = None, is_float: bool = False,
                notation: str = "short") -> str:
    """notation: 'short' (c_k, s_k) | 'idx' (cos w_k) | 'names' (cos ry1_1)"""
    widx = weight_index(circ) if circ else {}
    joiner = " " if latex else "*"
    N = len(terms) if max_terms is None else min(len(terms), max_terms)
    s = ""
    for m, c in terms[:N]:
        body = joiner.join(_factor(params[code >> 1], code & 1, latex, notation, widx)
                           for code in m)
        if is_float or abs(abs(c) - 1) > 1e-9 or not m:
            piece = _num(c, is_float) + (joiner + body if body else "")
        else:
            piece = body
        s += (" - " if c < 0 else (" + " if s else "")) + piece
    s = re.sub(r"^ - ", "-", s) or "0"
    return s + (f" + … ({len(terms) - N} more terms)" if N < len(terms) else "")


def legend(circ: Circuit, notation: str = "short") -> str:
    """Explains the c_k / w_k symbols used by format_expr"""
    if notation == "names":
        return ""
    head = "c_k = cos w_k, s_k = sin w_k.  " if notation == "short" else ""
    return head + "Weights: " + ", ".join(f"w{i} = {p}" for p, i in weight_index(circ).items())
