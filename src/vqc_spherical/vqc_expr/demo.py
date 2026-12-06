"""Demo:  python -m vqc_expr"""
from . import (build_expression, benchmark, feature_pair, entangle, RY, RZ,
               sh_complex_coefs)


def main():
    n = 3
    enc = feature_pair(0)                                   # RY(θ) RZ(φ) on q1
    ans = ([RY(q, f"ry{q+1}_1") for q in range(n)] + entangle(n, ring=True)
           + [RZ(q, f"rz{q+1}_1") for q in range(n)])
    obs = "ZII"

    e = build_expression(n, enc, ans, obs, repeats=1, symbolic=True)
    print(f"[symbolic] terms={len(e.terms)} peak={e.peak} time={e.ms:.1f} ms "
          f"err vs statevector={e.check():.1e}")
    print("f =", e.text(max_terms=6))
    print(e.legend())

    e = build_expression(n, enc, ans, obs, repeats=2, symbolic=False, seed=1)
    print(f"\n[fixed weights, 2 repeats] terms={len(e.terms)} err={e.check():.1e}")
    print("f =", e.text())
    print(f"f(θ=0.3, φ=1.2) = {e(theta=0.3, phi=1.2):.8f}")

    sh = e.harmonics()
    print(f"\n[spherical harmonics] l<={sh.L}, nonzero a_lm={len(sh.coefs)}, "
          f"max err={e.check_harmonics():.1e}")
    for (l, m), c in sorted(sh_complex_coefs(sh, e.params, e.vals).items())[:5]:
        print(f"  a({l},{m:+d}) = {c:.5f}")

    print("\n[benchmark]  repeats  params  gates  peak  terms  ms")
    for r in benchmark(n, enc, ans, obs, max_repeats=4):
        print(f"  {r['repeats']:>14} {r['params']:>7} {r['gates']:>6} {r['peak']:>5} "
              f"{r['terms']} {r['ms']:.1f}")


if __name__ == "__main__":
    main()
