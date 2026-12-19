"""Benchmark 15 bang cho sticky-lab. Chay: python3 benchmarks/bench_sticky.py"""
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sticky_lab.core import *  # noqa: F401,F403

rng = np.random.default_rng(20261220)
N = 300_000


def head(title):
    print(f"\n## {title}")


def lie(b):
    return lambda x, h, rng: lie_step(
        x, h, lambda z: np.full_like(z, float(b)),
        lambda z: np.ones_like(z), rng=rng)


# 1 -------------------------------------------------------------------------
head("1. Buoc dinh chinh xac (Alg 1) so luat giai tich mu_t / mat do bulk")
print("y     h      wall MC  wall exact | E[e^-X] MC  exact | E[X] MC  exact | KS")
for y, h in [(0, 1), (0.5, 1), (1, 0.25), (2, 4), (0, 0.01), (0.5, 0.01)]:
    x = simulate(exact_step, y, h, h, N, rng)
    grid = np.quantile(x, np.linspace(0.02, 0.98, 25))
    ks = max(abs(float(np.mean(x <= g)) - cdf(h, float(g), y)) for g in grid)
    print(f"{y:<5} {h:<6} {wall_fraction(x):.4f}   {wall_prob(h, y):.4f}     | "
          f"{np.mean(np.exp(-x)):.4f}      {expected(lambda s: np.exp(-s), h, y):.4f} | "
          f"{x.mean():.4f}   {expected(lambda s: s, h, y):.4f} | {ks:.4f}")

# 2 -------------------------------------------------------------------------
head("2. Bat bien theo buoc: 1 buoc lon = nhieu buoc nho (Chapman-Kolmogorov)")
print("cach chia        wall     E[e^-X]  E[X]    (exact wall "
      f"{wall_prob(1.0, 0.5):.4f})")
for steps in (1, 4, 16, 100, 1000):
    x = simulate(exact_step, 0.5, 1.0, 1.0 / steps, N, rng)
    print(f"{steps:>5} buoc       {wall_fraction(x):.4f}   "
          f"{np.mean(np.exp(-x)):.4f}   {x.mean():.4f}")

# 3 -------------------------------------------------------------------------
head("3. Ablation: bo kiem tra cham tuong / phan xa / kep / hap thu (y=0.5, T=1)")
print("phuong phap          h=1 wall   h=1/16 wall   exact "
      f"{wall_prob(1.0, 0.5):.4f}")
for name, st in [("exact Alg1", exact_step),
                 ("khong bridge test", no_contact_test_step),
                 ("phan xa |W|", reflected_step),
                 ("kep max(W,0)", clipped_step),
                 ("hap thu Dirichlet", absorbing_step)]:
    row = []
    for h in (1.0, 1 / 16):
        x = simulate(st, 0.5, 1.0, h, N, rng)
        row.append(wall_fraction(x))
    print(f"{name:<20} {row[0]:.4f}     {row[1]:.4f}")

# 4 -------------------------------------------------------------------------
head("4. Gioi han beta: beta->0 phan xa, beta->inf hap thu; wall theo beta")
print("beta     wall MC (y=1,T=1)  exact    contact erfc="
      f"{contact_prob(1.0, 1.0):.4f}")
for beta in (0.001, 0.05, 0.2, 1.0, 5.0, 100.0):
    x = simulate(exact_step, 1.0, 1.0, 1.0, N, rng, beta=beta)
    print(f"{beta:<8} {wall_fraction(x):.4f}             "
          f"{wall_prob(1.0, 1.0, beta=beta):.4f}")

# 5 -------------------------------------------------------------------------
head("5. Roi tuong: 1-mu_h(0) ~ sqrt(4Dh/pi)/beta; J-HC lambda(0) ti le sqrt(pi/6)")
print("h          1-mu_h(0)   xap xi sqrt   lambda_JHC(0)  ti le   sqrt(pi/6)="
      f"{math.sqrt(math.pi/6):.4f}")
for h in (1e-2, 1e-3, 1e-4, 1e-5):
    leave = 1.0 - wall_prob(h, 0.0)
    lam = float(jhc_lambda(0.0, h))
    print(f"{h:<10} {leave:.6f}    {math.sqrt(4*h/math.pi):.6f}      "
          f"{lam:.6f}       {lam/leave:.4f}")

# 6 -------------------------------------------------------------------------
head("6. J-HC so exact: sai so xac suat tuong theo h (T=1), doc xuoi log-log")
for y in (0.0, 0.5):
    hs, errs = [], []
    print(f"-- xuat phat y={y}, exact wall {wall_prob(1.0, y):.4f}")
    for k in range(2, 13):
        h = 2.0**-k
        x = simulate(jhc_step, y, 1.0, h, 200_000, rng)
        err = wall_fraction(x) - wall_prob(1.0, y)
        hs.append(h); errs.append(abs(err))
        print(f"   h=2^-{k:<3} wall {wall_fraction(x):.4f}  sai so {err:+.4f}")
    keep = [e > 0.0025 for e in errs]
    print(f"   doc xuoi (sai so > 0.0025): "
          f"{fit_slope([h for h, kk in zip(hs, keep) if kk], [e for e, kk in zip(errs, keep) if kk]):.2f}")

# 7 -------------------------------------------------------------------------
head("7. J-HC ham mu truot: sai so E[e^-X] va E[X] (y=0) — bac ~1")
exact_exp = expected(lambda s: np.exp(-s), 1.0, 0.0)
exact_mean = expected(lambda s: s, 1.0, 0.0)
hs, e1, e2 = [], [], []
for k in range(2, 10):
    h = 2.0**-k
    x = simulate(jhc_step, 0.0, 1.0, h, 200_000, rng)
    hs.append(h)
    e1.append(abs(float(np.mean(np.exp(-x))) - exact_exp))
    e2.append(abs(float(x.mean()) - exact_mean))
    print(f"h=2^-{k:<3} |sai E[e^-X]| {e1[-1]:.4f}   |sai E[X]| {e2[-1]:.4f}")
print(f"doc xuoi E[e^-X] {fit_slope(hs[:6], e1[:6]):.2f}, E[X] {fit_slope(hs[:6], e2[:6]):.2f}")

# 8 -------------------------------------------------------------------------
head("8. Drift hang so: Alg 3 chinh xac mot buoc so Lie splitting (T=1, y=0)")
for b in (-1.0, 1.0, -2.0):
    ref = simulate(exact_step_drift, 0.0, 1.0, 1.0, N, rng, b=b)
    rw, re_ = wall_fraction(ref), float(np.mean(np.exp(-ref)))
    hs, errs = [], []
    print(f"-- b={b:+.0f}: Alg3 wall {rw:.4f} E[e^-X] {re_:.4f}")
    for k in range(2, 9):
        h = 2.0**-k
        x = simulate(lie(b), 0.0, 1.0, h, 200_000, rng)
        err = wall_fraction(x) - rw
        hs.append(h); errs.append(abs(err))
        print(f"   Lie h=2^-{k:<3} wall {wall_fraction(x):.4f} sai so {err:+.4f}")
    keep = [e > 0.0025 for e in errs]
    print(f"   doc xuoi tuong Lie: "
          f"{fit_slope([h for h, kk in zip(hs, keep) if kk], [e for e, kk in zip(errs, keep) if kk]):.2f}")

# 9 -------------------------------------------------------------------------
head("9. Ham kiem tra tuong thich: b=2, phi=e^-x (tuong thich) so b=-1 (khong)")
for b in (2.0, -1.0):
    ref = simulate(exact_step_drift, 0.5, 1.0, 1.0, N, rng, b=b)
    re_ = float(np.mean(np.exp(-ref)))
    hs, errs = [], []
    for k in range(2, 9):
        h = 2.0**-k
        x = simulate(lie(b), 0.5, 1.0, h, 200_000, rng)
        hs.append(h); errs.append(abs(float(np.mean(np.exp(-x))) - re_))
    keep = [e > 0.0015 for e in errs]
    print(f"b={b:+.0f}: sai so E[e^-X] " +
          " ".join(f"{e:.4f}" for e in errs) +
          f" | doc xuoi {fit_slope([h for h, kk in zip(hs, keep) if kk], [e for e, kk in zip(errs, keep) if kk]):.2f}")

# 10 ------------------------------------------------------------------------
head("10. Beta nho: bac tuong Lie suy giam khi h > beta^2/D (b=-1, y=0)")
for beta in (1.0, 0.1, 0.01):
    ref = simulate(exact_step_drift, 0.0, 1.0, 1.0, N, rng, b=-1.0, beta=beta)
    rw = wall_fraction(ref)
    lie_b = lambda x, h, rng, beta=beta: lie_step(
        x, h, lambda z: np.full_like(z, -1.0), lambda z: np.ones_like(z),
        beta=beta, rng=rng)
    hs, errs = [], []
    for k in range(2, 10):
        h = 2.0**-k
        x = simulate(lie_b, 0.0, 1.0, h, 200_000, rng)
        hs.append(h); errs.append(abs(wall_fraction(x) - rw))
    print(f"beta={beta:<5} beta^2={beta**2:<7} wall ref {rw:.4f} sai so " +
          " ".join(f"{e:.4f}" for e in errs))

# 11 ------------------------------------------------------------------------
head("11. He so bien thien D(x)=1+0.5 sin x tren [0,3]: Lie / Strang / jointly frozen")
b_of = lambda z: 0.5 * np.cos(z)          # Ito drift v = D'(x), flux drift 0
D_of = lambda z: 1.0 + 0.5 * np.sin(z)
schemes = [("Lie", lambda x, h, rng: lie_step(x, h, b_of, D_of, rng=rng)),
           ("Strang", lambda x, h, rng: strang_step(x, h, b_of, D_of, rng=rng)),
           ("jointly frozen",
            lambda x, h, rng: jointly_frozen_step(x, h, b_of, D_of, rng=rng))]
ref = simulate(schemes[0][1], 0.0, 1.0, 2.0**-12, 120_000, rng, L=3.0)
rw, re_ = wall_fraction(ref), float(np.mean(np.exp(-ref)))
print(f"tham chieu Lie h=2^-12: wall {rw:.4f} E[e^-X] {re_:.4f}")
for name, st in schemes:
    for k in (4, 6, 8):
        h = 2.0**-k
        x = simulate(st, 0.0, 1.0, h, 200_000, rng, L=3.0)
        print(f"{name:<16} h=2^-{k} wall {wall_fraction(x):.4f} "
              f"(sai {wall_fraction(x)-rw:+.4f})  E[e^-X] sai "
              f"{float(np.mean(np.exp(-x)))-re_:+.4f}")

# 12 ------------------------------------------------------------------------
head("12. Lattice walk (Bou-Rabee-Holmes-Cerfon): sai so tuong ~ nua o dx*p(T,0)/2")
p_wall_density = wall_prob(1.0, 0.5)  # beta=1 => p(T,0) = P(T)
print(f"exact wall {wall_prob(1.0, 0.5):.4f}, p(T,0)={p_wall_density:.4f}")
for dx in (0.25, 0.125, 1 / 16, 1 / 32):
    ends, jumps = [], []
    for _ in range(6000):
        e, j = lattice_walk(0.5, 1.0, dx, rng=rng)
        ends.append(e); jumps.append(j)
    w = float(np.mean(np.array(ends) == 0.0))
    print(f"dx={dx:.4f} wall {w:.4f} sai so {w-wall_prob(1.0,0.5):+.4f} "
          f"du doan nua o {dx*p_wall_density/2:+.4f}  nhay TB {np.mean(jumps):.0f}")

# 13 ------------------------------------------------------------------------
head("13. Can bang [0,L]: ti le tuong beta/(L+beta); drift b=-1 tren [0,2]")
for L, beta in ((2.0, 1.0), (4.0, 1.0), (2.0, 0.25)):
    x = np.zeros(60_000)
    for _ in range(300):
        x = fold(exact_step(x, 0.25, beta=beta, rng=rng), L)
    print(f"L={L} beta={beta}: wall dai han {wall_fraction(x):.4f} "
          f"ly thuyet {beta/(L+beta):.4f}  lattice dx=1/16 "
          f"{lattice_stationary_wall(1/16, L, beta):.4f}")
# stationary with drift b=-1: p ~ exp(bx/D), wall frac beta/(beta+int exp)
integ = (math.exp(-2.0) - 1.0) / -1.0
theory = 1.0 / (1.0 + integ)
for name, st in [("Alg3 exact drift", lambda x, h, rng: exact_step_drift(x, h, b=-1.0, rng=rng)),
                 ("Lie h=1/16", lie(-1.0))]:
    x = np.zeros(80_000)
    h = 1 / 16
    for _ in range(1600):
        x = fold(st(x, h, rng=rng), 2.0)
    print(f"{name:<18} wall dung {wall_fraction(x):.4f} ly thuyet {theory:.4f} "
          f"sai so {wall_fraction(x)-theory:+.4f}")

# 14 ------------------------------------------------------------------------
head("14. Chi phi: thoi gian moi buoc-hat (ns), so lan rut ngau nhien")
for name, st, kw in [("exact Alg1", exact_step, {}),
                     ("exact drift Alg3", exact_step_drift, {"b": -1.0}),
                     ("J-HC", jhc_step, {}),
                     ("phan xa", reflected_step, {})]:
    x = np.full(200_000, 0.5)
    t0 = time.perf_counter()
    for _ in range(20):
        x = st(x, 1 / 64, rng=rng, **kw)
    dt = (time.perf_counter() - t0) / (20 * 200_000) * 1e9
    print(f"{name:<18} {dt:7.0f} ns/buoc-hat (numpy vector hoa)")

# 15 ------------------------------------------------------------------------
head("15. Nua khong gian (Alg S1): thoi gian bulk, phuong sai tiep tuyen")
print("y     wall MC  exact   E[bulk time]  1-int mu   Var[tiep] Ds=0  2E[bulk]  Var Ds=D")
for y in (0.0, 0.5, 2.0):
    x, tang, s = halfspace_step(y, 1.0, Ds=0.0, n=N, rng=rng)
    _, tang_d, _ = halfspace_step(y, 1.0, Ds=1.0, n=N, rng=rng)
    print(f"{y:<5} {wall_fraction(x):.4f}   {wall_prob(1.0, y):.4f}  "
          f"{s.mean():.4f}        {1-occupation_wall(1.0, y):.4f}     "
          f"{tang.var():.4f}          {2*s.mean():.4f}    {tang_d.var():.4f}")

print("\nXong.")
