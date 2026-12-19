"""Sticky Brownian motion: exact step, splitting schemes, baselines, oracles.

Model (Nguyen & Thiffeault, arXiv:2612.28963): diffusion on [0, inf) with
diffusivity D and stickiness length beta. Bulk density p and wall atom P
obey dp/dt = D p_xx, dP/dt = D p_x(t,0), P = beta p(t,0). The transition
law from y is  p(t,x|y) = g_t(x-y) - g_t(x+y) + mu_t(x+y)/beta  (x>0)
with atom P(t|y) = mu_t(y), where g_t is the heat kernel of variance 2Dt
and mu_t(z) = exp(z/beta + Dt/beta^2) erfc(z/(2 sqrt(Dt)) + sqrt(Dt)/beta).

Schemes implemented:
- exact_step        Algorithm 1: Gaussian endpoint + Brownian-bridge
                    contact test exp(-yW/(Dh)) + exponential pull-back.
- exact_step_drift  Algorithm 3: constant drift, samples path minimum.
- lie_step / strang_step / jointly_frozen_step   Algorithm 2 variants.
- jhc_step          Jiang-Holmes-Cerfon style uniform-increment scheme
                    (reconstruction: jump probability lambda(x) from the
                    formula quoted in the paper's supplement, exact at
                    the wall; bulk endpoint uniform on [0, x+r]).
- reflected_step / clipped_step / absorbing_step   naive baselines.
- lattice walk      Bou-Rabee-Holmes-Cerfon grid walk (Gillespie).
- halfspace_step    Algorithm S1: joint (normal, tangential, bulk time).

All steppers are vectorised over particles with numpy.
"""
from __future__ import annotations

import math

import numpy as np

# --------------------------------------------------------------------------
# Special functions / analytic law (the oracle)
# --------------------------------------------------------------------------

def erfcx(w):
    """Scaled complementary error function exp(w^2) erfc(w), w >= 0."""
    w = np.asarray(w, dtype=float)
    out = np.empty_like(w)
    small = w < 6.0
    ws = w[small]
    out[small] = np.exp(ws * ws) * np.array([math.erfc(v) for v in ws])
    wl = w[~small]
    # asymptotic series erfcx(w) ~ 1/(sqrt(pi) w) * sum (-1)^k (2k-1)!!/(2 w^2)^k
    inv = 1.0 / (2.0 * wl * wl)
    series = 1.0 - inv + 3.0 * inv**2 - 15.0 * inv**3 + 105.0 * inv**4
    out[~small] = series / (math.sqrt(math.pi) * wl)
    return out


def heat_kernel(t, x, D=1.0):
    return np.exp(-x * x / (4.0 * D * t)) / math.sqrt(4.0 * math.pi * D * t)


def mu(t, z, D=1.0, beta=1.0):
    """mu_t(z), stably: erfcx(z/(2 sqrt(Dt)) + sqrt(Dt)/beta) exp(-z^2/(4Dt))."""
    z = np.asarray(z, dtype=float)
    t = np.asarray(t, dtype=float)
    w = z / (2.0 * np.sqrt(D * t)) + np.sqrt(D * t) / beta
    return erfcx(w) * np.exp(-z * z / (4.0 * D * t))


def wall_prob(t, y, D=1.0, beta=1.0):
    """P(t|y) = mu_t(y): exact probability of being at the wall."""
    return float(mu(t, np.array([float(y)]), D, beta)[0])


def bulk_density(t, x, y, D=1.0, beta=1.0):
    x = np.asarray(x, dtype=float)
    return (heat_kernel(t, x - y, D) - heat_kernel(t, x + y, D)
            + mu(t, x + y, D, beta) / beta)


def contact_prob(h, y, D=1.0):
    """P(free path touches wall in [0,h]) = erfc(y / (2 sqrt(Dh)))."""
    return math.erfc(y / (2.0 * math.sqrt(D * h)))


def _simpson(f, a, b, n=4000):
    xs = np.linspace(a, b, n + 1)
    ys = f(xs)
    return float((b - a) / n / 3.0 * (ys[0] + ys[-1]
                                       + 4.0 * ys[1:-1:2].sum()
                                       + 2.0 * ys[2:-1:2].sum()))


def expected(phi, t, y, D=1.0, beta=1.0, xmax=None):
    """E_y[phi(X_t)] by quadrature of the exact law (atom + density)."""
    if xmax is None:
        xmax = y + 14.0 * math.sqrt(2.0 * D * t) + 6.0 * beta
    bulk = _simpson(lambda x: phi(x) * bulk_density(t, x, y, D, beta),
                    0.0, xmax)
    return bulk + wall_prob(t, y, D, beta) * float(phi(np.array([0.0]))[0])


def cdf(t, x, y, D=1.0, beta=1.0):
    """P_y(X_t <= x) by quadrature (includes the atom)."""
    if x <= 0:
        return wall_prob(t, y, D, beta)
    return wall_prob(t, y, D, beta) + _simpson(
        lambda s: bulk_density(t, s, y, D, beta), 0.0, x, n=2000)


def occupation_wall(T, y, D=1.0, beta=1.0):
    """E[int_0^T 1{X_s=0} ds] = int_0^T mu_s(y) ds (quadrature, s=u^2)."""
    # substitute s = u^2 to tame the sqrt singularity of mu near s=0 (y=0)
    return _simpson(lambda u: 2.0 * u * mu(u * u + 1e-300, np.full_like(u, y),
                                            D, beta),
                    0.0, math.sqrt(T), n=2000)


# --------------------------------------------------------------------------
# Steppers (vectorised).  Each returns the new positions array.
# --------------------------------------------------------------------------

def exact_step(x, h, D=1.0, beta=1.0, rng=None):
    """Algorithm 1: one exact sticky step, any h."""
    rng = rng or np.random.default_rng()
    x = np.asarray(x, dtype=float)
    W = x + math.sqrt(2.0 * D * h) * rng.standard_normal(x.shape)
    contact = (x == 0.0) | (W <= 0.0)
    pos = ~contact
    if pos.any():
        p = np.exp(-x[pos] * W[pos] / (D * h))
        contact[pos] = rng.random(pos.sum()) < p
    out = W.copy()
    if contact.any():
        eta = rng.exponential(beta, size=int(contact.sum()))
        out[contact] = np.maximum(np.abs(W[contact]) - eta, 0.0)
    return out


def exact_step_drift(x, h, b=0.0, D=1.0, beta=1.0, rng=None):
    """Algorithm 3: exact sticky step with constant drift b (samples min)."""
    rng = rng or np.random.default_rng()
    x = np.asarray(x, dtype=float)
    W = x + b * h + math.sqrt(2.0 * D * h) * rng.standard_normal(x.shape)
    U = np.maximum(rng.random(x.shape), 1e-300)
    M = 0.5 * (x + W - np.sqrt((x - W) ** 2 - 4.0 * D * h * np.log(U)))
    out = W.copy()
    hit = M <= 0.0
    if hit.any():
        eta = rng.exponential(beta, size=int(hit.sum()))
        out[hit] = np.maximum(W[hit] - M[hit] - eta, 0.0)
    return out


def lie_step(x, h, b_of_x, D_of_x, beta=1.0, rng=None):
    """Algorithm 2: Euler drift update (reflected, skipped at wall),
    then exact sticky step with diffusivity frozen at the new position.
    b_of_x is the Ito drift v = b + D'."""
    rng = rng or np.random.default_rng()
    x = np.asarray(x, dtype=float).copy()
    bulk = x > 0.0
    x[bulk] = np.abs(x[bulk] + b_of_x(x[bulk]) * h)
    return _exact_step_varying_D(x, h, D_of_x(x), beta, rng)


def strang_step(x, h, b_of_x, D_of_x, beta=1.0, rng=None):
    rng = rng or np.random.default_rng()
    x = np.asarray(x, dtype=float).copy()
    for hh, do_diff in ((h / 2, True), (h / 2, False)):
        bulk = x > 0.0
        x[bulk] = np.abs(x[bulk] + b_of_x(x[bulk]) * hh)
        if do_diff:
            x = _exact_step_varying_D(x, h, D_of_x(x), beta, rng)
    return x


def jointly_frozen_step(x, h, b_of_x, D_of_x, beta=1.0, rng=None):
    """Algorithm 3 with drift/diffusivity frozen at the start position."""
    rng = rng or np.random.default_rng()
    x = np.asarray(x, dtype=float)
    b = np.where(x > 0.0, b_of_x(np.maximum(x, 1e-12)), 0.0)
    D = D_of_x(x)
    W = x + b * h + np.sqrt(2.0 * D * h) * rng.standard_normal(x.shape)
    U = np.maximum(rng.random(x.shape), 1e-300)
    M = 0.5 * (x + W - np.sqrt((x - W) ** 2 - 4.0 * D * h * np.log(U)))
    out = W.copy()
    hit = M <= 0.0
    if hit.any():
        eta = rng.exponential(beta, size=int(hit.sum()))
        out[hit] = np.maximum(W[hit] - M[hit] - eta, 0.0)
    return out


def _exact_step_varying_D(x, h, Darr, beta, rng):
    W = x + np.sqrt(2.0 * Darr * h) * rng.standard_normal(x.shape)
    contact = (x == 0.0) | (W <= 0.0)
    pos = ~contact
    if pos.any():
        p = np.exp(-x[pos] * W[pos] / (Darr[pos] * h))
        contact[pos] = rng.random(pos.sum()) < p
    out = W.copy()
    if contact.any():
        eta = rng.exponential(beta, size=int(contact.sum()))
        out[contact] = np.maximum(np.abs(W[contact]) - eta, 0.0)
    return out


def fold(x, L):
    """Reflect into [0, L] (far wall)."""
    return L - np.abs(np.mod(x, 2.0 * L) - L)


# --- Jiang-Holmes-Cerfon style scheme (reconstruction) --------------------

def jhc_lambda(x, h, D=1.0, beta=1.0, v=0.0):
    """Bulk-endpoint probability in the active layer.

    lambda = num / (num + beta*sigma*(x - sigma q)^2 / q), q = sqrt(3h),
    sigma = sqrt(2D), num = sigma^2 x^2 + 2 beta x (sigma^2 - v x)
    + sigma^4 h.  At x=0 this is 2Dh/(2Dh + beta sqrt(6Dh)), as in the
    paper.  Values outside [0,1] are possible for large drift/step (the
    paper omits such steps); we clip and report via jhc_lambda_raw.
    """
    sigma = math.sqrt(2.0 * D)
    q = math.sqrt(3.0 * h)
    num = sigma**2 * x**2 + 2.0 * beta * x * (sigma**2 - v * x) + sigma**4 * h
    den = num + beta * sigma * (x - sigma * q) ** 2 / q
    return num / den


def jhc_step(x, h, D=1.0, beta=1.0, v=0.0, rng=None):
    """Uniform increments of half-width r = sqrt(6Dh), nested reflection
    z = |x + v h + U(-r, r)|.  Outside the active layer [0, r] the
    proposal is kept.  Inside, it is kept with probability lambda(x)
    and otherwise the particle jumps to the wall.  At the wall this
    gives bulk probability lambda(0) with endpoint uniform on [0, r],
    and lambda(r) = 1, matching the paper's stated facts; the lambda
    formula is the one quoted in the paper's supplement.  (Reconstruction
    of Jiang-Holmes-Cerfon's scheme from those stated facts.)"""
    rng = rng or np.random.default_rng()
    x = np.asarray(x, dtype=float)
    r = math.sqrt(6.0 * D * h)
    out = np.abs(x + v * h + r * (2.0 * rng.random(x.shape) - 1.0))
    layer = x <= r
    if layer.any():
        lam = np.clip(jhc_lambda(x[layer], h, D, beta, v), 0.0, 1.0)
        keep = rng.random(int(layer.sum())) < lam
        vals = out[layer]
        vals[~keep] = 0.0
        out[layer] = vals
    return out


# --- Naive baselines --------------------------------------------------------

def reflected_step(x, h, D=1.0, beta=1.0, rng=None):
    rng = rng or np.random.default_rng()
    return np.abs(x + math.sqrt(2.0 * D * h) * rng.standard_normal(np.shape(x)))


def clipped_step(x, h, D=1.0, beta=1.0, rng=None):
    rng = rng or np.random.default_rng()
    return np.maximum(x + math.sqrt(2.0 * D * h)
                      * rng.standard_normal(np.shape(x)), 0.0)


def absorbing_step(x, h, D=1.0, beta=1.0, rng=None):
    """Dirichlet: contact (bridge test) sends the particle to 0 forever."""
    rng = rng or np.random.default_rng()
    x = np.asarray(x, dtype=float)
    W = x + math.sqrt(2.0 * D * h) * rng.standard_normal(x.shape)
    contact = (x == 0.0) | (W <= 0.0)
    pos = ~contact
    if pos.any():
        contact[pos] = rng.random(pos.sum()) < np.exp(
            -x[pos] * W[pos] / (D * h))
    return np.where(contact, 0.0, W)


def no_contact_test_step(x, h, D=1.0, beta=1.0, rng=None):
    """Ablation: pull-back only when the endpoint itself is <= 0
    (misses paths that touched the wall and came back)."""
    rng = rng or np.random.default_rng()
    x = np.asarray(x, dtype=float)
    W = x + math.sqrt(2.0 * D * h) * rng.standard_normal(x.shape)
    out = W.copy()
    hit = (x == 0.0) | (W <= 0.0)
    if hit.any():
        eta = rng.exponential(beta, size=int(hit.sum()))
        out[hit] = np.maximum(np.abs(W[hit]) - eta, 0.0)
    return out


# --- Lattice walk (Bou-Rabee-Holmes-Cerfon) --------------------------------

def lattice_walk(x0, T, dx, D=1.0, beta=1.0, rng=None, L=None):
    """One Gillespie trajectory; returns (x_T, n_jumps).
    Bulk: jump to each neighbour at rate D/dx^2.  Wall: exit to dx at
    rate r0 = 2D/(dx^2 + 2 beta dx).  Optional reflecting far wall at L."""
    rng = rng or np.random.default_rng()
    i = int(round(x0 / dx))
    t, jumps = 0.0, 0
    r_bulk = D / dx**2
    r0 = 2.0 * D / (dx**2 + 2.0 * beta * dx)
    imax = int(round(L / dx)) if L else None
    while True:
        if i == 0:
            rate, moves = r0, ((1, 1.0),)
        elif imax is not None and i == imax:
            rate, moves = 2.0 * r_bulk, ((-1, 1.0),)
        else:
            rate, moves = 2.0 * r_bulk, ((-1, 0.5), (1, 0.5))
        t += rng.exponential(1.0 / rate)
        if t > T:
            break
        jumps += 1
        u = rng.random()
        acc = 0.0
        for step, p in moves:
            acc += p
            if u <= acc:
                i += step
                break
    return i * dx, jumps


def lattice_stationary_wall(dx, L, beta=1.0):
    return (beta + dx / 2.0) / (beta + L)


# --- Half-space exact step (Algorithm S1) -----------------------------------

def halfspace_step(y, h, D=1.0, beta=1.0, Ds=0.0, rng=None, n=1):
    """Joint draw (normal endpoint, tangential displacement, bulk time)."""
    rng = rng or np.random.default_rng()
    c = beta / D
    N = rng.standard_normal(n)
    E = rng.exponential(1.0, n)
    V = rng.random(n)
    r = math.sqrt(2.0 * D) * np.abs(N)
    s = np.empty(n)
    x = np.empty(n)
    far = r * math.sqrt(h) <= y
    s[far] = h
    m = r[far] * math.sqrt(h)
    x[far] = y - m + 4.0 * D * h * E[far] / (np.sqrt(m**2 + 4.0 * D * h * E[far]) + m)
    near = ~far
    rn, En, Vn = r[near], E[near], V[near]
    u = 2.0 * (h + c * y) / (np.sqrt((c * rn) ** 2 + 4.0 * (h + c * y)) + c * rn)
    sn = u**2
    a = rn * u
    s[near] = sn
    stick = Vn <= c * a / (c * a + 2.0 * sn)
    vals = 4.0 * D * sn * En / (np.sqrt(a**2 + 4.0 * D * sn * En) + a)
    x[near] = np.where(stick, 0.0, vals)
    tang = np.sqrt(2.0 * (D * s + Ds * (h - s))) * rng.standard_normal(n)
    return x, tang, s


# --------------------------------------------------------------------------
# Simulation driver
# --------------------------------------------------------------------------

def simulate(stepper, x0, T, h, n, rng, L=None, **kw):
    """Run n particles from x0 to time T with step h; return endpoints."""
    x = np.full(n, float(x0))
    steps = int(round(T / h))
    for _ in range(steps):
        x = stepper(x, h, rng=rng, **kw)
        if L is not None:
            x = fold(x, L)
    return x


def wall_fraction(x):
    return float(np.mean(np.asarray(x) == 0.0))


def fit_slope(hs, errs):
    """Least-squares slope of log|err| vs log h (errs > 0 only)."""
    hs, errs = np.asarray(hs, float), np.asarray(errs, float)
    keep = errs > 0
    if keep.sum() < 2:
        return float("nan")
    A = np.vstack([np.log(hs[keep]), np.ones(keep.sum())]).T
    return float(np.linalg.lstsq(A, np.log(np.abs(errs[keep])),
                                 rcond=None)[0][0])
