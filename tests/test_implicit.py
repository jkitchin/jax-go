"""Implicit blocks ``y(x): F(x, y) = 0`` (``jaxglobal/implicit.py``).

Sampled checks below (containment, convexity on a grid) are regression tests, not certificates.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxglobal  # noqa: F401  (x64)
from jaxglobal import Implicit, interval
from jaxglobal.alphabb import make_alphabb
from jaxglobal.implicit import enclose_linsolve, enclose_state, linsolve, point_enclosure

# ---------------------------------------------------------------------------
# Scalar: y^2 - x = 0, positive root (the explicit sqrt is used only as the reference)
# ---------------------------------------------------------------------------

SQ = Implicit(lambda x, y: y**2 - x, [0.5], [2.5], name="square")


def y_sq(x):
    return SQ(x)[0]


def test_scalar_point_and_derivatives():
    for x in (1.0, 2.0, 3.7):
        X = jnp.array([x])
        assert np.isclose(y_sq(X), np.sqrt(x), rtol=1e-13)
        assert np.isclose(jax.grad(y_sq)(X)[0], 1 / (2 * np.sqrt(x)), rtol=1e-12)
        assert np.isclose(jax.hessian(y_sq)(X)[0, 0], -1 / (4 * x**1.5), rtol=1e-12)
        assert np.isclose(jax.jacfwd(jax.jacfwd(y_sq))(X)[0, 0], -1 / (4 * x**1.5), rtol=1e-12)
    xs = jnp.linspace(1.0, 4.0, 7)[:, None]
    assert np.allclose(jax.jit(jax.vmap(y_sq))(xs), np.sqrt(xs[:, 0]), rtol=1e-13)
    assert np.allclose(jax.vmap(jax.grad(y_sq))(xs)[:, 0], 0.5 / np.sqrt(xs[:, 0]), rtol=1e-12)


def _boxes(lo, hi, k):
    e = np.linspace(lo, hi, k + 1)
    return list(zip(e[:-1], e[1:]))


def test_scalar_full_box_not_certified():
    # the centered Krawczyk test fails on [1, 4] (see the context's scalar test): no bound, never a false one
    ylo, yhi, ok = enclose_state(SQ, jnp.array([1.0]), jnp.array([4.0]))
    assert not bool(ok)
    lo, hi = interval(y_sq)(jnp.array([1.0]), jnp.array([4.0]))
    assert lo == -np.inf and hi == np.inf


@pytest.mark.parametrize("safe", [False, True])
def test_scalar_enclosures_on_cover(safe):
    """A cover of [1, 4] by 8 boxes: each certified; y, y', y'' enclosures contain the exact ranges."""
    y1 = interval(y_sq, safe=safe)
    d1 = interval(lambda x: jax.grad(y_sq)(x)[0], safe=safe)
    d2 = interval(lambda x: jax.hessian(y_sq)(x)[0, 0], safe=safe)
    for a, b in _boxes(1.0, 4.0, 8):
        lo, hi = jnp.array([a]), jnp.array([b])
        ylo, yhi, ok = enclose_state(SQ, lo, hi, safe=safe)
        assert bool(ok)
        assert ylo[0] <= np.sqrt(a) and np.sqrt(b) <= yhi[0]
        assert y1(lo, hi)[0] <= np.sqrt(a) and np.sqrt(b) <= y1(lo, hi)[1]
        s_lo, s_hi = d1(lo, hi)
        assert s_lo <= 0.5 / np.sqrt(b) and 0.5 / np.sqrt(a) <= s_hi
        t_lo, t_hi = d2(lo, hi)
        assert t_lo <= -0.25 / a**1.5 and -0.25 / b**1.5 <= t_hi
        assert np.isfinite(t_lo) and np.isfinite(t_hi)


def test_scalar_enclosures_converge():
    """Width of [y''] shrinks with the box (first order); on [1, 1 + h] it tends to the point value."""
    d2 = interval(lambda x: jax.hessian(y_sq)(x)[0, 0])
    widths = []
    for h in (0.4, 0.2, 0.1, 0.05):
        lo, hi = d2(jnp.array([1.0]), jnp.array([1.0 + h]))
        widths.append(float(hi - lo))
    assert all(w2 < w1 for w1, w2 in zip(widths, widths[1:]))
    assert widths[-1] < 0.1


def test_scalar_alphabb():
    """alphaBB on phi = y: valid alpha (exact need 1/8 on [1, 4]), cv <= phi and convex on each box."""
    prep, app = make_alphabb(y_sq)
    for a, b in _boxes(1.0, 4.0, 4):
        lo, hi = jnp.array([a]), jnp.array([b])
        data = prep(lo, hi)
        alpha = float(data[0][0, 0])
        assert np.isfinite(alpha) and alpha >= 0.125 / a**1.5 - 1e-15  # max(-y''/2) on [a, b] = 1/(8 a^1.5)
        xs = jnp.linspace(a, b, 101)[:, None]
        cv = jax.vmap(lambda x: app(x, lo, hi, data)[0][0])(xs)
        cc = jax.vmap(lambda x: app(x, lo, hi, data)[1][0])(xs)
        y = np.sqrt(np.asarray(xs[:, 0]))
        assert np.all(cv <= y + 1e-13) and np.all(cc >= y - 1e-13)
        assert np.all(np.diff(cv, 2) >= -1e-12)
        assert np.all(np.diff(cc, 2) <= 1e-12)


# ---------------------------------------------------------------------------
# Coupled two-state system
# ---------------------------------------------------------------------------


def F2(x, y):
    return jnp.stack([y[0] + 0.1 * y[1] ** 2 - x[0], y[1] + 0.1 * y[0] ** 2 - x[1]])


CPL = Implicit(F2, [0.0, 0.0], [0.5, 0.5], name="coupled")
XL, XU = jnp.array([0.1, 0.1]), jnp.array([0.3, 0.3])


def phi2(x):
    y = CPL(x)
    return -y[0] ** 2 - y[1] ** 2 + 0.1 * x[0] * x[1]


def g2(x):  # a nonlinear reduced constraint
    y = CPL(x)
    return y[0] * y[1] - 0.04


def _grid(lo, hi, k=9):
    g = np.meshgrid(*[np.linspace(a, b, k) for a, b in zip(lo, hi)], indexing="ij")
    return jnp.asarray(np.stack([v.ravel() for v in g], 1))


def test_coupled_point_derivatives():
    x = jnp.array([0.2, 0.25])
    y = CPL(x)
    assert np.max(np.abs(F2(x, y))) < 1e-14
    Fy = jax.jacfwd(F2, 1)(x, y)
    S = jax.jacfwd(CPL)(x)
    assert np.allclose(Fy @ S, np.eye(2), atol=1e-14)  # F_y S = -F_x = I
    # second derivatives against central differences of the (implicit) gradient
    H = jax.hessian(phi2)(x)
    h = 1e-5
    Hfd = np.stack([(jax.grad(phi2)(x + h * e) - jax.grad(phi2)(x - h * e)) / (2 * h) for e in jnp.eye(2)])
    assert np.allclose(H, Hfd, atol=1e-8)


@pytest.mark.parametrize("safe", [False, True])
def test_coupled_enclosures(safe):
    ylo, yhi, ok = enclose_state(CPL, XL, XU, safe=safe)
    assert bool(ok)
    xs = _grid(XL, XU)
    ys = jax.vmap(CPL)(xs)
    assert np.all(ys >= ylo - 0) and np.all(ys <= yhi)
    S = interval(jax.jacfwd(CPL), safe=safe)(XL, XU)
    Ss = jax.vmap(jax.jacfwd(CPL))(xs)
    assert np.all(Ss >= S[0]) and np.all(Ss <= S[1]) and np.all(np.isfinite(S[0]))
    H = interval(jax.hessian(phi2), safe=safe)(XL, XU)
    Hs = jax.vmap(jax.hessian(phi2))(xs)
    assert np.all(Hs >= H[0]) and np.all(Hs <= H[1]) and np.all(np.isfinite(H[0]))
    T = interval(jax.jacfwd(jax.jacfwd(CPL)), safe=safe)(XL, XU)  # (m, n, n) second-order sensitivities
    Ts = jax.vmap(jax.jacfwd(jax.jacfwd(CPL)))(xs)
    assert np.all(Ts >= T[0]) and np.all(Ts <= T[1])


@pytest.mark.parametrize("fn", [phi2, g2], ids=["objective", "constraint"])
def test_coupled_alphabb(fn):
    prep, app = make_alphabb(fn)
    for lo, hi in [(XL, XU), (XL, 0.5 * (XL + XU))]:
        data = prep(lo, hi)
        assert np.all(np.isfinite(data[0])) and np.all(np.isfinite(data[1]))
        xs = _grid(lo, hi, 21)
        fx = jax.vmap(fn)(xs)
        cv, cc = jax.vmap(lambda x: app(x, lo, hi, data))(xs)
        assert np.all(cv[:, 0] <= fx + 1e-13) and np.all(cc[:, 0] >= fx - 1e-13)
        # convexity along random segments (sampled; the certificate is the interval Hessian)
        rng = np.random.default_rng(0)
        for _ in range(20):
            p, q = (lo + (hi - lo) * rng.random(2) for _ in range(2))
            t = jnp.linspace(0, 1, 41)[:, None]
            seg = jax.vmap(lambda x: app(x, lo, hi, data)[0][0])(p + t * (q - p))
            assert np.all(np.diff(seg, 2) >= -1e-12)


# ---------------------------------------------------------------------------
# Verified linear systems
# ---------------------------------------------------------------------------


def test_enclose_linsolve():
    rng = np.random.default_rng(1)
    A0 = jnp.asarray(np.eye(3) * 4 + rng.normal(size=(3, 3)))
    B0 = jnp.asarray(rng.normal(size=(3, 2)))
    r = 0.05
    lo, hi, ok = enclose_linsolve(A0 - r, A0 + r, B0 - r, B0 + r)
    assert bool(ok)
    for _ in range(200):
        A = A0 + r * (2 * rng.random((3, 3)) - 1)
        B = B0 + r * (2 * rng.random((3, 2)) - 1)
        S = np.linalg.solve(A, B)
        assert np.all(S >= lo) and np.all(S <= hi)
    # an interval matrix containing a singular one: no enclosure
    lo, hi, ok = enclose_linsolve(jnp.array([[-1.0]]), jnp.array([[1.0]]), jnp.array([[1.0]]), jnp.array([[1.0]]))
    assert not bool(ok) and lo[0, 0] == -np.inf and hi[0, 0] == np.inf


def test_linsolve_derivatives():
    A = jnp.array([[3.0, 1.0], [0.5, 2.0]])
    b = jnp.array([1.0, -2.0])
    fn = lambda p: jnp.sum(linsolve(A + p[0] * jnp.eye(2), b * p[1]) ** 2)  # noqa: E731
    ref = lambda p: jnp.sum(jnp.linalg.solve(A + p[0] * jnp.eye(2), b * p[1]) ** 2)  # noqa: E731
    p = jnp.array([0.3, 1.2])
    assert np.allclose(jax.grad(fn)(p), jax.grad(ref)(p), rtol=1e-12)
    assert np.allclose(jax.hessian(fn)(p), jax.hessian(ref)(p), rtol=1e-11)
    assert np.allclose(jax.vmap(fn)(jnp.stack([p, 2 * p])), jax.vmap(ref)(jnp.stack([p, 2 * p])))


# ---------------------------------------------------------------------------
# Failure cases: explicit failure or no bound, never a false finite bound
# ---------------------------------------------------------------------------


def _no_bound(fn, lo, hi):
    a, b = interval(fn)(jnp.asarray(lo), jnp.asarray(hi))
    return bool(np.all(np.asarray(a) == -np.inf) and np.all(np.asarray(b) == np.inf))


def test_singular_jacobian():
    # y^3 - x: F_y = 3 y^2 vanishes at the root y = 0 (x = 0)
    blk = Implicit(lambda x, y: y**3 - x, [-1.0], [1.0], name="cube")
    assert not bool(enclose_state(blk, jnp.array([-0.1]), jnp.array([0.1]))[2])
    assert _no_bound(lambda x: blk(x)[0], [-0.1], [0.1])


def test_multiple_roots_in_box():
    # y^2 = x has the roots +-sqrt(x) in [-2, 2]: no branch, no certificate, even on a tiny box
    blk = Implicit(lambda x, y: y**2 - x, [-2.0], [2.0], name="two_roots", y0=[1.0])
    assert np.isfinite(blk(jnp.array([1.0]))[0])  # the point solver finds one of them
    for lo, hi in [(1.0, 2.0), (1.0, 1.001)]:
        assert not bool(enclose_state(blk, jnp.array([lo]), jnp.array([hi]))[2])
        assert _no_bound(lambda x: blk(x)[0], [lo], [hi])
    prep, _ = make_alphabb(lambda x: blk(x)[0])
    a, b, _ = prep(jnp.array([1.0]), jnp.array([1.001]))
    assert not np.isfinite(a).all() and not np.isfinite(b).all()


def test_no_root_in_state_box():
    blk = Implicit(lambda x, y: y**2 - x, [2.0], [3.0], name="no_root")
    assert np.isnan(blk(jnp.array([1.5]))[0])
    assert not bool(enclose_state(blk, jnp.array([1.0]), jnp.array([2.0]))[2])
    assert _no_bound(lambda x: blk(x)[0], [1.0], [2.0])


def test_nonfinite_residual_interval():
    # log(y) is -inf at y = 0 in the state box: [F] unbounded, no certificate
    blk = Implicit(lambda x, y: jnp.log(y) + y - x, [0.0], [3.0], name="log")
    assert not bool(enclose_state(blk, jnp.array([0.5]), jnp.array([0.6]))[2])
    assert _no_bound(lambda x: blk(x)[0], [0.5], [0.6])


def test_unsupported_primitive():
    def F(x, y):
        z = jax.lax.while_loop(lambda c: c[0] < 1, lambda c: (c[0] + 1, c[1]), (0, y))[1]
        return z - x

    blk = Implicit(F, [0.0], [1.0], name="while")
    with pytest.raises(NotImplementedError):
        interval(lambda x: blk(x)[0])(jnp.array([0.1]), jnp.array([0.2]))


def test_nonsmooth_residual_no_alphabb():
    blk = Implicit(lambda x, y: y + 0.1 * jnp.abs(y - 0.5) - x, [0.0], [2.0], name="kink")
    prep, _ = make_alphabb(lambda x: blk(x)[0])
    assert prep(jnp.array([0.4]), jnp.array([0.6])) is None


def test_inaccurate_point_solve():
    # one Newton step: the point value fails its residual check and is NaN; the enclosure does
    # not depend on the point solve (its center is only a preconditioning choice)
    blk = Implicit(lambda x, y: y**2 - x, [0.5], [2.5], name="sq1", newton_iters=1)
    assert np.isnan(blk(jnp.array([2.0]))[0])
    ylo, yhi, ok = enclose_state(blk, jnp.array([2.0]), jnp.array([2.25]))
    assert bool(ok) and ylo[0] <= np.sqrt(2.0) and 1.5 <= yhi[0]


# ---------------------------------------------------------------------------
# Certified point values and affine cuts
# ---------------------------------------------------------------------------


def test_point_enclosure_and_cut():
    """At x_k, the point-box enclosures of c(x_k) and grad c(x_k) give a cut valid on the box."""
    lo, hi = XL, XU
    prep, app = make_alphabb(phi2)
    data = prep(lo, hi)
    c = lambda x: app(x, lo, hi, data)[0][0]  # noqa: E731  convex on the box
    xk = jnp.array([0.17, 0.26])
    v_lo, v_hi = point_enclosure(phi2, xk)
    assert v_lo <= phi2(xk) <= v_hi and v_hi - v_lo < 1e-12
    g_lo, g_hi = point_enclosure(jax.grad(phi2), xk)
    gbar = jax.grad(c)(xk)
    shift_grad = gbar - jax.grad(phi2)(xk)  # gradient of the alphaBB shift: exact up to rounding
    delta = jnp.maximum(jnp.abs(g_lo + shift_grad - gbar), jnp.abs(g_hi + shift_grad - gbar))
    d = jnp.maximum(xk - lo, hi - xk)
    shift = c(xk) - phi2(xk)
    const = v_lo + shift - jnp.sum(delta * d)
    xs = _grid(lo, hi, 21)
    cut = const + (xs - xk) @ gbar
    assert np.all(cut <= jax.vmap(c)(xs) + 1e-14)


def test_safe_alphabb_margins():
    """With ``safe``, alphaBB's cv of a function with an implicit block (rigorous point value, enlarged
    alpha, gradient margin) is below the plain one by less than 1e-10 and below phi."""
    lo, hi = XL, XU
    xs = _grid(lo, hi, 7)

    def cv(safe):
        prep, app = make_alphabb(phi2, safe=safe)
        data = prep(lo, hi)
        return jax.vmap(lambda x: app(x, lo, hi, data)[0][0])(xs)

    plain, safe = cv(False), cv(True)
    assert np.all(plain - safe > 0) and np.all(plain - safe < 1e-10)
    assert np.all(safe <= jax.vmap(phi2)(xs))


def test_block_digest():
    """The repr (kcache fingerprint, FBBT CSE key) depends on F, the box and the options, not on identity."""
    a = Implicit(lambda x, y: y**2 - x, [0.5], [2.5], name="d")
    b = Implicit(lambda x, y: y**2 - x, [0.5], [2.5], name="d")
    c = Implicit(lambda x, y: y**2 - x, [0.5], [3.0], name="d")
    e = Implicit(lambda x, y: y**2 - 2 * x, [0.5], [2.5], name="d")
    for blk in (a, b, c, e):
        blk(jnp.array([1.0]))
    assert repr(a) == repr(b) and len({repr(a), repr(c), repr(e)}) == 3


@pytest.mark.parametrize("opts", [dict(univariate=False, alphabb=False), dict(univariate=False, alphabb=True),
                                  dict(univariate=True, alphabb=True), dict(univariate=True, alphabb=True, safe=True)],
                         ids=["mccormick", "alphabb", "univariate", "safe"])  # fmt: skip
def test_node_bounds_below_samples(opts):
    """``make_bounder`` lower bounds on random boxes are below sampled values (cubic and coupled cases)."""
    from jaxglobal import make_bounder

    cub = Implicit(lambda x, y: y + y**3 - x, [-1.0], [1.0], name="cubic")
    f1 = lambda x: cub(x)[0] + 2 * (x[0] ** 2 - 0.5) ** 2  # noqa: E731
    rng = np.random.default_rng(0)
    for f, L, U in ((f1, np.array([-1.0]), np.array([1.0])), (phi2, np.asarray(XL), np.asarray(XU))):
        bound = jax.jit(make_bounder(f, **opts))
        n_finite = 0
        for _ in range(12):
            a, b = L + (U - L) * rng.random(L.size), L + (U - L) * rng.random(L.size)
            lo = np.minimum(a, b)
            hi = lo + rng.choice([1.0, 0.3, 0.05]) * (np.maximum(a, b) - lo)
            lb = float(bound(jnp.asarray(lo), jnp.asarray(hi))[0])
            xs = lo + (hi - lo) * rng.random((2000, lo.size))
            assert lb <= float(np.min(jax.vmap(f)(jnp.asarray(xs)))) + 1e-12
            n_finite += np.isfinite(lb)
        assert n_finite >= 6


def _cubic_reference():
    """min y + 2((y + y^3)^2 - 0.5)^2 over y with y + y^3 in [-1, 1]: x = y + y^3 is increasing (no implicit solve)."""
    from scipy.optimize import brentq, minimize_scalar

    yb = brentq(lambda y: y + y**3 - 1, 0, 1)
    h = lambda y: y + 2 * ((y + y**3) ** 2 - 0.5) ** 2  # noqa: E731
    ys = np.linspace(-yb, yb, 20001)
    y0 = ys[np.argmin(h(ys))]
    r = minimize_scalar(h, bounds=(y0 - 1e-3, y0 + 1e-3), method="bounded", options=dict(xatol=1e-13))
    return r.x + r.x**3, r.fun


def test_minimize_cubic_reduced_and_simultaneous():
    from jaxglobal import minimize

    x_ref, f_ref = _cubic_reference()
    cub = Implicit(lambda x, y: y + y**3 - x, [-1.0], [1.0], name="cubic")
    red = minimize(lambda x: cub(x)[0] + 2 * (x[0] ** 2 - 0.5) ** 2, jnp.array([-1.0]), jnp.array([1.0]))
    sim = minimize(lambda z: z[1] + 2 * (z[0] ** 2 - 0.5) ** 2, jnp.array([-1.0, -1.0]), jnp.array([1.0, 1.0]),
                   eq=lambda z: z[1] + z[1] ** 3 - z[0])  # fmt: skip
    for r in (red, sim):
        assert r.status == "optimal" and r.verified
        assert abs(r.fun - f_ref) < 1e-6 and r.lower_bound <= f_ref + 1e-9
    assert abs(red.x[0] - x_ref) < 1e-5


def test_minimize_coupled_with_reduced_constraint():
    from jaxglobal import minimize

    red = minimize(phi2, XL, XU, ineq=g2)
    lo = jnp.concatenate([XL, jnp.zeros(2)])
    hi = jnp.concatenate([XU, jnp.full(2, 0.5)])
    sim = minimize(lambda z: -z[2] ** 2 - z[3] ** 2 + 0.1 * z[0] * z[1], lo, hi,
                   eq=lambda z: F2(z[:2], z[2:]), ineq=lambda z: z[2] * z[3] - 0.04)  # fmt: skip
    for r in (red, sim):
        assert r.status == "optimal" and r.verified
    assert abs(red.fun - sim.fun) < 1e-5
    assert red.lower_bound <= sim.fun + 1e-9 and sim.lower_bound <= red.fun + 1e-9
    assert g2(jnp.asarray(red.x)) <= 1e-6


def test_root_on_state_boundary():
    """A root on the boundary of Y is not certified on boxes that reach it (E is clipped to Y); with slack it is."""
    tight = Implicit(lambda x, y: y**2 - x, [1.0], [2.0], name="tight")
    slack = Implicit(lambda x, y: y**2 - x, [0.9], [2.0], name="slack")
    box = (jnp.array([1.0]), jnp.array([1.1]))
    assert not bool(enclose_state(tight, *box)[2])
    assert bool(enclose_state(slack, *box)[2])
    assert bool(enclose_state(tight, jnp.array([1.05]), jnp.array([1.1]))[2])


# ---------------------------------------------------------------------------
# n = m: the output has the shape of x, but every y_i depends on every x_j
# ---------------------------------------------------------------------------

DIP = np.array([0.6, -0.6])  # off the box diagonal, where a univariate hull of y_i(x_i) samples


def test_as_many_states_as_inputs_minimize():
    F = lambda x, y: jnp.stack([y[0] + jnp.exp(-500 * jnp.sum((x - DIP) ** 2)), y[1] - y[0]])  # noqa: E731
    blk = Implicit(F, [-2.0, -2.0], [2.0, 2.0], name="dip")
    f = lambda x: blk(x)[0] + 0.1 * jnp.sum(x**2)  # noqa: E731
    r = jaxglobal.minimize(f, -jnp.ones(2), jnp.ones(2), time_limit=120)
    assert r.lower_bound <= float(f(jnp.asarray(DIP)))
    assert r.status == "optimal"
    np.testing.assert_allclose(r.x, DIP, atol=1e-2)


@pytest.mark.parametrize("safe", [False, True])
def test_as_many_states_as_inputs_bounds_below_samples(safe):
    """Strongly coupled random blocks y = tanh(B x) - 0.1 C y^3 with dense B and C, n = m = 2."""
    rng = np.random.default_rng(0)
    for k in range(3):
        B, C, w = rng.normal(size=(2, 2)) * 2, rng.uniform(-1, 1, (2, 2)), rng.normal(size=2)
        blk = Implicit(lambda x, y, B=B, C=C: y - jnp.tanh(B @ x) + 0.1 * C @ y**3, [-2.0] * 2, [2.0] * 2, name=f"dense{k}")
        f = lambda x: w @ blk(x)  # noqa: B023, E731
        bound = jax.jit(jaxglobal.make_bounder(f, univariate=True, alphabb=True, safe=safe))
        value = jax.jit(jax.vmap(f))
        n_finite = 0
        for _ in range(10):
            lo = rng.uniform(-1, 0.6, 2)
            hi = lo + rng.uniform(0.05, 0.4, 2)
            lb = float(bound(jnp.asarray(lo), jnp.asarray(hi))[0])
            assert lb <= float(jnp.min(value(jnp.asarray(lo + (hi - lo) * rng.random((2000, 2)))))) + 1e-12
            n_finite += np.isfinite(lb)
        assert n_finite >= 5


def test_newton_accepts_rounding_level_residuals():
    """For states of size 1e7 the rounding of F alone exceeds the absolute ``tol``; the root is still returned."""
    blk = Implicit(lambda x, y: 1.1 * y + 0.3 * x[0] * y - 1e7, [0.0], [1e7], tol=1e-12, name="large")
    xs = jnp.linspace(0.1, 3.0, 200)[:, None]
    np.testing.assert_allclose(jax.vmap(blk)(xs)[:, 0], 1e7 / (1.1 + 0.3 * xs[:, 0]), rtol=1e-13)


def test_newton_rejects_an_unconverged_large_state():
    """The rounding allowance does not accept an iterate that is not a root."""
    blk = Implicit(lambda x, y: y**3 - 1e15 * x, [0.0], [1e6], newton_iters=3, name="unconverged")
    assert np.isnan(blk(jnp.array([1.0]))[0])


@pytest.mark.parametrize("m", [2, 3])
def test_linsolve_point_matrices_not_lost_to_rounding(m):
    """Without ``safe``, the rounding of a point system can empty the Gauss-Seidel intersection: keep the box."""
    rng = np.random.default_rng(0)
    A = rng.normal(size=(50000, m, m))
    A = A[np.linalg.cond(A) < 100]
    B = rng.normal(size=(len(A), m, 1))
    lo, hi, ok = enclose_linsolve(jnp.asarray(A), jnp.asarray(A), jnp.asarray(B), jnp.asarray(B))
    assert bool(jnp.all(ok)) and bool(jnp.all(lo <= hi))
    X = np.linalg.solve(A, B)
    np.testing.assert_allclose(lo, X, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(hi, X, rtol=1e-9, atol=1e-9)


# ---------------------------------------------------------------------------
# Boxes where the block has no root in Y (y is NaN there): FBBT cuts them
# ---------------------------------------------------------------------------

PART = Implicit(lambda x, y: y**2 - x, [1.0], [2.0], name="partial")  # a root in Y only for x in [1, 4]


def test_partly_undefined_objective_closes():
    f = lambda x: (PART(x)[0] - 1.7) ** 2 + 0.1 * jnp.sin(5 * x[0])  # noqa: E731
    r = jaxglobal.minimize(f, jnp.array([0.0]), jnp.array([3.9]), max_iter=200, time_limit=60)
    x = np.linspace(1, 3.9, 200001)
    ref = np.min((np.sqrt(x) - 1.7) ** 2 + 0.1 * np.sin(5 * x))  # closed form, no implicit solve
    assert r.status == "optimal" and abs(r.fun - ref) < 1e-6 and r.lower_bound <= ref + 1e-9


def test_no_root_anywhere_is_infeasible():
    r = jaxglobal.minimize(lambda x: PART(x)[0], jnp.array([0.0]), jnp.array([0.9]), max_iter=50, time_limit=60)
    assert r.status == "infeasible"


def test_optimum_on_the_edge_of_y_closes_with_slack():
    blk = Implicit(lambda x, y: y**2 - x, [0.9], [2.1], name="slack")
    r = jaxglobal.minimize(lambda x: blk(x)[0] + 0.1 * x[0], jnp.array([0.0]), jnp.array([3.9]),
                           ineq=lambda x: jnp.array([1 - blk(x)[0]]), max_iter=200, time_limit=60)  # fmt: skip
    assert r.status == "optimal" and abs(r.fun - 1.1) < 1e-5


@pytest.mark.parametrize("safe", [False, True])
@pytest.mark.parametrize("m", [1, 2])
def test_known_roots_are_never_excluded(m, safe):
    """F = h(y) - x with h not injective: x = h(y) makes any y a root. Boxes with that x at a corner, on an
    edge or inside, and y often on the boundary of Y: the root is in the box and ``none`` is False."""
    from jaxglobal.implicit import _enclose_state

    rng = np.random.default_rng(m)
    n_failed = 0
    for k in range(4):
        B, D = np.eye(m) + 0.4 * rng.normal(size=(m, m)), 0.3 * rng.normal(size=(m, m))
        c = rng.normal(size=m) * 2
        h = lambda y, B=B, D=D, c=c: B @ y + c * jnp.sin(2 * y) + D @ y**2  # noqa: E731
        blk = Implicit(lambda x, y, h=h: h(y) - x, -np.ones(m), np.ones(m), name=f"known{k}")
        u = rng.random((2000, m))
        y = np.where(u < 0.15, -1, np.where(u > 0.85, 1, rng.uniform(-1, 1, (2000, m))))
        x = np.asarray(jax.vmap(h)(jnp.asarray(y)))
        w, t = 10.0 ** rng.uniform(-9, 0.3, (2000, 1)) * rng.random((2000, m)), rng.choice([0.0, 0.5, 1.0], (2000, m))
        lo, hi = np.minimum(x - t * w, x), np.maximum(x + (1 - t) * w, x)
        a, b, ok, none = jax.vmap(lambda p, q: _enclose_state(blk, p, q, safe))(jnp.asarray(lo), jnp.asarray(hi))
        assert not np.any(none) and np.all(a <= y + 1e-9) and np.all(y - 1e-9 <= b)
        n_failed += int(np.sum(~np.asarray(ok)))
    assert n_failed > 100  # the uncertified boxes are the ones this is about


def test_block_used_only_in_a_comparison_keeps_the_box():
    """``y > 1.5`` is False where y is NaN, so f is defined there: bounds valid only at roots are not used."""
    blk = Implicit(lambda x, y: y**2 - x, [1.6], [2.0], name="compared")
    f = lambda x: jnp.where(blk(x)[0] > 1.5, 2.0, 0.0) + (x[0] - 0.77) ** 2  # noqa: E731
    from jaxglobal.fbbt import make_fbbt

    lo, hi, empty = make_fbbt(f)(jnp.array([0.2]), jnp.array([3.9]), 0.5)
    assert not bool(empty) and lo[0] <= 0.77 <= hi[0]
    assert float(jaxglobal.make_bounder(f)(jnp.array([0.2]), jnp.array([3.9]))[0]) <= 0.0


def test_batched_block_with_one_row_only_in_a_comparison_keeps_the_box():
    """Rows of a batched block fail separately: row 0 always exists here, row 1 only for x >= 1 and only in ``>``."""
    from jaxglobal.fbbt import make_fbbt

    def f(x):
        y = jax.vmap(PART)(jnp.stack([2 + 0 * x, x]))[:, 0]
        return y[0] + jnp.where(y[1] > 0.9, 3.0, 0.0)

    assert float(f(jnp.array([0.5]))) < 2  # defined where row 1 has no root
    lo, hi, empty = make_fbbt(f)(jnp.array([0.1]), jnp.array([0.9]), 2.0)
    assert not bool(empty) and lo[0] <= 0.5 <= hi[0]
    lo, hi, empty = make_fbbt(f)(jnp.array([0.1]), jnp.array([3.9]), 2.0)
    assert not bool(empty) and lo[0] <= 0.5 <= hi[0]


def test_slope_sign_does_not_move_a_variable_out_of_the_domain():
    """y' > 0 wherever y exists, but not on all of [0, inf): x must not be fixed at 0, where y is NaN."""
    from jaxglobal.domain import objective_only_bounds

    lo, hi = objective_only_bounds(lambda x: PART(x)[0], None, None, np.array([0.0]), np.array([np.inf]))
    assert lo[0] == 0 and hi[0] == np.inf
