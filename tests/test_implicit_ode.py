"""Backward Euler trajectories as one implicit primitive (``jaxglobal/implicit_ode.py``).

Sampled checks (containment, convexity along segments) are regression tests, not certificates.
The references are closed forms (scalar decay) and a separate BE integrator that unrolls Newton in
Python and differentiates through it (a test reference only; the primitive does not do this).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxglobal  # noqa: F401  (x64)
from jaxglobal import BackwardEuler, interval, minimize
from jaxglobal.alphabb import make_alphabb
from jaxglobal.bnb import make_bounder
from jaxglobal.implicit import point_enclosure
from jaxglobal.implicit_ode import OK, STATE_FAILED, enclose_trajectory, grid


@pytest.fixture(autouse=True)
def _drop_compiled_functions():
    """Free each test's compiled functions. Kept until the end of the file they hold about 60,000 memory
    mappings, close to the Linux default limit per process (``vm.max_map_count`` = 65,530), and XLA aborts there."""
    yield
    jax.clear_caches()

# ---------------------------------------------------------------------------
# Scalar decay y' = -theta y: y_k = prod_j 1 / (1 + h_j theta)
# ---------------------------------------------------------------------------

TIMES = np.array([0.0, 0.1, 0.25, 0.3, 0.6, 1.0])  # uneven steps
H = np.diff(TIMES)
DECAY = BackwardEuler(lambda t, y, th: -th[0] * y, [1.0], TIMES, [0.0], [1.5], name="decay")


def decay_exact(th):
    """``(y, dy/dth, d2y/dth2)`` at every grid point after t_0."""
    c = 1 + np.outer(th, H) if np.ndim(th) else 1 + th * H
    y = np.cumprod(1 / c)
    s1 = np.cumsum(H / c)
    s2 = np.cumsum((H / c) ** 2)
    return y, -y * s1, y * (s1**2 + s2)


def test_decay_point_and_derivatives():
    for th in (0.3, 1.0, 4.0):
        y, dy, d2y = decay_exact(th)
        X = jnp.array([th])
        assert np.allclose(DECAY(X)[:, 0], y, rtol=1e-13, atol=0)
        assert np.allclose(jax.jacfwd(DECAY)(X)[:, 0, 0], dy, rtol=1e-12, atol=0)
        assert np.allclose(jax.jacrev(DECAY)(X)[:, 0, 0], dy, rtol=1e-12, atol=0)
        assert np.allclose(jax.hessian(DECAY)(X)[:, 0, 0, 0], d2y, rtol=1e-12, atol=0)
    ths = jnp.linspace(0.5, 3.0, 6)[:, None]
    assert np.allclose(jax.jit(jax.vmap(DECAY))(ths)[:, -1, 0], [decay_exact(float(t))[0][-1] for t in ths[:, 0]])
    with pytest.raises(NotImplementedError):  # third derivatives: no rule
        jax.jacfwd(jax.hessian(DECAY))(jnp.array([1.0]))


@pytest.mark.parametrize("safe", [False, True])
def test_decay_enclosures(safe):
    lo, hi = jnp.array([1.0]), jnp.array([2.0])
    (Y, S, T), status = enclose_trajectory(DECAY, lo, hi, order=2, safe=safe)
    assert np.all(np.asarray(status) == OK)
    # the reference is float64 numpy: allow its rounding (a few ulps) at the box ends
    for th in np.linspace(1.0, 2.0, 41):
        for (a, b), v in zip((Y, S, T), decay_exact(th)):
            a, b, tol = np.asarray(a).reshape(-1), np.asarray(b).reshape(-1), 1e-15 * np.abs(v)
            assert np.all(a <= v + tol) and np.all(v - tol <= b)
    # the derivative values the relaxation interpreter returns are these enclosures
    g = interval(lambda x: jax.grad(lambda z: DECAY(z)[-1, 0])(x)[0], safe=safe)(lo, hi)
    assert g[0] <= decay_exact(1.0)[1][-1] and decay_exact(2.0)[1][-1] <= g[1]


# ---------------------------------------------------------------------------
# A coupled nonlinear two-state ODE: 3 parameters, 16 steps, 6 measurement times
# ---------------------------------------------------------------------------

TAU = np.array([0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0])
GT, ROWS = grid(TAU, 0.08)
Y0 = np.array([1.0, 0.2])
YLO, YHI = [-0.2, -0.2], [1.5, 1.5]


def rhs2(t, y, th):
    return jnp.stack([-th[0] * y[0] ** 2 - th[2] * y[0] * y[1], th[0] * y[0] ** 2 - th[1] * y[1] + 0.5 * th[2] * y[0] * y[1]])


CPL = BackwardEuler(rhs2, Y0, GT, YLO, YHI, name="coupled")
ZDATA = np.array([[0.8, 0.3], [0.68, 0.33], [0.55, 0.36], [0.47, 0.36], [0.38, 0.35], [0.31, 0.33]])
XL, XU = jnp.array([0.5, 0.5, 0.0]), jnp.array([3.0, 2.0, 1.0])


def phi(th):
    return jnp.sum((CPL(th)[ROWS] - ZDATA) ** 2)


def be_reference(th, times=GT, iters=8):
    """Backward Euler by a fixed number of Newton iterations per step (2x2 solves by Cramer's rule),
    differentiated by plain AD through the iterations."""

    def step(y, th_h):
        t, h = th_h

        def newton(_, z):
            J = jax.jacfwd(lambda w: w - y - h * rhs2(t, w, th))(z)
            r = z - y - h * rhs2(t, z, th)
            det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
            return z - jnp.stack([J[1, 1] * r[0] - J[0, 1] * r[1], J[0, 0] * r[1] - J[1, 0] * r[0]]) / det

        z = jax.lax.fori_loop(0, iters, newton, y)
        return z, z

    return jax.lax.scan(step, jnp.asarray(Y0), (jnp.asarray(times[1:]), jnp.asarray(np.diff(times))))[1]


def _samples(lo, hi, k, seed=0):
    rng = np.random.default_rng(seed)
    return jnp.asarray(lo + (hi - lo) * rng.random((k, lo.size)))


def test_coupled_against_reference():
    assert CPL.N == 16 and ROWS.tolist() == [1, 3, 5, 7, 11, 15]
    ref_phi = lambda th: jnp.sum((be_reference(th)[ROWS] - ZDATA) ** 2)  # noqa: E731
    ref = jax.jit(lambda th: (be_reference(th), jax.jacfwd(be_reference)(th), jax.grad(ref_phi)(th),
                              jax.hessian(ref_phi)(th)))  # fmt: skip
    for th in _samples(np.asarray(XL), np.asarray(XU), 4):
        Y, S, g, Hs = ref(th)
        assert np.allclose(CPL(th), Y, rtol=1e-12, atol=1e-14)
        assert np.allclose(jax.jacfwd(CPL)(th), S, rtol=1e-10, atol=1e-13)
        assert np.allclose(jax.grad(phi)(th), g, rtol=1e-10, atol=1e-13)
        assert np.allclose(jax.hessian(phi)(th), Hs, rtol=1e-9, atol=1e-12)
    # batched and jitted
    ths = _samples(np.asarray(XL), np.asarray(XU), 5, seed=1)
    assert np.allclose(jax.jit(jax.vmap(phi))(ths), [phi(t) for t in ths], rtol=1e-14)
    assert np.allclose(jax.vmap(jax.grad(phi))(ths), jnp.stack([jax.grad(phi)(t) for t in ths]), rtol=1e-13)


def _random_boxes(k, width, seed=0):
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(XL), np.asarray(XU)
    w = width * (hi - lo)
    a = lo + (hi - lo - w) * rng.random((k, lo.size))
    return [(jnp.asarray(b), jnp.asarray(b + w)) for b in a]


@pytest.mark.parametrize("safe", [False, True])
def test_coupled_enclosures_and_bounds(safe):
    """On random boxes: Y, S, T, grad and Hessian enclosures contain samples; the node lower bound
    (alphaBB and McCormick, Frank-Wolfe) is below every sampled objective value."""
    bound = jax.jit(make_bounder(phi, alphabb=True, safe=safe))
    ival = {o: jax.jit(lambda a, b, o=o: enclose_trajectory(CPL, a, b, o, safe)) for o in (2,)}
    gI = interval(jax.jacfwd(phi), safe=safe)  # (reverse mode adds scatter-add, which has no interval rule)
    hI = interval(jax.jacfwd(jax.jacfwd(phi)), safe=safe)
    for lo, hi in _random_boxes(4, 0.1) + _random_boxes(2, 0.3, seed=1):
        (Y, S, T), status = ival[2](lo, hi)
        assert np.all(np.asarray(status) == OK)
        xs = jnp.concatenate([_samples(np.asarray(lo), np.asarray(hi), 32), lo[None], hi[None]])
        Ys = jax.vmap(CPL)(xs)
        Ss = jax.vmap(jax.jacfwd(CPL))(xs)
        Ts = jax.vmap(jax.hessian(CPL))(xs)
        for (a, b), v in zip((Y, S, T), (Ys, Ss, Ts)):
            assert np.all(np.isfinite(a)) and np.all(a <= v) and np.all(v <= b)
        G, Hs = gI(lo, hi), hI(lo, hi)
        assert np.all(G[0] <= jax.vmap(jax.grad(phi))(xs)) and np.all(jax.vmap(jax.grad(phi))(xs) <= G[1])
        hs = jax.vmap(jax.hessian(phi))(xs)
        assert np.all(Hs[0] <= hs) and np.all(hs <= Hs[1]) and np.all(np.isfinite(Hs[0]))
        lb = float(bound(lo, hi)[0])
        fs = jax.vmap(phi)(xs)
        assert np.isfinite(lb) and lb <= float(fs.min())


@pytest.mark.parametrize("safe", [False, True])
def test_coupled_alphabb_built(safe):
    """alphaBB is built (traced Hessian under the compile guard), not silently skipped; cv <= phi and
    convex along sampled segments; with ``safe`` cv is below the plain one by a small margin."""
    prep, app = make_alphabb(phi, safe=safe)
    assert prep.path(XL) == "traced"
    lo, hi = _random_boxes(1, 0.2, seed=3)[0]
    data = prep(lo, hi)
    assert np.all(np.isfinite(data[0])) and np.all(np.isfinite(data[1]))
    xs = _samples(np.asarray(lo), np.asarray(hi), 64)
    cv = jax.vmap(lambda x: app(x, lo, hi, data)[0][0])(xs)
    assert np.all(cv <= jax.vmap(phi)(xs))
    rng = np.random.default_rng(0)
    for _ in range(10):
        p, q = (lo + (hi - lo) * rng.random(3) for _ in range(2))
        t = jnp.linspace(0, 1, 21)[:, None]
        seg = jax.vmap(lambda x: app(x, lo, hi, data)[0][0])(p + t * (q - p))
        assert np.all(np.diff(seg, 2) >= -1e-12)
    if safe:
        p0, a0 = make_alphabb(phi)
        d0 = p0(lo, hi)
        plain = jax.vmap(lambda x: a0(x, lo, hi, d0)[0][0])(xs)
        assert np.all(plain - cv > 0) and np.all(plain - cv < 1e-8)


def test_certified_point_value():
    """With ``safe`` the point-box enclosure contains the float64 value (ulp widening of every
    primitive); without it the ends are plain float64 results and can miss by rounding."""
    th = jnp.array([1.4, 0.9, 0.3])
    a, b = point_enclosure(phi, th, safe=True)
    assert a <= phi(th) <= b and b - a < 1e-12
    a, b = point_enclosure(phi, th, safe=False)
    assert abs(a - phi(th)) < 1e-15 and abs(b - phi(th)) < 1e-15


# ---------------------------------------------------------------------------
# Failure cases: a reported failure or no bound, never a false finite bound
# ---------------------------------------------------------------------------


def test_wide_box_no_bound():
    """Gasoil kinetics on theta in [0, 20]^3: the first step is not certified, so every state is
    unbounded and the objective keeps only the trivial bound 0 of a sum of squares."""
    from jaxglobal.applications.kinetics import GASOIL_TAU, GASOIL_Z

    t, r = grid(GASOIL_TAU, 0.1)
    ode = BackwardEuler(lambda t, y, th: jnp.stack([-(th[0] + th[2]) * y[0] ** 2, th[0] * y[0] ** 2 - th[1] * y[1]]),
                        [1.0, 0.0], t, [-0.1, -0.1], [1.1, 1.1], name="gasoil_t")  # fmt: skip
    f = lambda th: jnp.sum((ode(th)[r] - GASOIL_Z[1:]) ** 2)  # noqa: E731
    lo, hi = jnp.zeros(3), jnp.full(3, 20.0)
    (Y,), status = enclose_trajectory(ode, lo, hi, order=0)
    assert int(status[0]) == STATE_FAILED and np.all(np.isinf(Y[0])) and np.all(np.isinf(Y[1]))
    assert float(interval(f)(lo, hi)[0]) == 0.0
    assert float(make_bounder(f, alphabb=True)(lo, hi)[0]) == 0.0
    # a narrow box is certified on every step
    lo, hi = jnp.array([15.0, 9.0, 0.0]), jnp.array([16.0, 10.0, 1.0])
    assert np.all(np.asarray(enclose_trajectory(ode, lo, hi, order=0)[1]) == OK)
    assert np.isfinite(interval(f)(lo, hi)[0])


def test_trajectory_leaves_state_box():
    # y' = theta y grows past the state box [0, 1.5]: point NaN from that step on, enclosure failure
    grow = BackwardEuler(lambda t, y, th: th[0] * y, [1.0], np.linspace(0, 1, 6), [0.0], [1.5], name="grow")
    y = np.asarray(grow(jnp.array([1.0])))[:, 0]
    exact = np.cumprod(np.full(5, 1 / (1 - 0.2 * 1.0)))  # 1.25, 1.5625, ...
    ok = exact <= 1.5
    assert np.allclose(y[ok], exact[ok]) and np.all(np.isnan(y[~ok]))
    (Y,), status = enclose_trajectory(grow, jnp.array([0.95]), jnp.array([1.0]), order=0)
    k = int(np.argmax(~ok))
    assert np.all(np.asarray(status[:k]) == OK) and int(status[k]) == STATE_FAILED
    assert np.all(np.isinf(np.asarray(Y[0])[k:])) and np.all(np.isfinite(np.asarray(Y[0])[:k]))


def test_two_roots_in_state_box():
    """y' = theta y^2, y0 = 0.5, h = 0.5, theta = 0.5: G has the roots 2 -+ sqrt(2) (0.586, 3.414).
    With both in the state box no step is certified; with one (Y = [0, 1.5], where G_y = 1 - y/2 > 0)
    every step is."""
    t = np.array([0.0, 0.5])
    both = BackwardEuler(lambda t, y, th: th[0] * y**2, [0.5], t, [0.0], [4.0], name="two")
    one = BackwardEuler(lambda t, y, th: th[0] * y**2, [0.5], t, [0.0], [1.5], name="one")
    lo, hi = jnp.array([0.5]), jnp.array([0.5 + 1e-6])
    assert int(enclose_trajectory(both, lo, hi, order=0)[1][0]) == STATE_FAILED
    (Y,), status = enclose_trajectory(one, lo, hi, order=0)
    assert int(status[0]) == OK and Y[0][0, 0] <= 2 - np.sqrt(2) <= Y[1][0, 0]
    assert np.isclose(one(jnp.array([0.5]))[0, 0], 2 - np.sqrt(2), rtol=1e-13)


def test_root_on_state_boundary():
    """Gasoil with theta_1 = 0 keeps y_2 = 0, on the boundary of the state box [0, 1.1]. The point
    solve returns it, and on a point box the enclosure is exact and certified; on a box with
    theta_1 in [0, 0.1] the Krawczyk image leaves the domain and the first step fails. Slack below
    0 (as in benchmarks/ode_ab.py) restores the certificate."""
    rhs = lambda t, y, th: jnp.stack([-(th[0] + th[2]) * y[0] ** 2, th[0] * y[0] ** 2 - th[1] * y[1]])  # noqa: E731
    t = np.linspace(0, 0.3, 4)
    tight = BackwardEuler(rhs, [1.0, 0.0], t, [0.0, 0.0], [1.1, 1.1], name="tight")
    slack = BackwardEuler(rhs, [1.0, 0.0], t, [-0.1, -0.1], [1.1, 1.1], name="slack")
    th = jnp.array([0.0, 1.0, 2.0])
    assert np.allclose(tight(th), slack(th)) and np.all(tight(th)[:, 1] == 0)
    assert np.all(np.asarray(enclose_trajectory(tight, th, th, order=0)[1]) == OK)
    lo, hi = th, th + 0.1
    assert int(enclose_trajectory(tight, lo, hi, order=0)[1][0]) == STATE_FAILED
    assert np.all(np.asarray(enclose_trajectory(slack, lo, hi, order=2)[1]) == OK)


def test_nonsmooth_rhs_no_alphabb():
    ode = BackwardEuler(lambda t, y, th: -th[0] * jnp.abs(y - 0.5), [1.0], [0.0, 0.1, 0.2], [0.0], [1.5], name="kink")
    prep, _ = make_alphabb(lambda th: ode(th)[-1, 0])
    assert prep(jnp.array([1.0]), jnp.array([2.0])) is None


def test_parameter_count_fixed():
    ode = BackwardEuler(lambda t, y, th: -th[0] * y, [1.0], [0.0, 0.1], [0.0], [1.5], name="p")
    ode(jnp.array([1.0]))
    with pytest.raises(ValueError):
        ode(jnp.array([1.0, 2.0]))


def test_digest():
    """The repr (kcache fingerprint, FBBT CSE key) depends on the map, grid and box, not on identity."""
    f = lambda t, y, th: -th[0] * y  # noqa: E731
    a = BackwardEuler(f, [1.0], [0.0, 0.1, 0.2], [0.0], [1.5], name="d")
    b = BackwardEuler(f, [1.0], [0.0, 0.1, 0.2], [0.0], [1.5], name="d")
    c = BackwardEuler(f, [1.0], [0.0, 0.1, 0.3], [0.0], [1.5], name="d")
    for o in (a, b, c):
        o(jnp.array([1.0]))
    assert repr(a) == repr(b) != repr(c)


# ---------------------------------------------------------------------------
# Global search
# ---------------------------------------------------------------------------


def test_decay_fit_minimize():
    """Exact data from theta = 1.3: the global minimum 0 at theta = 1.3 on [0.1, 5]."""
    data = jnp.asarray(decay_exact(1.3)[0])
    r = minimize(lambda th: jnp.sum((DECAY(th)[:, 0] - data) ** 2), jnp.array([0.1]), jnp.array([5.0]),
                 abs_tol=1e-10, time_limit=120)  # fmt: skip
    assert r.status == "optimal" and r.verified
    assert abs(r.x[0] - 1.3) < 1e-4 and r.lower_bound <= r.fun <= 1e-10


# ---------------------------------------------------------------------------
# p = m: a row of Y has the shape of theta, but every state depends on every parameter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("safe", [False, True])
def test_as_many_states_as_parameters_bounds_below_samples(safe):
    ode = BackwardEuler(lambda t, y, th: jnp.stack([-th[0] * y[0] + th[1] * y[1], th[0] * y[0] - 2 * th[1] * y[1] ** 2]),
                        [1.0, 0.5], np.linspace(0, 1, 6), [-0.5, -0.5], [2.5, 2.5], name="square2")  # fmt: skip
    rng = np.random.default_rng(0)
    n_finite = 0
    for w in ([1.0, 0.0], [0.0, 1.0], [1.0, -1.0], [-1.0, 0.5]):
        f = lambda th: jnp.asarray(w) @ ode(th)[-1]  # noqa: B023, E731
        bound = jax.jit(make_bounder(f, univariate=True, alphabb=True, safe=safe))
        value = jax.jit(jax.vmap(f))
        for _ in range(8):
            lo = rng.uniform(0.2, 1.5, 2)
            hi = lo + rng.uniform(0.05, 0.4, 2)
            lb = float(bound(jnp.asarray(lo), jnp.asarray(hi))[0])
            assert lb <= float(jnp.min(value(jnp.asarray(lo + (hi - lo) * rng.random((1000, 2)))))) + 1e-12
            n_finite += np.isfinite(lb)
    assert n_finite >= 16


def test_large_states():
    """Decay from 1e5: the rounding of a step's residual is above the absolute ``tol = 1e-12``."""
    big = BackwardEuler(lambda t, y, th: -th[0] * y, [1e5], TIMES, [-1e4], [1.5e5], name="big")
    ths = jnp.linspace(0.1, 3.0, 300)
    ref = jnp.stack([1e5 * decay_exact(float(t))[0] for t in ths])
    np.testing.assert_allclose(jax.jit(jax.vmap(big))(ths[:, None])[:, :, 0], ref, rtol=1e-12)


# ---------------------------------------------------------------------------
# Parameters for which the trajectory leaves the state box (NaN from that step on): FBBT cuts them
# ---------------------------------------------------------------------------

LOGISTIC = BackwardEuler(lambda t, y, th: th[0] * y - th[1] * y**2, [1.0], np.linspace(0, 1, 9), [0.0], [1.5], name="logistic")


def test_fit_closes_when_trajectories_leave_the_state_box():
    z = jnp.array([1.1, 1.0, 1.2, 1.15, 1.3, 1.2, 1.35, 1.3])
    f = lambda th: jnp.sum((LOGISTIC(th)[:, 0] - z) ** 2)  # noqa: E731
    lo, hi = jnp.array([0.0, 0.0]), jnp.array([4.0, 1.0])
    r = minimize(f, lo, hi, max_iter=300, time_limit=60)
    g = jnp.stack(jnp.meshgrid(jnp.linspace(0, 4, 201), jnp.linspace(0, 1, 101)), -1).reshape(-1, 2)
    v = np.asarray(jax.vmap(f)(g))
    assert np.isnan(v).mean() > 0.3  # a large part of the box has no trajectory in the state box
    assert r.status == "optimal" and r.lower_bound <= np.nanmin(v)


@pytest.mark.parametrize("use", ["all_steps", "first_step", "late_in_comparison", "late_in_where"])
def test_fbbt_keeps_every_defined_point(use):
    """A step can fail while earlier ones exist: f may be defined there, and no such theta with f <= cutoff is cut."""
    from jaxglobal.fbbt import make_fbbt

    f = {"all_steps": lambda x: jnp.sum((LOGISTIC(x) - 1.2) ** 2),
         "first_step": lambda x: LOGISTIC(x)[0, 0] * x[1] - x[0],
         "late_in_comparison": lambda x: LOGISTIC(x)[0, 0] + jnp.where(LOGISTIC(x)[-1, 0] > -0.1, 3.0, 0.0) - x[0],
         "late_in_where": lambda x: LOGISTIC(x)[0, 0] + jnp.where(x[0] > 1.5, x[1], LOGISTIC(x)[-1, 0])}[use]  # fmt: skip
    rng = np.random.default_rng(0)
    lo = np.stack([rng.uniform(-2, 3, 250), rng.uniform(0, 2, 250)], 1)
    hi = lo + 10.0 ** rng.uniform(-2.5, 0.4, (250, 2))
    X = lo[:, None] + (hi - lo)[:, None] * rng.random((250, 100, 2))
    v = np.asarray(jax.jit(jax.vmap(jax.vmap(f)))(jnp.asarray(X)))
    cut = np.where(rng.random(250) < 0.4, np.inf, rng.normal(size=250))
    L, H, empty = map(np.asarray, jax.jit(jax.vmap(make_fbbt(f)))(jnp.asarray(lo), jnp.asarray(hi), jnp.asarray(cut)))
    good = np.isfinite(v) & (v <= cut[:, None])
    lost = empty[:, None] | np.any((X < L[:, None] - 1e-9) | (X > H[:, None] + 1e-9), axis=-1)
    assert good.sum() > 1000
    assert not np.any(good & lost)


def test_right_hand_side_singular_at_y0():
    """log(y) is -inf at y0 = 0, outside Y = [0.05, 2]: Newton starts from y0 clipped to Y, not at the singularity."""
    ode = BackwardEuler(lambda t, y, th: -th[0] * jnp.log(y), [0.0], np.linspace(0, 1, 6), [0.05], [2.0], name="log0")
    y = np.asarray(ode(jnp.array([1.0])))[:, 0]
    assert np.all(np.isfinite(y))
    prev = np.concatenate([[0.0], y[:-1]])
    np.testing.assert_allclose(y - prev + 0.2 * np.log(y), 0, atol=1e-12)  # each y solves its step
