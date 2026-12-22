"""GP predictions (jaxglobal/gp.py): gp_std matches the formula, relaxes soundly, and tightens solves."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxglobal  # noqa: F401  (enables x64)
from jaxglobal import kernels, make_bounder, minimize
from jaxglobal.gp import gp_mean, gp_std
from jaxglobal.relax import relax

LO, HI = np.array([-1.0, -1.0]), np.array([1.0, 1.0])


def trained(kernel="matern52", noise=1e-6, n_train=15, seed=0):
    """A small 2-D GP: training inputs, length scales, A = K^-1, alpha, sf2."""
    rng = np.random.default_rng(seed)
    Z = rng.uniform(-1, 1, (n_train, 2))
    ls, sf2 = np.array([0.5, 0.7]), 1.3
    d = (((Z[:, None] - Z[None]) / ls) ** 2).sum(-1)
    K = sf2 * np.asarray(kernels.KERNELS[kernel](jnp.asarray(d))) + noise * np.eye(n_train)
    A = np.linalg.inv(K)
    y = np.sin(3 * Z[:, 0]) + Z[:, 1] ** 2
    return Z, ls, A, A @ y, sf2


def formula(Z, ls, A, sf2, kernel):
    def std(x):
        k = sf2 * kernels.KERNELS[kernel](jnp.sum(((x - Z) / ls) ** 2, axis=-1))
        return jnp.sqrt(jnp.maximum(sf2 - k @ A @ k, 1e-12))

    return std


def boxes(rng, n):
    yield LO, HI
    for i in range(n):
        a, b = rng.uniform(LO, HI), rng.uniform(LO, HI)
        if i % 2:
            w = (HI - LO) * 10.0 ** rng.uniform(-3, -1)
            yield np.maximum(LO, a - w), np.minimum(HI, a + w)
        else:
            yield np.minimum(a, b), np.maximum(a, b)


@pytest.mark.parametrize("kernel", ["matern52", "se", "matern32"])
def test_matches_formula(kernel):
    Z, ls, A, _, sf2 = trained(kernel)
    f, g = (lambda x: gp_std(x, Z, ls, A, sf2, kernel=kernel)), formula(Z, ls, A, sf2, kernel)
    X = jnp.asarray(np.random.default_rng(1).uniform(-1, 1, (20, 2)))
    # gp_std evaluates sf2 - ||W^T k||^2 (A = W W^T), the formula sf2 - k^T A k: equal up to rounding
    # of the cancellation sf2 - (~sf2) where sigma is small
    np.testing.assert_allclose(jax.jit(jax.vmap(f))(X), jax.vmap(g)(X), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(jax.vmap(jax.grad(f))(X), jax.vmap(jax.grad(g))(X), rtol=1e-7, atol=1e-9)
    if kernel != "matern32":  # matern32's k'' is infinite at a training point; elsewhere fine
        np.testing.assert_allclose(jax.hessian(f)(X[0]), jax.hessian(g)(X[0]), rtol=1e-6, atol=1e-8)


def test_lipschitz_bound_holds():
    """|sigma(x) - sigma(c)| <= sqrt(2 sf2 (1 - kernel(d(x, c)))): the inequality the rule relies on."""
    for noise in (1e-6, 1e-2):
        Z, ls, A, _, sf2 = trained(noise=noise)
        g = jax.vmap(formula(Z, ls, A, sf2, "matern52"))
        rng = np.random.default_rng(2)
        X, C = jnp.asarray(rng.uniform(-1, 1, (5000, 2))), jnp.asarray(rng.uniform(-1, 1, (5000, 2)))
        h = jnp.sqrt(2 * sf2 * (1 - kernels.matern52(jnp.sum(((X - C) / ls) ** 2, axis=1))))
        assert float(jnp.max(jnp.abs(g(X) - g(C)) - h)) <= 1e-9


@pytest.mark.parametrize("safe", [False, True], ids=["plain", "safe"])
@pytest.mark.parametrize("noise", [1e-6, 1e-2])
@pytest.mark.parametrize("kernel", ["matern52", "se", "matern32"])
def test_relaxation_sound(kernel, noise, safe):
    Z, ls, A, _, sf2 = trained(kernel, noise)
    f = lambda x: gp_std(x, Z, ls, A, sf2, kernel=kernel)  # noqa: E731
    g = jax.vmap(formula(Z, ls, A, sf2, kernel))
    rf = jax.jit(jax.vmap(relax(f, safe=safe), in_axes=(0, None, None)))
    rng = np.random.default_rng(3)
    for lo, hi in boxes(rng, 12):
        X = np.concatenate([rng.uniform(lo, hi, (500, 2)), np.array([lo, hi, [lo[0], hi[1]], [hi[0], lo[1]]])])
        m, F = rf(X, lo, hi), np.asarray(g(jnp.asarray(X)))
        tol = 1e-9 * (1 + np.abs(F).max())
        assert np.all(m.lo <= F + tol) and np.all(F <= m.hi + tol)
        assert np.all(m.cv <= F + tol) and np.all(F <= m.cc + tol)


def test_cuts_valid():
    Z, ls, A, alpha, sf2 = trained()
    f = lambda x: gp_mean(x, Z, ls, alpha, sf2) - 2.0 * gp_std(x, Z, ls, A, sf2)  # noqa: E731  (LCB)
    rng = np.random.default_rng(4)
    for lo, hi in boxes(rng, 6):
        lo, hi = jnp.asarray(lo), jnp.asarray(hi)
        cv = jax.jit(lambda x: relax(f)(x, lo, hi).cv)
        vg = jax.jit(jax.value_and_grad(cv))
        X = jnp.asarray(rng.uniform(lo, hi, (400, 2)))
        CV = jax.vmap(cv)(X)
        for x0 in np.concatenate([np.array([lo, hi]), rng.uniform(lo, hi, (4, 2))]):
            v, gr = vg(jnp.asarray(x0))
            if np.isfinite(v) and np.all(np.isfinite(gr)):
                assert np.max(v + (X - x0) @ gr - CV) <= 1e-8 * (1 + np.abs(CV).max())


def test_node_bound_below_sampled_min():
    Z, ls, A, alpha, sf2 = trained()
    lcb = lambda x: gp_mean(x, Z, ls, alpha, sf2) - 2.0 * gp_std(x, Z, ls, A, sf2)  # noqa: E731
    bound = jax.jit(make_bounder(lcb, univariate=True, alphabb=True))
    fv = jax.jit(jax.vmap(lcb))
    rng = np.random.default_rng(5)
    for lo, hi in boxes(rng, 8):
        lb = float(bound(jnp.asarray(lo), jnp.asarray(hi))[0])
        fmin = float(np.min(fv(jnp.asarray(rng.uniform(lo, hi, (4000, 2))))))
        assert lb <= fmin + 1e-9 * (1 + abs(fmin))


def test_chance_constraint_certified_and_tighter():
    """min -mean s.t. mean + 2 std <= c: same optimum as the formula, in fewer nodes."""
    Z, ls, A, alpha, sf2 = trained(noise=1e-4)
    obj = lambda x: -gp_mean(x, Z, ls, alpha, sf2)  # noqa: E731
    c = 0.5  # binds: the unconstrained maximizer of the mean violates it
    con_p = lambda x: gp_mean(x, Z, ls, alpha, sf2) + 2.0 * gp_std(x, Z, ls, A, sf2) - c  # noqa: E731
    std_f = formula(Z, ls, A, sf2, "matern52")
    con_f = lambda x: gp_mean(x, Z, ls, alpha, sf2) + 2.0 * std_f(x) - c  # noqa: E731
    rp = minimize(obj, LO, HI, ineq=con_p, abs_tol=1e-3, rel_tol=1e-3, time_limit=120)
    rf = minimize(obj, LO, HI, ineq=con_f, abs_tol=1e-3, rel_tol=1e-3, time_limit=120)
    assert rp.status == "optimal"
    if rf.status == "optimal":
        assert abs(rp.fun - rf.fun) <= 2e-3 * (1 + abs(rf.fun))
        assert rp.nodes <= rf.nodes, (rp.nodes, rf.nodes)
    assert rp.lower_bound <= rf.fun + 1e-6


def test_relaxation_sound_5d():
    """A 5-D GP: the bounds do not depend on the input dimension being small."""
    rng = np.random.default_rng(6)
    Z, ls, sf2 = rng.uniform(-1, 1, (25, 5)), np.full(5, 0.8), 0.9
    d = (((Z[:, None] - Z[None]) / ls) ** 2).sum(-1)
    A = np.linalg.inv(sf2 * np.asarray(kernels.matern52(jnp.asarray(d))) + 1e-5 * np.eye(25))
    f = lambda x: gp_std(x, Z, ls, A, sf2)  # noqa: E731
    g = jax.vmap(formula(Z, ls, A, sf2, "matern52"))
    rf = jax.jit(jax.vmap(relax(f), in_axes=(0, None, None)))
    for i in range(10):
        c = rng.uniform(-1, 1, 5)
        w = 10.0 ** rng.uniform(-2, 0) * np.ones(5)
        lo, hi = c - w / 2, c + w / 2
        X = rng.uniform(lo, hi, (800, 5))
        m, F = rf(X, lo, hi), np.asarray(g(jnp.asarray(X)))
        tol = 1e-9 * (1 + np.abs(F).max())
        assert np.all(m.cv <= F + tol) and np.all(F <= m.cc + tol)
        assert np.all(m.lo <= F + tol) and np.all(F <= m.hi + tol)


@pytest.mark.parametrize("kernel", ["matern52", "se"])
def test_std_taylor_model_holds(kernel):
    """|sigma(x) - sqrt(q(x - c))| <= e(s), q the posterior variance of f(c) + grad f(c).delta, in its closed
    form sf2 + sum_j D_j delta_j^2 - ||w + Jw delta||^2: what the first-order rule relies on."""
    phi, d1 = kernels.KERNELS[kernel], jax.grad(kernels.KERNELS[kernel])
    for noise in (1e-6, 1e-2):
        Z, ls, A, _, sf2 = trained(kernel, noise)
        sd = formula(Z, ls, A, sf2, kernel)
        W = jnp.linalg.cholesky(0.5 * (A + A.T))

        def wk(u):
            return W.T @ (sf2 * phi(jnp.sum(((u - Z) / ls) ** 2, axis=-1)))

        def gap(x, c):
            dl = x - c
            w, Jw = wk(c), jax.jacfwd(wk)(c)
            q = sf2 + jnp.sum(-2 * sf2 * d1(0.0) / ls**2 * dl**2) - jnp.sum((w + Jw @ dl) ** 2)
            s = jnp.sum((dl / ls) ** 2)
            e = jnp.sqrt(jnp.maximum(2 * sf2 * (1 - phi(s) + 2 * s * d1(s) - s * d1(0.0)), 0.0))
            return jnp.abs(sd(x) - jnp.sqrt(jnp.maximum(q, 0.0))) - e

        rng = np.random.default_rng(9)
        C = jnp.asarray(np.concatenate([rng.uniform(-1, 1, (2000, 2)), np.repeat(Z, 20, axis=0)]))  # also at the data
        X = C + jnp.asarray(rng.normal(size=C.shape)) * 10.0 ** jnp.asarray(rng.uniform(-4, 0, (len(C), 1)))
        assert float(jnp.max(jax.vmap(gap)(X, C))) <= 1e-7  # sd's own floor sqrt(1e-12) and rounding


def test_std_relaxation_sound_composite_and_5d():
    """The input a relaxed function of the variables (5-D), and tiny boxes at the training points."""
    rng = np.random.default_rng(10)
    Z, ls, sf2 = rng.uniform(-1, 1, (25, 5)), np.full(5, 0.8), 0.9
    d = (((Z[:, None] - Z[None]) / ls) ** 2).sum(-1)
    A = np.linalg.inv(sf2 * np.asarray(kernels.matern52(jnp.asarray(d))) + 1e-6 * np.eye(25))
    M = rng.normal(size=(5, 5)) / 3
    f = lambda z: gp_std(jnp.tanh(M @ z + z**2), Z, ls, A, sf2)  # noqa: E731
    g = jax.vmap(lambda z: formula(Z, ls, A, sf2, "matern52")(jnp.tanh(M @ z + z**2)))
    fd = lambda x: gp_std(x, Z, ls, A, sf2)  # noqa: E731
    gd = jax.vmap(formula(Z, ls, A, sf2, "matern52"))
    rf, rd = jax.jit(jax.vmap(relax(f), in_axes=(0, None, None))), jax.jit(jax.vmap(relax(fd), in_axes=(0, None, None)))
    for i in range(16):
        w = 10.0 ** rng.uniform(-4, 0) * np.ones(5)
        if i % 2:  # around a training point: sigma near its noise floor
            c, rel, fun = Z[i % 25] + rng.uniform(-1, 1, 5) * w / 4, rd, gd
        else:
            c, rel, fun = rng.uniform(-1, 1, 5), rf, g
        lo, hi = c - w / 2, c + w / 2
        X = rng.uniform(lo, hi, (800, 5))
        m, F = rel(X, lo, hi), np.asarray(fun(jnp.asarray(X)))
        tol = 1e-9 * (1 + np.abs(F).max())
        assert np.all(m.cv <= F + tol) and np.all(F <= m.cc + tol)
        assert np.all(m.lo <= F + tol) and np.all(F <= m.hi + tol)


def test_std_cuts_valid_both_sides():
    Z, ls, A, _, sf2 = trained()
    f = lambda x: gp_std(x, Z, ls, A, sf2)  # noqa: E731
    rng = np.random.default_rng(11)
    for lo, hi in boxes(rng, 6):
        lo, hi = jnp.asarray(lo), jnp.asarray(hi)
        X = jnp.asarray(rng.uniform(lo, hi, (400, 2)))
        for side, sgn in (("cv", 1.0), ("cc", -1.0)):  # cv: tangent planes below, cc: above
            fn = jax.jit(lambda x: getattr(relax(f)(x, lo, hi), side))
            vg, V = jax.jit(jax.value_and_grad(fn)), jax.vmap(fn)(X)
            for x0 in np.concatenate([np.array([lo, hi]), rng.uniform(lo, hi, (4, 2))]):
                v, gr = vg(jnp.asarray(x0))
                if np.isfinite(v) and np.all(np.isfinite(gr)):
                    assert float(jnp.max(sgn * (v + (X - x0) @ gr - V))) <= 1e-8 * (1 + float(jnp.abs(V).max()))


def test_std_interval_converges():
    """On small boxes the interval approaches the true range (before the first-order model: ~2.5x)."""
    Z, ls, A, _, sf2 = trained()
    f = lambda x: gp_std(x, Z, ls, A, sf2)  # noqa: E731
    rp = jax.jit(relax(f))
    rng = np.random.default_rng(12)
    ratios = []
    for _ in range(10):
        c = rng.uniform(-0.99, 0.99, 2)
        lo, hi = jnp.asarray(c - 0.005), jnp.asarray(c + 0.005)
        F = jax.vmap(f)(jnp.asarray(rng.uniform(lo, hi, (2000, 2))))
        m = rp(jnp.asarray(c), lo, hi)
        ratios.append(float(m.hi - m.lo) / float(F.max() - F.min()))
    assert np.median(ratios) <= 1.3, ratios


# --- posterior mean ------------------------------------------------------------


def mean_formula(Z, ls, alpha, sf2, kernel):
    return lambda x: (sf2 * kernels.KERNELS[kernel](jnp.sum(((x - Z) / ls) ** 2, axis=-1))) @ alpha


@pytest.mark.parametrize("kernel", ["matern52", "se", "matern32"])
def test_mean_matches_formula(kernel):
    Z, ls, _, alpha, sf2 = trained(kernel)
    f, g = (lambda x: gp_mean(x, Z, ls, alpha, sf2, kernel=kernel)), mean_formula(Z, ls, alpha, sf2, kernel)
    X = jnp.asarray(np.random.default_rng(1).uniform(-1, 1, (20, 2)))
    np.testing.assert_allclose(jax.jit(jax.vmap(f))(X), jax.vmap(g)(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jax.vmap(jax.grad(f))(X), jax.vmap(jax.grad(g))(X), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(jax.hessian(f)(X[0]), jax.hessian(g)(X[0]), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("kernel", ["matern52", "se"])
def test_mean_taylor_remainder_holds(kernel):
    """|mu(x) - mu(c) - grad mu(c).(x - c)| <= ||mu||_H e(s), e nondecreasing in s: what the rule relies on."""
    phi, d1 = kernels.KERNELS[kernel], jax.grad(kernels.KERNELS[kernel])
    S = jnp.linspace(0.0, 200.0, 40001)
    r2 = jax.vmap(lambda s: 1 - phi(s) + 2 * s * d1(s) - s * d1(0.0))(S)
    assert float(jnp.min(jnp.diff(r2))) >= -1e-15
    for noise in (1e-6, 1e-2):
        Z, ls, _, alpha, sf2 = trained(kernel, noise)
        d = (((Z[:, None] - Z[None]) / ls) ** 2).sum(-1)
        R = np.sqrt(alpha @ (sf2 * np.asarray(phi(jnp.asarray(d)))) @ alpha)
        mu = mean_formula(Z, ls, alpha, sf2, kernel)
        rng = np.random.default_rng(2)
        C = jnp.asarray(rng.uniform(-1, 1, (3000, 2)))
        X = C + jnp.asarray(rng.normal(size=(3000, 2))) * 10.0 ** jnp.asarray(rng.uniform(-3, 0, (3000, 1)))
        s = jnp.sum(((X - C) / ls) ** 2, axis=1)
        e = R * jnp.sqrt(jnp.maximum(2 * sf2 * jax.vmap(lambda s: 1 - phi(s) + 2 * s * d1(s) - s * d1(0.0))(s), 0.0))
        rem = jax.vmap(lambda x, c: mu(x) - mu(c) - jax.grad(mu)(c) @ (x - c))(X, C)
        assert float(jnp.max(jnp.abs(rem) - e)) <= 1e-9


@pytest.mark.parametrize("safe", [False, True], ids=["plain", "safe"])
@pytest.mark.parametrize("noise", [1e-6, 1e-2])
@pytest.mark.parametrize("kernel", ["matern52", "se", "matern32"])
def test_mean_relaxation_sound(kernel, noise, safe):
    Z, ls, _, alpha, sf2 = trained(kernel, noise)
    f = lambda x: gp_mean(x, Z, ls, alpha, sf2, kernel=kernel)  # noqa: E731
    g = jax.vmap(mean_formula(Z, ls, alpha, sf2, kernel))
    rf = jax.jit(jax.vmap(relax(f, safe=safe), in_axes=(0, None, None)))
    rng = np.random.default_rng(3)
    for lo, hi in boxes(rng, 12):
        X = np.concatenate([rng.uniform(lo, hi, (500, 2)), np.array([lo, hi, [lo[0], hi[1]], [hi[0], lo[1]]])])
        m, F = rf(X, lo, hi), np.asarray(g(jnp.asarray(X)))
        tol = 1e-9 * (1 + np.abs(F).max())
        assert np.all(m.lo <= F + tol) and np.all(F <= m.hi + tol)
        assert np.all(m.cv <= F + tol) and np.all(F <= m.cc + tol)


def test_mean_relaxation_sound_composite_and_5d():
    """The input a relaxed function of the variables (cv/cc of x used by the sign of the gradient), in 5-D."""
    rng = np.random.default_rng(7)
    Z, ls, sf2 = rng.uniform(-1, 1, (25, 5)), np.full(5, 0.8), 0.9
    d = (((Z[:, None] - Z[None]) / ls) ** 2).sum(-1)
    K = sf2 * np.asarray(kernels.matern52(jnp.asarray(d))) + 1e-5 * np.eye(25)
    alpha = np.linalg.solve(K, np.sin(3 * Z[:, 0]) + Z[:, 1] * Z[:, 2])
    M = rng.normal(size=(5, 5)) / 3
    f = lambda z: gp_mean(jnp.tanh(M @ z + z**2), Z, ls, alpha, sf2)  # noqa: E731
    g = jax.vmap(lambda z: mean_formula(Z, ls, alpha, sf2, "matern52")(jnp.tanh(M @ z + z**2)))
    rf = jax.jit(jax.vmap(relax(f), in_axes=(0, None, None)))
    for i in range(10):
        c = rng.uniform(-1, 1, 5)
        w = 10.0 ** rng.uniform(-3, 0) * np.ones(5)
        lo, hi = c - w / 2, c + w / 2
        X = rng.uniform(lo, hi, (800, 5))
        m, F = rf(X, lo, hi), np.asarray(g(jnp.asarray(X)))
        tol = 1e-9 * (1 + np.abs(F).max())
        assert np.all(m.cv <= F + tol) and np.all(F <= m.cc + tol)
        assert np.all(m.lo <= F + tol) and np.all(F <= m.hi + tol)


def test_mean_cuts_valid_and_infinite_box():
    Z, ls, _, alpha, sf2 = trained()
    f = lambda x: gp_mean(x, Z, ls, alpha, sf2)  # noqa: E731
    rng = np.random.default_rng(4)
    for lo, hi in boxes(rng, 6):
        lo, hi = jnp.asarray(lo), jnp.asarray(hi)
        for side in ("cv", "cc"):
            fn = jax.jit(lambda x: getattr(relax(f)(x, lo, hi), side))
            vg, X = jax.jit(jax.value_and_grad(fn)), jnp.asarray(rng.uniform(lo, hi, (400, 2)))
            V = jax.vmap(fn)(X)
            sgn = 1.0 if side == "cv" else -1.0  # cv: tangent planes below, cc: above
            for x0 in np.concatenate([np.array([lo, hi]), rng.uniform(lo, hi, (4, 2))]):
                v, gr = vg(jnp.asarray(x0))
                assert float(jnp.max(sgn * (v + (X - x0) @ gr - V))) <= 1e-8 * (1 + float(jnp.abs(V).max()))
    # an infinite box: the formula's relaxation (NaN there, which the solver reads as no bound)
    box = (jnp.zeros(2), jnp.array([-jnp.inf, -1.0]), jnp.array([1.0, 1.0]))
    np.testing.assert_array_equal(np.array(relax(f)(*box)), np.array(relax(mean_formula(Z, ls, alpha, sf2, "matern52"))(*box)))


def test_mean_interval_converges():
    """On small boxes the interval approaches the true range (the formula's stays several times wider)."""
    Z, ls, _, alpha, sf2 = trained()
    f = lambda x: gp_mean(x, Z, ls, alpha, sf2)  # noqa: E731
    rp, rf = jax.jit(relax(f)), jax.jit(relax(mean_formula(Z, ls, alpha, sf2, "matern52")))
    rng = np.random.default_rng(8)
    ratios = []
    for _ in range(10):
        c = rng.uniform(-0.99, 0.99, 2)
        lo, hi = jnp.asarray(c - 0.005), jnp.asarray(c + 0.005)
        F = jax.vmap(f)(jnp.asarray(rng.uniform(lo, hi, (2000, 2))))
        true = float(F.max() - F.min())
        mp, mf = rp(jnp.asarray(c), lo, hi), rf(jnp.asarray(c), lo, hi)
        ratios.append((float(mp.hi - mp.lo) / true, float(mf.hi - mf.lo) / true))
    r = np.median(np.array(ratios), axis=0)
    assert r[0] <= 1.3 and r[1] >= 2.0, r


# --- expected improvement and probability of improvement ---------------------

from jax.scipy.stats import norm  # noqa: E402

from jaxglobal.gp import expected_improvement, probability_of_improvement  # noqa: E402

ACQ = {
    "ei": (expected_improvement, lambda m, s, f: (f - m) * norm.cdf((f - m) / s) + s * norm.pdf((f - m) / s)),
    "pi": (probability_of_improvement, lambda m, s, f: norm.cdf((f - m) / s)),
}


@pytest.mark.parametrize("name", list(ACQ))
def test_acquisition_matches_formula(name):
    prim, ref = ACQ[name]
    rng = np.random.default_rng(10)
    M, S = jnp.asarray(rng.uniform(-3, 3, 50)), jnp.asarray(10 ** rng.uniform(-2, 0.5, 50))
    np.testing.assert_allclose(jax.jit(jax.vmap(lambda m, s: prim(m, s, 0.3)))(M, S), ref(M, S, 0.3), rtol=1e-10, atol=1e-14)
    for m, s in zip(M[:10], S[:10]):
        g1 = jax.grad(lambda v: prim(v[0], v[1], 0.3))(jnp.array([m, s]))
        g2 = jax.grad(lambda v: ref(v[0], v[1], 0.3))(jnp.array([m, s]))
        np.testing.assert_allclose(g1, g2, rtol=1e-8, atol=1e-12)


def test_acquisition_limits_at_zero_sigma():
    assert float(expected_improvement(0.1, 0.0, 0.3)) == pytest.approx(0.2)
    assert float(expected_improvement(0.5, 0.0, 0.3)) == 0.0
    assert float(probability_of_improvement(0.1, 0.0, 0.3)) == 1.0
    assert float(probability_of_improvement(0.5, 0.0, 0.3)) == 0.0


@pytest.mark.parametrize("name", list(ACQ))
def test_acquisition_relaxation_sound(name):
    """Over boxes in (mu, sigma), including tiny sigma (z over a range ~1e3) and wide boxes."""
    prim, _ = ACQ[name]
    F = lambda v: prim(v[0], v[1], 0.3)  # noqa: E731
    R = jax.jit(jax.vmap(relax(F), in_axes=(0, None, None)))
    rng = np.random.default_rng(11)
    for _ in range(150):
        a = np.array([rng.uniform(-3, 3), 10 ** rng.uniform(-3, 0.5)])
        lo, hi = a, a + np.array([10 ** rng.uniform(-3, 0.5), 10 ** rng.uniform(-3, 0.5)])
        X = jnp.asarray(np.concatenate([rng.uniform(lo, hi, (300, 2)), np.array([lo, hi, [lo[0], hi[1]], [hi[0], lo[1]]])]))
        m, V = R(X, jnp.asarray(lo), jnp.asarray(hi)), jax.vmap(F)(X)
        tol = 1e-12 * (1 + float(jnp.abs(V).max()))
        assert float(jnp.max(m.cv - V)) <= tol and float(jnp.max(V - m.cc)) <= tol
        assert float(jnp.max(m.lo - V)) <= tol and float(jnp.max(V - m.hi)) <= tol


@pytest.mark.parametrize("name", list(ACQ))
def test_acquisition_of_gp_sound_and_cuts_valid(name):
    prim, ref = ACQ[name]
    Z, ls, A, alpha, sf2 = trained()
    std_f = formula(Z, ls, A, sf2, "matern52")
    f = lambda x: -prim(gp_mean(x, Z, ls, alpha, sf2), gp_std(x, Z, ls, A, sf2), 0.0)  # noqa: E731
    g = lambda x: -ref(gp_mean(x, Z, ls, alpha, sf2), std_f(x), 0.0)  # noqa: E731
    rng = np.random.default_rng(12)
    for lo, hi in boxes(rng, 8):
        lo, hi = jnp.asarray(lo), jnp.asarray(hi)
        X = jnp.asarray(rng.uniform(lo, hi, (400, 2)))
        m, V = jax.vmap(relax(f), in_axes=(0, None, None))(X, lo, hi), jax.vmap(g)(X)
        tol = 1e-9 * (1 + float(jnp.abs(V).max()))
        assert float(jnp.max(m.cv - V)) <= tol and float(jnp.max(V - m.cc)) <= tol
        cv = jax.jit(lambda x: relax(f)(x, lo, hi).cv)
        vg, CV = jax.jit(jax.value_and_grad(cv)), jax.vmap(cv)(X)
        for x0 in np.concatenate([np.array([lo, hi]), rng.uniform(lo, hi, (3, 2))]):
            v, gr = vg(jnp.asarray(x0))
            if np.isfinite(v) and np.all(np.isfinite(gr)):
                assert float(jnp.max(v + (X - x0) @ gr - CV)) <= 1e-8 * (1 + float(jnp.abs(CV).max()))


@pytest.mark.parametrize("name", list(ACQ))
def test_acquisition_solve_matches_formula_with_fewer_nodes(name):
    prim, ref = ACQ[name]
    Z, ls, A, alpha, sf2 = trained()
    std_f = formula(Z, ls, A, sf2, "matern52")
    fmin = float(np.min(np.sin(3 * Z[:, 0]) + Z[:, 1] ** 2))
    fp = lambda x: -prim(gp_mean(x, Z, ls, alpha, sf2), gp_std(x, Z, ls, A, sf2), fmin - 0.05)  # noqa: E731
    ff = lambda x: -ref(gp_mean(x, Z, ls, alpha, sf2), std_f(x), fmin - 0.05)  # noqa: E731
    rp = minimize(fp, LO, HI, abs_tol=1e-3, rel_tol=1e-3, time_limit=120)
    rf = minimize(ff, LO, HI, abs_tol=1e-3, rel_tol=1e-3, time_limit=120)
    assert rp.status == "optimal"
    assert rp.lower_bound <= rf.fun + 1e-6
    if rf.status == "optimal":
        assert abs(rp.fun - rf.fun) <= 2e-3 * (1 + abs(rf.fun))
        assert rp.nodes <= rf.nodes, (rp.nodes, rf.nodes)


def test_erfc_relaxation_sound():
    """jax.scipy.stats.norm.cdf lowers to erfc on jax >= 0.11."""
    from jax.scipy.special import erfc

    F = lambda v: erfc(v[0])  # noqa: E731
    R = jax.jit(jax.vmap(relax(F), in_axes=(0, None, None)))
    rng = np.random.default_rng(13)
    for _ in range(200):
        a, w = rng.uniform(-8, 8), 10 ** rng.uniform(-4, 1)
        X = jnp.asarray(np.concatenate([rng.uniform(a, a + w, (200, 1)), [[a], [a + w]]]))
        m, V = R(X, jnp.array([a]), jnp.array([a + w])), jax.vmap(F)(X)
        assert float(jnp.max(m.cv - V)) <= 1e-13 and float(jnp.max(V - m.cc)) <= 1e-13


# ---------------------------------------------------------------------------
# Posterior covariance and the integrated posterior variance (NIPV)
# ---------------------------------------------------------------------------

from jaxglobal.gp import gp_cov, integrated_posterior_variance, negative_integrated_posterior_variance  # noqa: E402

XREF = np.array([[a, b] for a in np.linspace(-1, 1, 5) for b in np.linspace(-1, 1, 5)])


def kmat(P, Q, ls, sf2, kernel):
    return sf2 * np.asarray(kernels.KERNELS[kernel](jnp.asarray((((P[:, None] - Q[None]) / ls) ** 2).sum(-1))))


def cov_formula(Z, ls, A, sf2, Xr, kernel):
    ker, B = kernels.KERNELS[kernel], A @ kmat(Z, Xr, ls, sf2, kernel)

    def cov(x):
        kz, kr = sf2 * ker(jnp.sum(((x - Z) / ls) ** 2, -1)), sf2 * ker(jnp.sum(((x - Xr) / ls) ** 2, -1))
        return kr - kz @ B

    return cov


@pytest.mark.parametrize("kernel", ["matern52", "se", "matern32"])
def test_cov_and_ipv_match_formula(kernel):
    """gp_cov is the posterior covariance; IPV is the mean posterior variance at XREF after adding (x, noise)."""
    noise = 1e-4
    Z, ls, A, _, sf2 = trained(kernel, noise, n_train=10)
    f = jax.jit(jax.vmap(lambda x: gp_cov(x, Z, ls, A, sf2, XREF, kernel=kernel)))
    g = jax.vmap(cov_formula(Z, ls, A, sf2, XREF, kernel))
    X = np.random.default_rng(11).uniform(-1, 1, (12, 2))
    np.testing.assert_allclose(f(jnp.asarray(X)), g(jnp.asarray(X)), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(jax.jacfwd(lambda x: gp_cov(x, Z, ls, A, sf2, XREF, kernel=kernel))(X[0]),
                               jax.jacfwd(cov_formula(Z, ls, A, sf2, XREF, kernel))(jnp.asarray(X[0])), rtol=1e-7, atol=1e-9)
    for x in X:  # condition on Z and x explicitly
        Za = np.vstack([Z, x])
        Ka, Kr = kmat(Za, Za, ls, sf2, kernel) + noise * np.eye(len(Za)), kmat(Za, XREF, ls, sf2, kernel)
        brute = np.mean(sf2 - np.sum(Kr * np.linalg.solve(Ka, Kr), 0))
        ipv = float(integrated_posterior_variance(jnp.asarray(x), Z, ls, A, sf2, XREF, noise, kernel=kernel))
        assert abs(ipv - brute) <= 1e-9
        nipv = float(negative_integrated_posterior_variance(jnp.asarray(x), Z, ls, A, sf2, XREF, noise, kernel=kernel))
        assert nipv == -ipv


@pytest.mark.parametrize("safe", [False, True], ids=["plain", "safe"])
@pytest.mark.parametrize("noise", [1e-6, 1e-2])
@pytest.mark.parametrize("kernel", ["matern52", "se", "matern32"])
def test_cov_relaxation_sound(kernel, noise, safe):
    Z, ls, A, _, sf2 = trained(kernel, noise, n_train=10)
    f = lambda x: gp_cov(x, Z, ls, A, sf2, XREF, kernel=kernel)  # noqa: E731
    g = jax.vmap(cov_formula(Z, ls, A, sf2, XREF, kernel))
    rf = jax.jit(jax.vmap(relax(f, safe=safe), in_axes=(0, None, None)))
    rng = np.random.default_rng(12)
    for lo, hi in boxes(rng, 10):
        X = np.concatenate([rng.uniform(lo, hi, (300, 2)), np.array([lo, hi, [lo[0], hi[1]], [hi[0], lo[1]]])])
        m, F = rf(X, lo, hi), np.asarray(g(jnp.asarray(X)))
        tol = 1e-9 * (1 + np.abs(F).max())
        assert np.all(m.lo <= F + tol) and np.all(F <= m.hi + tol)
        assert np.all(m.cv <= F + tol) and np.all(F <= m.cc + tol)


def test_cov_interval_converges():
    """On small boxes each covariance's interval approaches its true range (the formula's stays wider)."""
    Z, ls, A, _, sf2 = trained(noise=1e-4, n_train=10)
    f = lambda x: gp_cov(x, Z, ls, A, sf2, XREF)  # noqa: E731
    rp, rf = jax.jit(relax(f)), jax.jit(relax(cov_formula(Z, ls, A, sf2, XREF, "matern52")))
    rng = np.random.default_rng(13)
    ratios = []
    for _ in range(10):
        c = rng.uniform(-0.99, 0.99, 2)
        lo, hi = jnp.asarray(c - 0.005), jnp.asarray(c + 0.005)
        F = jax.vmap(f)(jnp.asarray(rng.uniform(lo, hi, (2000, 2))))
        true = F.max(0) - F.min(0)
        mp, mf = rp(jnp.asarray(c), lo, hi), rf(jnp.asarray(c), lo, hi)
        ratios.append((float(jnp.median((mp.hi - mp.lo) / true)), float(jnp.median((mf.hi - mf.lo) / true))))
    r = np.median(np.array(ratios), axis=0)
    assert r[0] <= 2.0 and r[1] >= 5 * r[0], r  # measured: about 1.7 and 17


def test_ipv_node_bound_below_sampled_min():
    Z, ls, A, _, sf2 = trained(noise=1e-4, n_train=10)
    ipv = lambda x: integrated_posterior_variance(x, Z, ls, A, sf2, XREF, 1e-4)  # noqa: E731
    bound = jax.jit(make_bounder(ipv, univariate=True, alphabb=True))
    fv = jax.jit(jax.vmap(ipv))
    rng = np.random.default_rng(14)
    for lo, hi in boxes(rng, 8):
        lb = float(bound(jnp.asarray(lo), jnp.asarray(hi))[0])
        fmin = float(np.min(fv(jnp.asarray(rng.uniform(lo, hi, (4000, 2))))))
        assert lb <= fmin + 1e-9 * (1 + abs(fmin))


def test_nipv_global_max_certified():
    """max NIPV = min IPV: certified, and no grid point does better."""
    Z, ls, A, _, sf2 = trained(noise=1e-4, n_train=10)
    ipv = lambda x: integrated_posterior_variance(x, Z, ls, A, sf2, XREF, 1e-4)  # noqa: E731
    r = minimize(ipv, LO, HI, abs_tol=1e-4, rel_tol=1e-4, time_limit=120)
    assert r.status == "optimal"
    G = np.linspace(-1, 1, 201)
    v = np.asarray(jax.jit(jax.vmap(ipv))(jnp.asarray([[a, b] for a in G for b in G])))
    assert r.lower_bound <= v.min() + 1e-9 and r.fun <= v.min() + 1e-6


@pytest.mark.parametrize("kernel", ["matern52", "se"])
def test_cov_solve_with_as_many_reference_points_as_inputs(kernel):
    """Each output of ``gp_cov`` depends on every input, also when M = n (its output then has the shape of x)."""
    Z, ls, A = np.array([[-0.9, -0.9]]), np.array([0.05, 0.05]), np.array([[1 / 1.01]])
    Xref = np.array([[0.6, -0.6], [-0.6, 0.6]])  # the minimizer is off the box diagonal
    f = lambda x: -gp_cov(x, Z, ls, A, 1.0, Xref, kernel=kernel)[0] + 0.1 * jnp.sum(x**2)  # noqa: E731
    r = minimize(f, LO, HI, time_limit=60)
    assert r.lower_bound <= float(f(jnp.asarray(Xref[0])))
    assert r.status == "optimal"
    np.testing.assert_allclose(r.x, Xref[0], atol=1e-2)


def test_nipv_solve_with_as_many_reference_points_as_inputs():
    Z, ls, A = np.array([[-0.9, -0.9]]), np.array([0.05, 0.05]), np.array([[1 / 1.01]])
    Xref = np.array([[0.6, -0.6], [-0.6, 0.6]])
    f = lambda x: integrated_posterior_variance(x, Z, ls, A, 1.0, Xref, 0.01)  # noqa: E731
    r = minimize(f, LO, HI, time_limit=60)
    assert r.lower_bound <= float(f(jnp.asarray(Xref[0]))) + 1e-9
    assert r.status == "optimal"


@pytest.mark.parametrize("name", list(ACQ))
def test_acquisition_masks_are_elementwise(name):
    from jaxglobal.fbbt import make_tape
    from jaxglobal.univariate import _dep_masks

    tape = make_tape(lambda x: ACQ[name][0](x, 1.0 + x**2, 0.0), np.zeros(3))
    (node,) = [nd for nd in tape.nodes if nd.eqn.primitive.name in ("expected_improvement", "probability_of_improvement")]
    np.testing.assert_array_equal(_dep_masks(tape, 3)[node.outs[0]] > 0, np.eye(3, dtype=bool))
