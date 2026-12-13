"""The pure-JAX local solver (``local_solver="optax"``)."""

import jax.numpy as jnp
import numpy as np

from jaxglobal import minimize
from jaxglobal.local import make_local
from jaxglobal.problems import six_hump_camel

_X = np.linspace(-2, 2, 20)
_Y = np.sin(2 * _X) + 0.05 * np.random.default_rng(0).standard_normal(20)


def _net(p):  # one tanh unit: with w = p[0] fixed at 0, v * tanh(b) and c trade off along a flat valley
    return jnp.mean((jnp.tanh(_X * p[0] + p[1]) * p[2] + p[3] - _Y) ** 2)


def test_fixed_variable_at_zero_returns():
    # optax.lbfgs's zoom line search under vmap never returned here (from step 81 of 120)
    lo, hi = np.array([0.0, -3, 0, -3]), np.array([0.0, 3, 3, 3])
    solve = make_local(_net, None, None, lo, hi, solver="optax")
    X0 = np.array([[0.0, 0.0, 1.5, 0.0], [0.0, 1.0, 1.0, 1.0], [0.0, -2.5, 0.5, -2.0]])  # interior: a start on a
    # bound stays there (x = lo + (hi - lo)(1 + sin z)/2 has dx/dz = 0 at the bounds)
    X = solve(X0)
    assert np.all(X[:, 0] == 0.0)
    assert np.all((X >= lo) & (X <= hi))
    vals = np.array([float(_net(x)) for x in X])
    assert np.allclose(vals, np.var(_Y), atol=1e-8)  # a constant fit is the best possible with w = 0


def test_minimize_with_fixed_variable_at_zero():
    lo, hi = np.array([0.0, -3, 0, -3]), np.array([0.0, 3, 3, 3])
    r = minimize(_net, lo, hi, local_solver="optax", max_iter=3)  # hung in the first local solve
    assert abs(r.fun - np.var(_Y)) < 1e-8 and r.lower_bound <= r.fun


def test_reaches_local_minima():
    lo, hi = np.array([-3.0, -2.0]), np.array([3.0, 2.0])
    solve = make_local(six_hump_camel, None, None, lo, hi, solver="optax")
    X0 = np.random.default_rng(1).uniform(lo, hi, (32, 2))
    vals = np.array([float(six_hump_camel(x)) for x in solve(X0)])
    assert vals.min() < -1.0316
    # every run ends at a stationary point of the box-constrained problem (six-hump camel's are known values)
    known = np.array([-1.031628, -0.215464, 2.104250, 2.229, 0.0])
    assert np.mean(np.min(np.abs(vals[:, None] - known), axis=1) < 1e-3) > 0.8
