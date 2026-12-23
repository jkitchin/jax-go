"""Fixed-grid backward Euler trajectories as one implicit primitive of the relaxation interpreter.

``BackwardEuler(rhs, y0, times, y_lo, y_hi)(theta)`` is the trajectory ``Y = (y_1, ..., y_N)``
(``(N, m)``) of the discrete map

    G(theta, y_k, y_{k+1}) = y_{k+1} - y_k - h_k f(t_{k+1}, y_{k+1}, theta) = 0,   y_0 fixed,

on the grid ``times = (t_0, ..., t_N)``, ``h_k = t_{k+1} - t_k``. Every step is the root of ``G`` in the
state box ``[y_lo, y_hi]`` (one branch per step, as for ``implicit.Implicit``).

Why one primitive and not one ``Implicit`` per step: composed per-step blocks give correct values,
derivatives and enclosures, but the jaxpr of the reduced Hessian grows with the number of steps
(gasoil: about 3,400 interval operations per step), so alphaBB's compile guard
(``alphabb.HESSIAN_OPS``) drops the Hessian from 5 steps on. Here the steps are a loop inside the
primitive's rules, so the Hessian jaxpr has a fixed size.

``implicit_ode(theta, order)`` has ``order + 1`` outputs: the states (``(N, m)``), the first-order
sensitivities ``S_k = dy_k/dtheta`` (``(N, m, p)``) and the second-order ones
``T_k = d^2 y_k / dtheta^2`` (``(N, m, p, p)``), up to ``order``. Its JVP is one bind of
``order + 1``: the tangent of each output is the next one contracted with ``dtheta``. So the
Hessian of a function of ``Y`` holds one ``implicit_ode`` of order 2, not orders 0, 1, 1, 2 (with
``safe``, the four enclosures alone exceed ``HESSIAN_OPS``). Differentiating
``G(theta, y_k(theta), y_{k+1}(theta)) = 0`` with ``G_{y_k} = -I`` and ``A = I - h f_y`` gives

    A S_{k+1} = S_k + h f_theta,
    A T_{k+1,ij} = T_{k,ij} + h D^2 f[w_i, w_j],   w_i = (e_i, S_{k+1,i}),

with ``D^2 f`` the second directional derivative of ``f(t_{k+1}, ., .)`` in ``(theta, y_{k+1})``
(``jax.jvp`` of ``jax.jvp``); ``S_0 = 0``, ``T_0 = 0``.

Point rule: a ``lax.scan`` over the steps; each step is ``implicit.newton`` (projected Newton in the
state box, warm-started from ``y_k``; NaN unless ``max|G| <= tol``
up to rounding, ``implicit.newton``), then dense solves with ``A``.

Interval rule (``enclose_trajectory``): a ``lax.while_loop`` over the steps. Step ``k`` encloses
``y_{k+1}`` by ``implicit.enclose_state`` on the step block with input box
``Theta x [y_k] x {t_{k+1}} x {h_k}`` (Gauss-Seidel and inflated Krawczyk: existence, uniqueness in
the state box and nonsingular ``A`` for every input in that box), then ``[S_{k+1}]`` and ``[T_{k+1}]``
by ``implicit.enclose_linsolve`` with ``[A]`` and right-hand sides from the interval interpreter on
the jaxprs of the formulas above. The input box ignores the dependence of ``y_k`` on ``theta``
(wrapping); the enclosure is valid but can grow with ``N``. A step that is not certified, and every
step after it, is ``(-inf, inf)``.
"""

from __future__ import annotations

import hashlib

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend.core import Primitive
from jax.interpreters import ad, batching, mlir

from . import implicit as imp
from .relax import MC, RULES, Ctx, as_mc, eval_jaxpr_mc
from .univariate import SMOOTH_IF

OK, STATE_FAILED, S_FAILED, T_FAILED = 0, 1, 2, 3  # per-step status of ``enclose_trajectory``


class BackwardEuler:
    """``Y = BackwardEuler(rhs, y0, times, y_lo, y_hi)(theta)``: backward Euler states at ``times[1:]``.

    ``rhs(t, y, theta) -> (m,)`` must be smooth on a neighbourhood of the state box; ``y0`` is fixed;
    ``times`` is the full integration grid (include every measurement time; ``grid`` builds one).
    ``[y_lo, y_hi]`` is the state domain: each step is its root there, and the domain needs slack
    around the trajectory (a root on its boundary cannot be certified, docs/ANALYSIS-implicit.md).
    Create it once, outside the function being optimized (it is a primitive parameter).
    """

    def __init__(self, rhs, y0, times, y_lo, y_hi, *, tol=1e-12, newton_iters=20,
                 krawczyk_iters=imp.KRAWCZYK_ITERS, name="ode"):  # fmt: skip
        self.rhs = rhs
        self.y0 = np.asarray(y0, np.float64).reshape(-1)
        self.times = np.asarray(times, np.float64).reshape(-1)
        if self.times.size < 2 or np.any(np.diff(self.times) <= 0):
            raise ValueError("BackwardEuler: times must be increasing, with at least two points")
        self.m, self.N = self.y0.size, self.times.size - 1
        self.y_lo = np.asarray(y_lo, np.float64).reshape(self.m)
        self.y_hi = np.asarray(y_hi, np.float64).reshape(self.m)
        self.tol, self.newton_iters, self.krawczyk_iters = float(tol), int(newton_iters), int(krawczyk_iters)
        self.name = name
        self.p = None
        self._digest = None
        self._smooth = None

    # -- the step residual, its derivative formulas and their jaxprs -----------------------------

    def G(self, th, yk, t, h, y):
        return y - yk - h * self.rhs(t, y, th)

    def _A(self, th, yk, t, h, y):  # G_{y_{k+1}} = I - h f_y
        return jax.jacfwd(self.G, 4)(th, yk, t, h, y)

    def _rhs1(self, th, yk, t, h, y, S):  # -(G_theta + G_{y_k} S) = S + h f_theta
        return S + h * jax.jacfwd(self.rhs, 2)(t, y, th)

    def _rhs2(self, th, yk, t, h, y, S, S1, T):  # T + h D^2 f[w_i, w_j], w_i = (e_i, S1_i)
        p = th.size

        def g(z):
            return self.rhs(t, z[p:], z[:p])

        z = jnp.concatenate([th, y])
        W = jnp.concatenate([jnp.eye(p, dtype=th.dtype), S1.T], axis=1)  # (p, p + m)

        def dd(u, v):
            return jax.jvp(lambda w: jax.jvp(g, (w,), (u,))[1], (z,), (v,))[1]

        D2 = jax.vmap(lambda u: jax.vmap(lambda v: dd(u, v))(W))(W)  # (p, p, m)
        return T + h * jnp.transpose(D2, (2, 0, 1))

    def _bind_p(self, p):
        if self.p is None:
            self.p = int(p)
            m = self.m

            def F(x, y):  # the step block: x = (theta, y_k, t_{k+1}, h_k)
                return self.G(x[:p], x[p:p + m], x[p + m], x[p + m + 1], y)

            self.step = imp.Implicit(F, self.y_lo, self.y_hi, tol=self.tol, newton_iters=self.newton_iters,
                                     krawczyk_iters=self.krawczyk_iters, name=f"{self.name}_step")  # fmt: skip
            self.step._bind_n(p + m + 2)
            sd = lambda *s: jax.ShapeDtypeStruct(s, jnp.float64)  # noqa: E731
            args = (sd(p), sd(m), sd(), sd(), sd(m))
            self._jA = jax.make_jaxpr(self._A)(*args)
            self._j1 = jax.make_jaxpr(self._rhs1)(*args, sd(m, p))
            self._j2 = jax.make_jaxpr(self._rhs2)(*args, sd(m, p), sd(m, p), sd(m, p, p))
            h = hashlib.sha256(repr(self.step).encode())
            for a in (self.y0, self.times, self.y_lo, self.y_hi):
                h.update(a.tobytes())
            self._digest = h.hexdigest()[:16]
        elif int(p) != self.p:
            raise ValueError(f"BackwardEuler {self.name!r} was used with {self.p} parameters, now {p}")

    def __repr__(self):
        return f"BackwardEuler({self.name}, N={self.N}, m={self.m}, p={self.p}, {self._digest})"

    def smooth(self):
        return self.step.smooth()

    def __call__(self, theta):
        theta = jnp.asarray(theta, jnp.float64)
        self._bind_p(theta.shape[-1])
        return implicit_ode_p.bind(theta, ode=self, order=0)[0]


def grid(tau, hmax):
    """``(times, rows)``: a grid through the measurement times ``tau`` with steps of at most ``hmax``,
    and the rows of ``BackwardEuler(...)(theta)`` at ``tau[1:]``."""
    tau = np.asarray(tau, np.float64)
    times, rows = [tau[0]], []
    for a, b in zip(tau[:-1], tau[1:]):
        n = int(np.ceil((b - a) / hmax - 1e-9))
        times.extend(a + (b - a) * np.arange(1, n + 1) / n)
        times[-1] = b
        rows.append(len(times) - 2)
    return np.array(times), np.array(rows)


# ---------------------------------------------------------------------------
# Point evaluation
# ---------------------------------------------------------------------------


def _point(theta, *, ode, order):
    """States and sensitivities up to ``order`` of one ``theta`` (p,): a tuple of ``order + 1``."""
    p, m = theta.size, ode.m
    ts, hs = jnp.asarray(ode.times[1:]), jnp.asarray(np.diff(ode.times))

    def step(c, k):
        y, S, T = c
        t, h = ts[k], hs[k]
        y1 = imp.newton(ode.step, jnp.concatenate([theta, y, jnp.stack([t, h])]), y_start=y)
        S1, T1 = S, T
        if order >= 1:
            A = ode._A(theta, y, t, h, y1)
            S1 = jnp.linalg.solve(A, ode._rhs1(theta, y, t, h, y1, S))
            if order >= 2:
                T1 = jnp.linalg.solve(A, ode._rhs2(theta, y, t, h, y1, S, S1, T).reshape(m, p * p)).reshape(m, p, p)
        return (y1, S1, T1), (y1, S1, T1)[: order + 1]

    init = (jnp.asarray(ode.y0, theta.dtype), jnp.zeros((m, p), theta.dtype), jnp.zeros((m, p, p), theta.dtype))
    _, out = jax.lax.scan(step, init, jnp.arange(ode.N))
    return out


def _impl(theta, *, ode, order):
    lead = theta.shape[:-1]
    flat = jnp.reshape(theta, (-1, theta.shape[-1]))
    out = jax.vmap(lambda t: _point(t, ode=ode, order=order))(flat)
    return [jnp.reshape(o, lead + o.shape[1:]) for o in out]


def _shape(ode, order, lead):
    return tuple(lead) + (ode.N, ode.m) + (ode.p,) * order


# ---------------------------------------------------------------------------
# Interval enclosure
# ---------------------------------------------------------------------------


def enclose_trajectory(ode, tlo, thi, order=2, safe=False):
    """Enclosures of ``Y``, ``S``, ``T`` (up to ``order``) for every ``theta`` in ``[tlo, thi]`` (one box).

    Returns ``(enclosures, status)``: ``enclosures`` is a list of ``(lo, hi)`` for orders ``0..order``,
    ``(-inf, inf)`` from the first step that is not certified on; ``status`` (``(N,)`` int) is
    ``OK``, ``STATE_FAILED`` (no state certificate), ``S_FAILED`` or ``T_FAILED`` (``q >= 1`` or a
    nonfinite right-hand side in a sensitivity enclosure) per step.
    """
    ode._bind_p(jnp.shape(tlo)[-1])
    p, m, N = ode.p, ode.m, ode.N
    ctx = Ctx(interval_only=True, safe=safe)
    ts, hs = jnp.asarray(ode.times[1:]), jnp.asarray(np.diff(ode.times))
    inf = jnp.inf

    def ival(closed, args):
        (o,) = eval_jaxpr_mc(closed.jaxpr, closed.consts, [MC(a, b, a, b) for a, b in args], ctx)
        o = as_mc(o)
        return o.lo, o.hi

    def body(c):
        k, (ylo, yhi), (Slo, Shi), (Tlo, Thi), out, status, alive = c
        t, h = ts[k], hs[k]
        xlo = jnp.concatenate([tlo, ylo, jnp.stack([t, h])])
        xhi = jnp.concatenate([thi, yhi, jnp.stack([t, h])])
        y1lo, y1hi, ok = imp.enclose_state(ode.step, xlo, xhi, safe)
        ok = ok & alive
        st = jnp.where(ok, OK, STATE_FAILED)
        y1lo, y1hi = jnp.where(ok, y1lo, -inf), jnp.where(ok, y1hi, inf)
        S1 = (Slo, Shi)
        T1 = (Tlo, Thi)
        if order >= 1:
            base = [(tlo, thi), (ylo, yhi), (t, t), (h, h), (y1lo, y1hi)]
            Alo, Ahi = ival(ode._jA, base)
            Blo, Bhi = ival(ode._j1, base + [(Slo, Shi)])
            s_lo, s_hi, ok1 = imp.enclose_linsolve(Alo, Ahi, Blo, Bhi, safe)
            ok1 = ok1 & ok
            st = jnp.where(ok & ~ok1, S_FAILED, st)
            S1 = (jnp.where(ok1, s_lo, -inf), jnp.where(ok1, s_hi, inf))
            if order >= 2:
                Clo, Chi = ival(ode._j2, base + [(Slo, Shi), S1, (Tlo, Thi)])
                t_lo, t_hi, ok2 = imp.enclose_linsolve(Alo, Ahi, Clo.reshape(m, p * p), Chi.reshape(m, p * p), safe)
                ok2 = ok2 & ok1
                st = jnp.where(ok1 & ~ok2, T_FAILED, st)
                T1 = (jnp.where(ok2, t_lo.reshape(m, p, p), -inf), jnp.where(ok2, t_hi.reshape(m, p, p), inf))
                ok = ok2
            else:
                ok = ok1
        cur = ((y1lo, y1hi), S1, T1)[: order + 1]
        out = [(lo.at[k].set(a), hi.at[k].set(b)) for (lo, hi), (a, b) in zip(out, cur)]
        return k + 1, (y1lo, y1hi), S1, T1, out, status.at[k].set(st), ok

    z = lambda *s: jnp.zeros(s, tlo.dtype)  # noqa: E731
    out = [(z(N, m, *(p,) * o), z(N, m, *(p,) * o)) for o in range(order + 1)]
    y0 = jnp.asarray(ode.y0, tlo.dtype)
    init = (jnp.asarray(0), (y0, y0), (z(m, p), z(m, p)), (z(m, p, p), z(m, p, p)), out,
            jnp.zeros(N, jnp.int32), jnp.asarray(True))  # fmt: skip
    res = jax.lax.while_loop(lambda c: c[0] < N, body, init)
    return res[4], res[5]


def enclose_defined_states(ode, tlo, thi, safe=False):
    """``(lo, hi)`` (N, m): bounds on the states of every ``theta`` in ``[tlo, thi]`` that has them; no certificate.

    Each step's box holds every root in the state box for inputs in the previous one
    (``implicit._enclose_state``). From the first step proved to have no root on, the trajectory exists for
    no ``theta`` and the intervals are empty (``lo > hi``). For FBBT only (``implicit._solve_rule``).
    """
    ode._bind_p(jnp.shape(tlo)[-1])

    def step(c, th):
        ylo, yhi, none = c
        lo, hi, _, no_root = imp._enclose_state(
            ode.step, jnp.concatenate([tlo, ylo, th]), jnp.concatenate([thi, yhi, th]), safe)  # fmt: skip
        none = none | no_root
        return (lo, hi, none), (jnp.where(none, 1.0, lo), jnp.where(none, -1.0, hi))

    y0 = jnp.asarray(ode.y0, tlo.dtype)
    t_h = jnp.stack([jnp.asarray(ode.times[1:]), jnp.asarray(np.diff(ode.times))], axis=1)
    return jax.lax.scan(step, (y0, y0, jnp.asarray(False)), t_h)[1]


# ---------------------------------------------------------------------------
# The primitive
# ---------------------------------------------------------------------------

implicit_ode_p = Primitive("implicit_ode")
implicit_ode_p.multiple_results = True
implicit_ode_p.def_impl(_impl)
implicit_ode_p.def_abstract_eval(
    lambda th, *, ode, order: [th.update(shape=_shape(ode, k, th.shape[:-1])) for k in range(order + 1)])
mlir.register_lowering(implicit_ode_p, mlir.lower_fun(_impl, multiple_results=True))


def _jvp(primals, tangents, *, ode, order):
    (th,), (dth,) = primals, tangents
    if type(dth) is ad.Zero:
        out = implicit_ode_p.bind(th, ode=ode, order=order)
        return out, [ad.Zero.from_primal_value(o) for o in out]
    if order >= 2:
        raise NotImplementedError("implicit_ode: third derivatives are not implemented")
    out = implicit_ode_p.bind(th, ode=ode, order=order + 1)  # one bind: the primals and the next order
    tan = [jnp.sum(out[k + 1] * jnp.reshape(dth, dth.shape[:-1] + (1,) * (k + 2) + dth.shape[-1:]), axis=-1)
           for k in range(order + 1)]  # fmt: skip
    return out[: order + 1], tan


ad.primitive_jvps[implicit_ode_p] = _jvp


def _batch(args, dims, *, ode, order):
    (th,), (d,) = args, dims
    out = implicit_ode_p.bind(jnp.moveaxis(th, d, 0), ode=ode, order=order)
    return out, [0] * len(out)


batching.primitive_batchers[implicit_ode_p] = _batch


def _rule(ctx, eqn, th):
    ode, order = eqn.params["ode"], eqn.params["order"]
    th = as_mc(th)
    lead = th.lo.shape[:-1]
    tl = jnp.reshape(th.lo, (-1, ode.p))
    tu = jnp.reshape(th.hi, (-1, ode.p))
    if ctx.where_defined and order == 0:
        enc = [jax.vmap(lambda a, b: enclose_defined_states(ode, a, b, ctx.safe))(tl, tu)]
    else:
        enc = jax.vmap(lambda a, b: enclose_trajectory(ode, a, b, order, ctx.safe)[0])(tl, tu)
    out = []
    for k, (lo, hi) in enumerate(enc):  # McCormick mode: the enclosures as constant relaxations
        lo, hi = jnp.reshape(lo, _shape(ode, k, lead)), jnp.reshape(hi, _shape(ode, k, lead))
        out.append(MC(lo, hi, lo, hi))
    return out


RULES["implicit_ode"] = _rule
SMOOTH_IF["implicit_ode"] = lambda prm: prm["ode"].smooth()
imp.IMPLICIT_PRIMITIVES.add("implicit_ode")
