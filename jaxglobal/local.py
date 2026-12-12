"""Batched local NLP solves for upper bounds.

``make_local(f, ineq, eq, lo, hi, solver)`` returns ``solve(X0, LO=None, HI=None) -> X``
mapping a batch of starting points to local solutions, within ``[lo, hi]`` or
per-start bounds ``LO``, ``HI`` (each (k, n); used to fix integer variables).
Backends:

* ``"pounce"``: the pounce interior-point solver (Rust, Ipopt-derived) with
  exact JAX-built derivatives (``pounce.jax.from_jax``); the batch runs in
  parallel with ``pounce.solve_nlp_batch``.
* ``"optax"``: pure JAX, ``vmap``-ed over starts (described below).
* ``"scipy"``: L-BFGS-B / SLSQP one start at a time, kept for reference.

Results need not be feasible or even good: the caller checks feasibility and
keeps the best point, so a local solver can only help the upper bound.

The optax backend removes bounds by the reparameterization

    x = lo + (hi - lo) * (1 + sin z) / 2,

which reaches the bounds exactly (at z = +-pi/2, where dx/dz = 0) and stays
well conditioned there: f is quadratic in z around a bound-active optimum.
A sigmoid map would push bound optima to z = +-inf instead.

Constraints use an augmented Lagrangian (Hestenes-Powell-Rockafellar):

    L(x) = f(x) + lam.h + rho/2 |h|^2 + 1/(2 rho) sum(max(0, mu + rho g)^2 - mu^2)

with optax.lbfgs as the inner solver. Every loop has a bounded trip count (optax's line
search through ``_capped_while_loops``), so a
solve is a pure function and ``vmap``s over many starting points at once.
"""

from __future__ import annotations

import importlib.util
import threading

import jax
import jax.numpy as jnp
import numpy as np
import optax


def _vec(fn):
    return (lambda x: jnp.atleast_1d(fn(x))) if fn is not None else (lambda x: jnp.zeros(0))


def _box_map(lo, hi):
    w = hi - lo

    def to_x(z):
        return lo + w * (1 + jnp.sin(z)) / 2

    def to_z(x):
        r = jnp.where(w > 0, 2 * (x - lo) / jnp.where(w > 0, w, 1.0) - 1, 0.0)
        return jnp.arcsin(jnp.clip(r, -1.0, 1.0))

    return to_x, to_z


LINESEARCH_MAX_TRIPS = 100  # optax's zoom line search stops itself after 20 steps
_CAP = threading.local()
_INSTALL = threading.Lock()


def _install_while_loop_cap():
    """Route optax's line-search ``jax.lax.while_loop`` through a wrapper that can bound its trips.

    Under ``jax.vmap``, the zoom line search of ``optax.lbfgs`` (optax 0.2.9, jax 0.11.2) can
    run on after its own step limit: at a flat, converged point its state stays
    ``done = failed = False`` while the count passes 20, and the solve never returns. The
    same code without ``vmap`` stops after 2 steps. The wrapper adds ``trips < cap`` to the
    loop condition while ``_capped_while_loops`` is active (on this thread, i.e. while
    jaxglobal traces its own solver); otherwise it is ``jax.lax.while_loop`` unchanged, so
    other optax users in the process are not affected. A loop that stops within the cap
    gives bit-identical results.
    """
    try:
        import optax._src.linesearch as ls
    except ImportError:  # optax reorganized: no cap, the solver still works
        return
    with _INSTALL:
        if not getattr(ls.jax, "_jaxglobal_cap", False):
            ls.jax = _capping_jax(ls.jax)


def _capping_jax(real_jax):
    """A stand-in for the ``jax`` module whose ``lax.while_loop`` honours ``_CAP.trips``."""
    real_while = real_jax.lax.while_loop

    def while_loop(cond_fun, body_fun, init_val):
        cap = getattr(_CAP, "trips", None)
        if cap is None:
            return real_while(cond_fun, body_fun, init_val)
        _, out = real_while(lambda c: (c[0] < cap) & cond_fun(c[1]),
                            lambda c: (c[0] + 1, body_fun(c[1])), (jnp.asarray(0), init_val))  # fmt: skip
        return out

    class _Lax:
        def __getattr__(self, name):
            return getattr(real_jax.lax, name)

    class _Jax:
        _jaxglobal_cap = True
        lax = _Lax()

        def __getattr__(self, name):
            return getattr(real_jax, name)

    _Lax.while_loop = staticmethod(while_loop)
    return _Jax()


class _capped_while_loops:
    """Context manager: bound optax's line-search loops to ``trips`` while tracing on this thread."""

    def __init__(self, trips):
        self.trips = trips

    def __enter__(self):
        _install_while_loop_cap()
        self.prev = getattr(_CAP, "trips", None)
        _CAP.trips = self.trips

    def __exit__(self, *exc):
        _CAP.trips = self.prev


def _lbfgs(fun, z0, iters):
    """optax L-BFGS (zoom line search) with a fixed number of iterations.

    Steps that produce non-finite values are rejected (the iterate is kept), so
    functions with singularities inside the box cannot poison the batch.

    optax's zoom line search is traced with ``_capped_while_loops``: under ``jax.vmap`` it
    can keep looping after its 20-step limit, so a solve never returns (seen at a flat,
    converged point with a variable fixed at 0; tests/test_local.py).
    """
    with _capped_while_loops(LINESEARCH_MAX_TRIPS):
        return _lbfgs_traced(fun, z0, iters)


def _lbfgs_traced(fun, z0, iters):
    opt = optax.lbfgs()
    vg = optax.value_and_grad_from_state(fun)

    def step(carry, _):
        z, st = carry
        v, g = vg(z, state=st)
        g = jnp.where(jnp.isfinite(g), g, 0.0)
        u, st_new = opt.update(g, st, z, value=v, grad=g, value_fn=fun)
        z_new = optax.apply_updates(z, u)
        ok = jnp.all(jnp.isfinite(z_new)) & jnp.isfinite(fun(z_new))
        z = jnp.where(ok, z_new, z)
        st = jax.tree.map(lambda a, b: jnp.where(ok, a, b), st_new, st)
        return (z, st), None

    (z, _), _ = jax.lax.scan(step, (z0, opt.init(z0)), None, length=iters)
    return z


def make_local_solver(f, ineq=None, eq=None, inner=60, outer=12, rho0=10.0):
    """Return ``solve(x0, lo, hi) -> x``: a local minimizer near x0 within the box."""

    g, h = _vec(ineq), _vec(eq)
    constrained = ineq is not None or eq is not None

    def solve(x0, lo, hi):
        to_x, to_z = _box_map(lo, hi)
        z = to_z(x0)
        if not constrained:
            return to_x(_lbfgs(lambda z: f(to_x(z)), z, inner * 2))

        lam = jnp.zeros_like(h(x0))
        mu = jnp.zeros_like(g(x0))

        def viol(x):
            return jnp.maximum(jnp.max(jnp.maximum(g(x), 0.0), initial=0.0), jnp.max(jnp.abs(h(x)), initial=0.0))

        def outer_step(carry, _):
            z, lam, mu, rho, v_prev = carry

            def aug(z):
                x = to_x(z)
                hv, gv = h(x), g(x)
                return (f(x) + lam @ hv + 0.5 * rho * hv @ hv
                        + 0.5 / rho * jnp.sum(jnp.maximum(0.0, mu + rho * gv) ** 2 - mu**2))  # fmt: skip

            z = _lbfgs(aug, z, inner)
            x = to_x(z)
            lam = lam + rho * h(x)
            mu = jnp.maximum(0.0, mu + rho * g(x))
            v = viol(x)
            rho = jnp.where(v > 0.25 * v_prev, jnp.minimum(rho * 10.0, 1e8), rho)
            return (z, lam, mu, rho, v), None

        init = (z, lam, mu, jnp.asarray(rho0, dtype=x0.dtype), jnp.asarray(jnp.inf, dtype=x0.dtype))
        (z, *_), _ = jax.lax.scan(outer_step, init, None, length=outer)
        return to_x(z)

    return solve


def _color_columns(rows, cols, n):
    """Greedy coloring of the columns of a sparsity pattern: two columns with a nonzero in the
    same row get different colors. Returns ``(color per column, number of colors)``."""
    by_row = {}
    for r, c in zip(rows.tolist(), cols.tolist()):
        by_row.setdefault(r, []).append(c)
    nbrs = [set() for _ in range(n)]
    for cs in by_row.values():
        for c in cs:
            nbrs[c].update(cs)
    color = np.full(n, -1, np.int64)
    for j in range(n):
        used = {color[k] for k in nbrs[j] if k != j and color[k] >= 0}
        k = 0
        while k in used:
            k += 1
        color[j] = k
    return color, int(color.max()) + 1 if n else 0


def _jit(fn):
    return jax.jit(fn) if not COMPILE_OPTIONS else jax.jit(fn, compiler_options=dict(COMPILE_OPTIONS))


# Experimental, None by default: XLA options for the local solver's callbacks (``_Callbacks``)
COMPILE_OPTIONS = None
# The Lagrangian Hessian is compiled at LLVM -O0 first; when that compile takes longer than this (s),
# the -O0 executable is kept, else the Hessian is compiled again with XLA's defaults (None: always
# the defaults). minlp.org m79 (260 variables, 282 real powers): 165 s at the defaults, inside the
# first local solve, which neither the deadline nor pounce's max_wall_time can interrupt (the solve
# returned after 99-121 s of a 60 s limit); 8.9 s at -O0, 0.7 ms per call. Elsewhere the -O0 compile
# takes 0.1-1.5 s and the default one 0.2-3.6 s (stage-2b and -2c models, cold).
HESS_SLOW_O0 = 3.0


_SLOW_MODULES = {}  # ``_TieredJit``: HLO hash -> whether its -O0 compile took over HESS_SLOW_O0


class _TieredJit:
    """``jax.jit(fn)`` whose first call (or ``warm``) compiles at -O0, and again with XLA's defaults
    unless the -O0 compile took over ``HESS_SLOW_O0`` s. Falls back to ``jax.jit`` on any failure."""

    def __init__(self, fn):
        import threading

        self.jitted, self.exe, self.lock = jax.jit(fn), None, threading.Lock()

    def _build(self, args):
        import hashlib
        import time

        low = self.jitted.trace(*args).lower()
        key = hashlib.sha1(low.as_text().encode()).hexdigest()
        slow = _SLOW_MODULES.get(key)
        if slow is None:
            t = time.perf_counter()
            exe = low.compile(compiler_options={"xla_backend_optimization_level": 0})
            # (a persistent-cache hit compiles in no time: the verdict is kept per module, for the
            # process, so a second instance of the same callbacks does not take the slow path)
            slow = _SLOW_MODULES.setdefault(key, time.perf_counter() - t > HESS_SLOW_O0)
            if slow:
                return exe
        elif slow:
            return low.compile(compiler_options={"xla_backend_optimization_level": 0})
        return low.compile()

    def __call__(self, *args):
        if HESS_SLOW_O0 is None or COMPILE_OPTIONS:
            return self.jitted(*args)
        if self.exe is None:
            with self.lock:
                if self.exe is None:
                    try:
                        self.exe = self._build(args)
                    except Exception:  # noqa: BLE001 -- jit compiles it as before
                        self.exe = False
        if self.exe is False:
            return self.jitted(*args)
        try:
            return self.exe(*args)
        except Exception:  # noqa: BLE001 -- argument types other than the first call's
            return self.jitted(*args)
_MAX_COLOR_SHARE = 0.5  # compressed derivatives when they need at most this share of n directions


class _Callbacks:
    """Cyipopt-shaped callbacks for pounce: the same derivatives as ``pounce.jax.from_jax``'s dense
    path, with cheaper calls.

    * pounce converts every ``x`` it is called with by ``jnp.asarray``, an eager JAX op; the
      compiled functions here take the NumPy ``x`` directly. On small models the callbacks are
      most of a local solve (minlp.org m466: about 31,000 of them per branch-and-bound run).
    * The Jacobian and the Hessian of the Lagrangian are evaluated compressed (one forward
      direction per color of a column coloring of their sparsity pattern, Curtis-Powell-Reid)
      when that takes at most ``_MAX_COLOR_SHARE * n`` directions, instead of ``n``: on m466
      8 directions instead of 43 for the Jacobian (12 against 121 us per call). Each stored
      nonzero is read back from the compressed product: in its row, no other column of its color
      is nonzero.

    The sparsity structure is pounce's (``struct``, the problem object ``from_jax`` built from the
    jaxpr or the caller's patterns), so only the values are computed here.
    """

    def __init__(self, f, c, n, m, struct):
        self.m = m
        self._jrows, self._jcols = (np.asarray(v, np.int64) for v in struct.jacobianstructure())
        self._hrows, self._hcols = (np.asarray(v, np.int64) for v in struct.hessianstructure())
        self._f, self._grad = _jit(f), _jit(jax.grad(f))
        lag = (lambda x, lam, s: s * f(x) + jnp.dot(lam, c(x))) if m else (lambda x, s: s * f(x))
        self._jac_seed = self._hess_seed = None
        if m:
            self._c = _jit(c)
            color, k = _color_columns(self._jrows, self._jcols, n)
            if 0 < k <= _MAX_COLOR_SHARE * n:
                SJ = jnp.asarray(np.eye(k)[color].T)  # (k, n): column j in direction color[j]
                self._jac = _jit(lambda x: jax.vmap(lambda s: jax.jvp(c, (x,), (s,))[1])(SJ))
                self._jac_seed = color[self._jcols]
            else:
                self._jac = _jit(jax.jacfwd(c) if n < m else jax.jacrev(c))
        # the Hessian's full pattern (it is stored as the lower triangle) colored the same way
        full_r, full_c = np.r_[self._hrows, self._hcols], np.r_[self._hcols, self._hrows]
        color, k = _color_columns(full_r, full_c, n)
        if 0 < k <= _MAX_COLOR_SHARE * n:
            SH = jnp.asarray(np.eye(k)[color].T)
            grad_lag = jax.grad(lag)

            def hv(x, *a):
                return jax.vmap(lambda s: jax.jvp(lambda xx: grad_lag(xx, *a), (x,), (s,))[1])(SH)

            self._hess = _TieredJit(hv) if not COMPILE_OPTIONS else _jit(hv)
            self._hess_seed = color[self._hcols]
        else:
            self._hess = _TieredJit(jax.hessian(lag)) if not COMPILE_OPTIONS else _jit(jax.hessian(lag))

    def precompile(self, x0):
        """Compile every callback at ``x0`` in a background thread (returns its future).

        A callback's first call compiles it (XLA, several seconds on a cold cache under load), and
        that happens inside a local solve, which neither ``minimize``'s deadline nor pounce's
        ``max_wall_time`` can interrupt: on minlp.org m31 (cold, two solves at a time) the first
        local solve started 2 s before the limit and returned 10 s after it. Compiling while the
        root bound is computed takes that off the main thread; a callback called before its
        compile is done compiles as before."""
        from concurrent.futures import ThreadPoolExecutor

        from . import kcache

        x = np.asarray(x0, np.float64)
        lam = np.zeros(self.m)

        def run():
            self.objective(x)
            self.gradient(x)
            if self.m:
                self.constraints(x)
                self.jacobian(x)
            self.hessian(x, lam, 1.0)

        ex = ThreadPoolExecutor(1, thread_name_prefix="jaxglobal-local")
        fut = kcache.track(ex.submit(run))
        ex.shutdown(wait=False)
        return fut

    def objective(self, x):
        return float(self._f(x))

    def gradient(self, x):
        return np.asarray(self._grad(x), np.float64)

    def constraints(self, x):
        return np.asarray(self._c(x), np.float64)

    def jacobianstructure(self):
        return (self._jrows, self._jcols)

    def jacobian(self, x):
        J = np.asarray(self._jac(x), np.float64)
        if self._jac_seed is not None:  # compressed (k, m): J[r, c] at [color(c), r]
            return J[self._jac_seed, self._jrows]
        return J[self._jrows, self._jcols]

    def hessianstructure(self):
        return (self._hrows, self._hcols)

    def hessian(self, x, lam, obj_factor):
        H = np.asarray(self._hess(x, lam, obj_factor) if self.m else self._hess(x, obj_factor), np.float64)
        if self._hess_seed is not None:  # compressed (k, n): H[r, c] at [color(c), r]
            return H[self._hess_seed, self._hrows]
        return H[self._hrows, self._hcols]


def _pounce_local(f, ineq, eq, lo, hi, options=None, patterns=None):
    import pounce
    from pounce.jax import from_jax

    g, h = _vec(ineq), _vec(eq)
    xm = jnp.asarray(0.5 * (lo + hi))
    mi, me = g(xm).size, h(xm).size
    kw = dict(n=lo.size, lb=lo, ub=hi)
    if patterns is not None:
        # structural patterns (structure.py): no probing at build time (dense evaluation: colored
        # AD, sparse=True, made each solve 1.5 to 2.6 times slower on spectra2, syn05m02m, nous1)
        kw.update(hess_pattern=patterns.hess, **({"jac_pattern": patterns.jac} if mi + me else {}))
    c = (lambda x: jnp.concatenate([g(x), h(x)])) if mi + me else None
    if mi + me:
        kw.update(m=mi + me, cl=np.r_[np.full(mi, -1e20), np.zeros(me)], cu=np.zeros(mi + me))
        prob = from_jax(f, c, **kw)
    else:
        prob = from_jax(f, **kw)
    # the same problem with jaxglobal's callbacks (_Callbacks): pounce's sparsity, cheaper calls
    cb = _Callbacks(f, c, lo.size, mi + me, prob.problem_obj)
    ready = cb.precompile(np.clip(0.5 * (lo + hi), lo, hi))
    prob = pounce.Problem(n=lo.size, m=mi + me, problem_obj=cb, lb=lo, ub=hi, cl=kw.get("cl"), cu=kw.get("cu"))
    # bound_relax_factor 0: Ipopt's default (1e-8) lets a solution sit up to 1e-8 * max(1, |bound|)
    # past a bound; the caller clips it back into the box, which moves the constraint values by
    # slope x 1e-8 * |bound| and can push a feasible optimum past feas_tol (ex5_4_3: 1.6e-6, its
    # optimum found at the root was rejected for 50 s)
    opts = dict(print_level=0, tol=1e-10, max_iter=200, sb="yes", bound_relax_factor=0.0, **(options or {}))

    def with_bounds(lb, ub):  # the compiled functions are shared; only the bounds differ
        return pounce.Problem(n=lo.size, m=mi + me, problem_obj=prob.problem_obj, lb=lb, ub=ub,
                              cl=kw.get("cl"), cu=kw.get("cu"))  # fmt: skip

    def solve(X0, LO=None, HI=None, options=None):
        probs = [prob] * len(X0) if LO is None else [with_bounds(a, b) for a, b in zip(LO, HI)]
        res = pounce.solve_nlp_batch(probs, list(X0), options={**opts, **(options or {})})
        return np.stack([x for x, _ in res])

    solve.ready = ready  # (the callbacks' background compile: a solve before it is done waits for it)
    return solve


def _scipy_local(f, ineq, eq, lo, hi):
    from scipy.optimize import minimize

    g, h = _vec(ineq), _vec(eq)
    fvg = jax.jit(jax.value_and_grad(f))
    gj = jax.jit(lambda x: (g(x), jax.jacfwd(g)(x)))
    hj = jax.jit(lambda x: (h(x), jax.jacfwd(h)(x)))
    def fun(x):
        return tuple(np.asarray(v, dtype=np.float64) for v in fvg(x))

    def one(x0, bounds):
        if ineq is None and eq is None:
            return minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=bounds).x
        cons = []
        if ineq is not None:
            cons.append({"type": "ineq", "fun": lambda x: -np.asarray(gj(x)[0]), "jac": lambda x: -np.asarray(gj(x)[1])})
        if eq is not None:
            cons.append({"type": "eq", "fun": lambda x: np.asarray(hj(x)[0]), "jac": lambda x: np.asarray(hj(x)[1])})
        return minimize(fun, x0, jac=True, method="SLSQP", bounds=bounds, constraints=cons,
                        options={"maxiter": 200, "ftol": 1e-12}).x  # fmt: skip

    def solve(X0, LO=None, HI=None, options=None):  # ``options`` (pounce's) are ignored
        LO, HI = (np.broadcast_to(lo, np.shape(X0)), np.broadcast_to(hi, np.shape(X0))) if LO is None else (LO, HI)
        return np.stack([one(x0, list(zip(a, b))) for x0, a, b in zip(X0, LO, HI)])

    return solve


NEAR_ZERO = 0.1  # |incumbent| below which local solves are repeated with the objective scaled up
MAX_OBJ_SCALE = 1e6


def near_zero_options(fun, abs_tol=1e-6):
    """Extra pounce options for an objective whose incumbent value ``fun`` is near zero, or None.

    An interior-point solve with the default barrier start (``mu_init = 0.1``)
    and an objective of size ~1e-6 is steered by the barrier, not by ``f``: on
    ex6_2_6 (optimum -2.6e-6 at a bound) every start ends at the interior KKT
    point +7.1e-7. Scaling the objective by ``1 / max(|fun|, abs_tol)`` (at most
    ``MAX_OBJ_SCALE``) and starting the barrier small lets ``f`` steer. Only
    used for extra solves: their results are checked like any other.
    """
    if not np.isfinite(fun) or abs(fun) >= NEAR_ZERO:
        return None
    scale = min(MAX_OBJ_SCALE, 1.0 / max(abs(fun), abs_tol))
    return {"obj_scaling_factor": float(scale), "mu_init": 1e-6}


def make_local(f, ineq, eq, lo, hi, solver="auto", patterns=None):
    """Batched local solver ``X0 (k, n) -> X (k, n)`` on the box [lo, hi].

    The solver is called as ``solve(X0, LO=None, HI=None, options=None)``: ``LO``/``HI``
    are per-start boxes; ``options`` are extra pounce (Ipopt-style) options for this
    call, e.g. ``near_zero_options(...)`` (the other backends ignore them).
    ``patterns`` (a ``structure.Structure``) gives pounce the derivative sparsity patterns."""
    lo, hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    if solver == "auto":
        solver = "pounce" if importlib.util.find_spec("pounce") else "optax"
    if solver == "pounce":
        return _pounce_local(f, ineq, eq, lo, hi, patterns=patterns)
    if solver == "scipy":
        return _scipy_local(f, ineq, eq, lo, hi)
    if solver == "optax":
        one = make_local_solver(f, ineq, eq)
        batched = jax.jit(jax.vmap(one, in_axes=(0, 0, 0)))

        def solve(X0, LO=None, HI=None, options=None, k=8):  # pad to a multiple of k starts; ``options`` ignored
            n = len(X0)
            LO, HI = (np.broadcast_to(lo, np.shape(X0)), np.broadcast_to(hi, np.shape(X0))) if LO is None else (LO, HI)
            pad = lambda A: np.concatenate([A, np.repeat(A[:1], -n % k, 0)])  # noqa: E731
            return np.asarray(batched(jnp.asarray(pad(X0)), jnp.asarray(pad(LO)), jnp.asarray(pad(HI))))[:n]

        return solve
    raise ValueError(f"unknown local_solver {solver!r}")
