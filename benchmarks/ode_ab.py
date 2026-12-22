"""Global parameter estimation on a fixed backward Euler grid: reduced space against simultaneous.

Problem (gasoil, methanol; data, right-hand sides, y0 and parameter bounds of
``jaxglobal.applications.kinetics``): ``min_theta sum_i ||y_{k_i}(theta) - z_i||^2`` where
``y_{k+1} = y_k + h_k f(t_{k+1}, y_{k+1}, theta)`` on the grid ``implicit_ode.grid(tau, hmax)``, every
state in the box ``Y`` (``Y_GASOIL`` / ``Y_METHANOL``). Formulations of this one discrete problem:

* ``reduced``: ``theta`` only; the trajectory is ``jaxglobal.BackwardEuler`` (Newton point solve,
  interval state and sensitivity enclosures, ``implicit_ode.py``);
* ``half``: ``reduced`` on the same grid with every step halved;
* ``extrap``: ``theta`` only; the states are ``2 y_half - y_full`` (Richardson extrapolation of the two grids,
  which cancels the leading error of backward Euler). A different discrete problem from ``reduced``;
* ``sim``: ``(theta, y_1..y_N)`` with ``y_k in Y`` and the stacked BE residuals as ``eq``;
* ``baron_sim`` / ``couenne_sim``: the ``sim`` model in Pyomo (same grid, bounds, objective);
* ``rk4`` / ``rk4_noab`` / ``couenne_rk4``: the RK4 model of ``kinetics.PROBLEMS`` (a different discretization; a
  baseline only, not comparable with the BE optimum).

Suffix ``_noab``: ``alphabb=False``; ``reduced_safe``: ``safe=True``. All runs use the gap and
feasibility tolerances of ``benchmarks/run.py`` (``ABS_GAP``, ``REL_GAP``, ``FEAS_TOL``), BARON
through GAMS with ``optca``/``optcr`` set to the same values. jaxglobal runs use ``JAXGLOBAL_CACHE=0``,
so ``time_first_s`` includes tracing and compiling; ``time_warm_s`` is a second solve in the same
process. ``cert_ub_be`` is the upper end of a point-box enclosure of the BE objective at the returned
``theta`` (``implicit.point_enclosure``, ulp-widened, not directed rounding); ``phi_be`` is its float64
point value.

    python benchmarks/ode_ab.py PROBLEM MODE HMAX              # one CSV row to stdout
    python benchmarks/ode_ab.py --all > benchmarks/results/ode_ab.csv
    python benchmarks/ode_ab.py --enclosure gasoil 0.1 > benchmarks/results/ode_enclosure.csv
    python benchmarks/ode_ab.py --refine benchmarks/results/ode_ab.csv > benchmarks/results/ode_refine.csv
    python benchmarks/ode_ab.py --check benchmarks/results/ode_ab.csv > benchmarks/results/ode_bound_check.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

TIME_LIMIT = 600.0
Y_GASOIL = ([-0.1, -0.1], [1.1, 1.1])  # slack below 0: theta_1 = 0 puts y_2 = 0 on the boundary otherwise
Y_METHANOL = ([-0.05] * 3, [1.05] * 3)
FIELDS = ["problem", "formulation", "solver", "alphabb", "safe", "hmax", "N", "n_var", "n_eq", "status", "fun",
          "lower_bound", "gap", "nodes", "iterations", "verified", "theta", "time_first_s", "time_warm_s",
          "phi_be", "cert_ub_be", "message"]  # fmt: skip
PLAN = [  # (problem, mode, hmax) of --all
    *[("gasoil", m, 0.1) for m in ("reduced", "reduced_noab", "reduced_safe", "sim", "sim_noab", "baron_sim",
                                   "couenne_sim", "rk4", "rk4_noab", "couenne_rk4")],
    *[("gasoil", m, h) for h in (0.05, 0.025, 0.0125) for m in ("reduced", "couenne_sim")],
    *[("methanol", m, 0.2) for m in ("reduced", "couenne_sim", "rk4")],
    ("gasoil", "half", 0.1), ("gasoil", "extrap", 0.1), ("gasoil", "extrap", 0.0125),
]  # fmt: skip
REDUCED = ("reduced", "half", "extrap")  # formulations in theta only
# BARON: the GAMS community license here refuses models of more than about 31-40 variables
# (measured: 30 solves, 40 is refused); the BE gasoil model has 3 + 2N >= 43. One row records it.


# ---------------------------------------------------------------- the discrete problem
def be_problem(name, hmax):
    """Data, grid and BackwardEuler block of one problem."""
    import jax.numpy as jnp

    from jaxglobal import BackwardEuler
    from jaxglobal.applications import kinetics as K
    from jaxglobal.implicit_ode import grid

    if name == "gasoil":
        tau, Z, y0, (tlo, thi), (ylo, yhi) = K.GASOIL_TAU, K.GASOIL_Z, [1.0, 0.0], ([0.0] * 3, [20.0] * 3), Y_GASOIL

        def rhs(t, y, th):
            return jnp.stack([-(th[0] + th[2]) * y[0] ** 2, th[0] * y[0] ** 2 - th[1] * y[1]])
    elif name == "methanol":
        tau, Z, y0, (tlo, thi), (ylo, yhi) = K.METHANOL_TAU, K.METHANOL_Z, [1.0, 0.0, 0.0], ([0, 0.1, 0, 0, 0], [5.0] * 5), Y_METHANOL

        def rhs(t, y, th):
            den = (th[1] + th[4]) * y[0] + y[1]
            r = th[0] * y[1] / den
            return jnp.stack([
                -(2 * th[1] - r + th[2] + th[3]) * y[0],
                th[0] * y[0] * (th[1] * y[0] - y[1]) / den + th[2] * y[0],
                th[0] * y[0] * (y[1] + th[4] * y[0]) / den + th[3] * y[0],
            ])  # fmt: skip
    else:
        raise ValueError(name)
    times, rows = grid(tau, hmax)
    ode = BackwardEuler(rhs, y0, times, ylo, yhi, name=f"{name}_be_h{hmax:g}")
    return dict(name=name, hmax=hmax, rhs=rhs, tau=np.asarray(tau), Z=np.asarray(Z), y0=np.asarray(y0, float),
                tlo=np.asarray(tlo, float), thi=np.asarray(thi, float), ylo=np.asarray(ylo, float),
                yhi=np.asarray(yhi, float), times=times, rows=rows, ode=ode, N=ode.N, m=ode.m, p=len(tlo))  # fmt: skip


def states(P, form="reduced"):
    """``theta ->`` discrete states at the measurement times: ``reduced``, ``half`` or ``extrap``."""
    from jaxglobal import BackwardEuler

    full, rows = P["ode"], P["rows"]
    if form == "reduced":
        return lambda th: full(th)[rows]
    t = P["times"]
    halved = np.sort(np.concatenate([t, 0.5 * (t[:-1] + t[1:])]))
    half = BackwardEuler(P["rhs"], P["y0"], halved, P["ylo"], P["yhi"], name=f"{P['name']}_half_h{P['hmax']:g}")
    if form == "half":
        return lambda th: half(th)[2 * rows + 1]
    return lambda th: 2 * half(th)[2 * rows + 1] - full(th)[rows]


def reduced(P, form="reduced"):
    import jax.numpy as jnp

    y, Z = states(P, form), P["Z"][1:]
    return lambda th: jnp.sum((y(th) - Z) ** 2)


def simultaneous(P):
    """``(f, eq, lo, hi)`` on ``z = (theta, y_1, ..., y_N)``."""
    import jax
    import jax.numpy as jnp

    p, m, N, rows, Z = P["p"], P["m"], P["N"], P["rows"], P["Z"][1:]
    t1, h = jnp.asarray(P["times"][1:]), jnp.asarray(np.diff(P["times"]))
    y0 = jnp.asarray(P["y0"])

    def f(z):
        return jnp.sum((z[p:].reshape(N, m)[rows] - Z) ** 2)

    def eq(z):
        th, Y = z[:p], z[p:].reshape(N, m)
        prev = jnp.concatenate([y0[None], Y[:-1]])
        return (Y - prev - h[:, None] * jax.vmap(lambda t, y: P["rhs"](t, y, th))(t1, Y)).reshape(-1)

    lo = np.concatenate([P["tlo"], np.tile(P["ylo"], N)])
    hi = np.concatenate([P["thi"], np.tile(P["yhi"], N)])
    return f, eq, lo, hi


def pyomo_be(P):
    """The ``sim`` model in Pyomo: same grid, state box, residuals and objective."""
    import pyomo.environ as pe

    p, m, N, rows, Z, y0 = P["p"], P["m"], P["N"], P["rows"], P["Z"][1:], P["y0"]
    t1, h = P["times"][1:], np.diff(P["times"])
    M = pe.ConcreteModel()
    M.x = pe.Var(range(p), bounds=lambda M, i: (P["tlo"][i], P["thi"][i]), initialize=lambda M, i: 0.5 * (P["tlo"][i] + P["thi"][i]))
    M.y = pe.Var(range(N), range(m), bounds=lambda M, k, s: (P["ylo"][s], P["yhi"][s]), initialize=0.5)
    M.c = pe.ConstraintList()

    class Th:  # theta[i] -> Pyomo variable, so the jnp right-hand side is reused as plain arithmetic
        def __getitem__(self, i):
            return M.x[i]

    rhs = pyomo_rhs(P["name"])
    for k in range(N):
        y = [M.y[k, s] for s in range(m)]
        prev = list(y0) if k == 0 else [M.y[k - 1, s] for s in range(m)]
        for s, v in enumerate(rhs(t1[k], y, Th())):
            M.c.add(y[s] - prev[s] - float(h[k]) * v == 0)
    M.obj = pe.Objective(expr=sum((M.y[int(r), s] - float(Z[i, s])) ** 2 for i, r in enumerate(rows) for s in range(m)))
    return M


def pyomo_rhs(name):
    if name == "gasoil":
        return lambda t, y, th: [-(th[0] + th[2]) * y[0] ** 2, th[0] * y[0] ** 2 - th[1] * y[1]]

    def rhs(t, y, th):
        den = (th[1] + th[4]) * y[0] + y[1]
        r = th[0] * y[1] / den
        return [-(2 * th[1] - r + th[2] + th[3]) * y[0], th[0] * y[0] * (th[1] * y[0] - y[1]) / den + th[2] * y[0],
                th[0] * y[0] * (y[1] + th[4] * y[0]) / den + th[3] * y[0]]  # fmt: skip

    return rhs


def rk4_problem(name):
    from jaxglobal.applications import kinetics as K

    return next(q for q in K.PROBLEMS if q.name.startswith(name))


# ---------------------------------------------------------------- one run
def certify(P, theta, form="reduced"):
    """``(phi_be, cert_ub_be)`` of the discrete objective at ``theta``: float64 value, point-box enclosure upper end."""
    import jax.numpy as jnp

    from jaxglobal.implicit import point_enclosure

    phi = reduced(P, form)
    th = jnp.asarray(theta, jnp.float64)
    return float(phi(th)), float(point_enclosure(phi, th, safe=True)[1])


def run_jaxglobal(problem, mode, hmax, tl):
    import jax.numpy as jnp

    import run as R
    from jaxglobal import minimize

    base = mode.removesuffix("_noab").removesuffix("_safe")
    opts = dict(alphabb="_noab" not in mode, safe=mode.endswith("_safe"))
    P = be_problem(problem, hmax) if base != "rk4" else None
    if base in REDUCED:
        args, kw, n_eq = (reduced(P, base), jnp.asarray(P["tlo"]), jnp.asarray(P["thi"])), {}, 0
    elif base == "sim":
        f, eq, lo, hi = simultaneous(P)
        args, kw, n_eq = (f, jnp.asarray(lo), jnp.asarray(hi)), dict(eq=eq), P["N"] * P["m"]
    elif base == "rk4":
        q = rk4_problem(problem)
        args, kw, n_eq = (q.f, jnp.asarray(q.lo), jnp.asarray(q.hi)), {}, 0
    else:
        raise ValueError(mode)
    times = []
    for _ in range(2):  # the second (warm) solve only when the first finished within the time limit
        t0 = time.perf_counter()
        r = minimize(*args, **kw, **opts, abs_tol=R.ABS_GAP, rel_tol=R.REL_GAP, feas_tol=R.FEAS_TOL, time_limit=tl)
        times.append(time.perf_counter() - t0)
        if r.status == "time_limit":
            break
    p = len(args[1]) if base != "sim" else P["p"]
    theta = np.asarray(r.x)[:p]
    phi_be, cert = certify(P, theta, base if base in REDUCED else "reduced") if P is not None and np.all(np.isfinite(theta)) else (np.nan, np.nan)
    return dict(problem=problem, formulation=base, solver="jaxglobal", alphabb=opts["alphabb"], safe=opts["safe"],
                hmax=hmax if P else rk4_problem(problem).name, N=P["N"] if P else "", n_var=len(args[1]), n_eq=n_eq,
                status=r.status, fun=float(r.fun), lower_bound=float(r.lower_bound), gap=float(r.gap), nodes=r.nodes,
                iterations=r.iterations, verified=bool(r.verified), theta=" ".join(f"{v:.8g}" for v in theta),
                time_first_s=round(times[0], 2), time_warm_s=round(times[1], 2) if len(times) > 1 else "", phi_be=phi_be, cert_ub_be=cert,
                message=r.message[:160])  # fmt: skip


def run_external(problem, mode, hmax, tl):
    import flagship as FS
    import pyomo.environ as pe

    solver, form = mode.split("_")
    if form == "sim":
        P = be_problem(problem, hmax)
        t0 = time.perf_counter()
        M = pyomo_be(P)
    else:
        P = None
        t0 = time.perf_counter()
        M = rk4_problem(problem).pyomo()
    build = time.perf_counter() - t0
    with tempfile.TemporaryDirectory() as tmp:
        if solver == "baron":
            gms = pathlib.Path(tmp, "m.gms")
            M.write(str(gms), format="gams", io_options=dict(solver="baron"))
            r = FS.run_baron(gms, tl, tmp)
        else:
            nl = pathlib.Path(tmp, "m.nl")
            M.write(str(nl), format="nl", io_options=dict(symbolic_solver_labels=False))
            r = FS.run_couenne(nl, tl, tmp)
    nv = sum(1 for _ in M.component_data_objects(pe.Var))
    nc = sum(1 for _ in M.component_data_objects(pe.Constraint))
    primal, dual = float(r.get("primal", np.nan) or np.nan), float(r.get("dual", np.nan) or np.nan)
    return dict(problem=problem, formulation=form, solver=solver, alphabb="", safe="",
                hmax=hmax if P else rk4_problem(problem).name, N=P["N"] if P else "", n_var=nv, n_eq=nc,
                status=r.get("status"), fun=primal, lower_bound=dual, gap=primal - dual, nodes=r.get("nodes", ""),
                iterations="", verified="", theta="", time_first_s=round(float(r.get("time", np.nan)), 2),
                time_warm_s="", phi_be="", cert_ub_be="",
                message=(r.get("message") or "")[:120] + f" [pyomo build {build:.1f}s]")  # fmt: skip


# ---------------------------------------------------------------- diagnostics
def enclosure_table(problem, hmax, samples=64, seed=0):
    """Certification and wrapping of ``enclose_trajectory`` on boxes of decreasing width.

    Two families: the ``k^p`` uniform subdivision of the parameter box (k = 1, 2, 4, 8 for p = 3) and
    boxes of relative width ``w`` centred on the BE incumbent ``theta_ref`` (clipped to the box). Per
    family and order: share of boxes certified on every step, mean number of certified steps, the
    first failure's status counts, and the wrapping ratio ``width([y_N]) / range(sampled y_N)`` (largest over
    the states; samples: the box corners and ``samples`` uniform points, so the ratio is an upper bound).
    """
    import jax
    import jax.numpy as jnp

    from jaxglobal.implicit_ode import enclose_trajectory

    P = be_problem(problem, hmax)
    ode, p = P["ode"], P["p"]
    tlo, thi = P["tlo"], P["thi"]
    ode(jnp.asarray(0.5 * (tlo + thi)))
    ref = THETA_REF.get((problem, hmax))
    fams = []
    for k in (1, 2, 4, 8) if p <= 3 else (1, 2, 3):
        e = np.linspace(0, 1, k + 1)
        g = np.stack(np.meshgrid(*[np.arange(k)] * p, indexing="ij"), -1).reshape(-1, p)
        fams.append((f"grid k={k}", tlo + (thi - tlo) * e[g], tlo + (thi - tlo) * e[g + 1]))
    if ref is not None:
        ref = np.asarray(ref)
        for w in (0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.001):
            r = 0.5 * w * (thi - tlo)
            fams.append((f"centred w={w}", np.maximum(ref - r, tlo)[None], np.minimum(ref + r, thi)[None]))
    rng = np.random.default_rng(seed)
    out = []
    for order in (0, 1, 2):
        run = jax.jit(jax.vmap(lambda a, b, o=order: enclose_trajectory(ode, a, b, o)))
        for name, L, U in fams:
            (enc, status) = run(jnp.asarray(L), jnp.asarray(U))
            status = np.asarray(status)
            ylo, yhi = (np.asarray(v) for v in enc[0])
            full = np.all(status == 0, axis=1)
            nok = np.argmax(status != 0, axis=1)
            nok = np.where(full, P["N"], nok)
            first = np.where(full, 0, status[np.arange(len(status)), np.minimum(nok, P["N"] - 1)])
            wrap = []
            for i in np.flatnonzero(full)[:16]:
                corners = np.stack(np.meshgrid(*[[0.0, 1.0]] * p, indexing="ij"), -1).reshape(-1, p)
                th = L[i] + (U[i] - L[i]) * np.concatenate([corners, rng.random((samples, p))])
                ys = np.asarray(jax.vmap(ode)(jnp.asarray(th)))[:, -1]
                rngw = ys.max(0) - ys.min(0)
                wrap.append(np.max((yhi[i, -1] - ylo[i, -1]) / np.maximum(rngw, 1e-300)))
            out.append(dict(problem=problem, hmax=hmax, N=P["N"], order=order, family=name, boxes=len(L),
                            certified=float(full.mean()), mean_ok_steps=float(nok.mean()),
                            fail_state=int(np.sum(first == 1)), fail_S=int(np.sum(first == 2)),
                            fail_T=int(np.sum(first == 3)),
                            wrap_ratio_median=float(np.median(wrap)) if wrap else np.nan,
                            wrap_ratio_max=float(np.max(wrap)) if wrap else np.nan))  # fmt: skip
    return out


# theta of the reduced BE optimum (benchmarks/results/ode_ab.csv), the centre of the enclosure table
THETA_REF = {("gasoil", 0.1): (15.597883, 9.30987, 0.0)}
# the continuous-time local estimates (benchmarks/results/ode_refine.csv)
THETA_CONTINUOUS = {"gasoil": (11.846738, 8.3445194, 1.00144), "methanol": (1.7751814, 2.1679831, 1.8575593, 1.8024472, 0.0)}


def refine_table(csv_path):
    """Continuous-time check of every estimate: SSE of an accurate ODE solve at ``theta`` and the largest
    deviation of the discrete states at the measurement times. Also the continuous-time least-squares
    estimate from local solves (``scipy.optimize.least_squares``, 20 starts; not certified)."""
    from scipy.integrate import solve_ivp
    from scipy.optimize import least_squares

    from jaxglobal.applications import kinetics as K

    def ode_np(name):
        if name == "gasoil":
            return (lambda t, y, th: [-(th[0] + th[2]) * y[0] ** 2, th[0] * y[0] ** 2 - th[1] * y[1]],
                    K.GASOIL_TAU, K.GASOIL_Z, [1.0, 0.0], ([0.0] * 3, [20.0] * 3))  # fmt: skip
        f = pyomo_rhs("methanol")
        return (lambda t, y, th: f(t, y, th), K.METHANOL_TAU, K.METHANOL_Z, [1.0, 0.0, 0.0], ([0, 0.1, 0, 0, 0], [5.0] * 5))

    def traj(name, th):
        f, tau, Z, y0, _ = ode_np(name)
        s = solve_ivp(f, (tau[0], tau[-1]), y0, args=(th,), t_eval=tau, method="Radau", rtol=1e-12, atol=1e-14)
        return s.y.T

    rows = [r for r in csv.DictReader(open(csv_path)) if r["theta"].strip()]
    out = []
    best = {}
    for name in sorted({r["problem"] for r in rows}):
        f, tau, Z, y0, (lo, hi) = ode_np(name)
        rng = np.random.default_rng(0)
        cands = []
        for x0 in rng.uniform(lo, hi, (20, len(lo))):
            try:
                s = least_squares(lambda th: (traj(name, th)[1:] - Z[1:]).ravel(), x0, bounds=(lo, hi), xtol=1e-12, ftol=1e-14)
                cands.append((2 * s.cost, s.x))
            except Exception:
                pass
        best[name] = min(cands, key=lambda c: c[0])
        out.append(dict(problem=name, source="continuous local (20 starts)", hmax="", theta=" ".join(f"{v:.8g}" for v in best[name][1]),
                        fun_discrete="", sse_continuous=best[name][0], max_state_dev="", dist_to_continuous=0.0))  # fmt: skip
    for r in rows:
        th = np.array([float(v) for v in r["theta"].split()])
        Yc = traj(r["problem"], th)
        Z = ode_np(r["problem"])[2]
        dev = ""
        if r["formulation"] in (*REDUCED, "sim"):
            P = be_problem(r["problem"], float(r["hmax"]))
            import jax.numpy as jnp

            Yd = np.asarray(states(P, r["formulation"] if r["formulation"] in REDUCED else "reduced")(jnp.asarray(th)))
            dev = float(np.max(np.abs(Yd - Yc[1:])))
        out.append(dict(problem=r["problem"], source=f"{r['solver']} {r['formulation']} ab={r['alphabb']} safe={r['safe']}",
                        hmax=r["hmax"], theta=r["theta"], fun_discrete=r["fun"],
                        sse_continuous=float(np.sum((Yc[1:] - Z[1:]) ** 2)), max_state_dev=dev,
                        dist_to_continuous=float(np.max(np.abs(th - best[r["problem"]][1])))))  # fmt: skip
    return out


def bound_check(csv_path, n=20000, seed=0):
    """Every lower bound against sampled values of its objective (a regression check, not a certificate).

    Samples: ``n`` uniform ``theta``, and points at relative distances 1e-8 to 1e-1 around the continuous-time
    estimate and around every ``theta`` returned for the same objective (none for RK4: Couenne's is not stored). A trajectory in ``Y`` is a feasible point of ``sim``, so ``sim``
    rows use the reduced objective. ``tol`` covers the digits that the external solvers print."""
    import jax
    import jax.numpy as jnp

    tol = 1e-8
    rows = [r for r in csv.DictReader(open(csv_path)) if r["lower_bound"] not in ("", "nan")]
    key = lambda r: (r["problem"], "reduced" if r["formulation"] == "sim" else r["formulation"], r["hmax"])  # noqa: E731
    best = {}
    for k in dict.fromkeys(map(key, rows)):
        problem, form, hmax = k
        if form == "rk4":
            q = rk4_problem(problem)
            f, lo, hi = q.f, np.asarray(q.lo, float), np.asarray(q.hi, float)
        else:
            P = be_problem(problem, float(hmax))
            f, lo, hi = reduced(P, form), P["tlo"], P["thi"]
        rng = np.random.default_rng(seed)
        X = [rng.uniform(lo, hi, (n, lo.size))]
        returned = sorted({r["theta"] for r in rows if key(r) == k and r["theta"].strip()})
        for c in [np.array(THETA_CONTINUOUS[problem]), *(np.array([float(v) for v in th.split()]) for th in returned)]:
            X += [c[None], c + (hi - lo) * rng.normal(size=(n // 4, lo.size)) * 10.0 ** rng.uniform(-8, -1, (n // 4, 1))]
        X = np.clip(np.concatenate(X), lo, hi)
        g = jax.jit(jax.vmap(f))
        v = np.concatenate([np.asarray(g(jnp.asarray(x))) for x in np.array_split(X, 20)])
        best[k] = float(np.nanmin(v)), int(np.isfinite(v).sum())
    return [dict(problem=r["problem"], formulation=r["formulation"], solver=r["solver"], alphabb=r["alphabb"], safe=r["safe"],
                 hmax=r["hmax"], lower_bound=r["lower_bound"], min_sampled=best[key(r)][0], n_defined=best[key(r)][1],
                 ok=float(r["lower_bound"]) <= best[key(r)][0] + tol) for r in rows]  # fmt: skip


# ---------------------------------------------------------------- driver
def one(problem, mode, hmax, tl):
    if mode.startswith(("baron", "couenne")):
        return run_external(problem, mode, hmax, tl)
    return run_jaxglobal(problem, mode, hmax, tl)


def config(tl):
    import jax
    import pyomo.version
    import scipy

    import run as R

    return dict(time_limit_s=tl, abs_gap=R.ABS_GAP, rel_gap=R.REL_GAP, feas_tol=R.FEAS_TOL, y_gasoil=Y_GASOIL,
                y_methanol=Y_METHANOL, plan=PLAN, jax=jax.__version__, pyomo=pyomo.version.version,
                scipy=scipy.__version__, python=platform.python_version(), machine=platform.machine(),
                cpu=subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip(),
                baron="GAMS 52 BARON 25.12.10 (community license)", couenne="0.5.8",
                jaxglobal_cache="JAXGLOBAL_CACHE=0 for jaxglobal runs")  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("problem", nargs="?")
    ap.add_argument("mode", nargs="?")
    ap.add_argument("hmax", nargs="?", type=float)
    ap.add_argument("--time-limit", type=float, default=TIME_LIMIT)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--enclosure", nargs=2, metavar=("PROBLEM", "HMAX"))
    ap.add_argument("--refine", metavar="CSV")
    ap.add_argument("--check", metavar="CSV")
    ap.add_argument("--config", action="store_true")
    a = ap.parse_args()
    if a.config:
        print(json.dumps(config(a.time_limit), indent=1))
        return
    if a.enclosure:
        rows = enclosure_table(a.enclosure[0], float(a.enclosure[1]))
        w = csv.DictWriter(sys.stdout, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        return
    if a.refine or a.check:
        rows = refine_table(a.refine) if a.refine else bound_check(a.check)
        w = csv.DictWriter(sys.stdout, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        return
    w = csv.DictWriter(sys.stdout, FIELDS)
    if a.all:
        w.writeheader()
        env = dict(os.environ, JAXGLOBAL_CACHE="0")
        for problem, mode, hmax in PLAN:
            cmd = [sys.executable, __file__, problem, mode, str(hmax), "--time-limit", str(a.time_limit)]
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=env, timeout=3 * a.time_limit + 600)
                line = p.stdout.strip().splitlines()[-1:] if p.returncode == 0 else []
                err = "" if line else (p.stderr.strip().splitlines() or ["?"])[-1][:200]
            except subprocess.TimeoutExpired:
                line, err = [], "killed: subprocess timeout"
            if line:
                print(line[0], flush=True)
            else:
                w.writerow(dict(problem=problem, formulation=mode, hmax=hmax, status="error", message=err))
                sys.stdout.flush()
        return
    w.writerow(one(a.problem, a.mode, a.hmax, a.time_limit))


if __name__ == "__main__":
    main()
