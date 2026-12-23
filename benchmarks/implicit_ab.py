"""Reduced-space (implicit block) against simultaneous (equality-constrained) formulations.

Each case is ``min_x f(x, y(x))`` with ``F(x, y(x)) = 0``. Modes:

* ``reduced``: ``minimize(lambda x: f(x, block(x)), X)``; branch on ``x`` only, ``y`` by
  ``jaxglobal.Implicit`` (Newton point solve, Krawczyk enclosure, implicit derivatives);
* ``simultaneous``: ``minimize(f(x, y), X x Y, eq=F)``; branch on ``(x, y)``;
* ``explicit``: ``y(x)`` in closed form, where one exists (a reference only).

The state box ``Y`` is the same in both formulations. Each case runs in its own process, so the
time includes tracing and compiling (and loading kernels from ``kcache``; ``JAXGLOBAL_CACHE=0`` for
cold times); ``--repeat 2`` adds the time of a second solve in the same process (warm).

    python benchmarks/implicit_ab.py --list
    python benchmarks/implicit_ab.py CASE MODE [--repeat 2]     # one CSV row to stdout
    python benchmarks/implicit_ab.py --all > benchmarks/results/implicit_ab.csv
"""

import argparse
import csv
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIELDS = ["case", "mode", "n_branch", "status", "fun", "lower_bound", "gap", "nodes", "iterations", "verified",
          "time_s", "warm_time_s"]  # fmt: skip
TIME_LIMIT = 300.0


def cases():
    import jax.numpy as jnp

    from jaxglobal import Implicit

    out = {}

    # notebook 19: y + y^3 = x, f = y + 2 (x^2 - 0.5)^2 on [-1, 1]
    cub = Implicit(lambda x, y: y + y**3 - x, [-1.0], [1.0], name="cubic")
    out["cubic"] = dict(
        X=([-1.0], [1.0]), Y=([-1.0], [1.0]),
        f=lambda x, y: y[0] + 2 * (x[0] ** 2 - 0.5) ** 2,
        F=lambda x, y: y + y**3 - x, block=cub, explicit=None,
    )  # fmt: skip

    # y^2 = x (positive root), a nonconvex outer objective; explicit reference y = sqrt(x)
    sq = Implicit(lambda x, y: y**2 - x, [0.5], [2.5], name="square")
    out["sqrt"] = dict(
        X=([1.0], [4.0]), Y=([0.5], [2.5]),
        f=lambda x, y: jnp.sin(3 * y[0]) + 0.1 * x[0],
        F=lambda x, y: y**2 - x, block=sq, explicit=lambda x: jnp.sqrt(x),
    )  # fmt: skip

    # the coupled two-state system, a nonconvex objective and a nonlinear reduced constraint
    def F2(x, y):
        return jnp.stack([y[0] + 0.1 * y[1] ** 2 - x[0], y[1] + 0.1 * y[0] ** 2 - x[1]])

    out["coupled"] = dict(
        X=([0.1, 0.1], [0.3, 0.3]), Y=([0.0, 0.0], [0.5, 0.5]),
        f=lambda x, y: -y[0] ** 2 - y[1] ** 2 + 0.1 * x[0] * x[1],
        g=lambda x, y: y[0] * y[1] - 0.04,
        F=F2, block=Implicit(F2, [0.0, 0.0], [0.5, 0.5], name="coupled"), explicit=None,
    )  # fmt: skip

    # a chain of m states driven by two inputs: F_i = y_i + 0.05 (y_{i-1}^2 + y_{i+1}^2) - c_i(x)
    for m in (3, 6, 10):
        k = jnp.arange(1, m + 1)
        cs, sn = jnp.cos(jnp.pi * k / (m + 1)), jnp.sin(jnp.pi * k / (m + 1))

        def Fc(x, y, cs=cs, sn=sn):
            z = jnp.concatenate([jnp.zeros(1), y, jnp.zeros(1)])
            return y + 0.05 * (z[:-2] ** 2 + z[2:] ** 2) - (x[0] * cs + x[1] * sn)

        out[f"chain{m}"] = dict(
            X=([-1.0, -1.0], [1.0, 1.0]), Y=([-2.0] * m, [2.0] * m),
            f=lambda x, y: jnp.mean((y**2 - 0.5) ** 2) + 0.1 * x[0] * x[1],
            F=Fc, block=Implicit(Fc, [-2.0] * m, [2.0] * m, name=f"chain{m}"), explicit=None,
        )  # fmt: skip
    return out


def run(case, mode, repeat=1):
    import jax.numpy as jnp

    from jaxglobal import minimize

    c = cases()[case]
    n = len(c["X"][0])
    f, F, g = c["f"], c["F"], c.get("g")
    if mode == "reduced":
        blk = c["block"]
        args = (lambda x: f(x, blk(x)), jnp.array(c["X"][0]), jnp.array(c["X"][1]))
        kw = dict(ineq=(lambda x: g(x, blk(x))) if g else None)
        nb = n
    elif mode == "simultaneous":
        lo = jnp.array(c["X"][0] + c["Y"][0])
        hi = jnp.array(c["X"][1] + c["Y"][1])
        args = (lambda z: f(z[:n], z[n:]), lo, hi)
        kw = dict(eq=lambda z: F(z[:n], z[n:]), ineq=(lambda z: g(z[:n], z[n:])) if g else None)
        nb = lo.size
    elif mode == "explicit":
        if c["explicit"] is None:
            return None
        yx = c["explicit"]
        args = (lambda x: f(x, yx(x)), jnp.array(c["X"][0]), jnp.array(c["X"][1]))
        kw = dict(ineq=(lambda x: g(x, yx(x))) if g else None)
        nb = n
    else:
        raise ValueError(mode)
    times = []
    for _ in range(repeat):
        t = time.time()
        r = minimize(*args, time_limit=TIME_LIMIT, **kw)
        times.append(time.time() - t)
    return dict(case=case, mode=mode, n_branch=nb, status=r.status, fun=float(r.fun),
                lower_bound=float(r.lower_bound), gap=float(r.gap), nodes=r.nodes, iterations=r.iterations,
                verified=bool(r.verified), time_s=round(times[0], 2),
                warm_time_s=round(times[1], 2) if len(times) > 1 else float("nan"))  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", nargs="?")
    ap.add_argument("mode", nargs="?")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    names = ["cubic", "sqrt", "coupled", "chain3", "chain6", "chain10"]
    if a.list:
        print("\n".join(names))
        return
    w = csv.DictWriter(sys.stdout, FIELDS)
    if a.all:
        w.writeheader()
        for case in names:
            for mode in ("explicit", "reduced", "simultaneous"):
                p = subprocess.run([sys.executable, __file__, case, mode, "--repeat", str(a.repeat)],
                                   capture_output=True, text=True, cwd=ROOT)  # fmt: skip
                row = p.stdout.strip().splitlines()[-1:] if p.returncode == 0 else []
                if row and row[0]:
                    print(row[0], flush=True)
                elif p.returncode != 0:
                    print(f"{case},{mode},,error: {p.stderr.strip().splitlines()[-1:]}", flush=True)
        return
    row = run(a.case, a.mode, a.repeat)
    if row is not None:
        w.writerow(row)


if __name__ == "__main__":
    main()
