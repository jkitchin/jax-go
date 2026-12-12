# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 18. The training landscape of a tiny network: multistart minima and certified ε-sublevel boxes
#
# Notebook 17 trains small tanh networks to a certified global minimum of the training loss. Here we use that
# certificate to look at the landscape around the optimum: how rough it is, and how degenerate the minima are.
#
# Two views:
#
# * **multistart**: many L-BFGS-B runs from random weights. The distribution of the final losses shows how rough
#   the landscape is (how many distinct minima there are and how often each one is reached), and the
#   certified optimum $f^*$ from jaxglobal shows which of them is global;
# * **ε-sublevel boxes**: for each weight $w_i$, the certified range of $w_i$ over all weights that fit within
#   $\varepsilon$ of the best possible loss,
#   $$\Big[\min_{L(w)\le f^*+\varepsilon} w_i,\; \max_{L(w)\le f^*+\varepsilon} w_i\Big].$$
#   Each end is one constrained global solve. A wide range means the loss is flat (degenerate) in that weight near
#   the optimum, and a range that jumps as $\varepsilon$ grows means another basin has come within $\varepsilon$. Unlike
#   multistart, this is exact: no weight vector that fits within $\varepsilon$ lies outside the box, whether or
#   not a local solver ever finds it. A solve stopped by its time limit still returns a valid lower bound, so its box
#   is a valid outer enclosure, only looser.
#
# The model, the data and the symmetry constraints are those of notebook 17, repeated here so that this notebook
# runs on its own.
#
# **The problem.** One input, $H$ tanh hidden units, one linear output,
# $\hat y(x) = \sum_j v_j \tanh(w_j x + b_j) + c$, fitted by mean squared error to 20 noisy samples of
# $\sin 2x$ on $[-2, 2]$. That is $3H+1$ weights; we take $H = 1$ (4 weights) and $H = 2$ (7 weights).
# Every weight is confined to $[-3, 3]$, and "global" means global over that box; the optima below sit on its edge.
#
# **Symmetry.** $\tanh$ is odd, so flipping the signs of $w_j$, $b_j$ and $v_j$ together leaves the network unchanged, and
# so does reordering the hidden units. Every minimum therefore has (at least) $2^H H!$ exact copies. They make the
# landscape look more degenerate than it is, and they make branch and bound prove the same thing $2^H H!$ times.
# The certified solves keep one copy: $v_j \ge 0$ (in the box) and $w_1 \le w_2 \le \dots$ (an inequality). The
# multistart runs use the full box, as ordinary training would, and their endpoints are mapped to the same canonical
# copy before they are compared.
#
# Run time: about 40 minutes on a 4-core cloud VM, mostly the certified solves for $H = 2$.

# %%
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize as local_minimize

from jaxglobal import minimize  # importing jaxglobal enables float64

B = 3.0  # every weight in [-B, B]
rng = np.random.default_rng(0)
X = np.linspace(-2, 2, 20)
Y = np.sin(2 * X) + 0.05 * rng.standard_normal(X.size)


def make_loss(H):
    def loss(p):
        w, b, v, c = p[:H], p[H : 2 * H], p[2 * H : 3 * H], p[3 * H]
        h = jnp.tanh(X[:, None] * w + b)
        return jnp.mean(((h * v).sum(axis=1) + c - Y) ** 2)  # (h * v).sum, not h @ v: see the note below

    return loss


LOSS = {H: make_loss(H) for H in (1, 2)}  # one function object per network: jaxglobal caches kernels by identity


def names(H):
    return [f"w{j+1}" for j in range(H)] + [f"b{j+1}" for j in range(H)] + [f"v{j+1}" for j in range(H)] + ["c"]


def canonical_box(H):
    """The box with v >= 0, and the inequality w_1 <= ... <= w_H (None for H = 1)."""
    lo, hi = np.full(3 * H + 1, -B), np.full(3 * H + 1, B)
    lo[2 * H : 3 * H] = 0.0
    order = (lambda p: p[: H - 1] - p[1:H]) if H > 1 else None
    return lo, hi, order


def canonicalize(p, H):
    """The symmetric copy of p with every v_j >= 0 and the units sorted by w_j."""
    p = np.array(p, dtype=float)
    w, b, v, c = p[:H].copy(), p[H : 2 * H].copy(), p[2 * H : 3 * H].copy(), p[3 * H]
    s = np.where(v < 0, -1.0, 1.0)
    w, b, v = s * w, s * b, s * v
    k = np.argsort(w, kind="stable")
    return np.concatenate([w[k], b[k], v[k], [c]])


# %% [markdown]
# The data, and a check of the symmetry: a random weight vector and its canonical copy give the same loss.
#
# (One detail of writing the model: jaxglobal relaxes `dot_general` between two variable arrays only for 1-D inner
# products, so the output layer is written `(h * v).sum(axis=1)` rather than `h @ v`. The two are the same function.)

# %%
p = rng.uniform(-B, B, 7)
print("loss(p) =", float(LOSS[2](p)), " loss(canonical p) =", float(LOSS[2](canonicalize(p, 2))))

fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(X, Y, "o", label="data")
xx = np.linspace(-2, 2, 200)
ax.plot(xx, np.sin(2 * xx), "k--", lw=1, label=r"$\sin 2x$")
ax.set_xlabel("x"), ax.set_ylabel("y"), ax.legend()
plt.tight_layout()

# %% [markdown]
# ## Certified global optima
#
# As in notebook 17: one call per network, on the canonical box.

# %%
cert = {}
for H in (1, 2):
    lo, hi, order = canonical_box(H)
    t = time.time()
    r = minimize(LOSS[H], lo, hi, ineq=order)
    cert[H] = r
    print(f"H = {H} ({3*H+1} weights): {r.status}, f* = {r.fun:.7g}, lower bound = {r.lower_bound:.7g}, "
          f"{r.nodes} nodes, {time.time() - t:.0f} s")
    print("   " + ", ".join(f"{n} = {x:+.3f}" for n, x in zip(names(H), r.x)))


# %% [markdown]
# ## Multistart: how rough is the landscape?
#
# 1000 L-BFGS-B runs per network from uniform random weights in the full box $[-3,3]^{3H+1}$, with tight
# tolerances so that each run ends at a stationary point (or at a corner of the box). The endpoints are then
# canonicalized and grouped: two endpoints are the same minimum if their canonical weights agree to 1e-2.

# %%
N_STARTS = 1000


def multistart(H, n=N_STARTS, seed=1):
    loss = LOSS[H]
    vg = jax.jit(jax.value_and_grad(loss))
    fun = lambda p: tuple(np.asarray(a, dtype=float) for a in vg(p))
    starts = np.random.default_rng(seed).uniform(-B, B, (n, 3 * H + 1))
    ends, vals = [], []
    for p0 in starts:
        r = local_minimize(fun, p0, jac=True, method="L-BFGS-B", bounds=[(-B, B)] * (3 * H + 1),
                           options=dict(maxiter=20000, ftol=1e-15, gtol=1e-10))
        ends.append(r.x), vals.append(r.fun)
    return np.array(ends), np.array(vals)


def cluster(ends, vals, H, tol=1e-2):
    """Greedy grouping of canonical endpoints; returns a list of dicts, best loss first."""
    canon = np.array([canonicalize(e, H) for e in ends])
    groups = []
    for i in np.argsort(vals):
        for g in groups:
            if np.max(np.abs(canon[i] - g["x"])) < tol:
                g["members"].append(i)
                break
        else:
            groups.append(dict(x=canon[i], f=vals[i], members=[i]))
    for g in groups:
        g["count"] = len(g["members"])
        g["on_bound"] = int(np.sum(np.isclose(np.abs(g["x"]), B, atol=1e-6)))
        # distinct raw (un-canonicalized) copies of this minimum that multistart actually reached
        raw = np.round(ends[g["members"]], 2)
        g["copies"] = len(np.unique(raw, axis=0))
    return canon, groups


ms = {}
for H in (1, 2):
    t = time.time()
    ends, vals = multistart(H)
    canon, groups = cluster(ends, vals, H)
    ms[H] = dict(ends=ends, vals=vals, canon=canon, groups=groups)
    fstar = cert[H].fun
    hit = np.mean(vals <= fstar + 1e-6 * max(1, abs(fstar)))
    print(f"H = {H}: {len(groups)} distinct minima from {N_STARTS} starts ({time.time() - t:.0f} s); "
          f"{100 * hit:.1f}% of starts reach the certified f* = {fstar:.6g}; best found {vals.min():.6g}")
    print(f"   {'loss':>10} {'starts':>7} {'raw copies':>10} {'weights at ±3':>14}")
    for g in groups[:12]:
        print(f"   {g['f']:10.6f} {g['count']:7d} {g['copies']:10d} {g['on_bound']:14d}")
    if len(groups) > 12:
        print(f"   ... {len(groups) - 12} more, {sum(g['count'] for g in groups[12:])} starts")

# %% [markdown]
# The distribution of final losses. Top: a histogram on a log scale. Bottom: the final losses sorted, one point
# per start. Flat steps are minima, and the width of a step is the fraction of starts that end there (the size of
# its basin of attraction, as seen by L-BFGS-B from uniform starts). The dashed line is the certified $f^*$; the
# certificate says nothing lies below it.

# %%
fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
for k, H in enumerate((1, 2)):
    vals, fstar = ms[H]["vals"], cert[H].fun
    ax = axes[0, k]
    bins = np.logspace(np.log10(vals.min() * 0.9), np.log10(vals.max() * 1.1), 60)
    ax.hist(vals, bins=bins, color="C0")
    ax.axvline(fstar, color="k", ls="--", lw=1, label=f"certified $f^*$ = {fstar:.4g}")
    ax.set_xscale("log"), ax.set_xlabel("final training loss"), ax.set_ylabel("starts")
    ax.set_title(f"H = {H} ({3*H+1} weights), {N_STARTS} L-BFGS-B starts"), ax.legend()
    ax = axes[1, k]
    ax.plot(np.linspace(0, 1, vals.size), np.sort(vals), ".", ms=3)
    ax.axhline(fstar, color="k", ls="--", lw=1)
    ax.set_yscale("log"), ax.set_xlabel("fraction of starts"), ax.set_ylabel("final loss (sorted)")
plt.tight_layout()
plt.savefig("../figures/nn_training_multistart.png", dpi=150)

# %% [markdown]
# ### Degeneracy: the symmetric copies
#
# The endpoints that reach the global minimum, before and after canonicalization, projected on two weights of the
# first hidden unit. Before, they sit at the $2^H H!$ symmetric copies of one point (those that L-BFGS-B happened to
# reach); after, they collapse onto one.

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, H in zip(axes, (1, 2)):
    m, fstar = ms[H], cert[H].fun
    best = m["vals"] <= fstar + 1e-6 * max(1, abs(fstar))
    i, j = 0, 2 * H  # w1 and v1
    ax.plot(m["ends"][best, i], m["ends"][best, j], "o", mfc="none", label="raw endpoints")
    ax.plot(m["canon"][best, i], m["canon"][best, j], "x", color="C3", ms=10, label="canonical copy")
    ax.set_xlim(-B - 0.2, B + 0.2), ax.set_ylim(-B - 0.2, B + 0.2)
    ax.set_xlabel(names(H)[i]), ax.set_ylabel(names(H)[j])
    ax.set_title(f"H = {H}: {best.sum()} starts at the global minimum"), ax.legend(fontsize=8)
plt.tight_layout()

# %% [markdown]
# ## Certified ε-sublevel boxes
#
# For each weight, two constrained solves: minimize and maximize $w_i$ subject to $L(w) \le f^* + \varepsilon$,
# on the canonical box. Each solve gives two numbers:
#
# * the **proven bound** (the solve's lower bound): no weight vector within $\varepsilon$ of $f^*$ has $w_i$ beyond it.
#   These give the *outer* box;
# * the **attained value** (a feasible point): some weight vector within $\varepsilon$ reaches it. The *inner* box
#   is the hull of these points, the certified optimum and the multistart endpoints within $\varepsilon$: every
#   value in it is reached by a known weight vector.
#
# When a solve is proven optimal the two agree; when it stops at its time limit the true range lies between them.
# For $H = 1$ we use three tolerances, $\varepsilon = 1\%, 10\%, 50\%$ of $f^*$, without a time limit; for $H = 2$ one,
# $\varepsilon = 10\%$ of $f^*$, with 30 s per solve.

# %%
def sublevel_box(H, eps, time_limit=np.inf):
    loss, (lo, hi, order) = LOSS[H], canonical_box(H)
    level = cert[H].fun + eps
    if order is None:
        g = lambda p: loss(p) - level
    else:
        g = lambda p: jnp.concatenate([jnp.atleast_1d(loss(p) - level), order(p)])
    n = 3 * H + 1
    outer, inner, status = np.full((n, 2), np.nan), np.full((n, 2), np.nan), []
    for i in range(n):
        for side, s in ((0, 1.0), (1, -1.0)):  # min w_i, then max w_i (as min -w_i)
            q = minimize(lambda p, i=i, s=s: s * p[i], lo, hi, ineq=g, time_limit=time_limit)
            outer[i, side] = s * q.lower_bound
            inner[i, side] = s * q.fun if np.isfinite(q.fun) else np.nan
            status.append(q.status)
    # every known point within eps widens the inner box: the optimum, and the multistart endpoints
    known = np.vstack([cert[H].x[None], ms[H]["canon"][ms[H]["vals"] <= level]])
    inner[:, 0] = np.fmin(inner[:, 0], known.min(axis=0))
    inner[:, 1] = np.fmax(inner[:, 1], known.max(axis=0))
    return outer, inner, status


boxes = {}
for H, epss, tl in ((1, (0.01, 0.1, 0.5), np.inf), (2, (0.1,), 30.0)):
    for rel in epss:
        t = time.time()
        eps = rel * cert[H].fun
        outer, inner, status = sublevel_box(H, eps, tl)
        boxes[H, rel] = (eps, outer, inner)
        print(f"H = {H}, ε = {rel:.0%} of f* ({eps:.3g}): {time.time() - t:.0f} s, "
              f"{status.count('optimal')}/{len(status)} solves proven optimal")
        for n_, o, ii in zip(names(H), outer, inner):
            print(f"   {n_:>3}: proven [{o[0]:+.3f}, {o[1]:+.3f}]   known points span [{ii[0]:+.3f}, {ii[1]:+.3f}]")

# %% [markdown]
# The boxes, one row per weight, with the canonical multistart endpoints whose loss is within $\varepsilon$ drawn on
# top. Every such endpoint must lie inside the proven box, which is a check on the certificate. The black tick is
# the certified optimum.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), gridspec_kw=dict(width_ratios=[4, 7]))
for ax, H in zip(axes, (1, 2)):
    keys = sorted(rel for h, rel in boxes if h == H)
    n = 3 * H + 1
    m = ms[H]
    for k, rel in enumerate(reversed(keys)):
        eps, outer, inner = boxes[H, rel]
        c = plt.cm.viridis(0.25 + 0.5 * k / max(1, len(keys) - 1))
        for i in range(n):
            ax.plot(outer[i], [i, i], color=c, lw=10 - 3 * k, alpha=0.35 if H == 2 else 0.8,
                    solid_capstyle="butt", label=f"proven, ε = {rel:.0%} f*" if i == 0 else None)
            if H == 2:
                ax.plot(inner[i], [i, i], color=c, lw=4, solid_capstyle="butt",
                        label="known points" if i == 0 else None)
        within = m["vals"] <= cert[H].fun + eps
        bad = np.any((m["canon"][within] < outer[:, 0] - 1e-6) | (m["canon"][within] > outer[:, 1] + 1e-6), axis=1)
        print(f"H = {H}, ε = {rel:.0%}: {within.sum()} multistart endpoints within ε, {bad.sum()} outside the proven box")
    eps, outer, inner = boxes[H, max(keys)]
    within = m["vals"] <= cert[H].fun + eps
    for i in range(n):
        ax.plot(m["canon"][within, i], np.full(within.sum(), i) + 0.25, "|", color="C3", ms=6,
                label="multistart endpoints" if i == 0 else None)
        ax.plot(cert[H].x[i], i, "|", color="k", ms=18, mew=2, label="certified optimum" if i == 0 else None)
    ax.set_yticks(range(n)), ax.set_yticklabels(names(H)), ax.invert_yaxis()
    ax.set_xlim(-B - 0.2, B + 0.2), ax.set_xlabel("weight value")
    ax.set_title(f"H = {H}: weights with loss ≤ f* + ε")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
plt.tight_layout()
plt.savefig("../figures/nn_training_sublevel.png", dpi=150)

# %% [markdown]
# ## Certified profiles
#
# The sublevel boxes give one interval per weight. A **profile** shows the whole curve: for each value $t$ of one
# weight, the best loss that the other weights can reach,
# $$P_i(t) = \min_{w:\ w_i = t} L(w).$$
# Each point is one global solve with $w_i$ fixed (its lower and upper bounds both set to $t$), over the remaining
# weights on the canonical box. A solve returns a bracket: its lower bound is proven, and its loss is attained by
# real weights. When the solve is proven optimal the two agree.
#
# How to read a profile:
#
# * a flat stretch at the minimum level means degeneracy in that weight: the other weights compensate;
# * several dips are separate basins. They are not symmetric copies, because the solves run on the canonical box;
# * $\{t: P_i(t) \le f^* + \varepsilon\}$ is exactly the set of values of $w_i$ in the $\varepsilon$-sublevel set, so the
#   $\varepsilon$-box is its hull. This gives a check between the two computations.
#
# For $H = 2$ the profiles are only for the input weights $w_1, w_2$. With $w_1$ fixed, the ordering $w_1 \le w_2$
# is a bound on $w_2$ (and the reverse with $w_2$ fixed), so the profile solves need no inequality.
#
# A cheap companion curve on a denser grid is a **local profile**: the best of 20 L-BFGS-B runs from random starts,
# with the same weight fixed. It is only an upper bound on $P_i$, but where it meets the certified points, the local
# runs found the best weights.
#
# Every profile point gets a time limit (15 s for $H = 1$, 30 s for $H = 2$). The degenerate points need it: with
# $w_1 = 0$ the unit is constant, so $v_1 \tanh(b_1)$ and $c$ can trade off along a whole valley of equal loss, and
# branch and bound closes such a valley slowly.

# %%
import gc

import jaxglobal.bnb

# free the kernels of the 30 sublevel-box solves: the notebook holds them all, and memory runs short in the profiles
jaxglobal.bnb.clear_cache()
jax.clear_caches()
gc.collect()


def profile_box(H, i, t):
    """Canonical box with weight i fixed at t; with H = 2 and an input weight fixed, the ordering becomes a bound."""
    lo, hi, order = canonical_box(H)
    lo, hi = lo.copy(), hi.copy()
    lo[i] = hi[i] = t
    if H == 2 and i in (0, 1):
        j = 1 - i
        if i == 0:
            lo[j] = max(lo[j], t)  # w1 = t <= w2
        else:
            hi[j] = min(hi[j], t)  # w1 <= w2 = t
        order = None
    return lo, hi, order


def certified_profile(H, i, n, time_limit):
    lo0, hi0, _ = canonical_box(H)
    ts = np.linspace(lo0[i], hi0[i], n)
    out = np.full((n, 2), np.nan)  # (lower bound, attained loss)
    status = []
    for k, t in enumerate(ts):
        lo, hi, order = profile_box(H, i, t)
        if np.any(lo > hi):  # empty (cannot happen on these grids, but cheap to guard)
            status.append("infeasible")
            continue
        r = minimize(LOSS[H], lo, hi, ineq=order, time_limit=time_limit)  # same function: kernels reused
        out[k] = r.lower_bound, r.fun
        status.append(r.status)
    return ts, out, status


def local_profile(H, i, n=61, starts=20, seed=2):
    vg = jax.jit(jax.value_and_grad(LOSS[H]))
    fun = lambda p: tuple(np.asarray(a, dtype=float) for a in vg(p))
    lo0, hi0, _ = canonical_box(H)
    ts = np.linspace(lo0[i], hi0[i], n)
    best = np.full(n, np.inf)
    rng_ = np.random.default_rng(seed)
    for k, t in enumerate(ts):
        lo, hi, _ = profile_box(H, i, t)
        for _ in range(starts):
            r = local_minimize(fun, rng_.uniform(lo, hi), jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)),
                               options=dict(maxiter=20000, ftol=1e-15, gtol=1e-10))
            best[k] = min(best[k], r.fun)
    return ts, best


PROFILES = [(1, i, 41, 15.0) for i in range(4)] + [(2, i, 13, 30.0) for i in (0, 1)]
prof = {}
for H, i, n, tl in PROFILES:
    t0 = time.time()
    ts, out, status = certified_profile(H, i, n, tl)
    lts, lbest = local_profile(H, i)
    prof[H, i] = dict(ts=ts, out=out, status=status, lts=lts, lbest=lbest)
    print(f"H = {H}, {names(H)[i]:>2}: {status.count('optimal')}/{n} points proven, {time.time() - t0:.0f} s; "
          f"largest bracket {np.nanmax(out[:, 1] - out[:, 0]):.2e}")

# %% [markdown]
# The check against the sublevel boxes: every grid value whose attained profile loss is within $\varepsilon$ must lie
# inside the proven $\varepsilon$-box.

# %%
for (H, i), pr in prof.items():
    for (h, rel), (eps, outer, inner) in boxes.items():
        if h != H:
            continue
        level = cert[H].fun + eps
        inside = pr["out"][:, 1] <= level
        bad = inside & ((pr["ts"] < outer[i, 0] - 1e-6) | (pr["ts"] > outer[i, 1] + 1e-6))
        print(f"H = {H}, {names(H)[i]:>2}, ε = {rel:.0%}: {inside.sum():2d} grid values within ε, "
              f"{bad.sum()} outside the proven box")

# %% [markdown]
# The profiles. Blue points are proven; orange bars are the brackets of points stopped by their time limit. The
# gray curve is the local profile, and the faint red dots are the 1000 multistart endpoints (canonicalized) at
# their own loss. Dashed: the certified $f^*$. Dotted: $f^* + \varepsilon$ for each tolerance used above, with black
# ticks at the ends of the proven $\varepsilon$-box on that level. Where the profile is below a dotted line, the weight
# value must lie between that line's ticks.

# %%
fig, axd = plt.subplot_mosaic("ABCD;EEFF", figsize=(13, 7.5))
panels = dict(zip("ABCDEF", prof))
for key, (H, i) in panels.items():
    ax, pr = axd[key], prof[H, i]
    fstar = cert[H].fun
    ax.plot(pr["lts"], pr["lbest"], "-", color="0.6", lw=1, label="local profile (20 starts)")
    done = np.array([s == "optimal" for s in pr["status"]])
    lo_, hi_ = pr["out"][:, 0], pr["out"][:, 1]
    ax.plot(pr["ts"][done], hi_[done], "o", color="C0", ms=4, label="certified point")
    if (~done).any():
        ax.vlines(pr["ts"][~done], lo_[~done], hi_[~done], color="C1", lw=3, label="bracket (time limit)")
    m = ms[H]
    ax.plot(m["canon"][:, i], m["vals"], ".", color="C3", ms=3, alpha=0.3, label="multistart endpoints")
    ax.axhline(fstar, color="k", ls="--", lw=1, label="certified $f^*$")
    for (h, rel), (eps, outer, inner) in boxes.items():
        if h == H:
            ax.axhline(fstar + eps, color="k", ls=":", lw=0.8)
            ax.plot(outer[i], [fstar + eps] * 2, "|", color="k", ms=10, mew=1.5)
    top = min(np.nanmax(hi_), 0.45)
    ax.set_ylim(fstar - 0.05 * (top - fstar) - 0.002, top + 0.03 * (top - fstar))
    ax.set_xlabel(names(H)[i]), ax.set_title(f"H = {H}: profile of {names(H)[i]}", fontsize=10)
    if key in "AE":
        ax.set_ylabel("min loss with the weight fixed")
axd["A"].legend(fontsize=7, loc="lower left")
plt.tight_layout()
plt.savefig("../figures/nn_training_profiles.png", dpi=150)

# %% [markdown]
# ## Discussion
#
# **How rough.** Not very, at this size. After removing the symmetric copies, each network has 6 distinct minima
# among 1000 starts. The global one is reached from 78% ($H = 1$) and 89% ($H = 2$) of the starts. The next best
# are well separated in loss: 0.398 and 0.403 for $H = 1$ (against 0.310), and 0.147 for $H = 2$ (against
# 0.055). The minima reached by a single start each may be flat regions where L-BFGS-B stopped rather than real
# basins; multistart cannot tell them apart. The certificate settles the one question that multistart cannot:
# nothing lies below the dashed line.
#
# **Degeneracy from symmetry.** L-BFGS-B reaches all of the symmetric copies of the global minimum: 2 for
# $H = 1$ and 8 for $H = 2$. In the raw weights, the global optimum looks like 2 or 8 separate minima. After
# canonicalization it is one point. Any degeneracy beyond these copies has to show up in the sublevel boxes.
#
# **Degeneracy near the optimum, $H = 1$.** All 24 solves are proven, so the boxes are exact: the proven and attained
# ends agree. Within 1% of $f^*$, the input weight is pinned against the edge of the box ($w_1 \in [2.71, 3]$),
# and the other weights are confined to small intervals. The near-optimal set is a small region, so the minimum
# is not degenerate beyond its symmetry. It widens smoothly at 10%. At 50%, every weight fills the box, because
# the level $f^* + \varepsilon = 0.465$ is above the variance of the data (0.417). At that level a constant fit is
# good enough. A dead unit ($v_1 = 0$, any $w_1$ and $b_1$) is within $\varepsilon$, and so is a saturated unit used
# as a second bias ($v_1 \tanh(\cdot) \approx \mp 3$ offsetting $c = \pm 3$). These flat directions are a real
# degeneracy of the model, which no symmetry constraint removes.
#
# **$H = 2$.** Only 1 of the 14 solves finishes in its 30 s, so here the proven ranges are outer bounds and the
# truth lies between the dark and light bars. Even these loose bounds say something definite. Every network within
# 10% of $f^*$ has one unit with $w \le 0$ and one with $w \ge 0$, and both output weights are bounded away from
# zero ($v_1 \ge 0.75$, $v_2 \ge 0.50$). So no near-optimal network has a dead unit, and the degeneracy seen for
# $H = 1$ at large $\varepsilon$ does not appear at this level. Ordering the units by $w$ is what makes the two units
# distinguishable here. With an ordering by $b$, which nearly ties at the optimum ($-0.024$ and $-0.006$), the
# two units can swap within $\varepsilon$; in an earlier run of this notebook with that ordering, the ranges of
# $w_1$ and $w_2$ came out identical.
#
# **Profiles.** They show the same structure as curves. For $H = 1$ (163 of the 164 points proven; the other is the
# degenerate $w_1 = 0$, which ends with a bracket of 1e-4):
#
# * $w_1$: the second-best minimum (0.3976) is a separate dip at $w_1 \approx -1.5$. On $-0.5 \lesssim w_1 \le 0$ the
#   profile is flat at the variance of the data, because there the unit cannot do better than a constant. From $w_1 = 0$
#   the loss falls all the way to the edge of the box, so the box is what holds the optimum at $w_1 = 3$;
# * $b_1$: one smooth well around 0, with the other minima at the edges of the box;
# * $v_1$ and $c$: a narrow well and then a flat plateau, near 0.405, on both sides. Beyond the well, a large $v_1$ or a large
#   offset $c$ is absorbed by a saturated unit, which is the flat-direction degeneracy seen in the 50% box, now
#   along the whole range.
#
# For $H = 2$ (21 of 26 points proven in 30 s; the rest are drawn as brackets), the profile of $w_1$ is flat at exactly
# 0.3102 for $w_1 \ge 0$. That is the optimum of the 1-unit network: when both units increase, the second one adds
# nothing. The shelf near 0.147 at $w_1 \approx -2$ to $-1.5$ is the second-best $H = 2$ minimum. The local profile
# (gray) agrees with every proven point and lies inside every bracket. At this size, local search with a weight
# fixed already finds the best fit, and the certificate is what makes the curve a proven lower envelope.
#
# **Checks.** Every multistart endpoint within $\varepsilon$, after canonicalization, lies inside the proven box
# (0 outside, for each tolerance), and so does every profile grid value whose loss is within $\varepsilon$.
#
# **Cost and scope.** With 4 weights a full set of boxes takes under a minute per tolerance. With 7 weights, exact boxes would
# take several minutes per solve, so a time limit and outer bounds are the practical compromise. With 10 weights
# even the optimum is not certified (notebook 17). Profiles are cheaper per point than boxes: a 41-point profile of
# one weight takes 30 to 45 s for $H = 1$, because fixing a weight leaves a smaller problem. For $H = 2$ a 13-point
# profile takes about 3 minutes, and a few points stay brackets at 30 s each.
