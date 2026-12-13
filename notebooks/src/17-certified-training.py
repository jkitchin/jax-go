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
# # 17. Training a tiny neural network to certified global optimality
#
# Notebook 11 optimizes over the *inputs* of a trained network. Here the variables are the *weights*: the training
# loss is an ordinary JAX function of them, so `minimize` can train the network to a **proven** global minimum of
# the loss, with an upper bound (the trained weights) and a lower bound that no other weights can beat.
#
# The catch is size. Branch and bound has to cover the whole weight box, and the effort grows roughly
# exponentially with the number of weights. This notebook shows how far that goes: a 4-weight network takes
# seconds, a 7-weight network minutes, and a 10-weight network is not certified in five minutes.
#
# **The problem.** One input, $H$ tanh hidden units, one linear output,
# $\hat y(x) = \sum_j v_j \tanh(w_j x + b_j) + c$, fitted by mean squared error to 20 noisy samples of
# $\sin 2x$ on $[-2, 2]$: $3H+1$ weights. Every weight is confined to $[-3, 3]$. Branch and bound needs a bounded
# box, so "global" means global over that box; the box is part of the model, like weight clipping.
#
# **Symmetry.** $\tanh$ is odd, so flipping the signs of $w_j$, $b_j$ and $v_j$ together leaves the network unchanged,
# and so does reordering the hidden units. Every minimum therefore has $2^H H!$ exact copies (2 for $H=1$, 8 for
# $H=2$, 48 for $H=3$), and branch and bound has to prove each of them separately. Two constraints keep exactly one
# copy: $v_j \ge 0$ (a bound) and an ordering of the units, $b_1 \le b_2 \le \dots$ or $w_1 \le w_2 \le \dots$ (an
# inequality). They do not change the optimal loss, but which ordering is used changes the cost.
#
# Notebook 18 uses the certificate to look at the landscape around the optimum.
#
# Run time: about 35 minutes on a 4-core cloud VM, most of it in the solves of the 7- and 10-weight networks.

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


def make_net(H):
    def net(p, x):
        w, b, v, c = p[:H], p[H : 2 * H], p[2 * H : 3 * H], p[3 * H]
        return (jnp.tanh(jnp.asarray(x)[:, None] * w + b) * v).sum(axis=1) + c

    return net


def make_loss(H):
    net = make_net(H)
    return lambda p: jnp.mean((net(p, X) - Y) ** 2)


def names(H):
    return [f"w{j+1}" for j in range(H)] + [f"b{j+1}" for j in range(H)] + [f"v{j+1}" for j in range(H)] + ["c"]


def full_box(H):
    return np.full(3 * H + 1, -B), np.full(3 * H + 1, B), None


def canonical_box(H, by="b"):
    """v >= 0 in the box, and the units ordered by their bias b (or input weight w), as an inequality."""
    lo, hi, _ = full_box(H)
    lo[2 * H : 3 * H] = 0.0
    k = H if by == "b" else 0
    order = (lambda p: p[k : k + H - 1] - p[k + 1 : k + H]) if H > 1 else None
    return lo, hi, order


# %% [markdown]
# The model is the plain JAX forward pass. One detail: jaxglobal relaxes `dot_general` between two variable arrays
# only for 1-D inner products, so the output layer is written `(h * v).sum(axis=1)` rather than `h @ v`. The two
# are the same function.

# %% [markdown]
# ## A baseline: multistart training
#
# What ordinary training finds: 200 L-BFGS-B runs from random weights in the box, keeping the best. Without a
# certificate this best value is only an upper bound on the global optimum.

# %%
def multistart(H, n=200, seed=1):
    vg = jax.jit(jax.value_and_grad(make_loss(H)))
    fun = lambda p: tuple(np.asarray(a, dtype=float) for a in vg(p))
    best = None
    vals = []
    for p0 in np.random.default_rng(seed).uniform(-B, B, (n, 3 * H + 1)):
        r = local_minimize(fun, p0, jac=True, method="L-BFGS-B", bounds=[(-B, B)] * (3 * H + 1),
                           options=dict(maxiter=20000, ftol=1e-15, gtol=1e-10))
        vals.append(r.fun)
        if best is None or r.fun < best.fun:
            best = r
    return best, np.array(vals)


ms = {}
for H in (1, 2, 3):
    t = time.time()
    best, vals = multistart(H)
    ms[H] = best
    print(f"H = {H} ({3*H+1} weights): best of 200 starts {best.fun:.7g}, "
          f"{np.mean(vals <= best.fun + 1e-6):.0%} of starts reach it ({time.time() - t:.0f} s)")

# %% [markdown]
# ## Certified training, with and without the symmetry constraints
#
# The full box (all symmetric copies) and the symmetry-broken box, for $H = 1$ and 2; for $H = 2$ both orderings;
# for $H = 3$ only the symmetry-broken box (48 copies of every minimum in the full box). Some solves have a time
# limit; a solve that reaches it returns its best weights and a proven lower bound, so the remaining gap says how
# far from certified it is.

# %%
CASES = [  # (H, label, box, time limit in s)
    (1, "full box", full_box(1), np.inf),
    (1, "symmetry broken", canonical_box(1), np.inf),
    (2, "full box", full_box(2), 300),
    (2, "symmetry broken", canonical_box(2, "b"), np.inf),
    (2, "ordered by w", canonical_box(2, "w"), np.inf),
    (3, "symmetry broken", canonical_box(3, "b"), 600),
]
runs = {}
for H, label, (lo, hi, order), tl in CASES:
    t = time.time()
    r = minimize(make_loss(H), lo, hi, ineq=order, time_limit=tl)
    runs[H, label] = r
    print(f"H = {H}, {label:15s}: {r.status:10s} f = {r.fun:.7g}  lower bound = {r.lower_bound:.7g}  "
          f"gap = {r.gap:.2e}  {r.nodes:7d} nodes  {time.time() - t:4.0f} s")

# %% [markdown]
# The certified weights, and how the best multistart result compares with the proven bounds.

# %%
for H in (1, 2, 3):
    r = runs[H, "symmetry broken"]
    print(f"H = {H}: [{r.lower_bound:.7g}, {r.fun:.7g}] proven to contain the global optimum; "
          f"multistart best {ms[H].fun:.7g}")
    print("   " + ", ".join(f"{n} = {x:+.3f}" for n, x in zip(names(H), r.x)))

# %% [markdown]
# Convergence of the bounds (from `Result.history`: iteration, nodes, lower bound, upper bound, open boxes), and
# the fitted networks.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
for k, ((H, label), r) in enumerate(runs.items()):
    h = np.array(r.history)
    if len(h) == 0:
        continue
    c = f"C{H - 1}"
    ls = {"symmetry broken": "-", "full box": ":", "ordered by w": "--"}[label]
    pos = h[:, 2] > 0  # the lower bound starts below zero, off a log axis
    ax.plot(h[:, 1], h[:, 3], ls, color=c, lw=1, alpha=0.6)
    ax.plot(h[pos, 1], h[pos, 2], ls, color=c, lw=2, label=f"H = {H}, {label}")
ax.set_xscale("log"), ax.set_yscale("log")
ax.set_xlabel("nodes"), ax.set_ylabel("loss bound")
ax.set_title("lower bound (thick) and incumbent (thin)")
ax.legend(fontsize=8)

ax = axes[1]
xx = np.linspace(-2, 2, 300)
ax.plot(X, Y, "ko", ms=4, label="data")
for H in (1, 2, 3):
    r = runs[H, "symmetry broken"]
    ax.plot(xx, make_net(H)(r.x, xx), color=f"C{H - 1}", label=f"H = {H}, loss {r.fun:.4f}")
ax.set_xlabel("x"), ax.set_ylabel("y"), ax.legend(fontsize=8)
ax.set_title("trained networks")
plt.tight_layout()
plt.savefig("../figures/nn_certified_training.png", dpi=150)

# %% [markdown]
# ## Discussion
#
# **What worked.** The 4-weight network is certified in seconds and the 7-weight network in about six minutes, both
# with a gap of 1e-6. The certified weights are the ones multistart already finds, so the certificate adds a proof,
# not a better fit.
#
# **Symmetry breaking is what makes the 7-weight case possible.** On the full box, every minimum appears $2^H H!$
# times. For $H = 1$ that costs a factor of about 3 in nodes (5231 against 1833). For $H = 2$, the full box ends its
# 300 s with a lower bound of 0.012 against the optimum 0.055, while the symmetry-broken box is certified. The choice
# of ordering matters too: ordering the units by bias took 691k nodes, ordering them by input weight 977k, for the
# same certificate. Nothing here predicts which ordering is cheaper; we tried both.
#
# **Where it stops.** The 10-weight network ($H = 3$) is not certified: after 600 s and a million nodes its lower
# bound is still 0, which is no better than the trivial bound for a squared loss, so it has no line on the log axis.
# The best fit (0.00063, from multistart and from the solver) is very likely optimal, but nothing here proves it.
# The likely reason is how a training loss is built: a mean over the data points of squared residuals, each a sum of
# products $v_j \tanh(w_j x_k + b_j)$. Over a wide box each product is relaxed loosely, and the relaxations of the
# 20 residuals are formed separately, so the looseness adds up instead of cancelling. The boxes have to become
# very small in every weight before the bound becomes informative, and the number of boxes grows exponentially
# with the number of weights.
#
# **The box matters.** Both certified optima have a weight on the edge of $[-3, 3]$ ($w_1 = 3$ for $H = 1$,
# $v_1 = 3$ for $H = 2$): the network would like a steeper or larger unit than the box allows. The certificate is
# global over the box, not over all weights, and a wider box makes the search harder.
#
# **Summary.** jaxglobal can train a network to a proven global optimum, but only a tiny one: a handful of
# weights, a bounded box, and symmetry broken by hand. At that size multistart training already finds the global
# optimum from most starts (77-91% here). The certificate is worth having when the question is about the landscape
# itself, for example whether a better fit exists at all, or how wide the set of near-optimal weights is. Notebook
# 18 uses it that way.
