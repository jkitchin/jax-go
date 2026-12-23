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
# # 19. αBB relaxations of an implicit function
#
# ## Problem
#
# $$ \min_{x \in [-1, 1]} f(x) = y(x) + q(x), \qquad q(x) = 2(x^2 - 0.5)^2, \qquad y + y^3 - x = 0. $$
#
# $F_y = 1 + 3y^2 > 0$, so $y(x)$ is unique, smooth and increasing, with
#
# $$ y' = \frac{1}{1 + 3y^2}, \qquad y'' = -\frac{6y}{(1 + 3y^2)^3}. $$
#
# The double well $q$ gives $f$ two local minima; the increasing $y$ makes the left one global.

# %% [markdown]
# ## αBB relaxations
#
# On $X = [l, u]$, with $\alpha, \beta \ge 0$:
#
# $$ y^{\mathrm{cv}} = y + \alpha_y(x - l)(x - u), \qquad y^{\mathrm{cc}} = y - \beta_y(x - l)(x - u). $$
#
# $y^{\mathrm{cv}}$ is convex if $\alpha_y \ge -\tfrac12 \min_X y''$; $y^{\mathrm{cc}}$ is concave if $\beta_y \ge \tfrac12 \max_X y''$.
# The same holds for $q$ with $\alpha_q, \beta_q$.
#
# **Bounds on $y''$ over $X$.** Differentiating $F(x, y(x)) = 0$ twice gives $y''$ as an explicit function of $(x, y)$:
#
# $$ y' = -\frac{F_x}{F_y}, \qquad y'' = h(x, y) = -\frac{F_{xx} + 2F_{xy}\,y' + F_{yy}\,y'^2}{F_y}. $$
#
# The partial derivatives of $F$ come from `jax.grad` and `jax.hessian`. jaxglobal's interval interpreter (`jaxglobal.relax.interval`)
# evaluates $h$ on $X \times Y$, where $Y = [y(l), y(u)]$ encloses $y(X)$ because $y$ is increasing ($F_x = -1$, $F_y > 0$).
# The interval interpreter runs on the jaxpr of $h$, which contains no Newton iterations.
#
# **Bounds on $q''$ over $X$:** the interval of `jax.grad(jax.grad(q))` on $X$.
#
# The coefficients add: $f^{\mathrm{cv}} = f + (\alpha_y + \alpha_q)(x - l)(x - u)$ and
# $f^{\mathrm{cc}} = f - (\beta_y + \beta_q)(x - l)(x - u)$.

# %% [markdown]
# ## Implementation with JAX
#
# $y(x)$ is computed by Newton's method. Its derivative uses the implicit function theorem, $y' = -F_x / F_y$, with $F_x$ and $F_y$
# from `jax.grad` of $F$; `jax.grad` does not differentiate through the Newton iterations. All derivatives of $y$ and $f$ below
# come from `jax.grad`.

# %%
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from jaxglobal.relax import interval

jax.config.update("jax_enable_x64", True)

LO, HI = -1.0, 1.0


def F(x, y):
    return y + y**3 - x


@jax.custom_jvp
def y_fn(x):
    newton = lambda _, y: y - F(x, y) / jax.grad(F, 1)(x, y)
    return jax.lax.fori_loop(0, 40, newton, x)


@y_fn.defjvp
def y_jvp(primals, tangents):
    (x,), (dx,) = primals, tangents
    y = y_fn(x)
    Fx, Fy = jax.grad(F, (0, 1))(x, y)
    return y, -Fx / Fy * dx


def q_fn(x):
    return 2 * (x**2 - 0.5) ** 2


def f_fn(x):
    return y_fn(x) + q_fn(x)


def h_fn(z):
    """y'' as an explicit function of z = (x, y), from the partial derivatives of F."""
    Fx, Fy = jax.grad(F, (0, 1))(z[0], z[1])
    H = jax.hessian(lambda v: F(v[0], v[1]))(z)
    yp = -Fx / Fy
    return -(H[0, 0] + 2 * H[0, 1] * yp + H[1, 1] * yp**2) / Fy


y_ref = jax.jit(jnp.vectorize(y_fn))
f_ref = jax.jit(jnp.vectorize(f_fn))
df_ref = jax.jit(jnp.vectorize(jax.grad(f_fn)))
d2y = jax.jit(jnp.vectorize(jax.grad(jax.grad(y_fn))))
h_box = jax.jit(interval(h_fn))  # (lo, hi) of y'' on X x Y
d2q_box = jax.jit(interval(jax.grad(jax.grad(q_fn))))  # (lo, hi) of q'' on X

# %% [markdown]
# Checks on 2001 points: residual of $F$, $y''$ from `jax.grad` against $h(x, y(x))$, and the intervals of $y''$ and $q''$ on
# $[-1, 1]$ against the sampled ranges (and the analytic bound $|y''| \le 125/(36\sqrt{15})$).

# %%
x = np.linspace(LO, HI, 2001)
yx = y_ref(x)
print(f"max |F(x, y(x))|             = {np.max(np.abs(F(x, yx))):.1e}")
print(f"max |y''_grad - h(x, y(x))|  = {np.max(np.abs(d2y(x) - jax.vmap(h_fn)(jnp.stack([x, yx], 1)))):.1e}")
lo, hi = h_box(jnp.array([LO, yx[0]]), jnp.array([HI, yx[-1]]))
print(f"y'' on [-1, 1]:  interval [{lo:.4f}, {hi:.4f}],  sampled [{d2y(x).min():.4f}, {d2y(x).max():.4f}],"
      f"  analytic +-{125 / (36 * np.sqrt(15)):.4f}")
d2q = jax.vmap(jax.grad(jax.grad(q_fn)))(x)
lo, hi = d2q_box(LO, HI)
print(f"q'' on [-1, 1]:  interval [{lo:.4f}, {hi:.4f}],  sampled [{d2q.min():.4f}, {d2q.max():.4f}]")

# %%
f = f_ref(x)

# Local minima: sign changes of f' from - to +
s = np.sign(df_ref(x))
x_loc = [brentq(lambda t: float(df_ref(t)), x[i], x[i + 1], xtol=1e-14) for i in np.where((s[:-1] < 0) & (s[1:] > 0))[0]]
for xm in sorted(x_loc, key=lambda t: float(f_ref(t))):
    print(f"local minimum: x = {xm:13.10f}, f = {float(f_ref(xm)):.10f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.2))
ax1.plot(x, yx)
ax1.set_xlabel("$x$")
ax1.set_ylabel("$y(x)$")
ax2.plot(x, f)
ax2.plot(x_loc, f_ref(np.array(x_loc)), "o", color="C0")
ax2.set_xlabel("$x$")
ax2.set_ylabel("$f(x)$")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Branch and bound
#
# Each iteration:
#
# 1. Box lower bound: $L_B = \min_B f^{\mathrm{cv}}$. $f^{\mathrm{cv}}$ is convex, so its minimizer $\hat x_B$ is the root of
#    $f^{\mathrm{cv}\prime} = f' + \alpha(2x - l - u)$, or an endpoint.
# 2. Upper bound: a local NLP solve of $\min_{x \in [-1, 1]} f$ from each $\hat x_B$ (L-BFGS-B, gradient from `jax.grad`).
#    $U$ is the best local minimum found so far.
# 3. Prune boxes with $L_B > U$ (plus a $10^{-12}$ rounding margin). Global lower bound: $L = \min_B L_B$ over the remaining
#    boxes. Stop when $U - L \le 10^{-9}$.
# 4. Bisect the remaining boxes.
#
# $L_B$, $Y$ and the interval bounds use float64 without outward rounding.

# %%
from functools import lru_cache

from scipy.optimize import minimize


@lru_cache
def coeffs(l, u):
    """alpha = alpha_y + alpha_q and beta = beta_y + beta_q on [l, u], from interval bounds of y'' and q''."""
    yl, yu = float(y_ref(l)), float(y_ref(u))
    hy_lo, hy_hi = h_box(jnp.array([l, yl]), jnp.array([u, yu]))
    hq_lo, hq_hi = d2q_box(l, u)
    a = max(0.0, -0.5 * float(hy_lo)) + max(0.0, -0.5 * float(hq_lo))
    b = max(0.0, 0.5 * float(hy_hi)) + max(0.0, 0.5 * float(hq_hi))
    return a, b


def relax_f(x, l, u):
    a, b = coeffs(l, u)
    w = (x - l) * (x - u)
    return f_ref(x) + a * w, f_ref(x) - b * w


def box_lb(l, u):
    """Minimizer and minimum of the convex f^cv on [l, u]."""
    a, _ = coeffs(l, u)
    dcv = lambda t: float(df_ref(t)) + a * (2 * t - l - u)
    if dcv(l) >= 0:
        xh = l
    elif dcv(u) <= 0:
        xh = u
    else:
        xh = brentq(dcv, l, u, xtol=1e-14)
    return xh, float(relax_f(xh, l, u)[0])


def local_nlp(x0):
    """Local minimum of f on [LO, HI] from x0."""
    r = minimize(lambda t: float(f_ref(t[0])), [x0], jac=lambda t: [float(df_ref(t[0]))], method="L-BFGS-B",
                 bounds=[(LO, HI)], options=dict(ftol=1e-15, gtol=1e-12))
    return float(r.x[0]), float(r.fun)


def bnb(n_iter, tol=1e-9, margin=1e-12):
    """Stop when U - L <= tol. margin: float64 rounding allowance in the pruning test."""
    boxes, U, xU, n_nlp, hist = [(LO, HI)], np.inf, None, 0, []
    for k in range(n_iter):
        res = [box_lb(l, u) for l, u in boxes]
        for xh, _ in res:
            xl, fl = local_nlp(xh)
            n_nlp += 1
            if fl < U:
                xU, U = xl, fl
        keep = [b for b, (_, lb) in zip(boxes, res) if lb <= U + margin]
        L = min(lb for _, lb in res if lb <= U + margin)
        hist.append(dict(boxes=keep, n_pruned=len(boxes) - len(keep), L=L, U=U, xU=xU, n_nlp=n_nlp))
        if U - L <= tol:
            break
        boxes = [h for l, u in keep for h in ((l, (l + u) / 2), ((l + u) / 2, u))]
    return hist


hist = bnb(40)
print(" k  boxes  pruned  NLP solves           L           U     U - L      x_U")
for k, h in enumerate(hist):
    print(f"{k:2d}  {len(h['boxes']):5d}  {h['n_pruned']:6d}  {h['n_nlp']:10d}  {h['L']:10.6f}  {h['U']:10.6f}"
          f"  {h['U'] - h['L']:.1e}  {h['xU']:.6f}")

# %%
nrow = (len(hist) + 1) // 2
fig, axes = plt.subplots(nrow, 2, figsize=(10, 3 * nrow), squeeze=False)
for ax in axes.flat[len(hist):]:
    ax.set_visible(False)
for k, (ax, h) in enumerate(zip(axes.flat, hist)):
    for l, u in h["boxes"]:
        xb = np.linspace(l, u, 200)
        cv, cc = relax_f(xb, l, u)
        ax.plot(xb, cv, "C0", label="$f^{cv}$" if (l, u) == h["boxes"][0] else None)
        ax.plot(xb, cc, "C1", label="$f^{cc}$" if (l, u) == h["boxes"][0] else None)
        ax.axvspan(l, u, color="0.93", lw=0)
    ax.plot(x, f, "k", label="$f$")
    ax.axhline(h["L"], color="C0", ls="--", lw=1, label="$L$")
    ax.axhline(h["U"], color="k", ls="--", lw=1, label="$U$")
    ax.plot(h["xU"], h["U"], "o", color="k", ms=5, label="$x_U$")
    ax.set_title(f"iteration {k}: L = {h['L']:.4f}, U = {h['U']:.4f}", fontsize=10)
axes.flat[0].legend(loc="upper left", fontsize=8)
for ax in axes.flat:
    ax.set_xlabel("$x$")
plt.tight_layout()
plt.show()

# %% [markdown]
# Shaded: boxes kept after pruning. Unshaded regions are pruned.

# %%
k = np.arange(len(hist))
L = np.array([h["L"] for h in hist])
U = np.array([h["U"] for h in hist])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.2))
ax1.plot(k, U, "k-o", ms=3, label="$U$")
ax1.plot(k, L, "C0-o", ms=3, label="$L$")
ax1.set_xlabel("iteration")
ax1.set_ylabel("bound")
ax1.legend()
ax2.semilogy(k, np.maximum(U - L, 1e-17), "k-o", ms=3)
ax2.set_xlabel("iteration")
ax2.set_ylabel("$U - L$")
plt.tight_layout()
plt.show()
