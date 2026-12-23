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
# # 20. Optimizing models that solve equations: `Implicit` and `BackwardEuler`
#
# Many engineering models do not give their outputs as formulas. They solve equations: a circuit's voltages, a
# friction factor, the next step of an implicit ODE integrator. Two blocks let `minimize` work with such models:
#
# * `jaxglobal.Implicit(F, y_lo, y_hi)`: the solution $y(x)$ of $F(x, y) = 0$ in a box $Y$;
# * `jaxglobal.BackwardEuler(rhs, y0, times, y_lo, y_hi)`: the backward Euler solution of an ODE as a function of its
#   parameters.
#
# Only the inputs $x$ are optimization variables; the solved-for states are not. This notebook uses each block on one
# problem with several local optima:
#
# 1. the maximum power point of a partly shaded solar string;
# 2. the unknown frequency of a periodic heater, estimated from temperature measurements.
#
# Notebook 19 derives the relaxations behind these blocks on a one-variable example. Both blocks are prototypes; their
# guarantees and limits are in `docs/ANALYSIS-implicit.md` and `docs/ANALYSIS-ode.md`. All data here are synthetic.

# %%
import os
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.optimize import minimize as local_minimize

os.environ.setdefault("RUST_LOG", "error")  # hide the local solver's log messages

from jaxglobal import BackwardEuler, Implicit, minimize
from jaxglobal.implicit_ode import grid

INK, MUTED, BLUE, ORANGE, AQUA = "#1a1a19", "#77766f", "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.grid": True, "grid.color": "#e6e5df", "grid.linewidth": 0.6, "figure.dpi": 110})


def solve(*args, **kwargs):
    """``minimize``, with the wall time of the call (compilation included)."""
    t = time.perf_counter()
    r = minimize(*args, **kwargs)
    print(f"{r.status}: fun = {r.fun:.6g}, lower bound = {r.lower_bound:.6g}, x = {np.round(r.x, 5)}, "
          f"nodes = {r.nodes}, {time.perf_counter() - t:.0f} s")
    return r


# %% [markdown]
# ## 1. A partly shaded solar string
#
# Three groups of cells are connected in series, so they carry the same current $I$. Each group has a bypass diode. The
# voltage $V_k$ of group $k$ satisfies the single-diode equation with a bypass diode:
#
# $$ I_k^{ph} - I_0\Big(e^{(V_k + I R_s)/a} - 1\Big) - \frac{V_k + I R_s}{R_{sh}} + I_b\Big(e^{-V_k/a_b} - 1\Big) - I = 0. $$
#
# $V_k$ appears inside two exponentials and in a linear term, so there is no elementary formula for $V_k(I)$. The left
# side decreases strictly in $V_k$, so there is exactly one solution for every $I$. The photocurrent $I_k^{ph}$ is
# proportional to the light on the group: here 100 %, 70 % and 35 %.
#
# We want the current that maximizes the power $P(I) = I \sum_k V_k(I)$. Shading gives $P$ several peaks, and a tracker
# that climbs the nearest one can lose a large part of the available power.

# %%
LIGHT = np.array([1.0, 0.7, 0.35])
I_PH = 8.0 * LIGHT  # photocurrents, A
A, I_0, R_S, R_SH = 0.668, 2.8e-8, 0.05, 60.0  # diode of a cell group: V, A, ohm, ohm
A_B, I_B = 0.05, 1e-5  # bypass diode: V, A


def string_residual(x, V):
    I = x[0]
    Vd = V + I * R_S
    return I_PH - I_0 * (jnp.exp(Vd / A) - 1) - Vd / R_SH + I_B * (jnp.exp(-V / A_B) - 1) - I


voltages = Implicit(string_residual, [-1.0] * 3, [14.0] * 3, newton_iters=60, name="string")


def neg_power(x):
    return -x[0] * jnp.sum(voltages(x))


print("voltages at 5 A:", np.round(voltages(jnp.array([5.0])), 3))
print("dP/dI at 5 A:   ", -jax.grad(neg_power)(jnp.array([5.0])))

# %% [markdown]
# The block is an ordinary JAX function: it can be differentiated, batched and compiled. Its derivatives come from the
# implicit function theorem, not from the Newton iterations. The state box is $[-1, 14]$ V: a bypassed group sits near
# $-0.6$ V, and the open-circuit voltage is about 13 V, so the solution stays inside with some slack.
#
# Passing the block to `minimize` needs nothing special. The only variable is $I$.

# %%
r_pv = solve(neg_power, [0.0], [8.0], time_limit=300)

# %% [markdown]
# A dense scan confirms the result (possible here because there is one variable), and local solves show what is at stake.

# %%
I_scan = np.linspace(0, 8, 4001)
P_scan = -np.asarray(jax.vmap(lambda i: neg_power(jnp.array([i])))(I_scan))
V_scan = np.asarray(jax.vmap(lambda i: voltages(jnp.array([i])))(I_scan))
peaks = [i for i in range(1, len(I_scan) - 1) if P_scan[i - 1] < P_scan[i] > P_scan[i + 1]]
for i in peaks:
    print(f"peak: I = {I_scan[i]:.3f} A, P = {P_scan[i]:.2f} W")
print(f"largest scanned power {P_scan.max():.4f} W, certified upper bound {-r_pv.lower_bound:.4f} W")

vg = jax.jit(jax.value_and_grad(neg_power))
starts = np.linspace(0.25, 7.75, 16)
found = np.array([-local_minimize(lambda x: tuple(np.asarray(v, float) for v in vg(x)), [s], jac=True, bounds=[(0, 8)],
                                  method="L-BFGS-B").fun for s in starts])
print(f"L-BFGS-B from 16 evenly spaced starts: {np.sum(found > -r_pv.fun - 0.01)} reach the global maximum")

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.4))
ax1.plot(I_scan, P_scan, color=INK)
ax1.plot(I_scan[peaks], P_scan[peaks], "o", color=MUTED, label="local maxima")
ax1.plot(r_pv.x, [-r_pv.fun], "*", ms=14, color=ORANGE, label="certified maximum")
ax1.set(xlabel="string current $I$ (A)", ylabel="power $P$ (W)", ylim=(0, None))
ax1.legend(loc="lower center", fontsize=8)
for k, c in enumerate((BLUE, AQUA, ORANGE)):
    ax2.plot(I_scan, V_scan[:, k], color=c, label=f"{LIGHT[k]:.0%} light")
ax2.set(xlabel="string current $I$ (A)", ylabel="group voltage $V_k$ (V)")
ax2.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### A constraint on a solved-for state
#
# At the maximum, the most shaded group is bypassed: its voltage is negative, and it dissipates $-I V_3$ as heat
# in its cells and its bypass diode. Suppose that no group may dissipate more than 2.5 W. The block can be used in the constraints as
# well as in the objective.

# %%
HEAT_MAX = 2.5


def heat(x):
    return -x[0] * voltages(x) - HEAT_MAX  # one constraint per group, <= 0


print("heat at the unconstrained maximum (W):", np.round(heat(jnp.asarray(r_pv.x)) + HEAT_MAX, 2))
r_heat = solve(neg_power, [0.0], [8.0], ineq=heat, time_limit=300)

# %% [markdown]
# The limit rules out the highest peak. The best remaining current is the one at which the shaded group reaches 2.5 W; it still
# gives more power than the peak at 2.6 A.
#
# ### The state box is part of the model
#
# $Y$ does more than help the solver: the block is defined only where the equations have a solution **in $Y$**. If we
# forget that a bypassed group has a negative voltage and use $[0, 14]$ V, every current above about 2.8 A silently
# leaves the problem.

# %%
too_small = Implicit(string_residual, [0.0] * 3, [14.0] * 3, newton_iters=60, name="string_no_bypass")
print("voltages at 5 A:", too_small(jnp.array([5.0])))
r_small = solve(lambda x: -x[0] * jnp.sum(too_small(x)), [0.0], [8.0], time_limit=300)

# %% [markdown]
# The answer is correct for the problem as stated, but it is not the maximum power of the string. Evaluate the block at a
# few points across the input range and look for `nan` before optimizing. Also leave some slack around the expected
# states: if the optimum lies where a state touches the boundary of $Y$, the gap may not close.
#
# ### The alternative: states as variables
#
# The same problem can be written without a block, with $V_1, V_2, V_3$ as extra variables and the circuit equations as
# equality constraints.

# %%
r_sim = solve(lambda z: -z[0] * jnp.sum(z[1:]), [0.0] + [-1.0] * 3, [8.0] + [14.0] * 3,
              eq=lambda z: string_residual(z[:1], z[1:]), time_limit=300)

# %% [markdown]
# Both forms find the same optimum. On a problem this small, the form with extra variables is a good choice and can be the
# faster one. The block pays off when there are many states per input (see the measurements in
# `docs/ANALYSIS-implicit.md`), as in the ODE model below.

# %% [markdown]
# ## 2. The frequency of a periodic heater
#
# A small body is heated by a source whose power varies periodically. It loses heat by radiation, and a sensor follows
# its temperature with a lag. In dimensionless form:
#
# $$ \dot T = 1 + \sin(\omega t) - k\,T^4 - \tfrac12 (T - S), \qquad \dot S = 2\,(T - S), \qquad T(0) = S(0) = 0.5. $$
#
# Only the sensor temperature $S$ is measured, at 12 times. We estimate the frequency $\omega$ and the radiation
# coefficient $k$ by minimizing
#
# $$ \chi^2(\omega, k) = \sum_{i=1}^{12} \left(\frac{S(t_i; \omega, k) - z_i}{\sigma}\right)^2. $$
#
# Fitting a frequency is a classic source of local minima: a wrong frequency can match part of the oscillation.

# %%
OMEGA, K, SIGMA = 3.0, 0.8, 0.03
T_OBS = np.linspace(0, 6, 13)  # the first is the initial time
Y0 = [0.5, 0.5]
LO, HI = [1.0, 0.4], [7.0, 1.6]


def rhs(t, y, theta):
    T, S = y
    return jnp.stack([1 + jnp.sin(theta[0] * t) - theta[1] * T**4 - 0.5 * (T - S), 2.0 * (T - S)])


def accurate(theta, t_eval):
    """The ODE solved to tight tolerances (scipy), to make the data and to check the fits."""
    def f(t, y):
        T, S = y
        return [1 + np.sin(theta[0] * t) - theta[1] * T**4 - 0.5 * (T - S), 2.0 * (T - S)]

    return solve_ivp(f, (0, T_OBS[-1]), Y0, t_eval=t_eval, rtol=1e-9, atol=1e-11).y


z = accurate((OMEGA, K), T_OBS)[1, 1:] + SIGMA * np.random.default_rng(1).standard_normal(12)

# %% [markdown]
# `grid` builds a time grid that passes through the measurement times with steps of at most `hmax`, and returns the rows
# of the trajectory at those times. The whole trajectory is one block, so its cost to compile does not grow with the
# number of steps.

# %%
def trajectory(hmax):
    times, rows = grid(T_OBS, hmax)
    return BackwardEuler(rhs, Y0, times, [0.0, 0.0], [2.5, 2.5], name=f"heater_{hmax:g}"), rows


def chi2_be(hmax):
    ode, rows = trajectory(hmax)
    return lambda theta: jnp.sum((ode(theta)[rows, 1] - z) ** 2) / SIGMA**2


f_be = chi2_be(0.25)
corners = jnp.array([[a, b] for a in (LO[0], HI[0]) for b in (LO[1], HI[1])])
print("chi2 at the corners of the parameter box:", np.round(jax.vmap(f_be)(corners), 1))
r_be = solve(f_be, LO, HI, abs_tol=0.5, time_limit=600)

# %% [markdown]
# `abs_tol=0.5` stops when the certified gap in $\chi^2$ is at most 0.5. A difference that small says little
# statistically: a change of 1 in $\chi^2$ is one standard error of one parameter.
#
# ### The certificate is about the discretized model
#
# The result is a certified optimum, but of the **backward Euler** model with steps of 0.25. Backward Euler has a
# first-order error in the step size, and the certificate says nothing about that error. To see it, compare with a fit
# of the accurately integrated ODE, started from the certified point.

# %%
fit = least_squares(lambda th: (accurate(th, T_OBS)[1, 1:] - z) / SIGMA, r_be.x)
se = np.sqrt(np.diag(np.linalg.inv(fit.jac.T @ fit.jac)))
print(f"accurate ODE, local fit: omega = {fit.x[0]:.4f} +- {se[0]:.4f}, k = {fit.x[1]:.4f} +- {se[1]:.4f}, "
      f"chi2 = {2 * fit.cost:.2f}")
print(f"backward Euler, h = 0.25: omega is off by {abs(r_be.x[0] - fit.x[0]) / se[0]:.1f} standard errors")

# %% [markdown]
# ### Extrapolating from two step sizes
#
# The leading error of backward Euler is proportional to the step, so $2\,y_{h/2} - y_h$ cancels it (Richardson
# extrapolation). In the objective this is two blocks and one line of arithmetic.

# %%
(ode1, rows1), (ode2, rows2) = trajectory(0.25), trajectory(0.125)


def f_extrap(theta):
    S = 2 * ode2(theta)[rows2, 1] - ode1(theta)[rows1, 1]
    return jnp.sum((S - z) ** 2) / SIGMA**2


r_ex = solve(f_extrap, LO, HI, abs_tol=0.5, time_limit=600)

# %%
print(f"{'model':34s} {'omega':>7s} {'k':>7s} {'chi2':>6s}  distance from the accurate fit (standard errors)")
for name, th, c in (("backward Euler, h = 0.25", r_be.x, r_be.fun), ("extrapolated, h = 0.25 and 0.125", r_ex.x, r_ex.fun),
                    ("accurate ODE (local fit)", fit.x, 2 * fit.cost)):
    d = np.abs(th - fit.x) / se
    print(f"{name:34s} {th[0]:7.4f} {th[1]:7.4f} {c:6.2f}  omega {d[0]:.1f}, k {d[1]:.1f}")

# %% [markdown]
# The extrapolated fit is much closer to the accurate one, at the price of more nodes and a longer solve. Its certificate
# is still about a discrete model, the extrapolated one, but that model is now a better stand-in for the ODE. Repeat with a
# smaller step if the difference matters.
#
# ### Local fits

# %%
vg = jax.jit(jax.value_and_grad(f_extrap))
starts = np.random.default_rng(0).uniform(LO, HI, (40, 2))
local = [local_minimize(lambda x: tuple(np.asarray(v, float) for v in vg(x)), s, jac=True, bounds=list(zip(LO, HI)),
                        method="L-BFGS-B") for s in starts]
good = np.array([s.fun < r_ex.fun + 0.5 for s in local])
print(f"{good.sum()} of {len(local)} random starts reach the global minimum")
print("best chi2 among the others:", round(min(s.fun for s, g in zip(local, good) if not g), 1))

w = np.linspace(LO[0], HI[0], 400)
prof = np.asarray(jax.vmap(lambda a: f_extrap(jnp.array([a, r_ex.x[1]])))(w))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.4))
ax1.semilogy(w, prof, color=INK)
ax1.plot(r_ex.x[0], r_ex.fun, "*", ms=14, color=ORANGE, label="certified minimum")
ax1.set(xlabel=r"$\omega$ (with $k$ at its fitted value)", ylabel=r"$\chi^2$")
ax1.legend(fontsize=8)
t = np.linspace(0, 6, 301)
bad = min((s for s, g in zip(local, good) if not g), key=lambda s: s.fun)
ax2.errorbar(T_OBS[1:], z, SIGMA, fmt="o", ms=4, color=INK, label="measured")
ax2.plot(t, accurate(r_ex.x, t)[1], color=ORANGE, label="certified fit")
ax2.plot(t, accurate(bad.x, t)[1], "--", color=BLUE, label=rf"best other local fit, $\omega$ = {bad.x[0]:.2f}")
ax2.set(xlabel="time", ylabel="sensor temperature $S$")
ax2.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Practical advice
#
# * **Create a block once, outside the objective.** Do not build it inside the function being optimized.
# * **Pass everything the equations depend on through $x$.** $F$ may use constants, but not traced values.
# * **Choose $Y$ from the physics.** It must contain the solution you want for every input of interest, with slack, and only
#   that one: if two solutions lie in $Y$, there is no bound and the solve does not close.
# * **Check for `nan`** at a few points first. It means that there is no solution in $Y$ or that Newton did not converge
#   (`y0` and `newton_iters` can help).
# * **Expect a slow first solve.** Most of the time on small problems is compilation, which is cached on disk.
# * **Read an ODE certificate as a statement about the discretized model.** Compare step sizes, or extrapolate.
# * **Not every ODE works yet.** One state box serves all time steps, and wide parameter boxes or strongly varying states can
#   leave the solver without a useful bound (`docs/ANALYSIS-ode.md` has an example).
