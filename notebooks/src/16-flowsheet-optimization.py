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
# # 16. A certified optimum for a reactor–flash–recycle flowsheet built with difflow
#
# [difflow](https://github.com/jkitchin/differentiable-flowsheets) is a JAX library of differentiable unit
# operations: reactors, flashes, columns, heat exchangers, and flowsheets with recycle. Every flowsheet is a JAX
# function, so `jax.grad` gives exact sensitivities, and difflow's examples optimize designs with gradient-based
# local methods. A local method returns *a* stationary point. On a flowsheet with a design decision, such as which
# reactor to build, there can be several, and nothing in a local result says whether a better design exists.
#
# This notebook takes a modest flowsheet, solves it the difflow way (multistart L-BFGS with exact gradients through
# difflow's units and recycle solve), and then solves it with jaxglobal, which returns a design together with a
# **proof** that no better design exists within the bounds.
#
# The flowsheet:
#
# ```
#            fresh A                     ┌──────── vapor recycle (mostly A) ◄────────┐
#   F0 ──────────────►(+)──► reactor ──► flash drum (370 K, 1 atm)                   │
#                                │                 ├──── vapor ───────────────────────┘
#                     CSTR or PFR, τ               └──── liquid product (B, C, some A)
# ```
#
# * Series reactions A → B → C, first order, isothermal at 380 K. B is the main product; C is a lower-value
#   by-product.
# * The reactor is a CSTR or a PFR. The choice matters: for series reactions a PFR is more selective to B
#   than a CSTR of the same residence time, but its capital cost is higher.
# * A flash drum at 370 K separates the reactor effluent; the vapor, rich in unreacted A, is recycled.
# * The objective is a profit rate: product sales minus annualized reactor capital (with economies of scale,
#   $V^{0.6}$) minus the cost of recycling vapor.
#
# Thermodynamics (Antoine vapor pressures, Raoult K-values), kinetics, the CSTR, the PFR and the flash all come from
# difflow. The question is which reactor, how large, and what recycle.
#
# **What it took.** jaxglobal cannot be handed difflow's simulator as is: difflow converges its flash and its
# recycle loop with Newton and fixed-point iterations (`lax.while_loop`), whose trip count depends on the data,
# and jaxglobal relaxes only loops of fixed length. The model given to jaxglobal is therefore the same flowsheet
# written as equations (section 4): closed-form reactor balances, the recycle tear streams as variables with balance
# equalities, and the flash's phase condition as constraints. Section 5 checks it against difflow's units, and
# section 7 re-simulates the certified design with difflow. The last section lists what did not work.

# %%
import time
import warnings

import numpy as np

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import optimistix as optx
from scipy.optimize import minimize as local_minimize

from jaxglobal import minimize  # importing jaxglobal enables float64, before any JAX computation
from jaxglobal.relax import relax

from difflow import IdealThermo, SpeciesData, make_stream
from difflow.units.cstr import CSTR, CSTRParams
from difflow.units.flash import Flash, FlashParams
from difflow.units.pfr import PFR, PFRParams

warnings.filterwarnings("ignore")  # difflow's Antoine-range and density notices

INK, MUTED, BLUE, ORANGE, AQUA, YELLOW = "#1a1a19", "#77766f", "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.grid": True, "grid.color": "#e6e5df", "grid.linewidth": 0.6, "figure.dpi": 110})

# %% [markdown]
# ## 1. Species, thermodynamics and kinetics (difflow)
#
# Three pseudo-components with normal boiling points of 300, 390 and 440 K. Their Antoine coefficients,
# $\log_{10}(P^{sat}/\mathrm{Pa}) = A - B/(T + C)$, are built from the boiling point with a typical slope, and
# difflow's `IdealThermo` turns them into Raoult's-law K-values $K_i = P_i^{sat}(T)/P$. At the flash temperature
# A is volatile (K ≈ 9), B and C are not, so the flash vapor is an A-rich recycle.
#
# The reactions are $A \xrightarrow{k_1} B \xrightarrow{k_2} C$ with Arrhenius rate constants; $E_2 > E_1$, so
# B is over-reacted to C at long residence times.

# %%
P = 101325.0  # Pa: reactor and flash pressure


def antoine(Tb, A=10.2, C=-40.0):
    """Antoine coefficients (log10 Pa, K) with normal boiling point Tb."""
    return (A, (A - np.log10(P)) * (Tb + C), C)


species = ["A", "B", "C"]
Tb = {"A": 300.0, "B": 390.0, "C": 440.0}
data = {s: SpeciesData(s, MW=100.0, Cp_coeffs=(150.0, 0.0, 0.0, 0.0), Hvap_coeffs=(35000.0, 0.38, 550.0),
                       antoine_coeffs=antoine(Tb[s])) for s in species}
thermo = IdealThermo(data)

R = 8.314
A_rxn, E_rxn = np.array([3e4, 2e7]), np.array([50e3, 80e3])  # 1/s, J/mol for A -> B and B -> C
stoich = jnp.array([[-1.0, 0.0], [1.0, -1.0], [0.0, 1.0]])  # rows A, B, C; columns the two reactions
rate_params = {"A": jnp.array(A_rxn), "E": jnp.array(E_rxn)}


def rate_fn(C, T, p):
    k = p["A"] * jnp.exp(-p["E"] / (R * T))
    return jnp.array([k[0] * C["A"], k[1] * C["B"]])


T_R, T_F = 380.0, 370.0  # K: reactor and flash temperatures
F0, rho = 10.0, 1e4  # mol/s of fresh A; liquid molar density, mol/m3
k1, k2 = A_rxn * np.exp(-E_rxn / (R * T_R))
K = np.asarray(thermo.K_values_array(T_F, P))
print(f"k1 = {k1:.3e} 1/s, k2 = {k2:.3e} 1/s at {T_R:.0f} K")
print("K-values at the flash:", dict(zip(species, np.round(K, 3))))

# %% [markdown]
# **Economics** (a profit rate in arbitrary money units per second): B sells for 10 and C for 6 per mol;
# reactor capital is annualized as $c\,V^{0.6}$ with $c$ = 3 for a CSTR and 8 for a PFR (a jacketed tubular
# reactor costs more per m³ here); recycling vapor costs 0.5 per mol (condensing and pumping it back). The
# $V^{0.6}$ rule (economies of scale) makes the cost concave, one of the reasons the design problem is nonconvex.
# A small offset, $(V + 0.01)^{0.6} - 0.01^{0.6}$, keeps its slope finite at $V = 0$ so gradient-based methods
# are not stopped by an infinite derivative.

# %%
ECON = dict(pB=10.0, pC=6.0, capC=3.0, capP=8.0, cvap=0.5)


def cap(V, v0=0.01):
    """Annualized capital factor: V**0.6 with a finite slope at V = 0."""
    return (V + v0) ** 0.6 - v0**0.6


# %% [markdown]
# ## 2. The flowsheet as a difflow simulation
#
# To let a gradient-based optimizer choose the reactor, the usual trick is a *superstructure*: put both reactors in
# parallel and optimize the fraction $\varphi$ of the feed sent to the CSTR, with residence times $\tau_C$ and
# $\tau_P$. A design with $\varphi = 1$ is a CSTR plant and $\varphi = 0$ a PFR plant.
#
# `simulate(d)` builds the flowsheet from difflow's `CSTR` (isothermal, constant molar density), `PFR` (RK4
# integration of the design equation) and `Flash` (Rachford–Rice, solved by Newton), and converges the recycle by
# fixed-point iteration with optimistix, the way difflow's recycle examples do. Reverse-mode `jax.grad` flows through
# the whole thing.

# %%
flash = Flash(FlashParams(species_order=species), thermo)


def stream(F, T):
    return make_stream(dict(zip(species, F)), T=T, P=P)


def flows(s):
    return jnp.stack([s["F_" + n] for n in species])


def reactors(Fin, phi, tau_C, tau_P):
    """Reactor effluent of the parallel CSTR/PFR pair for inlet flows Fin, and the two volumes."""
    Ft = jnp.sum(Fin)
    V_C, V_P = tau_C * phi * Ft / rho, tau_P * (1 - phi) * Ft / rho
    cstr = CSTR(CSTRParams(V=V_C, rate_fn=rate_fn, stoich=stoich, rate_params=rate_params,
                           species_order=species, molar_density=rho), thermo=thermo, mode="isothermal")
    pfr = PFR(PFRParams(V=V_P, rate_fn=rate_fn, stoich=stoich, rate_params=rate_params, species_order=species))
    out_C, _ = cstr(stream(phi * Fin, T_R), T_spec=T_R)
    out_P, _ = pfr(stream((1 - phi) * Fin, T_R), volumetric_flow=(1 - phi) * Ft / rho, T_spec=T_R)
    return flows(out_C) + flows(out_P), V_C, V_P


def simulate(d):
    """difflow simulation of design d = [phi, tau_C, tau_P]: converged streams and the profit rate."""
    phi = jnp.clip(d[0], 1e-6, 1 - 1e-6)  # keep both branches' flows nonzero
    tau_C, tau_P = d[1], d[2]

    def loop(Fin, _):  # reactor inlet -> reactors -> flash -> fresh feed + vapor recycle
        Fr, _, _ = reactors(Fin, phi, tau_C, tau_P)
        _, vap, _ = flash(stream(Fr, T_R), T=T_F, P=P)
        return jnp.array([F0, 0.0, 0.0]) + flows(vap)

    sol = optx.fixed_point(loop, optx.FixedPointIteration(rtol=1e-10, atol=1e-10), jnp.array([1.2 * F0, 1.0, 0.1]),
                           max_steps=500, throw=False, adjoint=optx.RecursiveCheckpointAdjoint())
    Fin = sol.value
    Fr, V_C, V_P = reactors(Fin, phi, tau_C, tau_P)
    liq, vap, info = flash(stream(Fr, T_R), T=T_F, P=P)
    Fl, Fv = flows(liq), flows(vap)
    profit = (ECON["pB"] * Fl[1] + ECON["pC"] * Fl[2] - ECON["capC"] * cap(V_C) - ECON["capP"] * cap(V_P)
              - ECON["cvap"] * jnp.sum(Fv))
    return dict(Fin=Fin, Fr=Fr, Fl=Fl, Fv=Fv, V_C=V_C, V_P=V_P, beta=info["V_frac"], profit=profit)


sim = jax.jit(simulate)
base = sim(jnp.array([0.5, 500.0, 500.0]))
print("half/half split, tau = 500 s:  profit = %.3f" % base["profit"])
for k in ("Fin", "Fl", "Fv"):
    print(f"  {k:3s} = {np.round(np.asarray(base[k]), 4)} mol/s")

# %% [markdown]
# ## 3. Local optimization with difflow's exact gradients
#
# The design variables are $\varphi \in [0, 1]$ and $\tau_C, \tau_P \in [10, 3000]$ s. L-BFGS-B with
# `jax.grad(simulate)` from 20 random starting designs:

# %%
neg_profit_df = jax.jit(lambda d: -simulate(d)["profit"])
grad_df = jax.jit(jax.grad(lambda d: -simulate(d)["profit"]))
d_lo, d_hi = np.array([0.0, 10.0, 10.0]), np.array([1.0, 3000.0, 3000.0])

rng = np.random.default_rng(1)
local = []
t0 = time.perf_counter()
for _ in range(20):
    d0 = d_lo + (d_hi - d_lo) * rng.random(3)
    r = local_minimize(lambda d: float(neg_profit_df(jnp.array(d))), d0, jac=lambda d: np.asarray(grad_df(jnp.array(d))),
                       bounds=list(zip(d_lo, d_hi)), method="L-BFGS-B")
    local.append((d0, r.x, -r.fun))
t_local = time.perf_counter() - t0
print(f"20 local solves in {t_local:.1f} s (compilation included)\n")
print("  start (phi, tau_C, tau_P)        end (phi, tau_C, tau_P)          profit")
for d0, d, p in sorted(local, key=lambda t: -t[2]):
    print(f"  {np.array2string(d0, precision=2, suppress_small=True):30s}  "
          f"{np.array2string(d, precision=2, suppress_small=True):30s}  {p:8.3f}")

# %%
profits = np.array([p for _, _, p in local])
best_local = max(profits)
outcomes = {}
for _, d, p in local:
    key = ("CSTR" if d[0] > 0.5 else "PFR", round(p, 2))
    outcomes.setdefault(key, []).append(d)
print("where the 20 runs ended:")
for (kind, p), ds in sorted(outcomes.items(), key=lambda t: -t[0][1]):
    tau = np.mean([d[1] if kind == "CSTR" else d[2] for d in ds])
    beta = float(sim(jnp.array(ds[0]))["beta"])
    print(f"  {len(ds):2d} runs: all-{kind} plant, tau = {tau:6.1f} s, flash vapor fraction {beta:.3f}, profit {p:.2f}")

# %% [markdown]
# The runs end at three different designs:
#
# * most go to the **all-CSTR plant** (φ = 1). The concave capital cost is why: once one reactor is small,
#   shrinking it to zero saves capital faster than it loses product, so both ends of the split are local optima;
# * a few go to an **all-PFR plant with a long residence time and no recycle**. So little A is left in the effluent
#   that it is below its bubble point at 370 K: the flash drum makes no vapor, the recycle is empty, and the
#   design is a local optimum of a different regime;
# * the rest reach an **all-PFR plant with recycle**, the best of the three.
#
# Each run
# reports a stationary point, so the runs alone do not say whether 86.52 is the best design. 20 more starts could
# find a better one, or none could exist; a local method cannot tell which.

# %% [markdown]
# ## 4. The same flowsheet as equations for jaxglobal
#
# jaxglobal needs a function it can trace to a fixed list of JAX primitives. difflow's `simulate` is not one:
# its Rachford–Rice solve and its recycle loop are `lax.while_loop`s that stop when converged.

# %%
try:
    relax(lambda d: -simulate(d)["profit"])(jnp.array([0.5, 500.0, 500.0]), jnp.array(d_lo), jnp.array(d_hi))
except NotImplementedError as e:
    print("NotImplementedError:", str(e).splitlines()[0])

# %% [markdown]
# The equation form replaces each iteration by the equations it solves.
#
# **Reactors.** For first-order series reactions at constant density, the outlet of a reactor with residence time
# $\tau$ is linear in its inlet $(a, b, c)$:
#
# $$
# \text{CSTR:}\quad A = \frac{a}{1 + k_1\tau},\qquad
# B = \frac{k_1\tau\,a}{(1 + k_1\tau)(1 + k_2\tau)} + \frac{b}{1 + k_2\tau},
# $$
# $$
# \text{PFR:}\quad A = a\,e^{-k_1\tau},\qquad
# B = \frac{k_1}{k_2 - k_1}\left(e^{-k_1\tau} - e^{-k_2\tau}\right)a + e^{-k_2\tau}\,b,
# $$
#
# and $C = a + b + c - A - B$ (one mole of product per mole reacted). These are the same balances difflow's `CSTR`
# solves by Newton and its `PFR` integrates by RK4.
#
# **Reactor choice.** jaxglobal handles integer variables, so the choice is a binary $y$ (1: CSTR, 0: PFR) instead
# of a continuous split: outlet $= y\cdot$CSTR $+ (1 - y)\cdot$PFR, and capital $(8 - 5y)\,\mathrm{cap}(V)$ with
# $V = \tau F_{in}/\rho$. (The continuous split of section 3 is discussed in the last section.)
#
# **Flash.** With $q = \beta/(1 - \beta)$ for the vapor fraction $\beta$, species $i$ leaves in the vapor with
# fraction $s_i = K_i q/(1 + K_i q)$, and the Rachford–Rice equation, $\sum_i z_i(K_i - 1)/(1 + \beta(K_i - 1)) = 0$,
# is the same as $g(q) = \sum_i (K_i - 1)\,F^{liq}_i = 0$ (the liquid mole fractions sum to the vapor ones). That
# equation alone would leave out a flash that makes no vapor, which section 3 showed is a real regime: a feed below its
# bubble point ($\sum_i K_i z_i < 1$, i.e. $g(0) < 0$) stays all liquid, $q = 0$. Since $g$ decreases in $q$, both
# cases are covered by
#
# $$ g(q) \le 0, \qquad q\, g(q) = 0, \qquad q \ge 0, $$
#
# which is how difflow's flash decides too (its bubble- and dew-point checks).
#
# **Recycle.** The reactor inlet $(a, b, c)$ is a *tear stream*: three variables with the balance equalities
# $a = F_0 + F^{vap}_A$, $b = F^{vap}_B$, $c = F^{vap}_C$. difflow's fixed-point loop and these equalities have the
# same solutions.
#
# Variables: $x = (y, \tau, q, a, b, c)$; one integer, five continuous; four equality constraints and one
# inequality.

# %%
def plant(x):
    """Streams of design x = [y, tau, q, a, b, c] (y = 1: CSTR, y = 0: PFR); the tear (a, b, c) is a variable."""
    y, tau, q, Fin = x[0], x[1], x[2], x[3:6]
    kv = jnp.array([k1, k2])
    cd = 1.0 / (1.0 + kv * tau)  # CSTR: A and B passing through unreacted
    pe = jnp.exp(-kv * tau)  # PFR
    m = y * cd + (1 - y) * pe
    m10 = y * k1 * tau * cd[0] * cd[1] + (1 - y) * k1 / (k2 - k1) * (pe[0] - pe[1])  # B made from A
    FA = m[0] * Fin[0]
    FB = m10 * Fin[0] + m[1] * Fin[1]
    Ft = jnp.sum(Fin)
    Fr = jnp.stack([FA, FB, Ft - FA - FB])  # reactor effluent
    s = K * q / (1.0 + K * q)  # vapor split fractions
    Fv = s * Fr
    return dict(Fin=Fin, Fr=Fr, Fv=Fv, Fl=Fr - Fv, V=tau * Ft / rho)


def rachford_rice(x):
    """g(q) = sum_i (K_i - 1) F_liq_i, scaled by F0: zero for a two-phase flash, <= 0 always."""
    return jnp.sum((K - 1.0) * plant(x)["Fl"])[None] / F0


def constraints(x):
    """Equalities, zero at a converged flowsheet: tear-stream balances, and q * g(q) (two phases, or no vapor)."""
    p = plant(x)
    tear = (p["Fin"] - jnp.array([F0, 0.0, 0.0]) - p["Fv"]) / F0
    return jnp.concatenate([tear, x[2] * rachford_rice(x)])


def neg_profit(x):
    p = plant(x)
    Fl, y = p["Fl"], x[0]
    capital = (ECON["capP"] + (ECON["capC"] - ECON["capP"]) * y) * cap(p["V"])
    return -(ECON["pB"] * Fl[1] + ECON["pC"] * Fl[2] - capital - ECON["cvap"] * jnp.sum(p["Fv"]))


#         y    tau     q     a    b     c
lo = np.array([0.0, 10.0, 0.0, F0, 0.0, 0.0])
hi = np.array([1.0, 3000.0, 19.0, 40.0, 30.0, 30.0])

# %% [markdown]
# The bounds: $\tau$ as in section 3; $q \le 19$ is a vapor fraction of at most 0.95; the tear flows are bounded by
# generous multiples of the feed (no design in section 3 recycles more than about 4 mol/s).
#
# ## 5. Check: the equations reproduce difflow
#
# For each reactor, take difflow's converged recycle at $\tau$ = 600 s, put its tear stream and vapor fraction into
# the equations, and compare. The constraints should be zero, and the streams should match difflow's.

# %%
for y, name in ((1.0, "CSTR"), (0.0, "PFR")):
    sd = sim(jnp.array([y, 600.0, 600.0]))
    beta = float(sd["beta"])
    x = jnp.concatenate([jnp.array([y, 600.0, beta / (1 - beta)]), sd["Fin"]])
    pe = plant(x)
    print(f"{name}: max |constraint| = {np.max(np.abs(constraints(x))):.1e}, "
          f"max |liquid flow difference| = {np.max(np.abs(pe['Fl'] - sd['Fl'])):.1e} mol/s, "
          f"profit {-float(neg_profit(x)):.6f} (equations) vs {float(sd['profit']):.6f} (difflow)")

# %% [markdown]
# The two agree to about 1e-6 mol/s and 1e-5 in profit. The differences come from difflow's side: its recycle is
# converged to a tolerance, its PFR is integrated numerically while the equations use the exact solution, and
# `simulate` keeps a feed fraction of 1e-6 in the unused reactor. Unit by unit (same inlet, no recycle) the CSTR and
# the flash agree to rounding error.
#
# ## 6. Certified global optimum with jaxglobal

# %%
t0 = time.perf_counter()
res = minimize(neg_profit, lo, hi, eq=constraints, ineq=rachford_rice, integer=[0], rel_tol=1e-4, abs_tol=1e-4,
               time_limit=900)
t_global = time.perf_counter() - t0
print(res)
print(f"\nstatus {res.status}; verified in float64: {res.verified}; max constraint violation {res.max_violation:.1e}")
print(f"best design:  profit {-res.fun:.4f}   proven: no design in the box has profit above {-res.lower_bound:.4f}")
y_opt, tau_opt = res.x[0], res.x[1]
print(f"reactor: {'CSTR' if y_opt > 0.5 else 'PFR'},  tau = {tau_opt:.1f} s,  V = {float(plant(jnp.array(res.x))['V']):.3f} m3")

# %% [markdown]
# jaxglobal returns the PFR plant with recycle, profit 86.52, and a lower bound on $-$profit within the requested
# gap of it: every design in the box (CSTR or PFR, any residence time, a two-phase or an all-liquid flash, any
# recycle that satisfies the balances) has profit at most $-$`lower_bound`. That is the statement no number of
# local runs can make. The returned point satisfies the equalities to `feas_tol` (1e-6), so its profit can sit a
# little above that of the exactly converged plant (next section). The time includes compiling the bounding
# kernels; a second solve of the same model reuses them.
#
# ## 7. Check: re-simulate the certified design with difflow

# %%
d_opt = jnp.array([y_opt, tau_opt, tau_opt])
s_opt = sim(d_opt)
p_eq = plant(jnp.array(res.x))
print(f"profit: difflow {float(s_opt['profit']):.4f}, equations {-res.fun:.4f}")
print(f"recycle (tear) a, b, c: difflow {np.round(np.asarray(s_opt['Fin']), 4)}, equations {np.round(res.x[3:], 4)}")
liq, vap, _ = flash(stream(s_opt["Fr"], T_R), T=T_F, P=P)
r_flash = flash.eo_residuals([stream(s_opt["Fr"], T_R)], [liq, vap], T=T_F, P=P)
print(f"difflow Flash.eo_residuals at the design: max |r| = {np.max(np.abs(np.asarray(r_flash))):.1e}")

# %% [markdown]
# ## 8. The profit landscape
#
# With the flash at a fixed temperature and pressure, the flash and the recycle have no degrees of freedom left: a
# reactor type and a residence time fix the whole plant. The two curves below are difflow simulations of the
# all-CSTR and all-PFR plants over $\tau$, with the three designs where the local runs ended. Past
# $\tau \approx 770$ s the PFR's effluent is below its bubble point: the flash makes no vapor, the recycle stops,
# and the curve has a kink and a second hump. This one-dimensional picture is available only because this
# flowsheet is small; jaxglobal's certificate does not depend on it.

# %%
taus = np.geomspace(30.0, 3000.0, 60)
sim_v = jax.jit(jax.vmap(simulate))
curve = {}
for y, name in ((1.0, "CSTR"), (0.0, "PFR")):
    d = jnp.stack([jnp.full_like(taus, y), taus, taus], axis=1)
    curve[name] = np.asarray(sim_v(d)["profit"])

fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.plot(taus, curve["CSTR"], color=BLUE, lw=2, label="all-CSTR plant (difflow)")
ax.plot(taus, curve["PFR"], color=ORANGE, lw=2, label="all-PFR plant (difflow)")
for (kind, p), ds in outcomes.items():
    tau = np.mean([d[1] if kind == "CSTR" else d[2] for d in ds])
    ax.plot(tau, p, "s", color=BLUE if kind == "CSTR" else ORANGE, ms=8, mec=INK)
    ax.annotate(f"{len(ds)} of 20 local runs", (tau, p), textcoords="offset points", xytext=(8, -14), fontsize=8,
                color=INK)
ax.plot(tau_opt, -res.fun, "*", color=ORANGE, ms=16, mec=INK, label="jaxglobal: certified global optimum")
ax.axhline(-res.lower_bound, color=MUTED, ls="--", lw=1)
ax.text(32, -res.lower_bound + 0.15, "proven upper bound on profit", color=MUTED, fontsize=8)
ax.set_xscale("log")
ax.set_ylim(78, 88.5)
ax.set_xlabel("residence time τ (s)")
ax.set_ylabel("profit rate")
ax.legend(frameon=False, fontsize=8, loc="lower center")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 9. The two designs

# %%
rows = []
for (kind, p), ds in sorted(outcomes.items(), key=lambda t: t[0][1]):
    s = sim(jnp.array(ds[0]))
    regime = "no recycle" if float(jnp.sum(s["Fv"])) < 1e-6 else "recycle"
    rows.append((f"local: {kind}, {regime}", s))
rows.append(("certified: PFR, recycle", s_opt))
print(f"{'':28s}{'tau (s)':>8s}{'V (m3)':>8s}{'recycle':>9s}{'B out':>8s}{'C out':>8s}{'A lost':>8s}{'profit':>9s}")
for name, s in rows:
    V = float(s["V_C"] + s["V_P"])
    tau = V * rho / float(jnp.sum(s["Fin"]))
    print(f"{name:28s}{tau:8.1f}{V:8.3f}{float(jnp.sum(s['Fv'])):9.3f}{float(s['Fl'][1]):8.3f}{float(s['Fl'][2]):8.3f}"
          f"{float(s['Fl'][0]):8.3f}{float(s['profit']):9.3f}")

# %% [markdown]
# The certified plant uses the more selective reactor, a PFR, at a short residence time and recycles the unreacted
# A: it makes the most B and the least C, which pays for the PFR's higher capital cost. The no-recycle PFR plant
# converts nearly all A in one long pass and over-reacts B to C; the CSTR plant is less selective and needs a
# larger reactor and recycle. Both are genuine local optima: no small change of their design improves them.
#
# ## 10. What it took, and what did not work
#
# * **difflow's simulator is not traceable by jaxglobal.** Its flash (Rachford–Rice by Newton), its CSTR (Newton)
#   and the recycle (fixed-point iteration) are `lax.while_loop`s, which jaxglobal refuses (section 4). The
#   equation form was written by hand from the units' balances; difflow's `eo_residuals` methods (the
#   residuals of its equation-oriented solver) are the right raw material for that, but see the next point.
# * **difflow's `CSTR.eo_residuals` with the volume as a variable** contains `V * stoich @ rates`. Python
#   evaluates it as `(V * stoich) @ rates`, a product of two variable arrays (`dot_general`), which jaxglobal relaxes
#   only for 1-D inner products. Folding $V$ into `rate_fn` avoids it; adding the rule to jaxglobal (as a sum of
#   elementwise products) would remove the need.
# * **The flash's all-liquid regime.** A first version had only the Rachford–Rice equality, which excludes a flash
#   that makes no vapor; its certificate would have covered only two-phase designs. difflow's simulation (section
#   8) showed the regime, and the complementarity form of section 4 covers it, at about twice the solve time.
# * **Full-space formulation.** Making every stream of difflow's equation-oriented form a variable (12 variables,
#   9 bilinear equalities) gave no feasible point in 300 s. Eliminating the reactors in closed form and keeping only
#   the tear stream and the flash as unknowns made the problem small.
# * **Size of the relaxation.** jaxglobal compiles a bounding kernel from the relaxation of every primitive in the
#   model, and a division costs about 270 relaxation operations. A first version that also eliminated the recycle
#   (by forward substitution, $a = F_0/(1 - s_A m_A)$ and so on) and kept the flash temperature as a variable
#   produced a 10 MB kernel whose XLA compilation needed more than 15 GB. Fixing the flash temperature and keeping
#   the tear stream as variables brought it to about 5 MB (a minute or two of compilation, about 4.5 GB of memory
#   at peak).
# * **The continuous split.** The superstructure of section 3 (continuous $\varphi$, separate $\tau_C$, $\tau_P$) is
#   harder for jaxglobal than the binary choice: it finds the PFR design within seconds, but in 15 minutes its lower
#   bound only reached about $-142$, against $-86.52$ (in a run with the two-phase flash only). The products $\varphi\cdot(\cdot)$ and the
#   residence time of the reactor that receives no feed leave the relaxation loose. Treating the choice as a binary
#   variable, as process synthesis usually does, is solved and certified in the time above.
