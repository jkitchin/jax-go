# Global parameter estimation on a fixed backward Euler grid (prototype)

Branch `implicit_alphaBB`. Code: `jaxglobal/implicit_ode.py`; tests: `tests/test_implicit_ode.py`;
benchmark: `benchmarks/ode_ab.py`, results in `benchmarks/results/ode_*.csv` and
`ode_ab_config.json`. Builds on the implicit blocks of docs/ANALYSIS-implicit.md.

## Problem

Given measurements `z_i` at times `tau_i` and parameters `theta in Theta = [theta_lo, theta_hi]`
(`p` entries), solve

    min_theta  Phi(theta) = sum_i ||y_{k_i}(theta) - z_i||^2,

where `y_0` is fixed and `y_1, ..., y_N` (`m` states each) satisfy the backward Euler (BE) map

    G(theta, y_k, y_{k+1}) = y_{k+1} - y_k - h_k f(t_{k+1}, y_{k+1}, theta) = 0,   y_{k+1} in Y,

on the grid `implicit_ode.grid(tau, hmax)` (every `tau_i` is a grid point; `k_i` its index). `Y`
is a box; each `y_{k+1}` is the root of `G` in `Y` (one branch per step). The global optimum is
that of this discrete problem. It is not a bound on the continuous-time least-squares problem:
the BE truncation error is `O(h)` and is not enclosed.

## Formulation and decisions

**One primitive for the trajectory.** `BackwardEuler(rhs, y0, times, y_lo, y_hi)(theta)` binds one
primitive `implicit_ode`. Per-step `Implicit` blocks composed in a loop give correct values and
enclosures, but the reduced Hessian's jaxpr grows with `N` (gasoil: 16,800 interval operations
at 5 steps, above `alphabb.HESSIAN_OPS` = 15,000), so alphaBB was dropped. In the primitive the
steps are a loop inside its rules.

**Outputs and derivatives.** `implicit_ode(theta, order)` returns `Y` (`(N, m)`), `S = dY/dtheta`
(`(N, m, p)`) and `T = d^2 Y/dtheta^2` (`(N, m, p, p)`) up to `order`. Its JVP is one bind of
`order + 1`, whose next output contracted with `dtheta` is the tangent. The Hessian of `Phi`
therefore contains one `implicit_ode` of order 2. (An earlier version returned one order per
bind; the Hessian then held orders 0, 1, 1, 2, and with `safe` the four enclosures alone used
27,390 of 32,015 interval operations, so alphaBB was skipped in safe mode.) With
`G_{y_k} = -I` and `A_k = I - h_k f_y(t_{k+1}, y_{k+1}, theta)`:

    A_k S_{k+1} = S_k + h_k f_theta,
    A_k T_{k+1,ij} = T_{k,ij} + h_k D^2 f[w_i, w_j],   w_i = (e_i, S_{k+1,i}),

with `S_0 = T_0 = 0` and `D^2 f` the second directional derivative of `f` in `(theta, y_{k+1})`.
Third derivatives raise `NotImplementedError`.

**Point rule.** `lax.scan` over steps: projected Newton in `Y` warm-started at `y_k`
(`implicit.newton`; NaN unless `max|G| <= 1e-12`), then dense solves with `A_k`. The point
solver and the enclosures represent the same discrete map. No AD through Newton iterations.

**Interval rule** (`enclose_trajectory`, a `lax.while_loop` over steps). Step `k`:

1. `[y_{k+1}]`: `implicit.enclose_state` on the step block with input box
   `Theta x [y_k] x {t_{k+1}} x {h_k}`: Hansen-Sengupta sweep, then Krawczyk on an inflated box
   clipped to `Y`. `K subset E` with contraction `q < 1` certifies existence, uniqueness in `Y`
   and nonsingular `A_k` for every input in the box.
2. `[S_{k+1}]`, `[T_{k+1}]`: `implicit.enclose_linsolve` (preconditioned interval Gauss-Seidel,
   `q = ||I - R[A]||_inf < 1`) with right-hand sides from the interval interpreter.

A step that is not certified, and every later step, returns `(-inf, inf)` with a per-step status
(`OK`, `STATE_FAILED`, `S_FAILED`, `T_FAILED`). A failure gives no bound; it never marks a node
infeasible. The input box of step `k` treats `[y_k]` as independent of `theta` (wrapping): valid,
but wider than the range.

FBBT needs bounds only for `theta` whose trajectory exists, so it does not need the certificate: it chains the
state boxes of `implicit.enclose_state` (each holds every root in `Y`), and from the first step proved to have no
root in `Y` on, the states are empty and the `theta` box is cut (`enclose_defined_states`; the conditions are in
docs/ANALYSIS-implicit.md). This matters when trajectories leave `Y` for part of `Theta`: on a logistic fit with 2
parameters and 8 steps (`tests/test_implicit_ode.py`), `minimize` closes in 753 nodes instead of running to its time
limit. The gasoil node counts change by at most 6, and methanol still has no bound after 60 s.

**alphaBB.** The interval Hessian of `Phi` is traced through the order-2 enclosure
(`alphabb.make_alphabb`, path `"traced"`). Its size does not depend on `N`: 2,827 interval
operations plain and 7,961 with `safe` for gasoil at `N = 20` and at `N = 76`. With `safe`,
`alphabb.apply` keeps the gradient margin of the implicit blocks (docs/ANALYSIS-implicit.md).

**State domain.** Gasoil `Y = [-0.1, 1.1]^2`. At `theta_1 = 0` the state `y_2 = 0` lies on the
boundary of `[0, 1.1]`; a point box is still certified, but a box with `theta_1 in [0, 0.1]` is not
(the Krawczyk image leaves `Y`; `test_root_on_state_boundary`). Uniqueness in the wider `Y`: the
`y_1` step equation `y + h(theta_0 + theta_2) y^2 = y_k` has its second root at
`y <= -1/(h(theta_0 + theta_2)) <= -0.25` for `h <= 0.1`, `theta <= 20`, outside `Y`. Both the
reduced and the simultaneous model use this `Y`.

## Guarantees

| Quantity | Arithmetic | Status |
|---|---|---|
| `[Y]`, `[S]`, `[T]` with `safe=False` | float64, no outward rounding | valid up to rounding; a test shows a 7e-17 miss at a point |
| same with `safe=True` | every primitive widened by `SAFE_K = 4` ulps | not directed rounding; not a proof |
| node lower bound | relaxations of the discrete `Phi` | conditional on the enclosures above |
| incumbent | Newton point solution | numerical; `cert_ub_be` bounds `Phi(theta*)` from above by a point-box enclosure (`safe=True`) |
| continuous-time optimum | none | not claimed; see "Distance to the continuous-time estimate" |

## Results

Setup: `benchmarks/ode_ab.py`, one process per row, Apple M5 CPU, time limit 600 s, absolute gap
1e-6, relative gap 1e-4 (`ode_ab_config.json`). For jaxglobal, `first` is the first solve in a new
process with `JAXGLOBAL_CACHE=0` (tracing and compiling included) and `warm` is a second solve in the
same process. For Couenne, the time is the solver's own time. The methanol rows and the methanol
`rk4` row were run separately from the gasoil rows, with the same protocol as `--all`.

**Gasoil, `hmax = 0.1` (`N = 20`, `p = 3`).**

| formulation | solver | alphaBB | safe | variables | status | nodes | first (s) | warm (s) |
|---|---|---|---|---|---|---|---|---|
| reduced | jaxglobal | yes | no | 3 | optimal | 487 | 9.45 | 2.85 |
| reduced | jaxglobal | no | no | 3 | optimal | 539,315 | 44.2 | 40.5 |
| reduced | jaxglobal | yes | yes | 3 | optimal | 487 | 43.2 | 4.91 |
| simultaneous | jaxglobal | yes | no | 43 | optimal | 3,045 | 163 | 161 |
| simultaneous | jaxglobal | no | no | 43 | optimal | 3,541 | 139 | 136 |
| simultaneous | Couenne 0.5.8 | | | 43 | optimal | 14 | 0.63 | |
| simultaneous | BARON | | | 43 | not run | | | |

All solved rows agree on `Phi* = 0.0032463827686`: the reduced and simultaneous jaxglobal values
differ by 3e-14, and Couenne reports 0.00324638. The point-box enclosure at the reduced optimum gives
`cert_ub_be - phi_be = 9e-15`. The simultaneous jaxglobal incumbent was repaired from an equality
violation of 6.5e-9. BARON did not run: the GAMS community license refuses this model (43 variables).

What these numbers show:

* alphaBB through the trajectory enclosure is what makes the reduced form work: without it, the
  node count is 1,100 times larger.
* Against jaxglobal's own simultaneous form, the reduced form needs 6.3 times fewer nodes and is
  17 times faster on the first solve.
* Couenne solves the same discrete problem 15 times faster than the reduced form (first solve) and
  4.5 times faster than its warm solve, with 14 nodes. On this problem, the reduced form is not
  competitive with a spatial branch-and-bound solver on the simultaneous model.
* `safe=True` does not change the node count. It adds 34 s to the first solve, mostly compile time
  of the larger interval Hessian (7,961 against 2,827 interval operations), and 2.1 s to the warm solve.

**Grid refinement, gasoil.** Same plan, `hmax` from 0.1 to 0.0125.

| hmax | N | reduced: nodes / first / warm | Couenne simultaneous: nodes / time | `Phi*` |
|---|---|---|---|---|
| 0.1 | 20 | 487 / 9.45 s / 2.85 s | 14 / 0.63 s | 0.0032464 |
| 0.05 | 24 | 483 / 9.71 s / 3.29 s | 10 / 0.80 s | 0.0032009 |
| 0.025 | 38 | 503 / 11.7 s / 5.29 s | 16 / 2.0 s | 0.0031718 |
| 0.0125 | 76 | 667 / 17.9 s / 11.0 s | 834 / 6.0 s | 0.0035729 |

The two solvers agree on `Phi*` at every `hmax`. The reduced node count stays between 483 and 667
while `N` grows from 20 to 76; the warm time grows with `N`, because each node runs the enclosure
over all `N` steps. Couenne's node count grows from 14 to 834 at `N = 76`, where its time advantage
falls to 3 times (first solve) and 1.8 times (warm solve). One problem and four grids do not show
a trend beyond this range.

**Distance to the continuous-time estimate** (`ode_refine.csv`). The continuous-time
least-squares problem was solved locally (`scipy.optimize.least_squares` with a Radau solve,
`rtol = 1e-12`, 20 starts; not certified): gasoil `theta_c = (11.847, 8.345, 1.001)`, SSE 0.0052366.
For each BE estimate, the table gives the SSE of an accurate solve at that `theta`, the largest
difference between the BE and the accurate states at the measurement times, and
`max_i |theta_i - theta_c,i|`.

| hmax | BE `theta*` | continuous SSE at `theta*` | largest state difference | distance to `theta_c` |
|---|---|---|---|---|
| 0.1 | (15.598, 9.310, 0) | 0.0364 | 0.062 | 3.75 |
| 0.05 | (15.583, 9.304, 0) | 0.0362 | 0.062 | 3.74 |
| 0.025 | (15.479, 9.234, 0) | 0.0345 | 0.062 | 3.63 |
| 0.0125 | (13.883, 9.057, 0.172) | 0.0134 | 0.032 | 2.04 |

The certified BE optimum is not a usable estimate of the continuous-time parameters on these grids:
at `hmax = 0.0125` its continuous SSE is still 2.6 times the continuous optimum. The largest state
difference is at `tau = 0.05`. On `[0, 0.25]` the measurements are 0.025 apart, so the step there is
0.025 for every `hmax >= 0.025`; this is why the first three rows are almost equal and the
estimate moves only at `hmax = 0.0125`. The first-order BE error is the limiting factor, not the
global search.

**Extrapolation from two step sizes** (suggested in the review of PR 99). `extrap` fits
`2 y_half - y_full`, where `y_half` uses the same grid with every step halved. This cancels the leading
BE error and needs no new enclosure: the objective contains two `BackwardEuler` blocks. `half` is plain BE on
the halved grid, to separate the effect of the smaller steps.

| form | hmax | `theta*` | continuous SSE | distance to `theta_c` | nodes / first / warm |
|---|---|---|---|---|---|
| BE | 0.1 | (15.598, 9.310, 0) | 0.0364 | 3.75 | 487 / 9.45 s / 2.85 s |
| BE, halved steps | 0.1 | (13.971, 9.127, 0.128) | 0.0140 | 2.12 | 705 / 13.7 s / 6.28 s |
| extrapolated | 0.1 | (12.135, 8.510, 0.834) | 0.00537 | 0.29 | 3,225 / 22.6 s / 11.0 s |
| BE | 0.0125 | (13.883, 9.057, 0.172) | 0.0134 | 2.04 | 667 / 17.9 s / 11.0 s |
| extrapolated | 0.0125 | (11.928, 8.389, 0.956) | 0.00525 | 0.08 | 3,467 / 56.9 s / 43.4 s |

All rows are `optimal`. At `hmax = 0.1` the extrapolated estimate is closer to `theta_c` than BE on the finest
grid, at about 5 times the nodes. The certificate is for the extrapolated discrete problem, not for the ODE, and
`2 y_half - y_full` is not restricted to `Y` (each trajectory is). One problem and two grids; methanol was not run.

**Bounds against samples** (`ode_bound_check.csv`, `ode_ab.py --check`). Every lower bound in `ode_ab.csv` is below
the smallest of at least 20,000 sampled values of its objective, including points around the continuous-time
estimate and around the returned optima (tolerance 1e-8, for the digits that Couenne prints). The RK4 row has no
stored optimum, so only the first of these is used there. This is a regression check, not a certificate.

**Enclosure certification, gasoil `hmax = 0.1`** (`ode_enclosure.csv`). On the uniform subdivision
of `Theta = [0, 20]^3` into `k^3` boxes, the share of boxes certified on all 20 steps is 0 (`k = 1, 2`),
28 % (`k = 4`) and 79 % (`k = 8`). Every failure is in the state enclosure, never in `[S]` or `[T]`,
so the share does not depend on the order. The wrapping ratio `width([y_N]) / sampled range` has a
median of 4.2 (`k = 4`) and 2.3 (`k = 8`), and falls to 1.47 on a box of relative width 0.001 around
the optimum. Wide boxes give no bound, so the search starts by splitting until boxes of about
1/4 of `Theta` per side are reached (tested: the subdivision above and centred boxes; the centred
box of relative width 0.5 fails, 0.2 passes).

**Methanol, `hmax = 0.2` (`N = 16`, `p = 5`).**

| formulation | solver | status | nodes | incumbent | lower bound | time (s) |
|---|---|---|---|---|---|---|
| reduced | jaxglobal (alphaBB) | time limit | 1,147,903 | 0.010136 | 0.0 | 600 |
| simultaneous | Couenne | time limit | 91,714 | 0.010136 | 0.00161 | 601 |

Both find the same incumbent; neither closes the gap. The reduced form gets no bound above the
trivial `Phi >= 0`. The enclosure table gives the reason: 0 of 1, 32 and 243 boxes (`k = 1, 2, 3`)
are certified, and every box fails at the state enclosure of step 1. The point box at the incumbent
also fails (`cert_ub_be = inf`). A probe (`ode_methanol_probe.txt`) varied the state box `Y` on that
point box. With `Y = [a, 1.05]^3` for `a` from -0.05 to 0.13, and with `Y = [-1, 3]^3`, no step is
certified. With `Y = [0.07, 0.7]^3`, 4 of 16 steps are certified. The probable cause, not measured
directly: the first Gauss-Seidel sweep evaluates `F_y` on the whole `Y`, the right-hand side divides by
`(theta_2 + theta_5) y_1 + y_2`, which is small on parts of `Y`, and `[F_y]` is then too wide to contract.
One `Y` for all steps cannot be narrow around every root, because `y_1` falls from 1 to 0.001 along
the trajectory. Continuous-time check: the BE incumbent has continuous SSE 0.0435 against the
continuous optimum 0.0090223 (local, 20 starts).

**RK4 baseline** (the explicit RK4 models of `kinetics.PROBLEMS`, a different discretization).
Couenne solves gasoil RK4 (`hmax = 0.1`, 203 variables) to optimality, 0.00523316, in 25,562 nodes and
154 s. jaxglobal returns no row for either problem: in the plan run, the gasoil and methanol `rk4`
processes did not end within the 2,400 s subprocess limit, and `rk4_noab` ended with an error and
no message. A separate run with `time_limit = 60` and `verbose=True` (`ode_rk4_compile.txt`) shows
the cause: `minimize` returns after 440 s with "time_limit reached while compiling the 'bound'
kernel; no bound computed" and 0 nodes, with and without alphaBB, and the process does not exit
afterwards. XLA reports "Very slow compile" for methanol. This behavior is in the existing solver
on the unrolled RK4 model, not in the code of this note.

## Limitations

* **Discretization error.** The certified optimum is that of the BE problem. On gasoil, the BE
  estimate at `hmax = 0.0125` is still 2.04 away from the continuous-time estimate. Extrapolation
  reduces this to 0.08 (above). Higher-order implicit schemes, or an enclosure of the truncation error, are not implemented.
* **One state box for all steps.** `Y` must contain the root of every step and be narrow enough
  for the first sweep to contract. Methanol fails for this reason. Per-step state boxes, or test
  boxes built around the Newton root of each step, would be needed.
* **Wide parameter boxes.** On gasoil, no tested box of 1/2 of `Theta` per side or wider is certified;
  at 1/4 per side, 28 % are.
* **Wrapping.** `[y_k]` enters step `k` as a box independent of `theta`; the median enclosure width
  is 2.3 to 4.2 times the sampled range on the gasoil subdivision boxes (largest 8.6).
* **Speed against Couenne.** On gasoil, Couenne on the simultaneous model is 3 to 15 times faster
  than the reduced form on the first solve. The reduced form has a smaller node count only at
  `N = 76`.
* **Compile cost.** The first solve includes about 6.6 s of tracing and compiling (`hmax = 0.1`),
  and about 38 s with `safe=True`.
* **Derivatives.** Orders above 2 raise `NotImplementedError`.
* **Scope.** Two problems, both small (`p = 3` and 5, `m = 2` and 3). BARON was not run (license).

## Files

- `jaxglobal/implicit_ode.py` (new): `BackwardEuler`, `grid`, `enclose_trajectory`, primitive
  `implicit_ode` and its rules.
- `jaxglobal/implicit.py`: `newton(..., y_start=None)`; `IMPLICIT_PRIMITIVES` is a set that
  `implicit_ode.py` extends.
- `jaxglobal/__init__.py`: exports `BackwardEuler`.
- `tests/test_implicit_ode.py` (new); `tests/slow_tests.txt`.
- `benchmarks/ode_ab.py` (new); `benchmarks/results/ode_ab.csv`, `ode_ab_config.json`,
  `ode_enclosure.csv`, `ode_refine.csv`, `ode_rk4_compile.txt`, `ode_methanol_probe.txt` (new).
