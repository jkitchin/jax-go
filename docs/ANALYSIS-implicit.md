# Reduced-space relaxations of implicit functions (prototype)

`jaxglobal/implicit.py` adds implicit functions `y(x)`, defined by `F(x, y) = 0` on a state box `Y`,
to the jaxpr relaxation interpreter. The global optimizer then branches on `x` only. This note gives
the formulation, the implementation choices, what is and is not guaranteed, and measurements.
Tests: `tests/test_implicit.py`. Benchmark: `benchmarks/implicit_ab.py`.

## Problem

    min_{x in X} phi(x) = f(x, y(x))   s.t.  g(x, y(x)) <= 0,   F(x, y(x)) = 0,

with `X` a box in R^n, `y` in R^m, `F: R^{n+m} -> R^m` and `f`, `g`, `F` of class C^2 on a neighbourhood
of `X x Y`. The block defines `y(x)` as the root of `F(x, .)` in the user's box `Y`. A node bound is
used only when, for every `x` in the node box, a root in `Y` exists, it is unique in `Y`, and `F_y` is
nonsingular there. Otherwise the node gets no bound (`-inf`) and is branched; it is never pruned for
that reason.

## Representation

`Implicit(F, y_lo, y_hi)` is the parameter of two JAX primitives (the pattern of `gp.py`):

| primitive | point value | derivative | interval rule |
|---|---|---|---|
| `implicit_solve(x)` | projected Newton from `y0`; NaN unless `max|F| <= tol` (or `|F|` is at its rounding level) and `y` in `Y` | `dy = linsolve(F_y, -F_x dx)`, `F_x`, `F_y` from `jax.jacfwd(F)` at `(x, y)` | `enclose_state` |
| `implicit_linsolve(A, B)` | `jnp.linalg.solve` | `linsolve(A, dB - dA X)`; transpose `linsolve(A^T, ct)` | `enclose_linsolve` |

The residual is kept as a traceable function (`Implicit.F` and its jaxprs) apart from the solver, so
the Newton iterations never appear in a derivative or a relaxation: they are inside the primitive's
implementation. Both derivatives are written with the primitives, so derivatives of every order
exist, and AD generates the sensitivity systems:

    F_y S = -F_x,
    F_y y_ij = -(F_{x_i x_j} + F_{x_i y} s_j + F_{x_j y} s_i + F_yy[s_i, s_j]),
    phi_ij = f_{x_i x_j} + f_{x_i y} s_j + f_{x_j y} s_i + s_i^T f_yy s_j + f_y^T y_ij.

`relax.eval_jaxpr_mc` evaluates the jaxpr of `jacfwd(jacfwd(phi))` with intervals: the partial
derivatives of `F` and `f` on `X x [Y]` by the existing rules, `[Y]`, `[S]` and `[y_ij]` by the two new
rules. `alphabb.make_alphabb` therefore gets an interval Hessian of the reduced function without
changes, and its scaled-Gershgorin `alpha` gives the convex underestimator

    phi^cv(x) = phi(x) + sum_i alpha_i (x_i - x_i^L)(x_i - x_i^U).

Registration: `RULES` (interval and McCormick rules), `SMOOTH_IF` (alphaBB's `is_smooth`: the block is
smooth when `F` is), and an `Implicit.__repr__` that is a digest of `F`'s jaxpr, its constants, `Y` and
the options. `kcache` fingerprints a problem by the text of its jaxprs, and FBBT merges common
subexpressions by parameter `repr`, so two different blocks must never print alike.

## State enclosure

`R ~ F_y(x_c, y_n)^{-1}` with `y_n` the Newton root at the box center (any nonsingular `R` is valid),
`T(x, y) = y - R F(x, y)`. For a root `y*` in `Y_k`, `x` in `X`, `y_c` in `Y_k` and a box `P` containing
`Y_k`, the integral mean value form gives `0 = R F(x, y_c) + M (y* - y_c)` with
`M in [M] = R [F_y](X, P)` and `R F(x, y_c) in [b] = R [F](X, y_c)`. Each of `krawczyk_iters` (8) steps:

1. Hansen-Sengupta sweep (preconditioned Gauss-Seidel) on `Y_k`:
   `y_i in y_c,i - ([b]_i + sum_{j != i} [M]_ij (G_j - y_c,j)) / [M]_ii` where `0 \notin [M]_ii`, giving
   `G`. It keeps every root of `Y_k` and shrinks wide boxes.
2. Krawczyk operator on `E`, which is `G` inflated by 10 % (epsilon-inflation) and clipped to `P`:
   `K = y_c - [b] + (I - [M]) (E - y_c)` contains `T(x, E)` for every `x` in `X`.
3. `Y_{k+1} = G \cap K`.

Certificate (`ok`): at some step `K` is in `E` and `q = ||I - [M]||_inf < 1`. Then `T(x, .)` maps `E` into
itself with Lipschitz constant `q` for every `x` in `X`, so `E` holds exactly one root, `F_y` is
nonsingular on `X x E`, and, because every root in `Y` is in `G` and `G` is in `E`, it is the only root in `Y`.
Uncertified, the rule returns `(-inf, inf)`, and an empty intersection is treated as "unresolved",
not as "infeasible".

Two choices came from failures of the first version, which used Krawczyk alone:

* Krawczyk alone never shrank the state box on the cubic test (`y + y^3 = x`, `Y = [-1, 1]`): the term
  `(I - [M])(Y - y_c)` is as wide as `Y`. No node was certified, `minimize` reported `lower_bound = -inf`
  after 1.28 M nodes (180 s). This was valid but useless. The Gauss-Seidel sweep fixes it.
* Without inflation, Krawczyk on the already tight `G` failed on 12 % (plain) to 38 % (`safe`) of point
  boxes: the padded `K` cannot fit in a box that is the root up to rounding. With the inflated data box
  `P` and test box `E`, all 2001 point boxes on `[-1, 1]` are certified in both modes.

## Sensitivity enclosure

`enclose_linsolve([A], [B])`: `R = mid([A])^{-1}`, `C = I - R [A]`, `q = ||C||_inf`. If `q < 1`, every `A` in
`[A]` is nonsingular, and every `S = A^{-1} B` satisfies `S = R B + C S`, so column-wise
`||S_j||_inf <= ||(R [B])_j||_inf / (1 - q)`, and `S` stays in `(R [B] + C S_k) \cap S_k` (4 steps). With
`q >= 1` the rule returns `(-inf, inf)`. The preconditioner is recomputed from `[A] = [F_y](X, [Y])`
instead of reusing the state preconditioner: the primitive does not know which block produced `A`,
and an `m x m` inverse is cheap at the sizes tested. The interval matrix products are written as
broadcast products and sums, because the interpreter's `dot_general` rule takes only 1-D inner
products of two variable operands.

## Integration with branch-and-bound

No change to `bnb.py`. Each part of `minimize` sees the primitive through `RULES`:

* interval bound of `f`: `[Y]` composed with the interval rules;
* McCormick relaxation: the enclosure as constant relaxations (`cv = y^L`, `cc = y^U`); convex
  relaxations of `y(x)` itself (Stuber, Scott and Barton 2015) are not implemented;
* alphaBB (`alphabb=True`): the reduced interval Hessian above; point values and gradients use the
  Newton root and implicit differentiation;
* univariate grid hulls (`univariate=True`, `n = 1`): the curvature bound per grid cell comes from the
  same rules, and the cells are narrow enough to be certified;
* FBBT: forward sweep through the rule; there is no backward rule, so FBBT does not tighten `x`
  from bounds on `y`.
  FBBT needs bounds only at points where the function is defined, so it also uses uncertified boxes: the
  state box that `enclose_state` returns holds every root in `Y` even without a certificate, and an interval
  Newton step that does not meet it proves that `Y` has no root (Stuber's thesis, MIT 2013, Theorem 3.3.7), which
  cuts the box. Both are used only if no value of the block reaches a comparison or a `jnp.where`
  (`fbbt.implicit_used`), where the function can be defined although the block is not. The relaxations and alphaBB still get
  `(-inf, inf)` without a certificate, because slopes and curvature need `y(x)` on the whole box;
* upper bounds: point evaluations at an approximate root (NaN where the solve fails), verified after
  the search like any other function (`Result.verified` re-evaluates `f` with the point solver).

Compile cost: the enclosure and the Newton solve are `lax.while_loop`s. As unrolled Python loops, the
safe interval Hessian of the coupled case had 18,429 operations, above `alphabb.HESSIAN_OPS`
(15,000), and alphaBB was silently skipped (`SKIP_UNAFFORDABLE`); as loops, 5,411 operations.

## Guarantees

Exact arithmetic: every rule returns an enclosure or `(-inf, inf)`. Point evaluation does not enter
any enclosure (the Newton root only selects `R` and `y_c`).

Floating point, `safe=False` (the default): plain float64 interval arithmetic, as for explicit
functions. The enclosures are not outward-rounded. Point boxes come out with zero width, and some
of them miss the Newton root by one ulp. Node bounds can be too high by the Newton
residual (`tol = 1e-10` on `|F|`, typically 1e-16) through `f(x, y_n)` in alphaBB and the cuts.

Floating point, `safe=True`: the interpreter widens `[F]`, `[F_y]` and all partial derivatives as
for explicit functions; the products with `R`, the Gauss-Seidel quotients, the Krawczyk sums, the
norm `q` and the linear-system iteration are padded by `SAFE_K` ulps of their magnitude sums.
alphaBB's value at a point is the interval value through the block on the point box (Krawczyk on a
point box), so it does not depend on the Newton accuracy, and the cut constant is lowered by
`sum_j delta_j max(x_j - lo_j, hi_j - x_j)`, where `delta` is the distance from the float Jacobian to the
ends of its interval enclosure on the point box. These guarantees hold under the same assumptions as
`safe` elsewhere (docs/ROADMAP.md, Phase 6). XLA's elementary functions must be accurate to a few
ulps, and the padding is a margin, not directed rounding. Two further assumptions are specific to
the block. First, the reverse-mode gradient a bounder uses differs from the forward-mode one in the
margin by at most `SAFE_K` ulps. Second, `jnp.linalg.inv` and `solve` may be inaccurate, which is
allowed: only `R` comes from them, and any `R` is valid.

Not certified in either mode: the incumbent. Its value is `f` at a Newton root with residual at most
`tol`, or at most `RESIDUAL_ULPS` = 64 ulps of `|F_x| |x| + |F_y| |y|` where that is larger (states of
large magnitude, where the rounding of `F` alone exceeds a fixed `tol`). `implicit.point_enclosure(fn, x)` gives the enclosure of `fn(x)` at a point, but `minimize`
does not use it.

## Results

**Enclosures** (`tests/test_implicit.py`; sampled containment checks are regression tests, not
certificates). For `y^2 = x`, `Y = [0.5, 2.5]`: the box `[1, 4]` is not certified (the centered test
fails there, as expected). On each of 8 boxes covering `[1, 4]`, the enclosures of `y`, `y'` and `y''`
contain the exact ranges, with and without `safe`. The width of `[y'']` on `[1, 1 + h]` is 0.127, 0.068,
0.036 and 0.018 for `h` = 0.4, 0.2, 0.1 and 0.05 (first order in `h`). On `[1, 1.375]`: `[y'] = [0.414, 0.503]`
(exact `[0.426, 0.5]`), `[y''] = [-0.255, -0.135]` (exact `[-0.25, -0.155]`). The alphaBB `alpha` is finite, at least the exact
requirement `max(-y''/2) = 1 / (8 a^{3/2})`, and `cv` is below `y` and convex on a 101-point grid of each
box. For the coupled system on `X = [0.1, 0.3]^2`, `Y = [0, 0.5]^2`, the state, the `2 x 2` sensitivities,
the `2 x 2 x 2` second-order sensitivities and the reduced Hessians of the objective and of the
constraint `y_1 y_2 - 0.04` contain all values on a `9 x 9` grid. The failure cases all return no bound
or raise: a singular `F_y` at the root, two roots in `Y`, no root in `Y`, a `log` residual unbounded on
`Y`, a `while_loop` in `F` (`NotImplementedError`), a nonsmooth residual (no alphaBB), and a one-step
point solve (NaN value, enclosure unaffected).

**Node bounds.** `make_bounder` lower bounds on 40 random boxes per case, for each combination of
`univariate`, `alphabb` and `safe` (cubic and coupled cases), never exceeded the minimum of 4000 samples per
box (`tests/test_implicit.py::test_node_bounds_below_samples` runs a smaller version). The bound is
finite on all 40 coupled boxes and on 32 of 40 cubic boxes (40 of 40 with `univariate`, whose curvature
bounds are taken on narrow grid cells); the other cubic boxes are too wide to certify.

When `n = m`, `y(x)` has the shape of `x`. The dependency masks of `univariate` first took such a block for
an elementwise operation, and node bounds could then exceed the function (PR 99 review: `minimize` certified
a wrong optimum). The masks now list the elementwise primitives; the tests `test_as_many_states_as_*` cover
strongly coupled cases. The coupled row below was measured again after this fix (1 node before, 29 after,
same optimum).

**Reduced against simultaneous** (`benchmarks/results/implicit_ab.csv`, `implicit_ab_cold.csv`;
`minimize` defaults, one process per row, Apple M5 CPU). `time` is the first solve in a new
process with both caches off (`JAXGLOBAL_CACHE=0`); `warm` is a second solve in the same process.

| case | n | m | reduced: nodes / time / warm | simultaneous: vars / nodes / time / warm |
|---|---|---|---|---|
| cubic (notebook 19) | 1 | 1 | 1 / 3.9 s / 0.08 s | 2 / 11 / 1.5 s / 0.03 s |
| sqrt | 1 | 1 | 1 / 3.7 s / 0.08 s | 2 / 1 / 2.0 s / 0.01 s |
| coupled (+ reduced constraint) | 2 | 2 | 29 / 6.8 s / 0.25 s | 4 / 7 / 2.2 s / 0.02 s |
| chain3 | 2 | 3 | 79 / 5.0 s / 0.15 s | 5 / 39 / 3.3 s / 0.27 s |
| chain6 | 2 | 6 | 159 / 5.8 s / 0.19 s | 8 / 141 / 4.3 s / 0.71 s |
| chain10 | 2 | 10 | 185 / 6.9 s / 0.30 s | 12 / 267 / 5.9 s / 2.75 s |

All rows are `optimal`, `verified`, and agree on the optimum within 2e-13 (sqrt also matches the
explicit form `y = sqrt(x)`; cubic matches an independent reference, `x = y + y^3` minimized over
`y`). The chain is `F_i = y_i + 0.05 (y_{i-1}^2 + y_{i+1}^2) - (x_1 cos(i pi/(m+1)) + x_2 sin(i pi/(m+1)))`,
`f = mean((y^2 - 0.5)^2) + 0.1 x_1 x_2`, `X = [-1, 1]^2`, `Y = [-2, 2]^m`.

What these numbers show, and no more: on these six small problems, both formulations reach the same
certified optimum. The reduced form traces and compiles 1.2 to 3.2 times longer, because each kernel
contains the enclosure. On the chains it solves faster once compiled (1.8 to 9 times), and the gap
grows with `m`. Warm time per node is 1.2 to 1.9 ms for the reduced form at every `m`, and 6.9, 5.0 and
10.3 ms for the simultaneous form at `m = 3, 6, 10` (including the root's work, so a rough measure). Node counts go both ways: more nodes for the reduced form at `m = 3`,
fewer at `m = 10`. These are not evidence of an advantage in general; the cases are small and of one
structure (`F_y` close to `I`).

## Limitations

* One root branch per block, chosen by `Y`. If `Y` contains two roots (or a fold), no node is
  certified (tested: `y^2 = x` with `Y = [-2, 2]`). Covering several branches is not implemented.
* Boxes whose roots reach or nearly reach the boundary of `Y` are not certified, because `E` is
  clipped to `Y`. For `y^2 = x` with `Y = [1, 2]`, the boxes `[1, 1.1]` and `[1 + 1e-9, 1.1]` fail and
  `[1.05, 1.1]` passes. With `Y = [0.9, 2]`, all three pass. FBBT cuts such boxes when their objective is
  above the incumbent, but the gap does not close if the optimum itself is at such a boundary: give `Y` slack
  around the branch and state the limit on `y` as a constraint.
* `F` must not close over traced values, and `x` must be a 1-D array (`n` is fixed per block).
* Dense `m x m` interval linear algebra in every rule; the Hessian jaxpr evaluates the enclosure once
  per `implicit_solve` equation and one verified solve per `implicit_linsolve` equation (3 in the
  cases tested).
* No backward FBBT rule, no McCormick relaxation of `y(x)` beyond its bounds, and no outward rounding
  in `safe=False`.

## Research questions

* Tightness and cost of the interval Hessian of `phi` against the size of `Y`, compared with the
  simultaneous formulation's branching on `y`. The chain cases are a first data point, not an answer.
* Convex relaxations of `y(x)` through the fixed-point iteration (Stuber et al.), which would give
  `cv`/`cc` that depend on `x` instead of constants.
* The adjoint form `nabla^2 phi = Z^T nabla^2 L Z` for large `m`, instead of `m` second-order
  sensitivity solves.
* A backward FBBT rule: `x` such that `F(x, [Y]) = 0` has a solution.
* Several blocks in one function, and blocks whose `Y` depends on `x`.
