# Notebooks

Executed notebooks with prose, math and figures. They are shown here with their
stored outputs; they are not re-run when the site is built. Timings are wall
clock on the machine that ran the notebook, mostly JIT compilation on a first
call.

## How jaxglobal works

| notebook | contents |
|---|---|
| [01 Relaxations](01-relaxations.ipynb) | From a JAX function to bounds: the jaxpr, interval arithmetic, McCormick relaxations and αBB; how relaxations tighten when a box is split; first- vs second-order convergence; a 2-D relaxation surface. |
| [02 Branch and bound](02-branch-and-bound.ipynb) | Spatial branch and bound and its certificate `L ≤ f* ≤ U`; a hand-run pruning picture; convergence of the gap; what the bounding options buy. |
| [03 Test problems](03-test-problems.ipynb) | The 14 unconstrained and 7 constrained test problems: formulas, a contour gallery with local-solver traps, feasible-region plots, and result tables against interval bounds and multistart. |
| [04 Equation-based solvers](04-equation-based-solvers.ipynb) | The same problems in SCIP, Couenne, BARON and LindoGlobal via a `jnp`→Pyomo shim; what has to be reformulated by hand; who solves what and how fast. |
| [05 Throughput](05-throughput.ipynb) | Throughput of the batched `jit(vmap)` bounding kernel vs batch size, compile cost, and where a full solve spends its time. |
| [06 Gaussian processes](06-gaussian-processes.ipynb) | Optimizing over trained Gaussian processes with the kernels from `jaxglobal.kernels` and the standard deviation, EI and PI from `jaxglobal.gp`: GP-mean minimization, acquisition functions, a chance constraint built from a second GP, and a short Bayesian-optimization loop. |
| [14 Noisy expected improvement](14-noisy-expected-improvement.ipynb) | Active learning with noisy measurements: noisy expected improvement (NEI) as a sum of EI terms over noise-free fantasy GPs, built from `jaxglobal.gp` and maximized with a certificate; NEI vs EI with a noisy incumbent in 1-D, a certified 2-D step checked against multistart L-BFGS-B, and an active-learning loop on noisy peaks. |
| [15 Integrated posterior variance](15-integrated-posterior-variance.ipynb) | Active learning for a globally accurate model: the NIPV acquisition (`integrated_posterior_variance`, built from `gp_cov` and `gp_std`) maximized with a certificate in 2-D and 4-D, against random sampling, sampling + L-BFGS-B and multistart L-BFGS-B on time and value found, and along an 8-step loop. |
| [19 Implicit functions](19-implicit-alphabb.ipynb) | αBB relaxations of a function `y(x)` defined by `y + y^3 = x`: interval bounds on `y''` from the implicit function theorem, without Newton iterations in the relaxation, and a small branch-and-bound that finds the global one of two local minima. |
| [20 Implicit models](20-implicit-models.ipynb) | `Implicit` and `BackwardEuler` in use: the maximum power point of a partly shaded solar string, with a constraint on a solved-for state, and the frequency of a periodic heater fitted to sensor data, with the step-size error of a certified fit and its reduction by extrapolation. |

## Applications

| notebook | contents |
|---|---|
| [16 Flowsheet optimization](16-flowsheet-optimization.ipynb) | A reactor–flash–recycle flowsheet built with [difflow](https://github.com/jkitchin/differentiable-flowsheets): local optimization with difflow's exact gradients ends at three different designs; jaxglobal chooses the reactor, its size and the recycle with a certificate of global optimality, and the certified design is re-simulated with difflow. |

## Training neural networks

| notebook | contents |
|---|---|
| [17 Certified training](17-certified-training.ipynb) | A tiny tanh network (4, 7 and 10 weights) trained to a certified global minimum of its training loss, with the weights as the variables: symmetry-breaking constraints, how the cost grows with the number of weights, and multistart L-BFGS-B as the baseline. |
| [18 Training landscape](18-training-landscape.ipynb) | How rough the loss landscape is and how degenerate its minima are: the distribution of multistart minima against the certified optimum, certified ε-sublevel boxes, the proven range of each weight over all weights within ε of the optimal loss, and certified profiles of the loss along each weight. |

## Comparison with Pyomo

Each of these writes the same optimization model in Pyomo and as a plain
Python/JAX function for jaxglobal, solves both, and compares objective,
certified bound, time and status. Pyomo's strengths (integers, mature solvers,
sparse structure, duals, ecosystem) are discussed alongside jaxglobal's.

| notebook | contents |
|---|---|
| [07 Overview](07-pyomo-overview.ipynb) | Overview, the lines-of-code helper, and a summary table built from the saved results of 08 to 13 |
| [08 Basics](08-pyomo-basics.ipynb) | Six-hump camel function, Haverly pooling problem |
| [09 Control flow](09-control-flow.ipynb) | `where`/`clip`/`max`/`interp` (pipe regimes, steam tables) vs Pyomo GDP and `Piecewise` |
| [10 ODE models](10-ode-models.ipynb) | Kinetic parameter estimation: explicit RK4 and `pyomo.dae` vs a Python loop |
| [11 Neural-network surrogates](11-neural-network-surrogates.ipynb) | Optimizing a trained tanh MLP: jaxglobal (with and without `crown`), hand-written Pyomo, OMLT |
| [12 Things Pyomo cannot express](12-things-pyomo-cannot-express.ipynb) | `fori_loop`, library functions, einsum, parametric families, including what failed |
| [13 Many switches](13-many-switches.ipynb) | Motor price lists as one `jnp.where` vs one binary per rating: when many switches favor jaxglobal, and when they do not |

## Re-running

The notebooks are generated from jupytext percent-format scripts in
`notebooks/src/`. From a clone of the repository:

```bash
notebooks/run_nb.sh 03-test-problems   # jupytext --to ipynb, then nbconvert --execute --inplace
notebooks/run_all.sh                   # all of them, 07 last
```

Notebooks 04 and 07 to 13 also need `pyomo`, `pandas` and the external solvers
SCIP, Couenne and BARON (via GAMS); 11 needs `omlt`. All Pyomo comparisons use
a relative gap of 1e-4.
