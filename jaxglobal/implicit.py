"""Implicit functions ``y(x)`` defined by ``F(x, y) = 0`` as primitives of the relaxation interpreter.

An ``Implicit`` block holds a residual ``F: (n,) x (m,) -> (m,)`` and a state box
``Y = [y_lo, y_hi]``. ``block(x)`` is the root of ``F(x, .)`` in ``Y``; the block
is assumed to define one solution branch there (a unique root in ``Y`` for every
``x`` of interest). Two primitives carry it through every JAX transformation and
every jaxglobal interpreter:

``implicit_solve(x)``
    point value: projected Newton from ``y0`` (NaN unless ``|F| <= tol`` and the
    root is in ``Y``); derivative: the implicit function theorem,
    ``dy = linsolve(F_y, -F_x dx)`` with ``F_x``, ``F_y`` from ``jax.jacfwd`` of
    ``F`` at ``(x, y)`` (no derivative through the Newton iterations);
    interval rule: ``enclose_state`` below.

``implicit_linsolve(A, B)``
    ``A^{-1} B``; derivative ``linsolve(A, dB - dA X)``, transpose
    ``linsolve(A^T, ct)``; interval rule: ``enclose_linsolve`` below.

Because both derivatives are written with the primitives themselves, ``jacfwd``
of a function of ``block(x)`` is the first-order sensitivity system
``F_y S = -F_x`` and ``jacfwd(jacfwd(.))`` the second-order one,

    F_y y_ij = -(F_{x_i x_j} + F_{x_i y} s_j + F_{x_j y} s_i + F_yy[s_i, s_j]),
    phi_ij   = f_{x_i x_j} + f_{x_i y} s_j + f_{x_j y} s_i + s_i^T f_yy s_j + f_y^T y_ij,

as produced by AD. The interval interpreter (``relax.eval_jaxpr_mc``) bounds
the partial derivatives of ``F`` and ``f`` on ``X x [Y]`` and calls the two
rules for ``[Y]``, ``[S]`` and ``[y_ij]``, so ``alphabb.make_alphabb`` gets an
interval Hessian of the reduced function ``phi(x) = f(x, y(x))`` without any
change.

**State enclosure** (``enclose_state``). Let ``R ~ F_y(x_c, y_n)^{-1}`` (``y_n``
the Newton root at the box center ``x_c``; any nonsingular ``R`` is valid),
``T(x, y) = y - R F(x, y)``, ``y_c`` in ``Y_k``, and ``P`` a box containing
``Y_k`` and ``y_c``. For a root ``y*`` in ``Y_k`` and any ``x`` in ``X``, the
integral mean value form gives ``0 = R F(x, y_c) + M (y* - y_c)`` with
``M`` in ``[M] = R [F_y](X, P)``, ``R F(x, y_c)`` in ``[b] = R [F](X, y_c)``. Each
step ``k`` (``krawczyk_iters`` of them) applies two operators that keep every root:

1. a Hansen-Sengupta (preconditioned Gauss-Seidel) sweep,
   ``y_i in y_c,i - ([b]_i + sum_{j != i} [M]_ij (G_j - y_c,j)) / [M]_ii`` where
   ``0 \\notin [M]_ii``, giving ``G`` in ``Y_k``; it shrinks wide boxes;
2. the Krawczyk operator on ``E``, ``G`` inflated by 10 % (Rump's epsilon-inflation;
   ``E`` in ``P``, ``P`` = ``Y_k`` inflated, both clipped to ``Y``):
   ``K = y_c - [b] + (I - [M]) (E - y_c)`` contains ``T(x, E)``.

``Y_{k+1} = G \\cap K``. If ``K \\subseteq E`` and ``q = ||I - [M]||_inf < 1`` at
some step, then for every ``x`` in ``X``, ``T(x, .)`` is a contraction of ``E``
into itself: a unique root exists in ``E``, ``F_y`` is nonsingular on
``X x E``, and, since every root in ``Y`` is in ``G`` (contained in ``E``), it is
the only root in ``Y``. Only then is the enclosure returned (``ok``);
otherwise the rule returns ``(-inf, inf)``: no bound, never a proof of
infeasibility.

**Linear enclosure** (``enclose_linsolve``). For ``A`` in ``[A]``, ``B`` in
``[B]``, ``R = mid([A])^{-1}``, ``C = I - R [A]`` with ``q = ||C||_inf < 1``:
every ``S = A^{-1} B`` satisfies ``S = R B + C S``, hence per column
``||S_j||_inf <= ||(R [B])_j||_inf / (1 - q)``, and ``S`` stays in
``(R [B] + C S_k) \\cap S_k``. ``q >= 1`` returns ``(-inf, inf)``.

McCormick mode (``relax.relax``) uses the enclosures as constant relaxations
(``cv = lo``, ``cc = hi``); convex relaxations of ``y(x)`` itself (Stuber et
al. 2015) are not implemented.

**Floating point.** Interval evaluation of ``F`` and its derivatives goes
through the interpreter (outward-widened with ``Ctx.safe``); the products with
``R`` and the Krawczyk/linear-system sums here are padded by ``SAFE_K`` ulps of
their magnitude sums with ``safe``. Without ``safe`` they are plain float64:
mathematically valid enclosures evaluated without outward rounding. With
``safe`` the guarantees are those of ``safe`` elsewhere (docs/ROADMAP.md):
operation rounding is covered under the assumption that XLA's elementary
functions are accurate to a few ulps; it is not directed rounding.
"""

from __future__ import annotations

import hashlib

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend.core import Primitive
from jax.interpreters import ad, batching, mlir

from .relax import MC, RULES, SAFE_K, Ctx, as_mc, eval_jaxpr_mc
from .univariate import SMOOTH_IF

EPS = float(jnp.finfo(jnp.float64).eps)
NEWTON_ITERS = 30  # projected Newton steps of the point solve
KRAWCZYK_ITERS = 8  # tightening steps of the state enclosure
RESIDUAL_ULPS = 64  # a point residual this many ulps of its terms is rounding, not a failed solve
NO_ROOT_TOL = 1e-9  # relative margin before an empty intersection proves that ``Y`` has no root (as FBBT's)
LINSOLVE_ITERS = 4  # tightening steps of the linear-system enclosure
INFLATE, INFLATE_ABS = 0.1, 1e-12  # epsilon-inflation of the Krawczyk test box (relative to its width, absolute)


# ---------------------------------------------------------------------------
# The block
# ---------------------------------------------------------------------------


class Implicit:
    """``y = Implicit(F, y_lo, y_hi)(x)``: the root of ``F(x, y) = 0`` in ``[y_lo, y_hi]``.

    ``F(x, y)`` takes 1-D arrays ``x`` (n,) and ``y`` (m,) and returns (m,).
    ``F`` must be smooth (C^2) on a neighbourhood of ``X x Y``, and must not
    close over traced values. ``y0`` is the Newton start (default: the middle
    of the box); ``tol`` the residual ``max|F|`` a point solve must reach, up
    to the rounding of ``F`` itself (``newton``).

    The object is a primitive parameter: create it once, outside the
    function being optimized. Its ``repr`` is a digest of ``F``'s jaxpr, its
    constants, the box and the options, so equal blocks get equal kernel
    fingerprints (``kcache``) and FBBT's common-subexpression keys.
    """

    def __init__(self, F, y_lo, y_hi, *, y0=None, tol=1e-10, newton_iters=NEWTON_ITERS,
                 krawczyk_iters=KRAWCZYK_ITERS, name=None):  # fmt: skip
        self.F = F
        self.y_lo = np.asarray(y_lo, np.float64).reshape(-1)
        self.y_hi = np.asarray(y_hi, np.float64).reshape(-1)
        if self.y_lo.shape != self.y_hi.shape or not np.all(np.isfinite(self.y_lo) & np.isfinite(self.y_hi)):
            raise ValueError("Implicit: y_lo and y_hi must be finite and of equal shape")
        if np.any(self.y_lo > self.y_hi):
            raise ValueError("Implicit: y_lo > y_hi")
        self.m = self.y_lo.size
        self.y0 = 0.5 * (self.y_lo + self.y_hi) if y0 is None else np.asarray(y0, np.float64).reshape(self.m)
        self.tol = float(tol)
        self.newton_iters = int(newton_iters)
        self.krawczyk_iters = int(krawczyk_iters)
        self.name = name or getattr(F, "__name__", "F")
        self.n = None
        self._jaxprs = None
        self._digest = None
        self._smooth = None

    # -- tracing the residual ------------------------------------------------

    def _bind_n(self, n):
        if self.n is None:
            self.n = int(n)
            x = jax.ShapeDtypeStruct((self.n,), jnp.float64)
            y = jax.ShapeDtypeStruct((self.m,), jnp.float64)
            out = jax.eval_shape(self.F, x, y)
            if out.shape != (self.m,):
                raise ValueError(f"Implicit: F(x, y) has shape {out.shape}, expected ({self.m},)")
            cF = jax.make_jaxpr(self.F)(x, y)
            cFy = jax.make_jaxpr(jax.jacfwd(self.F, 1))(x, y)
            if any(isinstance(c, jax.core.Tracer) for c in (*cF.consts, *cFy.consts)):
                raise ValueError("Implicit: F closes over a traced value; pass it as part of x instead")
            self._jaxprs = (cF, cFy)
            from .kcache import _hash_jaxpr

            h = hashlib.sha256()
            try:
                _hash_jaxpr(h, cF.jaxpr, cF.consts)
            except TypeError:  # a constant kcache cannot hash: a digest no other block (or process) can share
                import uuid

                h.update(uuid.uuid4().bytes)
            for a in (self.y_lo, self.y_hi, self.y0):
                h.update(a.tobytes())
            h.update(repr((self.n, self.tol, self.newton_iters, self.krawczyk_iters)).encode())
            self._digest = h.hexdigest()[:16]
        elif int(n) != self.n:
            raise ValueError(f"Implicit block {self.name!r} was used with n = {self.n}, now n = {n}")

    def __repr__(self):
        return f"Implicit({self.name}, n={self.n}, m={self.m}, {self._digest})"

    def smooth(self):
        """Whether every operation of ``F`` is smooth (alphaBB's ``is_smooth`` on ``F(z[:n], z[n:])``)."""
        if self._smooth is None:
            from .alphabb import is_smooth
            from .fbbt import make_tape

            n = self.n
            tape = make_tape(lambda z: self.F(z[:n], z[n:]), jnp.zeros(n + self.m))
            self._smooth = bool(is_smooth(tape))
        return self._smooth

    def __call__(self, x):
        x = jnp.asarray(x, jnp.float64)
        self._bind_n(x.shape[-1])
        return implicit_solve_p.bind(x, block=self)


# ---------------------------------------------------------------------------
# Point evaluation
# ---------------------------------------------------------------------------


def newton(block, x, y_start=None):
    """Projected Newton root of ``F(x, .)`` in the block's box (one ``x`` (n,)), from ``y_start``
    (default ``block.y0``); NaN where it fails.

    Fails when a residual stays above both ``tol`` and its own rounding level, the
    iterate is not finite, or the root is not in ``[y_lo, y_hi]``. The rounding level is
    ``RESIDUAL_ULPS`` ulps of ``|F_x| |x| + |F_y| |y|``, the size of the terms that cancel in
    ``F`` at a root: for large states it exceeds any fixed ``tol``. It is a multiple of the
    ulp, not of ``tol``, so that an iterate that has not converged is still rejected. The result is an approximate root: it
    is never used as a certificate (``enclose_state`` is).
    """
    F, lo, hi = block.F, jnp.asarray(block.y_lo), jnp.asarray(block.y_hi)

    def step(c):
        k, y = c
        J = jax.jacfwd(F, 1)(x, y)
        return k + 1, jnp.clip(y - jnp.linalg.solve(J, F(x, y)), lo, hi)

    # a while_loop (not differentiated: the JVP rule is the implicit function theorem); compiled once
    # the start is clipped to the box like every iterate: F need not be finite outside it
    start = jnp.clip(jnp.asarray(block.y0 if y_start is None else y_start, x.dtype), lo, hi)
    _, y = jax.lax.while_loop(lambda c: c[0] < block.newton_iters, step, (jnp.asarray(0), start))
    r = F(x, y)
    Jx, Jy = jax.jacfwd(F, (0, 1))(x, y)
    rounding = RESIDUAL_ULPS * EPS * (jnp.abs(Jx) @ jnp.abs(x) + jnp.abs(Jy) @ jnp.abs(y))
    small = (jnp.abs(r) <= block.tol) | (jnp.isfinite(rounding) & (jnp.abs(r) <= rounding))
    ok = jnp.all(jnp.isfinite(y)) & jnp.all(small)
    return jnp.where(ok, y, jnp.nan)


def _solve_impl(x, *, block):
    return jnp.vectorize(lambda u: newton(block, u), signature="(n)->(m)")(x)


def _linsolve_impl(A, B):
    return jnp.linalg.solve(A, B)


# ---------------------------------------------------------------------------
# Interval helpers on (lo, hi) pairs, padded by SAFE_K ulps of their magnitude sums when ``safe``
# ---------------------------------------------------------------------------


def _pad(lo, hi, scale, safe, count):
    if not safe:
        return lo, hi
    m = SAFE_K * EPS * (count + 2) * scale
    return lo - m, hi + m


def _pmat(R, lo, hi, safe):
    """``R @ [lo, hi]`` for a point matrix ``R`` (..., m, p) and an interval (..., p, k)."""
    c, r = 0.5 * (lo + hi), 0.5 * (hi - lo)
    mid, rad = R @ c, jnp.abs(R) @ r
    scale = jnp.abs(R) @ jnp.maximum(jnp.abs(lo), jnp.abs(hi))
    return _pad(mid - rad, mid + rad, scale, safe, R.shape[-1])


def _imat(Alo, Ahi, Blo, Bhi, safe):
    """Interval matrix product ``[A] @ [B]``: (..., m, p) x (..., p, k) -> (..., m, k)."""
    a = (Alo[..., :, :, None], Ahi[..., :, :, None])
    b = (Blo[..., None, :, :], Bhi[..., None, :, :])
    ps = [u * v for u in a for v in b]
    lo = jnp.sum(jnp.minimum(jnp.minimum(ps[0], ps[1]), jnp.minimum(ps[2], ps[3])), axis=-2)
    hi = jnp.sum(jnp.maximum(jnp.maximum(ps[0], ps[1]), jnp.maximum(ps[2], ps[3])), axis=-2)
    scale = jnp.sum(jnp.maximum(jnp.maximum(jnp.abs(ps[0]), jnp.abs(ps[1])), jnp.maximum(jnp.abs(ps[2]), jnp.abs(ps[3]))), axis=-2)
    return _pad(lo, hi, scale, safe, Alo.shape[-1])


def _norm_inf(Clo, Chi, safe):
    """Upper bound on ``max_{C in [C]} ||C||_inf``."""
    q = jnp.max(jnp.sum(jnp.maximum(jnp.abs(Clo), jnp.abs(Chi)), axis=-1), axis=-1)
    return q * (1 + SAFE_K * EPS * (Clo.shape[-1] + 2)) if safe else q


def _eye_minus(Plo, Phi):
    """``I - [P]`` (exact up to one rounding per entry, covered by the callers' padding)."""
    eye = jnp.eye(Plo.shape[-1], dtype=Plo.dtype)
    return eye - Phi, eye - Plo


def _inflate(lo, hi, clo, chi):
    """``[lo - w, hi + w] \\cap [clo, chi]`` with ``w = INFLATE * width + INFLATE_ABS * magnitude``."""
    w = INFLATE * (hi - lo) + INFLATE_ABS * (1 + jnp.abs(lo) + jnp.abs(hi))
    return jnp.maximum(lo - w, clo), jnp.minimum(hi + w, chi)


def _ival(jaxpr_closed, args, ctx):
    """Interval value of a traced function of interval arguments ``[(lo, hi), ...]``."""
    ictx = Ctx(interval_only=True, safe=ctx.safe)
    (out,) = eval_jaxpr_mc(jaxpr_closed.jaxpr, jaxpr_closed.consts, [MC(lo, hi, lo, hi) for lo, hi in args], ictx)
    out = as_mc(out)
    return out.lo, out.hi


# ---------------------------------------------------------------------------
# State enclosure (Krawczyk) and linear-system enclosure
# ---------------------------------------------------------------------------


def enclose_state(block, xlo, xhi, safe=False):
    """``(y_lo, y_hi, ok)`` of ``_enclose_state``."""
    return _enclose_state(block, xlo, xhi, safe)[:3]


def _enclose_state(block, xlo, xhi, safe=False):
    """``(y_lo, y_hi, ok, none)``: an enclosure of ``y(x)`` for every ``x`` in ``[xlo, xhi]`` (one box, (n,)).

    ``ok`` is True when existence of a unique root in ``Y`` and nonsingularity
    of ``F_y`` on the returned box are established (Krawczyk inclusion and
    contraction ``q < 1``, see the module docstring). When ``ok`` is False the
    returned box is the last intersection, which still contains every root in
    ``Y`` that exists, but nothing is certified: only FBBT uses it (``_solve_rule``).
    ``none`` is True when ``Y`` is proved to hold no root for any ``x`` in the box: an interval
    Newton step does not meet the current box (Stuber's thesis, MIT 2013, Theorem 3.3.7).
    """
    block._bind_n(jnp.shape(xlo)[-1])
    cF, cFy = block._jaxprs
    ctx = Ctx(interval_only=True, safe=safe)
    Ylo = jnp.asarray(block.y_lo, xlo.dtype)
    Yhi = jnp.asarray(block.y_hi, xlo.dtype)
    xc = 0.5 * (xlo + xhi)
    yn = newton(block, xc)
    yn = jnp.where(jnp.isfinite(yn), yn, 0.5 * (Ylo + Yhi))
    R = jnp.linalg.inv(jax.jacfwd(block.F, 1)(xc, yn))
    good = jnp.all(jnp.isfinite(R))
    m = block.m
    Ulo, Uhi = Ylo, Yhi

    def step(carry):
        # (a while_loop: XLA compiles the body once; unrolled, the steps multiply the compile cost of
        # every kernel that bounds the block, e.g. alphaBB's traced interval Hessian, see ``alphabb.hessian_size``)
        k, Ylo, Yhi, ok, none = carry
        # data on the inflated P = (Y_k + [-w, w]) \cap Y, which contains Y_k: [F](X, y_c) with y_c
        # in Y_k, [F_y](X, P), b = R [F], M = R [F_y]
        yc = jnp.clip(yn, Ylo, Yhi)
        Plo, Phi = _inflate(Ylo, Yhi, Ulo, Uhi)
        Flo, Fhi = _ival(cF, [(xlo, xhi), (yc, yc)], ctx)
        Jlo, Jhi = _ival(cFy, [(xlo, xhi), (Plo, Phi)], ctx)
        blo, bhi = (v[:, 0] for v in _pmat(R, Flo[:, None], Fhi[:, None], safe))
        Mlo, Mhi = _pmat(R, Jlo, Jhi, safe)
        finite = jnp.all(jnp.isfinite(blo) & jnp.isfinite(bhi)) & jnp.all(jnp.isfinite(Mlo) & jnp.isfinite(Mhi))
        # Hansen-Sengupta (preconditioned Gauss-Seidel) sweep: every root in Y_k satisfies
        # M~_ii (y_i - yc_i) = -b~_i - sum_{j != i} M~_ij (y_j - yc_j) with M~ in [M], b~ in [b]
        Glo, Ghi = Ylo, Yhi
        for i in range(m):
            off = jnp.arange(m) != i
            plo, phi = _imat(Mlo[i:i + 1], Mhi[i:i + 1], jnp.where(off, Glo - yc, 0.0)[:, None],
                             jnp.where(off, Ghi - yc, 0.0)[:, None], safe)  # fmt: skip
            nlo, nhi = _pad(blo[i] + plo[0, 0], bhi[i] + phi[0, 0],
                            jnp.abs(blo[i]) + jnp.abs(bhi[i]) + jnp.abs(plo[0, 0]) + jnp.abs(phi[0, 0]), safe, 2)  # fmt: skip
            dlo, dhi = Mlo[i, i], Mhi[i, i]
            nz = (dlo > 0) | (dhi < 0)
            dl, dh = jnp.where(nz, dlo, 1.0), jnp.where(nz, dhi, 1.0)
            qs = jnp.stack([nlo / dl, nlo / dh, nhi / dl, nhi / dh])
            qlo, qhi = _pad(jnp.min(qs), jnp.max(qs), jnp.max(jnp.abs(qs)), safe, 1)
            new_lo, new_hi = _pad(yc[i] - qhi, yc[i] - qlo, jnp.abs(yc[i]) + jnp.abs(qlo) + jnp.abs(qhi), safe, 1)
            lo_i, hi_i = jnp.maximum(Glo[i], new_lo), jnp.minimum(Ghi[i], new_hi)
            margin = NO_ROOT_TOL * (1 + jnp.maximum(jnp.abs(lo_i), jnp.abs(hi_i)))
            none = none | (nz & finite & (lo_i > hi_i + margin))
            use = nz & finite & (lo_i <= hi_i)  # an empty result (no root, or rounding of a point box) is not used
            Glo = Glo.at[i].set(jnp.where(use, lo_i, Glo[i]))
            Ghi = Ghi.at[i].set(jnp.where(use, hi_i, Ghi[i]))
        # Krawczyk test on the inflated E = (G + [-w, w]) \cap P (epsilon-inflation, Rump): T(x, E) is in
        # K = y_c - b + C (E - y_c), C = I - M over P (E and y_c are in P, so the data on P are valid)
        Elo, Ehi = _inflate(Glo, Ghi, Plo, Phi)
        Clo, Chi = _eye_minus(Mlo, Mhi)
        q = _norm_inf(Clo, Chi, safe)
        Dlo, Dhi = (v[:, 0] for v in _imat(Clo, Chi, (Elo - yc)[:, None], (Ehi - yc)[:, None], safe))
        Klo, Khi = _pad(yc - bhi + Dlo, yc - blo + Dhi,
                        jnp.abs(yc) + jnp.abs(bhi) + jnp.abs(blo) + jnp.abs(Dlo) + jnp.abs(Dhi), safe, 3)  # fmt: skip
        inside = jnp.all(Klo >= Elo) & jnp.all(Khi <= Ehi)
        ok = ok | (good & finite & inside & jnp.isfinite(q) & (q < 1))
        # every root in Y_k is in G and in K(X, E) (E contains G): keep G \cap K, or G if that is
        # empty (in exact arithmetic it then has no root; in floating point it is the rounding of a
        # point box, and a box that keeps every root is still valid)
        Nlo, Nhi = jnp.maximum(Glo, Klo), jnp.minimum(Ghi, Khi)
        keep = finite & jnp.all(Nlo <= Nhi)
        Ylo = jnp.where(keep, Nlo, jnp.where(finite, Glo, Ylo))
        Yhi = jnp.where(keep, Nhi, jnp.where(finite, Ghi, Yhi))
        return k + 1, Ylo, Yhi, ok, none

    carry = (jnp.asarray(0), Ylo, Yhi, jnp.asarray(False), jnp.asarray(False))
    _, Ylo, Yhi, ok, none = jax.lax.while_loop(lambda c: c[0] < block.krawczyk_iters, step, carry)
    return Ylo, Yhi, ok, none


def enclose_linsolve(Alo, Ahi, Blo, Bhi, safe=False, iters=LINSOLVE_ITERS):
    """``(S_lo, S_hi, ok)`` enclosing ``{A^{-1} B : A in [A], B in [B]}`` for (..., m, m) and (..., m, k).

    ``ok`` (shape ``(...)``) is True when ``q = ||I - mid([A])^{-1} [A]||_inf < 1``,
    which also proves every ``A`` in ``[A]`` nonsingular.
    """
    finite = jnp.all(jnp.isfinite(Alo) & jnp.isfinite(Ahi), axis=(-2, -1)) & jnp.all(
        jnp.isfinite(Blo) & jnp.isfinite(Bhi), axis=(-2, -1))
    Am = jnp.where(finite[..., None, None], 0.5 * (Alo + Ahi), jnp.eye(Alo.shape[-1], dtype=Alo.dtype))
    Bl = jnp.where(finite[..., None, None], Blo, 0.0)
    Bh = jnp.where(finite[..., None, None], Bhi, 0.0)
    R = jnp.linalg.inv(Am)
    R = jnp.where(jnp.all(jnp.isfinite(R), axis=(-2, -1))[..., None, None], R, 0.0)
    Clo, Chi = _eye_minus(*_pmat(R, jnp.where(finite[..., None, None], Alo, 0.0),
                                 jnp.where(finite[..., None, None], Ahi, 0.0), safe))  # fmt: skip
    q = _norm_inf(Clo, Chi, safe)
    Zlo, Zhi = _pmat(R, Bl, Bh, safe)
    ok = finite & (q < 1)
    beta = jnp.max(jnp.maximum(jnp.abs(Zlo), jnp.abs(Zhi)), axis=-2, keepdims=True) / jnp.where(ok, 1 - q, 1.0)[..., None, None]
    if safe:
        beta = beta * (1 + SAFE_K * EPS * 4)
    Slo, Shi = jnp.broadcast_to(-beta, Zlo.shape), jnp.broadcast_to(beta, Zhi.shape)
    for _ in range(iters):
        CSlo, CShi = _imat(Clo, Chi, Slo, Shi, safe)
        Nlo, Nhi = _pad(Zlo + CSlo, Zhi + CShi, jnp.abs(Zlo) + jnp.abs(Zhi) + jnp.abs(CSlo) + jnp.abs(CShi), safe, 2)
        # an entry's solutions are in both intervals; they can only be disjoint by the rounding of a (nearly)
        # point system without ``safe``: keep the previous interval
        Tlo, Thi = jnp.maximum(Slo, Nlo), jnp.minimum(Shi, Nhi)
        Slo, Shi = jnp.where(Tlo <= Thi, Tlo, Slo), jnp.where(Tlo <= Thi, Thi, Shi)
    ok = ok & jnp.all(Slo <= Shi, axis=(-2, -1))
    inf = jnp.inf
    return jnp.where(ok[..., None, None], Slo, -inf), jnp.where(ok[..., None, None], Shi, inf), ok


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------

implicit_solve_p = Primitive("implicit_solve")
implicit_solve_p.def_impl(_solve_impl)
implicit_solve_p.def_abstract_eval(lambda x, *, block: x.update(shape=x.shape[:-1] + (block.m,)))
mlir.register_lowering(implicit_solve_p, mlir.lower_fun(_solve_impl, multiple_results=False))

implicit_linsolve_p = Primitive("implicit_linsolve")
implicit_linsolve_p.def_impl(_linsolve_impl)
implicit_linsolve_p.def_abstract_eval(lambda A, B: B.update(shape=B.shape))
mlir.register_lowering(implicit_linsolve_p, mlir.lower_fun(_linsolve_impl, multiple_results=False))


def linsolve(A, b):
    """``A^{-1} b`` for ``A`` (..., m, m) and ``b`` (..., m) or (..., m, k), as ``implicit_linsolve``."""
    vec = jnp.ndim(b) == jnp.ndim(A) - 1
    B = b[..., None] if vec else b
    X = implicit_linsolve_p.bind(A, jnp.broadcast_to(B, jnp.shape(A)[:-2] + jnp.shape(B)[-2:]))
    return X[..., 0] if vec else X


def _solve_jvp(primals, tangents, *, block):
    (x,), (dx,) = primals, tangents
    y = implicit_solve_p.bind(x, block=block)
    if type(dx) is ad.Zero:
        return y, ad.Zero.from_primal_value(y)

    def tangent(x, y, dx):
        Fx = jax.jacfwd(block.F, 0)(x, y)
        Fy = jax.jacfwd(block.F, 1)(x, y)
        return linsolve(Fy, -jnp.sum(Fx * dx, axis=-1))

    return y, jnp.vectorize(tangent, signature="(n),(m),(n)->(m)")(x, y, dx)


ad.primitive_jvps[implicit_solve_p] = _solve_jvp


def _solve_batch(args, dims, *, block):
    (x,), (d,) = args, dims
    return implicit_solve_p.bind(jnp.moveaxis(x, d, 0), block=block), 0


batching.primitive_batchers[implicit_solve_p] = _solve_batch


def _mm(a, b):
    """``a @ b`` as a broadcast product and a sum: the interval interpreter's ``dot_general`` rule
    takes only 1-D inner products of two variable-dependent arrays."""
    return jnp.sum(a[..., :, :, None] * b[..., None, :, :], axis=-2)


def _linsolve_jvp(primals, tangents):
    A, B = primals
    dA, dB = tangents
    X = implicit_linsolve_p.bind(A, B)
    rhs = None
    if type(dB) is not ad.Zero:
        rhs = dB
    if type(dA) is not ad.Zero:
        dAX = _mm(dA, X)
        rhs = -dAX if rhs is None else rhs - dAX
    if rhs is None:
        return X, ad.Zero.from_primal_value(X)
    return X, implicit_linsolve_p.bind(A, rhs)


ad.primitive_jvps[implicit_linsolve_p] = _linsolve_jvp


def _linsolve_transpose(ct, A, B):
    if ad.is_undefined_primal(A):
        raise NotImplementedError("implicit_linsolve: transpose with respect to the matrix")
    if type(ct) is ad.Zero:
        return None, ad.Zero(B.aval)
    return None, implicit_linsolve_p.bind(jnp.swapaxes(A, -1, -2), ct)


ad.primitive_transposes[implicit_linsolve_p] = _linsolve_transpose


def _linsolve_batch(args, dims):
    (A, B), (da, db) = args, dims
    if not isinstance(da, int):  # not_mapped
        # one matrix, a batch of right-hand sides: the batch becomes extra columns
        Bm = jnp.moveaxis(B, db, -1)
        shp = Bm.shape
        X = implicit_linsolve_p.bind(A, Bm.reshape(shp[:-2] + (shp[-2] * shp[-1],)))
        return X.reshape(shp), len(shp) - 1
    A = jnp.moveaxis(A, da, 0)
    B = jnp.broadcast_to(B, (A.shape[0],) + B.shape) if not isinstance(db, int) else jnp.moveaxis(B, db, 0)
    return implicit_linsolve_p.bind(A, B), 0


batching.primitive_batchers[implicit_linsolve_p] = _linsolve_batch


# ---------------------------------------------------------------------------
# Relaxation rules
# ---------------------------------------------------------------------------


def _solve_rule(ctx, eqn, x):
    block = eqn.params["block"]
    x = as_mc(x)
    lead = x.lo.shape[:-1]
    xlo = jnp.reshape(x.lo, (-1, block.n))
    xhi = jnp.reshape(x.hi, (-1, block.n))
    lo, hi, ok, none = jax.vmap(lambda a, b: _enclose_state(block, a, b, ctx.safe))(xlo, xhi)
    if ctx.where_defined:  # [lo, hi] holds every root in Y: no certificate needed; no root: an empty interval
        lo, hi, ok = jnp.where(none[:, None], 1.0, lo), jnp.where(none[:, None], -1.0, hi), jnp.ones_like(ok)
    lo = jnp.where(ok[:, None], lo, -jnp.inf).reshape(lead + (block.m,))
    hi = jnp.where(ok[:, None], hi, jnp.inf).reshape(lead + (block.m,))
    return MC(lo, hi, lo, hi)  # McCormick mode: the enclosure as constant relaxations


def _linsolve_rule(ctx, eqn, A, B):
    A, B = as_mc(A), as_mc(B)
    shape = jnp.broadcast_shapes(A.lo.shape[:-2], B.lo.shape[:-2])
    Alo, Ahi = (jnp.broadcast_to(v, shape + A.lo.shape[-2:]) for v in (A.lo, A.hi))
    Blo, Bhi = (jnp.broadcast_to(v, shape + B.lo.shape[-2:]) for v in (B.lo, B.hi))
    lo, hi, _ = enclose_linsolve(Alo, Ahi, Blo, Bhi, ctx.safe)
    return MC(lo, hi, lo, hi)


RULES["implicit_solve"] = _solve_rule
RULES["implicit_linsolve"] = _linsolve_rule
# alphaBB's ``is_smooth``: y(x) is C^2 where the enclosure is certified (F smooth, F_y nonsingular)
SMOOTH_IF["implicit_solve"] = lambda p: p["block"].smooth()
SMOOTH_IF["implicit_linsolve"] = lambda p: True
IMPLICIT_PRIMITIVES = {"implicit_solve", "implicit_linsolve"}  # implicit_ode.py adds its own


def uses_implicit(tape):
    """Whether a tape (``fbbt.make_tape``) contains an implicit block."""
    return any(node.eqn.primitive.name in IMPLICIT_PRIMITIVES for node in tape.nodes)


def point_enclosure(fn, x, safe=True):
    """``(lo, hi)`` enclosing ``fn(x)`` at the point ``x``, with every implicit block enclosed by ``enclose_state``.

    A certified value at a point (an approximate root is not one): the upper-bound
    counterpart of the relaxations. Infinite where a block is not certified.
    """
    x = jnp.asarray(x, jnp.float64)
    closed = jax.make_jaxpr(fn)(x)
    (out,) = eval_jaxpr_mc(closed.jaxpr, closed.consts, [MC(x, x, x, x)], Ctx(interval_only=True, safe=safe))
    out = as_mc(out)
    return out.lo, out.hi
