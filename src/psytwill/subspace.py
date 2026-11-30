"""Random subspaces matched on captured variance: the control for a route's bottleneck share.

A k-dimensional route through a predictor space X (a relation's canonical
coordinates, a block's top-k scores, anything linear in X) keeps some share of
what X says about a target. Whether that share is *special* needs a control:
random k-dimensional subspaces of X. But a route's share of the target tracks
how much of X's variance the route captures, so the random subspaces must
capture the same amount, or the comparison reads variance as content.

Uniform random orthonormal k-subspaces cannot be matched: they concentrate near
k/d of the variance (l-hub, 2026-10-10: a V route at .234 against uniform draws
at .193-.196). So draws are **tilted**: Gaussian directions in X's PCA basis
scaled by ``eigenvalue ** (gamma / 2)``. gamma < 0 favours low-variance
directions and gamma > 0 high-variance ones. gamma is first bracketed by a
sweep (mean captured share per gamma on a grid) and then sampled uniformly
inside the bracket that straddles the target share. Draws live in X's column
space: eigen-directions whose variance is at or below :data:`NULL_REL_TOL` of
the largest carry nothing and are dropped, so a low share is matched by X's
low-variance directions, never by directions X does not vary in (which a
negative gamma would otherwise favour without bound). From a pool of draws, the
``n`` nearest in captured share are kept, and the match is refused if the n-th
nearest is more than ``tol`` away.

This is the sampler only. What is read through the subspaces (held-out ridge
R², a CCA, a decoding score) is the caller's, so the control is the same for
every reader.
"""

from __future__ import annotations

import heapq
import numbers
from dataclasses import dataclass

import numpy as np

from psytwill.exceptions import SpaceError

#: an eigenvalue of X's covariance at or below this share of the largest is a
#: null direction of X, outside the space the draws are made in
NULL_REL_TOL = 1e-12


@dataclass
class MatchedSubspaces:
    bases: list[np.ndarray]
    """``n`` orthonormal (d x k) bases, nearest-in-share first."""
    shares: np.ndarray
    """Each basis's captured share of X's variance on the matching rows."""
    target_share: float
    gamma_bracket: tuple[float, float]

    @property
    def share_range(self) -> tuple[float, float]:
        return float(self.shares.min()), float(self.shares.max())


def _rng(random_state) -> np.random.RandomState:
    if isinstance(random_state, np.random.RandomState):
        return random_state
    return np.random.RandomState(random_state)


def captured_share(X: np.ndarray, Q: np.ndarray) -> float:
    """Share of the (centred) rows' total variance lying in the span of orthonormal ``Q``."""
    Xc = X - X.mean(0)
    return float(((Xc @ Q) ** 2).sum() / (Xc ** 2).sum())


def route_share(X: np.ndarray, route: np.ndarray) -> float:
    """Share of X's variance captured by a route linear in X.

    ``route`` holds the route's coordinates on the same rows (n x k). Its span in
    X is recovered by least squares (route ≈ X B), so a route given as
    coordinates, not as a basis, is measured exactly when it is linear in X.
    The span is B's column space at its numerical rank: a route repeating a
    direction counts it once, and a constant route captures nothing. Each
    centred coordinate is scaled to unit norm first, so the rank does not
    depend on the coordinates' scales; a coordinate whose spread is within
    rounding of its level is constant and dropped.
    """
    Xc = X - X.mean(0)
    route = np.asarray(route, dtype=float)
    if route.ndim == 1:
        route = route[:, None]
    rc = route - route.mean(0)
    spread = np.linalg.norm(rc, axis=0)
    live = spread > 1e-10 * np.linalg.norm(route, axis=0)
    if not live.any():
        return 0.0
    B, *_ = np.linalg.lstsq(Xc, rc[:, live] / spread[live], rcond=None)
    U, sv, _ = np.linalg.svd(B, full_matrices=False)
    if not sv.size or sv[0] == 0:
        return 0.0
    Q = U[:, sv > sv[0] * 1e-10]
    return float(((Xc @ Q) ** 2).sum() / (Xc ** 2).sum())


def matched_subspaces(X: np.ndarray, k: int, target_share: float, *, n: int = 1000,
                      n_pool: int = 20000, tol: float = 0.01, gamma_grid: np.ndarray | None = None,
                      sweep_reps: int = 10, random_state=0) -> MatchedSubspaces:
    """``n`` random k-subspaces of X whose captured variance share is nearest ``target_share``.

    ``X`` holds the rows the match is made on (the training rows of the read
    that uses the subspaces); it is centred here. ``random_state`` may be a
    ``RandomState``, which is consumed in a fixed order: the gamma sweep
    (``len(gamma_grid) * sweep_reps`` draws), then the pool (one uniform gamma
    and one Gaussian block per draw). Draws are made in X's column space (its
    covariance's eigen-directions above :data:`NULL_REL_TOL` of the largest,
    eigenvalues scaled by the largest), so ``k`` must lie below X's rank.

    Each draw is QR-factored in that eigenbasis (``Qe``, d x k), and its share
    is read from the covariance eigenvalues ``lam`` as
    ``(rows - 1) * sum(lam * rowsq(Qe)) / ||Xc||^2``, which equals
    :func:`captured_share` of the basis ``evecs @ Qe`` up to rounding; that
    d x k product is formed only for the ``n`` kept draws.
    """
    if not 0 < k < X.shape[1]:
        raise SpaceError(f"k={k} must lie strictly between 0 and X's {X.shape[1]} columns")
    if not isinstance(n, numbers.Integral) or isinstance(n, bool) or n < 1:
        raise SpaceError(f"n={n!r} must be an integer >= 1 (the number of nearest subspaces kept)")
    if n > n_pool:
        raise SpaceError(f"n={n} nearest cannot exceed the pool of {n_pool} draws")
    rng = _rng(random_state)
    Xc = X - X.mean(0)
    tot = (Xc ** 2).sum()
    evals, evecs = np.linalg.eigh(np.cov(Xc, rowvar=False))
    live = evals > evals.max() * NULL_REL_TOL if evals.max() > 0 else np.zeros(evals.shape, dtype=bool)
    lam, evecs = evals[live], evecs[:, live]
    evals = lam / evals.max()
    d = int(evals.size)
    if k >= d:
        raise SpaceError(f"k={k} must lie below X's rank {d} (random k-subspaces are drawn in X's "
                         "column space)")
    # each live direction's share of the total variance, as Xc^T Xc = (rows - 1) * cov
    weight = lam * ((X.shape[0] - 1) / tot)

    def draw(g):
        """One draw's orthonormal basis in the eigenbasis (d x k) and its captured share."""
        G = rng.standard_normal((d, k)) * (evals ** (g / 2))[:, None]
        Qe, _ = np.linalg.qr(G)
        return Qe, float(weight @ (Qe ** 2).sum(1))

    grid = np.linspace(-4, 4, 81) if gamma_grid is None else np.asarray(gamma_grid, dtype=float)
    mean_share = np.array([np.mean([draw(g)[1] for _ in range(sweep_reps)]) for g in grid])
    below, above = grid[mean_share <= target_share], grid[mean_share >= target_share]
    if not len(below) or not len(above):
        raise SpaceError(
            f"no gamma in [{grid.min():g}, {grid.max():g}] brackets the target share {target_share:.4f} "
            f"(sweep spans {mean_share.min():.4f}-{mean_share.max():.4f}); widen gamma_grid")
    g_lo, g_hi = below.max() - 0.1, above.min() + 0.1
    lo, hi = min(g_lo, g_hi), max(g_lo, g_hi)
    # only the n nearest draws are kept (a max-heap on (distance, draw index),
    # so ties go to the earlier draw, as a stable sort of the whole pool would)
    best: list = []
    for i in range(n_pool):
        Qe, share = draw(rng.uniform(lo, hi))
        dist = abs(share - target_share)
        if len(best) < n:
            heapq.heappush(best, (-dist, -i, share, Qe))
        elif dist < -best[0][0]:
            heapq.heapreplace(best, (-dist, -i, share, Qe))
    cand = sorted(((-nd, -ni, share, Qe) for nd, ni, share, Qe in best), key=lambda c: (c[0], c[1]))
    if cand[n - 1][0] > tol:
        raise SpaceError(
            f"variance matching failed: the {n}-th nearest random subspace is {cand[n - 1][0]:.4f} from the "
            f"target share {target_share:.4f} (tol {tol}); enlarge n_pool or lower n")
    shares = np.array([share for _, _, share, _ in cand[:n]])
    bases = [Qe for *_, Qe in cand[:n]]
    del best, cand  # each eigenbasis block is freed as its basis replaces it
    for j in range(n):
        bases[j] = evecs @ bases[j]
    return MatchedSubspaces(bases=bases, shares=shares, target_share=float(target_share),
                            gamma_bracket=(float(lo), float(hi)))
