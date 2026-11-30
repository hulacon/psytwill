"""Second-order measures: how two feature *spaces* relate to each other.

Everything else in psytwill is first-order — one space at a time, producing
an N x N matrix over stimuli. These measures take two spaces defined on the
**same rows** and return a single number describing their relationship:

- :func:`ridge_predictivity` — cross-validated R^2 of A -> B. The only
  asymmetric measure, which is the point: "does EBind contain emonet" is a
  different question from "does emonet contain EBind".
- :func:`cka` — linear and RBF Centered Kernel Alignment; the standard
  comparison for spaces of unequal dimensionality.
- :func:`second_order_rsa` — Spearman over the off-diagonal entries of the
  two spaces' RDMs, which psytwill already knows how to build.
- :func:`neighbor_overlap` — shared k-nearest-neighbour fraction; catches
  nonlinear agreement the linear measures miss.
- :func:`participation_ratio` — effective dimensionality, so a 1024-d space
  is not mistaken for 1024 degrees of freedom.

Three conventions, each of which exists because getting it wrong produces a
plausible number rather than an error:

**Rows must be aligned and grouped honestly.** These measures assume row *i*
of ``X`` and row *i* of ``Y`` describe the same stimulus at the same moment.
Where rows are not independent — a 0.5 s movie grid, where adjacent frames
are near-duplicates — pass ``groups`` so folds split by clip. Random folds on
autocorrelated rows have the model predict a frame from its own neighbours,
and R^2 inflates towards 1 with no signal present.

**Nulls respect the same structure.** :func:`permutation_null` takes a
``block_size``; on temporally ordered rows, shuffle blocks rather than rows,
or the null destroys autocorrelation that the observed value keeps and every
comparison clears it.

**NaN rows are dropped, not propagated.** psytwill's first-order metrics
propagate NaN into the output matrix (word2vec OOV is legitimate). A scalar
summary has nowhere to propagate to, so rows with any NaN in either space are
dropped and the count is reported alongside the value.

Dependencies stay numpy / pandas / scikit-learn, as elsewhere in psytwill.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler

from psytwill.exceptions import SpaceError
from psytwill.linalg import thin_svd
from psytwill.metrics import get_metric

DEFAULT_ALPHAS: tuple[float, ...] = tuple(np.logspace(-2, 8, 21))
DEFAULT_K = 20


# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------


def _as_2d(X, name: str) -> np.ndarray:
    A = np.asarray(X, dtype=float)
    if A.ndim == 1:
        A = A[:, None]
    if A.ndim != 2:
        raise SpaceError(
            f"'{name}' must be 2-d (n_stimuli, n_features); got shape "
            f"{A.shape}. Reshape a single feature to (-1, 1)."
        )
    if A.shape[0] == 0:
        raise SpaceError(f"'{name}' has no rows.")
    return A


def _refuse_inf(A: np.ndarray, name: str) -> None:
    # NaN marks a missing row and is dropped; inf is a broken value, not a missing
    # one, and would otherwise surface as a NaN read or a failed SVD
    if np.isinf(A).any():
        raise SpaceError(f"'{name}' has infinite values; fix or drop those rows first.")


def _align(X, Y, groups=None) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int]:
    """Check row alignment, drop rows with NaN in either space."""
    A, B = _as_2d(X, "X"), _as_2d(Y, "Y")
    if A.shape[0] != B.shape[0]:
        raise SpaceError(
            f"Spaces must share a row index: X has {A.shape[0]} rows, Y has "
            f"{B.shape[0]}. Project both onto a common grain before comparing "
            "(pooling for chunk grain, interval matching for irregular text)."
        )
    if groups is not None and np.asarray(groups).shape[0] != A.shape[0]:
        raise SpaceError("'groups' must have one entry per row of X/Y.")
    keep = ~(np.isnan(A).any(axis=1) | np.isnan(B).any(axis=1))
    g = None if groups is None else np.asarray(groups)[keep]
    return A[keep], B[keep], g, int((~keep).sum())


def _column_center(A: np.ndarray) -> np.ndarray:
    return A - A.mean(axis=0, keepdims=True)


def _offdiag(M: np.ndarray) -> np.ndarray:
    """Upper-triangle entries, excluding the diagonal."""
    iu = np.triu_indices_from(M, k=1)
    return M[iu]


def _rank(v: np.ndarray) -> np.ndarray:
    return pd.Series(v).rank().to_numpy()


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:  # a constant vector has no correlation with anything
        return 0.0
    return float(a @ b / denom)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    return _pearson(_rank(a), _rank(b))


# --------------------------------------------------------------------------
# effective dimensionality
# --------------------------------------------------------------------------


def participation_ratio(X) -> float:
    """Effective dimensionality: ``(sum L)^2 / sum L^2`` over covariance eigenvalues.

    1.0 for a rank-1 space, ~d for an isotropic d-dimensional one. Computed
    from the SVD of the column-centered matrix, so it costs the same whether
    the space is 3-d or 1024-d.
    """
    A = _as_2d(X, "X")
    # Drop NaN rows *before* centering: a column mean taken over a NaN is NaN,
    # which would propagate across the whole matrix and leave nothing to drop.
    A = A[~np.isnan(A).any(axis=1)]
    _refuse_inf(A, "X")
    if A.shape[0] < 2:
        raise SpaceError("Participation ratio needs at least 2 rows.")
    A = _column_center(A)
    s = thin_svd(A, compute_uv=False)
    if s.size and s[0] > 0:
        s = s / s[0]  # PR is scale-free; rescaling keeps s**4 clear of overflow and underflow
    lam = s**2
    total = lam.sum()
    if total == 0:
        return 0.0
    return float(total**2 / (lam**2).sum())


# --------------------------------------------------------------------------
# ridge predictivity (asymmetric)
# --------------------------------------------------------------------------


@dataclass
class RidgeResult:
    """Cross-validated predictivity of one space from another."""

    r2: float
    """Pooled out-of-fold R^2, variance-weighted across target dimensions."""
    r2_mean: float
    """Unweighted mean R^2 across target dimensions."""
    r2_per_fold: list[float]
    n_used: int
    n_dropped: int
    n_splits: int
    grouped: bool
    alphas_selected: list[float] = field(default_factory=list)


@dataclass
class _RidgeFit:
    """A ridge read with what a resampled R^2 needs: out-of-fold predictions on the used rows."""

    result: RidgeResult
    oof: np.ndarray
    y: np.ndarray
    groups: np.ndarray | None


def ridge_predictivity(
    X,
    Y,
    *,
    groups: Sequence | None = None,
    n_splits: int = 5,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    random_state: int = 0,
    scaling: Literal["column", "set"] = "column",
) -> RidgeResult:
    """Cross-validated R^2 predicting space ``Y`` from space ``X``.

    Alpha is selected **inside** each training fold (RidgeCV's efficient
    leave-one-out GCV), never once on the whole set: the R^2 >= 0.5 style
    criterion moves with regularization strength, so a fixed alpha silently
    decides the verdict.

    Pass ``groups`` (e.g. one clip id per row) to split by group. On any
    temporally ordered grid this is not optional — see the module docstring.

    ``scaling`` sets how ``X`` reaches the ridge, from each training fold:

    - ``"column"`` (default): each column z-scored. Every column gets the
      same prior weight, so a member's weight grows with its width, and the
      read depends on the coordinate axes ``X`` comes in.
    - ``"set"``: ``X`` divided by one number, the root mean column variance,
      so the alpha grid sits where it does for z-scored columns. Relative
      column scales are kept: the read sees ``X`` in the caller's metric and
      depends only on its geometry, not its axes (a rotation of ``X``'s
      columns leaves R^2 unchanged). Use it when another read of the same
      ``X`` (a captured share, a Euclidean neighbour graph) is in that metric.
    """
    return _ridge_fit(X, Y, groups=groups, n_splits=n_splits, alphas=alphas, random_state=random_state,
                      scaling=scaling).result


def _ridge_fit(X, Y, *, groups, n_splits, alphas, random_state, scaling) -> _RidgeFit:
    """:func:`ridge_predictivity`, keeping its out-of-fold predictions."""
    if scaling not in ("column", "set"):
        raise SpaceError(f"scaling must be 'column' or 'set'; got {scaling!r}")
    A, B, g, n_dropped = _align(X, Y, groups)
    n = A.shape[0]
    if n < 3:
        raise SpaceError(f"Need at least 3 usable rows; {n} survived NaN removal.")

    if g is not None:
        n_groups = len(np.unique(g))
        if n_groups < 2:
            raise SpaceError(
                "'groups' has a single group, so no split holds a group out. "
                "Drop groups, or compare on a set spanning several clips."
            )
        splits = GroupKFold(n_splits=min(n_splits, n_groups)).split(A, B, groups=g)
        n_splits_used = min(n_splits, n_groups)
    else:
        n_splits_used = min(n_splits, n)
        splits = KFold(
            n_splits=n_splits_used, shuffle=True, random_state=random_state
        ).split(A)

    oof = np.full_like(B, np.nan, dtype=float)
    per_fold: list[float] = []
    chosen: list[float] = []
    for train, test in splits:
        if scaling == "column":
            scaler = StandardScaler().fit(A[train])
            a_train, a_test = scaler.transform(A[train]), scaler.transform(A[test])
        else:
            mu = A[train].mean(0)
            s = float(np.sqrt(((A[train] - mu) ** 2).mean(0).mean()))
            s = s if s > 0 else 1.0
            a_train, a_test = (A[train] - mu) / s, (A[test] - mu) / s
        model = RidgeCV(alphas=list(alphas), alpha_per_target=True)
        model.fit(a_train, B[train])
        pred = model.predict(a_test)
        oof[test] = pred.reshape(len(test), -1)
        per_fold.append(
            float(r2_score(B[test], oof[test], multioutput="variance_weighted"))
        )
        chosen.extend(np.atleast_1d(model.alpha_).astype(float).tolist())

    return _RidgeFit(RidgeResult(
        r2=float(r2_score(B, oof, multioutput="variance_weighted")),
        r2_mean=float(np.mean(r2_score(B, oof, multioutput="raw_values"))),
        r2_per_fold=per_fold,
        n_used=n,
        n_dropped=n_dropped,
        n_splits=n_splits_used,
        grouped=g is not None,
        alphas_selected=sorted(set(chosen)),
    ), oof=oof, y=B, groups=g)


def group_bootstrap_r2(y, pred, groups, *, n_boot: int = 2000, level: float = 0.95,
                       random_state: int = 0) -> tuple[float, float, np.ndarray]:
    """Percentile interval of variance-weighted R^2 when whole groups are resampled.

    ``y`` and ``pred`` hold the same rows (out-of-fold predictions: the fits
    are not redone, so the interval reflects which stimuli were read, not
    refitting noise). Groups (e.g. films) are drawn with replacement, ``n``
    of ``n`` groups per resample, and R^2 = 1 - sum SSE / sum SST is
    recomputed with each resample's own column means, as ``r2_score``'s
    variance-weighted form. Rows with a NaN in ``y`` or ``pred`` are dropped;
    an infinite value is refused. Returns ``(lo, hi, draws)``.

    A resample whose total SST is zero (only groups whose targets are one
    constant were drawn) has no R^2, so the interval is undefined and is
    refused, naming how many draws were. With the one-pass SST below, zero
    arrives as rounding noise, not exact zero: an SST within a margin of the
    draw's rounding error (``1e2 * eps * sqrt(N) * sum y^2``) counts as zero.
    """
    Y = _as_2d(y, "y").astype(float)
    P = _as_2d(pred, "pred").astype(float)
    if Y.shape != P.shape:
        raise SpaceError(f"y {Y.shape} and pred {P.shape} differ")
    g = np.asarray(groups)
    if g.shape[0] != Y.shape[0]:
        raise SpaceError(f"groups has {g.shape[0]} entries for {Y.shape[0]} rows")
    if n_boot < 1:
        raise SpaceError(f"n_boot must be >= 1; got {n_boot}")
    if not 0 < level < 1:
        raise SpaceError(f"level must lie in (0, 1); got {level}")
    # NaN rows are dropped, not propagated (module docstring).
    finite = ~(np.isnan(Y).any(axis=1) | np.isnan(P).any(axis=1))
    Y, P, g = Y[finite], P[finite], g[finite]
    _refuse_inf(Y, "y")
    _refuse_inf(P, "pred")
    # Centre first: SST below is one-pass (SYY - SY^2 / N), which cancels
    # catastrophically on a large column offset. A common shift of y and pred
    # leaves every residual and every resample's SST unchanged.
    mu = Y.mean(axis=0, keepdims=True)
    Y, P = Y - mu, P - mu
    _, inv = np.unique(g, return_inverse=True)
    n_g = int(inv.max()) + 1
    if n_g < 2:
        raise SpaceError("a group bootstrap needs at least 2 groups")
    cnt = np.bincount(inv, minlength=n_g).astype(float)
    sy = np.zeros((n_g, Y.shape[1]))
    syy = np.zeros_like(sy)
    sse = np.zeros_like(sy)
    np.add.at(sy, inv, Y)
    np.add.at(syy, inv, Y ** 2)
    np.add.at(sse, inv, (Y - P) ** 2)
    rng = np.random.default_rng(random_state)
    W = np.stack([np.bincount(rng.integers(0, n_g, n_g), minlength=n_g) for _ in range(n_boot)]).astype(float)
    N = W @ cnt
    SY, SYY, SSE = W @ sy, W @ syy, W @ sse
    sst = (SYY - SY ** 2 / N[:, None]).sum(1)
    undefined = sst <= 1e2 * np.finfo(float).eps * np.sqrt(N) * SYY.sum(1)
    if undefined.any():
        raise SpaceError(
            f"{int(undefined.sum())} of {n_boot} bootstrap draws have zero target variance (only groups "
            "with one constant target value were resampled), so their R^2 and the interval are undefined; "
            "read more groups, or drop n_boot"
        )
    draws = 1.0 - SSE.sum(1) / sst
    a = (1 - level) / 2
    return float(np.quantile(draws, a)), float(np.quantile(draws, 1 - a)), draws


# --------------------------------------------------------------------------
# noise ceiling for a pooled target
# --------------------------------------------------------------------------


@dataclass
class ReliabilityResult:
    """How much of a pooled space is signal rather than which raters it got."""

    reliability: float
    """Spearman-Brown corrected split-half reliability of the *pooled* space."""
    half_correlation: float
    """Mean per-dimension correlation between the two half-pools, uncorrected."""
    per_split: list[float]
    n_groups: int
    n_singleton: int
    """Groups with one replicate, which cannot be split and were excluded."""
    n_splits: int


def split_half_reliability(
    X,
    groups: Sequence,
    *,
    n_splits: int = 50,
    random_state: int = 0,
) -> ReliabilityResult:
    """Ceiling on how well *any* predictor can reach a pooled target.

    A space built by averaging five human captions per image is not a noiseless
    target: a different five captions would give a different vector. Predicting
    it with R^2 = 0.68 against an implicit ceiling of 1.0 understates the
    predictor whenever the target cannot support 1.0 — which is the whole
    reason the charter asks for this number beside those cells.

    ``X`` holds the **unpooled** replicate rows and ``groups`` says which
    stimulus each belongs to. Each draw splits every group's replicates in two,
    pools each half, and correlates the halves per dimension; the mean is
    Spearman-Brown corrected from half-length back to the full pool, because
    the quantity of interest is the reliability of the pooled space actually
    used as a target, not of half of it.

    Groups with a single replicate cannot be split and are excluded rather than
    silently counted as perfectly reliable; the count is returned. Replicate
    rows with a NaN are dropped first, so a group counts its finite replicates;
    an infinite value is refused.
    """
    A = _as_2d(X, "X")
    g = np.asarray(groups)
    if g.shape[0] != A.shape[0]:
        raise SpaceError(
            f"'groups' has {g.shape[0]} entries for {A.shape[0]} rows of X. "
            "Pass the unpooled replicate rows with one group label each."
        )
    # NaN rows are dropped, not propagated (module docstring): one NaN replicate
    # would otherwise make its group's half-mean NaN and the reliability with it.
    finite = ~np.isnan(A).any(axis=1)
    A, g = A[finite], g[finite]
    _refuse_inf(A, "X")
    labels = pd.unique(g)
    order = {lab: i for i, lab in enumerate(labels)}
    codes, uniques = pd.factorize(g)  # first-appearance order, as pd.unique
    if len(uniques) == len(order) == len(labels) and not pd.isna(labels).any():
        # one stable sort, not one scan of every row per group: rows ascend within a group
        bounds = np.cumsum(np.bincount(codes, minlength=len(labels)))[:-1]
        members = dict(zip(labels, np.split(np.argsort(codes, kind="stable"), bounds)))
    else:  # a missing label (never equal to itself under ==) keeps the per-label scan
        members = {lab: np.flatnonzero(g == lab) for lab in order}
    singletons = [lab for lab, idx in members.items() if len(idx) < 2]
    usable = [lab for lab in order if len(members[lab]) >= 2]
    if len(usable) < 3:
        raise SpaceError(
            f"Only {len(usable)} group(s) have 2+ replicates, so there is "
            "nothing to split. A pooled space needs replicates to have a "
            "reliability at all."
        )

    rng = np.random.RandomState(random_state)
    per_split: list[float] = []
    for _ in range(n_splits):
        # dimension-major, so each dimension's half-pools are one contiguous row
        left = np.empty((A.shape[1], len(usable)))
        right = np.empty_like(left)
        for row, lab in enumerate(usable):
            idx = members[lab].copy()
            rng.shuffle(idx)
            half = len(idx) // 2
            left[:, row] = A[idx[:half]].mean(axis=0)
            right[:, row] = A[idx[half:]].mean(axis=0)
        # _pearson per dimension, with the centring done for all dimensions at once
        left -= left.mean(axis=1, keepdims=True)
        right -= right.mean(axis=1, keepdims=True)
        rs = []
        for a, b in zip(left, right):
            denom = np.sqrt(a @ a) * np.sqrt(b @ b)
            rs.append(0.0 if denom == 0 else float(a @ b / denom))
        per_split.append(float(np.mean(rs)))

    half_r = float(np.mean(per_split))
    # Spearman-Brown from half-length to full length
    corrected = 2.0 * half_r / (1.0 + half_r) if half_r > -1.0 else 0.0
    return ReliabilityResult(
        reliability=float(np.clip(corrected, 0.0, 1.0)),
        half_correlation=half_r,
        per_split=per_split,
        n_groups=len(usable),
        n_singleton=len(singletons),
        n_splits=n_splits,
    )


# --------------------------------------------------------------------------
# CKA (symmetric)
# --------------------------------------------------------------------------


def linear_cka(X, Y) -> float:
    """Linear Centered Kernel Alignment in its efficient feature-space form.

    Invariant to orthogonal rotation and isotropic scaling of either space,
    which is what makes it comparable across spaces of unequal width.
    """
    A, B, _, _ = _align(X, Y)
    A, B = _column_center(A), _column_center(B)
    if _linear_cka_gram_form(A.shape[0], A.shape[1], B.shape[1]):
        # fewer rows than columns: the same three Frobenius terms from the n x n
        # Grams, since ||B'A||^2 = tr(AA' BB') and ||A'A|| = ||AA'||
        Ka, Kb = A @ A.T, B @ B.T
        cross = (Ka * Kb).sum()
        denom = np.linalg.norm(Ka, ord="fro") * np.linalg.norm(Kb, ord="fro")
        return 0.0 if denom == 0 else float(cross / denom)
    return _linear_cka_feature_form(A, B, _linear_self_term(A), _linear_self_term(B))


def _linear_cka_gram_form(n: int, da: int, db: int) -> bool:
    """Whether the n x n Gram form of linear CKA is cheaper than the d x d one."""
    return n * (da + db) < da * db + da * da + db * db


def _linear_self_term(A: np.ndarray) -> float:
    """``||A'A||_F`` of a column-centred space: its side of the feature-space denominator."""
    return np.linalg.norm(A.T @ A, ord="fro")


def _linear_cka_feature_form(A: np.ndarray, B: np.ndarray, self_a: float, self_b: float) -> float:
    """Feature-space linear CKA of centred ``A``, ``B`` from their self terms."""
    cross = np.linalg.norm(B.T @ A, ord="fro") ** 2
    denom = self_a * self_b
    return 0.0 if denom == 0 else float(cross / denom)


def _rbf_gram(A: np.ndarray, gamma: float | None) -> np.ndarray:
    sq = (
        (A**2).sum(axis=1)[:, None]
        + (A**2).sum(axis=1)[None, :]
        - 2.0 * (A @ A.T)
    )
    sq = np.clip(sq, 0.0, None)
    if gamma is None:  # median heuristic
        med = np.median(_offdiag(sq))
        gamma = 1.0 / med if med > 0 else 1.0
    return np.exp(-gamma * sq)


def _center_gram(K: np.ndarray) -> np.ndarray:
    """``H K H`` with ``H = I - 11'/n``, by row and column means: O(n^2), not two O(n^3) products."""
    return K - K.mean(axis=1, keepdims=True) - K.mean(axis=0, keepdims=True) + K.mean()


def rbf_cka(X, Y, *, gamma: float | None = None) -> float:
    """RBF-kernel CKA with a median-distance bandwidth by default.

    A space whose RBF Gram is numerically constant (identical rows, or
    distances that vanish against the bandwidth) has no kernel variance and
    reads 0.0, as a constant space does under linear CKA.
    """
    A, B, _, _ = _align(X, Y)
    return _rbf_cka_from_sides(_rbf_side(A, gamma), _rbf_side(B, gamma))


def _rbf_side(A: np.ndarray, gamma: float | None) -> tuple[np.ndarray, float]:
    """One space's half of :func:`rbf_cka`: its centred Gram and that Gram's norm."""
    Kc = _center_gram(_rbf_gram(A, gamma))
    return Kc, np.linalg.norm(Kc, ord="fro")


def _rbf_cka_from_sides(a: tuple[np.ndarray, float], b: tuple[np.ndarray, float]) -> float:
    denom = a[1] * b[1]
    return 0.0 if denom == 0 else float((a[0] * b[0]).sum() / denom)


def cka(X, Y, *, kernel: Literal["linear", "rbf"] = "linear", gamma=None) -> float:
    if kernel == "linear":
        return linear_cka(X, Y)
    if kernel == "rbf":
        return rbf_cka(X, Y, gamma=gamma)
    raise SpaceError(f"Unknown CKA kernel '{kernel}'. Available: linear, rbf.")


# --------------------------------------------------------------------------
# second-order RSA (symmetric)
# --------------------------------------------------------------------------


def second_order_rsa(X, Y, *, metric: str = "correlation") -> float:
    """Spearman rho between the two spaces' off-diagonal RDM entries.

    The RDMs are built with psytwill's own first-order metrics, so this
    measure agrees by construction with what ``psytwill matrices`` writes.
    """
    A, B, _, _ = _align(X, Y)
    if A.shape[0] < 3:
        raise SpaceError("Second-order RSA needs at least 3 rows.")
    return _rsa_from_sides(_rsa_side(A, metric), _rsa_side(B, metric))


def _rsa_side(A: np.ndarray, metric: str) -> tuple[np.ndarray, float]:
    """One space's half of :func:`second_order_rsa`: centred off-diagonal RDM ranks and their norm."""
    r = _rank(_offdiag(get_metric(metric).func(A, A)))
    r = r - r.mean()
    return r, np.linalg.norm(r)


def _rsa_from_sides(a: tuple[np.ndarray, float], b: tuple[np.ndarray, float]) -> float:
    """:func:`_pearson` of two sides already centred by :func:`_rsa_side`."""
    denom = a[1] * b[1]
    return 0.0 if denom == 0 else float(a[0] @ b[0] / denom)


# --------------------------------------------------------------------------
# neighbour overlap (symmetric)
# --------------------------------------------------------------------------


def knn_indices(X, *, k: int = DEFAULT_K, metric: str = "cosine") -> np.ndarray:
    """Indices of each row's ``k`` nearest neighbours, nearest first."""
    if k < 1:
        raise SpaceError(f"k must be >= 1 neighbour; got {k}")
    A = _as_2d(X, "X")
    n = A.shape[0]
    if n < 3:
        raise SpaceError("Neighbour overlap needs at least 3 rows.")
    if np.isnan(A).any():
        # a NaN row's distances are all NaN, which sort after the inf diagonal:
        # the row would be listed as its own nearest neighbour
        raise SpaceError(
            "X has NaN rows; drop them first (row indices returned here must "
            "name the rows the caller holds)."
        )
    cfg = get_metric(metric)
    D = cfg.func(A, A)
    if cfg.form == "similarity":  # rank nearest first; in place, so one n x n array is live
        np.negative(D, out=D)
    np.fill_diagonal(D, np.inf)  # never a neighbour of itself
    # The result owns n*k memory, never a view of an n x n array: a cached graph
    # must cost n*k, not n^2 (231 GB across 33 cached spaces at n=29,598).
    return _nearest_first(D, min(k, n - 1))


_KNN_CHUNK_ENTRIES = 1 << 23  # distance entries per selection block (64 MB of indices)


def _nearest_first(D: np.ndarray, k: int) -> np.ndarray:
    """``np.argsort(D, axis=1, kind="stable")[:, :k]``, without sorting or holding n x n indices.

    Each block of rows is partitioned to its ``k`` smallest entries, which are
    then ordered by (value, column), the order a stable sort gives ties. A row
    where ties straddle the cut (more than ``k`` entries at or below the k-th
    value) or a NaN distance makes the partitioned set ambiguous is sorted in
    full, as before, so the result is the same in every case.
    """
    n_rows, n_cols = D.shape
    out = np.empty((n_rows, k), dtype=np.intp)
    step = max(1, _KNN_CHUNK_ENTRIES // max(n_cols, 1))
    for s in range(0, n_rows, step):
        Dc = D[s:s + step]
        part = np.argpartition(Dc, k - 1, axis=1)[:, :k]
        vals = np.take_along_axis(Dc, part, axis=1)
        order = np.lexsort((part, vals), axis=1)
        out[s:s + step] = np.take_along_axis(part, order, axis=1)
        kth = np.take_along_axis(vals, order[:, -1:], axis=1)  # NaN when the row holds one
        for r in np.flatnonzero((Dc <= kth).sum(axis=1) != k):
            out[s + r] = np.argsort(Dc[r], kind="stable")[:k]
    return out


_OVERLAP_CHUNK = 4096  # rows per broadcast block: chunk x k x k bools (6.6 MB at k 40)


def _rows_distinct(nbrs: np.ndarray) -> bool:
    """No row of a neighbour list repeats an index."""
    s = np.sort(nbrs, axis=1)
    return not (s[:, 1:] == s[:, :-1]).any()


def _overlap_from_knn(na: np.ndarray, nb: np.ndarray, *, distinct: bool | None = None) -> float:
    """Mean share of each row's neighbours common to both lists (set intersection).

    Vectorised as an equality count over each row's k x k pairs, which equals
    the set intersection when neither list repeats an index within a row.
    :func:`knn_indices` never does; a caller-supplied list that does takes the
    per-row set path. ``distinct`` skips that check when the caller has made it.
    """
    na, nb = np.asarray(na), np.asarray(nb)
    n, k_eff = na.shape
    if distinct is None:
        distinct = _rows_distinct(na) and _rows_distinct(nb)
    if distinct:
        shared = sum(int((na[s:s + _OVERLAP_CHUNK, :, None] == nb[s:s + _OVERLAP_CHUNK, None, :]).sum())
                     for s in range(0, n, _OVERLAP_CHUNK))
    else:
        shared = sum(len(set(na[i]) & set(nb[i])) for i in range(n))
    return float(shared / (n * k_eff))


def neighbor_overlap(X, Y, *, k: int = DEFAULT_K, metric: str = "cosine") -> float:
    """Mean fraction of each row's k nearest neighbours shared by both spaces.

    Chance is roughly ``k / (n - 1)``; :func:`neighbor_overlap_null` gives the
    calibrated version.
    """
    A, B, _, _ = _align(X, Y)
    return _overlap_from_knn(
        knn_indices(A, k=k, metric=metric), knn_indices(B, k=k, metric=metric)
    )


def neighbor_overlap_null(
    X,
    Y,
    *,
    k: int = DEFAULT_K,
    metric: str = "cosine",
    n_perm: int = 1000,
    block_size: int | None = None,
    random_state: int = 0,
    knn_x: np.ndarray | None = None,
    knn_y: np.ndarray | None = None,
) -> NullResult:
    """Neighbour overlap against a permutation null, without recomputing kNN.

    The generic :func:`permutation_null` re-runs its measure on every permuted
    copy of ``Y``, which for this measure means an O(n^2 d) neighbour search
    per permutation — 1000 permutations x 595 space pairs is not a run anyone
    finishes. But permuting ``Y``'s rows only *relabels* its neighbour graph:
    if row ``i`` takes the data of row ``p(i)``, its neighbours are ``p`` of
    that row's neighbours. So both graphs are built once and the null costs
    O(n k) per permutation.

    ``knn_x`` / ``knn_y`` accept graphs the caller already built — a driver
    comparing 35 spaces would otherwise rebuild each space's graph 34 times.
    They are checked against the surviving row count, because a graph built
    before NaN removal indexes rows that are no longer there.

    Verified against the generic path in the test suite, which is what keeps
    this an optimization rather than a second, subtly different measure.
    """
    _check_n_perm(n_perm)
    A, B, _, _ = _align(X, Y)
    n = A.shape[0]
    na = knn_indices(A, k=k, metric=metric) if knn_x is None else np.asarray(knn_x)
    nb = knn_indices(B, k=k, metric=metric) if knn_y is None else np.asarray(knn_y)
    for graph, side in ((na, "knn_x"), (nb, "knn_y")):
        if graph.shape[0] != n:
            raise SpaceError(
                f"'{side}' has {graph.shape[0]} rows but {n} rows survived NaN "
                "removal, so the cached graph is for a different row set. Pass "
                "the graph built on these same rows, or omit it."
            )
    distinct = _rows_distinct(na) and _rows_distinct(nb)  # relabelling below keeps it
    observed = _overlap_from_knn(na, nb, distinct=distinct)

    rng = np.random.RandomState(random_state)
    inverse = np.empty(n, dtype=int)
    null = []
    for _ in range(n_perm):
        perm = block_permutation(n, rng, block_size)
        # row i of the permuted Y holds original row perm[i]; its neighbours
        # are the original neighbours of perm[i], relabeled into new positions
        inverse[perm] = np.arange(n)
        nb_perm = inverse[nb[perm]]
        null.append(_overlap_from_knn(na, nb_perm, distinct=distinct))

    arr = np.asarray(null)
    return NullResult(
        observed=observed,
        p_value=float((1 + (arr >= observed).sum()) / (n_perm + 1)),
        null_mean=float(arr.mean()),
        null_sd=float(arr.std()),
        n_perm=n_perm,
        block_size=block_size,
        null=null,
    )


# --------------------------------------------------------------------------
# permutation nulls
# --------------------------------------------------------------------------


def block_permutation(n: int, rng: np.random.RandomState, block_size: int | None) -> np.ndarray:
    """Row order for a null: full shuffle, or a shuffle of contiguous blocks.

    ``block_size=None`` destroys all structure, which is correct for
    exchangeable rows (an image set) and wrong for a temporal grid.
    """
    if block_size is None or block_size <= 1:
        return rng.permutation(n)
    starts = np.arange(0, n, block_size)
    blocks = [np.arange(s, min(s + block_size, n)) for s in starts]
    return np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])


def _check_n_perm(n_perm: int) -> None:
    if n_perm < 1:
        raise SpaceError(
            f"n_perm must be >= 1 for a permutation null; got {n_perm}. Skip the "
            "null rather than run it with no permutations."
        )


@dataclass
class NullResult:
    observed: float
    p_value: float
    null_mean: float
    null_sd: float
    n_perm: int
    block_size: int | None
    null: list[float] = field(default_factory=list)


def permutation_null(
    func: Callable[[np.ndarray, np.ndarray], float],
    X,
    Y,
    *,
    n_perm: int = 1000,
    block_size: int | None = None,
    random_state: int = 0,
) -> NullResult:
    """Calibrate any symmetric measure against permuted rows of ``Y``.

    One-sided (greater), with the observed value counted in the numerator —
    so p is never 0 and is bounded below by ``1 / (n_perm + 1)``.
    """
    _check_n_perm(n_perm)
    A, B, _, _ = _align(X, Y)
    rng = np.random.RandomState(random_state)
    observed = float(func(A, B))
    null = [
        float(func(A, B[block_permutation(A.shape[0], rng, block_size)]))
        for _ in range(n_perm)
    ]
    arr = np.asarray(null)
    return NullResult(
        observed=observed,
        p_value=float((1 + (arr >= observed).sum()) / (n_perm + 1)),
        null_mean=float(arr.mean()),
        null_sd=float(arr.std()),
        n_perm=n_perm,
        block_size=block_size,
        null=null,
    )


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------


@dataclass
class MeasureConfig:
    name: str
    func: Callable
    symmetric: bool
    description: str


MEASURE_REGISTRY: dict[str, MeasureConfig] = {
    "ridge": MeasureConfig(
        "ridge", ridge_predictivity, False, "Cross-validated R^2 of X -> Y"
    ),
    "cka_linear": MeasureConfig(
        "cka_linear", linear_cka, True, "Linear Centered Kernel Alignment"
    ),
    "cka_rbf": MeasureConfig(
        "cka_rbf", rbf_cka, True, "RBF Centered Kernel Alignment (median bandwidth)"
    ),
    "rsa": MeasureConfig(
        "rsa", second_order_rsa, True, "Spearman over off-diagonal RDM entries"
    ),
    "neighbor_overlap": MeasureConfig(
        "neighbor_overlap", neighbor_overlap, True, "Shared k-NN fraction"
    ),
}


def get_measure(name: str) -> MeasureConfig:
    if name not in MEASURE_REGISTRY:
        raise SpaceError(
            f"Unknown measure '{name}'. Available: {', '.join(MEASURE_REGISTRY)}."
        )
    return MEASURE_REGISTRY[name]


def applicability(measure: str, d_x: int, d_y: int) -> str | None:
    """Note why a measure's value needs qualifying here, or None if it does not.

    Deliberately advisory rather than an exception. A 1-d space is a perfectly
    good ridge *target*, and CKA/RSA/overlap remain computable on it — they
    just collapse to statements about a single ordering, so a scalar head can
    show near-perfect neighbour overlap with anything monotonically related to
    it. The caller records the note next to the number instead of discovering
    the collapse afterwards.
    """
    cfg = get_measure(measure)
    if cfg.name == "ridge":
        if d_x == 1:
            return "1-d source: predicts at most one direction of the target"
        return None
    if d_x == 1 or d_y == 1:
        return (
            "1-d space: this measure reduces to a statement about a single "
            "ordering, not a geometry"
        )
    return None
