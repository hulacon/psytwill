"""Private-block fits — psytwill-space v0.1 (``psytwill space fit|project|check``).

A private block is a frozen linear map from the concatenation of a block's
member spaces (as the battery emits them, at the native grain) to ``k``
block scores. Fitting is unsupervised; ``k`` is chosen on held-out rows by
one of two criteria (``fit_block(criterion=...)``):

* ``variance_kept`` (the default; psytwill-space 0.3.0 rules 5.1-5.3): every
  non-deferred member keeps >= .80 of its variance in the block's
  reconstruction, in the worst fold, pooled and per corpus, with k read at
  integer resolution; a binding member of whitened rank <= 2 moves to the
  attached tier when the move ships fewer columns;
* ``ridge`` (0.1-0.2.x, kept to rebuild those fits): the feature-space-geometry
  pre-registered subsumption criterion, ridge R^2 (block scores -> space) >=
  ``r2_min`` AND top-``k_nn`` neighbour overlap beating its permutation null
  at ``alpha``.

Pipeline (design on record in the psytwill-space workbench,
``out/space-fit-design.md``):

1. member spaces are aligned on their shared labels;
2. each space is z-scored per column and PCA-whitened to ``ceil(PR)``
   directions (its participation ratio), so every member contributes about
   PR unit-variance directions regardless of its nominal width (the "pr"
   member scaling; see MEMBER_SCALINGS for the variance-keeping "pcs" and the
   z-score-only baseline);
3. PCA on the concatenation gives nested block scores. A member with a
   null in a row is ABSENT from that row -- nothing is ever filled (see the
   NaN policy) -- and the PCA then runs on the pairwise-complete covariance;
4. retention walks a ``k`` schedule and keeps the smallest ``k`` at which
   every member passes the criterion in every outer fold (block map fitted
   on the training rows, the criterion evaluated on the test rows); the
   ridge criterion with ``per_corpus`` scores inside every corpus instead, on
   all of its rows placed out of fold (see :func:`fit_block`);
5. the frozen fit is refitted on all rows at that ``k``.

Private blocks are grain-free: mean pooling commutes with a linear map, so
a block fitted at the native grain projects any pooled table (pool, then
project).
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from psytwill import __version__
from psytwill.compare import (
    DEFAULT_ALPHAS,
    DEFAULT_K,
    _align,
    _check_n_perm,
    knn_indices,
    neighbor_overlap_null,
    ridge_predictivity,
)
from psytwill.exceptions import SpaceError
from psytwill.labels import (BOOKKEEPING, WINDOW_TOKENS, admits, circular_with, needs_windows, parse_select,
                             resolve, select_text)
from psytwill.linalg import thin_svd
from psytwill.placement import EXISTS_TOL as PLACEMENT_EXISTS_TOL
from psytwill.store import SpaceMatrix, align_spaces

DEFAULT_K_SCHEDULE: tuple[int, ...] = (8, 16, 24, 32, 48, 64, 96, 128, 160, 192, 256)
#: Cross-validation folds, an inherited 0.1.0 default carried and declared by
#: psytwill-space 0.3.0 rule 10.4 (DECIDED 2026-11-26): not tuned.
DEFAULT_N_SPLITS = 5
FOLD_DEFAULTS_RULE = "psytwill-space 0.3.0 rule 10.4: 5 folds, grouped where the rows carry groups"
#: Members whitened below this rank are scored with Euclidean neighbours
#: instead of cosine. Cosine similarity in one dimension takes only the
#: values +/-1, so every pair ties and `argsort(kind="stable")` returns the
#: same index list for every row -- a constant graph whose overlap with
#: anything is chance by construction. MEASURED 2026-09-12 on the V block:
#: rank-1 members produced 21 distinct neighbour sets across 5,000 rows
#: (99.6 %% sharing one), rank 2 produced 576 (88.5 %% sharing one), and
#: every member of rank >= 4 produced 5,000 of 5,000. Euclidean restores a
#: well-ordered graph for those members and leaves non-degenerate ones
#: essentially unchanged.
EUCLIDEAN_RANK_BELOW: int = 3


def metric_for_rank(rank: int) -> str:
    """Neighbour metric for a member whitened to ``rank`` directions."""
    return "euclidean" if int(rank) < EUCLIDEAN_RANK_BELOW else "cosine"


#: MEMBER SPLITS (DECIDED 2026-09-24, Ben). A battery model whose columns are
#: defined on very different row sets is fitted as several members, one per
#: definedness pattern, so "absent unless complete" does not discard the
#: always-defined columns wherever the gated ones are undefined. The battery
#: pin is unchanged: the split is consumer-side, and a member named after the
#: model itself still loads whole, so a fit written before the split projects
#: as it was fitted.
#:
#: faces: count and the two areas are defined on every image; the two
#: configuration distances need one and two faces, and stay together (Ben).
#: MEASURED on V_v0.4: kept whole, faces was present on 1,735 of 72,000 NSD
#: rows, so the count/area values of the other 70,265 images never entered V,
#: and the member sat below the row count at which the pairwise block
#: covariance holds (mmmdata-agents psytwill-space log, 2026-09-24).
#:
#: pose: the count is defined on every frame, three columns need a person whose
#: facing is defined, and four need a pair.
MEMBER_SPLITS: dict[str, dict[str, tuple[str, ...]]] = {
    "faces": {
        "faces_extent": ("faces_count", "faces_max_area", "faces_total_area"),
        "faces_layout": ("faces_center_dist", "faces_mutual_dist"),
    },
    "pose": {
        "pose_people": ("pose_count",),
        "pose_person": ("pose_body_visible", "pose_nearest_distance", "pose_facing_camera"),
        "pose_pair": ("pose_pair_distance", "pose_pair_depth_gap", "pose_pair_facing", "pose_facing_max"),
    },
}


def member_source(member: str) -> tuple[str, tuple[str, ...] | None]:
    """(model, columns) a member is read from; columns None means the whole model."""
    for model, parts in MEMBER_SPLITS.items():
        if member in parts:
            return model, parts[member]
    return member, None


def resolve_member_windows(members: Sequence[str],
                           declared: dict[str, set[float]] | None = None) -> dict[str, dict]:
    """``{member: {"window_sec", "window_source"}}`` from the model-level declarations.

    This is the pre-1.4 route, kept for inputs without window labels: the
    producers' model-level ``window_sec`` (``declared``, model -> values, as
    :func:`psytwill.features.group_window_sec` reads them), else the battery
    registry's pin (seconds or ``"grid"``), else ``"undeclared"``. A registry
    entry with no pin is undeclared, never "no window" (Contract B 1.4,
    2026-11-08). Columns with Contract B 1.4 window labels supersede this
    after the fit (:func:`label_windows`). Refused: inputs declaring two
    windows for one model, or a declaration contradicting the registry.
    """
    from psytwill.battery import pinned_model

    declared = declared or {}
    out = {}
    for m in members:
        model = member_source(m)[0]
        vals = declared.get(model, set())
        pinned = pinned_model(model)
        pin = None if pinned is None else pinned.window_sec
        if len(vals) > 1:
            raise SpaceError(f"member {m!r}: its inputs declare windows {sorted(vals)} s for {model!r}; "
                             "a member's rows must all see one window")
        if vals:
            (w,) = vals
            if pin is not None and pin != w:
                raise SpaceError(f"member {m!r}: the inputs declare window_sec {w} for {model!r} but the "
                                 f"battery registry pins {pin}; fix whichever is wrong")
            out[m] = {"window_sec": w, "window_source": "sidecar"}
        elif pin is not None:
            out[m] = {"window_sec": pin, "window_source": "battery"}
        else:
            out[m] = {"window_sec": None, "window_source": "undeclared"}
    return out


def label_windows(columns: dict[str, dict] | None, fallback: dict | None = None) -> dict | None:
    """A member's window summary from its resolved per-column labels (Contract B 1.4).

    ``columns`` is ``{column: resolved labels}`` for the columns that entered
    the fit. Returns None when the member is unlabelled or no column carries
    a window label (the caller keeps the model-level route). Otherwise:

    - ``window_sec``: the member's longest window -- the largest number of
      seconds if any column has one, else "event" if any column is
      event-extent, else "grid";
    - ``window_align``: the numeric columns' alignment ("mixed" if they differ);
    - ``window_columns``: counts of grid / event / windowed columns;
    - ``window_undeclared_columns``: columns with no window label (the member
      is then ``window_source: "undeclared"``);
    - ``window_source``: "labels" | "undeclared".

    A model-level declaration in ``fallback`` (sidecar or registry) must agree
    with the labels where both speak: a number equal to the shared number of
    a member whose columns all have it, or "grid" ("event") for an all-grid
    (all-event) member.
    """
    if not columns:
        return None
    wins = {c: e.get("window_sec") for c, e in columns.items()}
    if all(w is None for w in wins.values()):
        return None
    undeclared = sorted(c for c, w in wins.items() if w is None)
    nums = [float(w) for w in wins.values() if w is not None and w not in WINDOW_TOKENS]
    n_event = sum(w == "event" for w in wins.values())
    n_grid = sum(w == "grid" for w in wins.values())
    aligns = {columns[c].get("window_align") for c, w in wins.items() if w is not None and w not in WINDOW_TOKENS}
    longest = max(nums) if nums else ("event" if n_event else "grid")
    out = {"window_sec": longest,
           "window_align": (aligns.pop() if len(aligns) == 1 else "mixed") if nums else None,
           "window_columns": {"grid": n_grid, "event": n_event, "windowed": len(nums)},
           "window_undeclared_columns": undeclared,
           "window_source": "undeclared" if undeclared else "labels"}
    fb = (fallback or {}).get("window_sec")
    if fb is not None and not undeclared:
        shared = (longest if len(set(nums)) == 1 and len(nums) == len(wins) else
                  "grid" if n_grid == len(wins) else "event" if n_event == len(wins) else None)
        if shared is None or not (fb == shared or (not isinstance(fb, str) and not isinstance(shared, str)
                                                    and abs(float(fb) - float(shared)) < 1e-9)):
            raise SpaceError(f"window labels ({out['window_columns']}, longest {longest}) contradict the "
                             f"{(fallback or {}).get('window_source')} window_sec {fb}; fix whichever is wrong")
    return out


def split_members(models: Sequence[str]) -> list[str]:
    """``models`` with each split model replaced by its members, in order."""
    out: list[str] = []
    for m in models:
        out.extend(MEMBER_SPLITS[m] if m in MEMBER_SPLITS else [m])
    return out


# 1.6: curve rows carry `corpus` ("all" = the pooled fold); a per-corpus fit
# adds one row per corpus and `per_member[m]["per_corpus"]`.
# 1.7: `corpus_weights` (None, or the scheme and per-corpus row counts the
# whiteners and block covariance were weighted by).
# 1.8: a per-corpus row is ONE out-of-fold score per corpus (`fold` =
# OOF_FOLD), not one per test fold; `per_member[m]["per_corpus"][c]` holds
# n_rows/r2/overlap/overlap_p/passed; `criterion.corpus_scoring` and
# `criterion.fold_frame_r2` record how the fold scores were pooled.
# 1.9: a member too thin to score on a table (see MIN_ROWS_PER_K) gets a row
# with `passed` = None and the reason in `unscoreable`; curve rows carry
# `n_groups`; `criterion.scoreable` records the floor; per-corpus entries
# carry `unscoreable`, and `passed_all_folds` is None when no deciding row
# could be scored.
# 1.10: curve rows carry `spread` (the member's variance on the scored rows in
# its fit-time whitened coordinates); a member below MIN_SPREAD is
# unscoreable; `criterion.scoreable` adds `min_spread`.
# 1.11: `min_support` and `per_member[m]["low_support_columns"]` (columns
# dropped before whitening because too few fit rows leave their most common
# value; see MIN_SUPPORT).
# 1.12: `member_scaling` ("pr" | "zscore"), `fixed_k`, `criterion_scored` and
# `like` (the manifest a variant copied its settings from). Absent = "pr",
# walked k, scored, no source. With `criterion_scored` false the subsumption
# fields are null, not false.
# 1.13: `member_scaling` adds "pcs" (each member's top-ceil(PR) PCs kept at
# their own variance, not whitened); the weights carry `w::<member>::eigenvalues`
# for "pr" and "pcs" members, so either scaling's coordinates can be read from
# one fit (absent = a "pr" fit, whose eigenvalues are 1/scales^2). The spread
# floor reads the member in whitened coordinates whatever its scaling.
# 1.14: `per_member[m]["window_sec"]` and `["window_source"]` ("sidecar" |
# "battery" | "undeclared"): the context window each member's rows see
# (DECIDED 2026-10-10, psytwill-space 0.2.0: each member's window declared in
# its manifest; see :func:`resolve_member_windows`).
# 1.15: `outside_targets` + `per_target` -- spaces scored by the block at k
# without being part of it (leave-one-member-out coverage and the admission
# screen; DECIDED 2026-10-12, psytwill-space 0.2.0 step 1); curve rows carry
# `role` ("member" | "target"). A fit with no targets differs from 1.14 only
# by the two empty keys and the `role` column.
# 1.16: Contract B 1.2 labels. `selection` (null, or the `--select` expression,
# its clauses and the members it left with no column); per member `labelled`,
# `checkpoint`, `labels` ({column: resolved labels} for the columns that
# entered the fit, null when unlabelled), `bookkeeping_columns` (never swept
# in), `deselected_columns` and `circular_with` ({column: [members whose
# checkpoint the column is derived_from]}); per target `labelled` and
# `bookkeeping_columns`. Older manifests load unchanged (no labels).
# 1.17: Contract B 1.4 window labels. Per member
# `window_sec` is the longest window over the columns in the fit (seconds,
# "grid" or "event"), with `window_align`, `window_columns` ({grid, event,
# windowed} counts) and `window_undeclared_columns`; `window_source` gains
# "labels". A registry entry with no pin now resolves to "undeclared" (before
# 1.17 it read "battery" with window_sec null, which a release took as "no
# window"); the registry pins "grid" explicitly where every column is.
# 1.18: item masks (:mod:`psytwill.windows`). Top-level `item_masks` ({hop,
# segments_units_per_table: {table: n units | null}}); per member
# `item_masked_rows`, the rows it is absent from because a column it kept read
# a window across two items of a packed unit. Rows are never dropped for it.
# 1.19: `target_rows` ({mode, rows_absent}). mode "narrow" (the default, as
# before): the fit's rows are those every member AND target hold. mode
# "block": the fit's rows are the members' alone; a target is absent from a
# block row its tables do not hold, or on which it is undefinable, so a
# candidate extracted on part of a mix is scored on its own rows against the
# unchanged block (the admission screen's case). `rows_absent` counts both.
# 1.20: `declarations` (list of strings, `space fit --declare`): statements about
# the block's inputs or domain recorded verbatim (a fit-vs-projection mismatch, a
# register out of the block's domain). Empty when none; older manifests lack it.
# 1.21: `corpus_weights` adds `exponent` (0 for "equal") and `corpus_shares`
# (each corpus's share of the total row weight); scheme "tempered" (n_c ** 0.3,
# psytwill-space 0.3.0 rule 2.6). `fold_defaults` declares the inherited fold
# defaults and whether the fit kept them (rule 10.4).
# 1.22: `row_cache` (`space fit --row-cache`, rule 10.2): the cache dir, its
# version and environment key, each input table's content sha256, and the
# hit / miss / rebuilt tally. None when the fit read its tables directly.
# 1.23: the variance-kept criterion (psytwill-space 0.3.0 rules 5.1-5.3, 5.7) is
# the default. `criterion.name` ("variance_kept" | "ridge"; absent before 1.23 =
# ridge) with the rule's parameters; curve rows carry `criterion`, `walk`,
# `status`, `var_ratio`, `var_kept`; per member `var_kept_worst` (+ cell),
# `var_kept_per_fold`, `low_variance_cells`, `per_corpus` and no ridge fields.
# Top level: `members_declared`, `attached_given`, `auto_attached` (rule 5.3
# moves kept, each with its k cost; `auto_attach_not_kept`: later moves that
# bought no k), `binding` (the member that sets k, k with and without it) and
# `k_walks` (one per walk, `kept` marking the block's; empty for a ridge fit).
# 1.24: `placement` (psytwill-space 0.3.0 rule 5.4, :mod:`psytwill.placement`):
# the gates and each member's gates (battery 0.5, or given), and per gate class
# its present / absent members, rank sum, `k_prime_exists`, `k_prime_stable`
# (cond(V[present, :k]) <= `cond_max`, cond = max(s_max / s_min, 1 / s_min);
# 1.24 manifests from psytwill <= 0.81 read s_max / s_min, and existence
# relative to s_max) and the conds; under variance kept, `keeps` ({member: worst var kept at the class's k'}). `census`: the fit rows
# per class, pooled and per corpus, and every undeclared presence pattern with
# its own k'. Older manifests lack it; `placement_contract(fit.map, fit.k)`
# recomputes the data-free part.
# 1.25: outside targets under variance kept (psytwill-space 0.3.0 rule 6.4,
# the membership pass's coverage read): `per_target[t]` carries the
# variance-kept summary (`var_kept_worst`, per fold, per corpus) of an OLS
# map from the block's scores at k, with `covered` and `estimator`; curve rows
# with `role` "target". `fixed_k_capped` ({asked, used}, else null): a
# `fixed_k` above the concatenation's rank lowered to it (`cap_fixed_k`).
# 1.26: `placement.census.classes` holds `none` (rows with no member present)
# when every member is gated: the declared gates reach that pattern, so it is
# no longer listed as undeclared (`psytwill.placement.none_declared`, read
# from `member_gates`, so older manifests read the same at the card).
# 1.27: k at integer resolution (rule 5.1; `criterion.k_resolution`, "schedule"
# for the step-resolution walk) and rule 5.3's net-width rule
# (`criterion.attach_rule`): each `k_walks` entry has `shipped_width` (k plus
# the columns its moves attach), the block is the walk with the least, and
# `binding` and each move carry the member's `width` (columns) and `net_gain`;
# `binding.material` says whether moving the binder would ship fewer columns.
SPACE_SCHEMA_VERSION = "1.27"
TARGET_ROW_MODES = ("narrow", "block")
WINDOW_SOURCES = ("sidecar", "battery", "undeclared")

#: `fold` of a curve row scored on every fold's test rows at once, each row
#: placed by the fold map that did not see it (see :func:`fit_block`).
OOF_FOLD = -1


# --------------------------------------------------------------------------
# per-space whitening
# --------------------------------------------------------------------------


@dataclass
class SpaceWhitener:
    """Center, scale and PCA-whiten one member space to ``rank`` directions."""

    name: str
    features: list[str]
    mean: np.ndarray
    std: np.ndarray
    components: np.ndarray  # (rank, dim)
    scales: np.ndarray  # (rank,) 1/sqrt(eigenvalue)
    participation_ratio: float
    #: LEGACY (space schema <= 1.3 only): feature -> raw sentinel fill for
    #: `undefined` columns. Kept so a fit written before masking projects
    #: exactly as it was fitted; a new fit never sets it (see the NaN policy)
    structural_fill: dict = field(default_factory=dict)
    #: columns declared `undefinable`: a row holding NaN in one is not projected
    undefinable: list = field(default_factory=list)
    #: one of MEMBER_SCALINGS: how `transform` scales the member's directions
    scaling: str = "pr"
    #: (rank,) variance of each direction on the fit rows; None for "zscore"
    #: (no rotation, so no per-direction variance to keep)
    eigenvalues: np.ndarray | None = None

    @property
    def rank(self) -> int:
        return int(self.components.shape[0])

    def whiten(self, X: np.ndarray) -> np.ndarray:
        """Whitened coordinates (unit variance per direction on the fit rows),
        whatever the member's scaling; a "zscore" member returns its z-scores."""
        if self.eigenvalues is None:
            return self.transform(X)
        return self.transform(X) / (self.scales * np.sqrt(self.eigenvalues))

    def rescaled(self, scaling: str) -> "SpaceWhitener":
        """The same member at another scaling: same mean, scale, directions and
        rank; only `scales` changes. "pr" <-> "pcs" only -- a "zscore" member
        kept no rotation, so there is nothing to rescale."""
        if scaling not in ("pr", "pcs") or self.eigenvalues is None:
            raise SpaceError(f"'{self.name}': cannot rescale a {self.scaling!r} member to {scaling!r}; "
                             f"only 'pr' <-> 'pcs' (a member that kept its eigenvalues)")
        scales = 1.0 / np.sqrt(self.eigenvalues) if scaling == "pr" else np.ones(self.rank)
        return replace(self, scaling=scaling, scales=scales)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Whitened coordinates; a row with any NaN comes back all-NaN.

        The member is ABSENT from such a row: nothing is filled or imputed,
        so the row's block position is solved from the members that are
        present (:meth:`BlockMap.scores`).
        """
        X = np.asarray(X, dtype=float)
        if self.structural_fill:
            X = X.copy()
            idx = {f: i for i, f in enumerate(self.features)}
            for f, v in self.structural_fill.items():
                j = idx.get(f)
                if j is not None:
                    col = X[:, j]
                    col[np.isnan(col)] = v
        Z = (X - self.mean) / self.std
        absent = np.isnan(Z).any(axis=1)
        if not absent.any():
            return (Z @ self.components.T) * self.scales
        out = np.full((Z.shape[0], self.rank), np.nan)
        out[~absent] = (Z[~absent] @ self.components.T) * self.scales
        return out


#: How each member is scaled before the block PCA. ``pr`` (psytwill-space):
#: z-score, then PCA-whiten to ceil(PR) unit-variance directions, so every
#: member weighs about its participation ratio whatever its width. ``pcs``:
#: the same ceil(PR) directions kept at their own variance, so a member weighs
#: by how much of its z-scored variance they hold (about its column count) and
#: its strong directions outweigh its weak ones -- the variance-weighted block,
#: from the member geometry "pr" uses (DECIDED 2026-10-10, psytwill-space 0.2.0:
#: member PCs stored unscaled). ``zscore``: z-score only, so a member weighs by
#: its column count and correlations -- the structure-free baseline the
#: benchmark panel compares against (B0); it differs from ``pcs`` only by the
#: directions past ceil(PR).
MEMBER_SCALINGS = ("pr", "pcs", "zscore")


def fit_whitener(space: SpaceMatrix, X: np.ndarray, *, rank: int | None = None,
                 rel_tol: float = 1e-8,
                 structural_fill: dict | None = None,
                 weights: np.ndarray | None = None,
                 scaling: str = "pr") -> SpaceWhitener:
    """Fit a whitener on ``X`` (training rows of ``space``).

    ``rank`` defaults to ``ceil(participation_ratio)`` of the training rows,
    capped by the number of non-degenerate directions.

    ``weights`` (one per row, positive) weight the mean, the scale and the
    covariance, so a row of weight 2 counts as two copies of itself. They are
    rescaled to sum to the row count. The eigenvalues are the
    reliability-weighted unbiased covariance's, dividing by ``V1 - V2 / V1``
    over these rows (``V1 = sum(w)``, ``V2 = sum(w^2)``), the estimator
    :func:`fit_block_map` and :func:`_pairwise_block_pca` apply to the block,
    so a whitened direction reads variance 1 under the block's own estimator;
    rows whose effective count ``V1^2 / V2`` is below two are refused. At unit
    weights the term is ``N - 1``. ``None`` runs the unweighted path
    unchanged, dividing by ``N - 1``.

    ``X`` must be complete: the caller passes only the rows where the member
    is present, because an imputed cell would enter the member's geometry as
    if the extractor had measured it.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] < 3:
        raise SpaceError(f"'{space.name}': need at least 3 training rows to whiten.")
    if np.isnan(X).any():
        raise SpaceError(f"'{space.name}': fit_whitener takes complete rows only; "
                         f"{int(np.isnan(X).any(axis=1).sum())} row(s) hold NaN")
    if weights is None:
        # nan-aware reductions kept (no NaN reaches here) so a complete member
        # whitens bit-identically to 0.20.0
        mean = np.nanmean(X, axis=0)
        std = np.nanstd(X, axis=0)
        std = np.where(std > 0, std, 1.0)  # constant columns pass through as zeros
        Z = (X - mean) / std
        # eigendecomposition of the covariance via SVD of Z; PR from the same
        # singular values (one SVD, through thin_svd's gesvd fallback)
        _, s, vt = thin_svd(Z)
        lam = s ** 2
        pr = float(lam.sum() ** 2 / (lam ** 2).sum()) if lam.sum() > 0 else 0.0
    else:
        w = _normalized_weights(weights, X.shape[0])
        mean = (w[:, None] * X).sum(axis=0) / w.sum()
        std = np.sqrt((w[:, None] * (X - mean) ** 2).sum(axis=0) / w.sum())
        std = np.where(std > 0, std, 1.0)
        Z = (X - mean) / std
        _, s, vt = thin_svd(Z * np.sqrt(w)[:, None])
        lam = s ** 2
        pr = float(lam.sum() ** 2 / (lam ** 2).sum()) if lam.sum() > 0 else 0.0
    if weights is None:
        eig = (s ** 2) / max(Z.shape[0] - 1, 1)
    else:
        eig = (s ** 2) / _weighted_bessel(w, f"'{space.name}': the training rows")
    keep = eig > eig[0] * rel_tol if eig.size else np.zeros(0, dtype=bool)
    n_ok = int(keep.sum())
    if n_ok == 0:
        raise SpaceError(f"'{space.name}' is constant on the training rows; nothing to whiten.")
    if scaling == "zscore":
        # identity map on the z-scored columns: no rotation, no rescaling
        dim = Z.shape[1]
        return SpaceWhitener(name=space.name, features=list(space.features), mean=mean, std=std,
                             components=np.eye(dim), scales=np.ones(dim), participation_ratio=pr,
                             structural_fill=dict(structural_fill or {}), scaling="zscore")
    if scaling not in ("pr", "pcs"):
        raise SpaceError(f"unknown member scaling {scaling!r}; use one of {MEMBER_SCALINGS}")
    r = min(n_ok, int(math.ceil(pr))) if rank is None else min(int(rank), n_ok)
    r = max(1, r)
    return SpaceWhitener(
        name=space.name,
        features=list(space.features),
        mean=mean,
        std=std,
        components=vt[:r],
        scales=1.0 / np.sqrt(eig[:r]) if scaling == "pr" else np.ones(r),
        participation_ratio=pr,
        structural_fill=dict(structural_fill or {}),
        scaling=scaling,
        eigenvalues=eig[:r],
    )


def _normalized_weights(weights, n: int) -> np.ndarray:
    w = np.asarray(weights, dtype=float).ravel()
    if w.shape[0] != n:
        raise SpaceError(f"weights must have one entry per row ({w.shape[0]} != {n})")
    if not np.isfinite(w).all() or (w <= 0).any():
        raise SpaceError("weights must be finite and positive")
    return w * (n / w.sum())


def _weighted_bessel(w: np.ndarray, what: str) -> float:
    """``V1 - V2 / V1`` (``V1 = sum(w)``, ``V2 = sum(w^2)``), the denominator of
    the reliability-weighted unbiased covariance; ``N - 1`` at unit weights.
    Refused when the effective count ``V1^2 / V2`` is below two."""
    v1, v2 = w.sum(), (w ** 2).sum()
    if v1 ** 2 / v2 < 2:
        raise SpaceError(f"{what} have effective weighted count {v1 ** 2 / v2:.3g} (< 2), "
                         "so the covariance is unidentifiable")
    return v1 - v2 / v1


CORPUS_WEIGHTINGS = ("equal", "tempered")
#: psytwill-space 0.3.0 rule 2.6 (DECIDED 2026-11-25): corpus c's total weight
#: is n_c ** 0.3 / sum(n ** 0.3) in every block.
TEMPERED_EXPONENT = 0.3


def resolve_weight_exponent(scheme: str, exponent: float | None = None) -> float:
    """The exponent p a scheme gives each corpus's total weight, n_c ** p.

    ``"equal"`` is p = 0 (every corpus the same total) and takes no exponent;
    ``"tempered"`` is :data:`TEMPERED_EXPONENT` unless one is given, strictly
    between 0 (equal) and 1 (natural: every row once, i.e. no weighting).
    """
    if scheme not in CORPUS_WEIGHTINGS:
        raise SpaceError(f"unknown corpus weighting {scheme!r}; have {CORPUS_WEIGHTINGS}")
    if scheme == "equal":
        if exponent not in (None, 0, 0.0):
            raise SpaceError("corpus weighting 'equal' is exponent 0; an exponent needs 'tempered'")
        return 0.0
    p = TEMPERED_EXPONENT if exponent is None else float(exponent)
    if not 0.0 < p < 1.0:
        raise SpaceError(f"a tempered exponent must lie strictly between 0 (equal) and 1 (natural); got {p}")
    return p


def corpus_row_weights(corpora: Sequence, scheme: str = "equal", exponent: float | None = None) -> np.ndarray:
    """Row weights giving corpus c a total weight proportional to n_c ** p.

    A row of corpus c weighs n_c ** (p - 1); see :func:`resolve_weight_exponent`
    for p. ``"equal"`` (p = 0) weights a row by 1 / (its corpus's row count),
    so each corpus contributes equally to the whiteners and the block
    covariance whatever its size. MEASURED 2026-09-28 on L: with captions 46 %
    of the pooled rows, each embedding member's whitener kept the caption-heavy
    directions, and within speech `ebind_text` reached only R^2 0.52 even at
    full rank. Equal weights lifted it to 0.61 for 20 % more whitened
    directions. ``"tempered"`` (p = 0.3) sits between equal and natural, so a
    small corpus is lifted without matching a large one (psytwill-space 0.3.0
    rule 2.6).
    """
    p = resolve_weight_exponent(scheme, exponent)
    c = np.asarray(corpora)
    _, inv, counts = np.unique(c, return_inverse=True, return_counts=True)
    n = counts.astype(float)[np.asarray(inv).ravel()]
    return 1.0 / n if p == 0.0 else n ** (p - 1.0)  # equal: bit-identical to before tempered existed


def corpus_weight_shares(corpora: Sequence, scheme: str = "equal",
                         exponent: float | None = None) -> dict[str, float]:
    """Each corpus's share of the total row weight (sums to 1)."""
    p = resolve_weight_exponent(scheme, exponent)
    names, counts = np.unique(np.asarray(corpora), return_counts=True)
    tot = counts.astype(float) ** p
    return {str(c): float(v) for c, v in zip(names, tot / tot.sum())}


# --------------------------------------------------------------------------
# block map
# --------------------------------------------------------------------------


@dataclass
class BlockMap:
    """Whiteners for every member plus the block PCA over their concatenation.

    A member absent from a row (any NaN in its columns; see the NaN policy)
    contributes an all-NaN block there. The block PCA is then fitted on the
    pairwise-complete covariance of the concatenation (``block_cov`` =
    ``"pairwise"``): each entry uses only the rows where both of its columns
    are present, so no value is filled anywhere. A row's position is the
    least-squares solution over the member blocks it has; a row whose present
    blocks cannot determine ``k`` directions is left unplaced (NaN) at that
    ``k`` rather than given a minimum-norm answer, which would set the
    undetermined directions to the block mean.
    """

    members: list[str]
    whiteners: dict[str, SpaceWhitener]
    block_mean: np.ndarray  # (sum rank,)
    block_components: np.ndarray  # (k_max, sum rank)
    block_eigenvalues: np.ndarray  # (k_max,)
    block_cov: str = "complete"  # "complete" (SVD of all rows) or "pairwise"
    n_negative_eigenvalues: int = 0  # pairwise covariance only; dropped from k_max

    @property
    def k_max(self) -> int:
        return int(self.block_components.shape[0])

    def concat(self, spaces: dict[str, SpaceMatrix], rows: np.ndarray | None = None) -> np.ndarray:
        parts = []
        for m in self.members:
            X = spaces[m].X if rows is None else spaces[m].X[rows]
            parts.append(self.whiteners[m].transform(X))
        return np.concatenate(parts, axis=1)

    def scores_from_concat(self, W: np.ndarray, k: int | None = None) -> np.ndarray:
        """Block scores for an already-concatenated matrix (rows of :meth:`concat`)."""
        if k is not None and int(k) < 0:
            raise SpaceError(f"k {k} must be >= 0")
        k = self.k_max if k is None else min(int(k), self.k_max)
        if k == 0:
            return np.zeros((np.asarray(W).shape[0], 0))
        Wc = np.asarray(W, dtype=float) - self.block_mean
        present = ~np.isnan(Wc)
        if present.all():
            return Wc @ self.block_components[:k].T
        V = self.block_components[:k].T  # (sum rank, k)
        S = np.full((Wc.shape[0], k), np.nan)
        pats, inv = _unique_patterns(present)
        for p, pat in enumerate(pats):
            rows = np.flatnonzero(inv == p)
            if pat.all():
                S[rows] = Wc[rows] @ V
                continue
            Vp = V[pat]
            sv = np.linalg.svd(Vp, compute_uv=False) if Vp.size else np.zeros(0)
            if sv.size < k or sv[-1] <= PLACEMENT_EXISTS_TOL:
                continue  # the present members cannot place this row at k (absolute: V's columns are orthonormal)
            S[rows] = np.linalg.lstsq(Vp, Wc[np.ix_(rows, pat)].T, rcond=None)[0].T
        return S

    def scores(self, spaces: dict[str, SpaceMatrix], rows: np.ndarray | None = None,
               k: int | None = None) -> np.ndarray:
        if k is not None and int(k) < 0:
            raise SpaceError(f"k {k} must be >= 0")
        W = self.concat(spaces, rows)
        if not np.isnan(W).any():  # the 0.20.0 path, bit for bit
            S = (W - self.block_mean) @ self.block_components.T
            return S if k is None else S[:, :k]
        return self.scores_from_concat(W, k)


def _place_all_k(fold_maps: Sequence["BlockMap"], members: Sequence[str], present: Mapping[str, np.ndarray],
                 targets: Sequence[str], k_cap: int, cond_max: float) -> dict:
    """Rule 6.5's guard k: the largest k at which every row a target is scored on is placed, stably.

    Over the rows where any target is present, each presence pattern of the
    block's members gets its stable k' (rule 5.4, cond <= ``cond_max``) on
    every fold map, at most ``k_cap``. The place-all k is the smallest. Rows
    with no member present can't be placed at any k; they are counted, and
    recover nothing, as rule 6.4 scores every unplaced row.
    """
    from psytwill.placement import k_prime

    n = len(next(iter(present.values())))
    rows = np.zeros(n, dtype=bool)
    for t in targets:
        rows |= np.asarray(present[t], dtype=bool)
    P = np.column_stack([np.asarray(present[m], dtype=bool) for m in members])[rows]
    pats, counts = np.unique(P, axis=0, return_counts=True)
    per, no_member = [], 0
    for pat, c in zip(pats, counts):
        on = [m for m, v in zip(members, pat) if v]
        if not on:
            no_member += int(c)
            continue
        ks = min(int(k_prime(fm, on, k_cap, cond_max=cond_max)["k_prime_stable"]) for fm in fold_maps)
        per.append({"absent": [m for m, v in zip(members, pat) if not v], "n_rows": int(c), "k_prime_stable": ks})
    if not per:
        raise SpaceError("place-all k: no row a target is scored on has a block member present")
    per.sort(key=lambda d: (d["k_prime_stable"], -d["n_rows"]))
    if per[0]["k_prime_stable"] < 1:
        raise SpaceError(f"place-all k is 0: rows lacking {per[0]['absent']} ({per[0]['n_rows']}) can't be "
                         "placed stably at any k")
    return {"rule": "place_all (psytwill-space 0.3.0 rule 6.5)", "asked": int(k_cap),
            "used": per[0]["k_prime_stable"], "cond_max": float(cond_max), "binding": per[0],
            "patterns": per, "n_rows": int(rows.sum()), "rows_no_member": no_member}


def _unique_patterns(present: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``np.unique(present, axis=0, return_inverse=True)`` for a 2-D bool matrix, on packed rows.

    Packing each row's bits (big-endian, zero-padded) keeps the rows' order, so
    the patterns come back identical and in the same order; sorting the packed
    rows is ~8x cheaper than sorting one byte per column.
    """
    packed = np.packbits(present, axis=1)
    pats, inv = np.unique(packed, axis=0, return_inverse=True)
    pats = np.unpackbits(pats, axis=1, count=present.shape[1]).astype(bool)
    return pats, np.asarray(inv).ravel()


def member_present(space: SpaceMatrix) -> np.ndarray:
    """Rows where every column of ``space`` is defined (the member is present)."""
    X = np.asarray(space.X, dtype=float)
    return ~np.isnan(X).any(axis=1) if X.size else np.ones(X.shape[0], dtype=bool)


def _pairwise_block_pca(W: np.ndarray, rel_tol: float = 1e-10, weights: np.ndarray | None = None):
    """Mean and PCA of ``W`` from its pairwise-complete covariance.

    With ``weights`` (normalized to sum to the row count) every sum is
    weighted. Each entry is the reliability-weighted unbiased covariance over
    the rows where both of its columns are present,
    ``sum(w x y) / (V1 - V2 / V1)`` with ``V1 = sum(w)`` and ``V2 = sum(w^2)``
    there, which is ``n_both - 1`` at unit weights; a pair whose effective
    count ``V1^2 / V2`` is below two is refused, as an unweighted pair present
    together on fewer than two rows is."""
    present = ~np.isnan(W)
    P = present.astype(float)
    n_both = P.T @ P
    if (n_both < 2).any():
        i, j = np.argwhere(n_both < 2)[0]
        raise SpaceError(f"block columns {i} and {j} are present together in fewer than two rows, "
                         "so their covariance is unidentifiable without filling a value")
    if weights is None:
        cnt = present.sum(axis=0)
        mean = np.where(cnt > 0, np.nansum(W, axis=0) / np.maximum(cnt, 1), 0.0)
        W0 = np.where(present, W - mean, 0.0)
        C = (W0.T @ W0) / (n_both - 1)
    else:
        w = np.asarray(weights, dtype=float)[:, None]
        cnt = (P * w).sum(axis=0)
        mean = np.where(cnt > 0, np.nansum(W * w, axis=0) / np.where(cnt > 0, cnt, 1.0), 0.0)
        W0 = np.where(present, W - mean, 0.0)  # zero where absent, so absent rows add nothing
        w_both = (P * w).T @ P
        w2_both = (P * w * w).T @ P
        n_eff = w_both ** 2 / w2_both
        if (n_eff < 2).any():
            i, j = np.argwhere(n_eff < 2)[0]
            raise SpaceError(f"block columns {i} and {j} are present together on rows whose effective "
                             f"weighted count is {n_eff[i, j]:.3g} (< 2), so their covariance is "
                             "unidentifiable without filling a value")
        C = ((W0 * w).T @ W0) / (w_both - w2_both / w_both)
    eig, vec = np.linalg.eigh(C)
    order = np.argsort(eig)[::-1]
    eig, vec = eig[order], vec[:, order]
    keep = eig > (eig[0] * rel_tol if eig.size and eig[0] > 0 else 0.0)
    return mean, vec[:, keep].T, eig[keep], int((eig < 0).sum())


def fit_block_map(spaces: dict[str, SpaceMatrix], members: Sequence[str], rows: np.ndarray,
                  *, k_max: int | None = None, weights: np.ndarray | None = None,
                  member_scaling: str = "pr", whiteners: dict[str, SpaceWhitener] | None = None) -> BlockMap:
    """Whiteners and block PCA on ``rows``; ``weights`` (one per entry of
    ``rows``) weight both, see :func:`fit_whitener`.

    Weighted, the block covariance is the reliability-weighted unbiased
    estimator whether or not a cell is absent: a fully present block divides
    by ``V1 - V2 / V1`` over all N rows (``V1 = sum(w)``, ``V2 = sum(w^2)``),
    the term :func:`_pairwise_block_pca` applies per co-present pair, and is
    refused when ``V1^2 / V2 < 2``. At unit weights the term is ``N - 1``;
    unweighted, the block divides by ``N - 1``. The member whiteners use the
    same estimator on their own rows (:func:`fit_whitener`), so a direction
    of one member that no other member shares reads eigenvalue 1, weighted or
    not.

    ``whiteners`` reuses members' whiteners already fitted on the same rows,
    weights and scaling (a member's whitener reads only its own columns, so a
    block refitted without one member keeps the others' exactly)."""
    rows = np.asarray(rows)
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        if weights.shape[0] != rows.shape[0]:
            raise SpaceError("weights must have one entry per fitted row")
    given = whiteners or {}
    whiteners = {}
    for m in members:
        if m in given:
            whiteners[m] = given[m]
            continue
        X = np.asarray(spaces[m].X, dtype=float)[rows]
        ok = ~np.isnan(X).any(axis=1)
        whiteners[m] = fit_whitener(spaces[m], X[ok],
                                    weights=None if weights is None else weights[ok],
                                    scaling=member_scaling)
    parts = [whiteners[m].transform(spaces[m].X[rows]) for m in members]
    W = np.concatenate(parts, axis=1)
    w = None if weights is None else _normalized_weights(weights, W.shape[0])
    if not np.isnan(W).any():
        if w is None:
            mean = W.mean(axis=0)
            _, s, vt = thin_svd(W - mean)
            eig = (s ** 2) / max(W.shape[0] - 1, 1)
        else:
            denom = _weighted_bessel(w, "the block's rows")  # the pairwise path's term over all N rows
            mean = (w[:, None] * W).sum(axis=0) / w.sum()
            _, s, vt = thin_svd((W - mean) * np.sqrt(w)[:, None])
            eig = (s ** 2) / denom
        cov, n_neg = "complete", 0
    else:
        mean, vt, eig, n_neg = _pairwise_block_pca(W, weights=w)
        cov = "pairwise"
    kk = vt.shape[0] if k_max is None else min(int(k_max), vt.shape[0])
    return BlockMap(
        members=list(members),
        whiteners=whiteners,
        block_mean=mean,
        block_components=vt[:kk],
        block_eigenvalues=eig[:kk],
        block_cov=cov,
        n_negative_eigenvalues=n_neg,
    )


# --------------------------------------------------------------------------
# NaN policy
# --------------------------------------------------------------------------

DEFAULT_MAX_NAN_FRAC = 0.5

# CONTRACT B 1.1 (DECIDED 2026-09-22, constellation-contracts §4.1): the fit
# acts on what each producer DECLARES a null to mean, and never infers it
# from data. Per member, from its `nulls` map ({column: {"means", "when"}}):
#
#   - a NaN in a column with no entry REFUSES the fit (producer defect; a
#     1.0 input has no entries, so it refuses exactly where a NaN is present);
#   - `undefinable` (positional, e.g. a clip's trailing window): every row
#     where any member holds one is dropped from the fit and the criterion,
#     and counted per member;
#   - `undefined` (content, e.g. no voice): MASKED -- the member is absent
#     from every row where it holds one (see below);
#   - `missing` (extraction failed, e.g. OOV): columns null in more than
#     max_nan_frac of rows are dropped, then MASKED like `undefined`.
#
# MASKING (DECIDED 2026-09-24, Ben: "we should not create new values not
# provided by the extractors themselves"; space schema 1.4). No consumer
# value is ever written into a member: no sentinel, no mean or median, no
# zero after centring (which is the mean). A member is PRESENT in a row only
# when every one of its cells is defined ("absent unless complete", chosen
# over least-squares from the defined cells, which re-imputes in score
# space, and over splitting members). Consequences, all measured on
# defined data only:
#   - each whitener is fitted on the member's complete training rows;
#   - the block PCA uses the pairwise-complete covariance of the
#     concatenation (`_pairwise_block_pca`); with no absence anywhere the
#     0.20.0 SVD path runs unchanged;
#   - a row's block position is least squares over its present members, and
#     a row they cannot place at k is left out at that k and counted;
#   - each member's criterion (R^2 target, neighbour graph) runs on the rows
#     where it is present and the row is placed, and the counts are recorded.
# The sentinel this replaced (2026-09-13 .. 2026-09-23) made the block
# "reconstruct" psytwill's own constant: MEASURED on A_v0.2, `pitch` passed
# at k=48 because unvoiced frames all held -3 z, which voicing predicts.
#
# The per-corpus null-contrast detector below survives only as a WARNING on
# columns declared `missing` whose nulls look gated. It no longer changes a
# fit: in its first real use it missed three gated columns (graded or rare
# gates), which is why the decision moved to the producer.
NULL_KINDS = ("undefined", "undefinable", "missing")


def null_kinds(nulls: dict | None) -> dict[str, str]:
    """``{column: kind}`` from a Contract B ``nulls`` map (None -> {})."""
    out: dict[str, str] = {}
    for col, entry in (nulls or {}).items():
        kind = entry.get("means") if isinstance(entry, dict) else None
        if kind not in NULL_KINDS:
            raise SpaceError(f"nulls entry for {col!r} has means={kind!r}; expected one of {NULL_KINDS}")
        out[col] = kind
    return out


def undeclared_nan_columns(space: SpaceMatrix, kinds: dict[str, str]) -> list[str]:
    X = np.asarray(space.X, dtype=float)
    has_nan = np.isnan(X).any(axis=0) if X.size else np.zeros(len(space.features), bool)
    return [f for f, h in zip(space.features, has_nan) if h and f not in kinds]


def undefinable_rows(spaces: dict[str, SpaceMatrix], kinds: dict[str, dict[str, str]]) -> dict[str, np.ndarray]:
    """Per member, a row mask of NaN in any of its ``undefinable`` columns (aligned rows)."""
    out = {}
    for m, sp in spaces.items():
        cols = [i for i, f in enumerate(sp.features) if kinds.get(m, {}).get(f) == "undefinable"]
        if cols:
            out[m] = np.isnan(np.asarray(sp.X, dtype=float)[:, cols]).any(axis=1)
    return out


def _take_rows(space: SpaceMatrix, keep: np.ndarray) -> SpaceMatrix:
    return SpaceMatrix(name=space.name, labels=[lab for lab, k in zip(space.labels, keep) if k],
                       X=np.asarray(space.X, dtype=float)[keep], features=list(space.features),
                       modality=space.modality, extractor=space.extractor,
                       n_replicates=space.n_replicates)

# HISTORY (superseded 2026-09-23 by the Contract B 1.1 section above, and the
# fill itself by MASKING on 2026-09-24; the fill helpers below survive only so
# a schema <= 1.3 fit projects as it was fitted, and the detector only as a
# warning). Structurally-conditional columns (DECIDED 2026-09-13,
# psytwill-space workbench): some columns have *no value* when their condition is absent --
# a formant frequency on a frame with no voice, a mean turn duration in
# instrumental music. The extractors encode this correctly (null, where a
# genuine absence-of-events is 0), and mean-imputing those nulls fabricates
# a mid-range measurement on every such frame. The rule:
#
# 1. DETECT the conditional set from the data, per column, by per-corpus
#    contrast: null in > STRUCTURAL_NULL_HIGH of one corpus's rows and
#    < STRUCTURAL_NULL_LOW of another's. The split is bimodal (measured
#    2026-09-13 across eight corpora: 0-2 of 1,635 columns in the 0.1-0.9
#    band), so the thresholds are not delicate. A hardcoded column list
#    would go stale silently when an extractor changes.
# 2. FILL those entries with one frozen constant per column, placed at
#    STRUCTURAL_FILL_Z defined-entry standard deviations below the
#    defined-entry mean. "Undefined" becomes a single point outside the
#    bulk of the measured values -- a label, not a measurement -- so the
#    member represents "no value here" as a direction instead of
#    inheriting a fabricated mean. The whitener re-standardizes over the
#    filled matrix, so the sentinel's magnitude does not dominate variance.
#    The gate itself is already visible to the block through columns that
#    are always defined (the rule adds no columns).
#
# Filled (`undefined`) columns are exempt from the max_nan_frac drop by
# construction: the fill runs first.
STRUCTURAL_NULL_HIGH = 0.9
STRUCTURAL_NULL_LOW = 0.2
STRUCTURAL_FILL_Z = -3.0


def detect_structural_columns(space: SpaceMatrix, corpora: Sequence, *,
                              high: float = STRUCTURAL_NULL_HIGH,
                              low: float = STRUCTURAL_NULL_LOW) -> list[str]:
    """Columns whose null fraction is > ``high`` in some corpus and < ``low``
    in another. Returns [] when fewer than two corpora are represented."""
    X = np.asarray(space.X, dtype=float)
    g = np.asarray(corpora)
    if len(g) != X.shape[0]:
        raise SpaceError(f"'{space.name}': corpora must have one entry per row "
                         f"({len(g)} != {X.shape[0]})")
    keys = np.unique(g)
    if keys.size < 2:
        return []
    frac = np.stack([np.isnan(X[g == c]).mean(axis=0) for c in keys])
    hit = (frac.max(axis=0) > high) & (frac.min(axis=0) < low)
    return [f for f, h in zip(space.features, hit) if h]


def structural_fill_values(space: SpaceMatrix, columns: Sequence[str], *,
                           fill_z: float = STRUCTURAL_FILL_Z) -> dict[str, float]:
    """Frozen raw fill value per column: defined-entry mean + ``fill_z`` sd."""
    X = np.asarray(space.X, dtype=float)
    idx = {f: i for i, f in enumerate(space.features)}
    out: dict[str, float] = {}
    for f in columns:
        col = X[:, idx[f]]
        mean = float(np.nanmean(col)) if np.isfinite(col).any() else 0.0
        std = float(np.nanstd(col))
        out[f] = mean + fill_z * (std if std > 0 else 1.0)
    return out


def apply_structural_fill(space: SpaceMatrix, fills: dict | None) -> SpaceMatrix:
    """Replace nulls in the named columns with their frozen fill values."""
    if not fills:
        return space
    X = np.asarray(space.X, dtype=float).copy()
    idx = {f: i for i, f in enumerate(space.features)}
    for f, v in fills.items():
        j = idx.get(f)
        if j is not None:
            col = X[:, j]
            col[np.isnan(col)] = v
    return SpaceMatrix(name=space.name, labels=list(space.labels), X=X,
                       features=list(space.features), modality=space.modality,
                       extractor=space.extractor, n_replicates=space.n_replicates)


def prepare_member(space: SpaceMatrix, *, max_nan_frac: float = DEFAULT_MAX_NAN_FRAC,
                   exempt: Sequence[str] = ()) -> tuple[SpaceMatrix, list[str]]:
    """Drop columns null in more than ``max_nan_frac`` of rows, except ``exempt``.

    ``fit_block`` exempts the columns declared `undefined`: their nulls are
    content (no voice, no face), so the column is kept and the member is
    absent from those rows; the drop is the `missing` policy only.

    A feature that exists only for a minority of stimuli (``faces_mutual_dist``
    needs two faces; 98 % of NSD images have fewer) would otherwise force the
    whole member onto that minority. Gaps in the kept columns are never
    filled: the member is absent from those rows (see the NaN policy).
    """
    X = np.asarray(space.X, dtype=float)
    frac = np.isnan(X).mean(axis=0) if X.size else np.zeros(X.shape[1])
    keep = (frac <= max_nan_frac) | np.isin(np.asarray(space.features), list(exempt))
    dropped = [f for f, k in zip(space.features, keep) if not k]
    if not dropped:
        return space, []
    if not keep.any():
        raise SpaceError(f"'{space.name}': every column is undefined in more than {max_nan_frac:.0%} of rows")
    out = SpaceMatrix(name=space.name, labels=list(space.labels), X=X[:, keep],
                      features=[f for f, k in zip(space.features, keep) if k],
                      modality=space.modality, extractor=space.extractor, n_replicates=space.n_replicates)
    return out, dropped


# MINIMUM SUPPORT (DECIDED 2026-10-01, Ben). A column whose fit rows almost
# all hold one value (a detector class that fires on one image) gets its
# standardization scale from those few rows, and a new table that hits it
# lands far outside anything the block was fit on. MEASURED on V_v0.6:
# `yolo_hair_drier` is nonzero on 1 of 72,000 NSD images (SD 0.0037), so one
# friends frame with a hair dryer sat at z = 268 and alone held 81 % of
# resmem's held-out residual (friends 5/14 -> 13/14 without that row). Support
# is the number of defined fit rows that differ from the column's most common
# value: a count or binary column's nonzero rows, ~n for a continuous one. On
# NSD the next lowest V column is `yolo_toaster` at 56, then 293; 10 sits in
# that gap. The column is DROPPED (recorded in the manifest), never clipped or
# rescaled: a dropped column is ignored by name on every later table.
MIN_SUPPORT = 10


def column_support(space: SpaceMatrix) -> np.ndarray:
    """Per column, the defined rows that differ from its most common value."""
    X = np.asarray(space.X, dtype=float)
    out = np.zeros(X.shape[1], dtype=int)
    for j in range(X.shape[1]):
        col = X[:, j]
        col = col[np.isfinite(col)]
        if col.size == 0:
            continue
        vals, cnt = np.unique(col, return_counts=True)
        out[j] = int(col.size - cnt.max())
    return out


def drop_low_support(space: SpaceMatrix, min_support: int = MIN_SUPPORT) -> tuple[SpaceMatrix, list[str]]:
    """Drop columns with fewer than ``min_support`` rows off their modal value.

    A constant column (support 0) is dropped too; ``fit_whitener`` would
    otherwise pass it through as zeros. ``min_support`` <= 0 keeps everything.
    """
    if min_support <= 0:
        return space, []
    keep = column_support(space) >= min_support
    dropped = [f for f, k in zip(space.features, keep) if not k]
    if not dropped:
        return space, []
    if not keep.any():
        raise SpaceError(f"'{space.name}': no column reaches the minimum support of {min_support} rows")
    out = SpaceMatrix(name=space.name, labels=list(space.labels), X=np.asarray(space.X, dtype=float)[:, keep],
                      features=[f for f, k in zip(space.features, keep) if k],
                      modality=space.modality, extractor=space.extractor, n_replicates=space.n_replicates)
    return out, dropped


def select_features(space: SpaceMatrix, features: Sequence[str]) -> SpaceMatrix:
    """Restrict ``space`` to ``features`` in that order (a fit's kept columns)."""
    idx = {f: i for i, f in enumerate(space.features)}
    missing = [f for f in features if f not in idx]
    if missing:
        raise SpaceError(f"'{space.name}' lacks {len(missing)} feature(s) the fit needs, e.g. {missing[:3]}")
    take = [idx[f] for f in features]
    return SpaceMatrix(name=space.name, labels=list(space.labels), X=np.asarray(space.X, dtype=float)[:, take],
                      features=list(features), modality=space.modality, extractor=space.extractor,
                      n_replicates=space.n_replicates)


# --------------------------------------------------------------------------
# Contract B 1.2 labels: bookkeeping exclusion and column selection
# --------------------------------------------------------------------------

# BOOKKEEPING (Contract B 1.2): a column whose derivation is `bookkeeping`
# describes the extraction (counts pooled, detector confidence), not the
# stimulus, and never enters a block -- as a member or as a target. The fit
# drops it by name before anything else and records it per member; projection
# and check select the fit's recorded columns by name, so a frozen fit is
# never affected by labels a table gains later. The loader's name-based drop
# of unprefixed reserved columns and `_n_pooled` stays where it was: it needs
# no labels.
#
# SELECTION (`select`, DECIDED 2026-11-05: label selection lives inside
# psytwill, so an arm is rebuilt from its manifest alone). Column-level: a
# member contributes only its matching columns, and the member is then that
# subset for every later step --
#   - its whitener is fitted on the selected columns alone, so its
#     participation ratio, whitened rank and block weight are the subset's,
#     not a slice of the whole member's whitening;
#   - only the selected columns' `nulls` entries act: an unselected column's
#     NaN neither refuses the fit nor masks the member, an unselected
#     `undefinable` column drops no rows, and "absent unless complete" is
#     judged over the selected columns (so a member can be present on more
#     rows than without the selection);
#   - the max_nan_frac and minimum-support drops run on the selected columns.
# A member left with no column is dropped from the block and recorded. The
# selection applies to members only; outside targets are scored whole (minus
# bookkeeping), since they are what coverage is measured against. Without a
# selection, and with no labelled bookkeeping column, a fit is bit-identical
# to one made before labels existed.


@dataclass
class LabelPass:
    spaces: dict
    members: list
    resolved: dict = field(default_factory=dict)
    bookkeeping: dict = field(default_factory=dict)
    deselected: dict = field(default_factory=dict)
    dropped_members: list = field(default_factory=list)
    clauses: list = field(default_factory=list)


def apply_labels(spaces: dict[str, SpaceMatrix], members: Sequence[str], targets: Sequence[str] = (), *,
                 column_labels: dict[str, dict | None] | None = None,
                 select: str | Sequence[str] | None = None,
                 label_sources: dict[str, Sequence[str]] | None = None) -> LabelPass:
    """Drop bookkeeping columns and apply ``select``; see the comment above.

    ``column_labels`` maps each member/target to its model's raw Contract B
    1.2 ``labels`` block (None = unlabelled). Any selection refuses an
    unlabelled member, naming the tables to refresh (``label_sources``).
    """
    column_labels = column_labels or {}
    clauses = parse_select(select)
    if clauses:
        unl = [m for m in members if column_labels.get(m) is None]
        if unl:
            src = "; ".join(f"{m}: {', '.join(map(str, (label_sources or {}).get(m, []))) or 'its table'}"
                            for m in unl)
            raise SpaceError(
                f"--select {select_text(clauses)!r} needs labels, and member(s) {unl} have none (Contract B "
                f"1.0/1.1 input). Tables to refresh -- {src}. Fix: `<extractor> sidecar refresh` the "
                "producer sidecars, then `psytwill features --refresh-labels` those tables.")
    if needs_windows(clauses):
        lacking = {}
        for m in members:
            res = resolve(column_labels.get(m), spaces[m].features, model=m, where=f"member {m!r}") or {}
            cols = [f for f, e in res.items() if e["derivation"] != BOOKKEEPING and "window_sec" not in e]
            if cols:
                lacking[m] = cols
        if lacking:
            shown = "; ".join(f"{m}: {len(c)} column(s), e.g. {c[0]}" for m, c in lacking.items())
            raise SpaceError(
                f"--select {select_text(clauses)!r} reads window_sec, and these columns declare none "
                f"(Contract B < 1.4 input) -- {shown}. Fix: `<extractor> sidecar refresh` with an extractor "
                "that declares windows (aud2psy >= 0.22.0), then `psytwill features --refresh-labels`.")
    out = LabelPass(spaces=dict(spaces), members=list(members), clauses=clauses)
    for m in list(members) + list(targets):
        sp = spaces[m]
        res = resolve(column_labels.get(m), sp.features, model=m, where=f"member {m!r}")
        out.resolved[m] = res
        if res is None:
            continue
        book = [f for f in sp.features if res[f]["derivation"] == BOOKKEEPING]
        keep = [f for f in sp.features if f not in book]
        des = []
        if clauses and m in members:
            des = [f for f in keep if not admits(clauses, res[f])]
            keep = [f for f in keep if f not in des]
        if book:
            out.bookkeeping[m] = book
        if des:
            out.deselected[m] = des
        if not keep:
            if m in targets or not clauses:
                raise SpaceError(f"'{m}' has no column that is not bookkeeping; it is not a feature space")
            out.dropped_members.append(m)
            out.resolved[m] = {}
            continue
        if len(keep) != len(sp.features):
            out.spaces[m] = select_features(sp, keep)
        out.resolved[m] = {f: res[f] for f in keep}
    out.members = [m for m in members if m not in out.dropped_members]
    if not out.members:
        raise SpaceError(f"--select {select_text(clauses)!r} leaves no member any column")
    return out


# --------------------------------------------------------------------------
# criterion
# --------------------------------------------------------------------------


@dataclass
class MemberCheck:
    member: str
    k: int
    fold: int
    r2: float
    overlap: float
    overlap_p: float
    null_mean: float
    n_rows: int
    metric: str = "cosine"
    eval_rows: int = 0
    eval_sampling: str = "all"
    # The null's spread, so a pass can be read as a margin: at the p floor an
    # observed/null_mean ratio says nothing about how close the member came to
    # alpha = .01. null_q99 is the value the observed overlap must exceed.
    null_sd: float = float("nan")
    null_q99: float = float("nan")
    # Masking (schema 1.4): rows of this fold where the member is absent, and
    # rows where it is present but the block could not place the row at k.
    # Neither enters the criterion; n_rows counts what did.
    n_absent: int = 0
    n_unplaced: int = 0
    # Scoreability (schema 1.9): distinct groups among the scored rows (None
    # when ungrouped), and why the member was not scored ("" = it was).
    n_groups: int | None = None
    unscoreable: str = ""
    # Share of the member's fit-time variation on the scored rows (schema 1.10).
    spread: float = float("nan")

    def passes(self, r2_min: float, alpha: float) -> bool | None:
        """None when the member was not scored: it is neither a pass nor a fail."""
        if self.unscoreable:
            return None
        return bool(self.r2 >= r2_min and self.overlap_p < alpha)


# A block null over m blocks has only m! distinct orderings, and a draw that
# leaves most blocks in place scores like the observed graph. Below ~10 blocks
# the null is too coarse to reach alpha = .01 honestly, so it is refused.
MIN_EVAL_BLOCKS = 10

# A member is scored on a table only where its present, placed rows can carry
# the criterion (DECIDED 2026-09-29, Ben): >= MIN_ROWS_PER_K * k rows, >=
# MIN_SCORE_GROUPS groups (the grouped ridge's full n_splits) and, under a
# block null, >= MIN_EVAL_BLOCKS blocks. Below that it is UNSCOREABLE: a row
# with passed=None that counts neither way. MEASURED on this project's fits:
# ~1*k rows failed every member (V faces_layout, n~340 at k=336), ~2*k read
# R^2 0.09-0.56, 4-6*k still read ~0.1 under the whole corpus, ~18*k agreed
# with the in-fit control. Before this, `check_fit` raised on a member present
# in one clip (A_v0.3 on musopen, 2026-09-28) and the whole table went unread.
# Applied in `check_fit` and `fit_block`'s per-corpus scoring; the pooled
# folds are unchanged.
MIN_ROWS_PER_K = 10
MIN_SCORE_GROUPS = 5
# A member is also unscoreable where the table holds almost none of its
# variation (Ben 2026-09-29, "add variance floor"): `spread` is its mean
# variance over its whitened directions on the scored rows, 1.0 on an
# unweighted fit's rows by construction, about 1.0 on a weighted fit's
# (`member_spread`) (whitened whatever the member's scaling, so a "pcs"
# member's floor is the same share of its own fit-row variance). R^2 is a share of the table's own variance, so on a
# table where the member is flat it scores noise below anything the block was
# built to keep. MEASURED over every A/L/V transfer table (workbench
# out/spread/): A's `speech` on musopen (music only) holds 0.0003 and read
# R^2 0.004 in-fit and held out alike; the next lowest on any table is 0.045
# (L `emotion` on film captions, which passes at R^2 0.87), then 0.068. The
# floor sits in that gap.
MIN_SPREAD = 0.01


def member_spread(whitener: "SpaceWhitener", X: np.ndarray) -> float:
    """Mean variance of complete rows ``X`` over ``whitener``'s directions."""
    if X.shape[0] < 2:
        return float("nan")
    # ddof=1, as an unweighted whitener's eigenvalues, so its fit rows read
    # exactly 1. A weighted whitener is unit-variance under its weighted
    # estimator (V1 - V2/V1, fit_whitener); this unweighted read of its fit
    # rows is about 1, not exactly 1.
    return float(whitener.whiten(X).var(axis=0, ddof=1).mean())


def unscoreable_reason(n_rows: int, n_groups: int | None, k: int, block_size: int | None,
                       min_rows_per_k: int = MIN_ROWS_PER_K, spread: float | None = None,
                       min_spread: float = MIN_SPREAD) -> str:
    """Why a member cannot be scored on ``n_rows`` rows at ``k`` ("" = it can)."""
    why = []
    if n_rows < min_rows_per_k * k:
        why.append(f"{n_rows} rows < {min_rows_per_k}*k = {min_rows_per_k * k}")
    if n_groups is not None and n_groups < MIN_SCORE_GROUPS:
        why.append(f"{n_groups} groups < {MIN_SCORE_GROUPS}")
    if block_size is not None and block_size > 1 and n_rows // block_size < MIN_EVAL_BLOCKS:
        why.append(f"{n_rows // block_size} blocks of {block_size} < {MIN_EVAL_BLOCKS}")
    if spread is not None and spread < min_spread:
        why.append(f"spread {spread:.2g} < {min_spread:g} of the fit's")
    return "; ".join(why)


def _eval_sampling(eval_n: int | None, block_size: int | None) -> str:
    if eval_n is None:
        return "all"
    return "blocks" if block_size is not None and block_size > 1 else "rows"


def _check_eval_blocks(eval_n: int | None, block_size: int | None) -> None:
    """Refuse a subsample too small to hold a usable block null, up front."""
    if _eval_sampling(eval_n, block_size) != "blocks":
        return
    n_take = eval_n // block_size
    if n_take < MIN_EVAL_BLOCKS:
        raise SpaceError(
            f"eval_n={eval_n} holds only {n_take} blocks of block_size={block_size}; the block "
            f"null needs at least {MIN_EVAL_BLOCKS}. Raise eval_n to >= "
            f"{MIN_EVAL_BLOCKS * block_size}, or pass eval_n=None (all rows)."
        )


def eval_subsample(n: int, eval_n: int | None, block_size: int | None,
                   rng: np.random.Generator) -> tuple[np.ndarray, str]:
    """Row positions for the kNN overlap, and how they were drawn.

    With ``block_size`` set, the subsample is ``eval_n // block_size`` whole
    blocks from a fixed grid of ``block_size`` positions (a trailing partial
    block is never drawn), so the block null permutes exactly the sampled
    blocks and each block keeps its temporal adjacency. Drawing rows at random
    and then blocking the subsample -- the behaviour before 0.18.2 -- puts
    rows from different clips in one "block" and turns the block null into a
    row null, which any temporally smooth pair of spaces beats.
    """
    if eval_n is None or n <= eval_n:
        return np.arange(n), "all"
    if block_size is None or block_size <= 1:
        return np.sort(rng.choice(n, size=eval_n, replace=False)), "rows"
    _check_eval_blocks(eval_n, block_size)
    n_take = eval_n // block_size
    starts = np.sort(rng.choice(n // block_size, size=n_take, replace=False)) * block_size
    return (starts[:, None] + np.arange(block_size)).ravel(), "blocks"


def check_member(scores: np.ndarray, space_X: np.ndarray, *, member: str, k: int, fold: int,
                 groups: Sequence | None = None, k_nn: int = DEFAULT_K, n_perm: int = 250,
                 eval_n: int | None = 5000, block_size: int | None = None,
                 random_state: int = 0, alphas: Sequence[float] = DEFAULT_ALPHAS,
                 metric: str = "cosine", knn_cache: dict | None = None) -> MemberCheck:
    """Ridge R^2 (scores -> space) and neighbour overlap vs null on the given rows.

    ``metric`` applies to BOTH sides of the neighbour comparison. The mixed
    form (block cosine, member Euclidean) was measured to pass a member the
    block recovers at R^2 = 0.10, so it is not offered.

    Rows must be in temporal order when ``block_size`` is set; the overlap
    subsample is then drawn as whole blocks (see :func:`eval_subsample`).

    ``knn_cache`` (a dict the caller keeps) reuses the member side's
    neighbour graph wherever its overlap rows hold exactly the same values,
    as they do across a k schedule that places the same rows.
    """
    n = scores.shape[0]
    sub, sampling = eval_subsample(n, eval_n, block_size, np.random.default_rng(random_state + fold))
    rr = ridge_predictivity(scores, space_X, groups=groups, alphas=alphas, random_state=random_state)
    knn_y = None
    if knn_cache is not None:
        _check_n_perm(n_perm)  # the null's own first check, before the cached graph is built
        knn_y = _cached_knn(knn_cache, scores[sub], space_X[sub], k_nn, metric)
    nr = neighbor_overlap_null(scores[sub], space_X[sub], k=k_nn, n_perm=n_perm,
                               metric=metric, block_size=block_size, random_state=random_state,
                               knn_y=knn_y)
    return MemberCheck(member=member, k=k, fold=fold, r2=float(rr.r2), overlap=float(nr.observed),
                       overlap_p=float(nr.p_value), null_mean=float(nr.null_mean), n_rows=int(n),
                       metric=metric, eval_rows=int(sub.size), eval_sampling=sampling,
                       null_sd=float(nr.null_sd), null_q99=float(np.quantile(nr.null, 0.99)))



def _cached_knn(cache: dict, X: np.ndarray, Y: np.ndarray, k: int, metric: str) -> np.ndarray:
    """``Y``'s neighbour graph as :func:`neighbor_overlap_null` builds it, keyed on the rows' bytes."""
    _, B, _, _ = _align(X, Y)
    B = np.ascontiguousarray(B)
    key = (metric, int(k), B.shape, B.dtype.str, hashlib.blake2b(B.tobytes(), digest_size=16).digest())
    if key not in cache:
        cache[key] = knn_indices(B, k=k, metric=metric)
    return cache[key]


def _check_present(scores: np.ndarray, space_X: np.ndarray, present: np.ndarray,
                   placed: np.ndarray, *, groups: Sequence | None = None,
                   min_rows_per_k: int | None = None, whitener: "SpaceWhitener | None" = None,
                   min_spread: float = MIN_SPREAD, **kw) -> MemberCheck:
    """:func:`check_member` on the rows where the member is present and the
    row is placed at k -- its R^2 target and neighbour graph exist only there.

    With ``min_rows_per_k``, a member those rows cannot score (see
    :func:`unscoreable_reason`) is returned unscored, with the reason; with
    ``whitener`` too, its spread on those rows is recorded and floored."""
    rows = np.asarray(present, dtype=bool) & np.asarray(placed, dtype=bool)
    gr = None if groups is None else np.asarray(groups)[rows]
    n_groups = None if gr is None else int(len(np.unique(gr)))
    spread = (None if whitener is None
              else member_spread(whitener, np.asarray(space_X, dtype=float)[rows]))
    why = ("" if min_rows_per_k is None else
           unscoreable_reason(int(rows.sum()), n_groups, kw["k"], kw.get("block_size"),
                              min_rows_per_k, spread=spread, min_spread=min_spread))
    if why:
        nan = float("nan")
        mc = MemberCheck(member=kw["member"], k=kw["k"], fold=kw["fold"], r2=nan, overlap=nan,
                         overlap_p=nan, null_mean=nan, n_rows=int(rows.sum()),
                         metric=kw.get("metric", "cosine"), eval_sampling="none",
                         unscoreable=why)
    else:
        mc = check_member(scores[rows], np.asarray(space_X)[rows], groups=gr, **kw)
    mc.n_groups = n_groups
    if spread is not None:
        mc.spread = spread
    mc.n_absent = int((~np.asarray(present, dtype=bool)).sum())
    mc.n_unplaced = int((np.asarray(present, dtype=bool) & ~np.asarray(placed, dtype=bool)).sum())
    return mc


def _check_perm_floor(n_perm: int, alpha: float) -> None:
    """A permutation p-value cannot go below 1/(n_perm+1); refuse a null that
    can never beat ``alpha`` instead of failing every member silently."""
    floor = 1.0 / (n_perm + 1)
    if floor >= alpha:
        raise SpaceError(
            f"n_perm={n_perm} gives a minimum p of {floor:.4f}, which cannot beat alpha={alpha}; "
            f"use n_perm >= {int(math.ceil(1.0 / alpha))}"
        )


# --------------------------------------------------------------------------
# fit
# --------------------------------------------------------------------------


@dataclass
class BlockFit:
    block: str
    members: list[str]
    k: int
    map: BlockMap
    labels: list[str]
    curve: list[dict]  # one row per (k, member, fold)
    manifest: dict = field(default_factory=dict)
    #: the members' prepared rows the final map was fitted on (masked, never
    #: filled), in ``labels`` order, and their row weights (None = unweighted).
    #: Set only by ``fit_block(keep_rows=True)``; never saved
    rows: dict | None = field(default=None, repr=False, compare=False)
    row_weights: np.ndarray | None = field(default=None, repr=False, compare=False)

    def aligned(self, spaces: dict[str, SpaceMatrix],
                absent: dict[str, set] | None = None) -> tuple[dict[str, SpaceMatrix], list[str]]:
        """The members on their common rows, as :meth:`project` reads them.

        Each member is cut to its whitener's features; a row holding NaN in an
        `undefinable` column is dropped; ``absent`` ({member: row labels})
        masks a member on those rows (NaN, never filled). The returned spaces
        are ready for ``self.map.concat``.
        """
        picked = {m: select_features(spaces[m], self.map.whiteners[m].features) for m in self.members}
        aligned, labels = align_spaces(picked)
        aligned, labels, _ = _drop_undefinable(self, aligned, labels, absent)
        for m, rows in (absent or {}).items():
            if m in aligned and rows:
                hit = np.array([lab in rows for lab in labels])
                if hit.any():
                    X = np.array(aligned[m].X, dtype=float, copy=True)
                    X[hit] = np.nan
                    aligned[m] = SpaceMatrix(name=aligned[m].name, labels=list(aligned[m].labels), X=X,
                                             features=list(aligned[m].features), modality=aligned[m].modality,
                                             extractor=aligned[m].extractor, n_replicates=aligned[m].n_replicates)
        return aligned, labels

    def project(self, spaces: dict[str, SpaceMatrix], view: str = "covariance",
                k: int | None = None, absent: dict[str, set] | None = None,
                return_present: bool = False):
        """Block scores for every aligned row the block can place.

        ``view`` (see :func:`block_view`): "covariance" keeps each component's
        variance (the stored scores); "whitened" divides it out.

        ``k`` (default: the fit's k) projects through the first ``k`` block
        components. A row with every member present gets the first ``k``
        columns of the full projection. A row with a masked member is placed
        whenever its present members span ``k`` directions, so a smaller ``k``
        places rows the fit's own k leaves out.

        A row holding NaN in a member's `undefinable` column has no position
        in the space (it was dropped from the fit), and a row whose present
        members cannot determine ``k`` directions is unplaced; both are left
        out rather than filled, and the returned labels say which rows were
        scored.

        ``absent`` ({member: row labels}) makes a member absent from those rows
        (item masks and the causal shift, :mod:`psytwill.windows`); its NaN
        there never counts as an `undefinable` drop.

        ``return_present`` adds a third value, {member: bool per returned row}:
        where each member was present. A metric view fixes its g from it
        (rule 3e.2, :mod:`psytwill.views`). Presence is read from the data,
        before a legacy (schema <= 1.3) whitener's ``structural_fill``: a
        sentinel cell places the row but is not presence, so its member reads
        absent there.
        """
        aligned, labels = self.aligned(spaces, absent)
        k = self.k if k is None else int(k)
        if not 1 <= k <= self.k:
            raise SpaceError(f"k {k} is outside this block's 1..{self.k}; a projection can only drop components")
        S = block_view(self.map.scores(aligned, k=k), self.map.block_eigenvalues, view)
        placed = np.isfinite(S).all(axis=1)
        if return_present:
            present = {m: member_present(aligned[m])[placed] for m in self.members}
        if placed.all():
            return (S, labels, present) if return_present else (S, labels)
        out = S[placed], [lab for lab, p in zip(labels, placed) if p]
        return (*out, present) if return_present else out


#: Read-time views of block scores (DECIDED 2026-10-10, psytwill-space 0.2.0:
#: scores are stored unwhitened, the metric is chosen when they are read).
#: Block components are uncorrelated on the fit rows, so a correlation view of
#: the scores is the whitened view; there is no third one to offer.
BLOCK_VIEWS = ("covariance", "whitened")


def block_view(S: np.ndarray, block_eigenvalues: np.ndarray, view: str = "covariance") -> np.ndarray:
    """Block scores ``S`` (rows x k) in ``view``: "covariance" returns them as
    stored (component j has variance ``block_eigenvalues[j]`` on the fit rows);
    "whitened" scales every component to unit variance there."""
    if view not in BLOCK_VIEWS:
        raise SpaceError(f"unknown block view {view!r}; use one of {BLOCK_VIEWS}")
    if view == "covariance":
        return S
    lam = np.asarray(block_eigenvalues, dtype=float)[: S.shape[1]]
    return S / np.sqrt(lam)


def _drop_undefinable(fit: "BlockFit", aligned: dict[str, SpaceMatrix], labels: list[str],
                      absent: dict[str, set] | None = None):
    kinds = {m: {f: "undefinable" for f in fit.map.whiteners[m].undefinable} for m in fit.members}
    drop = np.zeros(len(labels), dtype=bool)
    for m, mask in undefinable_rows(aligned, kinds).items():
        rows = (absent or {}).get(m)
        if rows:  # a member made absent on a row does not drop it
            mask = mask & ~np.array([lab in rows for lab in labels])
        drop |= mask
    if not drop.any():
        return aligned, labels, drop
    keep = ~drop
    return ({m: _take_rows(sp, keep) for m, sp in aligned.items()},
            [lab for lab, k in zip(labels, keep) if k], drop)


def _folds(n: int, n_splits: int, groups: Sequence | None, random_state: int):
    from sklearn.model_selection import GroupKFold, KFold

    idx = np.arange(n)
    if groups is not None:
        g = np.asarray(groups)
        if len(np.unique(g)) < n_splits:
            raise SpaceError(f"{len(np.unique(g))} groups cannot make {n_splits} grouped folds.")
        return list(GroupKFold(n_splits=n_splits).split(idx, groups=g))
    return list(KFold(n_splits=n_splits, shuffle=True, random_state=random_state).split(idx))


@dataclass
class _FoldFrame:
    """How one fold map's scores sit against the reference fold map's.

    Every fold map is its own PCA, so its scores are in its own basis (signs,
    order among near-equal eigenvalues, a rotation inside the retained
    subspace). Scores from different fold maps cannot be stacked into one
    table until they share a frame. The statistics here are measured on the
    complete rows BOTH maps were trained on, so the rotation never sees a row
    either map is later scored on. Column slices of the scores are the nested
    top-k scores, so one cross-product serves every k.
    """

    mean: np.ndarray  # (k_top,) this fold map's score mean on the shared rows
    ref_mean: np.ndarray  # (k_top,) the reference map's
    cross: np.ndarray  # (k_top, k_top) centred S_fold^T S_ref
    ss: np.ndarray  # (k_top,) centred column sums of squares, this map
    ref_ss: np.ndarray  # (k_top,) the reference map's
    n_rows: int

    def rotation(self, k: int) -> tuple[np.ndarray, float]:
        """Orthogonal Procrustes rotation onto the reference frame at ``k``,
        and the share of the reference scores' variance it reproduces."""
        U, s, Vt = np.linalg.svd(self.cross[:k, :k])
        resid = self.ss[:k].sum() + self.ref_ss[:k].sum() - 2.0 * s.sum()
        return U @ Vt, float(1.0 - resid / self.ref_ss[:k].sum())

    def apply(self, S: np.ndarray, k: int) -> tuple[np.ndarray, float]:
        R, r2 = self.rotation(k)
        return (S - self.mean[:k]) @ R + self.ref_mean[:k], r2


def _fold_frame(fm: BlockMap, ref: BlockMap, spaces: dict[str, SpaceMatrix],
                rows: np.ndarray, k_top: int) -> _FoldFrame:
    A, B = fm.concat(spaces, rows), ref.concat(spaces, rows)
    ok = ~(np.isnan(A).any(axis=1) | np.isnan(B).any(axis=1))
    if ok.sum() <= k_top:
        raise SpaceError(
            f"only {int(ok.sum())} complete rows are shared by two fold maps' training sets, "
            f"too few to align {k_top} block directions for the per-corpus criterion")
    Sa = fm.scores_from_concat(A[ok], k_top)
    Sb = ref.scores_from_concat(B[ok], k_top)
    ma, mb = Sa.mean(axis=0), Sb.mean(axis=0)
    Sa -= ma
    Sb -= mb
    return _FoldFrame(mean=ma, ref_mean=mb, cross=Sa.T @ Sb, ss=(Sa ** 2).sum(axis=0),
                      ref_ss=(Sb ** 2).sum(axis=0), n_rows=int(ok.sum()))


def _fit_target_whitener(space: SpaceMatrix, rows: np.ndarray, weights: np.ndarray | None,
                         scaling: str) -> "SpaceWhitener":
    """An outside target's whitener on ``rows``, fitted as :func:`fit_block_map` fits a member's."""
    X = np.asarray(space.X, dtype=float)[rows]
    ok = ~np.isnan(X).any(axis=1)
    return fit_whitener(space, X[ok], weights=None if weights is None else np.asarray(weights)[ok],
                        scaling=scaling)


def _captured(bm: BlockMap, member: str, k: int) -> float:
    """Share of ``member``'s whitened slice spanned by the top-``k`` block components."""
    ranks = [bm.whiteners[m].rank for m in bm.members]
    i = bm.members.index(member)
    off = sum(ranks[:i])
    V = bm.block_components[:k, off:off + ranks[i]]
    return float((V ** 2).sum() / ranks[i])


# --------------------------------------------------------------------------
# the variance-kept criterion (psytwill-space 0.3.0 rules 5.1-5.3, 5.7)
# --------------------------------------------------------------------------

#: How `fit_block` chooses k. ``variance_kept`` is psytwill-space 0.3.0's rule
#: 5.1, which retires the ridge R^2 + neighbour-overlap criterion; ``ridge``
#: (0.1-0.2.x) is kept so a 0.2.x fit is rebuilt as it was fitted.
CRITERIA = ("variance_kept", "ridge")
DEFAULT_CRITERION = "variance_kept"
VARIANCE_KEPT_RULE = "psytwill-space 0.3.0 rules 5.1-5.3, 5.7"
#: rule 5.1: every non-deferred member keeps at least this share of its variance
VAR_KEPT_FLOOR = 0.80
#: rule 5.2: a (member, corpus) cell is skipped when the member's within-corpus
#: variance is below this share of its pooled variance (same fold's held-out rows)
LOW_VARIANCE_RATIO = 0.10
#: rule 5.2: a cell with fewer rows is not scored
MIN_CELL_ROWS = 10
#: rule 5.3: a binding member of whitened rank at most this moves to the attached tier
AUTO_ATTACH_MAX_RANK = 2
#: the 0.2.x schedule plus the steps between 256 and full rank that the class-5
#: and settle-4 scoring read (V's 320 and L's 384 were set on them)
VARIANCE_KEPT_K_SCHEDULE: tuple[int, ...] = DEFAULT_K_SCHEDULE + (288, 320, 384, 448)
#: rule 5.1: how finely k is read. "integer" (the default): the schedule brackets
#: k and the walk then scores every integer between the last failing step and
#: the first passing one, so k is the smallest integer that passes (the
#: schedule's first step is its floor). "schedule": k is a schedule step, as
#: fits before psytwill 0.97 read it. A coarse step was an implicit, uneven
#: materiality threshold for rule 5.3's moves; the net-width rule replaces it.
K_RESOLUTIONS = ("integer", "schedule")
DEFAULT_K_RESOLUTION = "integer"
#: rule 5.3: the block is the walk that ships the fewest columns
ATTACH_RULE = ("least shipped width: k plus the attached members' columns, earliest walk on a tie; "
               "a binder above the auto-move's rank stays in the block, recorded, and is not a decision")
#: curve-row status of a variance-kept cell; only "scored" cells decide k
CELL_STATUSES = ("scored", "low_variance", "too_few_rows", "no_variance")


@dataclass
class _HeldOut:
    """One fold map's held-out rows: concatenated once, placed per k."""

    bm: BlockMap
    test: np.ndarray
    W: np.ndarray  # the test rows' concatenation (not centred)
    full: np.ndarray | None  # scores at k_max when no row is masked (sliced per k)
    slices: dict
    own: dict  # member -> per-direction factor from the whitened slice back to its own scale


def _held_out(bm: BlockMap, aligned: dict[str, SpaceMatrix], test: np.ndarray) -> _HeldOut:
    W = bm.concat(aligned, test)
    full = None if np.isnan(W).any() else bm.scores_from_concat(W)
    slices, o = {}, 0
    for m in bm.members:
        r = bm.whiteners[m].rank
        slices[m] = slice(o, o + r)
        o += r
    # transform = (Z @ components.T) * scales, so dividing by `scales` puts the
    # slice at the member's own variance whatever its scaling ("pr": x sqrt(eig))
    own = {m: 1.0 / np.asarray(bm.whiteners[m].scales, dtype=float) for m in bm.members}
    return _HeldOut(bm=bm, test=np.asarray(test), W=W, full=full, slices=slices, own=own)


def variance_kept_cells(ho: _HeldOut, k: int, members: Sequence[str], present: dict[str, np.ndarray],
                        corpora: np.ndarray | None = None, *, low_variance: float = LOW_VARIANCE_RATIO,
                        min_rows: int = MIN_CELL_ROWS) -> list[dict]:
    """Rule 5.1's estimator on one fold's held-out rows at ``k``: one row per (member, scope).

    For member m on the held-out rows where m is present and the row is placed
    at k, T is m's whitened slice minus the fold map's block mean, at m's own
    scale (alpha 0), and Y the block's reconstruction S_k V_k on the same
    columns and scale:

        var_kept = 1 - ||T - Y||^2 / ||T||^2

    Scopes: ``"all"`` (pooled) and, when ``corpora`` (one label per held-out
    row) names two or more corpora, each corpus. A corpus cell whose
    within-corpus variance of T is below ``low_variance`` of the pooled one is
    ``low_variance`` (rule 5.2: reported, never deciding); a cell under
    ``min_rows`` rows is ``too_few_rows`` and not scored. The denominator is
    centred on the fold map's mean, not the cell's, as in the scoring the
    class-5 and settle-4 k's were set on.
    """
    bm, k = ho.bm, int(k)
    S = ho.full[:, :k] if ho.full is not None else bm.scores_from_concat(ho.W, k)
    placed = np.isfinite(S).all(axis=1)
    V = bm.block_components[:k]
    scopes: list[tuple[str, np.ndarray | None]] = [("all", None)]
    if corpora is not None:
        names = sorted(set(np.asarray(corpora).tolist()))
        if len(names) > 1:
            scopes += [(c, np.asarray(corpora) == c) for c in names]
    out = []
    for m in members:
        sl, own = ho.slices[m], ho.own[m]
        base = present[m][ho.test] & placed
        rows_all = np.flatnonzero(base)
        T = (ho.W[rows_all, sl] - bm.block_mean[sl]) * own
        Y = (S[rows_all] @ V[:, sl]) * own
        pooled_var = (float(((T - T.mean(axis=0)) ** 2).sum() / rows_all.size)
                      if rows_all.size else 0.0)
        for scope, in_scope in scopes:
            pick = np.arange(rows_all.size) if in_scope is None else np.flatnonzero(in_scope[rows_all])
            row = {"member": m, "k": k, "corpus": scope, "n_rows": int(pick.size),
                   "var_ratio": None, "status": "scored", "var_kept": None}
            if pick.size < min_rows:
                row["status"] = "too_few_rows"
                out.append(row)
                continue
            Tc, Yc = T[pick], Y[pick]
            cvar = float(((Tc - Tc.mean(axis=0)) ** 2).sum() / pick.size)
            row["var_ratio"] = cvar / pooled_var if pooled_var > 0 else None
            den = float((Tc ** 2).sum())
            if den <= 0:
                row["status"] = "no_variance"
                out.append(row)
                continue
            row["var_kept"] = 1.0 - float(((Tc - Yc) ** 2).sum()) / den
            if in_scope is not None and cvar < low_variance * pooled_var:
                row["status"] = "low_variance"
            out.append(row)
    return out


#: rule 6.4: the target map is fitted only with this many placed training rows per parameter
#: (DECIDED 2026-11-29, Ben; the membership prereg's [pass] rows_per_param)
TARGET_ROWS_PER_PARAM = 10.0
#: rule 6.4's read of a member outside the block (DECIDED 2026-11-28, Ben)
TARGET_ESTIMATOR = ("ols_member_scale: an unpenalised least-squares map (with intercept) from the block's scores "
                    "at k to the target's whitened coordinates, fit on each train fold where the target is present "
                    "and the row placed; scored on every held-out row where the target is present as "
                    "1 - ||T - Y||^2 / ||T||^2 at the target's own scale (alpha 0), T centred on the train-fold "
                    "mean, an unplaced row predicted by the target's training mean; the map needs >= "
                    "rows_per_param_floor placed training rows per parameter, else the fold is too_few_rows "
                    "(psytwill-space 0.3.0 rule 6.4)")


def target_variance_kept_cells(bm: BlockMap, whiteners: dict[str, "SpaceWhitener"], aligned: dict[str, SpaceMatrix],
                               targets: Sequence[str], train: np.ndarray, test: np.ndarray,
                               present: dict[str, np.ndarray], k: int, corpora: np.ndarray | None = None, *,
                               low_variance: float = LOW_VARIANCE_RATIO, min_rows: int = MIN_CELL_ROWS,
                               rows_per_param: float = TARGET_ROWS_PER_PARAM,
                               placed_out: dict | None = None) -> list[dict]:
    """Rule 6.4 on one fold: how much of each outside target the block recovers at ``k``.

    The target never enters the block, so it has no columns to reconstruct.
    On the fold's training rows where the target is present and the row is
    placed at k, an OLS map (with intercept) goes from the block scores S_k to
    the target's whitened coordinates (its whitener fitted on those training
    rows). It is scored on EVERY held-out row where the target is present. A
    row the block cannot place at k recovers nothing: its prediction is the
    training rows' mean, so its whole deviation counts as error (DECIDED
    2026-11-29, Ben). Excluding such rows would score coverage only where
    placement works, which biases it upward wherever a gated member sits in
    the block. The cells are those of :func:`variance_kept_cells`, at the
    target's own scale: pooled and per corpus, with rule 5.2's
    ``low_variance`` and ``min_rows`` statuses. The map is fitted only when
    its placed training rows are >= ``rows_per_param`` x (k + 1) (DECIDED
    2026-11-29, Ben: an unpenalised map overfits a thinly present target and
    understates its coverage). Otherwise every cell of the fold is
    ``too_few_rows``. ``placed_out`` ({target: [placed, scored, map training
    rows]}) receives the counts.
    """
    k = int(k)
    S_tr = bm.scores(aligned, rows=train, k=k)
    S_te = bm.scores(aligned, rows=test, k=k)
    ok_tr, ok_te = np.isfinite(S_tr).all(axis=1), np.isfinite(S_te).all(axis=1)
    scopes: list[tuple[str, np.ndarray | None]] = [("all", None)]
    if corpora is not None:
        names = sorted(set(np.asarray(corpora).tolist()))
        if len(names) > 1:
            scopes += [(c, np.asarray(corpora) == c) for c in names]
    out = []
    for t in targets:
        w = whiteners[t]
        own = 1.0 / np.asarray(w.scales, dtype=float)
        tr = ok_tr & present[t][train]
        rows_te = np.flatnonzero(present[t][test])
        placed_te = ok_te[rows_te]
        T = w.transform(np.asarray(aligned[t].X, dtype=float)[test][rows_te]) * own
        if placed_out is not None:
            placed_out[t] = [int(placed_te.sum()), int(rows_te.size), int(tr.sum())]
        if int(tr.sum()) >= rows_per_param * (k + 1):
            Xt = np.asarray(aligned[t].X, dtype=float)[train]
            Ttr = w.transform(Xt[tr])
            Xtr = np.column_stack([np.ones(int(tr.sum())), S_tr[tr]])
            B = np.linalg.lstsq(Xtr, Ttr, rcond=None)[0]
            # "recovers nothing" = the target's mean over every training row it is present on,
            # placed or not (the placed rows' mean is biased wherever placement follows a gate)
            mean_all = w.transform(Xt[present[t][train]]).mean(axis=0)
            Y = np.tile(mean_all * own, (rows_te.size, 1))
            pr = rows_te[placed_te]
            Y[placed_te] = (np.column_stack([np.ones(pr.size), S_te[pr]]) @ B) * own
        else:
            Y = None
        pooled_var = float(((T - T.mean(axis=0)) ** 2).sum() / rows_te.size) if rows_te.size else 0.0
        for scope, in_scope in scopes:
            pick = np.arange(rows_te.size) if in_scope is None else np.flatnonzero(in_scope[rows_te])
            row = {"member": t, "k": k, "corpus": scope, "n_rows": int(pick.size),
                   "var_ratio": None, "status": "scored", "var_kept": None}
            if pick.size < min_rows or Y is None:
                row["status"] = "too_few_rows"
                out.append(row)
                continue
            Tc, Yc = T[pick], Y[pick]
            cvar = float(((Tc - Tc.mean(axis=0)) ** 2).sum() / pick.size)
            row["var_ratio"] = cvar / pooled_var if pooled_var > 0 else None
            den = float((Tc ** 2).sum())
            if den <= 0:
                row["status"] = "no_variance"
                out.append(row)
                continue
            row["var_kept"] = 1.0 - float(((Tc - Yc) ** 2).sum()) / den
            if in_scope is not None and cvar < low_variance * pooled_var:
                row["status"] = "low_variance"
            out.append(row)
    return out


def _worst_cells(rows: list[dict], members: Sequence[str]) -> dict[str, dict | None]:
    """Per member, the scored cell with the lowest variance kept (None: no scored cell)."""
    worst: dict[str, dict | None] = {m: None for m in members}
    for r in rows:
        if r["status"] != "scored" or r["member"] not in worst:
            continue
        w = worst[r["member"]]
        if w is None or r["var_kept"] < w["var_kept"]:
            worst[r["member"]] = r
    return worst


def _keeps(cell: dict | None, floor: float) -> bool:
    return cell is not None and cell["var_kept"] >= floor


def _binding_member(worst_by_k: dict[int, dict], chosen: int | None, deciding: Sequence[str],
                    floor: float, rank: dict[str, int], width: dict[str, int] | None = None,
                    passes=None) -> dict | None:
    """Rule 5.3: the member that sets k, with k with and without it on the same fold maps.

    The binder is the deciding member that keeps least at the walked k just
    below the chosen one (at the top k when none passes); a member with no
    scored cell there counts as keeping least. None when k is the schedule's
    first step (nothing binds). ``k_without`` is the smallest walked k at which
    every OTHER deciding member passes, on the walk's own fold maps; with
    ``passes`` (the walk's scorer, integer resolution) it is refined to the
    integer between the walked k below it and it. With ``width`` ({member:
    columns}) the record carries the move's net gain, k_with - k_without -
    width (None when no k passes with the binder), and ``material``: moving
    the binder would ship fewer columns (k plus attached columns).
    """
    ks = sorted(worst_by_k)
    if not ks or not deciding:
        return None
    if chosen is not None:
        i = ks.index(chosen)
        if i == 0:
            return None
        kb = ks[i - 1]
    else:
        kb = ks[-1]
    fails = [m for m in deciding if not _keeps(worst_by_k[kb][m], floor)]
    if not fails:
        return None
    b = min(fails, key=lambda m: -math.inf if worst_by_k[kb][m] is None else worst_by_k[kb][m]["var_kept"])
    cell = worst_by_k[kb][b]
    rest = [m for m in deciding if m != b]
    k_without = next((k for k in ks if all(_keeps(worst_by_k[k][m], floor) for m in rest)), None)
    if passes is not None and k_without is not None:
        below = [k for k in ks if k < k_without]
        if below:
            k_without = next((k for k in range(below[-1] + 1, k_without) if passes(k, rest)), k_without)
    out = {"member": b, "whitened_rank": int(rank[b]), "k_below": int(kb),
           "var_kept": None if cell is None else cell["var_kept"],
           "corpus": None if cell is None else cell["corpus"],
           "fold": None if cell is None else cell["fold"],
           "n_rows": None if cell is None else cell["n_rows"],
           "k_with": chosen, "k_without": k_without}
    if width is not None:
        w = int(width[b])
        out["width"] = w
        out["net_gain"] = None if chosen is None or k_without is None else int(chosen) - int(k_without) - w
        out["material"] = k_without is not None and (chosen is None or out["net_gain"] > 0)
    return out


def _walk_variance_kept(fold_maps: list[BlockMap], aligned: dict[str, SpaceMatrix], folds, members: Sequence[str],
                        present: dict[str, np.ndarray], corpora: np.ndarray | None, schedule: Sequence[int], *,
                        deciding: Sequence[str], floor: float, low_variance: float, min_rows: int, walk: int,
                        refine: bool = False, record=None, progress=None):
    """Walk ``schedule`` on the fold maps; stop at the first k every deciding member passes.

    With ``refine`` (rule 5.1 at integer resolution) the walk then scores each
    integer between the last failing step and the passing one, and k is the
    first that passes; the schedule's first step is its floor. ``record``
    receives each curve row. Returns the k (None: none passes), per scored k
    each member's worst scored cell, and ``passes(k, members)``, which scores
    k on these fold maps if it is not yet scored.
    """
    held = [_held_out(fm, aligned, test) for fm, (_, test) in zip(fold_maps, folds)]
    corp = [None if corpora is None else corpora[ho.test] for ho in held]
    worst_by_k: dict[int, dict] = {}
    n_steps, step = len(schedule) * len(held), 0

    def score(k: int) -> dict:
        nonlocal step, n_steps
        k = int(k)
        if k in worst_by_k:
            return worst_by_k[k]
        rows = []
        for fi, ho in enumerate(held):
            step += 1
            n_steps = max(n_steps, step)
            if progress:
                progress(step, n_steps, f"walk {walk} k={k} fold={fi}")
            for r in variance_kept_cells(ho, k, members, present, corp[fi], low_variance=low_variance,
                                         min_rows=min_rows):
                r.update(criterion="variance_kept", walk=walk, fold=fi, role="member",
                         decides=r["member"] in deciding and r["status"] == "scored",
                         passed=None if r["status"] != "scored" else bool(r["var_kept"] >= floor))
                rows.append(r)
                if record is not None:
                    record(r)
        worst_by_k[k] = _worst_cells(rows, members)
        return worst_by_k[k]

    def passes(k: int, who: Sequence[str]) -> bool:
        w = score(k)
        return all(_keeps(w[m], floor) for m in who)

    prev = None
    for k in schedule:
        if passes(k, deciding):
            k = int(k)
            if refine and prev is not None:
                k = next(j for j in range(prev + 1, k + 1) if passes(j, deciding))
            return k, worst_by_k, passes
        prev = int(k)
    return None, worst_by_k, passes


def _vk_schedule(k_schedule: Sequence[int], k_top: int) -> list[int]:
    return sorted({int(k) for k in k_schedule if 1 <= int(k) < k_top} | {int(k_top)})


def _vk_member_summary(rows_at_k: list[dict], member: str, floor: float, scored: bool,
                       per_corpus: bool) -> dict:
    """A member's variance-kept record at the fit's k (rows of the final walk at k)."""
    rows = [r for r in rows_at_k if r["member"] == member]
    pooled = sorted((r for r in rows if r["corpus"] == "all"), key=lambda r: r["fold"])
    worst = _worst_cells(rows, [member])[member]
    out = {
        "var_kept_worst": None if worst is None else worst["var_kept"],
        "var_kept_worst_cell": None if worst is None else {
            "corpus": worst["corpus"], "fold": worst["fold"], "n_rows": worst["n_rows"]},
        "var_kept_per_fold": [r["var_kept"] for r in pooled],
        "n_rows_per_fold": [r["n_rows"] for r in pooled],
        "low_variance_cells": sorted({r["corpus"] for r in rows if r["status"] == "low_variance"}),
        # None: not scored, or no cell could be scored (which blocks k for a
        # deciding member: no evidence either way, as with the ridge criterion)
        "passed_all_folds": None if not scored or worst is None else bool(worst["var_kept"] >= floor),
    }
    if per_corpus:
        by: dict[str, list[dict]] = {}
        for r in rows:
            if r["corpus"] != "all":
                by.setdefault(r["corpus"], []).append(r)
        out["per_corpus"] = {}
        for c, rs in sorted(by.items()):
            rs = sorted(rs, key=lambda r: r["fold"])
            ok = [r["var_kept"] for r in rs if r["status"] == "scored"]
            out["per_corpus"][c] = {"var_kept_min": min(ok) if ok else None,
                                    "var_kept_per_fold": [r["var_kept"] for r in rs],
                                    "n_rows_per_fold": [r["n_rows"] for r in rs],
                                    "status_per_fold": [r["status"] for r in rs]}
    return out


def fit_block(
    spaces: dict[str, SpaceMatrix],
    members: Sequence[str],
    *,
    block: str = "block",
    k_schedule: Sequence[int] | None = None,
    n_splits: int = DEFAULT_N_SPLITS,
    groups: Sequence | None = None,
    r2_min: float = 0.5,
    alpha: float = 0.01,
    k_nn: int = DEFAULT_K,
    n_perm: int = 250,
    eval_n: int | None = 5000,
    block_size: int | None = None,
    random_state: int = 0,
    max_nan_frac: float = DEFAULT_MAX_NAN_FRAC,
    corpora: Sequence | None = None,
    nulls: dict[str, dict | None] | None = None,
    structural_null_high: float = STRUCTURAL_NULL_HIGH,
    structural_null_low: float = STRUCTURAL_NULL_LOW,
    defer: Sequence[str] = (),
    per_corpus: bool = False,
    corpus_weights: str | None = None,
    corpus_weight_exponent: float | None = None,
    min_rows_per_k: int = MIN_ROWS_PER_K,
    min_spread: float = MIN_SPREAD,
    min_support: int = MIN_SUPPORT,
    progress=None,
    on_row=None,
    member_scaling: str = "pr",
    fixed_k: int | None = None,
    score: bool = True,
    targets: Sequence[str] = (),
    column_labels: dict[str, dict | None] | None = None,
    checkpoints: dict[str, str | None] | None = None,
    select: str | Sequence[str] | None = None,
    label_sources: dict[str, Sequence[str]] | None = None,
    absent: dict[str, dict[str, set]] | None = None,
    target_rows: str = "narrow",
    keep_rows: bool = False,
    criterion: str = DEFAULT_CRITERION,
    var_kept_floor: float = VAR_KEPT_FLOOR,
    low_variance: float = LOW_VARIANCE_RATIO,
    min_cell_rows: int = MIN_CELL_ROWS,
    auto_attach_max_rank: int | None = AUTO_ATTACH_MAX_RANK,
    attach: Sequence[str] = (),
    k_resolution: str = DEFAULT_K_RESOLUTION,
    member_gates: dict[str, Sequence[str]] | None = None,
    placement_cond_max: float | None = None,
    cap_fixed_k: bool = False,
    target_rows_per_param: float = TARGET_ROWS_PER_PARAM,
    fixed_k_rule: str | None = None,
) -> BlockFit:
    """Fit one private block; see the module docstring for the pipeline.

    Every fit writes the placement contract (psytwill-space 0.3.0 rule 5.4,
    :mod:`psytwill.placement`): per gate class (from the battery's gates, or
    ``member_gates`` {member: gate names}), ``k_prime_stable`` on the final map
    at k (cond <= ``placement_cond_max``, default 2.3), the fit rows' census
    by class, and under the variance-kept criterion what each present member
    keeps at its class's k'.

    ``criterion`` chooses k. ``"variance_kept"`` (the default; psytwill-space
    0.3.0 rules 5.1-5.3, 5.7): k is the smallest k at which every
    non-deferred member keeps at least ``var_kept_floor`` of its variance in
    the block's reconstruction (:func:`variance_kept_cells`) in every scored
    cell -- every fold's held-out rows, pooled and, when ``corpora`` names two
    or more corpora, per corpus (``low_variance`` / ``min_cell_rows``: rule
    5.2). ``k_resolution`` (:data:`K_RESOLUTIONS`): "integer" (the default)
    walks the schedule to bracket k, then every integer inside the bracket;
    "schedule" stops at the schedule step. A member with no scored cell blocks
    k. The member that binds k is recorded with k with and without it, its
    column width and the move's net gain (``binding``). A binder of whitened
    rank <= ``auto_attach_max_rank`` (None: never) moves to the attached tier:
    it leaves the block, the fold maps are refitted without it (its rows stay
    the fit's rows) and the walk reruns, repeatedly. The block is the walk
    that ships the fewest columns, k plus the moved members' columns (earliest
    on a tie; :data:`ATTACH_RULE`): its moves go in ``auto_attached`` with
    their k cost and net gain, later ones in ``auto_attach_not_kept``. A
    binder of higher rank stays in the block. It is recorded (``material``:
    k would fall by more than its columns) but is not a decision (0.3.0, from
    psytwill 0.97.1: a member that passes the rules stays). ``attach``
    names declared members kept out of the block
    from the start, as a source fit's moves (``space fit --like``). The
    criterion is not weighted. Outside ``targets`` never decide k; at the
    fit's k each is scored by rule 6.4's coverage read
    (:func:`target_variance_kept_cells`: an OLS map from the block's scores
    to the target's whitened coordinates on each train fold, scored held out
    at the target's own scale), recorded in ``per_target`` with ``covered``
    (worst scored cell >= ``var_kept_floor``). ``cap_fixed_k`` lowers a
    ``fixed_k`` above the concatenation's rank to that rank, recorded as
    ``fixed_k_capped`` (a leave-one-out or guard block can have fewer
    directions than the base block's k). ``fixed_k_rule="place_all"`` (with
    outside ``targets``; psytwill-space 0.3.0 rule 6.5's guard k) lowers the
    fixed k to the place-all k: the smallest stable k' (rule 5.4), over the
    folds, of the presence patterns of the rows where a target is present, so
    the block places every such row that has any member. It is recorded as
    ``fixed_k_place_all`` with the pattern that binds. ``"ridge"``: the 0.1-0.2.x
    ridge R^2 + neighbour-overlap criterion below (``r2_min`` ... ``block_size``,
    ``per_corpus``), kept to rebuild a 0.2.x fit as it was. ``k_schedule``
    defaults to :data:`VARIANCE_KEPT_K_SCHEDULE` or :data:`DEFAULT_K_SCHEDULE`.

    ``targets`` are OUTSIDE targets: spaces scored by the block exactly as a
    member is (same folds, same per-corpus out-of-fold read, same criterion)
    but never part of it -- no whitened slice in the block PCA -- and never
    deciding k. A battery member left out of its own block and scored this
    way asks whether the block covers it without it (leave-one-member-out);
    a candidate member scored this way asks whether the block already covers
    it (admission). The aligned rows are those every member AND target hold,
    so a target can narrow the fit's rows; ``n_rows`` records what remained.
    With ``target_rows="block"`` the rows are the members' alone and never
    narrow: a target is absent (masked, never filled) from a block row its
    space does not hold, and from rows on which it is undefinable, instead
    of the row being dropped for the block.

    ``defer`` names members that are fitted and scored but do not decide k:
    the walk stops at the first k where every OTHER member passes, and the
    manifest records the deferred members' verdicts and that the block does
    not subsume them (DECIDED 2026-09-24, Ben, for V's thin `faces_layout`:
    its failure was diagnosed, not a reason to walk V to full rank, and is
    left to a future version).

    ``nulls`` maps each member to its Contract B 1.1 ``nulls`` map (None for
    a 1.0 input), and decides every null (see the NaN policy section): a NaN
    without an entry refuses the fit. ``corpora`` (one label per aligned row)
    feeds the warning-only gated-`missing` detector, and with ``per_corpus``
    the criterion.

    ``on_row`` is called with each curve row as soon as it is scored, so a
    caller can persist the walk before the fit returns (a per-corpus walk
    over a large mix can outlast its allocation between the last step and
    the save: MEASURED 2026-09-27, 24 h of scoring lost two minutes short).

    ``per_corpus`` scores every member inside each corpus and passes k only
    when every corpus passes; the pooled folds are still scored (``corpus``
    "all" in the curve) but do not decide k. On a multi-register mix the
    pooled R^2 counts the differences BETWEEN corpora as explained variance,
    which is easy to explain, so a pooled pass can hide a member the block
    does not cover inside any one corpus.

    Each corpus is scored ONCE, on all its rows (``fold`` = ``OOF_FOLD``):
    every row is placed by the fold map that did not train on it, rotated
    into fold 0's frame (orthogonal Procrustes on the complete rows both maps
    trained on; its fit is recorded as ``criterion.fold_frame_r2``), and the
    criterion runs on the stacked scores. Scoring each corpus's share of each
    test fold instead (0.25.0-0.26.0) left the inner ridge a few hundred rows
    from a handful of recordings, where it fails members the block carries:
    MEASURED 2026-09-28, L_v0.4's narratives share of one fold (226 rows) read
    R^2 ~ 0 for members at 0.9+ on the whole corpus.

    ``corpus_weights`` ("equal" | "tempered", see :func:`corpus_row_weights`;
    ``corpus_weight_exponent`` overrides tempered's 0.3) weights every row of
    corpus c by n_c ** (p - 1) in the member whiteners and the block
    covariance -- within each
    fold's training rows, and over all rows for the saved map -- so each
    corpus shapes the space equally whatever its size (DECIDED 2026-09-28,
    Ben, for L's caption-heavy mix). The criterion is not weighted: with
    ``per_corpus`` it is already scored inside each corpus.

    A member too thin inside a corpus to be scored there (fewer than
    ``min_rows_per_k * k`` present, placed rows, too few groups or blocks,
    or under ``min_spread`` of its variation in the reference fold map's
    whitened coordinates; see :func:`unscoreable_reason`) gets a per-corpus row with ``passed`` =
    None that neither passes nor blocks k (DECIDED 2026-09-29, Ben), as long
    as some corpus scores it; a non-deferred member no corpus can score
    blocks k. The pooled folds are scored as before.

    ``column_labels`` (member -> raw Contract B 1.2 ``labels`` block, None =
    unlabelled) drops bookkeeping columns and enables ``select`` (see
    :func:`apply_labels`); ``checkpoints`` (member -> checkpoint) feeds the
    ``circular_with`` flag. All three are recorded in the manifest.

    ``keep_rows`` keeps the members' prepared rows (``BlockFit.rows``, in
    ``labels`` order) and the final map's row weights (``row_weights``) on
    the returned fit, for a reader of the block's coordinates on its own fit
    rows (:mod:`psytwill.shared_unique`). Neither is saved.
    """
    if member_scaling not in MEMBER_SCALINGS:
        raise SpaceError(f"unknown member scaling {member_scaling!r}; use one of {MEMBER_SCALINGS}")
    if not score and fixed_k is None:
        raise SpaceError("without the criterion nothing can choose k: give fixed_k")
    if fixed_k is not None and int(fixed_k) < 1:
        raise SpaceError(f"fixed k {fixed_k} must be >= 1")
    if criterion not in CRITERIA:
        raise SpaceError(f"unknown criterion {criterion!r}; use one of {CRITERIA}")
    if k_resolution not in K_RESOLUTIONS:
        raise SpaceError(f"unknown k resolution {k_resolution!r}; use one of {K_RESOLUTIONS}")
    ridge = criterion == "ridge"
    if ridge:
        _check_perm_floor(n_perm, alpha)
        _check_eval_blocks(eval_n, block_size)
    elif not 0 < var_kept_floor <= 1:
        raise SpaceError(f"var_kept_floor must be in (0, 1], not {var_kept_floor}")
    if k_schedule is None:
        k_schedule = DEFAULT_K_SCHEDULE if ridge else VARIANCE_KEPT_K_SCHEDULE
    attach = list(dict.fromkeys(attach))
    if attach and ridge:
        raise SpaceError("attach keeps members out of the block under the variance-kept criterion; "
                         "the ridge criterion has no attached tier")
    members = list(members)
    stray = [m for m in attach if m not in members]
    if stray:
        raise SpaceError(f"attach {stray}: not declared members {members}")
    missing = [m for m in members if m not in spaces]
    if missing:
        raise SpaceError(f"members not in the loaded spaces: {missing}; have {sorted(spaces)}")
    defer = list(dict.fromkeys(defer))
    unknown = [m for m in defer if m not in members]
    if unknown:
        raise SpaceError(f"deferred member(s) {unknown} are not block members {members}")
    if defer and len(defer) == len(members):
        raise SpaceError("every member is deferred, so nothing can choose k")
    if len(members) < 1:
        raise SpaceError("a block needs at least one member space")
    targets = list(dict.fromkeys(targets))
    clash = [t for t in targets if t in members]
    if clash:
        raise SpaceError(f"target(s) {clash} are also block members; an outside target is scored "
                         "by a block it is not part of")
    missing = [t for t in targets if t not in spaces]
    if missing:
        raise SpaceError(f"targets not in the loaded spaces: {missing}; have {sorted(spaces)}")
    if targets and not score:
        raise SpaceError("targets are scored by the criterion; drop them or score it")
    if target_rows not in TARGET_ROW_MODES:
        raise SpaceError(f"target_rows must be one of {TARGET_ROW_MODES}, not {target_rows!r}")
    # 0. Contract B 1.2 labels: bookkeeping out, then the column selection
    lp = apply_labels(spaces, members, targets, column_labels=column_labels, select=select,
                      label_sources=label_sources)
    spaces, members = lp.spaces, lp.members
    defer = [m for m in defer if m in members]
    if defer and len(defer) == len(members):
        raise SpaceError("the selection leaves only deferred members, so nothing can choose k")
    attach = [m for m in attach if m in members]
    if not [m for m in members if m not in attach and m not in defer]:
        raise SpaceError(f"attach {attach} leaves the block no member that can choose k")
    every = members + targets
    # block mode: targets ride on their OWN rows (those the block also holds)
    # through the checks and column drops below, and are reindexed onto the
    # block's rows only before masking, so no step reads a row they lack
    own = set(targets) if target_rows == "block" else set()
    if own:
        aligned, labels = align_spaces({m: spaces[m] for m in members})
        on_block = set(labels)
        for t in targets:
            keep = np.array([lab in on_block for lab in spaces[t].labels], dtype=bool)
            if not keep.any():
                raise SpaceError(f"target {t!r} holds none of the block's rows")
            aligned[t] = _take_rows(spaces[t], keep)
    else:
        aligned, labels = align_spaces({m: spaces[m] for m in every})
    n_rows_aligned = len(labels)  # the rows every input holds, before undefinable rows leave
    nulls = nulls or {}
    kinds = {m: null_kinds(nulls.get(m)) for m in every}
    # 1. refuse any undeclared NaN (per member, on the table being fitted)
    refused = {m: cols for m in every if (cols := undeclared_nan_columns(aligned[m], kinds[m]))}
    if refused:
        detail = "; ".join(f"{m}: {', '.join(c[:6])}{' ...' if len(c) > 6 else ''} ({len(c)})"
                           for m, c in refused.items())
        no_map = [m for m in refused if nulls.get(m) is None]
        raise SpaceError(
            f"NaN in column(s) with no Contract B `nulls` entry -- {detail}. An undeclared null "
            "is a producer defect (constellation-contracts §4.1), so the fit is refused rather "
            "than guessing. Fix: `<extractor> sidecar refresh` the member's producer sidecars, "
            "then `psytwill features --refresh-nulls` the group tables."
            + (f" Members with no nulls map at all (1.0 input): {no_map}." if no_map else ""))
    if corpora is not None and len(corpora) != len(labels):
        raise SpaceError(f"corpora must have one entry per aligned row "
                         f"({len(corpora)} != {len(labels)})")
    if groups is not None and len(groups) != len(labels):
        raise SpaceError("groups must have one entry per aligned row")
    if per_corpus and corpora is None:
        raise SpaceError("per_corpus needs one corpus label per row (`--corpora-from-label`)")
    corpus_weight_exponent_ = None
    if corpus_weights is not None:
        if corpora is None:
            raise SpaceError("corpus_weights needs one corpus label per row (`--corpora-from-label`)")
        corpus_weight_exponent_ = resolve_weight_exponent(corpus_weights, corpus_weight_exponent)  # refuse up front
    elif corpus_weight_exponent is not None:
        raise SpaceError("corpus_weight_exponent needs corpus_weights='tempered'")
    # 2. drop rows any member declares undefinable (block mode: a target's
    #    undefinable rows make the target absent there, the block keeps them)
    undef_rows = undefinable_rows({m: aligned[m] for m in every if m not in own}, kinds)
    undefinable_dropped = {m: int(mask.sum()) for m, mask in undef_rows.items()}
    for t, mask in undefinable_rows({t: aligned[t] for t in own}, kinds).items():
        undefinable_dropped[t] = int(mask.sum())
        if mask.any():
            aligned[t] = _take_rows(aligned[t], ~mask)
    drop = np.zeros(len(labels), dtype=bool)
    for mask in undef_rows.values():
        drop |= mask
    if drop.any():
        keep = ~drop
        aligned = {m: _take_rows(aligned[m], keep) if m not in own else aligned[m] for m in every}
        labels = [lab for lab, k in zip(labels, keep) if k]
        if groups is not None:
            groups = [x for x, k in zip(groups, keep) if k]
        if corpora is not None:
            corpora = [x for x, k in zip(corpora, keep) if k]
    if own:
        on_block = set(labels)
        for t in own:
            keep = np.array([lab in on_block for lab in aligned[t].labels], dtype=bool)
            if not keep.all():
                aligned[t] = _take_rows(aligned[t], keep)
    row_corpus = dict(zip(labels, corpora)) if (own and corpora is not None) else None
    # never-null declarations and the gated-`missing` warning read the table
    # before any fill
    declared_never_null: dict[str, list[str]] = {}
    suspected_gated: dict[str, list[str]] = {}
    for m in every:
        X = np.asarray(aligned[m].X, dtype=float)
        has_nan = dict(zip(aligned[m].features, np.isnan(X).any(axis=0))) if X.size else {}
        declared_never_null[m] = sorted(c for c in kinds[m] if c in has_nan and not has_nan[c])
        if corpora is not None:
            row_corpora = [row_corpus[lab] for lab in aligned[m].labels] if m in own else corpora
            gated = detect_structural_columns(aligned[m], row_corpora, high=structural_null_high,
                                              low=structural_null_low)
            sus = [c for c in gated if kinds[m].get(c) == "missing"]
            if sus:
                suspected_gated[m] = sus
                warnings.warn(f"{m}: column(s) {sus} are declared `missing` but their nulls look "
                              "gated by corpus (null in bulk in one corpus, rare in another); the "
                              "declaration may be wrong. The fit is unchanged.", stacklevel=2)
    # 3. missing -> max_nan_frac column drop; then undefined and missing are
    #    MASKED: the member is absent from every row where it holds a NaN
    dropped_columns: dict[str, list[str]] = {}
    for m in every:
        undefined = [f for f in aligned[m].features if kinds[m].get(f) == "undefined"]
        aligned[m], dropped = prepare_member(aligned[m], max_nan_frac=max_nan_frac,
                                             exempt=undefined)
        if dropped:
            dropped_columns[m] = dropped
    # 3b. minimum support (see MIN_SUPPORT): drop, never rescale
    low_support: dict[str, list[str]] = {}
    for m in every:
        aligned[m], dropped = drop_low_support(aligned[m], min_support)
        if dropped:
            low_support[m] = dropped
    # 3b'. block mode: each target onto the block's rows, absent (NaN) on any
    #      row it does not hold; the NaN is a mask, never a value
    target_rows_absent: dict[str, int] = {}
    for t in own:
        sp = aligned[t]
        pos = {lab: i for i, lab in enumerate(labels)}
        X = np.full((len(labels), len(sp.features)), np.nan)
        idx = np.array([pos[lab] for lab in sp.labels], dtype=int)
        X[idx] = np.asarray(sp.X, dtype=float)
        aligned[t] = SpaceMatrix(name=sp.name, labels=list(labels), X=X, features=list(sp.features),
                                 modality=sp.modality, extractor=sp.extractor,
                                 n_replicates=sp.n_replicates)
        target_rows_absent[t] = len(labels) - len(idx)
    # 3c. item masks (Contract B 1.4 windows; :mod:`psytwill.windows`): a member is
    #     absent from a row where a column it still has read a window across
    #     two items. Applied after the undefinable drop, so a mask never drops
    #     the row for the other members, and after the column drops, so a
    #     column no longer in the member cannot mask it.
    item_masked: dict[str, int] = {}
    for m, by_col in (absent or {}).items():
        if m not in aligned:
            continue
        rows = set().union(*(r for c, r in by_col.items() if c in aligned[m].features)) if by_col else set()
        if not rows:
            continue
        hit = np.array([lab in rows for lab in labels])
        if hit.any():
            X = np.array(aligned[m].X, dtype=float, copy=True)
            X[hit] = np.nan
            aligned[m] = SpaceMatrix(name=aligned[m].name, labels=list(aligned[m].labels), X=X,
                                     features=list(aligned[m].features), modality=aligned[m].modality,
                                     extractor=aligned[m].extractor, n_replicates=aligned[m].n_replicates)
            item_masked[m] = int(hit.sum())
    present = {m: member_present(aligned[m]) for m in every}
    n = len(labels)
    if n < 3 * n_splits:
        raise SpaceError(f"{n} aligned rows is too few for {n_splits} folds")
    g = None
    if groups is not None:
        if len(groups) != n:
            raise SpaceError("groups must have one entry per aligned row")
        g = np.asarray(groups)

    # The walk runs up to the concatenation's own rank (sum of whitened ranks).
    # The summed participation ratio is REPORTED as the Settles-when bound, not
    # used as a cap: PR under-counts a space's rank whenever its eigenvalues are
    # unequal, so a cap at PR can make a fit infeasible by construction (a
    # 4-latent member alone has PR ~3.7).
    #
    # PR BASIS (DECIDED 2026-09-12). The bound is summed over the SAME
    # participation ratios the whiteners use -- computed on the z-scored
    # (correlation) matrix in `fit_whitener` -- not over raw-covariance PRs.
    # Before this, `fit_block` measured raw X while `fit_whitener` measured Z,
    # so `k` counted correlation-basis directions and the bound counted
    # covariance-basis ones. For a scale-skewed member the two differ wildly
    # (V's `places`: 5.07 raw vs 90.37 z-scored), which made the verdict depend
    # on which key a reader opened. The whitening is what is frozen into the
    # weights, so the bound follows it. Raw-covariance PR remains the basis of
    # the Contract B section 4.4 space manifest; `pr_basis` names which is which.
    folds = _folds(n, n_splits, g, random_state)
    corp_all = np.asarray(corpora) if corpus_weights is not None else None

    def _weights(rows):
        return None if corp_all is None else corpus_row_weights(corp_all[rows], corpus_weights,
                                                                 corpus_weight_exponent_)

    members_declared = list(members)
    fixed_k_capped: dict | None = None
    fixed_k_place_all: dict | None = None
    if fixed_k_rule not in (None, "place_all"):
        raise SpaceError(f"fixed_k_rule {fixed_k_rule!r}: the only rule is 'place_all'")
    if fixed_k_rule is not None and (ridge or not targets):
        raise SpaceError("fixed_k_rule 'place_all' sets the k outside targets are read at: it needs the "
                         "variance-kept criterion and at least one target")
    target_placed: dict[str, list] = {}  # target -> per fold [placed, scored] held-out rows (rule 6.4)
    auto_attached: list[dict] = []
    auto_attach_not_kept: list[dict] = []
    k_walks: list[dict] = []
    final_walk = 0
    binding: dict | None = None
    if not ridge:
        # rule 5.1: pooled and per corpus whenever the rows name two or more
        corp = np.asarray(corpora) if corpora is not None and len(set(corpora)) > 1 else None
        corpus_names = sorted(set(corp.tolist())) if corp is not None else []
        target_whiteners, frame_r2 = [], {}
        members = [m for m in members if m not in attach]
        fold_maps = ([fit_block_map(aligned, members, train, weights=_weights(train), member_scaling=member_scaling)
                      for train, _ in folds] if score else [])
        k_top = min(fm.k_max for fm in fold_maps) if score else None
        if fixed_k is not None and score and int(fixed_k) > k_top:
            if not cap_fixed_k:
                raise SpaceError(f"fixed k {fixed_k} exceeds the concatenation's rank {k_top}")
            fixed_k_capped = {"asked": int(fixed_k), "used": int(k_top), "reason": "concatenation rank"}
            fixed_k = int(k_top)
        if fixed_k_rule is not None and score:
            from psytwill.placement import STABLE_COND_MAX

            fixed_k_place_all = _place_all_k(
                fold_maps, members, present, targets, int(k_top if fixed_k is None else fixed_k),
                STABLE_COND_MAX if placement_cond_max is None else float(placement_cond_max))
            fixed_k = fixed_k_place_all["used"]
        schedule = ([] if not score else [int(fixed_k)] if fixed_k is not None
                    else _vk_schedule(k_schedule, k_top))
        curve: list[dict] = []
        chosen: int | None = None

        def _record_vk(row: dict) -> None:
            curve.append(row)
            if on_row is not None:
                on_row(row)

        # rule 5.3: a binder of whitened rank <= auto_attach_max_rank leaves the
        # block; the fold maps are refitted without it (the other members'
        # whiteners kept exactly) and the walk reruns, until a walk's binder is
        # of higher rank, nothing binds, or one deciding member is left. The
        # block is then the walk that ships the fewest columns -- its k plus the
        # columns its moves attach -- the earliest on a tie (DECIDED 2026-11-28,
        # Ben: keep moves that pay; 2026-12-11, Ben: a move pays only if it
        # shrinks what ships). Later moves are recorded as considered, not kept
        refine = k_resolution == "integer" and fixed_k is None
        width = {m: len(fold_maps[0].whiteners[m].features) for m in members} if score else {}
        states: list[dict] = []
        while score:
            deciding = [m for m in members if m not in defer]
            rank = {m: max(fm.whiteners[m].rank for fm in fold_maps) for m in members}
            walk = len(k_walks)
            chosen, worst_by_k, passes = _walk_variance_kept(
                fold_maps, aligned, folds, members, present, corp, schedule, deciding=deciding,
                floor=var_kept_floor, low_variance=low_variance, min_rows=min_cell_rows, walk=walk,
                refine=refine, record=_record_vk, progress=progress)
            binding = (None if fixed_k is not None
                       else _binding_member(worst_by_k, chosen, deciding, var_kept_floor, rank, width=width,
                                            passes=passes if refine else None))
            k_walks.append({"walk": walk, "n_members": len(members), "k": chosen, "k_top": int(k_top),
                            "schedule": [int(k) for k in schedule],
                            "shipped_width": (None if chosen is None else
                                              int(chosen) + sum(width[mv["member"]] for mv in auto_attached))})
            states.append({"members": list(members), "fold_maps": fold_maps, "chosen": chosen,
                           "binding": binding, "k_top": k_top, "schedule": list(schedule)})
            if (binding is None or auto_attach_max_rank is None or len(deciding) <= 1
                    or binding["whitened_rank"] > auto_attach_max_rank):
                break
            b = binding["member"]
            auto_attached.append({"member": b, "basis": "auto", "rule": "psytwill-space 0.3.0 rule 5.3",
                                  "walk": walk, **{f: binding[f] for f in ("whitened_rank", "k_below", "var_kept",
                                                                          "corpus", "fold", "n_rows", "k_with",
                                                                          "width")}})
            members = [m for m in members if m != b]
            fold_maps = [fit_block_map(aligned, members, train, weights=_weights(train),
                                       member_scaling=member_scaling, whiteners=fm.whiteners)
                         for fm, (train, _) in zip(fold_maps, folds)]
            k_top = min(fm.k_max for fm in fold_maps)
            schedule = _vk_schedule(k_schedule, k_top)
        for i, mv in enumerate(auto_attached):
            # k after the move (the next walk's), and what keeping it cost (None
            # where a walk found no passing k)
            after = k_walks[i + 1]["k"]
            mv["k_without"] = after
            mv["k_cost"] = None if mv["k_with"] is None or after is None else int(mv["k_with"]) - int(after)
            # columns the move saved net of the columns it attaches (None: no k
            # passed with the member, so any passing k after it pays)
            mv["net_gain"] = None if mv["k_cost"] is None else mv["k_cost"] - mv["width"]
        final_walk = 0
        if states:
            shipped = [math.inf if w["shipped_width"] is None else w["shipped_width"] for w in k_walks]
            final_walk = shipped.index(min(shipped))
            st = states[final_walk]
            members, fold_maps, chosen, binding = st["members"], st["fold_maps"], st["chosen"], st["binding"]
            k_top, schedule = st["k_top"], st["schedule"]
            for w in k_walks:
                w["kept"] = w["walk"] == final_walk
        auto_attach_not_kept = auto_attached[final_walk:]
        auto_attached = auto_attached[:final_walk]
        defer = [m for m in defer if m in members]
        if targets and score:
            # rule 6.4: each outside target at the block's k (the walked k, or the
            # top of the schedule when none passed), on the kept walk's fold maps
            k_t = chosen if chosen is not None else schedule[-1]
            target_whiteners = [{t: _fit_target_whitener(aligned[t], train, _weights(train), member_scaling)
                                 for t in targets} for train, _ in folds]
            for fi, (fm, (train, test)) in enumerate(zip(fold_maps, folds)):
                placed_fold: dict = {}
                cells = target_variance_kept_cells(fm, target_whiteners[fi], aligned, targets, train, test,
                                                   present, k_t, None if corp is None else corp[test],
                                                   low_variance=low_variance, min_rows=min_cell_rows,
                                                   rows_per_param=target_rows_per_param,
                                                   placed_out=placed_fold)
                for t, pc in placed_fold.items():
                    target_placed.setdefault(t, []).append(pc)
                for r in cells:
                    r.update(criterion="variance_kept", walk=final_walk, fold=fi, role="target", decides=False,
                             passed=None if r["status"] != "scored" else bool(r["var_kept"] >= var_kept_floor))
                    _record_vk(r)
    else:
        corp = np.asarray(corpora) if per_corpus else None
        corpus_names = sorted(set(corp.tolist())) if per_corpus else []
        if per_corpus:
            # each corpus is scored once on all its rows (out of fold), so it
            # needs >= 3 rows, and >= 2 groups for the grouped ridge
            thin = []
            for c in corpus_names:
                sel = corp == c
                n_g = len(np.unique(g[sel])) if g is not None else int(sel.sum())
                if sel.sum() < 3 or n_g < 2:
                    thin.append(f"{c} ({int(sel.sum())} rows, {n_g} groups)")
            if thin:
                raise SpaceError(
                    "per-corpus criterion cannot score " + "; ".join(thin) + ". Every corpus "
                    "needs >= 3 rows and >= 2 groups: leave the thin corpus out of the fit.")
        fold_maps = ([fit_block_map(aligned, members, train, weights=_weights(train), member_scaling=member_scaling)
                      for train, _ in folds] if score else [])
        # a target's whitener, fitted as a member's would be on each fold's
        # training rows: it sets the neighbour metric and the spread floor, and
        # never enters the block
        target_whiteners = [{t: _fit_target_whitener(aligned[t], train, _weights(train), member_scaling)
                             for t in targets} for train, _ in folds] if score else []
        k_top = min(fm.k_max for fm in fold_maps) if score else None
        if fixed_k is not None:
            # k is given (a baseline matched to another fit's k): the criterion,
            # when scored, is a diagnostic at that k and does not move it
            if score and int(fixed_k) > k_top:
                raise SpaceError(f"fixed k {fixed_k} exceeds the concatenation's rank {k_top}")
            schedule = [int(fixed_k)] if score else []
        else:
            schedule = sorted({int(k) for k in k_schedule if 1 <= int(k) < k_top} | {k_top})
        curve: list[dict] = []
        chosen: int | None = None
        # a member's neighbour graph on the same rows is the same at every k
        knn_cache: dict = {}
        fold_concat = [fm.concat(aligned, test) for fm, (_, test) in zip(fold_maps, folds)]
        masked = [bool(np.isnan(W).any()) for W in fold_concat]
        # a complete concatenation scores once at full k and is sliced (0.20.0);
        # with an absent member the least-squares placement depends on k
        fold_scores = [None if masked[i] else fold_maps[i].scores_from_concat(W)
                       for i, W in enumerate(fold_concat)]
        # per-corpus scoring stacks every fold's test scores, so each fold map is
        # aligned to fold 0's frame on the rows both trained on
        frames = ([None] + [_fold_frame(fold_maps[i], fold_maps[0], aligned,
                                        np.intersect1d(folds[0][0], folds[i][0]), k_top)
                            for i in range(1, len(folds))]) if per_corpus and score else []
        frame_r2: dict[int, list[float]] = {}
        n_steps = len(schedule) * (len(folds) + int(per_corpus)) * len(every)
        step = 0

        def _record(mc: MemberCheck, scope: str) -> bool:
            row = asdict(mc)
            row["corpus"] = scope
            row["role"] = "target" if mc.member in targets else "member"
            row["passed"] = mc.passes(r2_min, alpha)
            curve.append(row)
            if on_row is not None:
                on_row(row)
            decides = (scope != "all") if per_corpus else True
            # an unscoreable row (passed None) neither passes nor blocks k; a
            # target never does either
            return not (decides and row["passed"] is False and mc.member not in defer
                        and mc.member not in targets)

        for k in schedule:
            all_pass = True
            S_oof = np.full((n, k), np.nan) if per_corpus else None
            for fi, (_, test) in enumerate(folds):
                S = (fold_scores[fi][:, :k] if fold_scores[fi] is not None
                     else fold_maps[fi].scores_from_concat(fold_concat[fi], k))
                placed = np.isfinite(S).all(axis=1)
                gt = g[test] if g is not None else None
                if per_corpus:
                    if fi == 0:
                        S_oof[test], r2f = S, 1.0
                    else:
                        S_oof[test], r2f = frames[fi].apply(S, k)
                    frame_r2.setdefault(k, []).append(r2f)
                for m in members:
                    step += 1
                    if progress:
                        progress(step, n_steps, f"k={k} fold={fi} {m}")
                    mc = _check_present(S, aligned[m].X[test], present[m][test], placed, member=m,
                                        k=k, fold=fi, groups=gt, k_nn=k_nn, n_perm=n_perm,
                                        eval_n=eval_n, block_size=block_size,
                                        random_state=random_state, knn_cache=knn_cache,
                                        metric=metric_for_rank(fold_maps[fi].whiteners[m].rank))
                    all_pass &= _record(mc, "all")
                for t in targets:
                    step += 1
                    if progress:
                        progress(step, n_steps, f"k={k} fold={fi} target {t}")
                    _record(_check_present(S, aligned[t].X[test], present[t][test], placed, member=t,
                                           k=k, fold=fi, groups=gt, k_nn=k_nn, n_perm=n_perm,
                                           eval_n=eval_n, block_size=block_size,
                                           random_state=random_state, knn_cache=knn_cache,
                                           metric=metric_for_rank(target_whiteners[fi][t].rank)), "all")
            if per_corpus:
                placed = np.isfinite(S_oof).all(axis=1)
                for m in members:
                    step += 1
                    if progress:
                        progress(step, n_steps, f"k={k} per-corpus {m}")
                    # rows are in their original (temporal) order, so the block
                    # null's blocks hold; the metric follows the reference frame
                    metric = metric_for_rank(fold_maps[0].whiteners[m].rank)
                    scored_somewhere = False
                    for c in corpus_names:
                        sel = corp == c
                        # fold=0 only seeds the overlap subsample; the row is
                        # recorded as OOF_FOLD
                        mc = _check_present(S_oof[sel], aligned[m].X[sel], present[m][sel],
                                            placed[sel], member=m, k=k, fold=0,
                                            groups=None if g is None else g[sel], k_nn=k_nn,
                                            n_perm=n_perm, eval_n=eval_n, block_size=block_size,
                                            random_state=random_state, knn_cache=knn_cache, metric=metric,
                                            min_rows_per_k=min_rows_per_k,
                                            whitener=fold_maps[0].whiteners[m],
                                            min_spread=min_spread)
                        mc.fold = OOF_FOLD
                        all_pass &= _record(mc, c)
                        scored_somewhere |= not mc.unscoreable
                    # a member no corpus can score gives k no evidence either way,
                    # so k cannot pass on its account (the floor only rises with k)
                    if not scored_somewhere and m not in defer:
                        all_pass = False
                for t in targets:
                    step += 1
                    if progress:
                        progress(step, n_steps, f"k={k} per-corpus target {t}")
                    for c in corpus_names:
                        sel = corp == c
                        mc = _check_present(S_oof[sel], aligned[t].X[sel], present[t][sel],
                                            placed[sel], member=t, k=k, fold=0,
                                            groups=None if g is None else g[sel], k_nn=k_nn,
                                            n_perm=n_perm, eval_n=eval_n, block_size=block_size,
                                            random_state=random_state, knn_cache=knn_cache,
                                            metric=metric_for_rank(target_whiteners[0][t].rank),
                                            min_rows_per_k=min_rows_per_k,
                                            whitener=target_whiteners[0][t], min_spread=min_spread)
                        mc.fold = OOF_FOLD
                        _record(mc, c)
            if all_pass:
                chosen = k
                break
    if fixed_k is not None:
        subsumed = (chosen is not None) if score else None
        chosen = int(fixed_k)
    elif chosen is None:
        chosen = schedule[-1]
        subsumed = False
    else:
        subsumed = True

    final = fit_block_map(aligned, members, np.arange(n), k_max=chosen,
                          weights=_weights(np.arange(n)), member_scaling=member_scaling)
    for m in members:
        final.whiteners[m].undefinable = sorted(
            f for f in final.whiteners[m].features if kinds[m].get(f) == "undefinable")
    walked = chosen  # the schedule k the curve rows were scored at
    chosen = min(chosen, final.k_max)  # the concatenation may have fewer directions than k
    # rule 5.4: the placement contract by gate class, from the final map alone;
    # what each member keeps at its class's k' needs the kept walk's fold maps
    from psytwill.placement import STABLE_COND_MAX, class_keeps, placement_contract, row_census

    cond_max = STABLE_COND_MAX if placement_cond_max is None else float(placement_cond_max)
    placement = placement_contract(final, chosen, gates=member_gates, cond_max=cond_max)
    placement["gates_source"] = "given" if member_gates is not None else "battery"
    row_corpora = np.asarray(corpora) if corpora is not None else None
    placement["census"] = row_census(placement, final, chosen, {m: present[m] for m in members},
                                     row_corpora, cond_max=cond_max)
    if not ridge and score:
        # each fold's held-out rows are concatenated once for every class
        held = ([_held_out(fm, aligned, test) for fm, (_, test) in zip(fold_maps, folds)]
                if any(int(c["k_prime_stable"]) >= 1 for c in placement["classes"]) else None)
        for cls in placement["classes"]:
            cls["keeps"] = class_keeps(fold_maps, aligned, folds, present, corp, cls,
                                       low_variance=low_variance, min_rows=min_cell_rows, held=held)
        del held
    pr = {m: float(final.whiteners[m].participation_ratio) for m in members}
    pr_sum = float(sum(pr.values()))
    lam = np.asarray(final.block_eigenvalues, dtype=float)
    block_pr = float(lam.sum() ** 2 / (lam ** 2).sum()) if lam.size and lam.sum() > 0 else 0.0
    # only the columns that entered the fit can make it circular (max_nan_frac
    # and min_support drop columns after the labels are resolved)
    circular = circular_with({m: None if lp.resolved.get(m) is None else
                              {c: e for c, e in lp.resolved[m].items() if c in final.whiteners[m].features}
                              for m in members},
                             {m: (checkpoints or {}).get(m) for m in members},
                             {m: member_source(m)[0] for m in members})
    per_member = {}
    # the variance-kept record reads the final walk's rows at the walked k
    vk_rows = ([] if ridge or not k_walks else
               [r for r in curve if r["walk"] == final_walk and r["k"] == walked])
    for m in members:
        if ridge:
            at_k = [r for r in curve if r["member"] == m and r["k"] == walked]
            rows = [r for r in at_k if r["corpus"] == "all"]
            deciding = [r for r in at_k if r["corpus"] != "all"] if per_corpus else rows
            scored = [r for r in deciding if r["passed"] is not None]
        per_member[m] = {
            "participation_ratio": pr[m],
            # share of the member's whitened slice spanned by each fold map's
            # components (1.0 = none of it lost). Below 1 at k_max means the
            # block dropped some of the member outright: MEASURED 2026-09-24,
            # the pairwise covariance put ~53 % of a thin V `faces` into its
            # negative-eigenvalue directions, which no k can recover.
            "block_captured_at_k": [_captured(fm, m, chosen) for fm in fold_maps],
            "block_captured_at_k_max": [_captured(fm, m, fm.k_max) for fm in fold_maps],
            "whitened_rank": final.whiteners[m].rank,
            "metric": metric_for_rank(final.whiteners[m].rank),
            "dim": aligned[m].dim,
            "dropped_columns": dropped_columns.get(m, []),
            "low_support_columns": low_support.get(m, []),
            "masked_columns": sorted(f for f in aligned[m].features
                                     if kinds[m].get(f) in ("undefined", "missing")
                                     and np.isnan(aligned[m].X[:, aligned[m].features.index(f)]).any()),
            "rows_present": int(present[m].sum()),
            "nulls_declared": nulls.get(m) is not None,
            "undefinable_rows_dropped": undefinable_dropped.get(m, 0),
            "item_masked_rows": item_masked.get(m, 0),
            "declared_never_null": declared_never_null.get(m, []),
            "suspected_gated_missing": suspected_gated.get(m, []),
            "labelled": lp.resolved.get(m) is not None,
            "checkpoint": (checkpoints or {}).get(m),
            "labels": lp.resolved.get(m),
            "bookkeeping_columns": lp.bookkeeping.get(m, []),
            "deselected_columns": lp.deselected.get(m, []),
            "circular_with": circular.get(m, {}),
            "nan_fraction_kept": float(np.isnan(aligned[m].X).mean()),
        }
        if not ridge:
            per_member[m].update(_vk_member_summary(vk_rows, m, var_kept_floor, score, corp is not None))
            continue
        per_member[m].update({
            "eval_rows": [r["eval_rows"] for r in rows],
            "n_rows_per_fold": [r["n_rows"] for r in rows],
            "r2_per_fold": [r["r2"] for r in rows],
            "overlap_per_fold": [r["overlap"] for r in rows],
            "overlap_p_per_fold": [r["overlap_p"] for r in rows],
            # None: every deciding row was unscoreable, or the criterion was not scored
            "passed_all_folds": (None if not score else all(r["passed"] for r in scored) if scored
                                 else None if deciding else False),
        })
        if per_corpus:
            per_member[m]["per_corpus"] = {
                r["corpus"]: {"n_rows": r["n_rows"], "r2": r["r2"], "overlap": r["overlap"],
                              "overlap_p": r["overlap_p"], "passed": r["passed"],
                              "unscoreable": r["unscoreable"], "spread": r["spread"]}
                for r in deciding}
    per_target = {}
    for t in targets if not ridge else ():
        rows_t = [r for r in curve if r["member"] == t and r.get("role") == "target"]
        summ = _vk_member_summary(rows_t, t, var_kept_floor, score, corp is not None)
        summ["covered"] = summ.pop("passed_all_folds")
        per_target[t] = {
            "whitened_rank": target_whiteners[0][t].rank if target_whiteners else None,
            "dim": aligned[t].dim,
            "dropped_columns": dropped_columns.get(t, []),
            "low_support_columns": low_support.get(t, []),
            "labelled": lp.resolved.get(t) is not None,
            "labels": lp.resolved.get(t),
            "bookkeeping_columns": lp.bookkeeping.get(t, []),
            "rows_present": int(present[t].sum()),
            "estimator": TARGET_ESTIMATOR,
            "k": rows_t[0]["k"] if rows_t else None,
            # rule 6.4 scores every held-out row where the target is present; an
            # unplaced one recovers nothing (DECIDED 2026-11-29)
            "placed_per_fold": [c[0] for c in target_placed.get(t, [])],
            "scored_per_fold": [c[1] for c in target_placed.get(t, [])],
            "map_train_rows_per_fold": [c[2] for c in target_placed.get(t, [])],
            "rows_per_param_floor": target_rows_per_param,
            "placed_share": (sum(c[0] for c in target_placed[t]) / max(1, sum(c[1] for c in target_placed[t]))
                             if target_placed.get(t) else None),
            **summ,
        }
    for t in targets if ridge else ():
        at_k = [r for r in curve if r["member"] == t and r["k"] == walked]
        rows = [r for r in at_k if r["corpus"] == "all"]
        deciding = [r for r in at_k if r["corpus"] != "all"] if per_corpus else rows
        scored = [r for r in deciding if r["passed"] is not None]
        per_target[t] = {
            "whitened_rank": target_whiteners[0][t].rank,
            "metric": metric_for_rank(target_whiteners[0][t].rank),
            "dim": aligned[t].dim,
            "dropped_columns": dropped_columns.get(t, []),
            "low_support_columns": low_support.get(t, []),
            "labelled": lp.resolved.get(t) is not None,
            "bookkeeping_columns": lp.bookkeeping.get(t, []),
            "rows_present": int(present[t].sum()),
            "n_rows_per_fold": [r["n_rows"] for r in rows],
            "r2_per_fold": [r["r2"] for r in rows],
            "overlap_per_fold": [r["overlap"] for r in rows],
            "overlap_p_per_fold": [r["overlap_p"] for r in rows],
            # covered by the block it is not part of, at k: the same verdict
            # rule as a member's passed_all_folds
            "covered_at_k": (all(r["passed"] for r in scored) if scored
                             else None if deciding else False),
        }
        if per_corpus:
            per_target[t]["per_corpus"] = {
                r["corpus"]: {"n_rows": r["n_rows"], "r2": r["r2"], "overlap": r["overlap"],
                              "overlap_p": r["overlap_p"], "passed": r["passed"],
                              "unscoreable": r["unscoreable"], "spread": r["spread"]}
                for r in deciding}
    manifest = {
        "space_schema_version": SPACE_SCHEMA_VERSION,
        "psytwill_version": __version__,
        "fitted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "block": block,
        "members": members,
        "k": chosen,
        # rule 5.3 (variance-kept criterion): the members declared for the block,
        # those kept out of it from the start (`attach`, a source fit's moves) or
        # moved out by the walk (`auto_attached`: one record per move, with its k
        # cost), the member that sets k with k with and without it, and each walk
        "members_declared": members_declared,
        "attached_given": list(attach),
        "auto_attached": auto_attached,
        # moves the walk made after its lowest k, which bought no k: considered, not kept
        "auto_attach_not_kept": auto_attach_not_kept,
        "binding": binding,
        "k_walks": k_walks,
        # never true while a deferred member fails at k: deferring changes
        # which members choose k, not what the block is claimed to cover
        "subsumes_all_members": (None if subsumed is None else
                                 subsumed and all(per_member[m]["passed_all_folds"] is True for m in defer)),
        "member_scaling": member_scaling,
        "fixed_k": None if fixed_k is None else int(fixed_k),
        "criterion_scored": bool(score),
        "deferred_members": defer,
        "subsumes_non_deferred": subsumed,
        "pr_sum_bound": pr_sum,
        "pr_basis": "correlation",
        "k_below_pr_bound": chosen < pr_sum,
        # Reported because the bound above has little teeth once it is on the
        # same basis as the ranks: sum(PR) is within the ceiling rounding of
        # sum(ceil(PR)), which IS the concatenation's rank, so "k < sum(PR)"
        # is close to "k < full rank". These two are the compression the block
        # actually achieves, and are what the Contract B section 4.4 row and any
        # methods section should quote.
        "block_pr": block_pr,
        "n_raw_columns": int(sum(aligned[m].dim for m in members)),
        # the fold maps' full rank (the walk's top), not the final map's k_max,
        # which is truncated to k; before 1.5 this field always equalled k
        "concat_rank": None if k_top is None else int(k_top),
        "n_rows": n,
        # rows held by every member (and, in narrow mode, every target) before the
        # undefinable rows left: n_rows_aligned - n_undefinable_rows_dropped = n_rows
        "n_rows_aligned": n_rows_aligned,
        # how rows were weighted in the whiteners and the block covariance
        # (None = every row counts once); the criterion is never weighted
        "corpus_weights": None if corpus_weights is None else {
            "scheme": corpus_weights,
            "exponent": corpus_weight_exponent_,
            "corpus_rows": {str(c): int(v) for c, v in
                            zip(*np.unique(corp_all, return_counts=True))},
            "corpus_shares": {c: round(v, 6) for c, v in
                              corpus_weight_shares(corp_all, corpus_weights, corpus_weight_exponent_).items()}},
        "n_splits": n_splits,
        "grouped": g is not None,
        # psytwill-space 0.3.0 rule 10.4: the inherited fold defaults, declared
        # (not implicit), with whether this fit kept them
        "fold_defaults": {"rule": FOLD_DEFAULTS_RULE,
                          "n_splits": {"default": DEFAULT_N_SPLITS, "value": n_splits,
                                       "kept": n_splits == DEFAULT_N_SPLITS},
                          "grouped": {"default": "grouped where the rows carry groups (the first key "
                                                 "column, --groups-from-label)",
                                      "value": g is not None}},
        "criterion": {"name": "variance_kept", "rule": VARIANCE_KEPT_RULE, "floor": var_kept_floor,
                      "low_variance_ratio": low_variance, "min_cell_rows": min_cell_rows,
                      "auto_attach_max_rank": auto_attach_max_rank, "random_state": random_state,
                      "k_resolution": k_resolution, "attach_rule": ATTACH_RULE,
                      "scope": "pooled_and_per_corpus" if corp is not None else "pooled",
                      "corpus_rows": ({c: int((corp == c).sum()) for c in corpus_names}
                                      if corp is not None else None),
                      "estimator": ("1 - ||T - S_k V_k||^2 / ||T||^2 per member on each fold's held-out rows "
                                    "where it is present and the row is placed at k; T = its whitened slice "
                                    "minus the fold map's block mean, at its own scale (alpha 0)"),
                      "worst": "minimum over folds x scopes of the scored cells",
                      "weighted": False} if not ridge else
                     {"name": "ridge", "r2_min": r2_min, "alpha": alpha, "k_nn": k_nn, "n_perm": n_perm,
                      "eval_n": eval_n, "block_size": block_size, "random_state": random_state,
                      "eval_sampling": _eval_sampling(eval_n, block_size),
                      "scope": "per_corpus" if per_corpus else "pooled",
                      "corpus_rows": ({c: int((corp == c).sum()) for c in corpus_names}
                                      if per_corpus else None),
                      # per corpus: every fold's test rows stacked, each fold's
                      # scores rotated into fold 0's frame; the rotation's fit
                      # (share of fold 0's score variance reproduced on the
                      # rows both maps trained on), one per fold, at k
                      "corpus_scoring": "out_of_fold_procrustes" if per_corpus else None,
                      "fold_frame_r2": frame_r2.get(walked) if per_corpus else None,
                      # the floor below which a per-corpus member is not scored
                      "scoreable": ({"min_rows_per_k": min_rows_per_k,
                                     "min_groups": MIN_SCORE_GROUPS,
                                     "min_blocks": MIN_EVAL_BLOCKS,
                                     "min_spread": min_spread} if per_corpus else None)},
        "max_nan_frac": max_nan_frac,
        "min_support": min_support,
        "null_policy": {
            "source": "contract-b-1.1 nulls",
            "undefined": "masked: member absent from the row, never filled",
            "missing": "max_nan_frac column drop, then masked as undefined",
            "block_cov": final.block_cov,
            "n_negative_eigenvalues": final.n_negative_eigenvalues,
            "n_member_rows_absent": {m: int((~present[m]).sum()) for m in members},
            "n_rows_unplaced_at_k": int((~np.isfinite(final.scores(aligned, k=chosen)).all(axis=1)).sum()),
            "n_undefinable_rows_dropped": int(drop.sum()),
            "gated_missing_detector": None if corpora is None else {
                "null_high": structural_null_high, "null_low": structural_null_low,
                "n_corpora": int(len(set(corpora))), "effect": "warning only"},
        },
        "k_schedule": schedule,
        "placement": placement,
        "block_eigenvalues": [float(v) for v in final.block_eigenvalues],
        "per_member": per_member,
        "outside_targets": targets,
        "fixed_k_capped": fixed_k_capped,
        "fixed_k_place_all": fixed_k_place_all,
        "per_target": per_target,
        "target_rows": {"mode": target_rows,
                        # rows the table lacks + rows the target is undefinable on
                        "rows_absent": (dict(target_rows_absent) if own else None)},
        "labels_source": "contract-b-1.2 labels",
        "selection": None if not lp.clauses else {
            "expression": select_text(lp.clauses),
            "clauses": [{"key": c.key, "op": c.op, "values": list(c.values)} for c in lp.clauses],
            "scope": "members",
            "dropped_members": lp.dropped_members,
        },
    }
    fit = BlockFit(block=block, members=members, k=chosen, map=final, labels=labels,
                   curve=curve, manifest=manifest)
    if keep_rows:
        # what a reader of the block's own coordinates needs on its fit rows
        # (psytwill.shared_unique): the members exactly as the final map saw them
        fit.rows = {m: aligned[m] for m in members}
        fit.row_weights = _weights(np.arange(n))
    return fit


# --------------------------------------------------------------------------
# persistence
# --------------------------------------------------------------------------


def save_fit(fit: BlockFit, out_dir: str | Path, *, stem: str | None = None) -> tuple[Path, Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = stem or f"{fit.block}_v{SPACE_SCHEMA_VERSION.split('.')[0]}"
    arrays: dict[str, np.ndarray] = {
        "block_mean": fit.map.block_mean,
        "block_components": fit.map.block_components,
        "block_eigenvalues": fit.map.block_eigenvalues,
    }
    for m in fit.members:
        w = fit.map.whiteners[m]
        arrays[f"w::{m}::mean"] = w.mean
        arrays[f"w::{m}::std"] = w.std
        arrays[f"w::{m}::components"] = w.components
        arrays[f"w::{m}::scales"] = w.scales
        if w.eigenvalues is not None:
            arrays[f"w::{m}::eigenvalues"] = w.eigenvalues
    npz = out / f"{stem}.npz"
    np.savez_compressed(npz, **arrays)
    meta = dict(fit.manifest)
    meta["weights"] = npz.name
    meta["member_features"] = {m: fit.map.whiteners[m].features for m in fit.members}
    meta["member_pr"] = {m: fit.map.whiteners[m].participation_ratio for m in fit.members}
    if any(fit.map.whiteners[m].structural_fill for m in fit.members):  # legacy fit re-saved
        meta["member_structural_fill"] = {m: fit.map.whiteners[m].structural_fill for m in fit.members}
    meta["block_cov"] = fit.map.block_cov
    meta["member_undefinable"] = {m: fit.map.whiteners[m].undefinable for m in fit.members}
    manifest = out / f"{stem}.json"
    manifest.write_text(json.dumps(meta, indent=2))
    import pandas as pd

    curve = out / f"{stem}_curve.csv"
    pd.DataFrame(fit.curve).to_csv(curve, index=False)
    return npz, manifest, curve


def load_fit(manifest_path: str | Path) -> BlockFit:
    mp = Path(manifest_path)
    meta = json.loads(mp.read_text())
    data = np.load(mp.parent / meta["weights"])
    scaling = meta.get("member_scaling", "pr")
    whiteners = {}
    for m in meta["members"]:
        scales = data[f"w::{m}::scales"]
        # schema < 1.13 stored no eigenvalues; a "pr" member's are 1/scales^2
        eig = (data[f"w::{m}::eigenvalues"] if f"w::{m}::eigenvalues" in data.files
               else 1.0 / scales ** 2 if scaling == "pr" else None)
        whiteners[m] = SpaceWhitener(
            name=m,
            features=list(meta["member_features"][m]),
            mean=data[f"w::{m}::mean"],
            std=data[f"w::{m}::std"],
            components=data[f"w::{m}::components"],
            scales=scales,
            participation_ratio=float(meta["member_pr"][m]),
            structural_fill=dict(meta.get("member_structural_fill", {}).get(m, {})),
            undefinable=list(meta.get("member_undefinable", {}).get(m, [])),
            scaling=scaling,
            eigenvalues=eig,
        )
    bm = BlockMap(
        members=list(meta["members"]),
        whiteners=whiteners,
        block_mean=data["block_mean"],
        block_components=data["block_components"],
        block_eigenvalues=data["block_eigenvalues"],
        block_cov=meta.get("block_cov", "complete"),
        n_negative_eigenvalues=int((meta.get("null_policy") or {}).get("n_negative_eigenvalues") or 0),
    )
    return BlockFit(block=meta["block"], members=list(meta["members"]), k=int(meta["k"]),
                    map=bm, labels=[], curve=[], manifest=meta)


def check_fit(fit: BlockFit, spaces: dict[str, SpaceMatrix], *, groups: Sequence | None = None,
              r2_min: float = 0.5, alpha: float = 0.01, k_nn: int = DEFAULT_K, n_perm: int = 250,
              eval_n: int | None = 5000, block_size: int | None = None,
              random_state: int = 0, min_rows_per_k: int = MIN_ROWS_PER_K,
              min_spread: float = MIN_SPREAD) -> list[dict]:
    """The subsumption criterion for every member on an arbitrary table (no refit).

    A member the table cannot score (see :func:`unscoreable_reason`) gets a
    row with ``passed`` = None and the reason in ``unscoreable``; the other
    members are scored as usual.
    """
    _check_perm_floor(n_perm, alpha)
    _check_eval_blocks(eval_n, block_size)
    for m in fit.members:
        if m not in spaces:
            raise SpaceError(f"member '{m}' missing from the table; have {sorted(spaces)}")
    # A schema <= 1.3 fit carries a frozen sentinel and is checked as it was
    # fitted (fill applied to the target too). A masked fit (1.4) fills
    # nothing: each member is scored on the rows where it is present.
    picked = {m: apply_structural_fill(select_features(spaces[m], fit.map.whiteners[m].features),
                                       fit.map.whiteners[m].structural_fill)
              for m in fit.members}
    aligned, labels = align_spaces(picked)
    if groups is not None and len(groups) != len(labels):
        raise SpaceError("groups must have one entry per aligned row")
    aligned, labels, drop = _drop_undefinable(fit, aligned, labels)
    if groups is not None and drop.any():
        groups = [x for x, d in zip(groups, drop) if not d]
    S = fit.map.scores(aligned, k=fit.k)
    placed = np.isfinite(S).all(axis=1)
    out = []
    for m in fit.members:
        mc = _check_present(S, aligned[m].X, member_present(aligned[m]), placed, member=m,
                            k=fit.k, fold=0, groups=groups, k_nn=k_nn, n_perm=n_perm,
                            eval_n=eval_n, block_size=block_size, random_state=random_state,
                            metric=metric_for_rank(fit.map.whiteners[m].rank),
                            min_rows_per_k=min_rows_per_k, whitener=fit.map.whiteners[m],
                            min_spread=min_spread)
        row = asdict(mc)
        row["passed"] = mc.passes(r2_min, alpha)
        out.append(row)
    return out
