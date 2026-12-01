"""Relations between fitted blocks: the shared directions two blocks carry.

A relation is a frozen cross-validated CCA between the score tables of two
fitted private blocks (``space project`` output), on rows that pair them —
an image and its captions, a film frame and its audio window. It answers the
question :mod:`psytwill.decompose` measures (how many directions do two
spaces share, and how strongly) and then *keeps* the answer as a versioned
map, so either side alone can be placed in the shared coordinates: an image
through the V side, a text through the L side.

Conventions (psytwill-space, DECIDED 2026-10-01):

- **k is a prefix.** The count is the leading run of components whose
  held-out correlation is at least ``r_min`` (default sqrt(.5), i.e. half the
  variance shared) and clears the permutation null (permutation p at most
  ``prefix_alpha``, the rule :func:`psytwill.decompose.cv_cca` counts shared
  components by; an ``n_perm`` whose smallest p is above it is refused). The saved directions are
  the top k, so a component past the first failure is never kept. The
  non-contiguous count is recorded beside k.
- **k = 0 is refused**, not saved: a measured absence is a fact about the
  pair, recorded with its evidence in the space release, not an empty map.
- **Inputs are pinned.** Each score table's sidecar names the block manifest
  it was projected through; the relation records that manifest's sha256, and
  ``check`` / ``project`` refuse a table projected through any other.
- **So is the view.** A side records the block view its scores were read in
  (``space project --view``: ``covariance`` or ``whitened``), and a table in
  the other view is refused: the map would accept it and return wrong
  coordinates. A sidecar or manifest written before views were recorded is
  the covariance view, the only one there was.
- **Pairing is declared, never inferred.** Rows join on named key columns.
  A side with several rows per join key must declare how they pool.
- **Subspace stability is reported, not gated** (v0.1): each fold's top-k
  map is applied to every row and compared with the full fit's.
- **Coupling is per register** (DECIDED 2026-10-10, psytwill-space 0.2.0).
  One pooled coupling is calibrated only on average across registers
  (space-prior, space-timescale and l-hub each measured this), so a relation
  fitted with registers keeps, for each, the joint mean and covariance of its
  top-k variates [a, b] on that register's fit rows. From them
  :meth:`RelationFit.conditional` gives E[one side | the other] and the
  residual covariance, full or per direction (l-hub's register-specific
  coupling is the per-direction reading). The register key is the corpus
  label read from each row's ``ext-<corpus>-*`` id, as ``space fit
  --corpora-from-label`` reads it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from psytwill import __version__
from psytwill.compare import block_permutation
from psytwill.decompose import (
    DEFAULT_PREFIX_ALPHA,
    CcaMap,
    _centred,
    _colwise_corr,
    _cv_cca,
    _permuted_corr,
    _Whitener,
    cv_splits,
    fit_cca,
)
from psytwill.exceptions import InputError, SpaceError
from psytwill.space import BLOCK_VIEWS

#: 1.1: `fixed_k` (k given from outside, or null) and `prefix_k` (the measured
#: prefix count, which equals k unless k was fixed).
#: 1.2: `register_key` (null, or how the register was read) and `per_register`
#: ({register: {n, r, full_rank}}, null without registers); the weights carry
#: `reg::<register>::mean` (2k,) and `reg::<register>::cov` (2k, 2k), the
#: joint moments of the top-k variates [a, b] on that register's fit rows.
#: 1.3: each side records `view`, the block view its scores were read in.
#: A side without it (schema <= 1.2) was fitted on the covariance view.
#: 1.4: each `per_register` entry carries `fit`: true for a register among the
#: fit rows, false for a coupling-only register that `relate registers` added
#: through the frozen map (an entry without `fit`, schema <= 1.3, is a fit
#: register). Coupling-only entries also carry `key` (how their rows were
#: labelled), `n_dropped_nan` and `tables` (the sha256-pinned score tables they
#: were read from). The manifest's `derived_from` lists the relation manifests
#: it was derived from, oldest first; the map is theirs, unchanged.
RELATE_SCHEMA_VERSION = "1.4"
#: The view of a score table or relation side that does not record one: views
#: arrived with `space project --view` (psytwill 0.44.0), and before it every
#: table was the covariance view.
LEGACY_VIEW = "covariance"
#: How `relate fit --registers-from-label` keys a row's register.
REGISTER_FROM_LABEL = "corpus from the first join column's ext-<corpus>-* id ('internal' otherwise)"
DEFAULT_R_MIN = math.sqrt(0.5)
POOLS = ("none", "mean")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# score tables
# --------------------------------------------------------------------------


@dataclass
class ScoreTable:
    """A ``space project`` output: key columns + ``<block>_###`` score columns."""

    path: Path
    frame: pd.DataFrame
    block: str
    key: list[str]
    columns: list[str]
    manifest: Path
    manifest_sha256: str
    view: str = LEGACY_VIEW


def _sidecar(path: Path) -> Path:
    return path.parent / (path.name.removesuffix(path.suffix) + ".meta.json")


def read_scores(path: str | Path) -> ScoreTable:
    """Read a block score table and pin it to the block manifest it came from."""
    p = Path(path)
    side = _sidecar(p)
    if not side.exists():
        raise InputError(
            f"{p} has no sidecar {side.name}, so the block it was projected through is unknown. "
            "Write score tables with `psytwill space project`, which records it."
        )
    meta = json.loads(side.read_text())
    manifest = Path(meta["space"])
    if not manifest.exists():
        raise InputError(
            f"{side.name} names block manifest {manifest}, which does not exist. Re-project the "
            "table, or restore the manifest at that path."
        )
    frame = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    block = meta["block"]
    columns = sorted((c for c in frame.columns if c.startswith(f"{block}_") and c[len(block) + 1:].isdigit()),
                     key=lambda c: int(c[len(block) + 1:]))
    if len(columns) != int(meta["k"]):
        raise InputError(f"{p}: {len(columns)} `{block}_###` columns but the sidecar says k = {meta['k']}")
    key = meta["key"].split(",")
    view = meta.get("view", LEGACY_VIEW)
    if view not in BLOCK_VIEWS:
        raise InputError(f"{side.name} names view {view!r}, which is not a block view {BLOCK_VIEWS}")
    return ScoreTable(path=p, frame=frame, block=block, key=key, columns=columns,
                      manifest=manifest, manifest_sha256=sha256_file(manifest), view=view)


def _pooled(t: ScoreTable, join: Sequence[str], pool: str) -> tuple[pd.DataFrame, int]:
    missing = [j for j in join if j not in t.frame.columns]
    if missing:
        raise SpaceError(f"{t.path.name} has no join column(s) {missing}; its key is {t.key}")
    n_null = int(t.frame[list(join)].isna().any(axis=1).sum())
    if n_null:
        raise SpaceError(f"{t.path.name}: {n_null} row(s) have a null join key {list(join)}; "
                         "they would drop out of the pairing uncounted")
    if len(t.frame) == 0:
        raise SpaceError(f"{t.path.name} has no rows to pair")
    sizes = t.frame.groupby(list(join), sort=False).size()
    per_key = int(sizes.max())
    if per_key > 1 and pool == "none":
        raise SpaceError(
            f"{t.path.name} has up to {per_key} rows per join key {list(join)} "
            f"({int((sizes > 1).sum())} keys repeat). Declare how they pool "
            f"(`--pool-{{a,b}} mean`), or join on a finer key."
        )
    g = t.frame.groupby(list(join), sort=True)[t.columns]
    return (g.mean() if per_key > 1 else g.first()), per_key


def pair_tables(a: ScoreTable, b: ScoreTable, join: Sequence[str], *, pool_a: str = "none",
                pool_b: str = "none", exclude_ids: set[str] | None = None):
    """Rows paired on ``join`` (sorted by key), with per-side pooling applied."""
    for pool in (pool_a, pool_b):
        if pool not in POOLS:
            raise SpaceError(f"pool {pool!r} is not one of {POOLS}")
    A, per_a = _pooled(a, join, pool_a)
    B, per_b = _pooled(b, join, pool_b)
    idx = A.index.intersection(B.index).sort_values()
    n_paired = len(idx)
    excluded: dict[str, int] = {}
    if exclude_ids:
        first = pd.Index(idx.get_level_values(0) if isinstance(idx, pd.MultiIndex) else idx).astype(str)
        hit = first.isin(exclude_ids)
        excluded = first[hit].value_counts().to_dict()
        idx = idx[~hit]
    if len(idx) == 0:
        raise SpaceError(f"{a.path.name} and {b.path.name} share no {list(join)} key")
    info = dict(n_a_only=int(len(A.index.difference(B.index))), n_b_only=int(len(B.index.difference(A.index))),
                rows_per_key_a=per_a, rows_per_key_b=per_b, n_paired=int(n_paired),
                n_excluded=int(sum(excluded.values())), _excluded_by_id=excluded)
    return idx, A.loc[idx].to_numpy(float), B.loc[idx].to_numpy(float), info


# --------------------------------------------------------------------------
# the fit
# --------------------------------------------------------------------------


@dataclass
class RegisterMoments:
    """Joint moments of one register's top-k variates [a, b] on its fit rows."""

    n: int
    mean: np.ndarray  # (2k,)
    cov: np.ndarray  # (2k, 2k), ddof = 1


@dataclass
class RelationFit:
    name: str
    k: int
    map: CcaMap  # truncated to the top k directions
    manifest: dict = field(default_factory=dict)
    registers: dict[str, RegisterMoments] = field(default_factory=dict)

    def project(self, X: np.ndarray, side: str) -> np.ndarray:
        if side == "a":
            return self.map.transform_a(X, self.k)
        if side == "b":
            return self.map.transform_b(X, self.k)
        raise SpaceError(f"side must be 'a' or 'b', not {side!r}")

    def conditional(self, register: str, given: str = "a", *, diagonal: bool = False):
        """The Gaussian coupling of one register: ``(coef, intercept, resid_cov)`` with
        E[other | given] = intercept + P_given @ coef.T and Cov[other | given] = resid_cov,
        in relation variates (``project`` output).

        ``diagonal`` couples each direction only with its own partner (the per-direction
        regression l-hub scored as the register-specific coupling); otherwise the full
        regression across the k directions, with the full residual covariance.
        """
        if register not in self.registers:
            have = sorted(self.registers) or "none (fitted without registers)"
            raise SpaceError(f"relation {self.name} has no register {register!r}; have {have}")
        if given not in ("a", "b"):
            raise SpaceError(f"given must be 'a' or 'b', not {given!r}")
        m, k = self.registers[register], self.k
        if m.n < 2:
            raise SpaceError(f"relation {self.name}: register {register!r} has {m.n} fit row(s), so it has no "
                             "covariance and no coupling is defined")
        if m.n <= 2 * k and not diagonal:
            raise SpaceError(f"relation {self.name}: register {register!r} has {m.n} fit rows <= 2k = {2 * k}, "
                             "so its joint covariance is singular; only the per-direction coupling "
                             "(diagonal=True) is defined")
        g, o = (slice(0, k), slice(k, 2 * k)) if given == "a" else (slice(k, 2 * k), slice(0, k))
        mu_g, mu_o = m.mean[g], m.mean[o]
        Cgg, Coo, Cog = m.cov[g, g], m.cov[o, o], m.cov[o, g]
        if not (np.diag(Cgg) > 0).all():
            raise SpaceError(f"relation {self.name}: register {register!r} has a side-{given} variate with zero "
                             "variance on its fit rows, so nothing can be regressed on it")
        if diagonal:
            coef = np.diag(np.diag(Cog) / np.diag(Cgg))
            resid = np.diag(np.diag(Coo) - np.diag(Cog) ** 2 / np.diag(Cgg))
        else:
            try:
                coef = np.linalg.solve(Cgg, Cog.T).T
            except np.linalg.LinAlgError as e:
                raise SpaceError(f"relation {self.name}: register {register!r} has a singular side-{given} "
                                 "covariance, so the full coupling is undefined; use diagonal=True") from e
            resid = Coo - coef @ Cog.T
            resid = (resid + resid.T) / 2
        return coef, mu_o - coef @ mu_g, resid


def _prefix(ok: np.ndarray) -> int:
    return int(np.argmin(np.append(ok, False)))


def _subspace_overlap(P: np.ndarray, Q: np.ndarray) -> float:
    """Mean squared canonical correlation between two n x k variate sets (1 = same span)."""
    qp, _ = np.linalg.qr(P - P.mean(axis=0))
    qq, _ = np.linalg.qr(Q - Q.mean(axis=0))
    s = np.linalg.svd(qp.T @ qq, compute_uv=False)
    return float(np.mean(np.clip(s, 0.0, 1.0) ** 2))


def fit_relation(X: np.ndarray, Y: np.ndarray, *, name: str, groups: Sequence | None = None,
                 n_splits: int = 5, n_perm: int = 250, block_size: int | None = None,
                 r_min: float = DEFAULT_R_MIN, rank_cap: int | None = None,
                 prefix_alpha: float = DEFAULT_PREFIX_ALPHA, random_state: int = 0,
                 fixed_k: int | None = None, registers: Sequence | None = None,
                 register_key: str | None = None) -> RelationFit:
    """Count the shared prefix by CV-CCA, then freeze the top-k map on every row.

    ``fixed_k`` freezes the map at a k given from outside (a baseline matched
    to another relation's k); the prefix count is still measured and recorded,
    as a diagnostic that does not move k.

    ``registers`` (one label per row) keeps each register's joint moments of
    the frozen top-k variates, for :meth:`RelationFit.conditional`; k and the
    map are fitted on all rows as before. ``register_key`` says how the labels
    were read and is recorded beside them.
    """
    if len(X) != len(Y):
        raise SpaceError(f"{name}: the sides must hold the same paired rows ({len(X)} != {len(Y)})")
    if groups is not None and len(groups) != len(X):
        raise SpaceError(f"{name}: groups must have one label per row ({len(groups)} != {len(X)})")
    keep = np.isfinite(X).all(axis=1) & np.isfinite(Y).all(axis=1)
    if registers is not None and len(registers) != len(keep):
        raise SpaceError(f"{name}: registers must have one label per row ({len(registers)} != {len(keep)})")
    X, Y = X[keep], Y[keep]
    g = None if groups is None else np.asarray(groups)[keep]
    reg = None if registers is None else np.asarray(registers).astype(str)[keep]
    rc = rank_cap or max(X.shape[1], Y.shape[1]) + 16
    res, fold_maps = _cv_cca(X, Y, groups=g, n_splits=n_splits, rank_cap=rc, n_perm=n_perm,
                             block_size=block_size, prefix_alpha=prefix_alpha, random_state=random_state)
    r_cv = np.asarray(res.r_cv)
    ok = r_cv >= r_min
    if n_perm:
        ok &= np.asarray(res.p_values) <= prefix_alpha  # the rule cv_cca's shared_dims uses
    k = _prefix(ok) if fixed_k is None else int(fixed_k)
    if fixed_k is not None and not 1 <= k <= len(r_cv):
        raise SpaceError(f"{name}: fixed k {k} is outside 1..{len(r_cv)} canonical components")
    if k == 0:
        why = (f"no component reaches held-out r >= {r_min:.3f} (first {r_cv[0]:.3f})" if r_cv[0] < r_min else
               f"the first component's held-out r {r_cv[0]:.3f} does not clear the permutation null "
               f"(p {res.p_values[0]:.4f} > prefix_alpha {prefix_alpha})")
        raise SpaceError(
            f"{name}: {why}, so the "
            "measured shared k is 0. A relation is not saved for an absent pair; record the absence "
            "and its evidence in the space release (`psytwill space release --absent`)."
        )
    full = fit_cca(X, Y, rc)
    if len(full.r) < k:
        # the whitener keeps s > tol * s[0]; all-row centring can raise s[0] (a between-fold mean
        # shift) and drop a direction every fold kept, so the full map can hold fewer than k
        raise SpaceError(
            f"{name}: k = {k} but the full fit has only {len(full.r)} canonical direction(s): its "
            f"whitener rank on all rows is a {full.wa.rank} / b {full.wb.rank}, against a fold minimum "
            f"of a {res.rank_x} / b {res.rank_y}. Rescale the columns to comparable units, or check "
            "for a large offset between groups."
        )
    top = CcaMap(wa=full.wa, wb=full.wb, U=full.U[:, :k], Vt=full.Vt[:k], r=full.r[:k])
    Pa, Pb = top.transform_a(X), top.transform_b(Y)
    top.r = _colwise_corr(Pa, Pb)  # the exact in-sample r, not the (n - 1) / n singular value

    # cv_cca's own fold fits: the rows here are all finite, so its folds are these rows'. It fitted
    # float64 copies, so other input dtypes refit each fold in the caller's dtype instead.
    if not (np.asarray(X).dtype == np.float64 and np.asarray(Y).dtype == np.float64):
        fold_maps = (fit_cca(X[train], Y[train], rc) for train, _ in cv_splits(len(X), g, n_splits, random_state))
    stab = {"a": [], "b": []}
    for fm in fold_maps:
        stab["a"].append(_subspace_overlap(fm.transform_a(X, k), Pa))
        stab["b"].append(_subspace_overlap(fm.transform_b(Y, k), Pb))

    manifest = {
        "relate_schema_version": RELATE_SCHEMA_VERSION,
        "psytwill_version": __version__,
        "fitted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "kind": "relation",
        "name": name,
        "k": k,
        "k_rule": ("fixed (given; the prefix count below is a diagnostic)" if fixed_k is not None else
                   f"prefix: held-out r >= r_min{' and permutation p <= prefix_alpha' if n_perm else ''}"),
        "fixed_k": None if fixed_k is None else int(fixed_k),
        "prefix_k": int(_prefix(ok)),
        "r_min": r_min,
        "count_r_ge_min": int((r_cv >= r_min).sum()),
        "n_rows": int(len(X)),
        "n_dropped_nan": int((~keep).sum()),
        "grouped": g is not None,
        "n_splits": res.n_splits,
        "rank_cap": rc,
        "rank_a": int(full.wa.rank),
        "rank_b": int(full.wb.rank),
        "n_perm": n_perm,
        "block_size": block_size,
        "prefix_alpha": prefix_alpha,
        "random_state": random_state,
        "r_insample": [float(v) for v in top.r],
        "r_cv": [float(v) for v in r_cv],
        "r_train": [float(v) for v in res.r_train],
        "null_q": [float(v) for v in res.null_q],
        "subspace_stability": {
            side: {"per_fold": [round(v, 6) for v in vals], "mean": float(np.mean(vals)),
                   "min": float(np.min(vals)),
                   "measure": "mean squared canonical correlation, fold top-k vs full top-k variates, all rows"}
            for side, vals in stab.items()
        },
    }
    moments = {} if reg is None else register_moments(Pa, Pb, reg)
    manifest["register_key"] = None if reg is None else (register_key or "given")
    manifest["per_register"] = None if reg is None else {
        name_: {"n": m.n, "r": [float(v) for v in _register_r(m, k)],
                # a covariance from n <= 2k rows is singular: kept and flagged; `conditional` then
                # gives only the per-direction coupling
                "full_rank": bool(m.n > 2 * k), "fit": True}
        for name_, m in moments.items()
    }
    return RelationFit(name=name, k=k, map=top, manifest=manifest, registers=moments)


def register_moments(Pa: np.ndarray, Pb: np.ndarray, registers: Sequence) -> dict[str, RegisterMoments]:
    """Joint mean and covariance of the variates [a, b] within each register."""
    J = np.concatenate([Pa, Pb], axis=1)
    reg = np.asarray(registers).astype(str)
    out = {}
    for r in sorted(set(reg.tolist())):
        rows = J[reg == r]
        cov = np.cov(rows, rowvar=False, ddof=1) if len(rows) > 1 else np.full((J.shape[1],) * 2, np.nan)
        out[r] = RegisterMoments(n=int(len(rows)), mean=rows.mean(axis=0), cov=np.atleast_2d(cov))
    return out


def add_registers(fit: RelationFit, X: np.ndarray, Y: np.ndarray, registers: Sequence, *, key: str,
                  tables: dict | None = None, source: dict | None = None) -> RelationFit:
    """Coupling-only registers: the joint moments of the FROZEN map's variates on paired rows
    it was not fitted on (another corpus, say), added beside the fit's own registers.

    k, the map and every fit statistic are unchanged; only ``registers`` and the manifest's
    ``per_register`` grow, with each new entry flagged ``fit: false``. A register's moments are
    computed exactly as :func:`fit_relation` computes a fit register's, so :meth:`RelationFit.conditional`
    reads both alike. Unlike a fit register's, a coupling-only register's r is out of sample for
    the map. Rows with a NaN on either side are dropped, as :func:`check_relation` drops them.
    A register name the relation already has is refused: a fit register is never overwritten,
    and replacing an added one means deriving again from the manifest before it.

    ``source`` names the manifest this derivation starts from ({manifest, manifest_sha256});
    it is appended to ``derived_from``.
    """
    reg = np.asarray(registers, dtype=object).astype(str)
    if len(reg) != len(X) or len(X) != len(Y):
        raise SpaceError(f"add_registers needs one label per paired row: {len(reg)} labels, "
                         f"{len(X)} side-a rows, {len(Y)} side-b rows")
    keep = np.isfinite(X).all(axis=1) & np.isfinite(Y).all(axis=1)
    if not keep.any():
        raise SpaceError(f"relation {fit.name}: no paired row is finite on both sides; nothing to add")
    clash = sorted(set(reg[keep].tolist()) & set(fit.registers))
    if clash:
        raise SpaceError(f"relation {fit.name} already has register(s) {clash}; a register is added once. "
                         "Name it differently (--register), or derive again from the manifest that lacks it")
    new = register_moments(fit.project(X[keep], "a"), fit.project(Y[keep], "b"), reg[keep])
    manifest = json.loads(json.dumps(fit.manifest))
    manifest["relate_schema_version"] = RELATE_SCHEMA_VERSION
    per = dict(manifest.get("per_register") or {})
    for r in per.values():
        r.setdefault("fit", True)  # schema <= 1.3: every entry is a fit register
    k = fit.k
    for name_, m in new.items():
        per[name_] = {"n": m.n, "r": [float(v) for v in _register_r(m, k)], "full_rank": bool(m.n > 2 * k),
                      "fit": False, "key": key, "n_dropped_nan": int(((reg == name_) & ~keep).sum()),
                      "tables": tables}
    manifest["per_register"] = per
    if source is not None:
        manifest["derived_from"] = list(manifest.get("derived_from") or []) + [source]
    return RelationFit(name=fit.name, k=k, map=fit.map, manifest=manifest, registers={**fit.registers, **new})


def _register_r(m: RegisterMoments, k: int) -> np.ndarray:
    """Per-direction correlation of a_j with b_j within the register."""
    d = np.diag(m.cov)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.diag(m.cov[:k, k:]) / np.sqrt(d[:k] * d[k:])


def register_labels(idx: pd.Index) -> np.ndarray:
    """One register per paired row: see :data:`REGISTER_FROM_LABEL`."""
    from psytwill.fitcorpus import is_external, parse_ext_id

    first = (idx.get_level_values(0) if isinstance(idx, pd.MultiIndex) else idx).astype(str)
    return np.array([parse_ext_id(i)[0] if is_external(i) else "internal" for i in first])


def relate_tables(a: ScoreTable, b: ScoreTable, *, name: str, join: Sequence[str], pool_a: str = "none",
                  pool_b: str = "none", exclude_ids: set[str] | None = None, exclude_ids_file: str | None = None,
                  groups_from_label: bool = False, registers_from_label: bool = False,
                  scope: str | None = None, **fit_kw) -> RelationFit:
    """Pair two block score tables, fit the relation, and pin both inputs in its manifest."""
    idx, X, Y, info = pair_tables(a, b, join, pool_a=pool_a, pool_b=pool_b, exclude_ids=exclude_ids)
    excluded_by_id = info.pop("_excluded_by_id")
    groups = None
    if groups_from_label:
        groups = (idx.get_level_values(0) if isinstance(idx, pd.MultiIndex) else idx).astype(str).to_numpy()
    if registers_from_label:
        fit_kw.update(registers=register_labels(idx), register_key=REGISTER_FROM_LABEL)
    fit = fit_relation(X, Y, name=name, groups=groups, **fit_kw)
    fit.manifest["sides"] = {
        side: {"block": t.block, "manifest": str(t.manifest), "manifest_sha256": t.manifest_sha256,
               "block_k": len(t.columns), "view": t.view, "scores": str(t.path), "key": t.key, "pool": pool}
        for side, t, pool in (("a", a, pool_a), ("b", b, pool_b))
    }
    fit.manifest["join"] = list(join)
    fit.manifest["pairing"] = info
    fit.manifest["n_excluded_ids"] = len(exclude_ids or ())
    fit.manifest["exclude_ids_file"] = exclude_ids_file
    fit.manifest["scope"] = scope
    fit.manifest["row_accounting"] = relation_accounting(info, excluded_by_id, exclude_ids_file,
                                                         n_rows=fit.manifest["n_rows"],
                                                         n_dropped_nan=fit.manifest["n_dropped_nan"])
    return fit


def relation_accounting(info: dict, excluded_by_id: dict, exclude_ids_file: str | None, *,
                        n_rows: int, n_dropped_nan: int) -> dict:
    """A relation's ``row_accounting`` (rule 3d.3): the join keys either side holds
    (after pooling), less the keys only one side holds, the --exclude-ids keys by
    declared reason, and the pairs with a NaN on either side, = the rows fitted."""
    from collections import Counter

    from psytwill.exclusions import accounting, read_declaration, reason_of_id, removal

    decl = read_declaration(exclude_ids_file) if exclude_ids_file else None
    by_reason: Counter = Counter()
    for sid, n in excluded_by_id.items():
        by_reason[reason_of_id(decl, sid)] += int(n)
    return accounting(
        source=info["n_paired"] + info["n_a_only"] + info["n_b_only"],
        removed=removal(exclude_ids_file, by_reason, role="exclude_ids"),
        counted={"a_only": info["n_a_only"], "b_only": info["n_b_only"], "nan_either_side": n_dropped_nan},
        kept=n_rows)


@dataclass
class RelationCheck:
    r: np.ndarray
    null_q: np.ndarray
    count: int
    """Components at ``r >= r_min`` and, when ``n_perm > 0``, ``r > null_q``."""
    prefix: int
    """The leading run of such components."""
    n: int


def check_relation(fit: RelationFit, X: np.ndarray, Y: np.ndarray, *, n_perm: int = 200,
                   block_size: int | None = None, alpha: float = 0.01, random_state: int = 0) -> RelationCheck:
    """Per-component r of the FROZEN map on paired rows the fit may never have seen.

    A component reproduces when its r reaches the fit's ``r_min`` and, when
    ``n_perm > 0``, exceeds its permutation null quantile at ``1 - alpha``;
    ``count`` and ``prefix`` count those, as the fit's k rule counts the fit's.
    """
    keep = np.isfinite(X).all(axis=1) & np.isfinite(Y).all(axis=1)
    if keep.sum() < 3:
        raise SpaceError(f"relation {fit.name}: only {int(keep.sum())} paired row(s) are finite on both sides; "
                         "a held-out correlation needs at least 3")
    Pa, Pb = fit.project(X[keep], "a"), fit.project(Y[keep], "b")
    r = _colwise_corr(Pa, Pb)
    rng = np.random.RandomState(random_state)
    ca, cb = _centred(Pa), _centred(Pb)
    null = np.array([_permuted_corr(ca, cb, block_permutation(len(Pb), rng, block_size)) for _ in range(n_perm)])
    q = np.quantile(null, 1 - alpha, axis=0) if n_perm else np.full(len(r), np.nan)
    rm = fit.manifest["r_min"]
    ok = r >= rm
    if n_perm:
        ok &= r > q
    return RelationCheck(r=r, null_q=q, count=int(ok.sum()), prefix=_prefix(ok), n=int(keep.sum()))


# --------------------------------------------------------------------------
# persistence
# --------------------------------------------------------------------------


def save_relation(fit: RelationFit, out_dir: str | Path, *, stem: str | None = None) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = stem or f"{fit.name}_v{RELATE_SCHEMA_VERSION.split('.')[0]}"
    m = fit.map
    npz = out / f"{stem}.npz"
    reg = {}
    for r, mo in fit.registers.items():
        reg[f"reg::{r}::mean"], reg[f"reg::{r}::cov"] = mo.mean, mo.cov
    np.savez_compressed(npz, a_mean=m.wa.mean, a_components=m.wa.components, a_scale=m.wa.scale,
                        b_mean=m.wb.mean, b_components=m.wb.components, b_scale=m.wb.scale,
                        U=m.U, Vt=m.Vt, r=m.r, **reg)
    meta = dict(fit.manifest)
    meta["weights"] = npz.name
    manifest = out / f"{stem}.json"
    manifest.write_text(json.dumps(meta, indent=2))
    return npz, manifest


def load_relation(manifest_path: str | Path) -> RelationFit:
    mp = Path(manifest_path)
    meta = json.loads(mp.read_text())
    if meta.get("kind") != "relation":
        raise InputError(f"{mp} is not a relation manifest (kind = {meta.get('kind')!r})")
    d = np.load(mp.parent / meta["weights"])
    cm = CcaMap(wa=_Whitener(mean=d["a_mean"], components=d["a_components"], scale=d["a_scale"]),
                wb=_Whitener(mean=d["b_mean"], components=d["b_components"], scale=d["b_scale"]),
                U=d["U"], Vt=d["Vt"], r=d["r"])
    regs = {r: RegisterMoments(n=int(v["n"]), mean=d[f"reg::{r}::mean"], cov=d[f"reg::{r}::cov"])
            for r, v in (meta.get("per_register") or {}).items()}
    return RelationFit(name=meta["name"], k=int(meta["k"]), map=cm, manifest=meta, registers=regs)


def side_view(manifest: dict, side: str) -> str:
    """The block view side ``side`` was fitted on; covariance for a manifest
    written before sides recorded it (schema <= 1.2, see :data:`LEGACY_VIEW`)."""
    return manifest["sides"][side].get("view", LEGACY_VIEW)


def require_side(fit: RelationFit, table: ScoreTable, side: str) -> None:
    """Refuse a score table projected through any block manifest but the one fitted on,
    or read in any view but the one fitted on."""
    want = fit.manifest["sides"][side]
    if table.manifest_sha256 != want["manifest_sha256"]:
        raise SpaceError(
            f"{table.path.name} was projected through {table.manifest} (block {table.block}), but "
            f"side {side!r} of relation {fit.name} was fitted on {want['manifest']} "
            f"(block {want['block']}, sha256 {want['manifest_sha256'][:12]}…). Re-project the table "
            "through that block, or refit the relation on this one."
        )
    view = side_view(fit.manifest, side)
    if table.view != view:
        raise SpaceError(
            f"{table.path.name} holds block {table.block} scores in the {table.view} view, but side {side!r} "
            f"of relation {fit.name} was fitted on the {view} view; the map would return wrong coordinates. "
            f"Re-project the table with `psytwill space project --view {view}`, or refit the relation on "
            f"{table.view} scores."
        )
