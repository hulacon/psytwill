"""Read-time metric views of a ``pr`` block (psytwill-space 0.3.0 rules 3e.2, 4.2-4.4, 9.4-9.5).

The stored product of a block is its scores S (rows x k, the covariance view)
together with the basis that made them: the block components V_k and each
member's eigenvalues Λ. The metric is a separate product, chosen when the
scores are read. A view has three knobs:

- ``alpha`` (α) sets how far the per-member whitening is undone. At α = 1 the
  members are as stored, each whitened direction at unit variance. At α = 0
  each direction is back at its own variance, so a member weighs by its
  spread.
- ``g`` is one weight per member. A member absent from any row of the read
  gets g = 0. That weight is fixed once per read over the rows being
  compared, never row by row, because two rows measured with different
  weights are not in the same metric. A member's slice is never rebuilt from
  the block on a row where the member is absent: that would create a value
  no extractor produced.
- ``k`` (k′ ≤ the scores' k) keeps the first k′ block components.

The view itself is

    Y = S[:, :k] · V_k[:, cols] · diag(g_m · λ^((1-α)/2))      cols = members with g > 0

It is exact at full rank. At k it keeps the part of the α-weighted geometry
that lies in the block's k-dim subspace. Every read that depends only on the
Gram matrix Y·Yᵀ depends only on the k x k matrix

    M = A·Aᵀ,    A = V_k[:, cols] · diag(g_m · λ^((1-α)/2)),

so the scores can be written in a k-column factor form Z = S·L with
L·Lᵀ = M. Cosine, Euclidean distance, RSA and kernel ridge all read Z
exactly as they read Y. A read that looks at single coordinates (a lasso, a
per-feature weight) needs Y itself, which :func:`metric_view` returns.

At α = 1 with g = 1 on every member, Y = S·V_k. V_k has orthonormal rows, so
Y·Yᵀ = S·Sᵀ: the stored scores are this view.

**Read-time k′.** Truncating S to k′ < k equals re-projecting at k′ only for
rows with every member present, where the block projection is orthogonal.
A row placed by least squares on fewer members moves when k changes (rule
5.5: gated rows are re-projected at k′ from member features, never truncated
from k). :func:`apply_view` therefore refuses k′ below the scores' k
whenever a member is absent from any row, and asks for ``space project --k``
instead.

**Named views** live in one version-keyed ``views.json`` per block. Fit
manifests are sha-pinned, and a view learned after the fit (P4) cannot be
written into one. Each record has a ``g_rule``:

- ``as_stored``: the scores as written, α 1, g 1 on every member, presence
  ignored. This is what fitted reads use.
- ``presence``: g = 1 on the members present on every row of the read and
  0 otherwise, at a declared α.
- ``weights``: declared or learned per-member weights, still 0 on members
  absent from any row of the read.

Each record also has a ``source`` (as_stored | presence | learned | declared)
and an optional ``flag``. A block with no learned view ships presence g,
flagged (rule 9.4).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from psytwill.exceptions import SpaceError

VIEWS_SCHEMA_VERSION = "1.0"
VIEW_RULE = "psytwill-space 0.3.0 rules 3e.2, 4.2-4.4, 9.4-9.5"
G_RULES = ("as_stored", "presence", "weights")
SOURCES = ("as_stored", "presence", "learned", "declared")
#: relative singular-value floor below which a factor direction is dropped
FACTOR_REL_TOL = 1e-12


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------
# the view spec
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ViewSpec:
    """One named view: a rule for (α, g, k′), resolved against a read's rows by :func:`resolve_view`."""

    name: str
    g_rule: str
    alpha: float | None = None
    #: per-member weights (``g_rule`` "weights" only); every block member named
    weights: dict | None = None
    #: read-time k′ (None = the scores' k)
    k: int | None = None
    source: str = "declared"
    flag: str | None = None
    note: str | None = None

    def __post_init__(self):
        if not self.name or not str(self.name).replace("-", "").replace("_", "").isalnum():
            raise SpaceError(f"view name {self.name!r}: use letters, digits, '-' and '_'")
        if self.g_rule not in G_RULES:
            raise SpaceError(f"view {self.name!r}: g_rule {self.g_rule!r} is not one of {G_RULES}")
        if self.source not in SOURCES:
            raise SpaceError(f"view {self.name!r}: source {self.source!r} is not one of {SOURCES}")
        for key in ("alpha", "k"):
            if isinstance(getattr(self, key), bool):
                raise SpaceError(f"view {self.name!r}: {key} {getattr(self, key)!r} is a boolean, not a number")
        if self.g_rule == "as_stored":
            if self.alpha not in (None, 1, 1.0) or self.weights is not None:
                raise SpaceError(f"view {self.name!r}: an as_stored view takes no alpha or weights "
                                 "(it is alpha 1, g 1 on every member)")
            if self.source != "as_stored":
                raise SpaceError(f"view {self.name!r}: an as_stored view has source 'as_stored'")
        else:
            if self.alpha is None:
                raise SpaceError(f"view {self.name!r}: a {self.g_rule} view declares its alpha "
                                 "(rule 4.3: a metric read never leaves it unstated)")
            _check_alpha(self.alpha)
        if self.g_rule == "weights":
            if not self.weights:
                raise SpaceError(f"view {self.name!r}: g_rule 'weights' needs per-member weights")
            for m, w in self.weights.items():
                if not (isinstance(w, (int, float)) and not isinstance(w, bool) and math.isfinite(w) and w >= 0):
                    raise SpaceError(f"view {self.name!r}: weight {w!r} on {m!r} is not a finite value >= 0")
            if self.source not in ("learned", "declared"):
                raise SpaceError(f"view {self.name!r}: a weights view is 'learned' or 'declared', "
                                 f"not {self.source!r}")
        elif self.weights is not None:
            raise SpaceError(f"view {self.name!r}: weights belong to g_rule 'weights' only")
        if self.g_rule == "presence" and self.source != "presence":
            raise SpaceError(f"view {self.name!r}: a presence view has source 'presence'")
        if self.k is not None and int(self.k) != self.k:
            raise SpaceError(f"view {self.name!r}: k {self.k!r} is not a whole number")
        if self.k is not None and int(self.k) < 1:
            raise SpaceError(f"view {self.name!r}: k {self.k} must be >= 1")

    def to_record(self) -> dict:
        return {k: v for k, v in asdict(self).items()}

    @classmethod
    def from_record(cls, rec: Mapping) -> "ViewSpec":
        known = {f for f in cls.__dataclass_fields__}
        extra = set(rec) - known
        if extra:
            raise SpaceError(f"view record carries unknown fields {sorted(extra)}")
        return cls(**{k: rec[k] for k in rec})


def as_stored(name: str = "fitted") -> ViewSpec:
    """The scores as written: α 1, g 1 on every member (what fitted reads use)."""
    return ViewSpec(name=name, g_rule="as_stored", source="as_stored")


def _check_alpha(alpha) -> float:
    a = float(alpha)
    if not (math.isfinite(a) and 0.0 <= a <= 1.0):
        raise SpaceError(f"alpha {alpha!r} is outside [0, 1] (1 = members as stored, 0 = each at its own variance)")
    return a


# --------------------------------------------------------------------------
# the maths
# --------------------------------------------------------------------------


def member_slices(bm) -> dict[str, slice]:
    """Each member's columns in the block's concatenated whitened coordinates."""
    out, o = {}, 0
    for m in bm.members:
        r = bm.whiteners[m].rank
        out[m] = slice(o, o + r)
        o += r
    return out


def _require_pr(bm) -> None:
    bad = {m: bm.whiteners[m].scaling for m in bm.members if bm.whiteners[m].scaling != "pr"}
    if bad:
        raise SpaceError(f"a metric view reads a 'pr' block (rule 4.1); members {bad} are scaled otherwise")
    missing = [m for m in bm.members if bm.whiteners[m].eigenvalues is None]
    if missing:
        raise SpaceError(f"members {missing} kept no eigenvalues; the view cannot undo their whitening")


def _g_vector(bm, g: Mapping[str, float]) -> dict[str, float]:
    unknown = sorted(set(g) - set(bm.members))
    if unknown:
        raise SpaceError(f"g names members {unknown} that are not in the block {bm.members}")
    missing = [m for m in bm.members if m not in g]
    if missing:
        raise SpaceError(f"g leaves members {missing} unstated; name every member (0 drops one)")
    out = {}
    for m in bm.members:
        w = float(g[m])
        if not (math.isfinite(w) and w >= 0):
            raise SpaceError(f"g[{m!r}] = {g[m]!r} is not a finite value >= 0")
        out[m] = w
    if not any(out.values()):
        raise SpaceError("g is 0 on every member; the view has no coordinates")
    return out


def _resolve_fit(fit):
    """A BlockFit or a BlockMap; returns (BlockMap, k_max)."""
    bm = getattr(fit, "map", fit)
    k_fit = getattr(fit, "k", None) or bm.k_max
    return bm, int(k_fit)


def _k(k, k_fit: int, k_scores: int | None = None) -> int:
    top = k_fit if k_scores is None else min(k_fit, k_scores)
    k = top if k is None else int(k)
    if not 1 <= k <= top:
        raise SpaceError(f"k {k} is outside 1..{top} (k' <= k: a view can only drop components)")
    return k


def view_weights(fit, alpha: float, g: Mapping[str, float], k: int | None = None
                 ) -> tuple[np.ndarray, list[str]]:
    """A = V_k[:, cols] · diag(g_m · λ^((1-α)/2)) over the members with g > 0, and each column's member."""
    bm, k_fit = _resolve_fit(fit)
    _require_pr(bm)
    a = _check_alpha(alpha)
    gv = _g_vector(bm, g)
    k = _k(k, k_fit)
    V = np.asarray(bm.block_components[:k], dtype=float)
    cols, scale, owner = [], [], []
    for m, s in member_slices(bm).items():
        if gv[m] == 0:
            continue
        lam = np.asarray(bm.whiteners[m].eigenvalues, dtype=float)
        cols.append(np.arange(s.start, s.stop))
        scale.append(gv[m] * lam ** ((1.0 - a) / 2.0))
        owner += [m] * (s.stop - s.start)
    idx = np.concatenate(cols)
    return V[:, idx] * np.concatenate(scale), owner


def metric_view(S: np.ndarray, fit, alpha: float, g: Mapping[str, float], k: int | None = None) -> np.ndarray:
    """Y = S[:, :k] · A (rule 4.2): one column per whitened direction of each member with g > 0.

    ``S`` is the block's covariance-view scores (as ``space project`` writes
    them by default), with at least ``k`` columns. A row with NaN in its first
    ``k`` columns (unplaced at k) stays NaN.
    """
    S = np.asarray(S, dtype=float)
    A, _ = view_weights(fit, alpha, g, _k(k, _resolve_fit(fit)[1], S.shape[1]))
    return S[:, :A.shape[0]] @ A


def metric_matrix(fit, alpha: float, g: Mapping[str, float], k: int | None = None) -> np.ndarray:
    """M = A·Aᵀ (k x k): the pair-distance form, d²(i, j) = Δsᵀ M Δs."""
    A, _ = view_weights(fit, alpha, g, k)
    return A @ A.T


def metric_factor(fit, alpha: float, g: Mapping[str, float], k: int | None = None) -> np.ndarray:
    """L (k x r, r = rank A ≤ k) with L·Lᵀ = M, from the SVD of A.

    Signs are fixed so each column's largest-magnitude entry is positive, so
    the same view always writes the same coordinates.
    """
    A, _ = view_weights(fit, alpha, g, k)
    U, sv, _ = np.linalg.svd(A, full_matrices=False)
    keep = sv > sv[0] * FACTOR_REL_TOL if sv.size else np.zeros(0, dtype=bool)
    L = U[:, keep] * sv[keep]
    flip = np.sign(L[np.abs(L).argmax(axis=0), np.arange(L.shape[1])])
    return L * np.where(flip == 0, 1.0, flip)


def presence_g(members: Sequence[str], absent: Iterable[str]) -> dict[str, float]:
    """g = 1 on members present on every row of the read, 0 on any member absent from one (rule 3e.2)."""
    absent = set(absent)
    unknown = sorted(absent - set(members))
    if unknown:
        raise SpaceError(f"absent members {unknown} are not in the block {list(members)}")
    return {m: 0.0 if m in absent else 1.0 for m in members}


# --------------------------------------------------------------------------
# resolving a view against a read
# --------------------------------------------------------------------------


@dataclass
class ResolvedView:
    """A view fixed for one read: the numbers every metric-sensitive bench sidecar records (rule 9.5)."""

    spec: ViewSpec
    alpha: float
    g: dict  # member -> effective weight (0 where absent from any row of the read)
    k: int  # the read-time k′
    k_scores: int  # columns the scores carried
    members_absent: list  # members absent from at least one row of the read
    extra: dict = field(default_factory=dict)

    def record(self) -> dict:
        return {
            "views_schema_version": VIEWS_SCHEMA_VERSION,
            "rule": VIEW_RULE,
            "name": self.spec.name,
            "source": self.spec.source,
            "flag": self.spec.flag,
            "g_rule": self.spec.g_rule,
            "alpha": self.alpha,
            "g": self.g,
            "weights": self.spec.weights,
            "k": self.k,
            "k_scores": self.k_scores,
            "members_absent": self.members_absent,
            **self.extra,
        }


def resolve_view(spec: ViewSpec, fit, *, k_scores: int, members_absent: Iterable[str]) -> ResolvedView:
    """Fix (α, g, k′) for one read: ``members_absent`` are the members absent from any of its rows."""
    bm, k_fit = _resolve_fit(fit)
    absent = sorted(set(members_absent) if members_absent is not None else set())
    unknown = [m for m in absent if m not in bm.members]
    if unknown:
        raise SpaceError(f"absent members {unknown} are not in the block")
    absent = sorted(absent, key=bm.members.index)
    k = _k(spec.k, k_fit, k_scores)
    if k < k_scores and absent:
        raise SpaceError(f"view {spec.name!r}: k' {k} < the scores' k {k_scores}, but members {absent} are absent "
                         "from some rows. Those rows were placed by least squares at the scores' k, and "
                         "truncating them is not a re-projection (rule 5.5): project at k' "
                         "(`space project --k`) and read the view there")
    if spec.g_rule == "as_stored":
        return ResolvedView(spec, 1.0, {m: 1.0 for m in bm.members}, k, k_scores, absent)
    pres = presence_g(bm.members, absent)
    if spec.g_rule == "presence":
        g = pres
    else:
        g = _g_vector(bm, spec.weights)
        g = {m: g[m] * pres[m] for m in bm.members}
    if not any(g.values()):
        raise SpaceError(f"view {spec.name!r}: every member with weight > 0 is absent from some row of the read")
    return ResolvedView(spec, float(spec.alpha), g, k, k_scores, absent)


def apply_view(S: np.ndarray, fit, rv: ResolvedView) -> np.ndarray:
    """The read's coordinates: S itself (as_stored), else Z = S[:, :k′] · L (Gram-exact for Y, rule 4.2)."""
    S = np.asarray(S, dtype=float)
    if S.shape[1] != rv.k_scores:
        raise SpaceError(f"scores have {S.shape[1]} columns; the view was resolved for {rv.k_scores}")
    if rv.spec.g_rule == "as_stored":
        return S[:, :rv.k]
    L = metric_factor(fit, rv.alpha, rv.g, rv.k)
    return S[:, :rv.k] @ L


# --------------------------------------------------------------------------
# the views file
# --------------------------------------------------------------------------


def views_path_for(manifest: str | Path) -> Path:
    """Default location: ``<fit stem>.views.json`` beside the fit manifest."""
    p = Path(manifest)
    return p.with_name(p.name.removesuffix(".json") + ".views.json")


def load_views(path: str | Path) -> dict:
    doc = json.loads(Path(path).read_text())
    if doc.get("views_schema_version") != VIEWS_SCHEMA_VERSION:
        raise SpaceError(f"{path}: views schema {doc.get('views_schema_version')!r}, this psytwill reads "
                         f"{VIEWS_SCHEMA_VERSION}")
    for name, rec in doc.get("views", {}).items():
        spec = ViewSpec.from_record({k: v for k, v in rec.items() if k not in ("added_at", "psytwill_version")})
        if spec.name != name:
            raise SpaceError(f"{path}: view {name!r} records the name {spec.name!r}")
    return doc


def get_view(doc: dict, name: str) -> ViewSpec:
    if name not in doc.get("views", {}):
        raise SpaceError(f"no view {name!r} in this views file; it has {sorted(doc.get('views', {}))}")
    rec = doc["views"][name]
    return ViewSpec.from_record({k: v for k, v in rec.items() if k not in ("added_at", "psytwill_version")})


def check_views_for_fit(doc: dict, manifest: str | Path) -> None:
    sha = _sha256(manifest)
    if doc.get("fit_manifest_sha256") != sha:
        raise SpaceError(f"the views file belongs to {doc.get('fit_manifest')} (sha256 "
                         f"{str(doc.get('fit_manifest_sha256'))[:12]}…), not to {manifest} ({sha[:12]}…)")


def add_view(path: str | Path, spec: ViewSpec, manifest: str | Path, *, replace: bool = False) -> dict:
    """Add ``spec`` to the block's views file (created on first use); each change bumps ``revision``.

    A name already in the file is refused unless ``replace``; the replaced
    record is kept under ``replaced`` with its revision, so a pinned sha's
    content can always be told apart from the current one.
    """
    from psytwill import __version__
    from psytwill.space import load_fit

    fit = load_fit(manifest)
    bm = fit.map
    if spec.g_rule != "as_stored":
        _require_pr(bm)
    if spec.weights is not None:
        _g_vector(bm, spec.weights)
    if spec.k is not None and int(spec.k) > fit.k:
        raise SpaceError(f"view {spec.name!r}: k {spec.k} > the fit's k {fit.k}")
    p = Path(path)
    if p.exists():
        doc = load_views(p)
        check_views_for_fit(doc, manifest)
    else:
        doc = {"views_schema_version": VIEWS_SCHEMA_VERSION, "rule": VIEW_RULE, "block": fit.block,
               "fit_manifest": str(Path(manifest).resolve()), "fit_manifest_sha256": _sha256(manifest),
               "revision": 0, "views": {}, "replaced": []}
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if spec.name in doc["views"]:
        if not replace:
            raise SpaceError(f"{p} already has a view {spec.name!r}; pass replace to supersede it")
        doc["replaced"].append({"revision": doc["revision"], **doc["views"][spec.name]})
    doc["revision"] += 1
    doc["views"][spec.name] = {**spec.to_record(), "added_at": now, "psytwill_version": __version__}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=2) + "\n")
    return doc


def view_record_key(rec: Mapping) -> tuple:
    """What makes two recorded views the same metric (paths and provenance left out)."""
    g = rec.get("g") or {}
    return (rec.get("g_rule"), rec.get("alpha"),
            tuple(sorted((m, float(w)) for m, w in g.items())), rec.get("k"),
            rec.get("fit_manifest_sha256"), rec.get("block_view"))
