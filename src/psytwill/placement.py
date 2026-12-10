"""The placement contract by gate class (psytwill-space 0.3.0 rule 5.4).

A row whose gated members are absent is placed by least squares on the
members it has (:meth:`psytwill.space.BlockMap.scores_from_concat`). Two
questions decide how many block coordinates such a row can carry:

- **existence**: the solve is determined at k when the present members'
  whitened ranks sum to at least k and the smallest singular value of
  V[present, :k] exceeds :data:`EXISTS_TOL`;
- **stability**: the solve amplifies the members' error by up to
  ``cond = max(s_max / s_min, 1 / s_min)`` over the singular values of
  V[present, :k]. V has orthonormal columns, so s_max <= 1 and the gate is
  absolute: a one-column or uniformly small slice has s_max / s_min ~1 but
  amplifies by 1 / s_min.
  MEASURED on the scoping effort's A curve (2026-11-25), masked placement kept
  >= .80 of the complete-row truth up to cond ~2.3 and fell apart beyond it;
  at 0.2.1's A k of 64 cond was ~50.

So per gate class, ``k_prime_stable`` = the largest k <= the block's k at
which both hold with cond <= :data:`STABLE_COND_MAX` (2.3). It is computed
from the fit alone (the basis and the presence pattern), never from a
dataset.

**Gate classes** come from the battery's gate declarations
(:data:`psytwill.battery.GATES`, battery 0.5): a class is a set of gates
closed under ``implies``, and its present members are those whose gates are
all on. A class is named for its highest gates ("voiced+words"); "ungated" is
the class with no gate on and "complete" the one with every member present.
Members the battery does not know are ungated.

Two things need the fit's rows and are written by ``fit_block``:

- **what each present member keeps at the class's k'**: rule 5.1's estimator
  on each fold's held-out rows of the class's members, with the other members
  masked and the row re-placed at k' (the masked-agreement design of the
  scoping effort, scored against the member's own data);
- **the row census** (rule 5.6, fit-corpus placement reported): each fit
  row's presence pattern against the declared classes, pooled and per corpus.
  A pattern that is no declared class (a `missing` null, or a row breaking a
  declared implication) is listed with its own k'. A row with **no** member
  present is the declared class :data:`NONE_CLASS` (k' 0, unplaced) when
  every member is gated, since the gates then reach it (all off); with an
  ungated member it is undeclared.

While V[present, :j] is tall, adding a column never raises its smallest
singular value or lowers its largest (interlacing), so s_min is
non-increasing and both terms of cond are non-decreasing in j: existence and
stability each hold up to some j and fail beyond, and each k' is found
exactly by bisection.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from typing import Mapping, Sequence

import numpy as np

from psytwill.exceptions import SpaceError

PLACEMENT_RULE = "psytwill-space 0.3.0 rule 5.4"
#: rule 5.4's c, frozen from the scoping effort's A masked-agreement curve
#: (2026-11-25: agreement >= .80 at cond 1.85 / 2.27, failed at 2.34 / 2.59)
STABLE_COND_MAX = 2.3
#: the smallest singular value of V[present, :k] at or below which the
#: least-squares solve does not exist (as in ``BlockMap.scores_from_concat``);
#: absolute, since V's orthonormal columns bound every singular value by 1
EXISTS_TOL = 1e-8
#: more gates than this would enumerate too many classes to read
MAX_GATES = 12
#: the census class of rows with no member present, when every member is gated
#: (:func:`none_declared`); it places nothing (k' 0), so it is no contract class
NONE_CLASS = "none"


@dataclass(frozen=True)
class GateClass:
    name: str
    gates: tuple[str, ...]  # the gates on, in declaration order
    present: tuple[str, ...]  # block members present, in block order
    absent: tuple[str, ...]


def member_gates(members: Sequence[str], declared: Mapping[str, Sequence[str]] | None = None
                 ) -> dict[str, tuple[str, ...]]:
    """Each member's gates: ``declared`` where given, else the battery's (() when unknown)."""
    from psytwill.battery import model_gates

    declared = declared or {}
    return {m: tuple(declared[m]) if m in declared else tuple(model_gates(m)) for m in members}


def _gate_table(gate_table: Mapping | None):
    from psytwill.battery import GATES

    if gate_table is None:
        return GATES
    for g in gate_table:  # the battery refuses a cycle when it is built; a given table is checked here
        if g in _closure(set(gate_table[g].implies), gate_table):
            raise SpaceError(f"gate {g!r} implies itself through a cycle of implications")
    return gate_table


def _closure(gates: set[str], table) -> set[str]:
    out, todo = set(), list(gates)
    while todo:
        g = todo.pop()
        if g in out:
            continue
        if g not in table:
            raise SpaceError(f"unknown gate {g!r}")
        out.add(g)
        todo.extend(table[g].implies)
    return out


def _maximal(on: set[str], table) -> list[str]:
    """Gates of ``on`` that no other gate of ``on`` implies (the class's name)."""
    implied = set()
    for g in on:
        implied |= _closure(set(table[g].implies), table)
    return [g for g in table if g in on and g not in implied]


def gate_classes(members: Sequence[str], gates: Mapping[str, Sequence[str]] | None = None,
                 gate_table: Mapping | None = None) -> list[GateClass]:
    """The block's gate classes, fewest present members first.

    ``gates`` ({member: gate names}) overrides the battery's declarations;
    ``gate_table`` ({name: Gate}) the battery's :data:`~psytwill.battery.GATES`.
    Classes with the same present members are one class (named by its fewest
    gates); a class with no present member is dropped (it places nothing).
    """
    table = _gate_table(gate_table)
    mg = member_gates(members, gates)
    relevant = _closure(set().union(*mg.values()) if mg else set(), table)
    order = [g for g in table if g in relevant]
    if len(order) > MAX_GATES:
        raise SpaceError(f"{len(order)} gates ({order}) would enumerate up to 2^{len(order)} classes; "
                         f"the contract reads at most {MAX_GATES}")
    by_present: dict[tuple[str, ...], tuple[str, ...]] = {}
    for r in range(len(order) + 1):
        for combo in itertools.combinations(order, r):
            on = set(combo)
            if _closure(on, table) != on:
                continue  # not closed under `implies`: no row can be in it
            present = tuple(m for m in members if set(mg[m]) <= on)
            if present and present not in by_present:
                by_present[present] = tuple(combo)
    out = []
    for present, on in by_present.items():
        absent = tuple(m for m in members if m not in present)
        name = ("complete" if not absent else "ungated" if not on
                else "+".join(_maximal(set(on), table)))
        out.append(GateClass(name=name, gates=on, present=present, absent=absent))
    return sorted(out, key=lambda c: (len(c.present), len(c.gates), c.name))


def _column_mask(bm, present: Sequence[str]) -> np.ndarray:
    mask = []
    for m in bm.members:
        mask.extend([m in present] * int(bm.whiteners[m].rank))
    return np.asarray(mask, dtype=bool)


def _sv_min(Vp: np.ndarray) -> float:
    return float(np.linalg.svd(Vp, compute_uv=False)[-1]) if Vp.size else 0.0


def _cond(Vp: np.ndarray) -> float:
    """Rule 5.4's cond: ``max(s_max / s_min, 1 / s_min)``, the solve's error amplification."""
    if Vp.size == 0:
        return math.inf
    sv = np.linalg.svd(Vp, compute_uv=False)
    return float(max(sv[0], 1.0) / sv[-1]) if sv[-1] > 0 else math.inf


def _largest(pred, hi: int) -> int:
    """The largest j in 1..hi with ``pred(j)`` for a predicate true up to some j (0: none)."""
    if hi < 1 or not pred(1):
        return 0
    lo = 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if pred(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def k_prime(bm, present: Sequence[str], k: int | None = None, *, cond_max: float = STABLE_COND_MAX) -> dict:
    """Rule 5.4 for one presence pattern on block map ``bm`` cut at ``k`` (default: its k_max).

    Returns the present members' whitened rank sum, ``k_prime_exists`` (the
    largest k at which least squares on them is determined: s_min > :data:`EXISTS_TOL`),
    ``k_prime_stable`` (the largest at which also cond <= ``cond_max``, cond =
    ``max(s_max / s_min, 1 / s_min)``), the cond at each, and cond at the
    block's k (None where the solve does not exist there).
    """
    if k is not None and int(k) < 0:
        raise SpaceError(f"k {k} must be >= 0")
    k = bm.k_max if k is None else min(int(k), bm.k_max)
    present = [m for m in bm.members if m in set(present)]
    rank_sum = int(sum(int(bm.whiteners[m].rank) for m in present))
    Vp = np.asarray(bm.block_components[:k], dtype=float).T[_column_mask(bm, present)]
    conds: dict[int, float] = {}
    sv_mins: dict[int, float] = {}

    def cond_at(j: int) -> float:
        if j not in conds:
            conds[j] = _cond(Vp[:, :j])
        return conds[j]

    def exists_at(j: int) -> bool:
        if j not in sv_mins:
            sv_mins[j] = _sv_min(Vp[:, :j])
        return sv_mins[j] > EXISTS_TOL

    hi = min(k, rank_sum)
    k_exists = _largest(exists_at, hi)
    k_stable = _largest(lambda j: cond_at(j) <= cond_max, k_exists)
    at_k = cond_at(k) if 0 < k <= k_exists else None
    return {"rank_sum": rank_sum, "k": int(k), "k_prime_exists": int(k_exists),
            "k_prime_stable": int(k_stable),
            "cond_at_k_prime_exists": cond_at(k_exists) if k_exists else None,
            "cond_at_k_prime_stable": cond_at(k_stable) if k_stable else None,
            "cond_at_k": at_k}


def placement_contract(bm, k: int | None = None, *, gates: Mapping[str, Sequence[str]] | None = None,
                       gate_table: Mapping | None = None, cond_max: float = STABLE_COND_MAX) -> dict:
    """The data-free part of the contract: every gate class's k' on ``bm`` at ``k``.

    ``battery_version`` is recorded when the gates and their table are the battery's
    (``gate_table`` None, or the battery's own ``GATES``); otherwise it is None.
    """
    from psytwill.battery import BATTERY_VERSION, GATES

    table = _gate_table(gate_table)
    mg = member_gates(bm.members, gates)
    classes = gate_classes(bm.members, gates, gate_table)
    used = [g for g in table if g in _closure(set().union(*mg.values()) if mg else set(), table)]
    return {
        "rule": PLACEMENT_RULE,
        "cond_max": float(cond_max),
        "battery_version": BATTERY_VERSION if gates is None and table is GATES else None,
        "gates": {g: {"detector": table[g].detector, "implies": list(table[g].implies)} for g in used},
        "member_gates": {m: list(v) for m, v in mg.items()},
        "classes": [{"name": c.name, "gates": list(c.gates), "present": list(c.present),
                     "absent": list(c.absent), **k_prime(bm, c.present, k, cond_max=cond_max)}
                    for c in classes],
    }


def none_declared(contract: dict | None) -> bool:
    """Whether a row with no member present is a declared pattern: every member is gated.

    The empty gate set is closed under ``implies``, and with it on only the
    ungated members are present; so the all-absent pattern is reachable by the
    declared gates exactly when no member is ungated. :func:`gate_classes`
    drops that class (it places nothing); the census counts its rows as
    :data:`NONE_CLASS`. Read from the contract's ``member_gates``, so a
    manifest written before this rule reads the same.
    """
    mg = (contract or {}).get("member_gates") or {}
    return bool(mg) and all(len(v) > 0 for v in mg.values())


def class_of(contract: dict, present: Sequence[str]) -> dict | None:
    """The contract's class whose present members are exactly ``present`` (None: no declared class)."""
    want = set(present)
    return next((c for c in contract["classes"] if set(c["present"]) == want), None)


def row_census(contract: dict, bm, k: int, present: Mapping[str, np.ndarray],
               corpora: Sequence | None = None, *, cond_max: float = STABLE_COND_MAX) -> dict:
    """Each fit row's presence pattern against the declared classes (rule 5.6, fit-corpus placement).

    ``present`` is {member: bool per row}. Returns rows per class, pooled and
    (with ``corpora``, one label per row, naming two or more) per corpus, and
    every undeclared pattern with its rows and its own k'. When every member is
    gated (:func:`none_declared`), ``classes`` also holds :data:`NONE_CLASS`:
    the rows with no member present, which no k places.
    """
    members = list(bm.members)
    P = np.column_stack([np.asarray(present[m], dtype=bool) for m in members])
    pats, inv, counts = np.unique(P, axis=0, return_inverse=True, return_counts=True)
    inv = np.asarray(inv).ravel()
    corp = None if corpora is None else np.asarray(corpora)
    if corp is not None and corp.shape[0] != P.shape[0]:
        raise SpaceError(f"corpora names {corp.shape[0]} rows; the presence masks hold {P.shape[0]}")
    names = sorted(set(corp.tolist())) if corp is not None and len(set(corp.tolist())) > 1 else []
    by_class = {c["name"]: {"n_rows": 0, "per_corpus": {n: 0 for n in names}} for c in contract["classes"]}
    none_ok = none_declared(contract)
    if none_ok:
        by_class[NONE_CLASS] = {"n_rows": 0, "per_corpus": {n: 0 for n in names}}
    undeclared = []
    for p, pat in enumerate(pats):
        on = [m for m, v in zip(members, pat) if v]
        rows = inv == p
        per = {n: int((rows & (corp == n)).sum()) for n in names}
        cls = class_of(contract, on)
        name = cls["name"] if cls is not None else (NONE_CLASS if none_ok and not on else None)
        if name is not None:
            by_class[name]["n_rows"] += int(counts[p])
            for n in names:
                by_class[name]["per_corpus"][n] += per[n]
            continue
        kp = k_prime(bm, on, k, cond_max=cond_max) if on else None
        undeclared.append({"absent": [m for m, v in zip(members, pat) if not v], "n_rows": int(counts[p]),
                           "per_corpus": per,
                           "k_prime_stable": None if kp is None else kp["k_prime_stable"],
                           "k_prime_exists": None if kp is None else kp["k_prime_exists"]})
    n = int(P.shape[0])
    for v in by_class.values():
        v["share"] = v["n_rows"] / n if n else None
    undeclared.sort(key=lambda u: -u["n_rows"])
    return {"n_rows": n, "corpora": names, "classes": by_class, "undeclared": undeclared,
            "n_rows_undeclared": int(sum(u["n_rows"] for u in undeclared))}


def class_keeps(fold_maps, aligned, folds, present: Mapping[str, np.ndarray], corpora, cls: dict, *,
                low_variance: float, min_rows: int, held: Sequence | None = None) -> dict:
    """What each of ``cls``'s present members keeps at its ``k_prime_stable`` (rule 5.1's estimator).

    On each fold's held-out rows where every member of the class is present,
    the class's absent members are masked (NaN, never filled), the row is
    re-placed by the fold map's least squares at k', and each present member's
    variance kept is scored as the coverage leg scores it. Per member: the
    worst scored cell over folds x scopes, and the pooled value per fold.

    ``held`` (one ``_held_out`` per fold, of ``fold_maps`` on ``folds``' test
    rows) lets a caller scoring several classes concatenate each fold once.
    """
    from psytwill.space import _HeldOut, _held_out, _worst_cells, variance_kept_cells

    kp = int(cls["k_prime_stable"])
    members = list(cls["present"])
    if kp < 1:
        return {m: None for m in members}
    rows: list[dict] = []
    for fi, (fm, (_, test)) in enumerate(zip(fold_maps, folds)):
        ho = _held_out(fm, aligned, test) if held is None else held[fi]
        in_class = np.ones(len(next(iter(present.values()))), dtype=bool)
        for m in members:
            in_class &= np.asarray(present[m], dtype=bool)
        W = np.array(ho.W, dtype=float, copy=True)
        for m in cls["absent"]:
            W[:, ho.slices[m]] = np.nan
        hc = _HeldOut(bm=fm, test=ho.test, W=W, full=None, slices=ho.slices, own=ho.own)
        pres = {m: np.asarray(present[m], dtype=bool) & in_class for m in members}
        corp = None if corpora is None else np.asarray(corpora)[ho.test]
        for r in variance_kept_cells(hc, kp, members, pres, corp, low_variance=low_variance, min_rows=min_rows):
            r["fold"] = fi
            rows.append(r)
    worst = _worst_cells(rows, members)
    out = {}
    for m in members:
        w = worst[m]
        pooled = sorted((r for r in rows if r["member"] == m and r["corpus"] == "all"), key=lambda r: r["fold"])
        out[m] = {"var_kept_worst": None if w is None else w["var_kept"],
                  "var_kept_worst_cell": None if w is None else {"corpus": w["corpus"], "fold": w["fold"],
                                                                 "n_rows": w["n_rows"]},
                  "var_kept_per_fold": [r["var_kept"] for r in pooled],
                  "n_rows_per_fold": [r["n_rows"] for r in pooled]}
    return out


# --------------------------------------------------------------------------
# placing rows at their pattern's k' (rules 3b.3, 3e.1, 5.4)
# --------------------------------------------------------------------------


@dataclass
class Placed:
    """Rows placed at their own presence pattern's ``k_prime_stable``.

    ``S`` is rows x the block's k; a row's columns past its k' are NaN (a
    row with k' 0 is unplaced). ``k_prime`` and ``gate_class`` are per row;
    ``patterns`` lists every presence pattern met, with its rows and k'.
    """

    S: np.ndarray
    labels: list[str]
    k_prime: np.ndarray
    gate_class: np.ndarray
    patterns: list[dict]
    contract_source: str
    cond_max: float


def _pattern_name(contract: dict | None, present: Sequence[str], members: Sequence[str]) -> str:
    if set(present) == set(members):
        return "complete"
    cls = class_of(contract, present) if contract else None
    if cls is not None:
        return cls["name"]
    return NONE_CLASS if not present and none_declared(contract) else "undeclared"


def place_at_k_prime(fit, spaces: Mapping, absent: Mapping[str, set] | None = None) -> Placed:
    """Place every row the block aligns at its presence pattern's stable k' (rule 3b.3 / 3e.1).

    A complete row is placed at the block's k exactly as :meth:`BlockFit.project`
    places it. A row with absent members (gated, item-masked, or before a
    causal shift's first value) is placed by least squares on its present
    members at the largest k at which that solve is stable (rule 5.4,
    :func:`k_prime`), never truncated from a placement at k: least squares is
    not nested for such rows. Columns past k' are NaN; nothing is filled.

    Presence is read from the whitened concatenation (where the solve reads
    it), so a legacy whitener's ``structural_fill`` counts as present, as the
    placement treats it. Gate classes are named from the fit's own placement
    contract (``manifest["placement"]``); a fit without one gets the contract
    computed now from its basis and the battery's gates (recorded).
    """
    from psytwill.space import _unique_patterns

    k = int(fit.k)
    bm = fit.map
    contract = fit.manifest.get("placement")
    source = "fit manifest"
    if not contract:
        contract = placement_contract(bm, k)
        source = "computed at projection from the fit's basis and the battery's gates (the fit records none)"
    cond_max = float(contract.get("cond_max") or STABLE_COND_MAX)
    aligned, labels = fit.aligned(spaces, absent)
    n = len(labels)
    members = list(bm.members)
    if n == 0:
        return Placed(np.zeros((0, k)), [], np.zeros(0, dtype=int), np.zeros(0, dtype=object), [], source, cond_max)
    W = bm.concat(aligned)
    if not np.isnan(W).any():  # BlockMap.scores' complete path, bit for bit
        S = ((W - bm.block_mean) @ bm.block_components.T)[:, :k]
        return Placed(S, labels, np.full(n, k), np.full(n, "complete", dtype=object),
                      [{"absent": [], "gate_class": "complete", "n_rows": n, "k_prime_exists": k,
                        "k_prime_stable": k, "cond_at_k_prime_stable": 1.0}], source, cond_max)
    S = bm.scores_from_concat(W, k)
    bounds = np.cumsum([0] + [int(bm.whiteners[m].rank) for m in members])
    P = np.column_stack([~np.isnan(W[:, bounds[i]:bounds[i + 1]]).any(axis=1) for i in range(len(members))])
    pats, inv = _unique_patterns(P)
    kp_row = np.zeros(n, dtype=int)
    cls_row = np.empty(n, dtype=object)
    patterns = []
    for p, pat in enumerate(pats):
        rows = np.flatnonzero(inv == p)
        on = [m for m, v in zip(members, pat) if v]
        kp = k_prime(bm, on, k, cond_max=cond_max) if on else {"k_prime_exists": 0, "k_prime_stable": 0,
                                                                 "cond_at_k_prime_stable": None}
        ks = int(kp["k_prime_stable"])
        if ks < k:  # re-placed at k', not truncated from k (least squares is not nested)
            S[rows] = np.nan
            if ks > 0:
                S[np.ix_(rows, np.arange(ks))] = bm.scores_from_concat(W[rows], ks)
        name = _pattern_name(contract, on, members)
        kp_row[rows] = ks
        cls_row[rows] = name
        patterns.append({"absent": [m for m in members if m not in on], "gate_class": name,
                         "n_rows": int(rows.size), "k_prime_exists": int(kp["k_prime_exists"]),
                         "k_prime_stable": ks, "cond_at_k_prime_stable": kp["cond_at_k_prime_stable"]})
    patterns.sort(key=lambda d: (-d["n_rows"], d["absent"]))
    return Placed(S, labels, kp_row, cls_row, patterns, source, cond_max)
