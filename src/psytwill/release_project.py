"""A stimulus set placed in a space release, written as a Contract B family.

``space project`` / ``space relate project`` write wide working tables for one
block or one relation side. A consumer that is not psytwill needs more: every
coordinate traceable to a pinned release, the set's own registry ids, and
proof that the stimuli it is about to analyse were not rows of the fit that
made the coordinates (contracts §4.3 item 3). This module writes that: one
§4.1 family (CSV tables + one ``.meta.json``) per stimulus set, with a model
per block (``pspace_v``, ``pspace_a``, ``pspace_l``) and per relation side (``pspace_vl``);
the prefix is the release's ``model_prefix`` (``pspace`` unless a baseline release names its own).

Conventions (psytwill-space project-design, DECIDED 2026-10-02):

- **Through the release.** Blocks and relations are loaded from a release
  (:func:`psytwill.release.load_release`, tamper-evident), never from loose
  score files, and the family's checkpoints name the release version and the
  manifest/weights sha256.
- **Registry ids, one to one.** Source ids are mapped onto the set's registry
  (a join column + a pattern for external ids, e.g. ``ext-nsd-(\\d+)`` against
  ``nsdId``), and the mapping must be one to one and cover every registry
  stimulus. A sub-stimulus key that the source numbers differently (caption
  ``chunk_idx``) is mapped by an explicit key-map table, checked the same way.
- **Leak guard.** A block passes when the projected table is not among its
  fit's inputs, or every projected source id is in the fit's
  ``exclude_ids_file``. A relation passes when no projected source id is a
  row of either score table it was fitted on. Anything else is refused. (A
  path test cannot see the same stimulus filed under another path in a fit
  corpus; the sidecar records which rule passed.)
- **Absent members are declared, never filled.** ``--skip-member`` names a
  block member a set does not carry at all (twp1000's single-word files have
  no turn or word tables for A's ``conversation`` / ``speech_rate``). The
  member is masked in every row, exactly as an ``undefined`` member is, and
  the sidecar lists it per table.
- **Coverage.** By default the family must cover the whole registry. A source
  that legitimately lacks some stimuli (films without dialogue have no
  transcript) passes ``--partial-coverage``, and the registry ids it does not
  cover are listed in the sidecar.
- **Rows at their pattern's k′; unplaced rows stay.** A row with absent
  members (gated, item-masked, or a causal lead row) is placed at its presence
  pattern's stable k′ (rules 3e.1, 5.4) and its columns past k′ are NaN,
  declared ``undefined`` in ``nulls``; ``<prefix>_k_prime`` and
  ``<prefix>_gate_class`` say which, per row. A row the block cannot place
  (k′ 0) is all NaN. Every source row has a row and an absence is visible.
- **Causal is a declared read-time view** (rule 3b.3, ``--causal TABLE``):
  the store is centred; a causal table reads each centred window half a
  window later, recorded per table as its ``alignment``.
- **Keys read back exactly.** Table key columns are written at full
  round-trip precision, so keys read back exactly, and coordinate columns at
  ``%.6g``.
- **Every column is labelled** (Contract B 1.2 / 1.4). Block and relation
  coordinates are ``opaque`` / ``embedding``; ``<prefix>_k_prime`` and
  ``<prefix>_gate_class`` are ``bookkeeping``. A direction's loadings are
  dense, so on a block whose members declare windows it reads every member
  column and declares the widest: ``event`` if any member is, else the most
  seconds (``centred`` on a centred table, ``trailing`` on a causal one), else
  ``grid``. A block keyed without time declares none. Each table gets a
  BIDS-style column sidecar, ``<table>.json``.
- **Releases do not overwrite each other.** Re-running the same release
  rewrites the family; a different release first moves the existing family
  into ``<stem>_<old version>/`` beside it. (Its store tables are archived by
  ``psytwill features``, which builds them.)
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
from typing import Sequence

import numpy as np
import pandas as pd

from psytwill import __version__
from psytwill.exceptions import InputError, SpaceError
from psytwill.relate import sha256_file, side_view
from psytwill.release import Release
from psytwill.sidecar import _TABLE_SUFFIXES
from psytwill.placement import place_at_k_prime
from psytwill.space import block_view

FAMILY_SCHEMA_VERSION = "1.4"  # Contract B §4.1; 1.2 labels, 1.4 window labels
BLOCK_MODALITY = {"V": "visual", "A": "audio", "L": "text"}
TABLE_NAMES = tuple(s.lstrip("_") for s in _TABLE_SUFFIXES)
UNPLACED_WHEN = ("past this row's k' (the `k_prime` column): the block places a row at its presence pattern's "
                 "stable k' (rule 5.4), so a column past it is undefined there; k' 0 = unplaced (no present "
                 "member can place it, or a member holds an `undefinable` null)")
RELATION_UNPLACED_WHEN = ("unless this row is placed through the relation side's K (its `k_prime` column >= the "
                         "side's `block_k` in the sidecar; rule 7.2): a side reads the block's first K coordinates, "
                         "and only rows that have all of them")
#: a source row the block never aligned (a member's table has no row there, or an `undefinable` null)
UNALIGNED_CLASS = "unaligned"


def model_name(name: str, prefix: str = "pspace") -> str:
    return f"{prefix}_{name.lower()}"


def _key_value(x) -> float | str:
    try:
        return float(x)
    except (TypeError, ValueError):
        return str(x)


def _key_out(x):
    """A key value as written: integral numbers as int, other numbers as float, else str."""
    v = _key_value(x)
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


@dataclass
class Grain:
    """One table of the family: a block's rows at one key."""

    table: str  # "" = the family's base table, <stem>.csv
    block: str
    key: list[str]
    features: list[str]
    key_map: str | None = None
    skip_members: list[str] = field(default_factory=list)
    causal: bool = False  # read-time causal view (rule 3b.3): needs a time key

    def __post_init__(self):
        if self.table and self.table not in TABLE_NAMES:
            raise SpaceError(
                f"table {self.table!r} is not a §4.1 table suffix psytwill can find a sidecar from "
                f"({', '.join(TABLE_NAMES)}); use one of them, or '-' for the base table")
        if self.key[0] != "stimulus_id":
            raise SpaceError(f"a grain's key must start with stimulus_id, not {self.key}")
        if self.causal and "time" not in self.key:
            raise SpaceError(f"--causal {self.table or '-'}: the causal view shifts windows along time; "
                             f"this grain's key {self.key} has none")


def parse_grain(spec: Sequence[str], key_maps: dict[str, str],
                skip: dict[str, list[str]] | None = None, causal: Sequence[str] = ()) -> Grain:
    """``[TABLE, BLOCK, KEY, FEATURES...]`` from the CLI (TABLE '-' = base)."""
    if len(spec) < 4:
        raise SpaceError(f"--grain {' '.join(spec)}: give TABLE BLOCK KEY FEATURES... (TABLE '-' for the base table)")
    table = "" if spec[0] == "-" else spec[0]
    return Grain(table=table, block=spec[1], key=spec[2].split(","), features=list(spec[3:]),
                 key_map=key_maps.get(spec[0]), skip_members=list((skip or {}).get(spec[0], [])),
                 causal=spec[0] in set(causal))


# --------------------------------------------------------------------------
# ids
# --------------------------------------------------------------------------


def registry_id_map(registry: pd.DataFrame, src_ids: Sequence[str], *, join: str | None = None,
                    pattern: str | None = None, partial: bool = False) -> dict[str, str]:
    """Source id -> registry ``stimulus_id``, refused unless one to one and covering.

    Without ``join`` the source ids must already be registry ids. With it, the
    one capture group of ``pattern`` is compared to ``registry[join]``
    (numbers as numbers, so ``002951`` matches 2951). Source ids that match no
    registry row are not part of the set and are left out.
    """
    if "stimulus_id" not in registry.columns:
        raise InputError("the registry has no stimulus_id column")
    reg_ids = registry["stimulus_id"].astype(str).tolist()
    if len(set(reg_ids)) != len(reg_ids):
        raise InputError("the registry repeats a stimulus_id")
    if join is None:
        known = set(reg_ids)
        m = {s: s for s in src_ids if s in known}
    else:
        if join not in registry.columns:
            raise InputError(f"the registry has no column {join!r}; it has {list(registry.columns)}")
        if not pattern:
            raise SpaceError("--registry-join needs --id-pattern (one capture group, e.g. 'ext-nsd-(\\d+)')")
        rx = re.compile(pattern)
        if rx.groups != 1:
            raise SpaceError(f"--id-pattern {pattern!r} must have exactly one capture group")
        by: dict = {}
        for sid, v in zip(reg_ids, registry[join]):
            k = _key_value(v)
            if k in by:
                raise InputError(f"registry column {join!r} repeats the value {v!r}")
            by[k] = sid
        m = {}
        for s in src_ids:
            hit = rx.fullmatch(s)
            if hit and _key_value(hit.group(1)) in by:
                m[s] = by[_key_value(hit.group(1))]
    _require_bijection(m, reg_ids, what="source ids", partial=partial)
    return m


def uncovered(registry: pd.DataFrame, id_map: dict[str, str]) -> list[str]:
    return sorted(set(registry["stimulus_id"].astype(str)) - set(id_map.values()))


def _require_bijection(m: dict, targets: Sequence[str], *, what: str, partial: bool = False) -> None:
    many = [t for t, c in Counter(m.values()).items() if c > 1]
    if many:
        raise SpaceError(f"{len(many)} registry stimulus_id(s) receive more than one of the {what} "
                         f"(e.g. {sorted(many)[:3]}); the mapping must be one to one")
    if not m:
        raise SpaceError(f"none of the {what} map onto the registry; check --registry-join / --id-pattern")
    missing = sorted(set(targets) - set(m.values()))
    if missing and not partial:
        raise SpaceError(f"{len(missing)} registry stimulus_id(s) have no row in the input "
                         f"(e.g. {missing[:3]}); a family covers its whole registry. If this source "
                         "legitimately lacks them, pass --partial-coverage (they are listed in the sidecar)")


def _map_key(row: Sequence, where: str) -> tuple:
    """One key-map row's key: ``stimulus_id`` (first) as text, the rest numbers where they parse."""
    if any(v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)) or v == "" for v in row):
        raise SpaceError(f"{where} has a row with a missing key value ({list(row)}); every key must be given")
    return (str(row[0]), *(_key_value(v) for v in row[1:]))


def read_key_map(path: str | Path, key: Sequence[str]) -> dict[tuple, tuple]:
    """A key-map table: ``src_<k>`` and ``<k>`` columns for every key column, one to one.

    ``stimulus_id`` values are ids, kept as text (``0042`` stays ``0042``);
    the other key columns compare as numbers where they parse.
    """
    p = Path(path)
    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, dtype=str, keep_default_na=False)
    need = [f"src_{k}" for k in key] + list(key)
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise InputError(f"key map {p.name} lacks column(s) {missing}; it needs {need}")
    where = f"key map {p.name}"
    src = [_map_key(r, where) for r in df[[f"src_{k}" for k in key]].itertuples(index=False)]
    dst = [_map_key(r, where) for r in df[list(key)].itertuples(index=False)]
    for side, rows in (("source", src), ("target", dst)):
        if len(set(rows)) != len(rows):
            raise SpaceError(f"key map {p.name} repeats a {side} key; it must be one to one")
    return dict(zip(src, dst))


# --------------------------------------------------------------------------
# leak guard
# --------------------------------------------------------------------------


def _same_file(a: str | Path, b: str | Path) -> bool:
    try:
        return Path(a).samefile(b)
    except OSError:
        return str(Path(a).resolve()) == str(Path(b).resolve())


def _read_ids(path: str | Path) -> set[str]:
    return {line.strip() for line in Path(path).read_text().splitlines() if line.strip()}


def block_leak_guard(manifest: dict, features: Sequence[str], src_ids: set[str]) -> dict:
    """Refuse unless no projected source id was a row of the block's fit."""
    inputs = list(manifest.get("inputs") or [])
    shared = [str(p) for p in features if any(_same_file(p, q) for q in inputs)]
    if not shared:
        return {"rule": "input not among the fit's inputs", "fit_inputs": inputs}
    ex = manifest.get("exclude_ids_file")
    if not ex or not Path(ex).exists():
        raise SpaceError(
            f"block {manifest.get('block')}: {shared} were inputs of its fit, and the fit records no "
            f"exclude_ids_file that exists ({ex!r}), so these rows may have been fitted on. Project a "
            "table the fit never read, or restore the exclusion list at that path.")
    leaked = sorted(src_ids - _read_ids(ex))
    if leaked:
        raise SpaceError(
            f"block {manifest.get('block')}: {len(leaked)} projected id(s) were rows of its fit "
            f"(e.g. {leaked[:3]}; {shared[0]} is a fit input and {Path(ex).name} does not exclude them). "
            "Their coordinates were learned from them: a leak.")
    return {"rule": "every projected id is in the fit's exclude_ids_file", "shared_inputs": shared,
            "exclude_ids_file": str(ex), "exclude_ids_sha256": sha256_file(ex), "n_ids": len(src_ids)}


def relation_leak_guard(manifest: dict, src_ids: set[str]) -> dict:
    """Refuse unless no projected source id is a row of either score table the relation was fitted on.

    Ids the relation fit excluded (its ``exclude_ids_file``) were not rows of the fit.
    """
    out = {"rule": "no projected id is a row of the score tables the relation was fitted on", "scores": {}}
    ex = manifest.get("exclude_ids_file")
    if ex and Path(ex).exists():
        excluded = _read_ids(ex)
        out.update(exclude_ids_file=str(ex), exclude_ids_sha256=sha256_file(ex))
    else:
        excluded = set()
    for side in ("a", "b"):
        p = Path(manifest["sides"][side]["scores"])
        if not p.exists():
            raise SpaceError(f"relation {manifest['name']} side {side}: its fit table {p} is missing, so its "
                             "rows cannot be checked against the projected ids. Restore it.")
        ids = pd.read_parquet(p, columns=["stimulus_id"]) if p.suffix == ".parquet" else \
            pd.read_csv(p, usecols=["stimulus_id"], dtype=str, keep_default_na=False)
        leaked = sorted((src_ids & set(ids["stimulus_id"].astype(str))) - excluded)
        if leaked:
            gone = f" (its exclude_ids_file {ex} is missing)" if ex and "exclude_ids_file" not in out else ""
            raise SpaceError(f"relation {manifest['name']}: {len(leaked)} projected id(s) were rows of its "
                             f"fit (side {side}, {p.name}; e.g. {leaked[:3]}){gone}: a leak.")
        out["scores"][side] = {"path": str(p), "sha256": sha256_file(p)}
    return out


# --------------------------------------------------------------------------
# projection
# --------------------------------------------------------------------------


@dataclass
class GrainResult:
    grain: Grain
    keys: list[tuple]  # target keys, sorted
    src_ids: set[str]
    columns: dict[str, np.ndarray] = field(default_factory=dict)  # model -> n x k (NaN = unplaced)
    leak: dict = field(default_factory=dict)  # model -> guard evidence
    uncovered: list[str] = field(default_factory=list)  # registry ids with no row (--partial-coverage)
    window_reads: dict = field(default_factory=dict)  # member -> item-mask / causal-shift record
    k_prime: np.ndarray | None = None  # per row (sorted order): the k' the block placed it at
    gate_class: np.ndarray | None = None  # per row: its presence pattern's gate class
    placement: dict = field(default_factory=dict)  # patterns met, contract source, cond_max


def _restrict(space, keep: set[str]):
    from psytwill.store import SpaceMatrix

    idx = [i for i, lab in enumerate(space.labels) if lab.split("|")[0] in keep]
    return SpaceMatrix(name=space.name, labels=[space.labels[i] for i in idx], X=space.X[idx],
                       features=space.features, modality=space.modality, extractor=space.extractor,
                       n_replicates=space.n_replicates)


def _window_read(fit, grain: Grain, spaces: dict) -> tuple[dict, dict]:
    """Members read through their item masks and, for a causal grain, shifted,
    as ``space project`` reads them.

    Only a time-keyed grain is read this way. Over tables that record segments
    (packed units), a member whose window reads two items is absent from that
    row. A causal grain (rule 3b.3) moves each centred window's value to
    t + w/2, and the member is absent where no value lands (the first w/2 of
    each clip). Returns ``({member: absent row labels}, {member: record})``.
    """
    from psytwill.windows import merged_segments, read_absent

    hop = fit.manifest.get("window")
    if grain.causal:
        pm = fit.manifest.get("per_member", {})
        if not hop or not any("window_sec" in e for m in fit.members
                              for e in ((pm.get(m) or {}).get("labels") or {}).values()):
            raise SpaceError(f"--causal {grain.table or '-'}: block {grain.block}'s fit records no per-column "
                             f"window labels (Contract B 1.4, space schema >= 1.17) or no grid step; "
                             f"refit on refreshed tables")
    if not hop or "time" not in grain.key:
        return {}, {}
    segs = merged_segments(grain.features)
    if not segs and not grain.causal:
        return {}, {}
    absent, record = {}, {}
    for m in list(spaces):
        cols = (fit.manifest.get("per_member", {}).get(m, {}) or {}).get("labels")
        if not cols or m in grain.skip_members:
            continue
        sp, mask, rec = read_absent(spaces[m], cols, segs, hop, causal=grain.causal)
        spaces[m] = sp
        if mask.any():
            absent[m] = {sp.labels[i] for i in np.flatnonzero(mask)}
        if rec.get("absent_rows") or rec.get("causal_shifts"):
            record[m] = rec
    return absent, record


def project_grain(release: Release, grain: Grain, spaces: dict, id_map: dict[str, str]) -> GrainResult:
    """Place one grain's rows through its release block and every relation side on that block."""
    from psytwill.store import SpaceMatrix

    fit = release.block(grain.block)
    meta = release.meta["blocks"][grain.block]
    stray = [m for m in grain.skip_members if m not in fit.members]
    if stray:
        raise SpaceError(f"--skip-member {stray}: not members of block {grain.block} ({fit.members})")
    present = [m for m in fit.members if m not in grain.skip_members]
    keep = set(id_map)
    spaces = {m: _restrict(spaces[m], keep) for m in present}
    universe = sorted({lab for sp in spaces.values() for lab in sp.labels})
    src_ids = {lab.split("|")[0] for lab in universe}
    for m in grain.skip_members:
        # absent from every row: masked exactly as an `undefined` member is, never filled
        feats = list(fit.map.whiteners[m].features)
        spaces[m] = SpaceMatrix(name=m, labels=universe, X=np.full((len(universe), len(feats)), np.nan),
                                features=feats)
    absent, reads = _window_read(fit, grain, spaces)
    pl = place_at_k_prime(fit, spaces, absent or None)
    pos = {lab: i for i, lab in enumerate(universe)}
    full = np.full((len(universe), fit.k), np.nan)
    kp = np.zeros(len(universe), dtype=int)
    gc = np.full(len(universe), UNALIGNED_CLASS, dtype=object)
    at = [pos[lab] for lab in pl.labels]
    full[at], kp[at], gc[at] = pl.S, pl.k_prime, pl.gate_class

    kmap = read_key_map(grain.key_map, grain.key) if grain.key_map else None
    keys = []
    for lab in universe:
        parts = lab.split("|")
        if kmap is not None:
            src = (parts[0], *(_key_value(v) for v in parts[1:]))
            if src not in kmap:
                raise SpaceError(f"key map {Path(grain.key_map).name} has no entry for source row {parts}")
            dst = kmap[src]
            if str(dst[0]) != id_map[parts[0]]:
                raise SpaceError(f"key map sends {parts} to stimulus {dst[0]!r}, but the registry maps "
                                 f"{parts[0]!r} to {id_map[parts[0]]!r}")
            keys.append((dst[0], *(_key_out(v) for v in dst[1:])))
        else:
            keys.append((id_map[parts[0]], *(_key_out(v) for v in parts[1:])))
    if len(set(keys)) != len(keys):
        raise SpaceError(f"table {grain.table or '(base)'}: two source rows map to one output key")
    order = sorted(range(len(keys)), key=lambda i: tuple((0, v, "") if isinstance(v, (int, float)) else (1, 0, str(v))
                                                         for v in keys[i]))
    res = GrainResult(grain=grain, keys=[keys[i] for i in order], src_ids=src_ids, window_reads=reads,
                      k_prime=kp[order], gate_class=gc[order],
                      placement={"rule": "psytwill-space 0.3.0 rules 3b.3, 3e.1, 5.4: each row at its presence "
                                         "pattern's k_prime_stable",
                                 "contract": pl.contract_source, "cond_max": pl.cond_max, "k": int(fit.k),
                                 "n_rows_unaligned": int((gc == UNALIGNED_CLASS).sum()),
                                 "patterns": pl.patterns})
    full = full[order]
    pre = release.model_prefix
    res.columns[model_name(grain.block, pre)] = full
    res.leak[model_name(grain.block, pre)] = block_leak_guard(fit.manifest, grain.features, src_ids)

    for rname, rentry in release.meta["relations"].items():
        for side in ("a", "b"):
            if rentry[side] != grain.block:
                continue
            rel = release.relation(rname)
            if rel.manifest["sides"][side]["manifest_sha256"] != meta["manifest_sha256"]:
                raise SpaceError(f"relation {rname} side {side} was not fitted on the release's block "
                                 f"{grain.block}; the release is inconsistent")
            # rule 7.2: the side was fitted on the block's first K components (K = the width of
            # its score table, `block_k`; the block's k, or the k' of its rows' declared gate
            # class). Each row enters with those K coordinates as the family writes them, when
            # it has them all (own k' >= K); a row placed short of K gets no relation coordinates.
            K = int(rel.manifest["sides"][side].get("block_k", fit.k))
            if not 1 <= K <= fit.k:
                raise SpaceError(f"relation {rname} side {side} reads block {grain.block} at K = {K}, outside "
                                 f"its 1..{fit.k} (rule 7.2)")
            okK = np.isfinite(full[:, :K]).all(axis=1)
            # `full` is the covariance view; a side fitted on another view gets that view
            # of the same scores, or the map would return wrong coordinates
            S = block_view(full[okK, :K], fit.map.block_eigenvalues, side_view(rel.manifest, side))
            P = np.full((len(full), rel.k), np.nan)
            P[okK] = rel.project(S, side)
            res.columns[model_name(rname, pre)] = P
            res.leak[model_name(rname, pre)] = {"side": side, "block_k": K, "n_rows_placed": int(okK.sum()),
                                                **relation_leak_guard(rel.manifest, src_ids)}
    return res


# --------------------------------------------------------------------------
# the family
# --------------------------------------------------------------------------


def _width(k: int) -> int:
    return max(3, len(str(k - 1)))


def _colnames(model: str, k: int) -> list[str]:
    w = _width(k)
    return [f"{model}_{j:0{w}d}" for j in range(k)]


# CSV output: key columns are written at full round-trip precision (Python
# repr, the shortest text that reads back as the same float), so a key never
# rounds into another key or off its grid; coordinate columns keep %.6g.
CSV_VALUE_FORMAT = "%.6g"


def _csv_keys_exact(table: pd.DataFrame, key: Sequence[str]) -> pd.DataFrame:
    """``table`` with its float key columns as repr text (null stays empty)."""
    out = table.copy()
    for col in key:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = [None if pd.isna(v) else repr(float(v)) for v in out[col]]
    return out


def _table_path(stem: Path, table: str) -> Path:
    return stem.parent / (f"{stem.name}_{table}.csv" if table else f"{stem.name}.csv")


def block_window_labels(manifest: dict, *, causal: bool) -> dict:
    """The Contract B 1.4 window keys of every column projected from a block.

    A block direction's loadings are dense, so it reads every in-fit member
    column; it declares the widest member window (build log 2026-12-02):
    ``event`` if any column is, else the most seconds, else ``grid``. Seconds
    carry ``window_align``: the members' own on a centred table (a mix of
    centred and trailing is refused: no one label states it), ``trailing`` on
    a causal table (each centred window is read ending at its row). A block
    keyed without time declares nothing, and so does a block with any column
    whose window is undeclared (absence is not "no window").
    """
    if "time" not in str(manifest.get("key") or "").split(","):
        return {}
    feats = manifest.get("member_features") or {}
    windows = []
    for m in manifest.get("members", []):
        pm = (manifest.get("per_member") or {}).get(m) or {}
        labels = pm.get("labels") or {}
        for col in feats.get(m, list(labels)):
            lab = labels.get(col) if isinstance(labels, dict) else None
            if isinstance(lab, dict) and "window_sec" in lab:
                windows.append((lab["window_sec"], lab.get("window_align", "centred")))
            elif pm.get("window_sec") is not None:
                windows.append((pm["window_sec"], pm.get("window_align", "centred")))
            else:
                return {}
    if not windows:
        return {}
    if any(w == "event" for w, _ in windows):
        return {"window_sec": "event"}
    secs = [(float(w), a) for w, a in windows if not isinstance(w, str)]
    if not secs:
        return {"window_sec": "grid"}
    widest = max(w for w, _ in secs)
    if causal:
        return {"window_sec": widest, "window_align": "trailing"}
    aligns = sorted({a for _, a in secs})
    if len(aligns) > 1:
        raise SpaceError(f"block {manifest.get('block')}: its members' windows are {' and '.join(aligns)}; one "
                         f"Contract B 1.4 label cannot state a direction reading both (project it --causal, "
                         f"where every window trails)")
    return {"window_sec": widest, "window_align": aligns[0]}


def _archive_previous(stem: Path, release: Release) -> str | None:
    """Move an earlier release's family out of the way (P6); same release = rewrite.

    A release is its name and version. The tables sit beside the sidecar, so
    they are found there by name (a recorded path may be relative to another
    working directory).
    """
    side = stem.parent / f"{stem.name}.meta.json"
    if not side.exists():
        return None
    old = json.loads(side.read_text())
    old_input = old.get("input") or {}
    old_version = old_input.get("release_version")
    if old_version == release.meta["version"] and old_input.get("release_name", release.meta["name"]) == \
            release.meta["name"]:
        return None
    dest = stem.parent / f"{stem.name}_{old_version}"
    if dest.exists():
        raise SpaceError(f"{dest} already exists; move it before writing release {release.meta['version']}")
    dest.mkdir()
    for f in [side, *[stem.parent / Path(o[k]).name for o in (old.get("output") or {}).values()
                      for k in ("path", "columns_json") if o.get(k)]]:
        if f.exists():
            shutil.move(str(f), dest / f.name)
    return str(dest)


def _grain_accounting(r: "GrainResult", prefix: str) -> dict:
    """A projected grain's ``row_accounting`` (rule 3d.3). A projection reads every
    row its members' tables hold for the set and removes none (holdout and sampling
    lists never apply at projection, 3d.4); an unplaced row is kept as NaN and
    counted beside, per model."""
    from psytwill.exclusions import accounting

    n = len(r.keys)
    flagged = {}
    for m, X in r.columns.items():
        fin = np.isfinite(X)
        flagged[f"unplaced_{m}"] = int((~fin.any(axis=1)).sum()) if X.shape[1] else n
        if m == model_name(r.grain.block, prefix):  # a relation side is placed whole or not at all
            flagged[f"below_k_{m}"] = int((fin.any(axis=1) & ~fin.all(axis=1)).sum())
    return accounting(source=n, removed=[], counted={}, kept=n, kept_flagged=flagged,
                      note="every row the members' tables hold for the set; none removed. A row below k is "
                           "placed at its pattern's k' (columns past it undefined); an unplaced row has none")


def write_family(release: Release, results: Sequence[GrainResult], stem: str | Path, *, set_name: str,
                 registry: str | Path, id_join: str | None, id_pattern: str | None,
                 runtime_sec: float | None = None, parity: dict | None = None) -> Path:
    stem = Path(stem)
    if stem.suffix:
        raise SpaceError(f"-o {stem}: give the family stem without a suffix (tables land at <stem>.csv, <stem>_<table>.csv)")
    tables = [r.grain.table for r in results]
    if len(set(tables)) != len(tables):
        raise SpaceError(f"two grains write the same table ({tables}); give each its own")
    rel = release.meta
    kp_model, gc_model = f"{release.model_prefix}_k_prime", f"{release.model_prefix}_gate_class"
    for r in results:
        for model in r.columns:
            if kp_model.startswith(model + "_") or gc_model.startswith(model + "_"):
                raise SpaceError(f"model {model} would claim the placement columns {kp_model} / {gc_model} "
                                 f"by prefix (Contract B §4.1); rename the block")
    # each table's window labels, and per model one across its tables (Contract B labels are per model):
    # checked before anything is written or archived
    windows = {(r.grain.table or "base"): block_window_labels(
        json.loads(Path(rel["blocks"][r.grain.block]["manifest"]).read_text()), causal=r.grain.causal)
        for r in results}
    seen: dict[str, tuple[str, dict]] = {}
    for r in results:
        tname = r.grain.table or "base"
        for model in (kp_model, gc_model, *r.columns):
            if model in seen and seen[model][1] != windows[tname]:
                raise SpaceError(f"model {model} would carry window labels {seen[model][1] or 'none'} in table "
                                 f"{seen[model][0]} and {windows[tname] or 'none'} in table {tname}; Contract B "
                                 f"labels are per model, so write those tables as separate families")
            seen.setdefault(model, (tname, windows[tname]))
    stem.parent.mkdir(parents=True, exist_ok=True)
    archived = _archive_previous(stem, release)

    output, models = {}, {}
    labels_at: dict[str, dict[str, dict]] = {}  # model -> table -> its labels default there
    for r in results:
        g = r.grain
        tname = g.table or "base"
        window = windows[tname]
        df = pd.DataFrame(r.keys, columns=g.key)
        df[kp_model] = r.k_prime
        df[gc_model] = pd.array(r.gate_class.astype(str), dtype="string")
        block_model = model_name(g.block, release.model_prefix)
        for name, means in ((kp_model, "the k' this row's block coordinates were placed at: its presence "
                                        "pattern's k_prime_stable (rule 5.4); 0 = unplaced"),
                            (gc_model, "this row's presence pattern: its gate class in the fit's placement "
                                       "contract, `complete`, `undeclared` (a pattern no class declares), or "
                                       f"`{UNALIGNED_CLASS}` (the block never aligned the row)")):
            if name not in models:
                models[name] = {
                    "package": "psytwill", "package_version": __version__,
                    "checkpoint": f"{rel['name']}@{rel['version']}:placement",
                    "modality": "n/a", "kind": "placement",
                    **({"dtype": "string"} if name == gc_model else {}),
                    "count": 1, "description": means, "tables": {}}
            models[name]["tables"][tname] = {"block": g.block, "of_model": block_model, "n_rows": int(len(df))}
            labels_at.setdefault(name, {})[tname] = {"interpretability": "opaque", "derivation": "bookkeeping",
                                                     "Description": means, **window}
        for model, X in r.columns.items():
            df = pd.concat([df, pd.DataFrame(X, columns=_colnames(model, X.shape[1]))], axis=1)
        path = _table_path(stem, g.table)
        _csv_keys_exact(df, g.key).to_csv(path, index=False, float_format=CSV_VALUE_FORMAT)
        output[tname] = {"path": str(path), "rows": int(len(df)), "columns": list(df.columns),
                         "columns_json": str(path.with_suffix(".json"))}
        for model, X in r.columns.items():
            is_block = model == model_name(g.block, release.model_prefix)
            src = g.block if is_block else next(n for n in rel["relations"]
                                                if model_name(n, release.model_prefix) == model)
            entry = rel["blocks"][src] if is_block else rel["relations"][src]
            cols = _colnames(model, X.shape[1])
            if model not in models:
                manifest = json.loads(Path(entry["manifest"]).read_text())
                models[model] = {
                    "package": "psytwill",
                    "package_version": __version__,
                    "checkpoint": f"{rel['name']}@{rel['version']}:{Path(entry['manifest']).stem}",
                    "modality": BLOCK_MODALITY.get(g.block, g.block) if is_block else "shared",
                    "kind": "embedding",
                    "pattern": f"{model}_{{:0{_width(X.shape[1])}d}}",
                    "range": [0, X.shape[1] - 1],
                    "count": X.shape[1],
                    "nulls": {c: {"means": "undefined", "when": UNPLACED_WHEN if is_block else RELATION_UNPLACED_WHEN}
                              for c in cols},
                    "fit": {
                        "method": "block: per-member whitening + block PCA, top k" if is_block
                        else f"relation: frozen CV-CCA between blocks {entry['a']} (side a) and {entry['b']} (side b)",
                        "k": int(entry["k"]),
                        "manifest": entry["manifest"], "manifest_sha256": entry["manifest_sha256"],
                        "weights": entry["weights"], "weights_sha256": entry["weights_sha256"],
                        "fitted_with": entry.get("fitted_with"),
                        "fit_inputs": manifest.get("inputs") if is_block
                        else {sd: manifest["sides"][sd]["scores"] for sd in ("a", "b")},
                        "scope": None if is_block else entry.get("scope"),
                    },
                    "analysis_set_in_fit": False,
                    "tables": {},
                }
            if is_block:
                what = (f"One coordinate of block {src} of {rel['name']} {rel['version']}: the row's score on one "
                        f"of the block's top-{int(entry['k'])} principal directions over its members' whitened "
                        f"columns; undefined past the row's k' (`{kp_model}`)")
            else:
                what = (f"One coordinate of relation {src} of {rel['name']} {rel['version']}: a frozen CV-CCA "
                        f"canonical direction between blocks {entry['a']} and {entry['b']}, read from the side of "
                        f"the table's block, which it reads at K block coordinates (the side's `block_k` in this "
                        f"table's `leak_guard`; rule 7.2); undefined unless the row is placed through K "
                        f"(`{kp_model}` >= K)")
            labels_at.setdefault(model, {})[tname] = {"interpretability": "opaque", "derivation": "embedding",
                                                      "Description": what, **window}
            # one model may sit in several tables (a relation's two sides): per-table facts here
            models[model]["tables"][tname] = {
                "block": g.block,
                "n_rows": int(len(X)),
                "n_unplaced": int((~np.isfinite(X).any(axis=1)).sum()) if X.shape[1] else int(len(X)),
                "n_below_k": int((np.isfinite(X).any(axis=1) & ~np.isfinite(X).all(axis=1)).sum()),
                "members_absent": list(g.skip_members) if is_block else [],
                "leak_guard": r.leak[model],
            }
    for model, per_table in labels_at.items():  # one across tables: windows checked above, texts per model
        lab = next(iter(per_table.values()))
        models[model]["labels"] = {"default": lab}
        if isinstance(lab.get("window_sec"), float):  # the 1.0 model-level key, a shared number only
            models[model]["window_sec"] = lab["window_sec"]
    for r in results:  # the BIDS-style column sidecar of each table: every labelled column, in table order
        tname = r.grain.table or "base"
        owner = {kp_model: kp_model, gc_model: gc_model,
                 **{c: m for m, X in r.columns.items() for c in _colnames(m, X.shape[1])}}
        cols = {c: labels_at[owner[c]][tname] for c in output[tname]["columns"] if c in owner}
        Path(output[tname]["columns_json"]).write_text(json.dumps(cols, indent=2))
    meta = {
        "schema_version": FAMILY_SCHEMA_VERSION,
        "extractor": "psytwill",
        "extractor_version": __version__,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input": {
            "type": "psytwill-space release projection",
            "set": set_name,
            "release": str(release.path), "release_sha256": sha256_file(release.path),
            "release_name": rel["name"], "release_version": rel["version"],
            "registry": str(registry), "registry_sha256": sha256_file(registry),
            "id_map": {"join": id_join, "pattern": id_pattern},
            "grains": {
                (r.grain.table or "base"): {
                    "block": r.grain.block, "key": r.grain.key, "features": r.grain.features,
                    "key_map": None if not r.grain.key_map else
                    {"path": str(r.grain.key_map), "sha256": sha256_file(r.grain.key_map)},
                    "n_source_ids": len(r.src_ids),
                    "members_absent": list(r.grain.skip_members),
                    "registry_uncovered": r.uncovered,
                    "alignment": "causal" if r.grain.causal else "centred",
                    "window_reads": r.window_reads,
                    "placement": r.placement,
                    "row_accounting": _grain_accounting(r, release.model_prefix),
                } for r in results},
            "absent": rel.get("absent", []),
            "archived_previous": archived,
            "parity": parity,
        },
        "output": output,
        "models": models,
        "total_runtime_sec": runtime_sec,
    }
    side = stem.parent / f"{stem.name}.meta.json"
    side.write_text(json.dumps(meta, indent=2))
    return side
