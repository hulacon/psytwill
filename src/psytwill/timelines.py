"""Embed stimulus sets in experimental time (contracts §4.3 item 5).

shared1000 and twp1000 are stored *disembodied*: an item with features and
no history. In the experiment each was presented to a subject at a specific
time, in a run, after specific other items. This module reads BIDS
``events.tsv`` files — psytwill's third input class, after extractor CSVs and
the registry — resolves every presentation to a registry ``stimulus_id``, and
emits the presented sequence with the contextual features that exist only
once items are placed in time:

* ``lag_trials`` — stimulus presentations since this item was last shown,
  counted across every events file given (sessions included);
* ``lag_seconds`` — seconds since it was last shown, defined only when the
  previous presentation was in the same scan — same session, task *and* run
  (scans share no clock, and a retrieval ``run-01`` is not the encoding
  ``run-01`` it shares a number with);
* ``prev_session`` / ``prev_task`` / ``prev_run`` — where the previous
  presentation was, so a session lag is derivable post hoc;
* optionally, cosine distance of the item's embedding in one chosen space to
  the mean of the preceding *k* items in the run (``--context-model``).

Resolution is a three-step ladder, so datasets without an mmmdata-style
registry work too:

1. a non-null ``stimulus_id`` column on the events row is taken directly —
   it is §4.1's canonical name, and an events file that already speaks it
   needs no indirection (``stimulus_set`` is the trial-type mapping when it
   applies, else ``"events"``);
2. the registry rules, when a registry is given — §4.2's verified events→id
   mapping, with the registry README authoritative: TB/FIN image trials by
   ``mmmId``; TB/FIN word trials by ``(word, voice)``; NAT movie trials by
   case-insensitive ``movie_name`` against ``movie_name`` and the closed
   ``movie_name_variants`` set;
3. a non-null BIDS ``stim_file`` column: the file's stem becomes the id
   (``stimulus_set`` ``"stim_file"``) — the convention BIDS itself provides,
   so any spec-conforming events file resolves against a feature table whose
   ``stimulus_id`` values are stimulus file stems.

An events row that should resolve and does not is an error naming the
reference — a dropped presentation is exactly the silent failure the
registry exists to prevent. A row whose trial type references a registry set
when no registry was given is such an error, not a generic fallback.

**The boundary is unchanged.** Time here is experimental time — onsets as the
events file records them. HRF convolution, TR resampling and anything with a
brain target are Contract C and braintwill's.

The dense (NAT movie) half of the item — shifting a movie's frame-grid
features by its onset in the run — is not built here. Movie presentations
resolve and get lags like any other item; their within-movie timeline goes
through :mod:`psytwill.project` when a consumer asks for it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from psytwill import __version__
from psytwill.exceptions import InputError

TIMELINES_SCHEMA_VERSION = "1.0"

#: Registry tables (contracts §4.2), file name -> the column carrying the
#: value events reference.
REGISTRY_TABLES = {
    "shared1000": "shared1000.tsv",
    "twp1000": "twp1000.tsv",
    "movies": "movies.tsv",
}

#: events ``trial_type`` -> stimulus set. Rows with any other trial type
#: (rest, math, fixation, title, ...) are kept as non-stimulus rows.
STIMULUS_TRIAL_TYPES = {"image": "shared1000", "word": "twp1000", "movie": "movies"}

#: Fixed leading columns of the output, in order. Every events column not
#: consumed by the join is appended after them, unchanged.
TIMELINE_COLUMNS = [
    "subject", "session", "task", "run", "row_idx", "presentation_idx",
    "onset", "duration", "trial_type", "is_stimulus", "stimulus_set",
    "stimulus_id", "voice", "n_prior", "lag_trials", "lag_seconds",
    "prev_session", "prev_task", "prev_run",
]
KEY_COLUMNS = ["subject", "session", "task", "run", "row_idx"]

#: events columns the join consumes; everything else passes through.
_CONSUMED = {
    "onset", "duration", "trial_type", "mmmId", "word", "voice", "movie_name",
    "stimulus_id", "stim_file",
}

#: The missing-value spellings of a BIDS table (BIDS writes ``n/a``). Read
#: only these as missing in identity columns: pandas' default list would turn
#: words such as "none", "null" or "NA" into missing references.
_NA_VALUES = ["", "n/a"]
#: events columns read as identity strings, with only ``_NA_VALUES`` missing.
_ID_COLUMNS = ("word", "voice", "movie_name", "stimulus_id", "stim_file")
#: features-table columns :func:`load_item_features` reads.
_ITEM_COLUMNS = ("stimulus_id", "voice", "time", "onset", "offset", "model", "feature", "value")

_ENTITY_RE = re.compile(
    r"sub-(?P<subject>[^_]+)_ses-(?P<session>[^_]+)_task-(?P<task>[^_]+)"
    r"(?:_run-(?P<run>[^_]+))?_events\.tsv$"
)


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------

@dataclass
class Registry:
    """The three dataset-owned ``stimulus_id`` tables, as lookup maps."""

    path: Path
    by_mmm_id: dict[int, str] = field(default_factory=dict)
    words: set[str] = field(default_factory=set)
    by_movie_name: dict[str, str] = field(default_factory=dict)
    rows: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_dir(cls, path: str | Path) -> "Registry":
        path = Path(path)
        missing = [f for f in REGISTRY_TABLES.values() if not (path / f).exists()]
        if missing:
            raise InputError(
                f"Registry at {path} lacks {missing}. The registry is dataset-owned "
                "(stimuli/stimulus_registry/), generated by mmmdata's "
                "build_stimulus_registry.py; point --registry at that directory."
            )
        reg = cls(path=path)
        read = {"sep": "\t", "dtype": str, "keep_default_na": False, "na_values": _NA_VALUES}
        shared = pd.read_csv(path / REGISTRY_TABLES["shared1000"], **read)
        _require(shared, ["stimulus_id", "mmmId"], REGISTRY_TABLES["shared1000"])
        reg.by_mmm_id = {int(m): s for m, s in zip(shared["mmmId"], shared["stimulus_id"])}
        twp = pd.read_csv(path / REGISTRY_TABLES["twp1000"], **read)
        _require(twp, ["stimulus_id"], REGISTRY_TABLES["twp1000"])
        reg.words = set(twp["stimulus_id"])
        movies = pd.read_csv(path / REGISTRY_TABLES["movies"], **read).fillna("")
        _require(movies, ["stimulus_id", "movie_name"], REGISTRY_TABLES["movies"])
        for _, row in movies.iterrows():
            names = [row["movie_name"]] + [
                v for v in str(row.get("movie_name_variants", "")).split("|") if v
            ]
            for name in names:
                key = name.strip().lower()
                if key in reg.by_movie_name and reg.by_movie_name[key] != row["stimulus_id"]:
                    raise InputError(
                        f"movies.tsv: '{name}' maps to both {reg.by_movie_name[key]} "
                        f"and {row['stimulus_id']}; the variant set must be unambiguous."
                    )
                reg.by_movie_name[key] = row["stimulus_id"]
        reg.rows = {"shared1000": len(shared), "twp1000": len(twp), "movies": len(movies)}
        return reg

    def resolve(self, stimulus_set: str, row: pd.Series) -> tuple[str, Optional[str]]:
        """``(stimulus_id, voice)`` for one events row, or raise KeyError."""
        if stimulus_set == "shared1000":
            raw = row.get("mmmId")
            if _isna(raw):
                raise KeyError("image trial without an mmmId")
            try:
                mmm = int(float(raw))
            except (TypeError, ValueError):
                raise KeyError(f"mmmId {raw!r} is not a number") from None
            sid = self.by_mmm_id.get(mmm)
            if sid is None:
                raise KeyError(f"mmmId {int(float(raw))} not in shared1000.tsv")
            return sid, None
        if stimulus_set == "twp1000":
            word, voice = row.get("word"), row.get("voice")
            if _isna(word):
                raise KeyError("word trial without a word")
            if _isna(voice):
                raise KeyError(f"word '{word}' without a voice (the twp rule is (word, voice))")
            if str(word) not in self.words:
                raise KeyError(f"word '{word}' not in twp1000.tsv")
            return str(word), str(voice)
        if stimulus_set == "movies":
            name = row.get("movie_name")
            if _isna(name) or not str(name).strip():
                raise KeyError("movie trial without a movie_name")
            sid = self.by_movie_name.get(str(name).strip().lower())
            if sid is None:
                raise KeyError(f"movie_name '{name}' not in movies.tsv (name or variants)")
            return sid, None
        raise KeyError(f"unknown stimulus set {stimulus_set!r}")


def _require(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise InputError(f"{name} lacks columns {missing}; have {list(df.columns)}")


def _isna(v: Any) -> bool:
    if v is None or (pd.api.types.is_scalar(v) and pd.isna(v)):
        return True
    return str(v).strip().lower() in {"", "n/a"}


# --------------------------------------------------------------------------
# events -> presentations
# --------------------------------------------------------------------------

def parse_entities(path: str | Path) -> dict[str, Optional[str]]:
    """BIDS entities from the file name, or a per-file fallback for non-BIDS names.

    A name that mentions ``sub-`` but does not parse is refused — it is far
    more likely a malformed BIDS name than a deliberate convention. Any other
    name gets no subject/session/run and its stem (minus ``_events``) as the
    task, so two generic files never look like the same scan: ``lag_seconds``
    and context windows treat files that share no parsed entities as sharing
    no clock, which is the safe reading.
    """
    name = Path(path).name
    m = _ENTITY_RE.search(name)
    if m:
        return m.groupdict()
    if "sub-" in name:
        raise InputError(
            f"{name} mentions 'sub-' but is not a BIDS events file name "
            "(sub-XX_ses-YY_task-T[_run-RR]_events.tsv); fix the name — a "
            "typo here would silently get generic per-file treatment."
        )
    stem = Path(path).stem
    if stem.endswith("_events"):
        stem = stem[: -len("_events")]
    return {"subject": None, "session": None, "task": stem, "run": None}


def _stimulus_set_for(row: pd.Series) -> Optional[str]:
    tt = row.get("trial_type")
    # a trial_type spelled "none" or "nan" names no type (it is not an id)
    if not _isna(tt) and str(tt).strip().lower() not in {"none", "nan"}:
        return STIMULUS_TRIAL_TYPES.get(str(tt))
    # No trial_type: fall back to which reference the row carries.
    if not _isna(row.get("movie_name")):
        return "movies"
    if not _isna(row.get("mmmId")):
        return "shared1000"
    if not _isna(row.get("word")):
        return "twp1000"
    return None


def read_events(
    paths: Sequence[str | Path], registry: Optional[Registry] = None
) -> pd.DataFrame:
    """Every row of every events file, resolved, in presentation order.

    Resolution follows the module-docstring ladder: an explicit
    ``stimulus_id`` column wins, the registry rules apply when a registry is
    given, and a BIDS ``stim_file`` stem is the no-registry fallback. A row
    whose trial type names a registry set is an error without a registry —
    not a silent non-stimulus row.

    Order is (subject, session, run, onset, file row). Subject, session and
    run sort as integers when they are digits, so ``ses-10`` follows
    ``ses-09``; each subject's presentations are one block.

    Two files that share a session and run number but not a task (TB
    encoding and retrieval are numbered independently) interleave by onset
    under this order, so ``row_idx``/``presentation_idx`` and therefore
    ``lag_trials`` count across both scans as if they were one. The true
    order of scans within a session is in ``scans.tsv``, which this reader
    does not consult yet; give it one task per call when that matters.
    """
    frames = []
    unresolved: list[str] = []
    generic: dict[str, Path] = {}
    for p in paths:
        p = Path(p)
        ents = parse_entities(p)
        if ents["subject"] is None:
            # A generic file's clock is its stem; two files with one stem
            # (run1/events.tsv, run2/events.tsv) would merge into one scan.
            seen = generic.setdefault(str(ents["task"]), p)
            if seen != p:
                raise InputError(
                    f"{seen} and {p} are non-BIDS events files with the same "
                    f"name stem {ents['task']!r}, so they would share one clock; "
                    "rename them apart (or use BIDS names)."
                )
        ev = pd.read_csv(p, sep="\t", na_values=["n/a"])
        ids = [c for c in _ID_COLUMNS if c in ev.columns]
        if ids:
            raw = pd.read_csv(p, sep="\t", usecols=ids, dtype=str,
                              keep_default_na=False, na_values=_NA_VALUES)
            for c in ids:
                ev[c] = raw[c].astype(object).where(raw[c].notna(), None)
        for col in ("onset", "duration"):
            if col not in ev.columns:
                raise InputError(f"{p.name} lacks required BIDS column {col!r}")
        if "trial_type" not in ev.columns:
            ev["trial_type"] = None  # optional in BIDS; generic files may omit it
        sets, sids, voices = [], [], []
        for i, row in ev.iterrows():
            direct = row.get("stimulus_id")
            if not _isna(direct):
                sset = _stimulus_set_for(row) or "events"
                voice = row.get("voice")
                sets.append(sset); sids.append(str(direct))
                voices.append(None if _isna(voice) else str(voice))
                continue
            sset = _stimulus_set_for(row)
            stim_file = row.get("stim_file")
            if sset is None:
                if _isna(stim_file):
                    sets.append(None); sids.append(None); voices.append(None)
                    continue
                voice = row.get("voice")
                sets.append("stim_file"); sids.append(Path(str(stim_file)).stem)
                voices.append(None if _isna(voice) else str(voice))
                continue
            if registry is None:
                if not _isna(stim_file):
                    voice = row.get("voice")
                    sets.append("stim_file"); sids.append(Path(str(stim_file)).stem)
                    voices.append(None if _isna(voice) else str(voice))
                    continue
                unresolved.append(
                    f"{p.name} row {i} ({sset}): references the {sset!r} registry "
                    "set but no registry was given; pass --registry, or carry a "
                    "stimulus_id or stim_file column"
                )
                sets.append(sset); sids.append(None); voices.append(None)
                continue
            try:
                sid, voice = registry.resolve(sset, row)
            except KeyError as exc:
                unresolved.append(f"{p.name} row {i} ({sset}): {exc}")
                sets.append(sset); sids.append(None); voices.append(None)
                continue
            sets.append(sset); sids.append(sid); voices.append(voice)
        ev = ev.copy()
        ev["stimulus_set"] = sets
        ev["stimulus_id"] = sids
        ev["voice"] = voices  # the resolved voice replaces the raw column
        for k, v in ents.items():
            ev[k] = v
        ev["_file_order"] = np.arange(len(ev))
        frames.append(ev)
    if unresolved:
        shown = "\n  ".join(unresolved[:20])
        more = "" if len(unresolved) <= 20 else f"\n  ... and {len(unresolved) - 20} more"
        raise InputError(
            f"{len(unresolved)} stimulus reference(s) did not resolve against the registry:\n  "
            f"{shown}{more}\nEither the events file is wrong or the registry is stale "
            "(regenerate with build_stimulus_registry.py --check)."
        )
    if not frames:
        raise InputError("no events files given")
    tl = pd.concat(frames, ignore_index=True)
    tl["_sub_sort"] = tl["subject"].map(_sortable)
    tl["_ses_sort"] = tl["session"].map(_sortable)
    tl["_run_sort"] = tl["run"].map(_sortable)
    tl = tl.sort_values(["_sub_sort", "_ses_sort", "_run_sort", "onset", "_file_order"], kind="stable")
    tl = tl.drop(columns=["_sub_sort", "_ses_sort", "_run_sort", "_file_order"]).reset_index(drop=True)
    tl["row_idx"] = np.arange(len(tl))
    tl["is_stimulus"] = tl["stimulus_id"].notna()
    return tl


def _sortable(v: Any) -> tuple[int, Any]:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return (0, "")
    s = str(v)
    return (1, int(s)) if s.isdigit() else (2, s)


# --------------------------------------------------------------------------
# contextual features
# --------------------------------------------------------------------------

def add_lags(tl: pd.DataFrame) -> pd.DataFrame:
    """``presentation_idx``, ``n_prior``, ``lag_trials``, ``lag_seconds``, ``prev_*``.

    Identity is ``stimulus_id`` alone, within one subject: the same word in
    another voice is the same item, and another subject's showing is not a
    prior presentation. ``lag_trials`` counts stimulus presentations (rows
    with an id) between the two showings, across everything given for that
    subject. ``lag_seconds`` is the onset difference when the previous showing
    was in the same scan (same subject, session, task and run), else NaN —
    onsets in different scans share no clock, and two tasks' ``run-01`` files
    are two scans.
    """
    tl = tl.copy()
    sids, subs = tl["stimulus_id"].to_numpy(), tl["subject"].to_numpy()
    sess, tasks, runs = tl["session"].to_numpy(), tl["task"].to_numpy(), tl["run"].to_numpy()
    onsets = tl["onset"].to_numpy()
    stim = tl["is_stimulus"].to_numpy()
    pres_idx = np.full(len(tl), np.nan)
    pres_idx[stim] = np.arange(int(stim.sum()))
    tl["presentation_idx"] = pres_idx

    n_prior = np.full(len(tl), np.nan)
    lag_trials = np.full(len(tl), np.nan)
    lag_seconds = np.full(len(tl), np.nan)
    prev_ses: list[Optional[str]] = [None] * len(tl)
    prev_task: list[Optional[str]] = [None] * len(tl)
    prev_run: list[Optional[str]] = [None] * len(tl)
    last: dict[tuple, tuple[int, float, str, str, Optional[str], int]] = {}
    count: dict[tuple, int] = {}
    for i in np.flatnonzero(stim):
        sid = (subs[i], sids[i])
        n_prior[i] = count.get(sid, 0)
        if sid in last:
            p_idx, p_onset, p_ses, p_task, p_run, _ = last[sid]
            lag_trials[i] = pres_idx[i] - p_idx
            same_scan = p_ses == sess[i] and p_task == tasks[i] and p_run == runs[i]
            if same_scan:
                lag_seconds[i] = float(onsets[i]) - p_onset
            prev_ses[i] = p_ses
            prev_task[i] = p_task
            prev_run[i] = p_run
        last[sid] = (pres_idx[i], float(onsets[i]), sess[i], tasks[i], runs[i], i)
        count[sid] = count.get(sid, 0) + 1
    tl["n_prior"] = n_prior
    tl["lag_trials"] = lag_trials
    tl["lag_seconds"] = lag_seconds
    tl["prev_session"] = prev_ses
    tl["prev_task"] = prev_task
    tl["prev_run"] = prev_run
    return tl


def load_item_features(
    features_path: str | Path, models: Optional[Sequence[str]] = None
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Item-level rows of a psytwill ``features`` table, pivoted wide.

    Only untimed rows qualify (``time``, ``onset`` and ``offset`` all null):
    a timeline attaches features *of the item*, not of a moment within it.
    Returns the wide frame keyed by ``(stimulus_id, voice)`` and the
    model -> feature-columns map. The frame holds one row per
    ``(stimulus_id, voice)`` pair the table holds (a missing voice is its own
    key), not the full stimulus x voice product: a stimulus has no row for a
    voice the table gives it no values in.
    """
    p = Path(features_path)
    # only the columns read below: a store's other columns (value_str, the
    # provenance strings) can outweigh the values
    if p.suffix == ".parquet":
        from psytwill.store import _schema_names

        names = _schema_names(p)
        long = pd.read_parquet(p, columns=[c for c in _ITEM_COLUMNS if c in names])
    else:
        # values and times parse with pandas' defaults ("NaN" is missing);
        # the id columns are re-read so an id such as "NA" stays a key
        long = pd.read_csv(p, dtype={"stimulus_id": str, "voice": str},
                           usecols=lambda c: c in _ITEM_COLUMNS)
        ids = [c for c in ("stimulus_id", "voice") if c in long.columns]
        if ids:
            raw = pd.read_csv(p, usecols=ids, dtype=str,
                              keep_default_na=False, na_values=_NA_VALUES)
            for c in ids:
                long[c] = raw[c]
    need = {"stimulus_id", "model", "feature", "value"}
    if not need <= set(long.columns):
        raise InputError(
            f"{p.name} is not a psytwill features table (needs {sorted(need)}); "
            "build one with `psytwill features`."
        )
    untimed = long
    for col in ("time", "onset", "offset"):
        if col in untimed.columns:
            untimed = untimed[untimed[col].isna()]
    if models:
        unknown = sorted(set(models) - set(untimed["model"].unique()))
        if unknown:
            raise InputError(
                f"models {unknown} have no item-level rows in {p.name}; available: "
                f"{sorted(untimed['model'].unique())}"
            )
        untimed = untimed[untimed["model"].isin(models)]
    if untimed.empty:
        raise InputError(f"{p.name} has no item-level (untimed) feature rows to attach")
    if "voice" not in untimed.columns:
        untimed = untimed.assign(voice=None)
    # Replicates (several captions of one image, the words of a chunk) pool
    # by mean, as store.load_spaces pools them — never first-row-wins. One row
    # per (stimulus_id, voice) the table holds, a missing voice included; not
    # the stimulus x voice product, which a pivot without dropna would add as
    # all-NaN rows.
    key = ["stimulus_id", "voice"]
    wide = (
        untimed.groupby(key + ["feature"], observed=True, sort=True, dropna=False)[["value"]]
        .mean().unstack("feature").sort_index(axis=1)
    )
    wide.columns = wide.columns.droplevel(0)
    wide = wide.reset_index()
    wide.columns.name = None
    model_cols = {
        m: sorted(untimed.loc[untimed["model"] == m, "feature"].unique().tolist())
        for m in untimed["model"].unique()
    }
    return wide, model_cols


def attach_features(tl: pd.DataFrame, wide: pd.DataFrame) -> pd.DataFrame:
    """Left-join item features onto the timeline.

    Voice-specific rows (twp1000 audio spaces) join on ``(stimulus_id,
    voice)``; voice-less rows join on ``stimulus_id`` alone. A stimulus row
    with no features in the table keeps NaN — presence is the store's
    statement, not the timeline's.
    """
    feats = [c for c in wide.columns if c not in ("stimulus_id", "voice")]
    voiced = wide[wide["voice"].notna()]
    unvoiced = wide[wide["voice"].isna()].drop(columns=["voice"])
    out = tl.copy()
    if not unvoiced.empty:
        out = out.merge(unvoiced, on="stimulus_id", how="left")
    if not voiced.empty:
        vcols = [c for c in feats if voiced[c].notna().any()]
        v = voiced[["stimulus_id", "voice"] + vcols]
        out = out.merge(v, on=["stimulus_id", "voice"], how="left", suffixes=("", "__voiced"))
        for c in vcols:
            dup = f"{c}__voiced"
            if dup in out.columns:
                out[c] = out[c].where(out[c].notna(), out[dup])
                out = out.drop(columns=[dup])
    return out


def add_context_distance(tl: pd.DataFrame, model: str, cols: Sequence[str], k: int) -> pd.DataFrame:
    """Cosine distance from each item to the mean of the preceding *k* items.

    Context is the preceding *k* stimulus presentations **in the same scan
    (subject, session, task and run)** that carry this model's features; the first
    item of a scan has no context and gets NaN. Column: ``ctx_{model}_k{k}_cosdist``.
    """
    if k < 1:
        raise InputError("--context-k must be >= 1")
    missing = [c for c in cols if c not in tl.columns]
    if missing:
        raise InputError(f"model {model!r}: feature columns not attached: {missing[:5]}")
    name = f"ctx_{model}_k{k}_cosdist"
    out = np.full(len(tl), np.nan)
    X = tl[list(cols)].to_numpy(dtype=float)
    stim = tl["is_stimulus"].to_numpy()
    scans = tl.groupby(["subject", "session", "task", "run"], sort=False, dropna=False)
    for idx in scans.indices.values():
        history: list[np.ndarray] = []
        for i in idx:
            if not stim[i]:
                continue
            x = X[i]
            if np.isnan(x).any():
                continue
            if history:
                ctx = np.mean(history[-k:], axis=0)
                denom = np.linalg.norm(x) * np.linalg.norm(ctx)
                out[i] = 1.0 - float(x @ ctx / denom) if denom > 0 else np.nan
            history.append(x)
    tl = tl.copy()
    tl[name] = out
    return tl


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------

def build_timeline(
    events: Sequence[str | Path],
    registry_dir: Optional[str | Path],
    output: str | Path,
    features: Optional[str | Path] = None,
    models: Optional[Sequence[str]] = None,
    context_model: Optional[str] = None,
    context_k: int = 5,
) -> dict[str, Any]:
    """The ``timelines`` verb: events [+ registry] [+ features] -> one table + sidecar.

    ``registry_dir`` is optional: events that carry their own ``stimulus_id``
    (or BIDS ``stim_file``) column resolve without one.
    """
    registry = None if registry_dir is None else Registry.from_dir(registry_dir)
    tl = add_lags(read_events(events, registry))

    model_cols: dict[str, list[str]] = {}
    ctx_cols: list[str] = []
    if features is not None:
        wide, model_cols = load_item_features(features, models)
        tl = attach_features(tl, wide)
    if context_model is not None:
        if features is None:
            raise InputError("--context-model needs --features to supply the embedding")
        if context_model not in model_cols:
            raise InputError(
                f"--context-model {context_model!r} is not among the attached models "
                f"{sorted(model_cols)}"
            )
        tl = add_context_distance(tl, context_model, model_cols[context_model], context_k)
        ctx_cols = [f"ctx_{context_model}_k{context_k}_cosdist"]

    # Fixed columns first, passthrough after, feature columns last.
    passthrough = [
        c for c in tl.columns
        if c not in TIMELINE_COLUMNS and c not in _CONSUMED
        and not any(c in v for v in model_cols.values()) and c not in ctx_cols
    ]
    feature_cols = [c for v in model_cols.values() for c in v if c in tl.columns]
    tl = tl[TIMELINE_COLUMNS + passthrough + feature_cols + ctx_cols]

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix == ".parquet":
        tl.to_parquet(output, index=False)
    elif output.suffix in (".csv", ".tsv"):
        tl.to_csv(output, index=False, sep="\t" if output.suffix == ".tsv" else ",")
    else:
        raise InputError(f"output must be .parquet, .csv or .tsv, got {output.suffix!r}")

    n_stim = int(tl["is_stimulus"].sum())
    meta = {
        "schema_version": TIMELINES_SCHEMA_VERSION,
        "table": "timelines",
        "extractor": "psytwill",
        "extractor_version": __version__,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "output": {
            "path": str(output.resolve()),
            "rows": int(len(tl)),
            "presentations": n_stim,
            "columns": list(tl.columns),
            "key_columns": KEY_COLUMNS,
        },
        "inputs": {
            "events": [str(Path(p).resolve()) for p in events],
            "registry": None if registry is None else
            {"path": str(Path(registry_dir).resolve()), "rows": registry.rows},
            "features": None if features is None else str(Path(features).resolve()),
            "models": sorted(model_cols),
        },
        "context": None if context_model is None else {"model": context_model, "k": context_k},
        "sets": tl.loc[tl["is_stimulus"], "stimulus_set"].value_counts().to_dict(),
        "time_semantics": "experimental time: onsets as recorded in events.tsv; "
        "lag_seconds only within one run; no HRF, no TR (Contract C).",
    }
    meta_path = output.with_suffix(".meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    return {
        "output": str(output),
        "meta_path": str(meta_path),
        "rows": int(len(tl)),
        "presentations": n_stim,
        "sets": meta["sets"],
        "models": sorted(model_cols),
    }
