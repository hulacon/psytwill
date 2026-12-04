"""Long-form feature table — Contract B's `features` surface (§4.2.4).

``psytwill features`` aggregates N extractor CSVs (plus their §4.1
sidecars) into one tidy long table, the feature surface Contract B
promises downstream consumers alongside the relational matrices:

    (stimulus_id, modality, extractor, extractor_version, model, feature
     [, time, onset, offset, voice]) -> value | value_str

Every output row carries the full fixed column set (missing keys are
null), so the schema is stable regardless of which inputs were mixed.
Numeric features land in ``value``; declared-string features (e.g.
``caption_text``) land in ``value_str`` rather than being dropped.

The table carries its own ``schema_version`` (FEATURES_SCHEMA_VERSION),
independent of the §4.1 extractor-sidecar schema the inputs declare.
Output format follows the output suffix: ``.parquet`` (preferred — §4.1's
CSV-only rule binds extractors, not this aggregate surface) or ``.csv``.
A CSV writes its key columns at full round-trip precision, so keys read
back exactly, and ``value`` at ``%.6g``. A ``<stem>.meta.json`` sidecar is
always written alongside.

**A release's store table is archived, not overwritten.** psytwill's own
release families name their release in every model's checkpoint
(``<release>@<version>:...``). When ``output`` already exists and was built
from another release, its table and sidecar are first *copied* to
``<dir>/_archive/<release>_<version>/`` (``-`` as ``_``), listed in that
directory's ``SHA256SUMS`` and checked against it; then the new table
replaces the live one. Rebuilding from the same release, and every
extractor group, archives nothing (psytwill-space 0.3.0 rule 8.4).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from psytwill import __version__
from psytwill.exceptions import EmptyInputError, InputError, SpaceError
from psytwill.matrices import resolve_labels
from psytwill.labels import LabelSource, labels_digest, read_model_labels, resolve, stack_labels
from psytwill.sidecar import (describe_framing, find_sidecar, framing_rule_key, input_framing_rule,
                              load_sidecar, model_checkpoint, model_nulls, model_window_sec)
from psytwill.spaces import INDEX_COLUMNS, detect_embedding_spaces

# 1.1 (psytwill 0.20.0): each input's model entries carry the producer's
# Contract B 1.1 `nulls` map, and the sidecar consolidates them as
# `model_nulls` (additive; 1.0 readers ignore both).
# 1.2 (psytwill 0.49.0): Contract B 1.2 `labels`. Each input's model entries
# carry `labels_sha256` (a digest of the producer's block, or null when the
# input is unlabelled; the block itself is stored once, not per input), and
# the sidecar consolidates `model_labels` ({model: raw block | null}) plus
# `model_labels_from` ({model: {path, created_at}} of the sidecar whose
# block was kept). Additive; older readers ignore all three.
FEATURES_SCHEMA_VERSION = "1.3"  # 1.3: input framing (per-input `framing`, table `input_framing`)

# Reserved columns that survive as keys in the long table; the remaining
# INDEX_COLUMNS are row-identity implementation details and are dropped
# (stimulus_id is handled separately as the primary key).
# Two kinds of coordinate survive into the long table, and only two:
#
#   intrinsic   -- time / onset / offset / voice: properties of the stimulus
#                  itself, which an extractor can legitimately know.
#   structural  -- chunk_idx / word_idx: the extractor's own row order and
#                  grouping, i.e. "which of this stimulus's rows is this".
#
# Experimental variables (trial order, condition, annotator, segment label)
# are deliberately absent. They belong to the experiment, not the extractor,
# and join back onto these coordinates.
#
# The structural ordinals are load-bearing, not decoration. Untimed text has
# all-null onset/offset -- word2psy times nothing, only aud2psy transcripts do
# -- so without chunk_idx/word_idx the key degenerates to
# (stimulus_id, model, feature) and every caption of an image, or every word
# of a chunk, collapses onto one row.
CARRIED_KEYS = ["voice", "time", "onset", "offset", "chunk_idx", "word_idx"]

# Fixed output schema, in column order.
OUTPUT_COLUMNS = [
    "stimulus_id", "voice", "time", "onset", "offset", "chunk_idx", "word_idx",
    "modality", "extractor", "extractor_version", "model", "feature",
    "value", "value_str",
]

# The key that must be unique across all inputs (everything but the values).
KEY_COLUMNS = ["stimulus_id", "voice", "time", "onset", "offset",
               "chunk_idx", "word_idx", "model", "feature"]

# Extractor package -> modality of the stimuli it reads.
MODALITY_MAP = {"viz2psy": "visual", "aud2psy": "audio", "word2psy": "text"}


def _model_prefixes(
    sidecar: dict[str, Any] | None, source: str | Path | None = None,
) -> list[tuple[str, str]]:
    """(prefix, model) pairs from the sidecar's models map, longest first.

    §4.1: the default prefix is the model's registry name; a model may
    declare additional ``prefixes`` (places' ``sunattr``), a list of
    strings; any other shape is refused. Longest-match keeps
    ``clip_text_###`` out of ``clip``.
    """
    pairs: list[tuple[str, str]] = []
    for name, entry in (sidecar or {}).get("models", {}).items():
        prefixes = entry.get("prefixes", []) if isinstance(entry, dict) else []
        if not isinstance(prefixes, list) or not all(isinstance(p, str) for p in prefixes):
            raise InputError(f"{source or 'sidecar'}: models.{name}.prefixes must be a list of "
                             f"strings, got {prefixes!r}.")
        for prefix in prefixes + [name]:
            pairs.append((prefix, name))
    pairs.sort(key=lambda p: len(p[0]), reverse=True)
    return pairs


def _resolve_models(
    columns: list[str],
    sidecar: dict[str, Any] | None,
    source: str | Path | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Map each feature column to its model; return (mapping, unattributed).

    Sidecar-declared prefixes win (longest match); columns of a detected
    embedding space fall back to the space prefix (legacy inputs). What
    remains is kept in the table with a null model, and reported.
    """
    prefixes = _model_prefixes(sidecar, source)
    embedded = {
        col: space.name
        for space in detect_embedding_spaces(columns).values()
        for col in space.columns
    }
    mapping: dict[str, str] = {}
    unattributed: list[str] = []
    for col in columns:
        for prefix, model in prefixes:
            if col == prefix or col.startswith(prefix + "_"):
                mapping[col] = model
                break
        else:
            if col in embedded:
                mapping[col] = embedded[col]
            else:
                unattributed.append(col)
    return mapping, unattributed


def _melt_input(
    path: str | Path,
    modality_map: dict[str, str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One extractor CSV -> long rows + a provenance entry for the sidecar."""
    from psytwill.pipeline import read_scores

    df = read_scores(path)
    meta = load_sidecar(path)

    if "stimulus_id" in df.columns:
        ids, label_column = df["stimulus_id"].astype(str), "stimulus_id"
    else:
        labels, label_column = resolve_labels(df)
        ids = pd.Series(labels, index=df.index)
        warnings.warn(
            f"{path} has no stimulus_id column (Contract B §4.1); using "
            f"{label_column} as the stimulus_id.",
            stacklevel=2,
        )

    feature_cols = [c for c in df.columns if c not in INDEX_COLUMNS]
    if not feature_cols:
        raise InputError(f"{path} has no feature columns (only reserved ones).")
    models, unattributed = _resolve_models(feature_cols, meta, path)
    if unattributed:
        warnings.warn(
            f"{path}: {len(unattributed)} feature column(s) match no "
            f"sidecar model prefix or embedding space "
            f"({', '.join(unattributed[:5])}{', ...' if len(unattributed) > 5 else ''}); "
            "kept with a null model.",
            stacklevel=2,
        )

    extractor = meta.get("extractor") if meta else None
    modality = modality_map.get(extractor) if extractor else None
    label_sources = _label_sources(path, meta, models)

    keys = pd.DataFrame({"stimulus_id": ids})
    for col in CARRIED_KEYS:
        keys[col] = df[col] if col in df.columns else None

    # Contract B §4.1: a model whose sidecar declares `"dtype": "string"` is
    # text however one CSV's cells happen to parse (all blank, or "1990").
    declared = [c for c in feature_cols if _declares_string(meta, models.get(c))]
    is_declared = set(declared)
    retype = [c for c in declared if not pd.api.types.is_string_dtype(df[c])]
    if retype:
        # Default NA tokens still apply here, as for every feature value (only
        # the VERBATIM_COLUMNS keys are read without them): a declared-string
        # cell reading "NA" or "null" is missing, whichever read typed it.
        text = read_scores(path, text_columns=retype, columns=retype)
        for c in retype:
            df[c] = text[c].to_numpy()
    for c in feature_cols:
        if c not in is_declared and _is_gappy_boolean(df[c]):
            df[c] = df[c].astype("float64")  # True/False with a blank: still a number, not text
    numeric = [c for c in feature_cols if c not in is_declared and pd.api.types.is_numeric_dtype(df[c])]
    is_numeric = set(numeric)
    strings = [c for c in feature_cols if c not in is_numeric]
    parts = []
    for cols, value_column in ((numeric, "value"), (strings, "value_str")):
        if not cols:
            continue
        part = pd.concat([keys, df[cols]], axis=1).melt(
            id_vars=list(keys.columns),
            value_vars=cols,
            var_name="feature",
            value_name=value_column,
        )
        if value_column == "value_str":
            part["value_str"] = part["value_str"].astype("string")
        parts.append(part)
    long = pd.concat(parts, ignore_index=True)

    long["model"] = long["feature"].map(models)
    long["modality"] = modality
    if modality is None and meta:
        # An extractor outside MODALITY_MAP may declare modality per model
        # (psytwill's own release families: pspace_v visual, pspace_vl shared).
        per_model = {n: e["modality"] for n, e in meta.get("models", {}).items()
                     if isinstance(e, dict) and e.get("modality")}
        if per_model:
            long["modality"] = long["model"].map(per_model)
    long["extractor"] = extractor
    long["extractor_version"] = meta.get("extractor_version") if meta else None
    for col in ("value", "value_str"):
        if col not in long.columns:
            long[col] = pd.Series(dtype="float64" if col == "value" else "string")

    entry: dict[str, Any] = {
        "path": str(Path(path).resolve()),
        "rows": len(df),
        "label_column": label_column,
        "extractor": extractor,
        "extractor_version": meta.get("extractor_version") if meta else None,
        "schema_version": meta.get("schema_version") if meta else None,
        "modality": modality,
        "n_feature_columns": len(feature_cols),
        "sidecar_created_at": meta.get("created_at") if meta else None,
        "models": {
            name: {"checkpoint": model_checkpoint(meta, name), "nulls": model_nulls(meta, name),
                   "labels_sha256": labels_digest(label_sources[name].labels),
                   # only when declared: an absent key is what every older table holds
                   **({"window_sec": w} if (w := model_window_sec(meta, name)) is not None else {})}
            for name in sorted(set(models.values()))
        },
        # popped by the caller before the sidecar is written: the raw labels
        # and the columns they were resolved against, for the stacking check
        "_labels": label_sources,
    }
    if (rule := input_framing_rule(meta)) is not None:
        entry["framing"] = rule
    if unattributed:
        entry["unattributed_columns"] = unattributed
    return long, entry


def _declares_string(meta: dict[str, Any] | None, model: str | None) -> bool:
    """Whether a model's sidecar entry declares its columns string-valued (the
    key sits on the entry or, as viz2psy writes it, on its ``features``)."""
    entry = (meta or {}).get("models", {}).get(model) if model else None
    if not isinstance(entry, dict):
        return False
    features = entry.get("features")
    return entry.get("dtype") == "string" or (isinstance(features, dict) and features.get("dtype") == "string")


def _is_gappy_boolean(col: pd.Series) -> bool:
    """A True/False column with a missing cell, which read_csv leaves as object."""
    if col.dtype != object:
        return False
    present = col.dropna()
    return len(present) > 0 and all(isinstance(v, (bool, np.bool_)) for v in present)


def _label_sources(path: str | Path, meta: dict[str, Any] | None,
                   models: dict[str, str]) -> dict[str, LabelSource]:
    """Per model of one input: its validated Contract B 1.2 labels (None when
    unlabelled), resolved against the input's own columns of that model so a
    column the block leaves incomplete is refused here, at the producer."""
    side = str(find_sidecar(path) or path)
    by_model: dict[str, list[str]] = {}
    for col, model in models.items():
        by_model.setdefault(model, []).append(col)
    out = {}
    for name, cols in by_model.items():
        labels = read_model_labels(meta, name, where=side)
        resolve(labels, cols, model=name, where=side)
        out[name] = LabelSource(labels, side, meta.get("created_at") if meta else None, frozenset(cols))
    return out


def _stack_labels(held: dict[str, LabelSource], entry: dict[str, Any]) -> None:
    """Fold one input's labels into ``held`` (model -> kept source), refusing a
    structural disagreement (see :func:`psytwill.labels.stack_labels`)."""
    for name, src in entry.get("_labels", {}).items():
        held[name] = stack_labels(name, held.get(name), src)


def _consolidated_labels(held: dict[str, LabelSource]) -> tuple[dict, dict]:
    labels = {m: held[m].labels for m in sorted(held)}
    origin = {m: {"path": held[m].path, "created_at": held[m].created_at} for m in sorted(held)
              if held[m].labels is not None}
    return labels, origin


def _assert_checkpoints(entries: list[dict[str, Any]]) -> None:
    """Refuse one table mixing two checkpoints under one model name."""
    seen: dict[str, tuple[str, str]] = {}  # model -> (checkpoint, path)
    for entry in entries:
        _check_checkpoints(seen, entry)


def _check_checkpoints(seen: dict[str, tuple[str, str]], entry: dict[str, Any]) -> None:
    """:func:`_assert_checkpoints` for one more input, against the inputs before it."""
    for model, info in entry["models"].items():
        checkpoint = info.get("checkpoint")
        if not checkpoint:
            continue
        if model in seen and seen[model][0] != checkpoint:
            raise SpaceError(
                f"Checkpoint mismatch for model {model!r}: "
                f"{seen[model][1]} used {seen[model][0]!r}, "
                f"{entry['path']} used {checkpoint!r}. One features "
                "table cannot mix them; re-extract with matching "
                "checkpoints or build separate tables."
            )
        seen.setdefault(model, (checkpoint, entry["path"]))


def _assert_framing(entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Refuse one table stacking video inputs extracted under different framing
    rules; return the table's rule (``None`` when it holds no video input).

    A video input written before viz2psy 0.17.0 has no stage 0 and reads as
    undeclared: a table of only those is legacy and passes, but it cannot be
    mixed with a declared one (a partial re-extraction). Stills are never
    compared (no bars, square pixels).

    The framing tables the inputs were framed under are recorded, not compared
    (rule 3a.4): ``framing_table_sha256s`` lists every one, sorted, and
    ``framing_table_sha256`` keeps the single sha when there is one (else
    ``None``). Each input's own sha stays in its ``inputs`` entry.
    """
    first: tuple[dict[str, Any], str] | None = None
    for entry in entries:
        first = _check_framing(first, entry)
    return None if first is None else _record_tables(dict(first[0]), entries)


def _record_tables(rule: dict[str, Any], entries: list[dict[str, Any]]) -> dict[str, Any]:
    """``rule`` with the framing-table shas of every video input in ``entries``."""
    if "framing_table_sha256" not in rule:  # legacy (undeclared) rule: no table to record
        return rule
    shas = sorted({e["framing"].get("framing_table_sha256") for e in entries
                   if framing_rule_key(e.get("framing")) is not None} - {None})
    rule["framing_table_sha256"] = shas[0] if len(shas) == 1 else None
    rule["framing_table_sha256s"] = shas
    return rule


def _check_framing(first: tuple[dict[str, Any], str] | None,
                   entry: dict[str, Any]) -> tuple[dict[str, Any], str] | None:
    """:func:`_assert_framing` for one more input: the (rule, path) of the
    first video input so far, refusing ``entry`` if it is framed otherwise."""
    rule = entry.get("framing")
    if framing_rule_key(rule) is None:
        return first
    if first is None:
        return (rule, entry["path"])
    if framing_rule_key(rule) != framing_rule_key(first[0]):
        raise SpaceError(
            f"framing mismatch: {first[1]} was extracted with {describe_framing(first[0])}, "
            f"{entry['path']} with {describe_framing(rule)}. One features table cannot mix "
            "video inputs framed differently; re-extract them all with the same "
            "`viz2psy --framing-table`.")
    return first


def _table_meta(meta_path: Path) -> dict[str, Any]:
    """A features table's sidecar, refused when it declares a schema major this
    psytwill does not write (its fields could mean something else)."""
    meta = json.loads(meta_path.read_text())
    version = meta.get("schema_version")
    major = FEATURES_SCHEMA_VERSION.split(".", 1)[0]
    if version is not None and str(version).split(".", 1)[0] != major:
        raise InputError(f"{meta_path} declares features schema_version {version!r}; this psytwill "
                         f"reads major version {major} only. Upgrade psytwill or rebuild the table.")
    return meta


def group_framing(table: str | Path) -> dict[str, Any] | None | str:
    """The framing rule a features table's video inputs share (``input_framing``).

    ``None``: the table holds no video input (or, for a table built before
    psytwill 0.50.0, no viz2psy input at all). ``"unknown"``: an older table
    with viz2psy inputs, whose framing was not recorded; rebuild it
    (aggregation is cheap) to compare it.
    """
    meta_path = Path(table).with_suffix(".meta.json")
    if not meta_path.exists():
        return "unknown"
    meta = _table_meta(meta_path)
    if "input_framing" in meta:
        return meta["input_framing"]
    if not any(e.get("extractor") == "viz2psy" for e in meta.get("inputs", [])):
        return None
    return "unknown"


def _assert_nulls(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Refuse one table stacking two inputs of a model whose `nulls` differ.

    Returns the consolidated ``{model: nulls}`` map. A 1.0 input (``None``)
    stacked with a 1.1 one is refused too: the table would declare nulls for
    some rows of a model and not others (Contract B §4.1 consumer duties).
    """
    seen: dict[str, tuple[Any, str]] = {}  # model -> (nulls, path)
    for entry in entries:
        _check_nulls(seen, entry)
    return {model: nulls for model, (nulls, _) in sorted(seen.items())}


def _check_nulls(seen: dict[str, tuple[Any, str]], entry: dict[str, Any]) -> None:
    """:func:`_assert_nulls` for one more input, against the inputs before it."""
    for model, info in entry["models"].items():
        got = info.get("nulls")
        if model in seen and seen[model][0] != got:
            first, path = seen[model]
            raise SpaceError(
                f"`nulls` mismatch for model {model!r}: {path} declares "
                f"{_describe_nulls(first)}, {entry['path']} declares {_describe_nulls(got)}. "
                "One features table cannot mix them; run `<extractor> sidecar refresh` "
                "on every input so they all carry the current declaration."
            )
        seen.setdefault(model, (got, entry["path"]))


def _describe_nulls(nulls: Any) -> str:
    if nulls is None:
        return "nothing (a 1.0 sidecar)"
    return f"{len(nulls)} column(s)"


def group_nulls(table: str | Path) -> dict[str, Any]:
    """``{model: nulls-map-or-None}`` recorded in a features table's sidecar.

    A table built before features schema 1.1 has no ``model_nulls``, and a
    table with no sidecar has nothing at all; every model then reads as
    ``None`` (declares nothing), which refuses a fit only where a NaN is
    actually present.
    """
    meta_path = Path(table).with_suffix(".meta.json")
    if not meta_path.exists():
        warnings.warn(f"{table} has no sidecar ({meta_path}); its models declare no `nulls`.",
                      stacklevel=2)
        return {}
    meta = _table_meta(meta_path)
    if "model_nulls" in meta:
        return dict(meta["model_nulls"])
    return {m: None for m in meta.get("models", [])}


def group_window_sec(table: str | Path) -> dict[str, set[float]]:
    """``{model: {window_sec, ...}}`` declared by a group table's inputs (empty
    when no input declares one; several values mean the inputs disagree)."""
    meta_path = Path(table).with_suffix(".meta.json")
    if not meta_path.exists():
        return {}
    out: dict[str, set[float]] = {}
    for entry in _table_meta(meta_path).get("inputs", []):
        for model, info in (entry.get("models") or {}).items():
            if isinstance(info, dict) and info.get("window_sec") is not None:
                out.setdefault(model, set()).add(float(info["window_sec"]))
    return out


def group_labels(table: str | Path) -> tuple[dict[str, dict | None], dict[str, dict]]:
    """``({model: raw labels block | None}, {model: {path, created_at}})`` from a
    features table's sidecar.

    A table built before features schema 1.2 (or with no sidecar) is
    unlabelled: every model reads as ``None``. Never warns, so readers that
    only need labels for a selection can call it freely.
    """
    meta_path = Path(table).with_suffix(".meta.json")
    if not meta_path.exists():
        return {}, {}
    meta = _table_meta(meta_path)
    if "model_labels" in meta:
        return dict(meta["model_labels"]), dict(meta.get("model_labels_from") or {})
    return {m: None for m in meta.get("models", [])}, {}


def group_checkpoints(table: str | Path) -> dict[str, str]:
    """``{model: checkpoint}`` recorded by a features table's inputs (models
    without one are absent)."""
    meta_path = Path(table).with_suffix(".meta.json")
    if not meta_path.exists():
        return {}
    out: dict[str, str] = {}
    for entry in _table_meta(meta_path).get("inputs", []):
        for model, info in (entry.get("models") or {}).items():
            if isinstance(info, dict) and info.get("checkpoint"):
                out.setdefault(model, info["checkpoint"])
    return out


def _schema_max(current: str | None, floor: str) -> str:
    """The later of a table's schema version and the version a refresh brings."""
    def key(v):
        try:
            return tuple(int(x) for x in str(v).split(".")[:2])
        except ValueError:
            return (0, 0)
    return floor if current is None or key(floor) > key(current) else str(current)


def _write_meta(meta_path: Path, meta: dict) -> None:
    tmp = meta_path.with_name(meta_path.name + ".tmp")
    tmp.write_text(json.dumps(meta, indent=2))
    os.replace(tmp, meta_path)


def refresh_group_labels(table: str | Path) -> dict[str, dict | None]:
    """Re-read every input's (refreshed) extractor sidecar into a table's
    ``model_labels``; JSON only, like :func:`refresh_group_nulls`.

    Each input's columns are read from its header (not its rows), so the
    stacking check runs exactly as at aggregation. Refuses, writing nothing,
    if an input's sidecar is gone, a block is malformed, or two inputs of one
    model disagree on a structural label.
    """
    meta_path = Path(table).with_suffix(".meta.json")
    meta = _table_meta(meta_path)
    entries = meta.get("inputs", [])
    # per-input fields can change while the kept block does not (an older
    # input's labels), so they are part of what decides a rewrite
    inputs_before = json.dumps(entries, sort_keys=True)
    held: dict[str, LabelSource] = {}
    for entry in entries:
        side = load_sidecar(entry["path"])
        if side is None and entry.get("extractor"):
            raise InputError(f"{table}: input {entry['path']} had a sidecar when aggregated but "
                             "none is found now; cannot refresh its `labels`.")
        cols = _header_columns(entry["path"])
        models, _ = _resolve_models([c for c in cols if c not in INDEX_COLUMNS], side, entry["path"])
        sources = _label_sources(entry["path"], side, models)
        for name, info in entry["models"].items():
            src = sources.get(name)
            info["labels_sha256"] = labels_digest(src.labels if src else None)
        entry["sidecar_created_at"] = side.get("created_at") if side else None
        _stack_labels(held, {"_labels": {n: s for n, s in sources.items() if n in entry["models"]}})
    labels, origin = _consolidated_labels(held)
    before = (meta.get("schema_version"), meta.get("model_labels"), meta.get("model_labels_from"))
    meta["model_labels"], meta["model_labels_from"] = labels, origin
    meta["schema_version"] = _schema_max(meta.get("schema_version"), "1.2")
    if (before != (meta["schema_version"], labels, origin)
            or json.dumps(entries, sort_keys=True) != inputs_before):
        meta.setdefault("refreshed", []).append({
            "by": f"psytwill {__version__}",
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "fields": ["schema_version", "inputs.*.models.*.labels_sha256", "inputs.*.sidecar_created_at",
                       "model_labels", "model_labels_from"],
            "from_schema_version": before[0],
        })
        _write_meta(meta_path, meta)
    return labels


def _header_columns(path: str | Path) -> list[str]:
    path = Path(path)
    if not path.exists():
        raise InputError(f"Input file not found: {path} (needed to refresh its labels)")
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    return [str(c) for c in pd.read_csv(path, sep=sep, nrows=0).columns]


def refresh_group_nulls(table: str | Path) -> dict[str, Any]:
    """Re-read every input's (refreshed) extractor sidecar into a table's sidecar.

    The feature values do not depend on `nulls`, so after `<extractor>
    sidecar refresh` a group table is brought to features schema 1.1 by
    rewriting its `.meta.json` only -- not by re-aggregating (librispeech
    alone is ~1 h and 40 G). Refuses, writing nothing, if an input's sidecar
    is gone or two inputs of one model disagree.
    """
    meta_path = Path(table).with_suffix(".meta.json")
    meta = _table_meta(meta_path)
    entries = meta.get("inputs", [])
    for entry in entries:
        side = load_sidecar(entry["path"])
        if side is None and entry.get("extractor"):
            raise InputError(f"{table}: input {entry['path']} had a sidecar when aggregated but "
                             "none is found now; cannot refresh its `nulls`.")
        for name, info in entry["models"].items():
            info["nulls"] = model_nulls(side, name)
    consolidated = _assert_nulls(entries)
    before = (meta.get("schema_version"), meta.get("model_nulls"))
    meta["model_nulls"] = consolidated
    meta["schema_version"] = _schema_max(meta.get("schema_version"), "1.1")
    if before != (meta["schema_version"], consolidated):
        meta.setdefault("refreshed", []).append({
            "by": f"psytwill {__version__}",
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "fields": ["schema_version", "inputs.*.models.*.nulls", "model_nulls"],
            "from_schema_version": before[0],
        })
        tmp = meta_path.with_name(meta_path.name + ".tmp")
        tmp.write_text(json.dumps(meta, indent=2))
        os.replace(tmp, meta_path)
    return consolidated


def _key_hash(table: pd.DataFrame) -> np.ndarray:
    """A uint64 hash per row over KEY_COLUMNS.

    The whole table never has to be resident to check key uniqueness -- 8
    bytes a row is enough to find every *candidate* collision, and the exact
    check then runs only on those. For the MMMData store that is 1.4 GB of
    hashes instead of 78 GB of melted rows.
    """
    return pd.util.hash_pandas_object(
        table[KEY_COLUMNS], index=False
    ).to_numpy(dtype="uint64", copy=False)


# How many colliding hashes to confirm exactly. A duplicate key is a hard
# refusal, so the message only needs a handful of real examples -- but the
# suspect set itself can be tens of millions of rows when a column is
# duplicated across every input, and materialising all of them is what an
# unbounded version of this did before it OOMed a 32 GB job.
DUP_CONFIRM_HASHES = 512


def _duplicate_examples(
    inputs: list[str | Path],
    per_input_hashes: list[np.ndarray],
    suspects: np.ndarray,
    modality_map: dict[str, str],
) -> pd.DataFrame:
    """Exact rows behind a bounded sample of colliding hashes.

    Only the inputs carrying one of the sampled hashes are re-melted, and
    only those rows are kept, so confirmation costs a bounded amount of
    memory however pervasive the duplication is.
    """
    sample = suspects[:DUP_CONFIRM_HASHES]
    frames = []
    for path, hashes in zip(inputs, per_input_hashes):
        hit = np.isin(hashes, sample)
        if not hit.any():
            continue
        long, _ = _melt_input(path, modality_map)
        # The coerced key, exactly as hashed: uncoerced, voice 1 (int) and "1" differ.
        rows = _coerce(long.loc[hit])[KEY_COLUMNS].copy()
        rows["_input"] = str(path)
        frames.append(rows)
        del long
    if not frames:
        return pd.DataFrame(columns=[*KEY_COLUMNS, "_input"])
    return pd.concat(frames, ignore_index=True)


def _assert_unique_streaming(
    inputs: list[str | Path],
    per_input_hashes: list[np.ndarray],
    modality_map: dict[str, str],
) -> None:
    """Refuse silent duplicate keys, without holding the table in memory."""
    if not per_input_hashes:
        return
    all_hashes = np.concatenate(per_input_hashes)
    uniq, counts = np.unique(all_hashes, return_counts=True)
    collided = counts > 1
    if not collided.any():
        return
    suspects = uniq[collided]
    # Excess rows over one per key. Exact up to hash collisions, which the
    # confirmation below rules out for the sample it inspects.
    n_excess = int((counts[collided] - 1).sum())

    # Hash collisions are possible, so confirm against the real key tuples
    # before refusing -- on a bounded sample, not the whole suspect set.
    rows = _duplicate_examples(inputs, per_input_hashes, suspects, modality_map)
    duplicated = rows.duplicated(subset=KEY_COLUMNS, keep=False)
    if not duplicated.any():
        return
    dup = rows.loc[duplicated]
    examples = "; ".join(
        "(" + ", ".join(
            f"{k}={v!r}" for k, v in row.items()
            if k != "_input" and pd.notna(v)
        ) + ")"
        for _, row in dup[KEY_COLUMNS].head(3).iterrows()
    )
    n_inputs = len(dup["_input"].unique())
    shown = sorted(dup["_input"].unique())[:4]
    raise InputError(
        f"~{n_excess} duplicate feature key(s) across the inputs; confirmed "
        f"in {n_inputs} of them, e.g. {shown}, rows like {examples}. Each "
        "(stimulus_id, model, feature[, time/onset/offset/voice]) may "
        "appear once; drop the overlapping input or disambiguate upstream."
    )


def _assert_unique(table: pd.DataFrame, sources: pd.Series) -> None:
    """Refuse silent duplicate keys (same feature for one stimulus twice).

    Retained for callers holding a whole table; ``build_features`` uses the
    streaming path instead.
    """
    duplicated = table.duplicated(subset=KEY_COLUMNS, keep=False)
    if not duplicated.any():
        return
    rows = table.loc[duplicated, KEY_COLUMNS].head(3)
    examples = "; ".join(
        "(" + ", ".join(f"{k}={v!r}" for k, v in row.items() if pd.notna(v)) + ")"
        for _, row in rows.iterrows()
    )
    raise InputError(
        f"{int(duplicated.sum())} duplicate feature key(s) across inputs "
        f"{sorted(sources[duplicated].unique())}, e.g. {examples}. Each "
        "(stimulus_id, model, feature[, time/onset/offset/voice]) may "
        "appear once; drop the overlapping input or disambiguate upstream."
    )


OUTPUT_DTYPES = (
    {"time": "float64", "onset": "float64", "offset": "float64",
     "chunk_idx": "Int64", "word_idx": "Int64",
     "value": "float64", "value_str": "string"}
    | {c: "string" for c in ("stimulus_id", "voice", "modality",
                             "extractor", "extractor_version",
                             "model", "feature")}
)


def _coerce(long: pd.DataFrame) -> pd.DataFrame:
    """Fixed column order and dtypes, so every row group shares one schema."""
    return long[OUTPUT_COLUMNS].astype(OUTPUT_DTYPES)


# CSV output: key columns are written at full round-trip precision (Python
# repr, the shortest text that reads back as the same float), so a key never
# rounds into another key or off its grid; value columns keep %.6g.
CSV_VALUE_FORMAT = "%.6g"


def _csv_keys_exact(table: pd.DataFrame) -> pd.DataFrame:
    """``table`` with its float key columns as repr text (null stays empty)."""
    out = table.copy()
    for col in KEY_COLUMNS:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = [None if pd.isna(v) else repr(float(v)) for v in out[col]]
    return out


#: a psytwill release family's model checkpoint: ``<release name>@<version>:<what>``
_RELEASE_CHECKPOINT = re.compile(r"^(?P<name>[A-Za-z0-9._-]+)@(?P<version>[A-Za-z0-9._+-]+):")


def _releases(models: Any) -> set[tuple[str, str]]:
    out = set()
    for e in (models or {}).values():
        m = _RELEASE_CHECKPOINT.match(str((e or {}).get("checkpoint") or "")) if isinstance(e, dict) else None
        if m:
            out.add((m["name"], m["version"]))
    return out


def _input_releases(inputs: list) -> set[tuple[str, str]]:
    """The releases psytwill release families among ``inputs`` were projected from."""
    out = set()
    for path in inputs:
        side = find_sidecar(path)
        if side is not None:
            meta = json.loads(Path(side).read_text())
            if meta.get("extractor") == "psytwill":
                out |= _releases(meta.get("models"))
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def archive_previous_release(output: str | Path, new: set[tuple[str, str]]) -> dict | None:
    """Copy a store table built from another release aside before it is replaced.

    ``new`` is the set of (release, version) the replacement is built from.
    Nothing happens when ``output`` or its sidecar is absent, when the
    existing table names no release (an extractor group), or when it names
    exactly ``new``. A table built from several releases is refused (no one
    archive directory names it). The copy is checked against ``SHA256SUMS``;
    a file of the same name already archived with other bytes is refused.
    """
    output = Path(output)
    meta_path = output.with_suffix(".meta.json")
    if not (output.exists() and meta_path.exists()):
        return None
    old = json.loads(meta_path.read_text())
    held = set()
    for e in old.get("inputs") or []:
        if e.get("extractor") == "psytwill":
            held |= _releases(e.get("models"))
    if not held or held == new:
        return None
    if len(held) > 1:
        names = ", ".join(f"{n}@{v}" for n, v in sorted(held))
        raise SpaceError(f"{output} was built from several releases ({names}); archive it by hand before "
                         "rebuilding it")
    (name, version), = held
    dest = output.parent / "_archive" / f"{name.replace('-', '_')}_{version}"
    files = [output, meta_path]
    shas = {f.name: _sha256(f) for f in files}
    for f in files:
        there = dest / f.name
        if there.exists() and _sha256(there) != shas[f.name]:
            raise SpaceError(f"{there} is already archived with other bytes than {f}; resolve that before "
                             f"rebuilding {output.name}")
    dest.mkdir(parents=True, exist_ok=True)
    sums_path = dest / "SHA256SUMS"
    sums = {}
    if sums_path.exists():
        for line in sums_path.read_text().splitlines():
            if line.strip():
                sha, fname = line.split(maxsplit=1)
                sums[fname.lstrip("*")] = sha
    for f in files:
        if not (dest / f.name).exists():
            shutil.copy2(f, dest / f.name)
        if _sha256(dest / f.name) != shas[f.name]:
            raise SpaceError(f"archive copy {dest / f.name} does not match {f}; {output.name} was not rebuilt")
        sums[f.name] = shas[f.name]
    sums_path.write_text("".join(f"{sha}  {fname}\n" for fname, sha in sorted(sums.items())))
    return {"path": str(dest), "release": f"{name}@{version}", "sha256": shas}


def build_features(
    inputs: list[str | Path],
    output: str | Path,
    modality_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Aggregate extractor CSVs into one long-form feature table.

    Parameters
    ----------
    inputs : list of paths
        Extractor scores CSVs (§4.1 sidecars found automatically;
        sidecar-less inputs are legacy: warned, null provenance).
    output : path
        Output table; ``.parquet`` or ``.csv`` decides the format.
        ``<stem>.meta.json`` is written alongside. A CSV writes its key
        columns (``time``, ``onset``, ``offset``) at full round-trip
        precision and ``value`` at ``%.6g``.
    modality_map : dict or None
        Extractor-package -> modality overrides, merged over the default
        {viz2psy: visual, aud2psy: audio, word2psy: text}.
    """
    output = Path(output)
    fmt = output.suffix.lower().lstrip(".")
    if fmt not in ("parquet", "csv"):
        raise InputError(
            f"Output suffix {output.suffix!r} not supported; use "
            ".parquet (preferred) or .csv."
        )
    merged_map = {**MODALITY_MAP, **(modality_map or {})}
    inputs = list(inputs)

    if fmt == "parquet":
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise InputError(
                f"Writing parquet needs pyarrow ({exc}); pip install "
                "pyarrow, or use a .csv output suffix."
            ) from exc

    output.parent.mkdir(parents=True, exist_ok=True)
    archived = archive_previous_release(output, _input_releases(inputs))
    # Written to a sidecar path and renamed, so a refusal part-way through
    # never leaves a truncated table where a complete one used to be.
    partial = output.with_name(output.name + ".partial")

    entries: list[dict[str, Any]] = []
    held_labels: dict[str, LabelSource] = {}
    skipped_empty: list[str] = []
    per_input_hashes: list[np.ndarray] = []
    seen_checkpoints: dict[str, tuple[str, str]] = {}
    seen_nulls: dict[str, tuple[Any, str]] = {}
    first_framing: tuple[dict[str, Any], str] | None = None
    stimulus_ids: set[str] = set()
    models_seen: set[str] = set()
    n_rows = 0
    writer = None
    wrote_csv_header = False

    try:
        for path in inputs:
            try:
                long, entry = _melt_input(path, merged_map)
            except EmptyInputError:
                # Legitimate, not a defect: a movie with no speech has an
                # empty transcript, a 0.54 s word has no detectable beat.
                # One such input must not take down the whole aggregate.
                skipped_empty.append(str(path))
                per_input_hashes.append(np.empty(0, dtype="uint64"))
                warnings.warn(
                    f"{path} has no rows; skipped (empty inputs are recorded "
                    "in the sidecar as skipped_empty).",
                    stacklevel=2,
                )
                continue
            _stack_labels(held_labels, entry)
            entry.pop("_labels", None)
            entries.append(entry)
            # Incremental, so a checkpoint clash is refused at the input that
            # introduces it rather than after every input has been melted;
            # each input is checked against the state of the ones before it.
            _check_checkpoints(seen_checkpoints, entry)
            _check_nulls(seen_nulls, entry)
            first_framing = _check_framing(first_framing, entry)

            table = _coerce(long)
            del long
            per_input_hashes.append(_key_hash(table))
            n_rows += len(table)
            stimulus_ids.update(table["stimulus_id"].dropna().unique().tolist())
            models_seen.update(table["model"].dropna().unique().tolist())

            if fmt == "parquet":
                batch = pa.Table.from_pandas(table, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(partial, batch.schema)
                writer.write_table(batch)
                del batch
            else:
                _csv_keys_exact(table).to_csv(
                    partial, index=False, float_format=CSV_VALUE_FORMAT,
                    mode="a" if wrote_csv_header else "w",
                    header=not wrote_csv_header,
                )
                wrote_csv_header = True
            del table

        if writer is not None:
            writer.close()
            writer = None
        elif fmt == "parquet":
            # No inputs produced rows; still emit a schema-correct empty file.
            empty = _coerce(pd.DataFrame(columns=OUTPUT_COLUMNS))
            pq.write_table(
                pa.Table.from_pandas(empty, preserve_index=False), partial
            )
        elif not wrote_csv_header:
            _coerce(pd.DataFrame(columns=OUTPUT_COLUMNS)).to_csv(
                partial, index=False
            )

        _assert_unique_streaming(inputs, per_input_hashes, merged_map)
    except BaseException:
        if writer is not None:
            writer.close()
        partial.unlink(missing_ok=True)
        raise

    os.replace(partial, output)

    meta = {
        "schema_version": FEATURES_SCHEMA_VERSION,
        "table": "features",
        "extractor": "psytwill",
        "extractor_version": __version__,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "output": {
            "path": str(output.resolve()),
            "format": fmt,
            "rows": n_rows,
            "columns": OUTPUT_COLUMNS,
            "key_columns": KEY_COLUMNS,
        },
        "inputs": entries,
        "skipped_empty": skipped_empty,
        "n_stimuli": len(stimulus_ids),
        "models": sorted(models_seen),
        "model_nulls": _assert_nulls(entries),
        "input_framing": _assert_framing(entries),
        **({"archived_previous": archived} if archived else {}),
    }
    meta["model_labels"], meta["model_labels_from"] = _consolidated_labels(held_labels)
    meta_path = output.with_suffix(".meta.json")
    _write_meta(meta_path, meta)

    return {
        "output": str(output),
        "meta_path": str(meta_path),
        "rows": n_rows,
        "skipped_empty": skipped_empty,
        "n_stimuli": meta["n_stimuli"],
        "models": meta["models"],
        "inputs": entries,
        "meta": meta,
        "archived_previous": archived,
    }
