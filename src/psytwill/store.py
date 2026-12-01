"""Read the long-form feature table back into per-space matrices.

:mod:`psytwill.features` writes the Contract B aggregate surface: one tidy
table keyed ``(stimulus_id, model, feature[, time, onset, offset, voice,
chunk_idx, word_idx])``. This module reads it back the other way, producing
the ``(n_stimuli, n_features)`` matrix per model that :mod:`psytwill.compare`
needs. ``features`` melts; ``store`` unmelts.

The three rules here are not conveniences — each one was measured against the
real store, and skipping any of them puts a wrong number in the output rather
than raising:

**Declared-string families are not spaces.** A model whose ``value`` is null
throughout and whose ``value_str`` carries text (a BLIP caption, a human
annotation) is the *input* to some other model's embedding, not a geometry.
Loaded naively it becomes an all-NaN matrix that silently drops every row.

**Replicates pool, they do not stack.** Five human captions describe one
image; five rows share one ``stimulus_id`` and differ only in ``chunk_idx``.
Pooling keeps the row index the stimulus. Stacking would quietly change what
a row *is*, and every downstream measure assumes rows are stimuli.

**Identical spaces must be deduped.** The same model is legitimately present
in more than one group file — ``ebind`` appears in both the image group and
its own group, byte-identical. Left in, a space trivially predicts itself and
the comparison matrix acquires a meaningless perfect cell.

**Prefixed provenance columns are not dimensions.** Contract B §4.1 reserves
*unprefixed* names (``chunk_idx``, ``n_words``, ...), so a per-model
bookkeeping column named ``{model}_n_pooled`` is a feature column by the
letter of the contract and is attributed to its model — correctly, for
provenance. As geometry it is poison: measured on the real store, a count
with sd 1.14 sat beside fasttext embedding dimensions with sd 0.0085 and
*was* PC1, dragging the participation ratio of ``cap:fasttext`` to 1.1 and of
``cap:word2vec`` to 1.7 against 2.2 and 20.0 for the same spaces without it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Literal, Sequence

import numpy as np
import pandas as pd

from psytwill.exceptions import InputError, SpaceError

DEFAULT_KEY: tuple[str, ...] = ("stimulus_id",)
VALUE_COLUMNS = ("value", "value_str")
META_COLUMNS = ("modality", "extractor", "extractor_version")

RESERVED_FEATURE_SUFFIXES: tuple[str, ...] = ("_n_pooled",)
"""Suffixes marking a prefixed provenance column rather than a dimension.

Kept as suffixes, not full names, because the column is namespaced to its
model by design (word2psy 0.5.0 named it ``{prefix}_n_pooled`` precisely so
the melt would attribute it). Unprefixed reserved names never reach here —
:mod:`psytwill.features` drops them at melt time.
"""


@dataclass
class SpaceMatrix:
    """One feature space, rows aligned to a stimulus key."""

    name: str
    labels: list[str]
    X: np.ndarray
    features: list[str]
    modality: str | None = None
    extractor: str | None = None
    n_replicates: int = 1
    """Max source rows collapsed into one output row (1 = no pooling happened)."""

    @property
    def n(self) -> int:
        return self.X.shape[0]

    @property
    def dim(self) -> int:
        return self.X.shape[1]

    def __repr__(self) -> str:  # pragma: no cover - display only
        return f"SpaceMatrix({self.name!r}, n={self.n}, dim={self.dim})"


@dataclass
class LoadReport:
    """What the loader did, so a driver can record it rather than infer it."""

    loaded: list[str] = field(default_factory=list)
    skipped_string: list[str] = field(default_factory=list)
    skipped_empty: list[str] = field(default_factory=list)
    pooled: dict[str, int] = field(default_factory=dict)
    deduped: dict[str, str] = field(default_factory=dict)
    """Dropped space -> the identical space it duplicated."""
    dropped_provenance: dict[str, list[str]] = field(default_factory=dict)
    """Space -> prefixed provenance columns excluded from its matrix."""
    nulls: dict[str, dict | None] = field(default_factory=dict)
    """Space -> its Contract B 1.1 `nulls` map from the table sidecar(s); None = 1.0."""
    excluded_rows: dict[str, int] = field(default_factory=dict)
    """Space -> rows dropped by an --exclude-rows file (absent = no file given)."""
    labels: dict[str, dict | None] = field(default_factory=dict)
    """Space -> its model's Contract B 1.2 `labels` block from the table sidecar(s); None = unlabelled."""
    checkpoints: dict[str, str | None] = field(default_factory=dict)
    """Space -> its model's checkpoint as the table sidecar(s) record it."""
    label_sources: dict[str, list[str]] = field(default_factory=dict)
    """Space -> the table(s) its labels were read from (named when a refresh is needed)."""
    row_cache: dict | None = None
    # `space fit` only: the load's row arithmetic (cli._load_accounting)
    row_accounting: dict | None = None
    """The stage-0 row cache's record (`psytwill.rowcache.RowCache.record`); None = not used."""


def _read(
    path: Path,
    columns: Sequence[str],
    model: str | None = None,
    models: Iterable[str] | None = None,
    stimulus_ids: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Read selected columns, string columns as categoricals.

    ``stimulus_ids`` keeps only those stimuli, filtered inside the parquet
    read, so a projection of 1,000 items out of a 73,000-item fit corpus never
    materializes the other 72,000.

    One pass per *file*, not per model: the long table repeats `stimulus_id`,
    `model` and `feature` on every row, so a 15.9 M-row group re-read once per
    model dominated everything else. Dictionary-encoding the string columns is
    what makes a single whole-file read affordable.

    Every groupby downstream must pass ``observed=True`` — grouping categorical
    keys without it forms the full cartesian product of categories, which for
    (stimulus_id x feature) is millions of empty cells.
    """
    import pyarrow.parquet as pq

    filters = []
    if model is not None:
        filters.append(("model", "=", model))
    elif models is not None:
        filters.append(("model", "in", list(models)))
    if stimulus_ids is not None:
        filters.append(("stimulus_id", "in", sorted(set(map(str, stimulus_ids)))))
    filters = filters or None
    try:
        table = pq.read_table(path, columns=list(columns), filters=filters)
        df = table.to_pandas(strings_to_categorical=True)
        # Each file's dictionary order is its own; sort_index on a categorical
        # follows category codes, so two files holding the same rows would
        # come back in different row orders. Lexical categories make row
        # order a property of the data, not of the file that carried it.
        for c in df.columns:
            if isinstance(df[c].dtype, pd.CategoricalDtype):
                df[c] = df[c].cat.reorder_categories(
                    sorted(df[c].cat.categories), ordered=True
                )
        return df
    except Exception as exc:  # pragma: no cover - environment-dependent
        raise InputError(
            f"Could not read '{path}' ({exc}). Parquet input needs pyarrow; "
            "install pyarrow, or aggregate to .csv first."
        ) from exc


def _first_or_none(df: pd.DataFrame, column: str) -> str | None:
    """The column's first value as a string; None when absent or null (not "nan")."""
    if column not in df:
        return None
    v = df[column].iloc[0]
    return None if pd.isna(v) else str(v)


def distinct_values(path: str | Path, column: str) -> set[str]:
    """Distinct non-null values of one column, streamed batch by batch.

    For a long-form table whose full read would be the expensive part
    (``model`` or ``stimulus_id`` of a 10^9-row group), this holds one
    batch at a time.
    """
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    out: set[str] = set()
    for batch in pq.ParquetFile(path).iter_batches(columns=[column], batch_size=1 << 22):
        col = batch.column(0)
        if hasattr(col, "dictionary"):
            # only the entries some row references: a dictionary can hold
            # values no row uses (a categorical's unused categories)
            col = col.dictionary.take(pc.unique(col.indices).drop_null())
        out.update(str(v) for v in pc.unique(col).to_pylist() if v is not None)
    return out


def _schema_names(path: Path) -> set[str]:
    import pyarrow.parquet as pq

    return set(pq.ParquetFile(path).schema_arrow.names)


def _inventory_from_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Model inventory from an already-read frame (no second pass over the file)."""
    g = df.groupby("model", dropna=False, observed=True)
    out = pd.DataFrame(
        {
            "n_features": g["feature"].nunique(),
            "n_rows": g.size(),
            "n_numeric": g["value"].count(),
            "n_string": g["value_str"].count(),
        }
    ).reset_index()
    out["is_string"] = (out.n_numeric == 0) & (out.n_string > 0)
    return out.sort_values("n_features", ascending=False).reset_index(drop=True)


def model_inventory(path: str | Path) -> pd.DataFrame:
    """Models in a table, with feature counts and whether they are string-valued.

    Cheap relative to loading: reads four columns, never pivots them.
    """
    return _inventory_from_frame(
        _read(Path(path), ["model", "feature", "value", "value_str"])
    )


def load_spaces(
    path: str | Path,
    *,
    key: Sequence[str] = DEFAULT_KEY,
    models: Iterable[str] | None = None,
    pool: Literal["mean"] | None = "mean",
    prefix: str | None = None,
    window: float | None = None,
    report: LoadReport | None = None,
    stimulus_ids: Iterable[str] | None = None,
    keep_all_nan: bool = False,
) -> dict[str, SpaceMatrix]:
    """Load each model in a long-form table as a :class:`SpaceMatrix`.

    ``stimulus_ids`` restricts the read to those stimuli (None = all).

    ``keep_all_nan`` returns a numeric model whose rows are all NaN as NaN
    rows instead of skipping it. A whole-table read never meets that case for
    a model with values somewhere; a read restricted to a slice of stimuli can
    (a gated model on a slice where the gate never opens), and the slice must
    hold the same NaN rows the whole table would.

    ``key`` is the row grain: ``("stimulus_id",)`` for an image set,
    ``("stimulus_id", "time")`` for a movie grid. Rows sharing a key are
    pooled (replicate captions, repeated presentations); ``pool=None`` refuses
    them instead, which is the right setting when a duplicate key would mean
    the grain is wrong rather than replicated.

    ``window`` (seconds) bins ``time`` to ``floor(time / window) * window``
    before grouping, so rows landing in the same window pool. On a temporal
    grid it is never optional, for two reasons. It is the timescale axis:
    the same spaces loaded at two widths are two different comparisons, and
    which width a number came from must be visible in the call. And the
    store's grids do not agree on what ``time`` stamps: visual and caption
    groups stamp bin *starts* (0.0, 0.5, ...) while audio groups stamp bin
    *centers* (0.25, 0.75, ...), so aligning unbinned grids intersects to
    zero rows — silently in spirit, loudly in practice. Binning at the native
    width is what puts them on one index.

    ``prefix`` namespaces the returned keys (``"image:clip"``), so spaces from
    several group files can be merged without collision.
    """
    p = Path(path)
    if not p.exists():
        raise InputError(f"No such feature table: '{p}'.")
    if models is not None:
        models = list(models)  # read twice below: a generator would be spent by the first
    if window is not None and not (np.isfinite(window) and window > 0):
        raise SpaceError(f"window={window} must be a finite number of seconds > 0.")
    if window is not None and "time" not in key:
        raise SpaceError(
            f"window={window} needs 'time' in the key to bin, but the key is "
            f"{tuple(key)}. Add 'time', or drop the window."
        )
    rep = report if report is not None else LoadReport()

    available = _schema_names(p)
    missing = [k for k in key if k not in available]
    if missing:
        raise SpaceError(
            f"'{p.name}' has no column(s) {missing}, so it cannot be keyed that "
            f"way. Available key columns: "
            f"{sorted(available & set(('stimulus_id','voice','time','onset','offset','chunk_idx','word_idx')))}."
        )

    cols = (
        list(key)
        + ["model", "feature", "value", "value_str"]
        + [c for c in META_COLUMNS if c in available]
    )
    frame = _read(p, cols, models=models, stimulus_ids=stimulus_ids)
    if window is not None:
        # +1e-9 so a float-noise 0.9999... lands in its true bin, not the one
        # below; exact for the store's power-of-two grid, harmless elsewhere.
        frame["time"] = np.floor(frame["time"].to_numpy() / window + 1e-9) * window
    inv = _inventory_from_frame(frame)
    wanted = set(models) if models is not None else set(inv["model"].dropna())
    spaces: dict[str, SpaceMatrix] = {}

    for row in inv.itertuples():
        if row.model not in wanted or pd.isna(row.model):
            continue
        name = f"{prefix}:{row.model}" if prefix else str(row.model)
        if row.is_string:
            rep.skipped_string.append(name)
            continue
        if row.n_numeric == 0 and not keep_all_nan:
            rep.skipped_empty.append(name)
            continue

        df = frame[frame["model"] == row.model]
        grouped = df.groupby(list(key) + ["feature"], dropna=False, observed=True)["value"]
        wide = grouped.mean().unstack("feature").sort_index()
        n_rep = int(grouped.size().max())
        if n_rep > 1 and pool is None:
            raise SpaceError(
                f"'{name}' has up to {n_rep} rows per key {tuple(key)}. Either "
                "pool them (pool='mean') or key at a finer grain — e.g. add "
                "'chunk_idx' to distinguish replicate captions."
            )
        if n_rep > 1:
            rep.pooled[name] = n_rep

        wide = wide.reindex(sorted(wide.columns), axis=1)
        provenance = [
            c for c in wide.columns
            if str(c).endswith(RESERVED_FEATURE_SUFFIXES)
        ]
        if provenance:
            wide = wide.drop(columns=provenance)
            rep.dropped_provenance[name] = [str(c) for c in provenance]
            if wide.shape[1] == 0:
                rep.skipped_empty.append(name)
                del rep.dropped_provenance[name]
                continue
        labels = [
            str(i) if not isinstance(i, tuple) else "|".join(str(x) for x in i)
            for i in wide.index
        ]
        spaces[name] = SpaceMatrix(
            name=name,
            labels=labels,
            X=wide.to_numpy(dtype=float),
            features=[str(c) for c in wide.columns],
            modality=_first_or_none(df, "modality"),
            extractor=_first_or_none(df, "extractor"),
            n_replicates=n_rep,
        )
        rep.loaded.append(name)

    return spaces


def align_spaces(
    spaces: dict[str, SpaceMatrix]
) -> tuple[dict[str, SpaceMatrix], list[str]]:
    """Restrict every space to the labels all of them share, preserving order.

    Coverage is genuinely uneven — transcript spaces exist only for clips with
    speech — so the intersection is computed rather than assumed, and the
    surviving labels are returned for the caller to record as the *n* the
    measures actually ran on.

    Order comes from the first space, not from sorting the labels: every space
    leaves :func:`load_spaces` sorted by its typed key, and a label like
    ``"clip|100.5"`` string-sorts before ``"clip|12.5"``. Grouped folds do not
    care, but a block-permutation null shuffles *contiguous* rows and is only
    a temporal null if contiguous means adjacent in time.
    """
    if not spaces:
        return {}, []
    common = set.intersection(*(set(s.labels) for s in spaces.values()))
    if not common:
        raise SpaceError(
            "Spaces share no labels. Check they were keyed at the same grain "
            "and come from the same stimulus set."
        )
    labels = [lab for lab in next(iter(spaces.values())).labels if lab in common]
    out = {}
    for name, s in spaces.items():
        idx = {lab: i for i, lab in enumerate(s.labels)}
        take = [idx[lab] for lab in labels]
        out[name] = SpaceMatrix(
            name=s.name,
            labels=labels,
            X=s.X[take],
            features=s.features,
            modality=s.modality,
            extractor=s.extractor,
            n_replicates=s.n_replicates,
        )
    return out, labels


def dedupe_spaces(
    spaces: dict[str, SpaceMatrix], *, report: LoadReport | None = None
) -> dict[str, SpaceMatrix]:
    """Drop spaces whose matrices are identical to one already kept.

    Same model, two group files, byte-identical values: without this the
    comparison matrix gains a cell where a space perfectly predicts itself
    under a different name.
    """
    rep = report if report is not None else LoadReport()

    def same(a: SpaceMatrix, b: SpaceMatrix) -> bool:
        if a.X.shape != b.X.shape or a.features != b.features:
            return False
        if a.labels == b.labels:
            return np.array_equal(a.X, b.X, equal_nan=True)
        # Same rows in a different order are still the same space: the two
        # ebind copies proved two files can disagree on row order alone.
        if set(a.labels) != set(b.labels):
            return False
        idx = {lab: i for i, lab in enumerate(b.labels)}
        return np.array_equal(
            a.X, b.X[[idx[lab] for lab in a.labels]], equal_nan=True
        )

    kept: dict[str, SpaceMatrix] = {}
    for name, s in spaces.items():
        dup = next((k for k, other in kept.items() if same(other, s)), None)
        if dup is None:
            kept[name] = s
        else:
            rep.deduped[name] = dup
    return kept
