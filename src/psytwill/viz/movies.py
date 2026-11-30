"""Per-film viewer payloads from the movies features tables.

Assembles, for each film, everything the timeline viewer renders:

- **scalar feature series** from the long-form features tables
  (``movies_frames``, ``movies_audio_frames``, ``movies_audio_beats``,
  ``movies_transcript_words``, ``movies_transcript_chunks``). Embedding
  dimensions never ship: any feature named ``<stem>_NNN`` (a 3-4 digit
  dimension index) is dropped at load time, per the design rule that raw
  embeddings become derived artifacts, not payload.
- **captions** — the per-frame ``caption`` model's ``value_str``,
  collapsed to change-points.
- **transcript words and chunks** with onsets, and **speaker turns**,
  from the film directory's ``transcribe_transcript_words.csv`` /
  ``transcribe_transcript.csv`` / ``diarize_speakers.csv``. The word
  *text* is an identity column of the extractor CSVs and is not carried
  by the features table, so this is the one place the viewer reads
  beside it.
- **projection-family trajectories** — every model in every
  ``movies_<family>_{frames,audio_frames,transcript_chunks}`` table (e.g.
  the ``psytwill_space`` block scores) becomes a 2D MDS trajectory, found
  by file name alone; family rows are embeddings, so they never become
  lanes. Their time stamps are put on the battery table's convention
  (compose's rule: every battery model's stamp over the shown films
  must agree; the grid is inferred per film and model).
- **media references** — the ``frames/`` screengrab times and the
  ``audio.m4a`` track, both relative paths resolved by the page.

Text series are scoped to the **transcript corpus**. The features table
keys rows by stimulus and coordinates but not by source corpus (the same
``sentiment`` model scores transcripts, captions, and annotations into
identically-shaped rows in different tables), so the table *stem* is the
corpus key here; caption- and annotation-corpus features are a later
phase.

Series values are aligned three ways, recorded in each series dict:
``grid`` (regular ``t0``/``dt``), ``times`` (explicit ``t`` array), or
``word``/``chunk`` (index-aligned to the payload's ``words``/``chunks``
lists).
"""

from __future__ import annotations

import json
import os
import re
import warnings
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd

from psytwill.exceptions import InputError

#: feature named like an embedding dimension (``clip_000``, ``ebind_1023``)
EMBEDDING_DIM_RE = re.compile(r"_\d{3,4}$")

#: feature named like a spatial-grid cell (``saliency_00_23``) — a map to
#: derive from at build time someday, not a timeline series
GRID_CELL_RE = re.compile(r"_\d{2}_\d{2}$")

#: features-table stem -> (payload modality, alignment grain)
TABLES = {
    "movies_frames": ("visual", "time"),
    "movies_audio_frames": ("audio", "time"),
    "movies_audio_beats": ("audio", "time"),
    "movies_transcript_words": ("text", "word"),
    "movies_transcript_chunks": ("text", "chunk"),
}

CAPTION_MODEL = "caption"
GRID_TOLERANCE = 1e-6

#: modality -> (table stem, default embedding model) for the 2D trajectory
#: projections. One model per modality; override via --projections.
PROJECTION_STEMS = {"visual": "movies_frames",
                    "audio": "movies_audio_frames",
                    "text": "movies_transcript_words"}
PROJECTION_DEFAULTS = {"visual": "clip", "audio": "clap", "text": "fasttext"}

#: projection-family stream suffix -> (payload modality, alignment grain).
#: A family table is ``movies_<family>_<stream>_features.parquet`` (what
#: `space release project` and `compose --family` write); every model in it
#: is an embedding and becomes a trajectory, never a lane. Longest suffix
#: first, so ``..._audio_frames`` is not read as family ``..._audio``.
FAMILY_STREAMS = {"transcript_chunks": ("text", "chunk"),
                  "audio_frames": ("audio", "time"),
                  "frames": ("visual", "time")}


def _round5(x: float) -> float:
    """5 significant digits — plenty for a pixel plot, much smaller JSON."""
    return float(f"{x:.5g}")


def scalar_features(path: Path) -> list[str]:
    """Distinct non-embedding feature names in one table (cheap column scan)."""
    import pyarrow.parquet as pq

    names = pq.read_table(path, columns=["feature"])["feature"].unique().to_pylist()
    return [n for n in names
            if not EMBEDDING_DIM_RE.search(n) and not GRID_CELL_RE.search(n)]


def load_scalar_table(path: Path) -> pd.DataFrame:
    """One features table restricted to scalar features and payload columns."""
    keep = scalar_features(path)
    if not keep:
        return pd.DataFrame()
    columns = ["stimulus_id", "time", "onset", "offset", "chunk_idx",
               "word_idx", "model", "feature", "value", "value_str"]
    df = pd.read_parquet(path, columns=columns,
                         filters=[("feature", "in", keep)])
    return df


def load_tables(features_dir: Path) -> dict[str, pd.DataFrame]:
    """All viewer tables under ``features_dir``, keyed by stem.

    A missing table is a warning, not an error — a film set scored by only
    two extractors still gets a viewer over what exists.
    """
    features_dir = Path(features_dir)
    tables: dict[str, pd.DataFrame] = {}
    for stem in TABLES:
        path = features_dir / f"{stem}_features.parquet"
        if not path.exists():
            warnings.warn(f"no {path.name} under {features_dir} — "
                          f"{TABLES[stem][0]} ({TABLES[stem][1]}) series skipped")
            continue
        tables[stem] = load_scalar_table(path)
    if not tables:
        raise InputError(
            f"no movies_*_features.parquet under {features_dir} — pass the "
            "directory holding the `psytwill features` movie tables")
    return tables


def film_slugs(tables: dict[str, pd.DataFrame]) -> list[str]:
    slugs: set[str] = set()
    for df in tables.values():
        if not df.empty:
            slugs.update(df["stimulus_id"].unique())
    return sorted(slugs)


def _series_from_times(sub: pd.DataFrame, modality: str,
                       dropped: dict[str, int] | None = None) -> list[dict]:
    """Time-aligned series dicts for one film from one table.

    Rows with a missing value are absent; rows with a non-finite value or
    time (``±inf`` loudness of digital silence, a ``NaN`` time) cannot be
    placed or drawn, are left out too, and are counted in ``dropped``.
    """
    out = []
    for (model, feature), grp in sub.groupby(["model", "feature"], sort=True):
        grp = grp.dropna(subset=["value"])
        t = grp["time"].to_numpy(dtype=float)
        vals = grp["value"].to_numpy(dtype=float)
        ok = np.isfinite(t) & np.isfinite(vals)
        if dropped is not None:
            dropped["values"] += int((~ok).sum())
        order = np.argsort(t[ok], kind="stable")
        t, vals = t[ok][order], vals[ok][order]
        if not t.size:
            continue
        v = [_round5(x) for x in vals]
        entry = {"m": modality, "model": model, "f": feature}
        dt = np.diff(t)
        if len(t) > 2 and dt.size and np.ptp(dt) < GRID_TOLERANCE:
            entry.update(align="grid", t0=_round5(t[0]), dt=_round5(dt[0]), v=v)
        else:
            entry.update(align="times", t=[_round5(x) for x in t], v=v)
        out.append(entry)
    return out


def _series_from_index(sub: pd.DataFrame, modality: str, grain: str,
                       index: dict[tuple[int, int], int] | dict[int, int],
                       n: int,
                       chunk_base: dict[int, int] | None = None,
                       dropped: dict[str, int] | None = None) -> list[dict]:
    """Index-aligned series (values in words/chunks order, null where absent).

    Word-grain rows carry word2psy's *global* running ``word_idx`` over its
    own tokenization, while the transcript CSV's ``word_idx`` restarts per
    chunk over whisper's — and the token counts can differ (contractions
    split differently). Alignment is therefore by within-chunk *position*
    (``word_idx - chunk_base[chunk]``), exact wherever the two tokenizers
    agree on a chunk's word count and off by at most the count difference
    where they don't. Exact word alignment needs the word string in the
    features table — a Contract B ingest gap, not something to paper over
    here.
    """
    out = []
    for (model, feature), grp in sub.groupby(["model", "feature"], sort=True):
        grp = grp.dropna(subset=["value"])
        if grp.empty:
            continue
        v: list[float | None] = [None] * n
        if grain == "word":
            base = chunk_base or {}
            keys = ((c, w - base.get(c, 0)) for c, w in
                    zip(grp["chunk_idx"].astype(int), grp["word_idx"].astype(int)))
        else:
            keys = grp["chunk_idx"].astype(int)
        for key, value in zip(keys, grp["value"].to_numpy(dtype=float)):
            if not np.isfinite(value):   # cannot be drawn; counted, left null
                if dropped is not None:
                    dropped["values"] += 1
                continue
            pos = index.get(key)
            if pos is not None:
                v[pos] = _round5(value)
        if any(x is not None for x in v):
            out.append({"m": modality, "model": model, "f": feature,
                        "align": grain, "v": v})
    return out


def _captions(sub: pd.DataFrame, dropped: dict[str, int] | None = None) -> list[list]:
    """[[time, text], ...] change-points from the per-frame caption model."""
    cap = sub[(sub["model"] == CAPTION_MODEL) & sub["value_str"].notna()]
    timed = np.isfinite(cap["time"].to_numpy(dtype=float))
    if dropped is not None:
        dropped["values"] += int((~timed).sum())
    cap = cap[timed].sort_values("time")
    out: list[list] = []
    for t, text in zip(cap["time"], cap["value_str"]):
        if not out or out[-1][1] != text:
            out.append([_round5(float(t)), str(text)])
    return out


def _mds_2d(matrix: np.ndarray) -> np.ndarray:
    """viz2psy-parity projection: StandardScaler -> metric MDS, seed 42."""
    from sklearn.manifold import MDS
    from sklearn.preprocessing import StandardScaler

    scaled = StandardScaler().fit_transform(matrix)
    return MDS(n_components=2, random_state=42, n_init=1, metric_mds=True,
               init="random", normalized_stress="auto").fit_transform(scaled)


#: thread-count variables a pool worker pins to 1 (BLAS and OpenMP)
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
_worker_limits = None


def _single_thread_worker() -> None:
    """Pool-worker initializer: one BLAS/OpenMP thread, so each seeded
    SMACOF runs as it does in a single-threaded serial build. The variables
    cover libraries loaded later (scipy, sklearn's OpenMP); threadpoolctl
    (a scikit-learn dependency) limits the ones already loaded with numpy."""
    global _worker_limits
    for var in _THREAD_VARS:
        os.environ[var] = "1"
    from threadpoolctl import threadpool_limits

    _worker_limits = threadpool_limits(1)


def _mds_2d_job(matrix: np.ndarray) -> tuple[np.ndarray, list]:
    """:func:`_mds_2d` in a pool worker, with its warnings sent back so the
    parent raises them as a serial build would."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        xy = _mds_2d(matrix)
    return xy, [(str(w.message), w.category) for w in caught]


def _check_jobs(n_jobs) -> int:
    if (isinstance(n_jobs, bool) or not isinstance(n_jobs, (int, np.integer))
            or n_jobs < 1):
        raise InputError(f"n_jobs must be a whole number of at least 1, got {n_jobs!r}")
    return int(n_jobs)


class _MDSRunner:
    """Runs :func:`_mds_2d` calls and hands each result to its callback in
    submission order. ``n_jobs == 1`` calls it in line, as the serial build
    always has. ``n_jobs > 1`` runs the calls in a spawned process pool of
    single-threaded workers (:func:`_single_thread_worker`), at most
    ``2 * n_jobs`` in flight, so only that many matrices wait at a time.

    Each call is seeded, so the arrays match a serial build run with
    single-threaded BLAS bit for bit; a serial build on multithreaded BLAS
    may differ from them in the last bits."""

    def __init__(self, n_jobs: int = 1):
        self.n_jobs = _check_jobs(n_jobs)
        self._pool = None
        self._pending: deque = deque()

    def __enter__(self) -> Self:
        if self.n_jobs > 1:
            from concurrent.futures import ProcessPoolExecutor
            from multiprocessing import get_context

            self._pool = ProcessPoolExecutor(self.n_jobs, mp_context=get_context("spawn"),
                                             initializer=_single_thread_worker)
        return self

    def submit(self, matrix: np.ndarray, done: Callable[[np.ndarray], None]) -> None:
        if self._pool is None:
            done(_mds_2d(matrix))
            return
        self._pending.append((self._pool.submit(_mds_2d_job, matrix), done))
        while len(self._pending) > 2 * self.n_jobs:
            self._finish_one()

    def _finish_one(self) -> None:
        future, done = self._pending.popleft()
        xy, caught = future.result()
        for message, category in caught:
            warnings.warn(message, category)
        done(xy)

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            while exc_type is None and self._pending:
                self._finish_one()
        finally:
            if self._pool is not None:
                self._pool.shutdown(wait=True, cancel_futures=True)
                self._pool = None


def _keep(entries: list, finish: Callable, label: str,
          family: str | None = None) -> Callable[[np.ndarray], None]:
    """Callback for :meth:`_MDSRunner.submit`: build the entry from the 2D
    points, tag its family, append it and report it."""
    def done(xy: np.ndarray) -> None:
        entry = finish(xy)
        if entry is None:
            return
        if family is not None:
            entry["family"] = family
        entries.append(entry)
        print(f"{label} ({len(entry['xy'])} points)")
    return done


def compute_projections(features_dir: Path, spec: dict[str, str],
                        slug_media: dict[str, dict],
                        n_jobs: int = 1) -> dict[str, list[dict]]:
    """Per-film 2D MDS trajectories of one embedding model per modality.

    Raw embedding dimensions never reach the page (the payload rule); this
    is where they become the derived artifact that does — per-film 2D
    coordinates, time-aligned like any other series. Returns
    ``{slug: [proj entries]}``. A modality whose table or model is absent
    is skipped with a warning, not an error.

    ``n_jobs > 1`` runs the per-film MDS calls in that many worker
    processes (:class:`_MDSRunner`); the entries come back in the same
    order, with the same points as a single-threaded serial run.
    """
    import pyarrow.parquet as pq

    features_dir = Path(features_dir)
    out: dict[str, list[dict]] = {slug: [] for slug in slug_media}
    with _MDSRunner(n_jobs) as mds:
        for modality, model in spec.items():
            stem = PROJECTION_STEMS[modality]
            path = features_dir / f"{stem}_features.parquet"
            if not path.exists():
                warnings.warn(f"no {path.name} — {modality} projection skipped")
                continue
            names = pq.read_table(path, columns=["feature"])["feature"].unique().to_pylist()
            dims = sorted(n for n in names
                          if re.fullmatch(re.escape(model) + r"_\d{3,4}", n))
            if not dims:
                warnings.warn(f"{path.name} has no {model}_NNN embedding columns "
                              f"— {modality} projection skipped")
                continue
            word_grain = stem == "movies_transcript_words"
            cols = ["stimulus_id", "time", "chunk_idx", "word_idx", "feature", "value"]
            df = pd.read_parquet(path, columns=cols, filters=[("feature", "in", dims),
                                                              ("model", "==", model)])
            if df.empty:
                warnings.warn(f"{path.name} has no rows of model {model} carrying "
                              f"{model}_NNN columns — {modality} projection skipped")
                continue
            if word_grain:
                # the chunk/word rebase comes from the lanes' rows, so tokens
                # this model drops (OOV) cannot move it
                keys = _film_keys(path, slug_media, ["chunk_idx", "word_idx"])
            # one grouping pass, not a full-table comparison per film
            rows = _film_rows(df)
            for slug, media in slug_media.items():
                if slug not in rows:
                    continue
                sub = df.iloc[rows[slug]]
                if word_grain:
                    job = _words_job(sub, modality, model, media, keys.get(slug))
                else:
                    job = _times_job(sub, modality, model)
                if job is not None:
                    matrix, finish = job
                    mds.submit(matrix, _keep(out[slug], finish,
                                             f"{slug}: {modality}/{model} trajectory"))
            del df
    return out


def _film_rows(df: pd.DataFrame) -> dict[str, slice | np.ndarray]:
    """Row positions per ``stimulus_id``, in table order, for ``df.iloc`` —
    the rows of ``df[df["stimulus_id"] == slug]`` from one grouping pass,
    not a full-table comparison per film. A film whose rows are contiguous
    gets a slice (no take, whose cost on a chunked string column grows with
    the table, not the film). Films with no row (and missing ids) are
    absent."""
    out: dict[str, slice | np.ndarray] = {}
    for slug, pos in df.groupby("stimulus_id", sort=False, observed=True).indices.items():
        out[slug] = slice(pos[0], pos[-1] + 1) if pos[-1] - pos[0] + 1 == len(pos) else pos
    return out


def _film_keys(path: Path, slugs, columns: list[str]) -> dict[str, pd.DataFrame]:
    """Distinct ``columns`` per film over one table's scalar-feature rows —
    the rows the lanes are built from (:func:`load_scalar_table`), so a
    trajectory's chunk/word rebase and the lanes' share one reference."""
    keep = scalar_features(path)
    if not keep:
        return {}
    df = pd.read_parquet(path, columns=["stimulus_id", *columns],
                         filters=[("stimulus_id", "in", list(slugs)),
                                  ("feature", "in", keep)])
    df = df.dropna().drop_duplicates()
    return {slug: grp for slug, grp in df.groupby("stimulus_id", sort=False)}


def discover_families(features_dir: Path) -> list[tuple[str, str, Path]]:
    """``(family, stream, path)`` for every projection-family table under
    ``features_dir``; the battery stems in :data:`TABLES` are never one."""
    out = []
    for path in sorted(Path(features_dir).glob("movies_*_features.parquet")):
        stem = path.name.removesuffix("_features.parquet")
        if stem in TABLES:
            continue
        rest = stem.removeprefix("movies_")
        for stream in FAMILY_STREAMS:
            if rest.endswith("_" + stream) and len(rest) > len(stream) + 1:
                out.append((rest[: -len(stream) - 1], stream, path))
                break
    return out


def _battery_times(features_dir: Path, stream: str, slugs) -> pd.DataFrame | None:
    """Distinct ``(model, time)`` rows of the battery table for ``stream``
    over the shown films (``slugs``) — the stamp reference for a family
    table's time stream; None when there is no battery table.

    Streamed: a battery table has a row per (film, model, feature, time),
    every feature of a model on one grid, so a whole-table read costs GBs
    for a few thousand distinct stamps. Batches of the three needed columns
    are filtered to the shown films and reduced to per-(film, model) unique
    times as they arrive; the peak is about one row group of three columns,
    and the result is the same as reading every row and dropping
    duplicates."""
    import pyarrow.parquet as pq

    ref_path = Path(features_dir) / f"movies_{stream}_features.parquet"
    if not ref_path.exists():
        return None
    shown = list(slugs)
    seen: dict[tuple[str, str], set[float]] = {}
    for batch in pq.ParquetFile(ref_path).iter_batches(
            columns=["stimulus_id", "model", "time"]):
        df = batch.to_pandas()
        df = df[df["stimulus_id"].isin(shown)].dropna(subset=["model", "time"])
        for (film, model), t in df.groupby(["stimulus_id", "model"],
                                           sort=False, observed=True)["time"]:
            seen.setdefault((str(film), str(model)), set()).update(
                t.to_numpy(dtype=float).tolist())
    models = [m for (_, m), ts in seen.items() for _ in ts]
    times = [t for ts in seen.values() for t in ts]
    return (pd.DataFrame({"model": models, "time": np.asarray(times, dtype=float)})
            .drop_duplicates().reset_index(drop=True))


def _battery_stamp(ref: pd.DataFrame | None, stream: str,
                   window: float) -> str | None:
    """The battery table's stamp on a ``window`` grid, by compose's rule
    (:func:`psytwill.compose._stream_stamps`): each model's own stamp over
    the shown films, and every model must agree — a disagreement is an
    :class:`InputError`, never settled by whichever model was read first.
    None when no battery model has a time."""
    from psytwill.compose import grid_stamp

    if ref is None:
        return None
    found: dict[str, str] = {}
    for model, grp in ref.groupby("model", sort=True):
        st = grid_stamp(grp["time"].to_numpy(dtype=float), window)
        if st is not None:
            found[str(model)] = st
    kinds = set(found.values())
    if len(kinds) > 1:
        raise InputError(
            f"movies_{stream}: battery models disagree on stamping on a "
            f"{window:g}s grid ({found}); a family trajectory cannot be put "
            "on one convention — re-aggregate the battery table on one grid.")
    return kinds.pop() if kinds else None


def _stamp_shift(times: np.ndarray, ref_stamp) -> float:
    """Seconds to add to one (film, model) of a family table's ``time`` so
    it uses the battery table's stamp for the same stream (bin start vs bin
    center).

    The stores disagree (visual groups stamp starts, audio groups centers)
    and a projection family stamps starts everywhere, so a family audio
    point would sit a quarter second before the battery lane it belongs
    beside. The window is inferred from these times alone (their smallest
    step), so another film or model on another grid cannot set it;
    ``ref_stamp(window)`` gives the battery's stamp on that grid
    (:func:`_battery_stamp`). Without a reference, no shift.
    """
    from psytwill.compose import grid_stamp

    t = np.unique(np.asarray(times, dtype=float))
    t = t[np.isfinite(t)]
    if t.size < 2:
        return 0.0
    window = float(np.min(np.diff(t)))
    stamp = grid_stamp(t, window)
    ref = ref_stamp(window)
    if ref is None or stamp is None or ref == stamp:
        return 0.0
    return window / 2 if ref == "center" else -window / 2


def compute_family_projections(features_dir: Path,
                               slug_media: dict[str, dict],
                               n_jobs: int = 1) -> dict[str, list[dict]]:
    """Per-film 2D MDS trajectories of every model in every projection
    family table (e.g. ``psytwill_space``: ``pspace_v``, ``pspace_a``, ...).

    Rows are the payload — no family is named here. Time-grid streams are
    put on the battery's stamp, per (film, model) (:func:`_stamp_shift`;
    battery models that disagree raise :class:`InputError`); chunk-grain
    rows are placed at their transcript chunk's midpoint (same global-index
    rebase as the battery's chunk lanes), so every family trajectory is
    ``align="times"``. ``n_jobs`` is as for :func:`compute_projections`.
    """
    features_dir = Path(features_dir)
    out: dict[str, list[dict]] = {slug: [] for slug in slug_media}
    mds = _MDSRunner(n_jobs)
    battery: dict[str, pd.DataFrame | None] = {}
    stamps: dict[tuple[str, float], str | None] = {}

    def battery_stamp(stream: str, window: float) -> str | None:
        # one battery read per stream, one stamp per (stream, grid)
        if stream not in battery:
            battery[stream] = _battery_times(features_dir, stream, slug_media)
        key = (stream, round(window, 9))
        if key not in stamps:
            stamps[key] = _battery_stamp(battery[stream], stream, window)
        return stamps[key]

    with mds:
        for family, stream, path in discover_families(features_dir):
            modality, grain = FAMILY_STREAMS[stream]
            cols = ["stimulus_id", "time", "chunk_idx", "model", "feature", "value"]
            df = pd.read_parquet(path, columns=cols,
                                 filters=[("stimulus_id", "in", list(slug_media))])
            if df.empty:
                continue
            if grain == "chunk":
                # the film's first chunk comes from the battery table's rows (the
                # lanes' reference), else from every model of the family — never
                # one model's rows, which may lack it
                battery_path = features_dir / f"movies_{stream}_features.parquet"
                ref = (_film_keys(battery_path, slug_media, ["chunk_idx"])
                       if battery_path.exists() else {})
                chunk0 = {slug: int((ref[slug] if slug in ref else grp)["chunk_idx"].min())
                          for slug, grp in df.groupby("stimulus_id", sort=False)}
            for model, mdf in df.groupby("model", sort=True):
                for slug, sub in mdf.groupby("stimulus_id", sort=True):
                    if grain == "time":
                        shift = _stamp_shift(
                            sub["time"], lambda w, s=stream: battery_stamp(s, w))
                        if shift:
                            sub = sub.assign(time=sub["time"] + shift)
                        job = _times_job(sub, modality, model)
                    else:
                        job = _chunks_job(sub, modality, model, slug_media[slug],
                                          chunk0.get(slug))
                    if job is None:
                        continue
                    matrix, finish = job
                    mds.submit(matrix, _keep(out[slug], finish,
                                             f"{slug}: {family} {modality}/{model} trajectory",
                                             family))
            del df
    return out


def _finite_points(wide: pd.DataFrame, modality: str, model: str,
                   timed: bool = False) -> pd.DataFrame:
    """Trajectory points whose every dimension (and, if ``timed``, whose
    time) is finite; ``±inf`` cannot be scaled or shipped, so the rest are
    left out, with a warning naming the count."""
    ok = np.isfinite(wide.to_numpy(dtype=float)).all(axis=1)
    if timed:
        ok &= np.isfinite(wide.index.to_numpy(dtype=float))
    if not ok.all():
        warnings.warn(f"{modality}/{model}: {int((~ok).sum())} point(s) with a "
                      "non-finite value or time left out of the trajectory")
    return wide[ok]


def _run_job(job: tuple | None) -> dict | None:
    """Run one projection job (``(matrix, finish)`` or ``None``) in line."""
    if job is None:
        return None
    matrix, finish = job
    return finish(_mds_2d(matrix))


def _project_chunks(sub: pd.DataFrame, modality: str, model: str,
                    media: dict, chunk0: int | None = None) -> dict | None:
    """Chunk-grain trajectory placed at each transcript chunk's midpoint.
    ``chunk0`` is the film's first global chunk index (the rebase); without
    it, this model's own first row is."""
    return _run_job(_chunks_job(sub, modality, model, media, chunk0))


def _chunks_job(sub: pd.DataFrame, modality: str, model: str,
                media: dict, chunk0: int | None = None) -> tuple | None:
    """:func:`_project_chunks` as ``(matrix to project, finish(xy) -> entry)``,
    or ``None`` when there are too few points."""
    if chunk0 is None:
        chunk0 = int(sub["chunk_idx"].min())
    sub = sub.assign(chunk_idx=sub["chunk_idx"].astype(int) - chunk0)
    wide = _finite_points(sub.pivot_table(index="chunk_idx", columns="feature",
                                          values="value", sort=True).dropna(),
                          modality, model)
    mid = {c[2]: (c[0] + c[1]) / 2 for c in media["chunks"]}
    wide = wide[[c in mid for c in wide.index]]
    if len(wide) < 3:
        return None

    def finish(xy: np.ndarray) -> dict:
        return {"m": modality, "model": model, "align": "times",
                "t": [_round5(mid[c]) for c in wide.index],
                "xy": [[_round5(x), _round5(y)] for x, y in xy]}
    return wide.to_numpy(dtype=float), finish


def _project_times(sub: pd.DataFrame, modality: str, model: str) -> dict | None:
    return _run_job(_times_job(sub, modality, model))


def _times_job(sub: pd.DataFrame, modality: str, model: str) -> tuple | None:
    """:func:`_project_times` as ``(matrix, finish)``; see :func:`_chunks_job`."""
    wide = _finite_points(sub.pivot_table(index="time", columns="feature",
                                          values="value", sort=True).dropna(),
                          modality, model, timed=True)
    if len(wide) < 3:
        return None

    def finish(xy: np.ndarray) -> dict:
        return {"m": modality, "model": model, "align": "times",
                "t": [_round5(float(t)) for t in wide.index],
                "xy": [[_round5(x), _round5(y)] for x, y in xy]}
    return wide.to_numpy(dtype=float), finish


def _project_words(sub: pd.DataFrame, modality: str, model: str,
                   media: dict, keys: pd.DataFrame | None = None) -> dict | None:
    """Word-grain trajectory, aligned to the payload's words like any
    word series (same corpus-global chunk/word rebase). ``keys`` holds the
    film's ``chunk_idx``/``word_idx`` over the lanes' rows of the table —
    the rebase reference; without it, this model's own rows are."""
    return _run_job(_words_job(sub, modality, model, media, keys))


def _words_job(sub: pd.DataFrame, modality: str, model: str,
               media: dict, keys: pd.DataFrame | None = None) -> tuple | None:
    """:func:`_project_words` as ``(matrix, finish)``; see :func:`_chunks_job`."""
    ref = sub if keys is None or keys.empty else keys
    chunk0 = int(ref["chunk_idx"].min())
    ref = ref.assign(chunk_idx=ref["chunk_idx"].astype(int) - chunk0)
    sub = sub.assign(chunk_idx=sub["chunk_idx"].astype(int) - chunk0)
    chunk_base = ref.groupby("chunk_idx")["word_idx"].min().astype(int).to_dict()
    wide = _finite_points(sub.pivot_table(index=["chunk_idx", "word_idx"],
                                          columns="feature", values="value",
                                          sort=True).dropna(),
                          modality, model)
    if len(wide) < 3:
        return None

    def finish(xy: np.ndarray) -> dict | None:
        index = {(w[2], w[3]): i for i, w in enumerate(media["words"])}
        aligned: list[list[float] | None] = [None] * len(media["words"])
        for (chunk, word), (x, y) in zip(wide.index, xy):
            pos = index.get((chunk, word - chunk_base.get(chunk, 0)))
            if pos is not None:
                aligned[pos] = [_round5(float(x)), _round5(float(y))]
        if not any(p is not None for p in aligned):
            return None
        return {"m": modality, "model": model, "align": "word", "xy": aligned}
    return wide.to_numpy(dtype=float), finish


def parse_projection_spec(arg: str | None) -> dict[str, str]:
    """--projections 'visual=clip,audio=clap' / 'none' -> {modality: model}."""
    if arg is None:
        return dict(PROJECTION_DEFAULTS)
    if arg.strip().lower() == "none":
        return {}
    spec: dict[str, str] = {}
    for part in arg.split(","):
        if "=" not in part:
            raise InputError(f"--projections part {part!r} is not "
                             "modality=model (or the word 'none')")
        modality, model = (s.strip() for s in part.split("=", 1))
        if modality not in PROJECTION_STEMS:
            raise InputError(f"--projections modality {modality!r} not one of "
                             f"{sorted(PROJECTION_STEMS)}")
        spec[modality] = model
    return spec


def _read_csv(path: Path, required: list[str]) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise InputError(f"{path} lacks column(s) {missing} — not a "
                         "transcript CSV this viewer understands")
    return df


def _timed(df: pd.DataFrame | None, dropped: list[int]) -> pd.DataFrame | None:
    """Rows with finite onset and offset; the rest cannot sit on the
    timeline (and the payload is strict JSON), so they are counted out."""
    if df is None:
        return None
    ok = (np.isfinite(df["onset"].to_numpy(dtype=float))
          & np.isfinite(df["offset"].to_numpy(dtype=float)))
    dropped[0] += int((~ok).sum())
    return df[ok]


def film_media(film_dir: Path) -> dict:
    """Frames, audio, transcript words/chunks and speaker turns for one film.

    Everything is optional-graceful: a film without audio (or speech) still
    renders its visual lanes. Media paths are returned relative to the
    *films directory* — the page knows where it sits relative to that.
    """
    slug = film_dir.name
    media: dict = {"frames": [], "frames_dir": None, "audio": None}
    frames_dir = film_dir / "frames"
    if frames_dir.is_dir():
        times = []
        for f in frames_dir.glob("frame_*.jpg"):
            try:
                times.append(float(f.stem.split("_", 1)[1]))
            except ValueError:
                continue
        if times:
            # exact stamps: the page rebuilds each file name from them
            # (frame_<t.toFixed(3)>.jpg), so no significant-digit rounding
            media["frames"] = sorted(times)
            media["frames_dir"] = f"{slug}/frames"
    if (film_dir / "audio.m4a").exists():
        media["audio"] = f"{slug}/audio.m4a"

    untimed = [0]
    words_df = _timed(_read_csv(film_dir / "transcribe_transcript_words.csv",
                                ["word", "onset", "offset", "chunk_idx", "word_idx"]),
                      untimed)
    words: list[list] = []
    if words_df is not None:
        for r in words_df.itertuples():
            words.append([_round5(float(r.onset)), _round5(float(r.offset)),
                          int(r.chunk_idx), int(r.word_idx), str(r.word)])
    media["words"] = words

    chunks_df = _timed(_read_csv(film_dir / "transcribe_transcript.csv",
                                 ["onset", "offset", "chunk_idx", "transcribe_text"]),
                       untimed)
    chunks: list[list] = []
    if chunks_df is not None:
        for r in chunks_df.itertuples():
            chunks.append([_round5(float(r.onset)), _round5(float(r.offset)),
                           int(r.chunk_idx), str(r.transcribe_text)])
    media["chunks"] = chunks

    spk_df = _timed(_read_csv(film_dir / "diarize_speakers.csv",
                              ["speaker", "onset", "offset"]), untimed)
    speakers: list[list] = []
    if spk_df is not None:
        for r in spk_df.itertuples():
            speakers.append([_round5(float(r.onset)), _round5(float(r.offset)),
                             str(r.speaker)])
    media["speakers"] = speakers
    if untimed[0]:
        warnings.warn(f"{slug}: {untimed[0]} transcript/speaker row(s) with a "
                      "non-finite onset or offset left out of the viewer")
    return media


def film_payload(slug: str, tables: dict[str, pd.DataFrame],
                 films_dir: Path, registry_row: dict | None = None,
                 media: dict | None = None,
                 projections: list[dict] | None = None) -> dict:
    """The complete viewer payload for one film."""
    film_dir = Path(films_dir) / slug
    if not film_dir.is_dir():
        raise InputError(f"{film_dir} does not exist — features tables name "
                         f"stimulus_id {slug!r} but the films directory has "
                         "no matching folder")
    if media is None:
        media = film_media(film_dir)

    word_index = {(w[2], w[3]): i for i, w in enumerate(media["words"])}
    chunk_index = {c[2]: i for i, c in enumerate(media["chunks"])}

    series: list[dict] = []
    captions: list[list] = []
    dropped = {"values": 0}
    for stem, (modality, grain) in TABLES.items():
        df = tables.get(stem)
        if df is None or df.empty:
            continue
        sub = df[df["stimulus_id"] == slug]
        if sub.empty:
            continue
        if stem == "movies_frames":
            captions = _captions(sub, dropped)
            sub = sub[sub["model"] != CAPTION_MODEL]
        if grain == "time":
            series.extend(_series_from_times(sub, modality, dropped))
            continue
        # word2psy numbers chunks GLOBALLY over the whole concatenated
        # transcript corpus (film N's first chunk is not 0), while the
        # per-film transcript CSV restarts at 0 — rebase to the film
        sub = sub.assign(chunk_idx=sub["chunk_idx"].astype(int)
                         - int(sub["chunk_idx"].min()))
        if grain == "word":
            # likewise word_idx is a global running index over word2psy's
            # own tokenization -> within-chunk position; the base is
            # computed over ALL models so OOV-dropped rows can't shift it
            chunk_base = (sub.groupby("chunk_idx")["word_idx"]
                          .min().astype(int).to_dict())
            series.extend(_series_from_index(sub, modality, "word",
                                             word_index, len(media["words"]),
                                             chunk_base, dropped))
        else:
            series.extend(_series_from_index(sub, modality, "chunk",
                                             chunk_index, len(media["chunks"]),
                                             dropped=dropped))
    if dropped["values"]:
        warnings.warn(f"{slug}: {dropped['values']} feature row(s) with a "
                      "non-finite value or time left out of the viewer")

    # the latest time anything in the payload reaches (the view and seek
    # range); no list is assumed sorted
    ends = [0.0]
    for entry in series:
        if entry["align"] == "grid":
            ends.append(entry["t0"] + entry["dt"] * (len(entry["v"]) - 1))
        elif entry["align"] == "times":
            ends.append(max(entry["t"]))
    for entry in projections or []:
        if entry.get("align") == "times" and entry.get("t"):
            ends.append(max(entry["t"]))
    ends += media["frames"]
    ends += [c[0] for c in captions]
    ends += [row[1] for key in ("words", "chunks", "speakers") for row in media[key]]
    duration = max(ends)

    payload = {
        "slug": slug,
        "title": slug,
        "style": None,
        "duration": _round5(duration),
        "media": media,
        "captions": captions,
        "series": series,
        "proj": projections or [],
    }
    if registry_row:
        payload["title"] = registry_row.get("movie_name") or slug
        payload["style"] = registry_row.get("style")
        reg_dur = registry_row.get("duration_s")
        if reg_dur and float(reg_dur) > duration:
            payload["duration"] = _round5(float(reg_dur))
    return payload


def load_registry(registry: Path) -> dict[str, dict]:
    """movies.tsv rows keyed by stimulus_id. Accepts the file or its dir."""
    registry = Path(registry)
    path = registry / "movies.tsv" if registry.is_dir() else registry
    if not path.exists():
        raise InputError(f"{path} does not exist — pass the "
                         "stimuli/stimulus_registry/ directory or movies.tsv")
    df = pd.read_csv(path, sep="\t")
    if "stimulus_id" not in df.columns:
        raise InputError(f"{path} has no stimulus_id column — not a "
                         "stimulus-registry table")
    # empty cells are None, not NaN: the payload is strict JSON
    # (records, not iterrows: a per-row Series re-infers its dtype and can
    # turn None back into NaN when the row's other cells are all text)
    df = df.astype(object).where(df.notna(), None)
    return {r["stimulus_id"]: r for r in df.to_dict("records")}


def payload_js(payload: dict) -> str:
    """The lazy-loaded per-film script the page injects on selection."""
    body = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    return ("window.PSYTWILL_VIZ = window.PSYTWILL_VIZ || {films:{}};\n"
            f"window.PSYTWILL_VIZ.films[{json.dumps(payload['slug'])}] = {body};\n")
