"""The stage-0 row cache: each (features table, model) pivot stored once, reloaded bit for bit.

psytwill-space 0.3.0 rule 10.2. A block fit spends most of its setup reading
long-form group tables and pivoting each model to a wide matrix
(:func:`psytwill.store.load_spaces`). That pivot depends on four things only:
the table's bytes, the model, the row key and the time window. So it is cached
per (table, model), keyed on

- the table's **content** sha256 (not its path or mtime: a rewritten table
  misses, a moved one hits);
- the model, the key and the window;
- :data:`ROW_CACHE_VERSION`, bumped whenever the loader's semantics change
  (``tests/test_rowcache.py`` pins the loader's source, so an edit that
  forgets the bump fails the suite);
- the numpy / pandas / pyarrow versions, because a groupby mean need not
  match to the last bit across them.

Nothing downstream of the pivot is cached: ``--exclude-ids``,
``--exclude-rows``, member splits, stacking across tables, label selection
and alignment all run fresh on the reloaded matrices. They take seconds, and
keeping them out of the key means a leave-one-member-out, guard, candidate or
leave-one-corpus-out fit, or a changed exclusion list, still hits. A miss
therefore means the input contract changed: a table, a member, the key or the
window.

Each entry is one ``.npz`` (float64 ``X``, UTF-8 row labels, feature names,
and a JSON ``meta`` holding the full key and what the load reported). It is
written to a temporary name and renamed into place, so concurrent writers
(a SLURM array starting on a cold cache) never expose a partial file. The
last rename wins, and every writer's content is the same.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

#: bump when :func:`psytwill.store.load_spaces` (or a helper it calls) can return
#: different matrices, labels or report entries for the same table
ROW_CACHE_VERSION = 1

#: LoadReport fields one ``load_spaces`` call writes; replayed on a hit
_REPORT_LISTS = ("loaded", "skipped_string", "skipped_empty")
_REPORT_DICTS = ("pooled", "dropped_provenance")


def _env_versions() -> dict[str, str]:
    import pandas as pd
    import pyarrow

    return {"numpy": np.__version__, "pandas": pd.__version__, "pyarrow": pyarrow.__version__}


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe(name: str) -> str:
    """A model name as a file-name component (models are identifiers; this only guards '/')."""
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


@dataclass
class RowCache:
    """A directory of cached pivots, with this process's hit / miss tally."""

    root: Path
    hits: int = 0
    misses: int = 0
    rebuilt: int = 0
    """Entries that existed but could not be read (truncated, wrong key) and were rewritten."""
    tables: dict[str, str] = field(default_factory=dict)
    """Table path -> content sha256, for every table this process read through the cache."""
    _sha_memo: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.env = _env_versions()

    # -- keys -----------------------------------------------------------------
    def table_sha(self, path: str | Path) -> str:
        """The table's content sha256, hashed once per process (memo on size + mtime + inode)."""
        st = os.stat(path)
        memo = (str(path), st.st_size, st.st_mtime_ns, st.st_ino)
        if memo not in self._sha_memo:
            self._sha_memo[memo] = sha256_file(path)
        sha = self._sha_memo[memo]
        self.tables[str(path)] = sha
        return sha

    def key(self, table_sha: str, model: str, key: tuple[str, ...], window: float | None) -> dict:
        return {"version": ROW_CACHE_VERSION, "table_sha256": table_sha, "model": model,
                "key": list(key), "window": window, "pool": "mean", "env": self.env}

    def _entry(self, k: dict) -> Path:
        fields = {x: k[x] for x in ("version", "key", "window", "pool", "env")}
        if _safe(k["model"]) != k["model"]:
            # two such names can share a file name ("a/b", "a_b"); the tag keeps them
            # apart. Plain identifiers (every real model) keep the tag they always had.
            fields["model"] = k["model"]
        tag = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:16]
        return self.root / f"v{ROW_CACHE_VERSION}" / k["table_sha256"] / f"{_safe(k['model'])}__{tag}.npz"

    # -- the one call -----------------------------------------------------------
    def load(self, path: str | Path, model: str, *, key: tuple[str, ...], window: float | None,
             report, loader: Callable[..., dict]) -> dict:
        """``loader(path, key=, models=[model], window=, report=)`` through the cache.

        Returns what the loader returns (``{model: SpaceMatrix}``, or ``{}``
        when the model loads as none) and writes the same entries into
        ``report`` either way.
        """
        from psytwill.store import LoadReport

        k = self.key(self.table_sha(path), model, tuple(key), window)
        entry = self._entry(k)
        if entry.exists():
            got = self._read(entry, k)
            if got is not None:
                self.hits += 1
                spaces, rep = got
                _replay(rep, report)
                return spaces
            self.rebuilt += 1
        self.misses += 1
        fresh = LoadReport()
        spaces = loader(path, key=key, models=[model], window=window, report=fresh)
        _replay({f: getattr(fresh, f) for f in _REPORT_LISTS + _REPORT_DICTS}, report)
        if set(spaces) <= {model}:
            self._write(entry, k, spaces.get(model), fresh)
        return spaces

    def load_many(self, path: str | Path, models, *, key: tuple[str, ...], window: float | None,
                  report, loader: Callable[..., dict], batch: int | None = None) -> dict[str, dict]:
        """:meth:`load` for several models of one table, reading the misses together.

        Returns ``{model: what load(path, model, ...) returns}`` and leaves
        ``report``, the tally and the stored entries as calling :meth:`load`
        once per model, in ``models`` order, would. Only the reading differs:
        a cold :meth:`load` reads the whole table once per model, while here
        ``loader(path, key=, models=[...], window=, report=)`` gets up to
        ``batch`` missing models per call (None: all of them in one). One call
        holds those models' long rows in memory together, so ``batch`` bounds
        the peak on a large table.
        """
        from psytwill.store import LoadReport

        models = list(models)
        if len(set(models)) != len(models):
            raise ValueError(f"load_many needs distinct models; got {models}")
        if batch is not None and batch < 1:
            raise ValueError(f"batch={batch} must be a positive number of models")
        sha = self.table_sha(path)
        keys = {m: self.key(sha, m, tuple(key), window) for m in models}
        found: dict[str, tuple] = {}  # model -> (spaces, report fragment, hit, rebuilt)
        todo: list[str] = []
        for m in models:
            entry = self._entry(keys[m])
            if entry.exists():
                got = self._read(entry, keys[m])
                if got is not None:
                    found[m] = (*got, True, False)
                    continue
            todo.append(m)
        rebuilt = {m for m in todo if self._entry(keys[m]).exists()}
        step = batch or max(len(todo), 1)
        for i in range(0, len(todo), step):
            chunk = todo[i:i + step]
            rep = LoadReport()
            got = loader(path, key=key, models=chunk, window=window, report=rep)
            for m in chunk:
                if set(got) <= set(chunk):
                    one = LoadReport()
                    for f in _REPORT_LISTS:
                        getattr(one, f).extend(x for x in getattr(rep, f) if x == m)
                    for f in _REPORT_DICTS:
                        getattr(one, f).update({x: v for x, v in getattr(rep, f).items() if x == m})
                    spaces = {m: got[m]} if m in got else {}
                else:  # results not keyed by model: read this one alone, as load() does
                    one = LoadReport()
                    spaces = loader(path, key=key, models=[m], window=window, report=one)
                if set(spaces) <= {m}:
                    self._write(self._entry(keys[m]), keys[m], spaces.get(m), one)
                frag = {f: getattr(one, f) for f in _REPORT_LISTS + _REPORT_DICTS}
                found[m] = (spaces, frag, False, m in rebuilt)
        out: dict[str, dict] = {}
        for m in models:
            spaces, frag, hit, was_rebuilt = found[m]
            if hit:
                self.hits += 1
            else:
                self.rebuilt += was_rebuilt
                self.misses += 1
            _replay(frag, report)
            out[m] = spaces
        return out

    # -- storage ----------------------------------------------------------------
    def _write(self, entry: Path, k: dict, sm, rep) -> None:
        if sm is not None and any("\n" in s for s in (*sm.labels, *sm.features)):
            return  # labels and features are stored newline-joined; never seen, so not cached rather than escaped
        meta = {"key": k, "report": {f: getattr(rep, f) for f in _REPORT_LISTS + _REPORT_DICTS},
                "space": None if sm is None else {"name": sm.name, "modality": sm.modality,
                                                  "extractor": sm.extractor, "n_replicates": sm.n_replicates}}
        arrays = {"meta": np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)}
        if sm is not None:
            arrays["X"] = sm.X  # layout kept (.npy records C / Fortran order): BLAS paths can depend on it
            arrays["labels"] = np.frombuffer("\n".join(sm.labels).encode(), dtype=np.uint8)
            arrays["features"] = np.frombuffer("\n".join(sm.features).encode(), dtype=np.uint8)
        entry.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{entry.stem}.", suffix=".tmp", dir=entry.parent)
        try:
            with os.fdopen(fd, "wb") as fh:
                np.savez(fh, **arrays)
            os.chmod(tmp, 0o664)
            os.replace(tmp, entry)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    @staticmethod
    def _read(entry: Path, k: dict):
        from psytwill.store import SpaceMatrix

        try:
            with np.load(entry, allow_pickle=False) as z:
                meta = json.loads(z["meta"].tobytes().decode())
                if meta.get("key") != k:
                    raise ValueError("stored key differs from the requested key")
                sp = meta["space"]
                if sp is None:
                    return {}, meta["report"]
                X = z["X"]
                labels = z["labels"].tobytes().decode().split("\n") if X.shape[0] else []
                feats = z["features"].tobytes().decode().split("\n") if X.shape[1] else []
        except Exception as exc:  # a truncated or foreign file: rebuild it, say so
            warnings.warn(f"row cache entry {entry} unreadable ({exc}); rebuilding it", RuntimeWarning,
                          stacklevel=3)
            return None
        sm = SpaceMatrix(name=sp["name"], labels=labels, X=X, features=feats, modality=sp["modality"],
                         extractor=sp["extractor"], n_replicates=sp["n_replicates"])
        return {k["model"]: sm}, meta["report"]

    def models(self, path: str | Path, lister: Callable[[str | Path], set]) -> set[str]:
        """``lister(path)`` (the table's distinct models) through the cache, keyed on the table's sha alone."""
        entry = self.root / f"v{ROW_CACHE_VERSION}" / self.table_sha(path) / "_models.json"
        if entry.exists():
            try:
                return set(json.loads(entry.read_text())["models"])
            except Exception as exc:
                warnings.warn(f"row cache entry {entry} unreadable ({exc}); rebuilding it", RuntimeWarning,
                              stacklevel=2)
        got = set(lister(path))
        entry.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".models.", suffix=".tmp", dir=entry.parent)
        try:
            with os.fdopen(fd, "w") as fh:
                json.dump({"models": sorted(got)}, fh)
            os.chmod(tmp, 0o664)
            os.replace(tmp, entry)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return got

    def record(self) -> dict:
        """What a manifest records: where, which key fields, every table's sha, and the tally."""
        return {"dir": str(self.root), "version": ROW_CACHE_VERSION, "env": self.env,
                "tables": dict(self.tables), "hits": self.hits, "misses": self.misses,
                "rebuilt": self.rebuilt}


def _replay(src: dict, report) -> None:
    for f in _REPORT_LISTS:
        getattr(report, f).extend(src.get(f) or [])
    for f in _REPORT_DICTS:
        getattr(report, f).update(src.get(f) or {})
