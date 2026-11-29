"""The stage-0 row cache (psytwill-space 0.3.0 rule 10.2).

What it must hold: a fit read through the cache, cold or warm, is the
uncached fit bit for bit (weights, curve, manifest apart from `row_cache`).
A changed table, window or environment misses. A changed exclusion, member
set or corpus set hits, because nothing cached depends on them.
"""

import hashlib
import inspect
import json
import warnings

import numpy as np
import pandas as pd
import pytest

import psytwill.rowcache as rc
from psytwill.cli import main
from psytwill.rowcache import ROW_CACHE_VERSION

from .test_space_cli import FIT_ARGS, N_BINS, N_STIM, two_corpora  # noqa: F401  (fixture)

KEY = ["--key", "stimulus_id,time", "--window", "0.5"]


def _fit(tables, out, stem, *extra, cache=None):
    argv = ["space", "fit", "--features", *map(str, tables), *KEY, "--groups-from-label", "--per-corpus",
            "-o", str(out), "--stem", stem, *FIT_ARGS, *extra]
    if cache is not None:
        argv += ["--row-cache", str(cache)]
    assert main(argv) == 0
    return json.loads((out / f"{stem}.json").read_text())


def _same_fit(out, a, b):
    """Two saved fits are the same bit for bit: every weight array, the curve, the manifest."""
    za, zb = np.load(out / f"{a}.npz"), np.load(out / f"{b}.npz")
    assert sorted(za.files) == sorted(zb.files)
    for f in za.files:
        assert za[f].dtype == zb[f].dtype and np.array_equal(za[f], zb[f], equal_nan=True), f
    ca, cb = (out / f"{a}_curve.csv").read_bytes(), (out / f"{b}_curve.csv").read_bytes()
    assert ca == cb
    ma, mb = (json.loads((out / f"{s}.json").read_text()) for s in (a, b))
    for m in (ma, mb):  # what differs between any two runs: when, where, and the cache record
        for f in ("row_cache", "fitted_at", "weights"):
            m.pop(f)
    assert ma == mb


def test_cold_and_warm_cache_reproduce_the_uncached_fit_bit_for_bit(two_corpora, tmp_path, capsys):
    out, cache = tmp_path / "space", tmp_path / "cache"
    plain = _fit(two_corpora, out, "plain")
    assert plain["row_cache"] is None
    cold = _fit(two_corpora, out, "cold", cache=cache)
    warm = _fit(two_corpora, out, "warm", cache=cache)
    assert (cold["row_cache"]["hits"], cold["row_cache"]["misses"]) == (0, 4)  # 2 tables x 2 models
    assert (warm["row_cache"]["hits"], warm["row_cache"]["misses"]) == (4, 0)
    shas = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in two_corpora}
    assert warm["row_cache"]["tables"] == shas and warm["row_cache"]["version"] == ROW_CACHE_VERSION
    assert "row cache" in capsys.readouterr().out
    _same_fit(out, "plain", "cold")
    _same_fit(out, "plain", "warm")
    # one entry per (table, model), plus each table's model list; no temporary file left behind
    files = sorted(p.relative_to(cache).as_posix() for p in cache.rglob("*") if p.is_file())
    assert len(files) == 2 * 3 and not [f for f in files if f.endswith(".tmp")]
    assert {f.split("/")[1] for f in files} == set(shas.values())


def test_exclusions_members_and_corpora_hit(two_corpora, tmp_path):
    out, cache = tmp_path / "space", tmp_path / "cache"
    _fit(two_corpora, out, "warmup", cache=cache)
    # a changed exclusion list: every entry hits, and the fit is the uncached one with that list
    rows = tmp_path / "drop.csv"
    pd.DataFrame({"stimulus_id": ["ext-librispeech-000", "ext-musopen-003"], "time": [0.0, 1.0]}).to_csv(rows,
                                                                                                         index=False)
    ex = _fit(two_corpora, out, "ex_cached", "--exclude-rows", str(rows), cache=cache)
    assert (ex["row_cache"]["hits"], ex["row_cache"]["misses"]) == (4, 0)
    assert ex["n_rows"] == 2 * N_STIM * N_BINS - 2
    _fit(two_corpora, out, "ex_plain", "--exclude-rows", str(rows))
    _same_fit(out, "ex_plain", "ex_cached")
    # leave one corpus out: its entries are simply not read
    loco = _fit(two_corpora[:1], out, "loco", cache=cache)
    assert (loco["row_cache"]["hits"], loco["row_cache"]["misses"]) == (2, 0)
    # leave one member out (--like): the left-out member is read as a target, from the cache
    assert main(["space", "fit", "--like", str(out / "warmup.json"), "--leave-out", "b", "-o", str(out),
                 "--stem", "lomo", "--row-cache", str(cache)]) == 0
    lomo = json.loads((out / "lomo.json").read_text())
    assert (lomo["row_cache"]["hits"], lomo["row_cache"]["misses"]) == (4, 0)


def test_a_changed_table_window_or_environment_misses(two_corpora, tmp_path, monkeypatch):
    out, cache = tmp_path / "space", tmp_path / "cache"
    _fit(two_corpora, out, "before", cache=cache)
    # one value of one table changes: that table's entries miss, the other's hit
    df = pd.read_parquet(two_corpora[1])
    df.loc[0, "value"] += 1.0
    df.to_parquet(two_corpora[1], index=False)
    after = _fit(two_corpora, out, "after", cache=cache)
    assert (after["row_cache"]["hits"], after["row_cache"]["misses"]) == (2, 2)
    _fit(two_corpora, out, "after_plain")
    _same_fit(out, "after_plain", "after")
    # another window is another pivot
    argv = ["space", "fit", "--features", *map(str, two_corpora), "--key", "stimulus_id,time", "--window", "1.0",
            "--groups-from-label", "-o", str(out), "--stem", "w1", *FIT_ARGS, "--row-cache", str(cache)]
    assert main(argv) == 0
    w1 = json.loads((out / "w1.json").read_text())["row_cache"]
    assert (w1["hits"], w1["misses"]) == (0, 4)
    # a groupby mean need not match to the last bit across numpy / pandas / pyarrow
    real = rc._env_versions
    monkeypatch.setattr(rc, "_env_versions", lambda: {**real(), "pandas": "0.0.0"})
    env = _fit(two_corpora, out, "env", cache=cache)
    assert (env["row_cache"]["hits"], env["row_cache"]["misses"]) == (0, 4)


def test_an_unreadable_entry_is_rebuilt_and_said(two_corpora, tmp_path):
    out, cache = tmp_path / "space", tmp_path / "cache"
    _fit(two_corpora, out, "first", cache=cache)
    entry = next(p for p in cache.rglob("a__*.npz"))
    entry.write_bytes(entry.read_bytes()[:100])  # truncated
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        again = _fit(two_corpora, out, "again", cache=cache)
    assert any("unreadable" in str(w.message) for w in caught)
    assert (again["row_cache"]["hits"], again["row_cache"]["misses"], again["row_cache"]["rebuilt"]) == (3, 1, 1)
    _same_fit(out, "first", "again")


def test_a_fortran_ordered_pivot_keeps_its_layout(tmp_path):
    """BLAS paths can depend on memory layout, so an entry reloads in the layout the loader returned."""
    from psytwill.store import LoadReport, SpaceMatrix

    t = tmp_path / "t.parquet"
    pd.DataFrame({"x": [1]}).to_parquet(t)
    X = np.asfortranarray(np.arange(12.0).reshape(4, 3))

    def loader(path, *, key, models, window, report):
        report.loaded.append("m")
        return {"m": SpaceMatrix("m", ["s|0", "s|1", "s|2", "s|3"], X, ["f0", "f1", "f2"])}

    c = rc.RowCache(tmp_path / "c")
    c.load(t, "m", key=("stimulus_id", "time"), window=0.5, report=LoadReport(), loader=loader)
    rep = LoadReport()
    got = rc.RowCache(tmp_path / "c").load(t, "m", key=("stimulus_id", "time"), window=0.5, report=rep,
                                          loader=None)["m"]
    assert got.X.flags.f_contiguous and np.array_equal(got.X, X) and rep.loaded == ["m"]
    assert got.labels == ["s|0", "s|1", "s|2", "s|3"] and got.features == ["f0", "f1", "f2"]


def test_subspaces_refit_reads_through_the_cache(tmp_path):
    from .test_shared_unique import _frames_table

    table = _frames_table(tmp_path / "librispeech_audio_frames_features.parquet", "librispeech", 0)
    out, cache = tmp_path / "space", tmp_path / "cache"
    assert main(["space", "fit", "--features", str(table), *KEY, "--groups-from-label", "--members", "a,b,c",
                 "--block", "T", "--fixed-k", "3", "--no-criterion", "-o", str(out), "--stem", "T",
                 "--row-cache", str(cache)]) == 0
    n = len(list(cache.rglob("*.npz")))
    assert main(["space", "subspaces", "--like", str(out / "T.json"), "--no-gate", "--row-cache", str(cache),
                 "-o", str(tmp_path / "sub")]) == 0
    assert len(list(cache.rglob("*.npz"))) == n == 3  # every refit read was a hit


#: sha256 of the loader's source. An entry stands in for what these functions return,
#: so changing them means bumping ROW_CACHE_VERSION, then this pin.
LOADER_PIN = (1, "983d254b218200e1c4adabaadb304827ff24973d731e0cdd387d47885d94acbb")


def test_loader_edits_bump_the_cache_version():
    from psytwill import store

    src = "".join(inspect.getsource(getattr(store, f)) for f in
                  ("load_spaces", "_read", "_inventory_from_frame", "_schema_names", "_first_or_none"))
    got = (ROW_CACHE_VERSION, hashlib.sha256(src.encode()).hexdigest())
    assert got == LOADER_PIN, (
        f"psytwill.store's loader changed (now {got}). If it can return different matrices, labels or "
        "report entries for the same table, bump rowcache.ROW_CACHE_VERSION; then set LOADER_PIN to the "
        "new pair.")
