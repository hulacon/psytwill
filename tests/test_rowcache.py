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


def _space(name, labels, features):
    from psytwill.store import SpaceMatrix

    return SpaceMatrix(name=name, labels=list(labels), X=np.arange(len(labels) * len(features), dtype=float)
                       .reshape(len(labels), len(features)), features=list(features))


def _table(tmp_path):
    t = tmp_path / "t.parquet"
    t.write_bytes(b"table bytes")
    return t


def test_a_feature_name_with_a_newline_is_not_cached(tmp_path):
    from psytwill.store import LoadReport

    cache, t = rc.RowCache(tmp_path / "cache"), _table(tmp_path)
    loader = lambda path, **kw: {"m": _space("m", ["s1", "s2"], ["m_a\nb", "m_c"])}
    for _ in range(2):
        got = cache.load(t, "m", key=("stimulus_id",), window=None, report=LoadReport(), loader=loader)
        assert got["m"].features == ["m_a\nb", "m_c"]


def test_models_whose_file_names_coincide_do_not_share_an_entry(tmp_path):
    from psytwill.store import LoadReport

    cache, t = rc.RowCache(tmp_path / "cache"), _table(tmp_path)
    loader = lambda path, models, **kw: {models[0]: _space(models[0], ["s1"], [models[0] + "_x"])}
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # an entry read as another model's warns
        for _ in range(2):
            for m in ("a/b", "a_b"):
                got = cache.load(t, m, key=("stimulus_id",), window=None, report=LoadReport(), loader=loader)
                assert got[m].features == [m + "_x"]
    assert (cache.hits, cache.misses, cache.rebuilt) == (2, 2, 0)


def test_a_failed_model_listing_leaves_no_temporary_file(tmp_path, monkeypatch):
    cache, t = rc.RowCache(tmp_path / "cache"), _table(tmp_path)

    def bad_dump(*a, **kw):
        raise OSError("disk full")

    monkeypatch.setattr(rc.json, "dump", bad_dump)
    with pytest.raises(OSError):
        cache.models(t, lambda p: {"m"})
    assert not [p for p in (tmp_path / "cache").rglob("*") if p.is_file()]


def test_a_plain_model_name_keeps_its_entry_file_name(tmp_path):
    cache = rc.RowCache(tmp_path / "cache")
    k = cache.key("0" * 64, "clip", ("stimulus_id", "time"), 0.5)
    old_tag = hashlib.sha256(json.dumps({x: k[x] for x in ("version", "key", "window", "pool", "env")},
                                        sort_keys=True).encode()).hexdigest()[:16]
    assert cache._entry(k).name == f"clip__{old_tag}.npz"  # existing caches still hit


# -- load_many: several models of one table, the misses read together ---------------------------------------


def _many_table(path, seed=0):
    """A long table holding every shape the loader treats differently, models interleaved in file order.

    a: replicate rows (pooled); b: gated (rows missing on some stimuli, NaN cells); c: declared string;
    d: all NaN; e: a prefixed provenance column; f: only a provenance column; g: stimuli no other model
    has, feature names that sort apart from their numbers ("g_10" before "g_9").
    """
    rng = np.random.default_rng(seed)
    rows = []
    stims = [f"stim-{i:02d}" for i in range(9)]
    for s_i, s in enumerate(stims):
        for t in (0.25, 0.75, 1.25):
            for j in range(4):
                for _ in range(1 + (s_i % 2)):
                    rows.append((s, t, "a", f"a_{j:02d}", float(rng.normal()), None))
            if s_i % 3:
                for j in range(3):
                    rows.append((s, t, "b", f"b_{j:02d}", np.nan if (s_i + j) % 4 == 0 else float(rng.normal()), None))
            rows.append((s, t, "c", "c_text", np.nan, f"words {s_i}"))
            rows.append((s, t, "d", "d_00", np.nan, None))
            for f in ("e_00", "e_01", "e_n_pooled"):
                rows.append((s, t, "e", f, float(rng.normal()), None))
            rows.append((s, t, "f", "f_n_pooled", 1.0, None))
    for s in ("other-1", "other-0"):
        for t in (0.25, 0.75):
            for j in (9, 10, 2):
                rows.append((s, t, "g", f"g_{j}", float(rng.normal()), None))
    rows = [rows[i] for i in rng.permutation(len(rows))]  # file order is not model order
    df = pd.DataFrame(rows, columns=["stimulus_id", "time", "model", "feature", "value", "value_str"])
    df["value_str"] = df["value_str"].astype("string")
    df["modality"], df["extractor"], df["extractor_version"] = "audio", "testx", "0.0"
    df.to_parquet(path, index=False, row_group_size=97)
    return path


MANY = ["g", "b", "a", "c", "d", "e", "f", "absent"]


def _same_space(x, y):
    assert (x.name, x.labels, x.features, x.modality, x.extractor, x.n_replicates) == \
        (y.name, y.labels, y.features, y.modality, y.extractor, y.n_replicates)
    assert x.X.dtype == y.X.dtype and x.X.shape == y.X.shape and x.X.strides == y.X.strides
    assert np.array_equal(x.X, y.X, equal_nan=True)


def _same_result(got, want):
    assert list(got) == list(want)
    for m in want:
        assert list(got[m]) == list(want[m])
        for name in want[m]:
            _same_space(got[m][name], want[m][name])


def _report(rep):
    return {f: getattr(rep, f) for f in ("loaded", "skipped_string", "skipped_empty", "pooled",
                                        "dropped_provenance")}


def _entries(root):
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            if p.suffix == ".npz":
                with np.load(p) as z:
                    out[p.relative_to(root).as_posix()] = {f: z[f].copy() for f in z.files}
            else:
                out[p.relative_to(root).as_posix()] = p.read_bytes()
    return out


def _same_entries(a, b):
    assert list(a) == list(b)
    for name in a:
        if isinstance(a[name], bytes):
            assert a[name] == b[name]
            continue
        assert list(a[name]) == list(b[name])
        for f in a[name]:
            x, y = a[name][f], b[name][f]
            assert x.dtype == y.dtype and x.strides == y.strides, (name, f)
            assert np.array_equal(x, y, equal_nan=x.dtype.kind == "f"), (name, f)


@pytest.mark.parametrize("key,window", [(("stimulus_id", "time"), 0.5), (("stimulus_id", "time"), None),
                                        (("stimulus_id",), None)])
@pytest.mark.parametrize("batch", [None, 1, 3])
def test_load_many_is_one_load_per_model_bit_for_bit(tmp_path, key, window, batch):
    from psytwill.store import LoadReport, load_spaces

    t = _many_table(tmp_path / "t.parquet")
    calls = []

    def loader(path, **kw):
        calls.append(list(kw["models"]))
        return load_spaces(path, **kw)

    seq, many = rc.RowCache(tmp_path / "seq"), rc.RowCache(tmp_path / "many")
    cold = None
    for _ in range(2):  # cold, then warm
        rep_seq, rep_many = LoadReport(), LoadReport()
        want = {m: seq.load(t, m, key=key, window=window, report=rep_seq, loader=load_spaces) for m in MANY}
        calls.clear()
        got = many.load_many(t, MANY, key=key, window=window, report=rep_many, loader=loader, batch=batch)
        cold = got if cold is None else cold
        _same_result(got, want)
        assert _report(rep_many) == _report(rep_seq)
        assert (many.hits, many.misses, many.rebuilt, many.tables) == (seq.hits, seq.misses, seq.rebuilt, seq.tables)
        _same_entries(_entries(tmp_path / "many"), _entries(tmp_path / "seq"))
    assert calls == []  # warm: no read at all
    assert (many.hits, many.misses) == (len(MANY), len(MANY))
    # and a cold read is the uncached one-model loader's matrices, layout included
    for m in MANY:
        _same_result({m: cold[m]}, {m: load_spaces(t, key=key, models=[m], window=window)})


def test_load_many_reads_only_the_misses_and_rebuilds_a_bad_entry(tmp_path):
    from psytwill.store import LoadReport, load_spaces

    t = _many_table(tmp_path / "t.parquet", seed=1)
    key = ("stimulus_id", "time")
    seq, many = rc.RowCache(tmp_path / "seq"), rc.RowCache(tmp_path / "many")
    for c in (seq, many):  # warm two of them, then truncate one
        for m in ("a", "e"):
            c.load(t, m, key=key, window=0.5, report=LoadReport(), loader=load_spaces)
        bad = c._entry(c.key(c.table_sha(t), "e", key, 0.5))
        bad.write_bytes(bad.read_bytes()[:40])
    calls = []

    def loader(path, **kw):
        calls.append(list(kw["models"]))
        return load_spaces(path, **kw)

    rep_seq, rep_many = LoadReport(), LoadReport()
    with pytest.warns(RuntimeWarning, match="unreadable"):
        want = {m: seq.load(t, m, key=key, window=0.5, report=rep_seq, loader=load_spaces) for m in MANY}
    with pytest.warns(RuntimeWarning, match="unreadable"):
        got = many.load_many(t, MANY, key=key, window=0.5, report=rep_many, loader=loader)
    assert calls == [[m for m in MANY if m != "a"]]
    _same_result(got, want)
    assert _report(rep_many) == _report(rep_seq)
    assert (many.hits, many.misses, many.rebuilt) == (seq.hits, seq.misses, seq.rebuilt) == (1, 2 + 7, 1)
    _same_entries(_entries(tmp_path / "many"), _entries(tmp_path / "seq"))


def test_load_many_with_a_loader_not_keyed_by_model_falls_back_to_one_read_each(tmp_path):
    from psytwill.store import LoadReport

    t = _table(tmp_path)

    def loader(path, *, models, **kw):  # a prefixing loader: load() returns it as is and stores nothing
        return {f"p:{m}": _space(f"p:{m}", ["s1"], [m + "_x"]) for m in models}

    seq, many = rc.RowCache(tmp_path / "seq"), rc.RowCache(tmp_path / "many")
    want = {m: seq.load(t, m, key=("stimulus_id",), window=None, report=LoadReport(), loader=loader)
            for m in ("a", "b")}
    got = many.load_many(t, ["a", "b"], key=("stimulus_id",), window=None, report=LoadReport(), loader=loader)
    _same_result(got, want)
    assert (many.hits, many.misses) == (seq.hits, seq.misses) == (0, 2)
    assert _entries(tmp_path / "many") == _entries(tmp_path / "seq") == {}


def test_load_many_refuses_repeated_models_and_a_bad_batch(tmp_path):
    from psytwill.store import LoadReport

    cache, t = rc.RowCache(tmp_path / "cache"), _table(tmp_path)
    kw = dict(key=("stimulus_id",), window=None, report=LoadReport(), loader=lambda *a, **k: {})
    with pytest.raises(ValueError, match="distinct models"):
        cache.load_many(t, ["a", "a"], **kw)
    with pytest.raises(ValueError, match="batch=0"):
        cache.load_many(t, ["a"], batch=0, **kw)
    assert cache.load_many(t, [], **kw) == {} and (cache.hits, cache.misses) == (0, 0)
