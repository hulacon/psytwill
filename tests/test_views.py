"""Read-time metric views (psytwill-space 0.3.0 rules 3e.2, 4.2-4.4, 9.4-9.5).

What these pin:
- the view is Y = S·V_k·g·Λ^((1-α)/2) and the stored scores are its α 1,
  g 1 case;
- the k-column factor S·L has Y's Gram matrix, so distance, cosine and
  kernel reads are unchanged;
- g = 0 drops a member's slice and never rebuilds it;
- g is fixed per read from the members absent anywhere in it;
- k′ below the scores' k is exact on complete rows and refused once a member
  is absent from any row;
- views files are tied to one fit and keep what they replace;
- `space project` records presence and an as-stored view, `space view apply`
  writes a table bench reads, bench sidecars carry the view, and `bench
  compare` refuses two runs read through different views unless told.
"""

import json

import numpy as np
import pandas as pd
import pytest

from psytwill.cli import main
from psytwill.exceptions import BenchError, SpaceError
from psytwill.space import fit_block_map
from psytwill.store import SpaceMatrix
from psytwill.views import (
    ViewSpec,
    add_view,
    apply_view,
    as_stored,
    load_views,
    member_slices,
    metric_factor,
    metric_matrix,
    metric_view,
    presence_g,
    resolve_view,
    view_record_key,
    view_weights,
)

N, LATENT = 400, 5


def _member(name, rng, Z, dim, noise=0.3):
    W = rng.normal(size=(Z.shape[1], dim)) * rng.uniform(0.2, 3.0, size=dim)
    X = Z @ W + noise * rng.normal(size=(Z.shape[0], dim))
    return SpaceMatrix(name=name, labels=[f"s{i:04d}" for i in range(Z.shape[0])],
                       X=X, features=[f"{name}_{j:03d}" for j in range(dim)])


@pytest.fixture(scope="module")
def block():
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(N, LATENT))
    sp = {"a": _member("a", rng, Z, 8), "b": _member("b", rng, Z, 5), "c": _member("c", rng, Z, 4)}
    bm = fit_block_map(sp, ["a", "b", "c"], np.arange(N))
    S = bm.scores(sp)
    return bm, sp, S


def _g(a=1.0, b=1.0, c=1.0):
    return {"a": a, "b": b, "c": c}


def _explicit(bm, S, alpha, g, k):
    """Rule 4.2 written out: reconstruct each member's whitened slice, rescale, weight."""
    R = S[:, :k] @ bm.block_components[:k]
    parts = []
    for m, s in member_slices(bm).items():
        if g[m] == 0:
            continue
        lam = bm.whiteners[m].eigenvalues
        parts.append(R[:, s] * g[m] * lam ** ((1 - alpha) / 2))
    return np.hstack(parts)


class TestMaths:
    def test_view_matches_the_rule(self, block):
        bm, _, S = block
        k = bm.k_max - 2
        for alpha, g in ((0.0, _g()), (0.5, _g(0.3, 2.0, 1.0)), (1.0, _g(1.0, 0.0, 1.0))):
            np.testing.assert_allclose(metric_view(S, bm, alpha, g, k), _explicit(bm, S, alpha, g, k),
                                       rtol=0, atol=1e-10)

    def test_stored_scores_are_the_alpha1_g1_view(self, block):
        bm, _, S = block
        Y = metric_view(S, bm, 1.0, _g())
        np.testing.assert_allclose(Y @ Y.T, S @ S.T, rtol=0, atol=1e-8)

    def test_factor_is_gram_exact(self, block):
        bm, _, S = block
        for alpha, g, k in ((0.0, _g(), bm.k_max), (0.25, _g(0.5, 1.5, 0.0), 6), (0.75, _g(0.0, 1.0, 0.0), 3)):
            Y = metric_view(S, bm, alpha, g, k)
            L = metric_factor(bm, alpha, g, k)
            Zf = S[:, :k] @ L
            assert L.shape[0] == k and L.shape[1] <= k
            np.testing.assert_allclose(Zf @ Zf.T, Y @ Y.T, rtol=0, atol=1e-8)
            np.testing.assert_allclose(L @ L.T, metric_matrix(bm, alpha, g, k), rtol=0, atol=1e-10)

    def test_factor_is_deterministic(self, block):
        bm, _, _ = block
        L1, L2 = metric_factor(bm, 0.0, _g(), 6), metric_factor(bm, 0.0, _g(), 6)
        np.testing.assert_array_equal(L1, L2)
        assert (L1[np.abs(L1).argmax(axis=0), np.arange(L1.shape[1])] > 0).all()

    def test_zero_g_drops_the_slice(self, block):
        bm, _, S = block
        A, owner = view_weights(bm, 0.0, _g(b=0.0))
        assert "b" not in owner and A.shape[1] == sum(bm.whiteners[m].rank for m in ("a", "c"))
        Y = metric_view(S, bm, 0.0, _g(b=0.0))
        full = metric_view(S, bm, 0.0, _g())
        sl = member_slices(bm)
        keep = np.r_[np.arange(sl["a"].start, sl["a"].stop), np.arange(sl["c"].start, sl["c"].stop)]
        np.testing.assert_allclose(Y, full[:, keep], rtol=0, atol=1e-12)

    def test_unplaced_rows_stay_nan(self, block):
        bm, _, S = block
        S2 = S.copy()
        S2[0, 0] = np.nan
        Y = metric_view(S2, bm, 0.0, _g())
        assert np.isnan(Y[0]).all() and np.isfinite(Y[1:]).all()

    @pytest.mark.parametrize("bad, msg", [
        ({"alpha": 1.5}, "outside"),
        ({"g": {"a": 1.0, "b": 1.0}}, "unstated"),
        ({"g": {**_g(), "z": 1.0}}, "not in the block"),
        ({"g": _g(a=-1.0)}, ">= 0"),
        ({"g": _g(0.0, 0.0, 0.0)}, "every member"),
        ({"k": 0}, "outside"),
    ])
    def test_refusals(self, block, bad, msg):
        bm, _, S = block
        kw = {"alpha": 0.0, "g": _g(), "k": None} | bad
        with pytest.raises(SpaceError, match=msg):
            metric_view(S, bm, kw["alpha"], kw["g"], kw["k"])

    def test_k_beyond_the_scores_is_refused(self, block):
        bm, _, S = block
        with pytest.raises(SpaceError, match="only drop components"):
            metric_view(S[:, :3], bm, 0.0, _g(), 4)

    def test_a_non_pr_block_is_refused(self, block):
        _, sp, _ = block
        bm = fit_block_map(sp, ["a", "b"], np.arange(N), member_scaling="pcs")
        with pytest.raises(SpaceError, match="'pr' block"):
            metric_view(bm.scores(sp), bm, 0.0, {"a": 1.0, "b": 1.0})


class TestResolve:
    def test_presence_g(self):
        assert presence_g(["a", "b", "c"], ["b"]) == _g(b=0.0)
        with pytest.raises(SpaceError):
            presence_g(["a"], ["z"])

    def test_weights_are_zeroed_where_absent(self, block):
        bm, _, S = block
        spec = ViewSpec(name="sim", g_rule="weights", alpha=0.0, weights=_g(2.0, 0.5, 1.0), source="learned")
        rv = resolve_view(spec, bm, k_scores=S.shape[1], members_absent=["c"])
        assert rv.g == _g(2.0, 0.5, 0.0) and rv.members_absent == ["c"]
        rec = rv.record()
        assert rec["alpha"] == 0.0 and rec["k"] == S.shape[1] and rec["weights"] == _g(2.0, 0.5, 1.0)

    def test_as_stored_ignores_presence(self, block):
        bm, _, S = block
        rv = resolve_view(as_stored(), bm, k_scores=S.shape[1], members_absent=["c"])
        assert rv.alpha == 1.0 and rv.g == _g()
        np.testing.assert_array_equal(apply_view(S, bm, rv), S)

    def test_kprime_truncation_is_exact_on_complete_rows(self, block):
        """Complete rows: truncating to k′ equals projecting at k′ (the block projection is orthogonal)."""
        bm, sp, S = block
        k = 4
        spec = ViewSpec(name="p", g_rule="presence", alpha=0.0, k=k, source="presence")
        rv = resolve_view(spec, bm, k_scores=S.shape[1], members_absent=[])
        Sk = bm.scores(sp, k=k)
        np.testing.assert_allclose(apply_view(S, bm, rv), Sk @ metric_factor(bm, 0.0, _g(), k), rtol=0, atol=1e-10)

    def test_kprime_truncation_is_refused_with_an_absent_member(self, block):
        bm, _, S = block
        spec = ViewSpec(name="p", g_rule="presence", alpha=0.0, k=4, source="presence")
        with pytest.raises(SpaceError, match="space project --k"):
            resolve_view(spec, bm, k_scores=S.shape[1], members_absent=["b"])

    def test_every_weighted_member_absent_is_refused(self, block):
        bm, _, S = block
        spec = ViewSpec(name="w", g_rule="weights", alpha=0.0, weights=_g(0.0, 1.0, 0.0), source="declared")
        with pytest.raises(SpaceError, match="absent from some row"):
            resolve_view(spec, bm, k_scores=S.shape[1], members_absent=["b"])

    @pytest.mark.parametrize("kw, msg", [
        ({"g_rule": "presence", "source": "presence"}, "declares its alpha"),
        ({"g_rule": "as_stored", "source": "as_stored", "alpha": 0.5}, "no alpha"),
        ({"g_rule": "weights", "alpha": 0.0, "source": "presence", "weights": {"a": 1}}, "learned"),
        ({"g_rule": "presence", "alpha": 0.0, "source": "presence", "weights": {"a": 1}}, "weights belong"),
        ({"g_rule": "nope", "alpha": 0.0}, "g_rule"),
    ])
    def test_spec_refusals(self, kw, msg):
        with pytest.raises(SpaceError, match=msg):
            ViewSpec(name="x", **kw)

    def test_record_key_ignores_provenance(self):
        a = {"g_rule": "presence", "alpha": 0.0, "g": _g(), "k": 3, "fit_manifest_sha256": "x", "name": "a",
             "fit_manifest": "/one"}
        assert view_record_key(a) == view_record_key({**a, "fit_manifest": "/two", "name": "b"})
        assert view_record_key(a) != view_record_key({**a, "alpha": 0.5})


# --- CLI: project -> views file -> apply -> bench ----------------------------

FIT_ARGS = ["--members", "a,b", "--block", "T", "--k-schedule", "2,4", "--n-splits", "3",
            "--n-perm", "150", "--k-nn", "10", "--eval-n", "0", "--seed", "0", "--criterion", "ridge"]


def _long_table(path, sp):
    rows = []
    for m, s in sp.items():
        for lab, x in zip(s.labels, s.X):
            for f, v in zip(s.features, x):
                rows.append((lab, m, f, float(v)))
    df = pd.DataFrame(rows, columns=["stimulus_id", "model", "feature", "value"])
    df["value_str"] = pd.Series([None] * len(df), dtype="string")
    df["modality"], df["extractor"], df["extractor_version"] = "x", "testx", "0.0"
    df.to_parquet(path, index=False)
    return path


@pytest.fixture
def projected(tmp_path):
    pytest.importorskip("pyarrow")
    rng = np.random.default_rng(7)
    Z = rng.normal(size=(120, 3))
    sp = {"a": _member("a", rng, Z, 6), "b": _member("b", rng, Z, 4)}
    feats = _long_table(tmp_path / "feats.parquet", sp)
    out = tmp_path / "space"
    assert main(["space", "fit", "--features", str(feats), "-o", str(out), "--stem", "T_v", *FIT_ARGS]) == 0
    # b absent (NaN) on a few rows of the projected set: they are placed from a alone
    df = pd.read_parquet(feats)
    df.loc[(df.model == "b") & df.stimulus_id.isin(["s0000", "s0001"]), "value"] = np.nan
    gated = tmp_path / "gated.parquet"
    df.to_parquet(gated, index=False)
    common = ["space", "project", "--space", str(out / "T_v.json")]
    assert main([*common, "--features", str(feats), "-o", str(tmp_path / "full.parquet")]) == 0
    assert main([*common, "--features", str(gated), "--k", "1", "-o", str(tmp_path / "gated.k1.parquet")]) == 0
    return tmp_path, out / "T_v.json", feats


def test_project_records_presence_and_the_as_stored_view(projected):
    tmp, manifest, _ = projected
    full = json.loads((tmp / "full.meta.json").read_text())
    assert full["member_absent_rows"] == {"a": 0, "b": 0}
    mv = full["metric_view"]
    assert mv["g_rule"] == "as_stored" and mv["alpha"] == 1.0 and mv["k"] == full["k"]
    assert mv["fit_manifest_sha256"] == full["space_sha256"] and mv["block_view"] == "covariance"
    gated = json.loads((tmp / "gated.k1.meta.json").read_text())
    assert gated["member_absent_rows"]["b"] == 2 and gated["metric_view"]["members_absent"] == ["b"]


def test_views_file_add_replace_and_tie_to_the_fit(projected, tmp_path, capsys):
    _, manifest, _ = projected
    vf = tmp_path / "T_v.views.json"
    assert main(["space", "view", "add", "--space", str(manifest), "--views", str(vf), "--name", "fitted",
                 "--as-stored"]) == 0
    assert main(["space", "view", "add", "--space", str(manifest), "--views", str(vf), "--name", "similarity",
                 "--presence", "--alpha", "0", "--flag", "presence g: no learned view"]) == 0
    doc = load_views(vf)
    assert doc["revision"] == 2 and set(doc["views"]) == {"fitted", "similarity"}
    assert doc["views"]["similarity"]["flag"].startswith("presence g")
    capsys.readouterr()
    assert main(["space", "view", "add", "--space", str(manifest), "--views", str(vf), "--name", "similarity",
                 "--presence", "--alpha", "0.5"]) == 1
    assert "already has" in capsys.readouterr().err
    assert main(["space", "view", "add", "--space", str(manifest), "--views", str(vf), "--name", "similarity",
                 "--presence", "--alpha", "0.5", "--replace"]) == 0
    doc = load_views(vf)
    assert doc["revision"] == 3 and doc["views"]["similarity"]["alpha"] == 0.5
    assert doc["replaced"][0]["alpha"] == 0.0 and doc["replaced"][0]["revision"] == 2
    # the default path sits beside the fit
    assert main(["space", "view", "add", "--space", str(manifest), "--name", "fitted", "--as-stored"]) == 0
    assert manifest.with_name("T_v.views.json").exists()
    # a different fit cannot write into this file
    other = json.loads(manifest.read_text())
    other["note"] = "changed"
    m2 = manifest.with_name("T_w.json")
    m2.write_text(json.dumps(other))
    capsys.readouterr()
    assert main(["space", "view", "add", "--space", str(m2), "--views", str(vf), "--name", "x", "--as-stored"]) == 1
    assert "belongs to" in capsys.readouterr().err


def test_apply_writes_a_gram_exact_table_with_its_view(projected, tmp_path):
    from psytwill.space import load_fit
    from psytwill.store import load_spaces

    tmp, manifest, _ = projected
    vf = tmp_path / "views.json"
    weights = tmp_path / "w.json"
    weights.write_text(json.dumps({"a": 2.0, "b": 0.5}))
    assert main(["space", "view", "add", "--space", str(manifest), "--views", str(vf), "--name", "sim",
                 "--weights", str(weights), "--source", "learned", "--alpha", "0.25"]) == 0
    out = tmp_path / "view.parquet"
    assert main(["space", "view", "apply", "--scores", str(tmp / "full.parquet"), "--views", str(vf),
                 "--name", "sim", "-o", str(out)]) == 0
    meta = json.loads((tmp_path / "view.meta.json").read_text())
    rec = meta["metric_view"]
    assert rec["source"] == "learned" and rec["alpha"] == 0.25 and rec["g"] == {"a": 2.0, "b": 0.5}
    assert rec["views_file"]["revision"] == 1 and rec["model"] == "t_sim"
    sm = load_spaces(out, models=["t_sim"])["t_sim"]
    fit = load_fit(manifest)
    S = pd.read_parquet(tmp / "full.parquet").set_index("stimulus_id").loc[sm.labels]
    Y = metric_view(S.to_numpy(float), fit, 0.25, {"a": 2.0, "b": 0.5})
    np.testing.assert_allclose(sm.X @ sm.X.T, Y @ Y.T, rtol=0, atol=1e-6)


def test_apply_fixes_presence_over_the_read(projected, tmp_path, capsys):
    tmp, manifest, _ = projected
    out = tmp_path / "v.parquet"
    # gated table: b absent on two rows -> presence g drops b for the whole read
    assert main(["space", "view", "apply", "--scores", str(tmp / "gated.k1.parquet"), "--name", "sim",
                 "--presence", "--alpha", "0", "-o", str(out)]) == 0
    rec = json.loads((tmp_path / "v.meta.json").read_text())["metric_view"]
    assert rec["g"] == {"a": 1.0, "b": 0.0} and rec["members_absent"] == ["b"] and rec["source"] == "presence"
    # k' below the full table's k is fine there (nothing absent)...
    k = json.loads((tmp / "full.meta.json").read_text())["k"]
    assert k > 1
    assert main(["space", "view", "apply", "--scores", str(tmp / "full.parquet"), "--name", "sim", "--presence",
                 "--alpha", "0", "--k", "1", "-o", str(out)]) == 0
    capsys.readouterr()
    # ...but a view needing alpha must say so
    assert main(["space", "view", "apply", "--scores", str(tmp / "full.parquet"), "--name", "sim", "--presence",
                 "-o", str(out)]) == 1
    assert "declares its alpha" in capsys.readouterr().err


def test_apply_refuses_a_changed_fit(projected, tmp_path, capsys):
    tmp, manifest, _ = projected
    meta = json.loads((tmp / "full.meta.json").read_text())
    meta["space_sha256"] = "0" * 64
    (tmp / "full.meta.json").write_text(json.dumps(meta))
    capsys.readouterr()
    assert main(["space", "view", "apply", "--scores", str(tmp / "full.parquet"), "--name", "f", "--as-stored",
                 "-o", str(tmp_path / "x.parquet")]) == 1
    assert "changed since" in capsys.readouterr().err


def test_bench_sidecar_carries_the_view_and_compare_guards_it(projected, tmp_path, capsys):
    tmp, manifest, _ = projected
    arms = {}
    for name, flags in (("q0", ["--presence", "--alpha", "0"]), ("q1", ["--presence", "--alpha", "1"])):
        p = tmp_path / f"{name}.parquet"
        assert main(["space", "view", "apply", "--scores", str(tmp / "full.parquet"), "--name", name, *flags,
                     "--model", "tv", "-o", str(p)]) == 0
        arms[name] = p
    # human pairs over the projected items
    rng = np.random.default_rng(0)
    ids = pd.read_parquet(tmp / "full.parquet")["stimulus_id"].tolist()[:20]
    pairs = pd.DataFrame([(f"p{q}", a, b, float(rng.uniform())) for q in range(4)
                          for i, a in enumerate(ids) for b in ids[i + 1:]],
                         columns=["participant", "image_a", "image_b", "dissimilarity"])
    pairs_path = tmp_path / "pairs.csv"
    pairs.to_csv(pairs_path, index=False)
    sides = {}
    for name, p in arms.items():
        rc = main(["bench", "rdm", "--features", str(p), "--model", "tv", "--pairs", str(pairs_path),
                   "-o", str(tmp_path / "runs"), "--tag", name, "--n-boot", "50"])
        assert rc == 0
        sides[name] = tmp_path / "runs" / f"rdm__{name}.json"
        sd = json.loads(sides[name].read_text())
        assert sd["bench_schema_version"] == "0.3"
        (rec,) = sd["view"].values()
        assert rec["name"] == name and rec["alpha"] == (0.0 if name == "q0" else 1.0)
    capsys.readouterr()
    common = ["bench", "compare", str(sides["q0"]), str(sides["q1"]), "-o", str(tmp_path / "cmp"), "--n-boot", "50"]
    assert main([*common, "--tag", "x"]) == 1
    assert "different metric views" in capsys.readouterr().err
    assert main([*common, "--tag", "y", "--views-differ"]) == 0
    s = json.loads((tmp_path / "cmp" / "compare_rdm__y.json").read_text())["summary"]["views"]
    assert s["allowed_different"] and not s["same"]
    # the same view on both sides passes without the flag
    assert main(["bench", "compare", str(sides["q0"]), str(sides["q0"]), "-o", str(tmp_path / "cmp"),
                 "--n-boot", "50", "--tag", "z"]) == 0


def test_compare_records_a_viewless_reference_arm():
    from psytwill.bench.compare import check_views

    a = {"view": {"/x": {"g_rule": "presence", "alpha": 0.0, "g": {"a": 1.0}, "k": 3}}}
    rec = check_views(a, {"view": {}})
    assert rec["checked"] is False and rec["a"] and not rec["b"]
    with pytest.raises(BenchError):
        check_views(a, {"view": {"/y": {"g_rule": "presence", "alpha": 1.0, "g": {"a": 1.0}, "k": 3}}})


def test_apply_on_a_time_grid_reads_back_through_the_window(tmp_path):
    """`space project` writes keys as strings; the view table's `time` must be numeric for bench's binning."""
    pytest.importorskip("pyarrow")
    from psytwill.bench.core import load_model

    rng = np.random.default_rng(11)
    rows = []
    Wa, Wb = rng.normal(size=(2, 5)), rng.normal(size=(2, 3))
    for s_ in range(20):
        for b in range(6):
            z = rng.normal(size=2)
            for m, W in (("a", Wa), ("b", Wb)):
                for j, v in enumerate(z @ W + 0.1 * rng.normal(size=W.shape[1])):
                    rows.append((f"film{s_:02d}", 0.25 + 0.5 * b, m, f"{m}_{j:02d}", float(v)))
    df = pd.DataFrame(rows, columns=["stimulus_id", "time", "model", "feature", "value"])
    df["value_str"] = pd.Series([None] * len(df), dtype="string")
    df["modality"], df["extractor"], df["extractor_version"] = "x", "testx", "0.0"
    feats = tmp_path / "grid.parquet"
    df.to_parquet(feats, index=False)
    out = tmp_path / "space"
    grid = ["--key", "stimulus_id,time", "--window", "0.5"]
    assert main(["space", "fit", "--features", str(feats), *grid, "-o", str(out), "--stem", "T_g", *FIT_ARGS]) == 0
    assert main(["space", "project", "--space", str(out / "T_g.json"), "--features", str(feats), *grid,
                 "-o", str(tmp_path / "p.parquet")]) == 0
    assert main(["space", "view", "apply", "--scores", str(tmp_path / "p.parquet"), "--name", "sim", "--presence",
                 "--alpha", "0", "-o", str(tmp_path / "v.parquet")]) == 0
    v = pd.read_parquet(tmp_path / "v.parquet")
    assert pd.api.types.is_float_dtype(v["time"]) and v["stimulus_id"].map(type).eq(str).all()
    sm = load_model([tmp_path / "v.parquet"], "t_sim", key=("stimulus_id", "time"), window=0.5)
    assert sm.n == 20 * 6


def test_resolve_view_names_an_unknown_absent_member(block):
    bm, _, S = block
    spec = ViewSpec(name="p", g_rule="presence", alpha=0.0, source="presence")
    with pytest.raises(SpaceError, match="not in the block"):
        resolve_view(spec, bm, k_scores=S.shape[1], members_absent=["zz"])


def test_an_as_stored_kprime_is_refused_with_an_absent_member(block):
    # truncating rows placed by least squares at the scores' k is not a
    # re-projection at k', whatever the view's g
    bm, _, S = block
    spec = ViewSpec(name="f", g_rule="as_stored", source="as_stored", k=4)
    with pytest.raises(SpaceError, match="space project --k"):
        resolve_view(spec, bm, k_scores=S.shape[1], members_absent=["b"])
    rv = resolve_view(spec, bm, k_scores=S.shape[1], members_absent=[])
    assert apply_view(S, bm, rv).shape[1] == 4


@pytest.mark.parametrize("kw", [
    {"g_rule": "presence", "source": "presence", "alpha": True},
    {"g_rule": "presence", "source": "presence", "alpha": 0.5, "k": True},
    {"g_rule": "weights", "source": "declared", "alpha": 0.5, "weights": {"a": True, "b": 1.0}},
])
def test_view_spec_refuses_booleans_for_numbers(kw):
    with pytest.raises(SpaceError):
        ViewSpec(name="v", **kw)


def test_view_spec_refuses_a_non_integral_k():
    with pytest.raises(SpaceError, match="whole number"):
        ViewSpec(name="v", g_rule="presence", source="presence", alpha=0.5, k=2.5)
    assert ViewSpec(name="v", g_rule="presence", source="presence", alpha=0.5, k=2.0).k == 2.0


def test_resolve_view_takes_absent_members_as_an_array(block):
    bm, _, S = block
    spec = ViewSpec(name="p", g_rule="presence", alpha=0.0, source="presence")
    for absent in (np.array(["b"]), np.array([], dtype=str), (m for m in ["b"])):
        rv = resolve_view(spec, bm, k_scores=S.shape[1], members_absent=absent)
        assert rv.members_absent == ([] if isinstance(absent, np.ndarray) and not absent.size else ["b"])


def test_add_takes_long_inline_weights(projected, tmp_path):
    _, manifest, _ = projected
    vf = tmp_path / "views.json"
    g = '{"a": 2.0,' + " " * 300 + '"b": 0.5}'  # longer than NAME_MAX (255): a path stat would raise
    assert len(g) > 255
    assert main(["space", "view", "add", "--space", str(manifest), "--views", str(vf), "--name", "sim",
                 "--weights", g, "--source", "learned", "--alpha", "0.25"]) == 0
    assert json.loads(vf.read_text())["views"]["sim"]["weights"]["b"] == 0.5
