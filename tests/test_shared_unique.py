"""Shared and unique subspaces of a block, and their split-half gate, on planted structure."""

import json

import numpy as np
import pandas as pd
import pytest

from psytwill import shared_unique as su
from psytwill.cli import main
from psytwill.exceptions import SpaceError
from psytwill.space import fit_block, fit_block_map, load_fit
from psytwill.store import SpaceMatrix

N = 1200


def _space(name, X, labels=None):
    return SpaceMatrix(name=name, labels=labels or [f"s{i:04d}" for i in range(X.shape[0])], X=X,
                       features=[f"{name}_{j:02d}" for j in range(X.shape[1])])


def _embed(rng, Z, dim):
    """Noiseless orthonormal embedding: the member's whitened rank is Z's column count."""
    Q, _ = np.linalg.qr(rng.normal(size=(dim, Z.shape[1])))
    return Z @ Q.T


def _planted(seed=0, n=N):
    """a, b, c share two latents; a holds two more alone, b one; c holds nothing of its own."""
    rng = np.random.default_rng(seed)
    zs, za, zb = rng.normal(size=(n, 2)), rng.normal(size=(n, 2)), rng.normal(size=(n, 1))
    sp = {"a": _space("a", _embed(rng, np.hstack([zs, za]), 7)),
          "b": _space("b", _embed(rng, np.hstack([zs, zb]), 5)),
          "c": _space("c", _embed(rng, zs, 4))}
    return sp, {"s": zs, "a": za, "b": zb}


def _objects(sp, **kw):
    bm = fit_block_map(sp, list(sp), np.arange(len(next(iter(sp.values())).labels)))
    W = bm.concat(sp)
    objs, info = su.block_subspaces(bm, W, **kw)
    return bm, W, objs, info


def test_planted_shared_and_unique_subspaces_are_recovered():
    sp, z = _planted()
    bm, W, objs, info = _objects(sp)
    assert [bm.whiteners[m].rank for m in sp] == [4, 3, 2]
    # three members share z_s at r = 1: eigenvalue 3; everything else is private: eigenvalue 1
    np.testing.assert_allclose(bm.block_eigenvalues[:2], 3.0, atol=0.05)
    assert list(objs) == ["S", "U:a", "U:b", "U:c", "U"]
    assert {n: o.dim for n, o in objs.items()} == {"S": 2, "U:a": 2, "U:b": 1, "U:c": 0, "U": 3}
    assert info["shared_only"] == ["c"] and info["skipped"] == {} and info["read"] == ["a", "b", "c"]
    for name, latent in (("S", z["s"]), ("U:a", z["a"]), ("U:b", z["b"])):
        assert su.span_overlap(objs[name].scores(bm, W), latent)["msc"] > 0.999, name
    union = np.hstack([z["a"], z["b"]])
    assert su.span_overlap(objs["U"].scores(bm, W), union)["msc"] > 0.999
    assert su.span_overlap(objs["S"].scores(bm, W), objs["U"].scores(bm, W))["msc"] < 1e-3
    assert objs["S"].detail["next_eigenvalue"] == pytest.approx(1.0, abs=0.1)


def test_scores_are_uncorrelated_unit_variance_on_the_fit_rows():
    sp, _ = _planted(1)
    bm, W, objs, _ = _objects(sp)
    for name, o in objs.items():
        if o.dim:
            S = o.scores(bm, W)
            np.testing.assert_allclose(S.mean(axis=0), 0, atol=1e-10)
            np.testing.assert_allclose(np.cov(S, rowvar=False, bias=True).reshape(o.dim, o.dim), np.eye(o.dim),
                                       atol=1e-8, err_msg=name)


def test_the_unique_share_is_the_residual_share_of_variance():
    # d's one column is 0.6 z_s + 0.8 z_d: 0.64 of its variance lies outside the other members
    rng = np.random.default_rng(2)
    zs, zd = rng.normal(size=(N, 1)), rng.normal(size=(N, 1))
    zs = (zs - zs.mean()) / zs.std()
    zd = zd - zd.mean()
    zd = zd - zs * (zs.T @ zd) / (zs.T @ zs)  # exactly uncorrelated on these rows
    zd /= zd.std()
    sp = {"e": _space("e", _embed(rng, zs, 3)), "d": _space("d", 0.6 * zs + 0.8 * zd)}
    for cut, dim in ((0.6, 1), (0.7, 0)):
        _, _, objs, _ = _objects(sp, unique=cut)
        assert objs["U:d"].dim == dim, cut
    _, _, objs, _ = _objects(sp)
    assert objs["U:d"].detail["unique_shares"][0] == pytest.approx(0.64, abs=1e-6)


def test_a_member_absent_from_most_rows_gets_no_unique_subspace_and_s_still_places_its_rows():
    sp, _ = _planted(3)
    rng = np.random.default_rng(3)
    X = sp["b"].X.copy()
    gone = rng.random(N) < 0.7
    X[gone] = np.nan
    sp["b"] = _space("b", X)
    bm = fit_block_map(sp, list(sp), np.arange(N))
    W = bm.concat(sp)
    objs, info = su.block_subspaces(bm, W)
    assert "U:b" not in objs and set(info["skipped"]) == {"b"} and info["skipped"]["b"] == pytest.approx(gone.mean())
    S = objs["S"].scores(bm, W)
    assert np.isfinite(S[gone]).all()  # a and c determine the shared directions without b
    assert np.isfinite(objs["U:a"].scores(bm, W)).all()  # b is not read by the unique objects


def test_unshared_members_read_eigenvalue_one_under_corpus_weights():
    # two members whose weighted-centred coordinates are exactly w-orthogonal
    # to each other share nothing, so every block direction is one member's
    # alone and reads eigenvalue 1 -- with unequal corpus weights too, because
    # the whiteners and the block use one estimator (V1 - V2/V1)
    from psytwill.space import corpus_row_weights
    rng = np.random.default_rng(7)
    n = 300
    corpora = np.array(["x"] * 290 + ["y"] * 10)
    w = corpus_row_weights(corpora, "equal")
    M = rng.normal(size=(n, 7))
    M = M - (w @ M) / w.sum()
    Q, _ = np.linalg.qr(M * np.sqrt(w)[:, None])  # sqrt(w)-orthonormal columns, w-mean zero
    M = Q / np.sqrt(w)[:, None]
    sp = {"a": _space("a", M[:, :4] @ rng.normal(size=(4, 4))),
          "b": _space("b", M[:, 4:] @ rng.normal(size=(3, 3)))}
    bm = fit_block_map(sp, ["a", "b"], np.arange(n), weights=w)
    assert bm.block_cov == "complete"
    np.testing.assert_allclose(bm.block_eigenvalues, 1.0, rtol=1e-10)
    assert su.shared_subspace(bm, c=0.01).dim == 0


def test_a_non_pr_block_is_refused():
    sp, _ = _planted(4)
    bm = fit_block_map(sp, list(sp), np.arange(N), member_scaling="pcs")
    with pytest.raises(SpaceError, match="pr"):
        su.shared_subspace(bm)


def test_span_overlap_and_the_random_reference():
    rng = np.random.default_rng(5)
    A = rng.normal(size=(N, 3))
    assert su.span_overlap(A, A @ rng.normal(size=(3, 3)))["msc"] == pytest.approx(1.0)
    assert su.span_overlap(A, rng.normal(size=(N, 3)))["msc"] < 0.02
    assert su.span_overlap(A, np.zeros((N, 0)))["msc"] is None
    X = rng.normal(size=(N, 40))
    lo, hi = su.random_span_msc(X, 4, 20), su.random_span_msc(X, 36, 20)
    assert 0.03 < lo < 0.25 and hi > 0.8  # random spans overlap by dimensionality alone
    assert su.random_span_msc(X, 0) is None
    assert su.random_span_msc(X, 4, 20, seed=1) == su.random_span_msc(X, 4, 20, seed=1)


def test_unit_halves_keep_a_unit_together_and_are_seeded():
    labels = [f"ext-x-{u:03d}|{t}" for u in range(400) for t in (0.25, 0.75)]
    h = su.unit_halves(labels, 0)
    assert (h[::2] == h[1::2]).all()
    assert 0.4 < h.mean() < 0.6
    assert (su.unit_halves(labels, 0) == h).all() and (su.unit_halves(labels, 1) != h).any()


def _halves(sp, seed=0):
    labels = sp["a"].labels
    half = su.unit_halves(labels, seed)
    out = []
    for h in (0, 1):
        bm = fit_block_map(sp, list(sp), np.flatnonzero(half == h))
        W = bm.concat(sp)
        objs, _ = su.block_subspaces(bm, W, rows=half == h, basis=False)
        out.append((objs, bm, W))
    return out


def test_the_gate_passes_planted_objects_and_marks_dimensionless_ones():
    sp, _ = _planted(6)
    bm, W, objs, _ = _objects(sp)
    g = su.reproducibility(_halves(sp), W, n_random=10)
    g = g.set_index("object")
    for name in ("S", "U:a", "U:b", "U"):
        assert g.loc[name, "passed"] is True and g.loc[name, "msc"] > 0.98, name
        assert g.loc[name, "random_msc"] < 0.75
    assert g.loc["U:c", "passed"] is None and g.loc["U:c", "reason"] == "no dimensions in either half"


def test_the_gate_fails_a_span_that_does_not_reproduce_and_one_that_overlaps_by_dimension_alone():
    sp, _ = _planted(7)
    halves = _halves(sp)
    W = halves[0][2]
    V = np.linalg.svd(W - W.mean(0), full_matrices=False)[2].T  # the block's 5 identified directions first

    def read(name, cols):
        return su.Subspace(name=name, kind="unique", reads=["a", "b", "c"], weights=V[:, cols],
                           center=np.zeros(W.shape[1]))

    for (objs, _, _), a, b in zip(halves, ([0, 1], [2, 3]), ([0, 1, 2, 3], [1, 2, 3, 4])):
        objs["apart"], objs["crowded"] = read("apart", a), read("crowded", b)
    # the halves' maps differ a little, so read each half's object on half 0's coordinates
    halves = [(halves[0][0], halves[0][1], W), (halves[1][0], halves[0][1], W)]
    g = su.reproducibility(halves, W, n_random=20).set_index("object")
    assert g.loc["apart", "passed"] is False and g.loc["apart", "msc"] < 0.01
    assert g.loc["apart", "reason"] == "msc < 0.5"
    # two 4-dim spans of a 5-dim block share 3 dimensions: msc .75, but random 4-dim pairs do as well
    assert g.loc["crowded", "msc"] == pytest.approx(0.75, abs=1e-6)
    assert g.loc["crowded", "passed"] is False and g.loc["crowded", "reason"] == "msc - random < 0.25"
    halves[1][0]["noise"] = read("noise", [0])
    # an object present in one half only cannot pass
    g = su.reproducibility(halves, W, n_random=5).set_index("object")
    assert g.loc["noise", "passed"] is False and g.loc["noise", "reason"] == "dimensions in one half only"


def test_draws_are_orthonormal_inside_their_parent_and_paired_by_index():
    sp, _ = _planted(10)
    bm, W, objs, _ = _objects(sp)
    draws, info = su.draw_subspaces(objs, bm, W, n=6, seed=0)
    assert info["d"] == 2 and info["per_member_dim"] == {"a": 2, "b": 1}  # min(dim S 2, dim U 3)
    names = set(draws)
    assert {f"S@d{r:03d}" for r in range(6)} <= names and {f"ref@d{r:03d}" for r in range(6)} <= names
    assert {f"S@b.d{r:03d}" for r in range(6)} <= names and not any(n.startswith("S@c.") for n in names)
    Sx, Ux = objs["S"].scores(bm, W), objs["U"].scores(bm, W)
    for name, o in draws.items():
        X = o.scores(bm, W)
        np.testing.assert_allclose(np.cov(X, rowvar=False, bias=True).reshape(o.dim, o.dim), np.eye(o.dim),
                                   atol=1e-8, err_msg=name)
        parent = {"S": Sx, "U": Ux}.get(name[0]) if not name.startswith("ref") else None
        if parent is not None:
            assert su.span_overlap(X, parent)["msc"] == pytest.approx(1.0), name  # inside its parent
    # S has exactly d dims, so every S draw is S itself; U (3 dims) draws differ
    assert su.span_overlap(draws["S@d000"].scores(bm, W), Sx)["msc"] == pytest.approx(1.0)
    assert su.span_overlap(draws["U@d000"].scores(bm, W), draws["U@d001"].scores(bm, W))["msc"] < 0.999
    again, _ = su.draw_subspaces(objs, bm, W, n=6, seed=0)
    np.testing.assert_array_equal(again["U@d003"].basis, draws["U@d003"].basis)


def test_save_and_load_round_trip(tmp_path):
    sp, _ = _planted(8)
    bm, W, objs, _ = _objects(sp)
    npz, js = su.save_subspaces(objs, {"block": "T"}, tmp_path, stem="T_sub")
    back, doc = su.load_subspaces(js)
    assert doc["schema_version"] == su.SUBSPACES_SCHEMA_VERSION and doc["block"] == "T"
    assert list(back) == list(objs)
    for n in objs:
        np.testing.assert_allclose(back[n].scores(bm, W), objs[n].scores(bm, W), atol=1e-12, err_msg=n)
    with pytest.raises(SpaceError, match="orthonormalise"):
        su.save_subspaces({"S": su.shared_subspace(bm)}, {}, tmp_path, stem="x")


def test_fit_block_keeps_its_rows_and_projection_places_them_as_the_fit_saw_them():
    sp, _ = _planted(9)
    fit = fit_block(sp, list(sp), block="T", fixed_k=5, score=False, keep_rows=True)
    assert fit.rows is not None and list(fit.rows) == list(fit.members) and fit.row_weights is None
    assert all(fit.rows[m].labels == fit.labels for m in fit.members)
    W = fit.map.concat(fit.rows)
    objs, _ = su.block_subspaces(fit.map, W)
    placed, labels = su.project_subspaces(objs, fit, sp)
    assert labels == fit.labels
    for n, o in objs.items():
        np.testing.assert_allclose(placed[n], o.scores(fit.map, W), atol=1e-10, err_msg=n)
    assert fit_block(sp, list(sp), block="T", fixed_k=5, score=False).rows is None


# --- `psytwill space subspaces` ---------------------------------------------

N_STIM, N_BINS = 60, 5


def _frames_table(path, corpus, seed):
    """Long-form frames table: a, b, c share two latents; a holds one alone, c none (as in _planted)."""
    rng = np.random.default_rng(seed)
    n = N_STIM * N_BINS
    zs, za = rng.normal(size=(n, 2)), rng.normal(size=(n, 1))
    X = {"a": _embed(rng, np.hstack([zs, za]), 5), "b": _embed(rng, zs, 3), "c": _embed(rng, zs, 4)}
    rows = []
    for i in range(n):
        sid, b = f"ext-{corpus}-{i // N_BINS:03d}", i % N_BINS
        for model, M in X.items():
            for j, v in enumerate(M[i]):
                rows.append((sid, 0.25 + 0.5 * b, model, f"{model}_{j:02d}", float(v)))
    df = pd.DataFrame(rows, columns=["stimulus_id", "time", "model", "feature", "value"])
    df["value_str"] = pd.Series([None] * len(df), dtype="string")
    df["modality"], df["extractor"], df["extractor_version"] = "audio", "testx", "0.0"
    df.to_parquet(path, index=False)
    return path


def test_space_subspaces_writes_the_frozen_fits_objects_and_their_gate(tmp_path, capsys):
    table = _frames_table(tmp_path / "librispeech_audio_frames_features.parquet", "librispeech", 0)
    out = tmp_path / "space"
    assert main(["space", "fit", "--features", str(table), "--key", "stimulus_id,time", "--window", "0.5",
                 "--groups-from-label", "--members", "a,b,c", "--block", "T", "--fixed-k", "3",
                 "--n-splits", "3", "--n-perm", "150", "--k-nn", "10", "--eval-n", "0", "--seed", "0",
                 "-o", str(out), "--stem", "T"]) == 0
    sub = tmp_path / "sub"
    capsys.readouterr()
    assert main(["space", "subspaces", "--like", str(out / "T.json"), "--n-random", "5", "-o", str(sub)]) == 0
    printed = capsys.readouterr().out
    assert "T_subspaces.json" in printed and "PASS" in printed
    doc = json.loads((sub / "T_subspaces.json").read_text())
    assert doc["refit_vs_frozen"]["msc"] == pytest.approx(1.0)
    dims = {o["name"]: o["dim"] for o in doc["objects"] if "@" not in o["name"]}
    assert dims == {"S": 2, "U:a": 1, "U:b": 0, "U:c": 0, "U": 1}
    assert doc["draws"]["d"] == 1 and sum("@" in o["name"] for o in doc["objects"]) == 4 * 20  # S, U, ref + S@a
    assert doc["unique_info"]["shared_only"] == ["b", "c"]
    assert [h["half"] for h in doc["gate_settings"]["halves"]] == [0, 1]
    gate = pd.read_csv(sub / "T_subspaces_gate.csv").set_index("object")
    assert bool(gate.loc["S", "passed"]) and bool(gate.loc["U:a", "passed"])
    objs, _ = su.load_subspaces(sub / "T_subspaces.json")
    assert objs["S"].n_block == 2 and objs["S"].dim == 2
    assert load_fit(out / "T.json").map.k_max >= objs["S"].n_block


def test_space_subspaces_refuses_a_frozen_fit_whose_inputs_changed(tmp_path, capsys):
    table = _frames_table(tmp_path / "librispeech_audio_frames_features.parquet", "librispeech", 0)
    out = tmp_path / "space"
    assert main(["space", "fit", "--features", str(table), "--key", "stimulus_id,time", "--window", "0.5",
                 "--members", "a,b,c", "--block", "T", "--fixed-k", "3", "--no-criterion",
                 "-o", str(out), "--stem", "T"]) == 0
    df = pd.read_parquet(table)
    df[~df["stimulus_id"].str.endswith("000")].to_parquet(table, index=False)  # one unit gone
    capsys.readouterr()
    assert main(["space", "subspaces", "--like", str(out / "T.json"), "--no-gate", "-o", str(tmp_path / "s")]) == 1
    assert "inputs changed" in capsys.readouterr().err


def test_space_project_writes_subspace_coordinates_whole_or_chunked(tmp_path, capsys):
    table = _frames_table(tmp_path / "librispeech_audio_frames_features.parquet", "librispeech", 0)
    out, sub = tmp_path / "space", tmp_path / "sub"
    key = ["--key", "stimulus_id,time", "--window", "0.5"]
    assert main(["space", "fit", "--features", str(table), *key, "--members", "a,b,c", "--block", "T",
                 "--fixed-k", "3", "--no-criterion", "-o", str(out), "--stem", "T"]) == 0
    assert main(["space", "subspaces", "--like", str(out / "T.json"), "--no-gate", "--draws", "3",
                 "-o", str(sub)]) == 0
    proj = ["space", "project", "--features", str(table), *key, "--space", str(out / "T.json"),
            "--subspaces", str(sub / "T_subspaces.json")]
    assert main([*proj, "-o", str(tmp_path / "whole.parquet")]) == 0
    assert main([*proj, "--chunk-size", "7", "-o", str(tmp_path / "chunked.parquet")]) == 0
    whole, chunked = pd.read_parquet(tmp_path / "whole.parquet"), pd.read_parquet(tmp_path / "chunked.parquet")
    pd.testing.assert_frame_equal(whole, chunked)
    meta = json.loads((tmp_path / "whole.meta.json").read_text())
    assert meta["subspaces"]["objects"]["S"]["dim"] == 2 and meta["subspaces"]["objects"]["U:b"]["dim"] == 0
    assert meta["subspaces"]["objects"]["S@d001"]["draw_of"] == "S" and "k" not in meta
    S = whole[["S__000", "S__001"]].to_numpy()
    # the projected rows are the fit rows here, so the coordinates are orthonormal on them
    np.testing.assert_allclose(np.cov(S, rowvar=False, bias=True), np.eye(2), atol=1e-8)
    assert not any(c.startswith("U:b__") for c in whole.columns)
    assert main([*proj, "--objects", "S,U", "-o", str(tmp_path / "two.parquet")]) == 0
    two = pd.read_parquet(tmp_path / "two.parquet")
    assert [c for c in two.columns if "__" in c] == ["S__000", "S__001", "U__000"]
    capsys.readouterr()
    assert main([*proj, "--objects", "nope", "-o", str(tmp_path / "x.parquet")]) == 1
    assert "nope" in capsys.readouterr().err
    assert main([*proj, "--k", "2", "-o", str(tmp_path / "x.parquet")]) == 1
    # another fit of the same block is not the one the subspaces belong to
    assert main(["space", "fit", "--features", str(table), *key, "--members", "a,b,c", "--block", "T",
                 "--fixed-k", "2", "--no-criterion", "-o", str(out), "--stem", "T2"]) == 0
    capsys.readouterr()
    assert main(["space", "project", "--features", str(table), *key, "--space", str(out / "T2.json"),
                 "--subspaces", str(sub / "T_subspaces.json"), "-o", str(tmp_path / "x.parquet")]) == 1
    assert "not on" in capsys.readouterr().err


def test_the_gate_fails_an_object_with_no_span_on_the_common_rows_rather_than_crashing():
    sp, _ = _planted(7)
    halves = _halves(sp)
    W = halves[0][2]
    flat = su.Subspace(name="flat", kind="unique", reads=["a", "b", "c"], weights=np.zeros((W.shape[1], 2)),
                       center=np.zeros(W.shape[1]))
    for objs, _, _ in halves:
        objs["flat"] = flat
    g = su.reproducibility(halves, W, n_random=5).set_index("object")
    assert g.loc["flat", "passed"] is False and pd.isna(g.loc["flat", "msc"])
    assert "span" in g.loc["flat", "reason"]


@pytest.mark.parametrize("ref", [np.ones((1, 4)), np.ones((10, 4))])
def test_random_span_msc_is_none_on_a_degenerate_reference(ref):
    assert su.random_span_msc(ref, 2, n=3) is None


def test_haar_keeps_columns_orthonormal_when_r_has_an_exact_zero_diagonal():
    class Stub:  # a draw whose first column is exactly zero, so R[0, 0] == 0
        def normal(self, size):
            M = np.random.default_rng(0).normal(size=size)
            M[:, 0] = 0.0
            return M

    Q = su._haar(Stub(), 5, 3)
    np.testing.assert_allclose(Q.T @ Q, np.eye(3), atol=1e-12)


def test_span_overlap_reads_constant_columns_as_no_span():
    rng = np.random.default_rng(0)
    const = np.full((50, 2), 3.7) @ rng.normal(size=(2, 3))  # constant per column, centres to rounding noise
    ov = su.span_overlap(const, rng.normal(size=(50, 3)))
    assert ov["dim_a"] == 0 and ov["msc"] is None


def test_span_overlap_keeps_small_variation_on_a_large_offset():
    # sd 1e-6 on means of 1e6 is ~5000x the centring rounding error: a real span
    rng = np.random.default_rng(0)
    A = 1e6 + 1e-6 * rng.normal(size=(100, 3))
    ov = su.span_overlap(A, rng.normal(size=(100, 3)))
    assert ov["dim_a"] == 3


def test_span_overlap_reads_constant_columns_as_no_span_on_many_rows():
    # the first mean's summation error grows with n; it must not read as a span
    rng = np.random.default_rng(1)
    const = np.tile(3.7 * rng.normal(size=8), (200_000, 1))
    assert su.span_overlap(const, rng.normal(size=(200_000, 3)))["dim_a"] == 0


def test_the_gate_records_effective_dims_and_draws_its_baseline_on_the_compared_rows():
    sp, _ = _planted(7)
    halves = _halves(sp)
    bm, W = halves[0][1], halves[0][2]
    V = np.linalg.svd(W - W.mean(0), full_matrices=False)[2].T  # the block's 5 identified directions
    rng = np.random.default_rng(0)
    # 4 weight columns spanning 2 directions: compared at dimension 2, recorded as raw 4 and effective 2
    thin = su.Subspace(name="thin", kind="unique", reads=["a", "b", "c"], weights=V[:, :2] @ rng.normal(size=(2, 4)),
                       center=np.zeros(W.shape[1]))
    # 3 dims read through member a, which is present on 4 common rows only: any 3-dim span of 4 centred
    # rows is the whole of them, so the halves agree trivially, and so do random spans on those rows
    sparse = su.Subspace(name="sparse", kind="unique", reads=["a"], weights=V[:, :3], center=np.zeros(W.shape[1]))
    Wn = W.copy()
    Wn[4:, su.member_slices(bm)["a"]] = np.nan
    g = pd.concat([su.reproducibility([(objs, bm, Wh), (objs, bm, Wh)], W, n_random=20)
                   for objs, Wh in (({"thin": thin}, W), ({"sparse": sparse}, Wn))]).set_index("object")
    assert (g.loc["thin", ["dim_h0", "dim_h1", "eff_dim_h0", "eff_dim_h1"]] == [4, 4, 2, 2]).all()
    assert bool(g.loc["thin", "passed"]) and g.loc["thin", "n_rows"] == W.shape[0]
    assert g.loc["sparse", "n_rows"] == 4 and g.loc["sparse", "eff_dim_h0"] == 3
    assert g.loc["sparse", "msc"] == pytest.approx(1.0)
    assert g.loc["sparse", "random_msc"] == pytest.approx(1.0)  # baseline on the same 4 rows
    assert not bool(g.loc["sparse", "passed"]) and g.loc["sparse", "reason"] == "msc - random < 0.25"
    # thin's baseline is unchanged: its rows are every common row
    assert g.loc["thin", "random_msc"] == su.random_span_msc(W, 2, 20, 0)
    with pytest.raises(SpaceError, match="row for row"):
        su.reproducibility(halves, W[:-1], n_random=5)


def test_the_gate_records_the_baseline_row_count_and_says_when_it_is_short():
    sp, _ = _planted(7)
    halves = _halves(sp)
    W = halves[0][2]
    full = su.reproducibility(halves, W, n_random=5).set_index("object")
    assert (full["random_n_rows"] == full["n_rows"]).all()
    assert not full["reason"].str.contains("random baseline on").any()
    # the reference has no coordinates on 10 of the compared rows: the baseline is drawn on the rest
    ref = W.copy()
    ref[:10] = np.nan
    short = su.reproducibility(halves, ref, n_random=5).set_index("object")
    read = short["n_rows"] > 0
    assert read.any()
    assert (short.loc[read, "random_n_rows"] == short.loc[read, "n_rows"] - 10).all()
    for name, r in short[read].iterrows():
        note = f"random baseline on {r['random_n_rows']} of {r['n_rows']} compared rows"
        assert note in r["reason"], name
        # the note is added after any failure reason, which stays first
        if full.loc[name, "reason"]:
            assert r["reason"].startswith(full.loc[name, "reason"]), name


# --- random_span_msc through one QR: equivalence with the direct read ---------------


def _ref_random_span_msc(X, d, n=su.DEFAULT_N_RANDOM, seed=0):
    """The direct read: every draw projects the full rows and orthonormalises them."""
    X = np.asarray(X, dtype=float)
    if d <= 0:
        return None
    if n < 1:
        raise SpaceError(f"n_random must be >= 1; got {n}")
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        Ra, Rb = rng.normal(size=(X.shape[1], d)), rng.normal(size=(X.shape[1], d))
        msc = su.span_overlap(X @ Ra, X @ Rb)["msc"]
        if msc is None:
            return None
        vals.append(msc)
    return float(np.mean(vals))


def _span_cases():
    rng = np.random.default_rng(5)
    low = rng.normal(size=(300, 15)) @ rng.normal(size=(15, 60)) + rng.normal(size=(300, 60))
    return {
        "generic_d4": (low, 4, 20, 0),
        "generic_d20": (low, 20, 20, 3),
        "d_over_columns": (rng.normal(size=(200, 6)), 9, 5, 0),
        "rank_deficient": (rng.normal(size=(400, 8)) @ rng.normal(size=(8, 40)), 20, 10, 1),
        "few_rows": (rng.normal(size=(5, 40)), 20, 10, 0),
        "two_rows": (rng.normal(size=(2, 12)), 3, 4, 0),
        "rows_below_columns": (rng.normal(size=(30, 100)), 20, 10, 2),
        "offset_1e3": (1e3 + rng.normal(size=(400, 30)), 10, 10, 0),
        "tiny_scale": (1e-8 * rng.normal(size=(400, 30)), 10, 10, 0),
        "int_dtype": (rng.integers(-5, 5, size=(150, 20)), 6, 10, 0),
        "single_draw": (low, 20, 1, 7),
        # several scales, or offsets large against a column's own spread: the QR route
        # is kept while the smallest direction and the offset stay inside the guard ...
        "two_scale_1e-3": (_two_scale(rng, 1e-3), 20, 20, 0),
        "column_offset_10sd": (_two_scale(rng, 1e-3, offset=10), 20, 20, 0),
        # ... and refused past it, where the two reads would differ by more than rounding
        "two_scale_1e-6": (_two_scale(rng, 1e-6), 20, 20, 0),
        "two_scale_3e-8": (_two_scale(rng, 3e-8), 20, 20, 0),
        "two_scale_9e-9": (_two_scale(rng, 9e-9), 20, 20, 0),  # below the 1e-8 rank rule, kept by some draws
        "column_offset_300_at_1e-4": (_two_scale(rng, 1e-4, shift=300.0), 20, 20, 0),
        "column_offset_500_at_1e-7": (_two_scale(rng, 1e-7, shift=500.0), 20, 20, 0),
        # every column's mean within 1e3 of its own sd, but large against the small direction
        "cross_column_offset": (_two_scale(rng, 1 / 3000, offset=1000), 20, 20, 0),
    }


def _two_scale(rng, lo, offset=0.0, shift=0.0, rows=400):
    """10 unit columns and 20 at scale ``lo``; every column offset by ``offset`` of its own sd, the small ones also by ``shift``."""
    X = np.hstack([rng.normal(size=(rows, 10)), lo * rng.normal(size=(rows, 20))])
    X[:, 10:] += shift
    return X + offset * X.std(axis=0)


#: _span_cases where the QR route must be refused (the direct read runs, bit-identical)
_SPAN_REFUSED = {"two_scale_1e-6", "two_scale_3e-8", "two_scale_9e-9", "column_offset_300_at_1e-4",
                 "column_offset_500_at_1e-7", "cross_column_offset"}


@pytest.mark.parametrize("case", list(_span_cases()))
def test_random_span_msc_matches_the_direct_read(case):
    X, d, n, seed = _span_cases()[case]
    qr = su._compressed_overlap(np.asarray(X, dtype=float), d, n) is not None
    assert qr == (case not in _SPAN_REFUSED)  # which route runs
    ref = _ref_random_span_msc(X, d, n, seed)
    got = su.random_span_msc(X, d, n, seed)
    assert ref is not None and got is not None
    if qr:
        assert got == pytest.approx(ref, rel=1e-12, abs=0)
    else:
        assert got == ref


@pytest.mark.parametrize("case", ["offset_1e8", "constant", "one_row", "zero_rows", "narrow_draws"])
def test_random_span_msc_falls_back_to_the_direct_read(case):
    """Where the QR route would differ by more than rounding, or cost more, the direct read runs: bit-identical."""
    import warnings

    rng = np.random.default_rng(6)
    X, d = {"offset_1e8": (1e8 + rng.normal(size=(400, 30)), 10),
            "constant": (np.full((50, 30), 0.1), 5),
            "one_row": (rng.normal(size=(1, 30)), 5),
            "zero_rows": (np.zeros((0, 30)), 5),
            "narrow_draws": (rng.normal(size=(100, 90)), 1)}[case]  # 90 columns > 4 * 20 * 1
    assert su._compressed_overlap(X, d, 20) is None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert su.random_span_msc(X, d, 20) == _ref_random_span_msc(X, d, 20)


def test_random_span_msc_refusals_are_unchanged():
    X = np.random.default_rng(0).normal(size=(50, 8))
    assert su.random_span_msc(X, 0) is None and su.random_span_msc(X, -1) is None
    with pytest.raises(SpaceError, match="n_random must be >= 1; got 0"):
        su.random_span_msc(X, 3, 0)
    bad = X.copy()
    bad[3, 2] = np.nan
    with pytest.raises(np.linalg.LinAlgError):
        _ref_random_span_msc(bad, 3, 5)
    with pytest.raises(np.linalg.LinAlgError):
        su.random_span_msc(bad, 3, 5)


# --- read members: the members a corpus always defines -----------------------


def _gated(seed=0):
    """_planted plus g, undefined on 40 % of rows: it shares a's first private latent and holds one alone."""
    sp, z = _planted(seed)
    rng = np.random.default_rng(seed + 100)
    zg = rng.normal(size=(N, 1))
    X = _embed(rng, np.hstack([z["a"][:, :1], zg]), 4)
    gone = rng.random(N) < 0.4
    X[gone] = np.nan
    sp["g"] = _space("g", X)
    return sp, z, gone


def test_read_members_place_every_object_where_a_gated_member_is_undefined():
    sp, z, gone = _gated()
    bm = fit_block_map(sp, list(sp), np.arange(N))
    W = bm.concat(sp)
    plain, _ = su.block_subspaces(bm, W)
    assert np.isnan(plain["U"].scores(bm, W)[gone]).all()  # the problem: unique objects read g
    objs, info = su.block_subspaces(bm, W, read_members=["c", "a", "b"])
    assert info["read"] == ["a", "b", "c"] and info["not_read"] == ["g"] and "U:g" not in objs
    assert list(objs)[-1] == su.SHARED_ALL and objs["S"].reads == ["a", "b", "c"]
    for name in ("S", "U:a", "U:b", "U"):
        assert np.isfinite(objs[name].scores(bm, W)).all(), name
    # g is masked, not read: changing its values moves nothing
    W2 = W.copy()
    W2[:, su.member_slices(bm)["g"]] = 7.0
    draws, _ = su.draw_subspaces(objs, bm, W, n=2)
    for name, o in {**objs, **draws}.items():
        if o.dim and name != su.SHARED_ALL:
            np.testing.assert_array_equal(o.scores(bm, W), o.scores(bm, W2), err_msg=name)
    # unique among the read members: a keeps the latent it shares with g alone
    assert su.span_overlap(objs["U:a"].scores(bm, W), z["a"])["msc"] > 0.99


def test_read_members_solve_s_at_their_stable_depth_and_keep_its_leading_columns():
    from psytwill.placement import k_prime

    sp, _, gone = _gated(1)
    bm = fit_block_map(sp, list(sp), np.arange(N))
    W = bm.concat(sp)
    S = su.shared_subspace(bm, read_members=["a", "b", "c"])
    depth = k_prime(bm, ["a", "b", "c"])["k_prime_stable"]
    assert S.place_k == depth >= S.n_block
    masked = W.copy()
    masked[:, su.member_slices(bm)["g"]] = np.nan
    np.testing.assert_allclose(S.raw_scores(bm, W), bm.scores_from_concat(masked, depth)[:, :S.n_block])
    # S:all reads g where a row has it: the block's own scores on complete rows
    every = su.block_subspaces(bm, W, read_members=["a", "b", "c"], basis=False)[0][su.SHARED_ALL]
    np.testing.assert_allclose(every.raw_scores(bm, W)[~gone], bm.scores_from_concat(W[~gone], S.n_block), atol=1e-10)
    # a row whose present read members cannot place that depth stays unplaced
    short = W.copy()
    short[0, su.member_slices(bm)["a"]] = np.nan
    short[0, su.member_slices(bm)["b"]] = np.nan
    assert np.isnan(S.raw_scores(bm, short)[0]).all() and np.isfinite(S.raw_scores(bm, short)[1:]).all()


def test_read_members_refusals():
    sp, _, _ = _gated(2)
    bm = fit_block_map(sp, list(sp), np.arange(N))
    W = bm.concat(sp)
    for bad, msg in ((["a"], ">= 2"), (["a", "a", "b"], "repeat"), (["a", "zzz"], "zzz")):
        with pytest.raises(SpaceError, match=msg):
            su.block_subspaces(bm, W, read_members=bad)
    with pytest.raises(SpaceError, match="absent from"):
        su.unique_subspaces(bm, W, read_members=["a", "g"], max_absent=0.2)
    with pytest.raises(SpaceError, match="place_k"):
        su.Subspace(name="S", kind="shared", reads=["a"], n_block=3, place_k=2)


def test_space_subspaces_read_members_round_trips_through_the_cli(tmp_path, capsys):
    table = _frames_table(tmp_path / "librispeech_audio_frames_features.parquet", "librispeech", 0)
    out, sub = tmp_path / "space", tmp_path / "sub"
    key = ["--key", "stimulus_id,time", "--window", "0.5"]
    assert main(["space", "fit", "--features", str(table), *key, "--groups-from-label", "--members", "a,b,c",
                 "--block", "T", "--fixed-k", "3", "--n-splits", "3", "--n-perm", "150", "--k-nn", "10",
                 "--eval-n", "0", "--seed", "0", "-o", str(out), "--stem", "T"]) == 0
    assert main(["space", "subspaces", "--like", str(out / "T.json"), "--read-members", "a,b", "--draws", "2",
                 "--n-random", "5", "-o", str(sub)]) == 0
    objs, doc = su.load_subspaces(sub / "T_subspaces.json")
    assert doc["schema_version"] == "1.2" and doc["read_members"] == ["a", "b"]
    assert objs["S"].place_k == doc["shared_place_k"] == objs["S@d001"].place_k and objs["S@d001"].reads == ["a", "b"]
    assert objs["S:all"].reads == ["a", "b", "c"] and not any(n.startswith("U:c") for n in objs)
    assert main(["space", "project", "--features", str(table), *key, "--space", str(out / "T.json"),
                 "--subspaces", str(sub / "T_subspaces.json"), "-o", str(tmp_path / "p.parquet")]) == 0
    p = pd.read_parquet(tmp_path / "p.parquet")
    assert {"S__000", "S:all__000", "U__000"} <= set(p.columns) and p.notna().all().all()
