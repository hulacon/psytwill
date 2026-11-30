"""`psytwill space fit` over several group tables (one per corpus).

A member must be stacked from every table that carries it. The silent
failure this pins: the first table holding a model won and the rest were
ignored, so a seven-corpus fit would have run on one corpus while its
manifest listed seven inputs.
"""

import json

import numpy as np
import pandas as pd
import pytest

from psytwill.cli import main

N_STIM, N_BINS, LATENT = 24, 6, 2
# the 0.2.x ridge criterion these tests were written for (`--criterion ridge`);
# the variance-kept default's CLI paths are tests/test_variance_kept.py's
FIT_ARGS = ["--members", "a,b", "--block", "T", "--k-schedule", "2,4", "--n-splits", "3",
            "--n-perm", "150", "--k-nn", "10", "--eval-n", "0", "--seed", "0", "--criterion", "ridge"]


def _table(path, corpus, rng, W):
    """Long-form frames table for one corpus on a 0.5 s bin-centre grid."""
    rows = []
    for s in range(N_STIM):
        sid = f"ext-{corpus}-{s:03d}"
        for b in range(N_BINS):
            z = rng.normal(size=LATENT)
            for model, w in W.items():
                x = z @ w + 0.05 * rng.normal(size=w.shape[1])
                for j, v in enumerate(x):
                    rows.append((sid, 0.25 + 0.5 * b, model, f"{model}_{j:02d}", float(v)))
    df = pd.DataFrame(rows, columns=["stimulus_id", "time", "model", "feature", "value"])
    df["value_str"] = pd.Series([None] * len(df), dtype="string")
    df["modality"] = "audio"
    df["extractor"] = "testx"
    df["extractor_version"] = "0.0"
    df.to_parquet(path, index=False)
    return path


@pytest.fixture
def two_corpora(tmp_path):
    rng = np.random.default_rng(0)
    W = {"a": rng.normal(size=(LATENT, 6)), "b": rng.normal(size=(LATENT, 3))}
    return [_table(tmp_path / f"{c}_audio_frames_features.parquet", c, rng, W)
            for c in ("librispeech", "musopen")]


def test_member_is_stacked_across_tables(two_corpora, tmp_path, capsys):
    out = tmp_path / "space"
    argv = ["space", "fit", "--features", *map(str, two_corpora), "--key", "stimulus_id,time",
            "--window", "0.5", "--groups-from-label", "--corpora-from-label",
            "-o", str(out), "--stem", "T_test", *FIT_ARGS]
    assert main(argv) == 0
    manifest = json.loads((out / "T_test.json").read_text())
    assert manifest["n_rows"] == 2 * N_STIM * N_BINS
    assert manifest["null_policy"]["gated_missing_detector"]["n_corpora"] == 2
    assert [p.split("/")[-1] for p in manifest["inputs"]] == [p.name for p in two_corpora]
    text = capsys.readouterr().out
    assert f"loaded a: {2 * N_STIM * N_BINS} rows x 6 features from 2 tables" in text


def test_per_corpus_fit_reports_each_corpus(two_corpora, tmp_path, capsys):
    out = tmp_path / "space"
    argv = ["space", "fit", "--features", *map(str, two_corpora), "--key", "stimulus_id,time",
            "--window", "0.5", "--groups-from-label", "--per-corpus",
            "-o", str(out), "--stem", "T_pc", *FIT_ARGS]
    assert main(argv) == 0
    manifest = json.loads((out / "T_pc.json").read_text())
    assert manifest["criterion"]["scope"] == "per_corpus"
    assert set(manifest["per_member"]["a"]["per_corpus"]) == {"librispeech", "musopen"}
    curve = pd.read_csv(out / "T_pc_curve.csv")
    assert set(curve["corpus"]) == {"all", "librispeech", "musopen"}
    text = capsys.readouterr().out
    assert "verdict over corpora" in text and "musopen" in text


def test_corpus_weights_flag_reaches_the_manifest(two_corpora, tmp_path):
    out = tmp_path / "space"
    argv = ["space", "fit", "--features", *map(str, two_corpora), "--key", "stimulus_id,time",
            "--window", "0.5", "--groups-from-label", "--per-corpus", "--corpus-weights", "equal",
            "-o", str(out), "--stem", "T_cw", *FIT_ARGS]
    assert main(argv) == 0
    manifest = json.loads((out / "T_cw.json").read_text())
    assert manifest["corpus_weights"]["scheme"] == "equal"
    assert set(manifest["corpus_weights"]["corpus_rows"]) == {"librispeech", "musopen"}


def test_tempered_weights_and_like_overrides(two_corpora, tmp_path, capsys):
    out = tmp_path / "space"
    base = ["space", "fit", "--features", *map(str, two_corpora), "--key", "stimulus_id,time",
            "--window", "0.5", "--groups-from-label", "-o", str(out)]
    assert main([*base, "--corpus-weights", "tempered", "--corpus-weight-exponent", "0.4",
                 "--stem", "T_tw", *FIT_ARGS]) == 0
    cw = json.loads((out / "T_tw.json").read_text())["corpus_weights"]
    assert cw["scheme"] == "tempered" and cw["exponent"] == 0.4
    assert abs(sum(cw["corpus_shares"].values()) - 1) < 1e-5
    like = ["space", "fit", "--like", str(out / "T_tw.json"), "-o", str(out), "--no-criterion"]
    assert main([*like, "--stem", "T_tw_same"]) == 0  # the source's scheme and exponent
    assert json.loads((out / "T_tw_same.json").read_text())["corpus_weights"]["exponent"] == 0.4
    assert main([*like, "--corpus-weights", "natural", "--stem", "T_nat"]) == 0  # a diagnostic arm
    assert json.loads((out / "T_nat.json").read_text())["corpus_weights"] is None
    assert main([*base, "--corpus-weight-exponent", "0.4", "--stem", "T_bad", *FIT_ARGS]) == 1
    assert "add --corpus-weights tempered" in capsys.readouterr().err


def test_single_table_output_is_unchanged(two_corpora, tmp_path, capsys):
    out = tmp_path / "space"
    argv = ["space", "fit", "--features", str(two_corpora[0]), "--key", "stimulus_id,time",
            "--window", "0.5", "--groups-from-label", "-o", str(out), "--stem", "T_one", *FIT_ARGS]
    assert main(argv) == 0
    manifest = json.loads((out / "T_one.json").read_text())
    assert manifest["n_rows"] == N_STIM * N_BINS
    assert "from 1 tables" not in capsys.readouterr().out


def test_same_stimulus_in_two_tables_is_refused(two_corpora, tmp_path, capsys):
    dup = tmp_path / "dup.parquet"
    pd.read_parquet(two_corpora[0]).to_parquet(dup, index=False)
    out = tmp_path / "space"
    argv = ["space", "fit", "--features", str(two_corpora[0]), str(dup), "--key", "stimulus_id,time",
            "--window", "0.5", "-o", str(out), "--stem", "T_dup", *FIT_ARGS]
    assert main(argv) == 1
    assert "more than one table" in capsys.readouterr().err


def _with_trailing_nulls(path, nulls):
    """Blank member b's last bin in every stimulus; optionally declare it."""
    df = pd.read_parquet(path)
    last = (df["model"] == "b") & (df["time"] == 0.25 + 0.5 * (N_BINS - 1))
    df.loc[last, "value"] = np.nan
    df.to_parquet(path, index=False)
    if nulls is not None:
        meta = {"schema_version": "1.1", "table": "features", "models": ["a", "b"],
                "model_nulls": {"a": {}, "b": nulls}}
        path.with_suffix(".meta.json").write_text(json.dumps(meta))
    return path


def test_undeclared_nan_refuses_the_fit(two_corpora, tmp_path, capsys):
    table = _with_trailing_nulls(two_corpora[0], None)
    argv = ["space", "fit", "--features", str(table), "--key", "stimulus_id,time",
            "--window", "0.5", "-o", str(tmp_path / "space"), "--stem", "T_ref", *FIT_ARGS]
    with pytest.warns(UserWarning, match="no sidecar"):
        assert main(argv) == 1
    assert "no Contract B `nulls` entry" in capsys.readouterr().err


def test_declared_undefinable_rows_are_dropped(two_corpora, tmp_path, capsys):
    pos = {"means": "undefinable", "when": "trailing window"}
    tables = [_with_trailing_nulls(p, {"b_00": pos, "b_01": pos, "b_02": pos}) for p in two_corpora]
    out = tmp_path / "space"
    argv = ["space", "fit", "--features", *map(str, tables), "--key", "stimulus_id,time",
            "--window", "0.5", "--groups-from-label", "-o", str(out), "--stem", "T_def", *FIT_ARGS]
    assert main(argv) == 0
    manifest = json.loads((out / "T_def.json").read_text())
    assert manifest["n_rows"] == 2 * N_STIM * (N_BINS - 1)
    assert manifest["per_member"]["b"]["undefinable_rows_dropped"] == 2 * N_STIM
    assert "b: 48 undefinable row(s) dropped" in capsys.readouterr().out


def test_tables_that_disagree_on_nulls_are_refused(two_corpora, tmp_path, capsys):
    pos = {"means": "undefinable", "when": "trailing window"}
    _with_trailing_nulls(two_corpora[0], {"b_00": pos, "b_01": pos, "b_02": pos})
    _with_trailing_nulls(two_corpora[1], {"b_00": pos})
    argv = ["space", "fit", "--features", *map(str, two_corpora), "--key", "stimulus_id,time",
            "--window", "0.5", "-o", str(tmp_path / "space"), "--stem", "T_dis", *FIT_ARGS]
    assert main(argv) == 1
    assert "different `nulls` declarations" in capsys.readouterr().err


# --------------------------------------------------------------------------
# member splits (DECIDED 2026-09-24): faces -> faces_extent + faces_layout
# --------------------------------------------------------------------------

FACE_COLS = ["faces_center_dist", "faces_count", "faces_max_area", "faces_mutual_dist",
             "faces_total_area"]


@pytest.fixture
def faces_table(tmp_path):
    """An image table holding `faces` and `llstat`, with faces' configuration
    columns undefined (declared) where the image has too few faces."""
    rng = np.random.default_rng(1)
    n = 240
    count = rng.choice([0, 1, 2, 3], size=n, p=[0.3, 0.3, 0.25, 0.15])
    z = rng.normal(size=(n, 2))
    vals = {
        "faces_count": count.astype(float),
        "faces_max_area": z[:, 0] + 0.1 * rng.normal(size=n),
        "faces_total_area": z[:, 0] + 0.3 * count + 0.1 * rng.normal(size=n),
        "faces_center_dist": np.where(count >= 1, z[:, 1] + 0.1 * rng.normal(size=n), np.nan),
        "faces_mutual_dist": np.where(count >= 2, z[:, 1] + 0.2 * rng.normal(size=n), np.nan),
    }
    ll = z @ rng.normal(size=(2, 4)) + 0.05 * rng.normal(size=(n, 4))
    rows = []
    for i in range(n):
        sid = f"img{i:04d}"
        for c in FACE_COLS:
            rows.append((sid, "faces", c, float(vals[c][i])))
        for j in range(4):
            rows.append((sid, "llstat", f"llstat_{j:02d}", float(ll[i, j])))
    df = pd.DataFrame(rows, columns=["stimulus_id", "model", "feature", "value"])
    df["value_str"] = pd.Series([None] * len(df), dtype="string")
    df["modality"] = "visual"
    df["extractor"] = "viz2psy"
    df["extractor_version"] = "0.0"
    path = tmp_path / "img_features.parquet"
    df.to_parquet(path, index=False)
    undef = {"means": "undefined", "when": "too few faces"}
    meta = {"schema_version": "1.1", "table": "features", "models": ["faces", "llstat"],
            "model_nulls": {"faces": {"faces_center_dist": undef, "faces_mutual_dist": undef},
                            "llstat": {}}}
    path.with_suffix(".meta.json").write_text(json.dumps(meta))
    return path, int((count >= 2).sum()), n


SPLIT_ARGS = ["--block", "V", "--k-schedule", "2,4", "--n-splits", "3", "--n-perm", "150",
              "--k-nn", "10", "--eval-n", "0", "--seed", "0", "--criterion", "ridge"]


def test_block_default_splits_faces(faces_table, tmp_path, capsys):
    path, n_layout, n = faces_table
    out = tmp_path / "space"
    argv = ["space", "fit", "--features", str(path), "-o", str(out), "--stem", "V_split", *SPLIT_ARGS]
    main(argv)
    manifest = json.loads((out / "V_split.json").read_text())
    assert manifest["members"] == ["faces_extent", "faces_layout", "llstat"]
    assert manifest["member_sources"] == {"faces_extent": "faces", "faces_layout": "faces"}
    assert manifest["member_features"]["faces_extent"] == ["faces_count", "faces_max_area",
                                                           "faces_total_area"]
    assert manifest["member_features"]["faces_layout"] == ["faces_center_dist", "faces_mutual_dist"]
    pm = manifest["per_member"]
    # "absent unless complete" now costs only the gated columns
    assert pm["faces_extent"]["rows_present"] == n
    assert pm["faces_layout"]["rows_present"] == n_layout
    assert pm["faces_extent"]["masked_columns"] == []
    assert pm["faces_layout"]["masked_columns"] == ["faces_center_dist", "faces_mutual_dist"]
    assert "loaded faces_layout: 240 rows x 2 features (split from faces)" in capsys.readouterr().out


def test_explicit_model_member_loads_whole(faces_table, tmp_path):
    path, n_layout, _ = faces_table
    out = tmp_path / "space"
    argv = ["space", "fit", "--features", str(path), "--members", "faces,llstat",
            "-o", str(out), "--stem", "V_whole", *SPLIT_ARGS]
    main(argv)
    manifest = json.loads((out / "V_whole.json").read_text())
    assert manifest["members"] == ["faces", "llstat"]
    assert manifest["member_sources"] == {}
    assert len(manifest["member_features"]["faces"]) == 5
    assert manifest["per_member"]["faces"]["rows_present"] == n_layout


def test_split_fit_projects(faces_table, tmp_path):
    path, _, n = faces_table
    out = tmp_path / "space"
    main(["space", "fit", "--features", str(path), "-o", str(out), "--stem", "V_split", *SPLIT_ARGS])
    proj = tmp_path / "proj.parquet"
    assert main(["space", "project", "--space", str(out / "V_split.json"), "--features", str(path),
                 "-o", str(proj)]) == 0
    assert len(pd.read_parquet(proj)) == n


def test_manifest_reports_walk_top_and_captured_share(faces_table, tmp_path):
    path, _, _ = faces_table
    out = tmp_path / "space"
    main(["space", "fit", "--features", str(path), "-o", str(out), "--stem", "V_split", *SPLIT_ARGS])
    manifest = json.loads((out / "V_split.json").read_text())
    # concat_rank is the fold maps' full rank, not the chosen k (bug before 1.5)
    assert manifest["concat_rank"] == max(manifest["k_schedule"])
    assert manifest["space_schema_version"] == "1.25"
    for m, pm in manifest["per_member"].items():
        assert len(pm["block_captured_at_k_max"]) == 3
        assert all(0.0 <= c <= 1.0 + 1e-9 for c in pm["block_captured_at_k_max"])
        assert all(a <= b + 1e-9 for a, b in zip(pm["block_captured_at_k"], pm["block_captured_at_k_max"]))


def test_defer_members_flag_reaches_the_manifest(faces_table, tmp_path, capsys):
    path, _, _ = faces_table
    out = tmp_path / "space"
    main(["space", "fit", "--features", str(path), "-o", str(out), "--stem", "V_def",
          "--defer-members", "faces_layout", *SPLIT_ARGS])
    manifest = json.loads((out / "V_def.json").read_text())
    assert manifest["deferred_members"] == ["faces_layout"]


def test_exclude_rows_drops_exactly_the_listed_rows(two_corpora, tmp_path, capsys):
    """--exclude-rows removes single (stimulus, time) rows from every member, recorded in the manifest."""
    drop = pd.DataFrame({"stimulus_id": ["ext-librispeech-000", "ext-musopen-003", "ext-musopen-003"],
                         # the BINNED key (--window floors 0.25 -> 0.0); a string and floats compare as numbers
                         "time": ["0", 1.0, 2.5]})
    rows = tmp_path / "drop.csv"
    drop.to_csv(rows, index=False)
    out = tmp_path / "space"
    argv = ["space", "fit", "--features", *map(str, two_corpora), "--key", "stimulus_id,time",
            "--window", "0.5", "--groups-from-label", "--exclude-rows", str(rows),
            "-o", str(out), "--stem", "T_rows", *FIT_ARGS]
    assert main(argv) == 0
    manifest = json.loads((out / "T_rows.json").read_text())
    assert manifest["n_rows"] == 2 * N_STIM * N_BINS - 3
    assert manifest["n_excluded_rows"] == {"a": 3, "b": 3}
    assert manifest["exclude_rows_file"] == str(rows)

    proj = tmp_path / "proj.csv"
    assert main(["space", "project", "--features", *map(str, two_corpora), "--key", "stimulus_id,time",
                 "--window", "0.5", "--exclude-rows", str(rows), "--space", str(out / "T_rows.json"),
                 "-o", str(proj)]) == 0
    got = pd.read_csv(proj)
    assert len(got) == 2 * N_STIM * N_BINS - 3
    assert not ((got.stimulus_id == "ext-musopen-003") & (got.time == 1.0)).any()


def test_exclude_rows_without_the_key_columns_is_refused(two_corpora, tmp_path, capsys):
    rows = tmp_path / "drop.csv"
    pd.DataFrame({"stimulus_id": ["ext-librispeech-000"]}).to_csv(rows, index=False)
    argv = ["space", "fit", "--features", *map(str, two_corpora), "--key", "stimulus_id,time",
            "--window", "0.5", "--exclude-rows", str(rows),
            "-o", str(tmp_path / "space"), "--stem", "T_bad", *FIT_ARGS]
    assert main(argv) != 0
    assert "lacks key column(s) ['time']" in capsys.readouterr().err


def test_curve_rows_reach_disk_before_the_save(two_corpora, tmp_path, monkeypatch):
    import psytwill.space as space

    def boom(*a, **k):
        raise RuntimeError("allocation ended")

    monkeypatch.setattr(space, "save_fit", boom)
    out = tmp_path / "space"
    argv = ["space", "fit", "--features", *map(str, two_corpora), "--key", "stimulus_id,time",
            "--window", "0.5", "--groups-from-label", "--per-corpus",
            "-o", str(out), "--stem", "T_cut", *FIT_ARGS]
    with pytest.raises(RuntimeError, match="allocation ended"):
        main(argv)
    part = pd.read_csv(out / "T_cut_curve.partial.csv")
    assert set(part["corpus"]) == {"all", "librispeech", "musopen"}
    assert {"member", "k", "fold", "r2", "passed"} <= set(part.columns)


def test_partial_curve_is_removed_after_the_save(two_corpora, tmp_path):
    out = tmp_path / "space"
    argv = ["space", "fit", "--features", *map(str, two_corpora), "--key", "stimulus_id,time",
            "--window", "0.5", "--groups-from-label", "-o", str(out), "--stem", "T_ok", *FIT_ARGS]
    assert main(argv) == 0
    assert (out / "T_ok_curve.csv").exists()
    assert not (out / "T_ok_curve.partial.csv").exists()


def test_like_reproduces_the_fit_and_varies_only_the_scaling(two_corpora, tmp_path, capsys):
    out = tmp_path / "space"
    base = ["space", "fit", "--features", *map(str, two_corpora), "--key", "stimulus_id,time",
            "--window", "0.5", "--groups-from-label", "--corpora-from-label", "--per-corpus",
            "-o", str(out), "--stem", "P", *FIT_ARGS]
    assert main(base) == 0
    p = json.loads((out / "P.json").read_text())
    assert p["per_member"]["a"]["window_source"] == "undeclared" and p["per_member"]["a"]["window_sec"] is None
    # same settings, default scaling, no criterion: the map is the source fit's, bit for bit
    assert main(["space", "fit", "--like", str(out / "P.json"), "--no-criterion", "-o", str(out),
                 "--stem", "P_again"]) == 0
    again = json.loads((out / "P_again.json").read_text())
    assert again["k"] == p["k"] and again["inputs"] == p["inputs"] and again["n_rows"] == p["n_rows"]
    assert again["criterion"]["scope"] == "per_corpus" and again["grouped"] is True
    assert again["like"]["k"] == p["k"] and len(again["like"]["manifest_sha256"]) == 64
    a, b = np.load(out / "P.npz"), np.load(out / "P_again.npz")
    np.testing.assert_allclose(a["block_components"], b["block_components"], atol=1e-10)
    # the baseline: z-scored members, same everything else
    assert main(["space", "fit", "--like", str(out / "P.json"), "--member-scaling", "zscore",
                 "--no-criterion", "-o", str(out), "--stem", "B0"]) == 0
    b0 = json.loads((out / "B0.json").read_text())
    assert b0["member_scaling"] == "zscore" and b0["k"] == p["k"] and b0["fixed_k"] == p["k"]
    assert all(b0["per_member"][m]["whitened_rank"] == b0["per_member"][m]["dim"] for m in ("a", "b"))
    # the variance-weighted block: P's member directions, kept at their variance
    assert main(["space", "fit", "--like", str(out / "P.json"), "--member-scaling", "pcs",
                 "--no-criterion", "-o", str(out), "--stem", "P_pcs"]) == 0
    pcs = np.load(out / "P_pcs.npz")
    assert json.loads((out / "P_pcs.json").read_text())["member_scaling"] == "pcs"
    for m in ("a", "b"):
        np.testing.assert_allclose(pcs[f"w::{m}::components"], a[f"w::{m}::components"], atol=1e-10)
        np.testing.assert_allclose(pcs[f"w::{m}::eigenvalues"], 1.0 / a[f"w::{m}::scales"] ** 2, rtol=1e-8)
        np.testing.assert_array_equal(pcs[f"w::{m}::scales"], 1.0)
    # read-time views of one fit's scores
    cov, wht = tmp_path / "cov.csv", tmp_path / "wht.csv"
    proj = ["space", "project", "--features", *map(str, two_corpora), "--key", "stimulus_id,time",
            "--window", "0.5", "--space", str(out / "P.json")]
    assert main([*proj, "-o", str(cov)]) == 0
    assert main([*proj, "--view", "whitened", "-o", str(wht)]) == 0
    c, w = pd.read_csv(cov), pd.read_csv(wht)
    cols = [col for col in c.columns if col.startswith(p["block"] + "_")]
    np.testing.assert_allclose(w[cols].to_numpy(), c[cols].to_numpy() / np.sqrt(a["block_eigenvalues"][:len(cols)]),
                               rtol=1e-8)
    assert json.loads((tmp_path / "wht.meta.json").read_text())["view"] == "whitened"
    # a schedule walks the variant to its own k under the source's criterion
    assert main(["space", "fit", "--like", str(out / "P.json"), "--member-scaling", "zscore",
                 "--k-schedule", "1,2", "-o", str(out), "--stem", "B0_walk"]) == 0
    walk = json.loads((out / "B0_walk.json").read_text())
    assert walk["fixed_k"] is None and walk["like"]["k"] == p["k"]
    assert walk["criterion"]["scope"] == "per_corpus" and walk["grouped"] is True
    assert set(pd.read_csv(out / "B0_walk_curve.csv")["k"]) <= {1, 2, walk["concat_rank"]}
    capsys.readouterr()
    assert main(["space", "fit", "--like", str(out / "P.json"), "--k-schedule", "1", "--fixed-k", "1",
                 "-o", str(out)]) == 1
    assert "give one" in capsys.readouterr().err
    assert main(["space", "fit", "--like", str(out / "P.json"), "--k-schedule", "1", "--no-criterion",
                 "-o", str(out)]) == 1
    assert "drop --no-criterion" in capsys.readouterr().err
    # --like owns the inputs
    capsys.readouterr()
    assert main(["space", "fit", "--like", str(out / "P.json"), "--block", "X", "-o", str(out)]) == 1
    assert "--block" in capsys.readouterr().err


# --- chunked `space project` -------------------------------------------------


def _gate(path, model, nan_ids, absent_ids):
    """Rewrite one table: `model` all NaN on nan_ids (a gate that never opened), no rows on absent_ids."""
    df = pd.read_parquet(path)
    df.loc[(df.model == model) & df.stimulus_id.isin(nan_ids), "value"] = np.nan
    df = df[~((df.model == model) & df.stimulus_id.isin(absent_ids))]
    df.to_parquet(path, index=False)


@pytest.mark.parametrize("chunk", [1, 5])
def test_chunked_project_equals_whole(two_corpora, tmp_path, chunk):
    out = tmp_path / "space"
    assert main(["space", "fit", "--features", *map(str, two_corpora), "--key", "stimulus_id,time",
                 "--window", "0.5", "--groups-from-label", "-o", str(out), "--stem", "T_c", *FIT_ARGS]) == 0
    _gate(two_corpora[0], "b", ["ext-librispeech-000", "ext-librispeech-001"], ["ext-librispeech-002"])
    _gate(two_corpora[1], "b", [], ["ext-musopen-005", "ext-musopen-006"])
    common = ["space", "project", "--space", str(out / "T_c.json"), "--features", *map(str, two_corpora),
              "--key", "stimulus_id,time", "--window", "0.5"]
    assert main([*common, "-o", str(tmp_path / "whole.parquet")]) == 0
    assert main([*common, "--chunk-size", str(chunk), "-o", str(tmp_path / "chunked.parquet")]) == 0
    whole, chunked = pd.read_parquet(tmp_path / "whole.parquet"), pd.read_parquet(tmp_path / "chunked.parquet")
    # absent rows leave the inner alignment in both reads
    assert not whole.stimulus_id.isin(["ext-librispeech-002", "ext-musopen-005"]).any()
    pd.testing.assert_frame_equal(chunked, whole, check_exact=False, rtol=0, atol=1e-10)
    meta = json.loads((tmp_path / "chunked.meta.json").read_text())
    assert meta["chunk_size"] == chunk and meta["chunks"] == -(-2 * N_STIM // chunk)


def test_chunked_project_equals_whole_on_split_members(faces_table, tmp_path):
    path, _, _ = faces_table
    out = tmp_path / "space"
    main(["space", "fit", "--features", str(path), "-o", str(out), "--stem", "V_split", *SPLIT_ARGS])
    common = ["space", "project", "--space", str(out / "V_split.json"), "--features", str(path)]
    assert main([*common, "-o", str(tmp_path / "whole.parquet")]) == 0
    assert main([*common, "--chunk-size", "7", "-o", str(tmp_path / "chunked.parquet")]) == 0
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "chunked.parquet"),
                                  pd.read_parquet(tmp_path / "whole.parquet"),
                                  check_exact=False, rtol=0, atol=1e-10)


def test_project_k_writes_the_leading_components_and_records_both_ks(two_corpora, tmp_path, capsys):
    from psytwill.relate import read_scores

    out = tmp_path / "space"
    assert main(["space", "fit", "--features", *map(str, two_corpora), "--key", "stimulus_id,time",
                 "--window", "0.5", "--groups-from-label", "-o", str(out), "--stem", "T_k", *FIT_ARGS]) == 0
    k_fit = json.loads((out / "T_k.json").read_text())["k"]
    assert k_fit > 1
    common = ["space", "project", "--space", str(out / "T_k.json"), "--features", *map(str, two_corpora),
              "--key", "stimulus_id,time", "--window", "0.5"]
    assert main([*common, "-o", str(tmp_path / "full.parquet")]) == 0
    assert main([*common, "--k", "1", "-o", str(tmp_path / "k1.parquet")]) == 0
    full, k1 = pd.read_parquet(tmp_path / "full.parquet"), pd.read_parquet(tmp_path / "k1.parquet")
    assert list(k1.columns) == ["stimulus_id", "time", "T_000"]
    pd.testing.assert_frame_equal(k1, full[["stimulus_id", "time", "T_000"]], check_exact=False, rtol=0, atol=1e-10)
    meta = json.loads((tmp_path / "k1.meta.json").read_text())
    assert meta["k"] == 1 and meta["fit_k"] == k_fit
    assert "fit_k" not in json.loads((tmp_path / "full.meta.json").read_text())
    assert read_scores(tmp_path / "k1.parquet").columns == ["T_000"]  # the sidecar k is the columns written
    capsys.readouterr()
    assert main([*common, "--k", str(k_fit + 1), "-o", str(tmp_path / "bad.parquet")]) == 1
    assert "can only drop components" in capsys.readouterr().err
    assert not (tmp_path / "bad.parquet").exists()


# --- leave-one-member-out (outside targets) ---------------------------------


def test_leave_out_scores_the_member_against_the_block_without_it(two_corpora, tmp_path, capsys):
    out = tmp_path / "space"
    assert main(["space", "fit", "--features", *map(str, two_corpora), "--key", "stimulus_id,time",
                 "--window", "0.5", "--groups-from-label", "--corpora-from-label", "--per-corpus",
                 "-o", str(out), "--stem", "P", *FIT_ARGS]) == 0
    p = json.loads((out / "P.json").read_text())
    capsys.readouterr()
    assert main(["space", "fit", "--like", str(out / "P.json"), "--leave-out", "b", "-o", str(out),
                 "--stem", "P_minus_b"]) == 0
    lo = json.loads((out / "P_minus_b.json").read_text())
    assert lo["members"] == ["a"] and lo["outside_targets"] == ["b"]
    assert lo["k"] == p["k"] and lo["fixed_k"] == p["k"] and lo["n_rows"] == p["n_rows"]
    assert lo["like"]["left_out"] == ["b"]
    pt = lo["per_target"]["b"]
    assert set(pt["per_corpus"]) == {"librispeech", "musopen"} and pt["covered_at_k"] in (True, False)
    assert "TARGET b" in capsys.readouterr().out
    # the same thing spelled out: a block of the other members, the member as a target
    assert main(["space", "fit", "--features", *map(str, two_corpora), "--key", "stimulus_id,time",
                 "--window", "0.5", "--groups-from-label", "--corpora-from-label", "--per-corpus",
                 "--members", "a", "--targets", "b", "--fixed-k", str(p["k"]), "-o", str(out),
                 "--stem", "A_plus_b", *[x for x in FIT_ARGS if x not in ("--members", "a,b")]]) == 0
    spelled = json.loads((out / "A_plus_b.json").read_text())
    assert spelled["per_target"]["b"]["per_corpus"] == pt["per_corpus"]


def test_leave_out_is_refused_without_like_or_for_a_non_member(two_corpora, tmp_path, capsys):
    out = tmp_path / "space"
    assert main(["space", "fit", "--features", *map(str, two_corpora), "--key", "stimulus_id,time",
                 "--window", "0.5", "--groups-from-label", "-o", str(out), "--stem", "P", *FIT_ARGS]) == 0
    assert main(["space", "fit", "--like", str(out / "P.json"), "--leave-out", "zz", "-o", str(out)]) != 0
    assert "not members" in capsys.readouterr().err
    assert main(["space", "fit", "--like", str(out / "P.json"), "--leave-out", "a,b", "-o", str(out)]) != 0
    assert main(["space", "fit", "--features", str(two_corpora[0]), "--key", "stimulus_id,time",
                 "--window", "0.5", "--leave-out", "a", "-o", str(out), *FIT_ARGS]) != 0


def test_like_can_add_per_corpus_scoring_to_a_pooled_source_at_its_k(two_corpora, tmp_path, capsys):
    out = tmp_path / "space"
    assert main(["space", "fit", "--features", *map(str, two_corpora), "--key", "stimulus_id,time",
                 "--window", "0.5", "--groups-from-label", "-o", str(out), "--stem", "P", *FIT_ARGS]) == 0
    p = json.loads((out / "P.json").read_text())
    assert p["criterion"]["scope"] == "pooled"
    assert main(["space", "fit", "--like", str(out / "P.json"), "--per-corpus", "--leave-out", "b",
                 "-o", str(out), "--stem", "P_pc_minus_b"]) == 0
    m = json.loads((out / "P_pc_minus_b.json").read_text())
    assert m["k"] == p["k"] and m["criterion"]["scope"] == "per_corpus" and m["like"]["added_per_corpus"]
    assert set(m["per_target"]["b"]["per_corpus"]) == {"librispeech", "musopen"}
    assert set(m["per_member"]["a"]["per_corpus"]) == {"librispeech", "musopen"}
    # it is a read at the source's k, never a walk
    assert main(["space", "fit", "--like", str(out / "P.json"), "--per-corpus", "--k-schedule", "2,4",
                 "-o", str(out), "--stem", "nope"]) != 0
    assert "cannot choose k" in capsys.readouterr().err


# --- targets from their own tables, never narrowing the block (schema 1.19) ---


def test_target_features_with_like_keep_the_block_rows(two_corpora, tmp_path, capsys):
    """A candidate extracted on one corpus of a two-corpus block: with --target-features
    and --target-rows block it is scored on its own rows against the unchanged block."""
    members, cand = [], tmp_path / "cand_features.parquet"
    for path in two_corpora:
        df = pd.read_parquet(path)
        m = tmp_path / f"members_{path.name}"
        df[df["model"] == "a"].to_parquet(m, index=False)
        members.append(m)
        if "librispeech" in path.name:
            df[df["model"] == "b"].to_parquet(cand, index=False)
    out = tmp_path / "space"
    fit_args = [x for x in FIT_ARGS if x not in ("--members", "a,b")]
    assert main(["space", "fit", "--features", *map(str, members), "--key", "stimulus_id,time",
                 "--window", "0.5", "--groups-from-label", "--corpora-from-label", "--per-corpus",
                 "--members", "a", "-o", str(out), "--stem", "P", *fit_args]) == 0
    p = json.loads((out / "P.json").read_text())
    assert p["n_rows"] == 2 * N_STIM * N_BINS
    like = ["space", "fit", "--like", str(out / "P.json"), "--target-features", str(cand),
            "--targets", "b", "-o", str(out)]
    assert main([*like, "--target-rows", "block", "--stem", "P_b"]) == 0
    got = json.loads((out / "P_b.json").read_text())
    assert got["n_rows"] == p["n_rows"] and got["k"] == p["k"] and got["members"] == ["a"]
    assert got["inputs"] == p["inputs"] and got["target_inputs"] == [str(cand)]
    assert got["target_rows"] == {"mode": "block", "rows_absent": {"b": N_STIM * N_BINS}}
    pt = got["per_target"]["b"]
    assert pt["rows_present"] == N_STIM * N_BINS
    assert np.allclose(got["block_eigenvalues"], p["block_eigenvalues"])
    # the default narrows the fit to the candidate's corpus
    assert main([*like, "--stem", "P_b_narrow"]) == 0
    assert json.loads((out / "P_b_narrow.json").read_text())["n_rows"] == N_STIM * N_BINS
    capsys.readouterr()
    assert main(["space", "fit", "--like", str(out / "P.json"), "--target-features", str(cand),
                 "-o", str(out)]) != 0
    assert "name them with --targets" in capsys.readouterr().err


def test_target_features_table_never_feeds_a_member(two_corpora, tmp_path, capsys):
    """A target table that also carries a member's model (a whole extraction of
    one corpus) is read for the targets alone: the member keeps its own rows."""
    members = []
    for path in two_corpora:
        df = pd.read_parquet(path)
        m = tmp_path / f"members_{path.name}"
        df[df["model"] == "a"].to_parquet(m, index=False)
        members.append(m)
    cand = two_corpora[0]  # holds a AND b for the first corpus
    out = tmp_path / "space"
    fit_args = [x for x in FIT_ARGS if x not in ("--members", "a,b")]
    assert main(["space", "fit", "--features", *map(str, members), "--key", "stimulus_id,time",
                 "--window", "0.5", "--members", "a", "-o", str(out), "--stem", "P", *fit_args]) == 0
    p = json.loads((out / "P.json").read_text())
    assert main(["space", "fit", "--like", str(out / "P.json"), "--target-features", str(cand),
                 "--targets", "b", "--target-rows", "block", "-o", str(out), "--stem", "P_b"]) == 0
    got = json.loads((out / "P_b.json").read_text())
    assert got["n_rows"] == p["n_rows"] == 2 * N_STIM * N_BINS
    assert np.allclose(got["block_eigenvalues"], p["block_eigenvalues"])
    assert got["per_target"]["b"]["rows_present"] == N_STIM * N_BINS


def test_project_meta_names_the_fit_by_an_absolute_path(two_corpora, tmp_path, monkeypatch):
    """A relative --space is recorded resolved, so `space view apply` run from
    another directory still finds the fit."""
    out = tmp_path / "space"
    assert main(["space", "fit", "--features", *map(str, two_corpora), "--key", "stimulus_id,time",
                 "--window", "0.5", "-o", str(out), "--stem", "T_r", *FIT_ARGS]) == 0
    monkeypatch.chdir(tmp_path)
    assert main(["space", "project", "--space", "space/T_r.json", "--features", *map(str, two_corpora),
                 "--key", "stimulus_id,time", "--window", "0.5", "-o", "scores.parquet"]) == 0
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.chdir(other)
    assert main(["space", "view", "apply", "--scores", str(tmp_path / "scores.parquet"), "--name", "s",
                 "--as-stored", "-o", "view.parquet"]) == 0


def test_project_refuses_a_chunk_size_below_one(two_corpora, tmp_path, capsys):
    out = tmp_path / "space"
    assert main(["space", "fit", "--features", *map(str, two_corpora), "--key", "stimulus_id,time",
                 "--window", "0.5", "-o", str(out), "--stem", "T_n", *FIT_ARGS]) == 0
    capsys.readouterr()
    assert main(["space", "project", "--space", str(out / "T_n.json"), "--features", *map(str, two_corpora),
                 "--key", "stimulus_id,time", "--window", "0.5", "--chunk-size", "-1",
                 "-o", str(tmp_path / "s.parquet")]) == 1
    assert "--chunk-size" in capsys.readouterr().err
    assert not (tmp_path / "s.parquet").exists()


def test_view_apply_from_a_views_file_refuses_inline_view_settings(two_corpora, tmp_path, capsys):
    out = tmp_path / "space"
    assert main(["space", "fit", "--features", *map(str, two_corpora), "--key", "stimulus_id,time",
                 "--window", "0.5", "-o", str(out), "--stem", "T_v", *FIT_ARGS]) == 0
    assert main(["space", "project", "--space", str(out / "T_v.json"), "--features", *map(str, two_corpora),
                 "--key", "stimulus_id,time", "--window", "0.5", "-o", str(tmp_path / "s.parquet")]) == 0
    assert main(["space", "view", "add", "--space", str(out / "T_v.json"), "--name", "s", "--as-stored"]) == 0
    views = out / "T_v.views.json"
    assert views.exists()
    base = ["space", "view", "apply", "--scores", str(tmp_path / "s.parquet"), "--views", str(views),
            "--name", "s", "-o", str(tmp_path / "v.parquet")]
    for extra in (["--k", "1"], ["--flag", "x"], ["--note", "x"], ["--source", "declared"]):
        capsys.readouterr()
        assert main([*base, *extra]) == 1, extra
        assert "--views reads the named view" in capsys.readouterr().err
    assert main(base) == 0


def test_stacked_column_mismatch_names_the_right_tables_on_a_slice(two_corpora, tmp_path):
    """On a slice read a table with no rows is skipped; the refusal must still
    name the two tables whose columns disagree."""
    import argparse

    from psytwill.cli import _space_load
    from psytwill.exceptions import SpaceError

    df = pd.read_parquet(two_corpora[1])
    df = df[(df["model"] == "a") & (df["feature"] != "a_05")].copy()
    df["stimulus_id"] = df["stimulus_id"].str.replace("ext-musopen-", "ext-other-", regex=False)
    third = tmp_path / "other_audio_frames_features.parquet"
    df.to_parquet(third, index=False)
    ids = {f"ext-{c}-{s:03d}" for c in ("musopen", "other") for s in range(N_STIM)}
    ns = argparse.Namespace(features=[*map(str, two_corpora), str(third)], key="stimulus_id,time", window=0.5,
                            exclude_ids=None, exclude_rows=None, include_ids=ids)
    with pytest.raises(SpaceError) as e:
        _space_load(ns, members=["a"], partial_features={"a": [f"a_{j:02d}" for j in range(6)]}, verbose=False)
    msg = str(e.value)
    assert f"5 feature columns in {third}" in msg and f"6 in {two_corpora[1]}" in msg


def test_project_takes_no_groups_from_label(two_corpora, tmp_path):
    """Folds are a fit's; `space project` would ignore the flag, so it does not take it."""
    with pytest.raises(SystemExit) as e:
        main(["space", "project", "--space", str(tmp_path / "T.json"), "--features", str(two_corpora[0]),
              "--groups-from-label", "-o", str(tmp_path / "s.parquet")])
    assert e.value.code == 2


def test_cli_missing_member_refusal_lists_only_member_tables(two_corpora, tmp_path, capsys):
    """A member found only in a --target-features table is not listed as available."""
    members = []
    for path in two_corpora:
        df = pd.read_parquet(path)
        m = tmp_path / f"members_{path.name}"
        df[df["model"] == "a"].to_parquet(m, index=False)
        members.append(m)
    cand = pd.read_parquet(two_corpora[0])
    cand = pd.concat([cand, cand[cand["model"] == "b"].assign(model="c")])
    cp = tmp_path / "cand.parquet"
    cand.to_parquet(cp, index=False)
    fit_args = [x for x in FIT_ARGS if x not in ("--members", "a,b")]
    assert main(["space", "fit", "--features", *map(str, members), "--target-features", str(cp),
                 "--targets", "c", "--key", "stimulus_id,time", "--window", "0.5", "--members", "a,b",
                 "-o", str(tmp_path / "space"), "--stem", "P", *fit_args]) == 1
    err = capsys.readouterr().err
    assert "member(s) ['b'] not in the given tables; available ['a']" in err


def _space_load_without_memo(monkeypatch):
    """Make every `_space_load` call read its tables and exclusion files afresh (no shared memo)."""
    import psytwill.cli as cli

    real = cli._space_load

    def fresh(*a, memo=None, **kw):
        return real(*a, **kw)

    monkeypatch.setattr(cli, "_space_load", fresh)
    return real


def test_chunked_project_reads_models_and_exclusions_once_with_identical_output(two_corpora, tmp_path,
                                                                                 monkeypatch):
    import psytwill.cli as cli
    import psytwill.store as store

    out = tmp_path / "space"
    assert main(["space", "fit", "--features", *map(str, two_corpora), "--key", "stimulus_id,time",
                 "--window", "0.5", "--groups-from-label", "-o", str(out), "--stem", "T_m", *FIT_ARGS]) == 0
    _gate(two_corpora[0], "b", ["ext-librispeech-000"], ["ext-librispeech-002"])
    # binned keys (window 0.5 floors time), numeric values written as ints and floats
    pd.DataFrame({"stimulus_id": ["ext-librispeech-004", "ext-librispeech-004", "ext-musopen-010", "nope"],
                  "time": [0, 1.5, 2.0, 0.0]}).to_csv(tmp_path / "rows.csv", index=False)
    (tmp_path / "ids.txt").write_text("ext-musopen-001\n\n  ext-librispeech-007 \n")
    common = ["space", "project", "--space", str(out / "T_m.json"), "--features", *map(str, two_corpora),
              "--key", "stimulus_id,time", "--window", "0.5", "--exclude-rows", str(tmp_path / "rows.csv"),
              "--exclude-ids", str(tmp_path / "ids.txt")]
    calls = {"distinct": [], "rows": 0}
    real_distinct, real_rows = store.distinct_values, cli._exclude_rows

    def counting_distinct(path, column):
        calls["distinct"].append(column)
        return real_distinct(path, column)

    def counting_rows(*a, **kw):
        calls["rows"] += 1
        return real_rows(*a, **kw)

    monkeypatch.setattr(store, "distinct_values", counting_distinct)
    monkeypatch.setattr(cli, "_exclude_rows", counting_rows)
    for chunk in (1, 7, 1000):
        calls["distinct"].clear()
        calls["rows"] = 0
        assert main([*common, "--chunk-size", str(chunk), "-o", str(tmp_path / f"memo{chunk}.parquet")]) == 0
        assert calls["distinct"].count("model") == len(two_corpora) and calls["rows"] == 1
    _space_load_without_memo(monkeypatch)
    for chunk in (1, 7, 1000):
        assert main([*common, "--chunk-size", str(chunk), "-o", str(tmp_path / f"fresh{chunk}.parquet")]) == 0
        assert (tmp_path / f"memo{chunk}.parquet").read_bytes() == (tmp_path / f"fresh{chunk}.parquet").read_bytes()
        assert (tmp_path / f"memo{chunk}.meta.json").read_text() == (tmp_path / f"fresh{chunk}.meta.json").read_text()
    got = pd.read_parquet(tmp_path / "memo7.parquet")
    assert not got.stimulus_id.isin(["ext-musopen-001", "ext-librispeech-007", "ext-librispeech-002"]).any()
    assert not ((got.stimulus_id == "ext-librispeech-004") & got.time.isin(["0.0", "1.5"])).any()
    assert ((got.stimulus_id == "ext-librispeech-004") & (got.time == "0.5")).any()


def _sidecar(path, models, nulls=None, labels=None):
    """A minimal features sidecar beside ``path``: models, their nulls and (optionally) labels."""
    from psytwill.features import FEATURES_SCHEMA_VERSION

    meta = {"schema_version": FEATURES_SCHEMA_VERSION, "models": list(models),
            "model_nulls": nulls or {m: None for m in models}}
    if labels is not None:
        meta["model_labels"] = labels
        meta["model_labels_from"] = {m: {"path": str(path), "created_at": "2020-01-01T00:00:00"} for m in labels}
    path.with_suffix(".meta.json").write_text(json.dumps(meta))


def test_chunked_project_parses_each_sidecar_as_often_as_a_whole_read(two_corpora, tmp_path, monkeypatch):
    import collections
    from pathlib import Path

    import psytwill.features as features

    out = tmp_path / "space"
    assert main(["space", "fit", "--features", *map(str, two_corpora), "--key", "stimulus_id,time",
                 "--window", "0.5", "--groups-from-label", "-o", str(out), "--stem", "T_s", *FIT_ARGS]) == 0
    _gate(two_corpora[0], "b", ["ext-librispeech-000"], ["ext-librispeech-002"])
    for p in two_corpora:
        _sidecar(p, ["a", "b"])
    common = ["space", "project", "--space", str(out / "T_s.json"), "--features", *map(str, two_corpora),
              "--key", "stimulus_id,time", "--window", "0.5"]
    parses = collections.Counter()
    real_meta = features._table_meta

    def counting_meta(meta_path):
        parses[Path(meta_path).name] += 1
        return real_meta(meta_path)

    monkeypatch.setattr(features, "_table_meta", counting_meta)
    assert main([*common, "-o", str(tmp_path / "whole.parquet")]) == 0
    whole = dict(parses)
    assert set(whole) == {p.with_suffix(".meta.json").name for p in two_corpora}
    for chunk in (1, 7, 1000):
        parses.clear()
        assert main([*common, "--chunk-size", str(chunk), "-o", str(tmp_path / f"memo{chunk}.parquet")]) == 0
        assert dict(parses) == whole  # the chunk count does not multiply sidecar reads
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "memo7.parquet"),
                                  pd.read_parquet(tmp_path / "whole.parquet"),
                                  check_exact=False, rtol=0, atol=1e-10)
    _space_load_without_memo(monkeypatch)
    for chunk in (1, 7, 1000):
        assert main([*common, "--chunk-size", str(chunk), "-o", str(tmp_path / f"fresh{chunk}.parquet")]) == 0
        assert (tmp_path / f"memo{chunk}.parquet").read_bytes() == (tmp_path / f"fresh{chunk}.parquet").read_bytes()
        assert (tmp_path / f"memo{chunk}.meta.json").read_text() == (tmp_path / f"fresh{chunk}.meta.json").read_text()


def test_space_load_memo_reads_labels_and_checkpoints_once(two_corpora, monkeypatch):
    import argparse
    import collections

    import psytwill.features as features
    from psytwill.cli import _space_load

    labels = {m: {"default": {"interpretability": "latent", "derivation": "embedding"}} for m in ("a", "b")}
    for p in two_corpora:
        _sidecar(p, ["a", "b"], labels=labels)
    args = argparse.Namespace(features=[str(p) for p in two_corpora], key="stimulus_id,time", window=0.5,
                              exclude_ids=None, exclude_rows=None)
    calls = collections.Counter()
    for name in ("group_nulls", "group_labels", "group_checkpoints", "group_framing"):
        real = getattr(features, name)

        def counting(path, _real=real, _name=name):
            calls[_name] += 1
            return _real(path)

        monkeypatch.setattr(features, name, counting)
    fresh = _space_load(args, members=["a", "b"], verbose=False, want_labels=True)
    assert calls == {n: len(two_corpora) for n in ("group_nulls", "group_labels", "group_checkpoints",
                                                     "group_framing")}
    memo: dict = {}
    calls.clear()
    got = [_space_load(args, members=["a", "b"], verbose=False, want_labels=True, memo=memo) for _ in range(3)]
    assert calls == {n: len(two_corpora) for n in ("group_nulls", "group_labels", "group_checkpoints",
                                                     "group_framing")}
    for spaces, members, n_ex, rep in got:
        assert members == fresh[1] and n_ex == fresh[2]
        assert rep.nulls == fresh[3].nulls and rep.labels == fresh[3].labels == labels
        assert rep.checkpoints == fresh[3].checkpoints and rep.label_sources == fresh[3].label_sources
        for m in members:
            assert spaces[m].labels == fresh[0][m].labels
            np.testing.assert_array_equal(spaces[m].X, fresh[0][m].X)


def _ref_duplicate_labels(labels):
    # the pre-Counter form of the duplicate-label message
    return sorted({lab for lab in labels if labels.count(lab) > 1})[:5]


@pytest.mark.parametrize("shared", [1, 3, N_STIM])
def test_space_load_duplicate_label_error_is_unchanged(two_corpora, tmp_path, shared):
    import argparse

    from psytwill.cli import _space_load
    from psytwill.exceptions import SpaceError

    # a second table re-holding `shared` stimuli of the first (the same stimulus extracted twice)
    df = pd.read_parquet(two_corpora[0])
    ids = sorted(df.stimulus_id.unique())[-shared:]
    dup_path = tmp_path / "dup_audio_frames_features.parquet"
    df[df.stimulus_id.isin(ids)].to_parquet(dup_path, index=False)
    tables = [str(two_corpora[0]), str(two_corpora[1]), str(dup_path)]

    def ns(paths):
        return argparse.Namespace(features=paths, key="stimulus_id,time", window=0.5, exclude_ids=None,
                                  exclude_rows=None)

    labels = []
    for p in tables:
        spaces, *_ = _space_load(ns([p]), members=["a"], verbose=False)
        labels += spaces["a"].labels
    n_dup = len(labels) - len(set(labels))
    assert n_dup == shared * N_BINS
    with pytest.raises(SpaceError) as exc:
        _space_load(ns(tables), members=["a"], verbose=False)
    assert str(exc.value) == (
        f"model 'a' has {n_dup} row label(s) present in more than one table "
        f"(e.g. {_ref_duplicate_labels(labels)}); each table must hold distinct stimuli")


def _ref_view_table(out, df, keys, Z, model, **to_parquet):
    """The whole-frame melt `space view apply` wrote before it streamed row groups."""
    from psytwill import __version__

    n, r = Z.shape
    w = max(3, len(str(r - 1)))
    kcols = {}
    for kc in keys:
        col = df[kc]
        if kc != "stimulus_id":
            try:
                col = pd.to_numeric(col)
            except (TypeError, ValueError):
                pass
        kcols[kc] = np.repeat(col.to_numpy(), r)
    long = pd.DataFrame(kcols)
    long["model"] = model
    long["feature"] = np.tile(np.array([f"{model}_{j:0{w}d}" for j in range(r)]), n)
    long["value"] = Z.reshape(-1)
    long["value_str"] = pd.Series([None] * len(long), dtype="string")
    long["modality"], long["extractor"], long["extractor_version"] = "space", "psytwill", __version__
    long.to_parquet(out, index=False, **to_parquet)


def _infer_string(value):
    """pandas' string-inference switch as a context; pandas releases without the switch infer
    strings always, so the off case is skipped there."""
    import contextlib

    try:
        return pd.option_context("future.infer_string", value)
    except (KeyError, AttributeError, pd.errors.OptionError):
        if value:
            return contextlib.nullcontext()
        pytest.skip("this pandas has no future.infer_string switch (strings are always inferred)")


def _view_keys(n, rng):
    return pd.DataFrame({
        "stimulus_id": [f"{i // 3:03d}" for i in range(n)],  # numeric-looking ids stay strings
        "time": [f"{0.5 * (i % 3)}" for i in range(n)],  # numeric key, parsed
        "voice": [["spk-a", "spk-b", None][i % 3] for i in range(n)],  # string key with a missing value
        "chunk_idx": [str(i % 4) for i in range(n)],  # integer key
    })


@pytest.mark.parametrize("n,r", [(0, 3), (1, 1), (5, 1), (5, 0), (13, 7), (40, 12)])
@pytest.mark.parametrize("block", [None, 1, 5, 7, 1000])
@pytest.mark.parametrize("infer_string", [True, False])  # False: pandas < 3's object-dtype strings
def test_view_table_streamed_is_the_whole_frame_file(tmp_path, monkeypatch, request, n, r, block, infer_string):
    import psytwill.cli as cli

    ctx = _infer_string(infer_string)
    ctx.__enter__()
    request.addfinalizer(lambda: ctx.__exit__(None, None, None))
    rng = np.random.default_rng(n * 100 + r)
    df = _view_keys(n, rng)
    Z = rng.normal(size=(n, r))
    if n > 2 and r:
        Z[1] = np.nan
        Z[2, 0] = np.inf
    keys = ["stimulus_id", "time", "voice", "chunk_idx"]
    if block is None:  # pyarrow's own default row group length on both sides
        ref_kw = {}
    else:
        monkeypatch.setattr(cli, "_VIEW_ROW_GROUP", block)
        ref_kw = {"row_group_size": block}
    _ref_view_table(tmp_path / "ref.parquet", df, keys, Z, "t_view_sim", **ref_kw)
    cli._write_view_table(tmp_path / "new.parquet", df, keys, Z, "t_view_sim")
    assert (tmp_path / "new.parquet").read_bytes() == (tmp_path / "ref.parquet").read_bytes()
    got, want = pd.read_parquet(tmp_path / "new.parquet"), pd.read_parquet(tmp_path / "ref.parquet")
    pd.testing.assert_frame_equal(got, want)
    if n * r:
        assert got.feature.iloc[:r].tolist() == [f"t_view_sim_{j:03d}" for j in range(r)]


def test_view_table_streamed_matches_across_default_row_groups(tmp_path):
    # more long rows than one default row group: same row groups, same bytes. This also guards
    # the assumption that _VIEW_ROW_GROUP is pyarrow's default row-group length (what a one-shot
    # to_parquet uses); if a pyarrow release changes that default, this fails with no code change.
    import pyarrow.parquet as pq

    from psytwill.cli import _VIEW_ROW_GROUP, _write_view_table

    n, r = 1500, 1000  # 1.5 M long rows
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"stimulus_id": [f"ext-x-{i:05d}" for i in range(n)]})
    Z = rng.normal(size=(n, r))
    _ref_view_table(tmp_path / "ref.parquet", df, ["stimulus_id"], Z, "big")
    _write_view_table(tmp_path / "new.parquet", df, ["stimulus_id"], Z, "big")
    assert pq.ParquetFile(tmp_path / "new.parquet").metadata.num_row_groups == -(-n * r // _VIEW_ROW_GROUP) == 2
    assert (tmp_path / "new.parquet").read_bytes() == (tmp_path / "ref.parquet").read_bytes()


@pytest.mark.parametrize("infer_string", [False, True])
@pytest.mark.parametrize("block", [1, 4, 9, 1000])
def test_view_table_object_key_with_an_all_none_block_is_the_whole_frame_file(tmp_path, monkeypatch,
                                                                                infer_string, block):
    # pandas < 3 (or future.infer_string off) holds string keys as object: a block whose
    # voice / stimulus_id values are all None must still take the whole column's Arrow type
    import pyarrow.parquet as pq

    import psytwill.cli as cli

    n, r = 12, 3
    rng = np.random.default_rng(7)
    with _infer_string(infer_string):
        df = pd.DataFrame({
            "stimulus_id": [None if 3 <= i < 9 else f"ext-x-{i:03d}" for i in range(n)],
            "voice": [None if 2 <= i < 10 else "spk-a" for i in range(n)],
            "time": [f"{0.5 * (i % 3)}" for i in range(n)],
        })
        keys = ["stimulus_id", "voice", "time"]
        Z = rng.normal(size=(n, r))
        monkeypatch.setattr(cli, "_VIEW_ROW_GROUP", block)
        _ref_view_table(tmp_path / "ref.parquet", df, keys, Z, "t_view_sim", row_group_size=block)
        cli._write_view_table(tmp_path / "new.parquet", df, keys, Z, "t_view_sim")
        got, want = pq.ParquetFile(tmp_path / "new.parquet"), pq.ParquetFile(tmp_path / "ref.parquet")
        assert got.schema_arrow.equals(want.schema_arrow, check_metadata=True)
        assert got.metadata.num_row_groups == want.metadata.num_row_groups == -(-n * r // block)
        assert (tmp_path / "new.parquet").read_bytes() == (tmp_path / "ref.parquet").read_bytes()
        pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "new.parquet"),
                                      pd.read_parquet(tmp_path / "ref.parquet"))


def test_view_table_without_pyarrow_writes_the_whole_frame_through_pandas(tmp_path, monkeypatch):
    # pyarrow is not a runtime dependency: with another pandas parquet engine the table is the
    # whole long frame handed to to_parquet, as before streaming
    import sys

    import psytwill.cli as cli

    n, r = 13, 7
    rng = np.random.default_rng(1)
    df, Z = _view_keys(n, rng), rng.normal(size=(n, r))
    keys = ["stimulus_id", "time", "voice", "chunk_idx"]
    seen = []
    monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda self, out, **kw: seen.append((self, out, kw)))
    _ref_view_table(tmp_path / "ref.parquet", df, keys, Z, "t_view_sim")
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)  # `import pyarrow.parquet` raises
    cli._write_view_table(tmp_path / "new.parquet", df, keys, Z, "t_view_sim")
    (want, _, want_kw), (got, out, got_kw) = seen
    assert out == tmp_path / "new.parquet" and got_kw == want_kw == {"index": False}
    pd.testing.assert_frame_equal(got, want, check_exact=True)
