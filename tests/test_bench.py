"""`psytwill bench`: one protocol for every embedding, on four task shapes.

What these pin: identification counts ties half and honours the candidate
mask; grouped bootstrap resamples groups; each task scores a planted
structure well above chance and a destroyed one at chance; the guards that
would otherwise produce a quietly wrong number refuse (unequal dims in
zero-shot, a source window left among next-window candidates, an odd item
not in its triplet, a benchmark item a fit has seen); and the CLI writes an
items file whose rows recompute the sidecar's summary.
"""

import json

import numpy as np
import pandas as pd
import pytest

from psytwill.bench import compare as C
from psytwill.bench.congruence import congruence
from psytwill.bench.core import bootstrap_mean, identify, pool_segments, refuse_overlap
from psytwill.bench.nextwindow import next_window
from psytwill.bench.core import load_concat
from psytwill.bench.oddoneout import noise_ceiling, oddoneout
from psytwill.bench.select import select_best
from psytwill.bench.retrieval import retrieval
from psytwill.cli import main
from psytwill.exceptions import BenchError
from psytwill.store import SpaceMatrix


def _sm(name, labels, X):
    return SpaceMatrix(name=name, labels=list(labels), X=np.asarray(X, float), features=[f"f{i}" for i in
                                                                                        range(np.shape(X)[1])])


def _pair_sets(rng, n=120, latent=4, reps=3, noise=0.1):
    Z = rng.normal(size=(n, latent))
    A, B = rng.normal(size=(latent, 8)), rng.normal(size=(latent, 6))
    ids = [f"s{i:03d}" for i in range(n)]
    q = _sm("q", ids, Z @ A + noise * rng.normal(size=(n, 8)))
    tl, tx = [], []
    for i in range(n):
        for r in range(reps):
            tl.append(f"{ids[i]}|{r}")
            tx.append(Z[i] @ B + noise * rng.normal(size=6))
    return q, _sm("t", tl, tx), Z


# --------------------------------------------------------------------- core


def test_identify_counts_ties_half_and_respects_mask():
    S = np.array([[1.0, 1.0, 0.0, 5.0]])
    allowed = np.array([[True, True, True, False]])
    r = identify(S, np.array([0]), allowed).iloc[0]
    assert r["n_candidates"] == 3
    assert r["pct_beaten"] == pytest.approx((1 + 0.5) / 2)
    assert not r["top1"]


def test_grouped_bootstrap_resamples_groups():
    v = np.r_[np.ones(100), np.zeros(2)]
    g = np.r_[np.zeros(100), [1, 2]]
    flat = bootstrap_mean(v, n_boot=500)
    grp = bootstrap_mean(v, g, n_boot=500)
    assert grp["n_units"] == 3 and flat["n_units"] == 102
    assert (grp["hi"] - grp["lo"]) > (flat["hi"] - flat["lo"])


def test_refuse_overlap(tmp_path):
    f = tmp_path / "fit.txt"
    f.write_text("a\nb\n")
    with pytest.raises(BenchError, match="appear in"):
        refuse_overlap(["b", "c"], [f], what="x")
    assert refuse_overlap(["c"], [f], what="x")["checked"]
    assert refuse_overlap(["c"], None, what="x") == {"checked": False}


# ----------------------------------------------------------------- retrieval


def test_retrieval_mapped_finds_planted_pairs_and_shuffle_is_chance():
    rng = np.random.default_rng(0)
    q, t, _ = _pair_sets(rng)
    items, s = retrieval(q, t, mode="mapped", n_boot=200)
    assert s["query_to_target"]["pct_beaten"]["mean"] > 0.95
    assert s["target_to_query"]["pct_beaten"]["mean"] > 0.95
    assert set(items["fold"]) == set(range(5))
    perm = rng.permutation(len(q.labels))
    shuf = _sm("q", q.labels, q.X[perm])
    _, s0 = retrieval(shuf, t, mode="mapped", n_boot=200)
    assert abs(s0["query_to_target"]["pct_beaten"]["mean"] - 0.5) < 0.08


def test_retrieval_zero_shot_needs_one_space():
    rng = np.random.default_rng(1)
    q, t, _ = _pair_sets(rng)
    with pytest.raises(BenchError, match="shared space"):
        retrieval(q, t, mode="zero-shot")
    same = _sm("t", [lab.split("|")[0] for lab in q.labels], q.X + 0.01 * rng.normal(size=q.X.shape))
    _, s = retrieval(q, same, mode="zero-shot", n_boot=200)
    assert s["query_to_target"]["top1"]["mean"] > 0.95


def _segment_sets(rng, n_films=12, per=8, film_scale=5.0, content=1.0):
    """Films whose segments share a strong film component plus per-segment content.

    The film component makes "which film" trivial, so only the per-segment
    content can score above chance when candidates are the film's own segments.
    """
    lat = 4
    A, B = rng.normal(size=(lat, 9)), rng.normal(size=(lat, 7))
    Fq, Ft = rng.normal(size=(n_films, 9)) * film_scale, rng.normal(size=(n_films, 7)) * film_scale
    ql, qx, tl, tx = [], [], [], []
    for f in range(n_films):
        for c in range(per):
            z = rng.normal(size=lat) * content
            lab = f"film{f:02d}|{c}"
            ql.append(lab)
            qx.append(Fq[f] + z @ A + 0.1 * rng.normal(size=9))
            tl.append(lab)
            tx.append(Ft[f] + z @ B + 0.1 * rng.normal(size=7))
    return _sm("q", ql, qx), _sm("t", tl, tx)


def test_retrieval_within_stimulus_scores_content_not_film_identity():
    rng = np.random.default_rng(7)
    q, t = _segment_sets(rng)
    items, s = retrieval(q, t, mode="mapped", within_stimulus=True, n_boot=200)
    assert s["center_within"]
    assert s["both_directions"]["pct_beaten"]["mean"] > 0.9
    assert s["both_directions"]["pct_beaten"]["n_units"] == 12  # films, not segments
    # uncentred, the films' own offsets swamp the map: why centring is the default
    _, s_raw = retrieval(q, t, mode="mapped", within_stimulus=True, center_within=False, n_boot=200)
    assert s_raw["both_directions"]["pct_beaten"]["mean"] < s["both_directions"]["pct_beaten"]["mean"] - 0.2
    assert (items["n_candidates"] == 8).all()  # only the film's own segments
    film_folds = items.assign(film=items["stimulus_id"].str.split("|").str[0]).groupby("film")["fold"].nunique()
    assert (film_folds == 1).all()  # a film is never on both sides of a map
    # film identity alone: easy across films, chance within
    q0, t0 = _segment_sets(rng, content=0.0)
    _, s_within = retrieval(q0, t0, mode="mapped", within_stimulus=True, n_boot=200)
    assert abs(s_within["both_directions"]["pct_beaten"]["mean"] - 0.5) < 0.08
    _, s_zero = retrieval(q0, _sm("t", q0.labels, q0.X + 0.01 * rng.normal(size=q0.X.shape)), mode="zero-shot",
                          within_stimulus=True, n_boot=200)
    assert s_zero["ci_unit"] == "stimulus"


def test_retrieval_within_stimulus_refuses_single_segment_film():
    rng = np.random.default_rng(8)
    q, t = _segment_sets(rng, per=3)
    keep = [i for i, lab in enumerate(q.labels) if not (lab.startswith("film00|") and not lab.endswith("|0"))]
    q1 = _sm("q", [q.labels[i] for i in keep], q.X[keep])
    with pytest.raises(BenchError, match="single item"):
        retrieval(q1, t, within_stimulus=True)


def test_pool_segments_means_grid_rows_and_refuses_empty_segment():
    labels = [f"a|{x * 0.5}" for x in range(8)] + [f"b|{x * 0.5}" for x in range(4)]
    X = np.arange(12, dtype=float)[:, None] * np.ones((1, 2))
    grid = _sm("g", labels, X)
    seg = pd.DataFrame({"stimulus_id": ["a", "a", "b"], "chunk_idx": [0, 1, 0], "onset": [0.0, 2.0, 0.0],
                        "offset": [2.0, 4.0, 1.0]})
    pooled, info = pool_segments(grid, seg)
    assert pooled.labels == ["a|0", "a|1", "b|0"]
    assert pooled.X[:, 0].tolist() == [1.5, 5.5, 8.5]  # [onset, offset): a rows 0-3, 4-7; b rows 8-9
    assert info["grid_rows_per_segment_min"] == 2
    with pytest.raises(BenchError, match="no grid row"):
        pool_segments(grid, pd.concat([seg, pd.DataFrame({"stimulus_id": ["b"], "chunk_idx": [1],
                                                          "onset": [9.0], "offset": [10.0]})]))
    with pytest.raises(BenchError, match="end at or before"):
        pool_segments(grid, seg.assign(offset=seg["onset"]))


# ---------------------------------------------------------------- oddoneout


def test_oddoneout_planted_clusters():
    rng = np.random.default_rng(2)
    centers = rng.normal(size=(2, 10)) * 5
    ids = [f"c{i}" for i in range(20)]
    X = np.vstack([centers[i % 2] + rng.normal(size=10) for i in range(20)])
    emb = _sm("e", ids, X)
    tri = pd.DataFrame([{"item1": f"c{a}", "item2": f"c{a + 2}", "item3": f"c{b}", "odd": f"c{b}"}
                        for a in range(0, 16, 2) for b in range(1, 20, 4)])
    items, s = oddoneout(emb, tri, n_boot=200)
    assert s["accuracy"]["mean"] == 1.0
    assert (items["model_odd"] == items["odd"]).all()
    bad = tri.assign(odd="c19x")
    with pytest.raises(BenchError, match="not one of their three"):
        oddoneout(emb, bad)


# --------------------------------------------------------------- nextwindow


def _films(rng, n_films=8, T=80, d=12):
    A = 0.9 * np.linalg.qr(rng.normal(size=(d, d)))[0]  # a shared rotation-like dynamic
    labels, X = [], []
    for f in range(n_films):
        x = rng.normal(size=d)
        for t in range(T):
            labels.append(f"film{f}|{t * 0.5}")
            X.append(x)
            x = A @ x + 0.3 * rng.normal(size=d)
    return _sm("m", labels, np.array(X))


def test_nextwindow_ridge_learns_dynamics_and_gap_guard():
    rng = np.random.default_rng(3)
    emb = _films(rng)
    items, s = next_window(emb, horizon=1, n_boot=200)
    assert s["n_films"] == 8
    assert s["ridge"]["pct_beaten"]["mean"] > 0.85
    assert s["ridge_minus_persistence"]["mean"] > 0
    assert s["delta_minus_persistence"]["mean"] > 0
    assert s["ridge"]["pct_beaten"]["n_units"] == 8  # films, not windows
    with pytest.raises(BenchError, match="source window"):
        next_window(emb, horizon=2, gap=1)


# --------------------------------------------------------------- congruence


def _pairs(rng, n_img=150, subjects=3, per=100):
    Z = rng.normal(size=(n_img, 5))
    Bi, Bt = rng.normal(size=(5, 10)), rng.normal(size=(5, 7))
    img_ids = [f"img{i:03d}" for i in range(n_img)]
    image = _sm("img", img_ids, Z @ Bi + 0.05 * rng.normal(size=(n_img, 10)))
    caps = _sm("cap", img_ids, Z @ Bt + 0.05 * rng.normal(size=(n_img, 7)))
    Wz = rng.normal(size=(n_img, 5))  # a word per image-sized pool, latent in the same space
    word = _sm("w", [f"w{i:03d}" for i in range(n_img)], Wz @ Bt)
    rows = []
    for s in range(subjects):
        for k in range(per):
            i, j = rng.integers(n_img), rng.integers(n_img)
            c = Z[i] @ Wz[j] / (np.linalg.norm(Z[i]) * np.linalg.norm(Wz[j]))
            rows.append({"subject": f"s{s}", "image_id": img_ids[i], "word_id": f"w{j:03d}",
                         "rating": c + 0.2 * rng.normal(), "noise": rng.normal()})
    return image, caps, word, pd.DataFrame(rows)


def test_congruence_mapped_tracks_outcome_not_noise():
    rng = np.random.default_rng(4)
    image, caps, word, pairs = _pairs(rng)
    items, s = congruence(image, word, pairs, ["rating", "noise"], mode="mapped", map_image=image, map_text=caps,
                          n_boot=100)
    assert s["rating"]["mean_rho"] > 0.6
    assert abs(s["noise"]["mean_rho"]) < 0.2
    assert (items["fold"] >= 0).all()  # every pair image held out of its own map
    with pytest.raises(BenchError, match="shared space"):
        congruence(image, word, pairs, ["rating"], mode="zero-shot")


# --------------------------------------------------------------------- CLI


def _long(sm, extractor, key="chunk_idx"):
    rows = []
    for lab, x in zip(sm.labels, sm.X):
        sid, _, rest = lab.partition("|")
        for j, v in enumerate(x):
            rows.append((sid, int(rest) if rest else None, sm.name, f"{sm.name}_{j:03d}", float(v)))
    df = pd.DataFrame(rows, columns=["stimulus_id", key, "model", "feature", "value"])
    df["value_str"] = pd.Series([None] * len(df), dtype="string")
    df["modality"], df["extractor"], df["extractor_version"] = "x", extractor, "0.0"
    return df


def test_cli_retrieval_items_recompute_summary(tmp_path):
    pytest.importorskip("pyarrow")
    rng = np.random.default_rng(5)
    q, t, _ = _pair_sets(rng, n=60)
    qp, tp = tmp_path / "q_features.parquet", tmp_path / "t_chunks_features.parquet"
    _long(q, "viz2psy").drop(columns="chunk_idx").to_parquet(qp, index=False)
    _long(t, "word2psy").to_parquet(tp, index=False)
    out = tmp_path / "out"
    assert main(["bench", "retrieval", "--query-features", str(qp), "--query-model", "q", "--target-features",
                 str(tp), "--target-model", "t", "-o", str(out), "--tag", "toy", "--n-boot", "100"]) == 0
    side = json.loads((out / "retrieval__toy.json").read_text())
    items = pd.read_csv(out / side["items_file"])
    d = items[items["direction"] == "query_to_target"]
    assert side["summary"]["query_to_target"]["pct_beaten"]["mean"] == pytest.approx(d["pct_beaten"].mean())
    assert side["summary"]["leak_guard"] == {"checked": False}
    fit = tmp_path / "fit.txt"
    fit.write_text("s000\n")
    assert main(["bench", "retrieval", "--query-features", str(qp), "--query-model", "q", "--target-features",
                 str(tp), "--target-model", "t", "-o", str(out), "--tag", "toy2", "--fit-ids", str(fit)]) == 1


def test_cli_oddoneout_only_ids_restricts_triplets(tmp_path):
    pytest.importorskip("pyarrow")
    rng = np.random.default_rng(6)
    ids = [f"c{i}" for i in range(12)]
    centers = rng.normal(size=(2, 6)) * 5
    emb = _sm("e", ids, np.vstack([centers[i % 2] + rng.normal(size=6) for i in range(12)]))
    fp = tmp_path / "things_features.parquet"
    _long(emb, "viz2psy").drop(columns="chunk_idx").to_parquet(fp, index=False)
    tri = pd.DataFrame([{"item1": f"c{a}", "item2": f"c{a + 2}", "item3": f"c{b}", "odd": f"c{b}"}
                        for a in range(0, 8, 2) for b in (1, 3, 5)])
    tp = tmp_path / "tri.csv"
    tri.to_csv(tp, index=False)
    keep = tmp_path / "keep.txt"
    keep.write_text("\n".join(f"c{i}" for i in range(10) if i != 5) + "\n")
    out = tmp_path / "out"
    assert main(["bench", "oddoneout", "--features", str(fp), "--model", "e", "--triplets", str(tp), "--only-ids",
                 str(keep), "-o", str(out), "--tag", "t", "--n-boot", "50"]) == 0
    side = json.loads((out / "oddoneout__t.json").read_text())
    assert side["summary"]["n_triplets_before_only_ids"] == len(tri)
    assert side["n_items"] == len(tri) - 4  # every triplet holding c5 is dropped


def test_cli_retrieval_pools_target_segments_within_stimulus(tmp_path):
    pytest.importorskip("pyarrow")
    rng = np.random.default_rng(9)
    q, t = _segment_sets(rng, n_films=10, per=6)
    # target as a 0.5 s grid: each segment c spans [2c, 2c + 2) seconds, four grid rows of its vector + noise
    gl, gx, segs = [], [], []
    for lab, x in zip(t.labels, t.X):
        film, c = lab.split("|")
        c = int(c)
        segs.append({"stimulus_id": film, "chunk_idx": c, "onset": 2.0 * c, "offset": 2.0 * c + 2})
        for k in range(4):
            gl.append(f"{film}|{2.0 * c + 0.5 * k}")
            gx.append(x + 0.05 * rng.normal(size=x.size))
    grid = _sm("t", gl, np.array(gx))
    gp, qp, sp = tmp_path / "frames_features.parquet", tmp_path / "annot_chunks_features.parquet", tmp_path / "s.csv"
    g = pd.DataFrame([(lab.split("|")[0], float(lab.split("|")[1]), "t", f"t_{j:03d}", float(v))
                      for lab, x in zip(grid.labels, grid.X) for j, v in enumerate(x)],
                     columns=["stimulus_id", "time", "model", "feature", "value"])
    g["value_str"] = pd.Series([None] * len(g), dtype="string")
    g["modality"], g["extractor"], g["extractor_version"] = "x", "viz2psy", "0.0"
    g.to_parquet(gp, index=False)
    _long(q, "word2psy").to_parquet(qp, index=False)
    pd.DataFrame(segs).to_csv(sp, index=False)
    out = tmp_path / "out"
    assert main(["bench", "retrieval", "--query-features", str(qp), "--query-model", "q", "--query-key",
                 "stimulus_id,chunk_idx", "--target-features", str(gp), "--target-model", "t", "--target-segments",
                 str(sp), "--target-window", "0.5", "--within-stimulus", "-o", str(out), "--tag", "seg",
                 "--n-boot", "100"]) == 0
    side = json.loads((out / "retrieval__seg.json").read_text())
    assert side["summary"]["target_pooling"]["n_segments"] == 60
    assert side["summary"]["target_pooling"]["grid_rows_per_segment_min"] == 4
    assert side["summary"]["both_directions"]["pct_beaten"]["mean"] > 0.85
    assert main(["bench", "retrieval", "--query-features", str(qp), "--query-model", "q", "--target-features",
                 str(gp), "--target-model", "t", "--target-segments", str(sp), "-o", str(out), "--tag", "x"]) == 1


# ------------------------------------------------------------------ compare


def test_compare_retrieval_pairs_items_and_calls_verdicts():
    rng = np.random.default_rng(10)
    q, t = _segment_sets(rng)
    a, _ = retrieval(q, t, within_stimulus=True, n_boot=50)
    noisy = _sm("q", q.labels, q.X + 3.0 * rng.normal(size=q.X.shape))
    b, _ = retrieval(noisy, t, within_stimulus=True, n_boot=50)
    joined, s = C.compare_retrieval(a, b, within_stimulus=True, n_boot=300)
    assert s["pct_beaten"]["verdict"] == "win" and s["ci_unit"] == "stimulus"
    assert s["pct_beaten"]["diff"]["n_units"] == 12
    _, s_rev = C.compare_retrieval(b, a, within_stimulus=True, n_boot=300)
    assert s_rev["pct_beaten"]["verdict"] == "loss"
    _, s_self = C.compare_retrieval(a, a, within_stimulus=True, n_boot=300)
    assert s_self["pct_beaten"]["verdict"] == "tie"
    with pytest.raises(BenchError, match="same items"):
        C.compare_retrieval(a, b[b["stimulus_id"] != b["stimulus_id"].iloc[0]], within_stimulus=True)


def test_compare_refuses_runs_with_different_folds():
    C.check_params("retrieval", {"n_splits": 5, "seed": 0}, {"n_splits": 5, "seed": 0})
    with pytest.raises(BenchError, match="differ in"):
        C.check_params("retrieval", {"n_splits": 5, "seed": 0}, {"n_splits": 10, "seed": 0})
    with pytest.raises(BenchError, match="no paired comparison"):
        C.check_params("nextwindow", {}, {})


def test_compare_congruence_differences_spearman_per_subject():
    rng = np.random.default_rng(11)
    image, caps, word, pairs = _pairs(rng)
    a, _ = congruence(image, word, pairs, ["rating"], mode="mapped", map_image=image, map_text=caps, n_boot=20)
    b = a.assign(congruence=rng.normal(size=len(a)))
    _, s = C.compare_congruence(a, b, ["rating"], n_boot=200)
    assert s["rating"]["verdict"] == "win" and s["rating"]["diff"]["n_units"] == 3
    assert s["rating"]["a"] > 0.6 and abs(s["rating"]["b"]) < 0.2


def test_cli_compare_oddoneout(tmp_path):
    pytest.importorskip("pyarrow")
    tri = pd.DataFrame({"item1": ["a", "b"] * 50, "item2": ["c", "d"] * 50, "item3": ["e", "f"] * 50,
                        "odd": ["e", "f"] * 50})
    out = tmp_path / "out"
    for tag, correct in (("good", [True] * 90 + [False] * 10), ("bad", [True] * 40 + [False] * 60)):
        items = tri.assign(model_odd="x", correct=correct, tied=False)
        from psytwill.bench.core import write_run
        write_run(out, "oddoneout", tag, items, {}, params={"triplets": "t.csv", "split": None, "only_ids": None},
                  inputs=[])
    assert main(["bench", "compare", str(out / "oddoneout__good.json"), str(out / "oddoneout__bad.json"),
                 "-o", str(out), "--tag", "g-b", "--n-boot", "200"]) == 0
    side = json.loads((out / "compare_oddoneout__g-b.json").read_text())
    assert side["summary"]["accuracy"]["verdict"] == "win"
    assert side["summary"]["accuracy"]["diff"]["mean"] == pytest.approx(0.5)


def test_noise_ceiling_is_modal_share_over_repeated_triplets():
    rows = [("a", "b", "c", "c")] * 3 + [("b", "a", "c", "a")]  # one triplet, order varies: modal share 3/4
    rows += [("d", "e", "f", "d"), ("f", "e", "d", "e")]  # second triplet: 1/2
    rows += [("x", "y", "z", "z")]  # answered once: left out
    s = noise_ceiling(pd.DataFrame(rows, columns=["item1", "item2", "item3", "odd"]), n_boot=100)
    assert s["ceiling"]["mean"] == pytest.approx((0.75 + 0.5) / 2)
    assert s["n_triplets_repeated"] == 2 and s["n_triplets_single"] == 1
    with pytest.raises(BenchError, match="more than once"):
        noise_ceiling(pd.DataFrame([("x", "y", "z", "z")], columns=["item1", "item2", "item3", "odd"]))


# ------------------------------------------------------- arms B1 and B2


def test_load_concat_zscores_drops_nan_columns_and_keeps_shared_rows(tmp_path):
    pytest.importorskip("pyarrow")
    rng = np.random.default_rng(12)
    a = _sm("a", [f"s{i}" for i in range(20)], rng.normal(size=(20, 3)) * 100)
    Xb = rng.normal(size=(19, 2))
    Xb[4, 1] = np.nan  # a declared null in one column
    b = _sm("b", [f"s{i}" for i in range(19)], Xb)
    fp = tmp_path / "x_features.parquet"
    pd.concat([_long(a, "v").drop(columns="chunk_idx"), _long(b, "v").drop(columns="chunk_idx")]).to_parquet(fp)
    sm, info = load_concat([fp], ["a", "b"])
    assert sm.n == 19 and info["rows_lost"] == {"a": 1, "b": 0}
    assert info["nan_columns_dropped"] == {"a": 0, "b": 1} and sm.dim == 4
    np.testing.assert_allclose(sm.X.mean(0), 0, atol=1e-12)
    np.testing.assert_allclose(sm.X.std(0), 1, atol=1e-12)


def test_select_best_chooses_out_of_fold_and_covers_every_item():
    rng = np.random.default_rng(13)
    q, t = _segment_sets(rng)
    good, _ = retrieval(q, t, within_stimulus=True, n_boot=20)
    bad, _ = retrieval(_sm("q", q.labels, rng.normal(size=q.X.shape)), t, within_stimulus=True, n_boot=20)
    partial = good[good["stimulus_id"] != good["stimulus_id"].iloc[0]]
    items, s = select_best({"good": good, "bad": bad, "partial": partial}, "retrieval", statistic="pct_beaten",
                           within_stimulus=True, n_splits=4)
    assert s["members_chosen"] == ["good"] and s["not_candidates_incomplete"] == ["partial"]
    assert set(items["stimulus_id"]) == set(good["stimulus_id"]) and len(items) == len(good)
    # each film's items sit in one outer fold
    film_folds = items.assign(f=items["stimulus_id"].str.split("|").str[0]).groupby("f")["b2_fold"].nunique()
    assert (film_folds == 1).all()
    _, cmp = C.compare_retrieval(items, good, within_stimulus=True, n_boot=50)
    assert cmp["pct_beaten"]["diff"]["mean"] == pytest.approx(0.0)
    with pytest.raises(BenchError, match="no best-member selection"):
        select_best({"x": good}, "congruence", statistic="rho")



def test_reconstruct_rebuilds_a_member_from_block_scores(tmp_path):
    pytest.importorskip("pyarrow")
    from psytwill.bench.reconstruct import fit_reconstruction, scores_matrix
    rng = np.random.default_rng(14)
    n, k = 400, 6
    S = rng.normal(size=(n, k))
    W = rng.normal(size=(k, 10))
    ids = [f"img{i:04d}" for i in range(n)]
    sp = tmp_path / "V_scores.parquet"
    pd.DataFrame(S, columns=[f"V_{j:03d}" for j in range(k)]).assign(stimulus_id=ids).to_parquet(sp)
    member = _sm("ebind", ids, S @ W + 0.01 * rng.normal(size=(n, 10)))
    lm, fit = fit_reconstruction(scores_matrix(sp, ["stimulus_id"]), member, cv_rows=300)
    assert fit["cv_r2_variance_weighted"] > 0.99 and fit["n_fit_rows"] == n
    # through the CLI: items carry the block's coordinates as a store model, output is a store model
    fp = tmp_path / "m_features.parquet"
    _long(member, "viz2psy").drop(columns="chunk_idx").to_parquet(fp)
    items = _sm("pspace_v", [f"item{i}" for i in range(30)], rng.normal(size=(30, k)))
    ap = tmp_path / "items_features.parquet"
    _long(items, "psytwill").drop(columns="chunk_idx").to_parquet(ap)
    out = tmp_path / "r" / "r_ebind_features.parquet"
    assert main(["bench", "reconstruct", "--scores", str(sp), "--member-features", str(fp), "--member", "ebind",
                 "--apply-features", str(ap), "--apply-model", "pspace_v", "--name", "r_ebind", "-o", str(out)]) == 0
    from psytwill.bench.core import load_model
    r = load_model([out], "r_ebind")
    assert r.n == 30 and r.dim == 10
    pos = {lab: i for i, lab in enumerate(r.labels)}
    want = lm.predict(items.X)
    np.testing.assert_allclose(r.X[[pos[f"item{i}"] for i in range(30)]], want, rtol=1e-6, atol=1e-6)


def test_cli_select_names_cross_modal_members_by_pair(tmp_path):
    pytest.importorskip("pyarrow")
    rng = np.random.default_rng(15)
    q, t, _ = _pair_sets(rng, n=60)
    noisy = _sm("qn", q.labels, rng.normal(size=q.X.shape))
    qp, tp = tmp_path / "q_features.parquet", tmp_path / "t_chunks_features.parquet"
    pd.concat([_long(q, "viz2psy"), _long(noisy, "viz2psy")]).drop(columns="chunk_idx").to_parquet(qp, index=False)
    _long(t, "word2psy").to_parquet(tp, index=False)
    out = tmp_path / "out"
    for m in ("q", "qn"):
        assert main(["bench", "retrieval", "--query-features", str(qp), "--query-model", m, "--target-features",
                     str(tp), "--target-model", "t", "-o", str(out), "--tag", f"m_{m}", "--n-boot", "20"]) == 0
    assert main(["bench", "select", str(out / "retrieval__m_q.json"), str(out / "retrieval__m_qn.json"),
                 "--statistic", "pct_beaten", "-o", str(out), "--tag", "b2"]) == 0
    side = json.loads((out / "retrieval__b2.json").read_text())
    assert side["summary"]["members_chosen"] == ["q->t"]
    good = json.loads((out / "retrieval__m_q.json").read_text())["summary"]
    assert side["summary"]["both_directions"]["pct_beaten"]["mean"] == pytest.approx(
        good["both_directions"]["pct_beaten"]["mean"])
    assert side["params"]["query_model"] == "B2" and side["params"]["arm"] == "B2"


def test_cli_oddoneout_applies_drop_ids(tmp_path):
    pytest.importorskip("pyarrow")
    rng = np.random.default_rng(6)
    ids = [f"c{i}" for i in range(12)]
    centers = rng.normal(size=(2, 6)) * 5
    emb = _sm("e", ids, np.vstack([centers[i % 2] + rng.normal(size=6) for i in range(12)]))
    fp = tmp_path / "things_features.parquet"
    _long(emb, "viz2psy").drop(columns="chunk_idx").to_parquet(fp, index=False)
    tri = pd.DataFrame([{"item1": f"c{a}", "item2": f"c{a + 2}", "item3": f"c{b}", "odd": f"c{b}"}
                        for a in range(0, 8, 2) for b in (1, 3, 5)])
    tp = tmp_path / "tri.csv"
    tri.to_csv(tp, index=False)
    drop = tmp_path / "drop.txt"
    drop.write_text("c5\n")
    out = tmp_path / "out"
    assert main(["bench", "oddoneout", "--features", str(fp), "--model", "e", "--triplets", str(tp), "--drop-ids",
                 str(drop), "-o", str(out), "--tag", "t", "--n-boot", "50"]) == 0
    items = pd.read_csv(out / "oddoneout__t.items.csv")
    assert len(items) == len(tri) - 4
    assert not items[["item1", "item2", "item3"]].isin(["c5"]).any().any()


def test_cli_congruence_applies_drop_ids(tmp_path):
    pytest.importorskip("pyarrow")
    rng = np.random.default_rng(4)
    image, caps, word, pairs = _pairs(rng)
    paths = {}
    for sm in (image, caps, word):
        paths[sm.name] = tmp_path / f"{sm.name}.parquet"
        _long(sm, "x").drop(columns="chunk_idx").to_parquet(paths[sm.name], index=False)
    pp = tmp_path / "pairs.csv"
    pairs.to_csv(pp, index=False)
    gone = pairs["image_id"].iloc[0]
    drop = tmp_path / "drop.txt"
    drop.write_text(f"{gone}\n")
    out = tmp_path / "out"
    assert main(["bench", "congruence", "--image-features", str(paths["img"]), "--image-model", "img",
                 "--word-features", str(paths["w"]), "--word-model", "w", "--pairs", str(pp),
                 "--outcomes", "rating", "--map-image-features", str(paths["img"]),
                 "--map-text-features", str(paths["cap"]), "--map-text-model", "cap", "--map-text-key",
                 "stimulus_id", "--drop-ids", str(drop), "-o", str(out), "--tag", "t", "--n-boot", "20"]) == 0
    items = pd.read_csv(out / "congruence__t.items.csv")
    assert len(items) == int((pairs["image_id"] != gone).sum())
    assert gone not in set(items["image_id"])


def test_reconstruct_matches_string_time_keys_from_space_project(tmp_path):
    pytest.importorskip("pyarrow")
    from psytwill.bench.core import load_model
    from psytwill.bench.reconstruct import fit_reconstruction, scores_matrix

    rng = np.random.default_rng(1)
    rows = [(f"film{k}", b * 0.5, "m", f"m_{j:03d}", float(rng.normal()))
            for k in range(6) for b in range(40) for j in range(3)]
    df = pd.DataFrame(rows, columns=["stimulus_id", "time", "model", "feature", "value"])
    df["value_str"] = pd.Series([None] * len(df), dtype="string")
    df.to_parquet(tmp_path / "member.parquet")
    member = load_model([tmp_path / "member.parquet"], "m", key=("stimulus_id", "time"))
    # key columns as `space project` writes them: the label's string parts ("film0", "1.0")
    parts = [lab.split("|") for lab in member.labels]
    sc = pd.DataFrame(rng.normal(size=(member.n, 4)), columns=[f"V_{j:03d}" for j in range(4)])
    sc.insert(0, "stimulus_id", [p[0] for p in parts])
    sc.insert(1, "time", [p[1] for p in parts])
    sc.to_parquet(tmp_path / "V_scores.parquet")
    scores = scores_matrix(tmp_path / "V_scores.parquet", ["stimulus_id", "time"])
    _, fit = fit_reconstruction(scores, member, cv_rows=1000)
    assert fit["n_fit_rows"] == member.n  # whole-second bins included


def test_reconstruct_refuses_labels_that_collapse():
    from psytwill.bench.reconstruct import _relabel

    with pytest.raises(BenchError, match="collapse"):
        _relabel(_sm("m", ["s|3", "s|3.0"], np.eye(2)))


def test_next_window_pairs_by_time_across_dropped_bins():
    from psytwill.bench.core import drop_nan_rows

    rng = np.random.default_rng(0)
    labels, X = [], []
    for f in "abc":
        for b in range(12):
            labels.append(f"{f}|{b * 0.5}")
            X.append(np.full(4, np.nan) if f == "a" and b in (3, 4, 5) else rng.normal(size=4))
    sm, _ = drop_nan_rows(_sm("m", labels, np.array(X)))
    items, _ = next_window(sm, horizon=1, predictors=["persistence"], n_boot=10, window=0.5)
    lag = items["target_time"] - items["time"]
    assert np.allclose(lag, 0.5)  # 1.0 s -> 3.0 s across the gap is not one bin ahead


# ------------------------------------------------------- rdm and rating


def _judged(rng, n=30, n_part=6, noise=0.5, dim=5):
    """Items with a latent geometry; each participant's RDM is that geometry plus private noise."""
    from scipy.spatial.distance import pdist

    ids = [f"i{k:02d}" for k in range(n)]
    Z = rng.normal(size=(n, dim))
    base = pdist(Z, "cosine")
    ii, jj = np.triu_indices(n, k=1)
    rows = []
    for p in range(n_part):
        d = base + noise * base.std() * rng.normal(size=base.size)
        rows += [(f"p{p}", ids[a], ids[b], v) for a, b, v in zip(ii, jj, d)]
    return ids, Z, pd.DataFrame(rows, columns=["participant", "image_a", "image_b", "dissimilarity"])


def test_rdm_scores_planted_geometry_and_not_noise():
    from psytwill.bench.rdm import rdm

    rng = np.random.default_rng(20)
    ids, Z, pairs = _judged(rng)
    _, good = rdm(_sm("g", ids, Z), pairs, n_boot=100)
    _, bad = rdm(_sm("b", ids, rng.normal(size=Z.shape)), pairs, n_boot=100)
    assert good["rho"]["mean"] > 0.5 and good["rho"]["lo"] > 0.3
    assert abs(bad["rho"]["mean"]) < 0.15
    # a model that is the latent geometry beats the participants' agreement with each other
    assert good["rho"]["mean"] > good["ceiling_lower"]["mean"]
    assert good["ceiling_lower"]["mean"] < good["ceiling_upper"]["mean"]


def test_rdm_ceiling_lower_is_leave_one_out_spearman():
    from scipy.stats import spearmanr

    from psytwill.bench.rdm import rdm

    rng = np.random.default_rng(21)
    ids, Z, pairs = _judged(rng, n=12, n_part=4, noise=2.0)
    _, s = rdm(_sm("g", ids, Z), pairs, n_boot=20)
    # every participant judged every pair here, so each rank-transformed RDM is its plain ranks
    w = pairs.pivot_table(index=["image_a", "image_b"], columns="participant", values="dissimilarity").rank()
    loo = [spearmanr(w[c], w.drop(columns=c).mean(axis=1))[0] for c in w.columns]
    up = [spearmanr(w[c], w.mean(axis=1))[0] for c in w.columns]
    assert s["ceiling_lower"]["mean"] == pytest.approx(np.mean(loo))
    assert s["ceiling_upper"]["mean"] == pytest.approx(np.mean(up))
    assert s["per_participant"]["p0"]["ceiling_lower"] == pytest.approx(loo[0])


def test_rdm_item_draws_drop_duplicate_self_pairs():
    from psytwill.bench.rdm import _pair_index

    a, b = _pair_index(np.array([0, 0, 1, 2]))
    assert len(a) == 5 and not np.any(a == b)  # 6 pairs among 4 draws, one is item 0 with its duplicate


def test_rdm_refuses_self_pairs_repeats_and_unembedded_items():
    from psytwill.bench.rdm import rdm

    emb = _sm("e", ["a", "b", "c"], np.eye(3))
    base = {"participant": "p", "dissimilarity": 1.0}
    with pytest.raises(BenchError, match="with itself"):
        rdm(emb, pd.DataFrame([base | {"image_a": "a", "image_b": "a"}]))
    with pytest.raises(BenchError, match="judged twice"):
        rdm(emb, pd.DataFrame([base | {"image_a": "a", "image_b": "b"}, base | {"image_a": "b", "image_b": "a"}]))
    with pytest.raises(BenchError, match="no embedding"):
        rdm(emb, pd.DataFrame([base | {"image_a": "a", "image_b": "z"}]))


def test_compare_rdm_self_is_zero_and_better_model_wins():
    from psytwill.bench.rdm import compare_rdm, rdm

    rng = np.random.default_rng(22)
    ids, Z, pairs = _judged(rng)
    good, _ = rdm(_sm("g", ids, Z), pairs, n_boot=10)
    worse, _ = rdm(_sm("w", ids, Z + 1.5 * rng.normal(size=Z.shape)), pairs, n_boot=10)
    _, same = compare_rdm(good, good, n_boot=100)
    assert same["rho"]["diff"]["mean"] == 0 and same["rho"]["diff"]["lo"] == 0
    assert same["rho"]["ratio"]["mean"] == pytest.approx(1.0) and same["rho"]["ratio_defined"]
    _, s = compare_rdm(good, worse, n_boot=200)
    assert s["rho"]["verdict"] == "win" and s["rho"]["ratio"]["lo"] > 1


def test_rating_predicts_planted_scalar_and_reliability_bounds():
    from psytwill.bench.rating import rating, split_half_reliability

    rng = np.random.default_rng(23)
    n, n_part = 80, 8
    ids = [f"i{k:02d}" for k in range(n)]
    X = rng.normal(size=(n, 6))
    truth = X @ rng.normal(size=6)
    rows = []
    for p in range(n_part):
        v = truth + 0.5 * rng.normal(size=n)
        a = rng.normal(size=n)
        for k in range(n):
            rows.append((f"p{p}", ids[k], v[k] if (k + p) % 4 else np.nan, a[k]))
    R = pd.DataFrame(rows, columns=["participant", "stimulus_id", "valence", "arousal"])
    items, s = rating(_sm("x", ids, X), R, ["valence", "arousal"], n_boot=100, n_reliability_splits=20)
    assert s["valence"]["r"]["mean"] > 0.8 and abs(s["arousal"]["r"]["mean"]) < 0.3
    assert s["valence"]["ceiling"]["reliability"] > 0.8
    assert s["arousal"]["ceiling"]["reliability"] < 0.5
    assert set(items["fold"]) == set(range(5)) and items["prediction"].notna().all()
    assert (items.loc[items["dimension"] == "valence", "n_raters"] == 6).all()
    perfect = np.tile(truth, (8, 1))
    assert split_half_reliability(perfect, n_splits=5)["reliability"] == pytest.approx(1.0)


def test_cli_rdm_rating_and_compare(tmp_path):
    pytest.importorskip("pyarrow")
    rng = np.random.default_rng(24)
    ids, Z, pairs = _judged(rng, n=20, n_part=4)
    fp = tmp_path / "set_features.parquet"
    noisy = _sm("n", ids, Z + 1.5 * rng.normal(size=Z.shape))
    pd.concat([_long(_sm("g", ids, Z), "v"), _long(noisy, "v")]).drop(columns="chunk_idx").to_parquet(fp)
    pp = tmp_path / "pairs.csv"
    pairs.to_csv(pp, index=False)
    out = tmp_path / "out"
    for m in ("g", "n"):
        assert main(["bench", "rdm", "--features", str(fp), "--model", m, "--pairs", str(pp), "-o", str(out),
                     "--tag", m, "--n-boot", "50"]) == 0
    side = json.loads((out / "rdm__g.json").read_text())
    from psytwill.bench.rdm import summarize

    again = summarize(pd.read_csv(out / side["items_file"]), n_boot=50, seed=0)
    assert again["rho"]["mean"] == pytest.approx(side["summary"]["rho"]["mean"])
    assert again["rho"]["lo"] == pytest.approx(side["summary"]["rho"]["lo"])
    assert main(["bench", "compare", str(out / "rdm__g.json"), str(out / "rdm__n.json"), "-o", str(out),
                 "--tag", "g-n", "--n-boot", "50"]) == 0
    cmp_ = json.loads((out / "compare_rdm__g-n.json").read_text())
    assert cmp_["summary"]["rho"]["a"] == pytest.approx(side["summary"]["rho"]["mean"])
    fit = tmp_path / "fit.txt"
    fit.write_text(f"{ids[0]}\n")
    assert main(["bench", "rdm", "--features", str(fp), "--model", "g", "--pairs", str(pp), "-o", str(out),
                 "--tag", "leak", "--fit-ids", str(fit)]) == 1
    rt = pd.DataFrame([(f"p{p}", s, float(Z[k, 0] + rng.normal()), float(rng.normal()))
                       for p in range(4) for k, s in enumerate(ids)],
                      columns=["participant", "stimulus_id", "valence", "arousal"])
    rp = tmp_path / "ratings.csv"
    rt.to_csv(rp, index=False)
    for m in ("g", "n"):
        assert main(["bench", "rating", "--features", str(fp), "--model", m, "--ratings", str(rp), "--outcomes",
                     "valence,arousal", "-o", str(out), "--tag", m, "--n-boot", "50",
                     "--n-reliability-splits", "10"]) == 0
    assert main(["bench", "compare", str(out / "rating__g.json"), str(out / "rating__n.json"), "-o", str(out),
                 "--tag", "g-n", "--n-boot", "50"]) == 0
    s = json.loads((out / "compare_rating__g-n.json").read_text())["summary"]
    assert set(s) >= {"valence", "arousal"}


# ------------------------------------------- paired bootstrap, subsets, two pooled grids


def test_paired_bootstrap_matches_diff_bootstrap_and_flags_retention_at_chance():
    from psytwill.bench.core import paired_bootstrap

    rng = np.random.default_rng(30)
    a, b = 0.7 + 0.1 * rng.normal(size=60), 0.6 + 0.1 * rng.normal(size=60)
    g = np.repeat(np.arange(12), 5)
    pb = paired_bootstrap(a, b, g, chance=0.5, n_boot=300, seed=3)
    ref = bootstrap_mean(a - b, g, n_boot=300, seed=3)
    assert pb["diff"]["lo"] == pytest.approx(ref["lo"]) and pb["diff"]["hi"] == pytest.approx(ref["hi"])
    assert pb["retention"]["mean"] == pytest.approx((a.mean() - .5) / (b.mean() - .5))
    assert pb["retention_defined"]
    same = paired_bootstrap(a, a, g, chance=0.5, n_boot=100)
    assert same["retention"]["lo"] == pytest.approx(1.0) and same["retention"]["hi"] == pytest.approx(1.0)
    flat = paired_bootstrap(a, 0.5 + 0.05 * rng.normal(size=60), g, chance=0.5, n_boot=200)
    assert not flat["retention_defined"]


def test_in_subset_matches_stimulus_or_item_label():
    from psytwill.bench.core import in_subset

    keep = in_subset(["f1|0", "f1|1", "f2|0", "f3|4"], {"f1", "f3|4"})
    assert keep.tolist() == [True, True, False, True]


def _grid(sm_name, films, seg_len, n_seg, latent, proj, rng, noise=0.3):
    rows = []
    for f in films:
        for k in range(n_seg):
            for b in range(int(seg_len / 0.5)):
                t = k * seg_len + b * 0.5
                x = latent[f][k] @ proj + noise * rng.normal(size=proj.shape[1])
                rows.append((f, t, x))
    labels = [f"{f}|{t}" for f, t, _ in rows]
    return SpaceMatrix(name=sm_name, labels=labels, X=np.vstack([x for *_, x in rows]),
                       features=[f"{sm_name}_{j:03d}" for j in range(proj.shape[1])])


def _long_grid(sm, extractor):
    rows = []
    for lab, x in zip(sm.labels, sm.X):
        sid, t = lab.split("|")
        for j, v in enumerate(x):
            rows.append((sid, float(t), sm.name, f"{sm.name}_{j:03d}", float(v)))
    df = pd.DataFrame(rows, columns=["stimulus_id", "time", "model", "feature", "value"])
    df["value_str"] = pd.Series([None] * len(df), dtype="string")
    df["modality"], df["extractor"], df["extractor_version"] = "x", extractor, "0.0"
    return df


def test_cli_retrieval_pools_both_sides_and_reports_subsets(tmp_path):
    pytest.importorskip("pyarrow")
    from psytwill.bench.retrieval import summarize

    rng = np.random.default_rng(31)
    films = [f"film{i}" for i in range(10)]
    n_seg, seg_len = 6, 2.0
    latent = {f: rng.normal(size=(n_seg, 4)) for f in films}
    v = _grid("vis", films, seg_len, n_seg, latent, rng.normal(size=(4, 7)), rng)
    a = _grid("aud", films, seg_len, n_seg, latent, rng.normal(size=(4, 5)), rng)
    a.labels = [f"{lab.split('|')[0]}|{float(lab.split('|')[1]) + 0.25}" for lab in a.labels]  # centre stamps
    vp, ap = tmp_path / "v_frames_features.parquet", tmp_path / "a_frames_features.parquet"
    _long_grid(v, "viz2psy").to_parquet(vp, index=False)
    _long_grid(a, "aud2psy").to_parquet(ap, index=False)
    segs = pd.DataFrame([{"stimulus_id": f, "chunk_idx": k, "onset": k * seg_len, "offset": (k + 1) * seg_len}
                         for f in films for k in range(n_seg)])
    sp = tmp_path / "segs.csv"
    segs.to_csv(sp, index=False)
    held = tmp_path / "held.txt"
    held.write_text("film0\nfilm1\nfilm2\n")
    some = tmp_path / "some.txt"
    some.write_text("film5|0\nfilm5|1\nfilm6|3\n")
    out = tmp_path / "out"
    common = ["--query-features", str(ap), "--query-model", "aud", "--query-segments", str(sp), "--query-window", "0.5",
              "--target-features", str(vp), "--target-segments", str(sp), "--target-window", "0.5",
              "--within-stimulus", "--n-splits", "5", "-o", str(out), "--n-boot", "100",
              "--subset", f"held={held}", "--subset", f"some={some}"]
    assert main(["bench", "retrieval", *common, "--target-model", "vis", "--tag", "av"]) == 0
    side = json.loads((out / "retrieval__av.json").read_text())
    s = side["summary"]
    assert s["n_items"] == 60 and s["query_pooling"]["n_segments"] == 60
    assert s["both_directions"]["pct_beaten"]["mean"] > 0.8
    assert s["subsets"]["held"]["n_stimuli"] == 3 and s["subsets"]["some"]["n_items_scored"] == 3
    items = pd.read_csv(out / side["items_file"])
    ref = summarize(items[items["stimulus_id"].str.split("|").str[0].isin(["film0", "film1", "film2"])],
                    within_stimulus=True, n_boot=100, seed=0)
    assert s["subsets"]["held"]["both_directions"]["pct_beaten"] == pytest.approx(ref["both_directions"]["pct_beaten"])
    # a second arm whose picture is noise, compared on the same items and subsets
    noise = SpaceMatrix(name="vis", labels=v.labels, X=rng.normal(size=v.X.shape), features=v.features)
    np_ = tmp_path / "n_frames_features.parquet"
    _long_grid(noise, "viz2psy").to_parquet(np_, index=False)
    common[common.index(str(vp))] = str(np_)
    assert main(["bench", "retrieval", *common, "--target-model", "vis", "--tag", "noise"]) == 0
    assert main(["bench", "compare", str(out / "retrieval__av.json"), str(out / "retrieval__noise.json"), "-o", str(out),
                 "--tag", "av-noise", "--n-boot", "100", "--subset", f"held={held}"]) == 0
    c = json.loads((out / "compare_retrieval__av-noise.json").read_text())["summary"]
    assert c["pct_beaten"]["diff"]["lo"] > 0 and "retention" in c["pct_beaten"]
    assert c["subsets"]["held"]["n_items"] == 18


# --------------------------------------------------------------------- boundary


def _films_with_events(rng, n_films=8, n_bins=200, d=6, jump=3.0, annotators=("a1", "a2")):
    """Each film drifts slowly and jumps at its boundaries; cuts sit at random times."""
    labels, X, brows, crows, drows = [], [], [], [], []
    for k in range(n_films):
        sid = f"film{k}"
        b = np.sort(rng.choice(np.arange(20, n_bins - 20), size=6, replace=False)) * 0.5
        x = rng.normal(size=d) * 5
        for i in range(n_bins):
            t = i * 0.5
            x = x + 0.05 * rng.normal(size=d) + (jump * rng.normal(size=d) if np.any(np.isclose(b, t)) else 0)
            labels.append(f"{sid}|{t}")
            X.append(x.copy())
        for j, t in enumerate(b):
            brows.append((sid, "C", float(t), annotators[k % len(annotators)]))
        for t in rng.uniform(0, n_bins * 0.5, size=10):
            crows.append((sid, float(t)))
        drows.append((sid, n_bins * 0.5))
    sm = SpaceMatrix(name="g", labels=labels, X=np.array(X), features=[f"g_{j:03d}" for j in range(d)])
    return (sm, pd.DataFrame(brows, columns=["stimulus_id", "level", "onset", "annotator"]),
            pd.DataFrame(crows, columns=["stimulus_id", "time"]), pd.DataFrame(drows, columns=["stimulus_id", "duration"]))


def test_boundary_finds_planted_jumps_and_not_shuffled_ones():
    from psytwill.bench.boundary import boundary

    rng = np.random.default_rng(40)
    sm, bd, cuts, dur = _films_with_events(rng)
    items, s = boundary(sm, bd, cuts, dur, level="C", window=0.5, n_perm=500, n_boot=200)
    assert s["change"]["film_sd"]["mean"] > 0.5 and s["change"]["film_sd"]["p_sign_flip"] < 0.01
    assert s["change"]["film_sd"]["lo"] > 0
    fake = bd.assign(onset=rng.uniform(10, 90, size=len(bd)).round(1))
    _, s0 = boundary(sm, fake, cuts, dur, level="C", window=0.5, n_perm=500, n_boot=200)
    assert s0["change"]["film_sd"]["p_sign_flip"] > 0.01
    assert set(items["stat"]) == {"change"}


def test_boundary_sfa_kernel_and_duration_cap():
    from psytwill.bench.boundary import boundary

    rng = np.random.default_rng(41)
    sm, bd, cuts, dur = _films_with_events(rng)
    W, lam = np.eye(6), np.full(6, 0.1)
    items, s = boundary(sm, bd, cuts, dur.assign(duration=60.0), level="C", window=0.5, kernel=(W, lam),
                        n_perm=200, n_boot=100)
    assert {"change", "pe_sfa"} <= set(s) and s["pe_sfa"]["film_sd"]["mean"] > 0
    assert items["time"].max() <= 60.0  # boundaries past the scored span are not scored
    with pytest.raises(BenchError, match="kernel W"):
        boundary(sm, bd, cuts, dur, level="C", window=0.5, kernel=(np.eye(5), np.ones(5)))


def test_film_test_statistic_is_mean_of_annotator_means():
    from psytwill.bench.boundary import film_test

    df = pd.DataFrame({"stimulus_id": ["f1", "f1", "f2", "f3"], "annotator": ["a", "a", "a", "b"],
                       "delta": [1.0, 3.0, 4.0, -1.0]})
    r = film_test(df, "delta", n_perm=100, n_boot=100)
    assert r["mean"] == pytest.approx(((2.0 + 4.0) / 2 + -1.0) / 2)
    assert r["per_annotator"] == {"a": 3.0, "b": -1.0} and r["n_annotators_positive"] == 1


def test_cli_boundary_joint_blocks(tmp_path):
    pytest.importorskip("pyarrow")
    rng = np.random.default_rng(42)
    sm, bd, cuts, dur = _films_with_events(rng, n_films=6)
    other = SpaceMatrix(name="h", labels=sm.labels, X=rng.normal(size=(sm.n, 3)), features=["h_0", "h_1", "h_2"])
    fp = tmp_path / "grid_frames_features.parquet"
    pd.concat([_long_grid(sm, "x"), _long_grid(other, "x")]).to_parquet(fp, index=False)
    paths = {}
    for name, df in (("b", bd), ("c", cuts), ("d", dur)):
        paths[name] = tmp_path / f"{name}.csv"
        df.to_csv(paths[name], index=False)
    out = tmp_path / "out"
    assert main(["bench", "boundary", "--features", str(fp), "--model", "g,h", "--window", "0.5", "--boundaries",
                 str(paths["b"]), "--level", "C", "--cuts", str(paths["c"]), "--durations", str(paths["d"]), "-o",
                 str(out), "--tag", "joint", "--n-boot", "50", "--n-perm", "100"]) == 0
    side = json.loads((out / "boundary__joint.json").read_text())
    assert side["summary"]["n_films"] == 6 and side["summary"]["change"]["n_boundaries"] == 36


def test_compare_boundary_paired_on_shared_film_draws():
    from psytwill.bench.boundary import boundary, compare_boundary

    rng = np.random.default_rng(43)
    sm, bd, cuts, dur = _films_with_events(rng)
    a, _ = boundary(sm, bd, cuts, dur, level="C", window=0.5, n_perm=100, n_boot=50)
    weak = SpaceMatrix(name="w", labels=sm.labels, X=sm.X + 3 * rng.normal(size=sm.X.shape), features=sm.features)
    b, _ = boundary(weak, bd, cuts, dur, level="C", window=0.5, n_perm=100, n_boot=50)
    _, same = compare_boundary(a, a, n_boot=100)
    assert same["change"]["diff"]["mean"] == 0 and same["change"]["ratio"]["lo"] == pytest.approx(1.0)
    _, s = compare_boundary(a, b, n_boot=300)
    assert s["change"]["diff"]["lo"] > 0 and s["change"]["ratio"]["mean"] > 1


# ------------------------------------------------ non-finite scores, drop-ids before screening


def test_identify_refuses_a_non_finite_score():
    # a NaN correct score used to rank first (nothing compares above it) and a NaN distractor counted as beaten
    S = np.array([[np.nan, 0.5, 0.2], [0.9, np.nan, 0.1]])
    with pytest.raises(BenchError, match="non-finite"):
        identify(S, np.array([0, 0]))
    # a non-finite cell outside the candidate mask is not scored, so it does not stop the run
    S = np.array([[1.0, 0.5, np.nan]])
    r = identify(S, np.array([0]), np.array([[True, True, False]])).iloc[0]
    assert r["n_candidates"] == 2 and r["pct_beaten"] == 1.0


def test_drop_ids_leave_a_concatenated_arm_before_its_columns_are_screened_and_scaled(tmp_path):
    pytest.importorskip("pyarrow")
    from psytwill.bench.cli import _load

    rng = np.random.default_rng(13)
    ids = [f"s{i}" for i in range(20)]
    a = _sm("a", ids, rng.normal(size=(20, 3)) * 100)
    Xb = rng.normal(size=(20, 2))
    Xb[4, 1] = np.nan  # a null on an item that is dropped
    Xb[7, 0] = 1e3  # an outlier on another dropped item
    b = _sm("b", ids, Xb)
    fp = tmp_path / "x_features.parquet"
    pd.concat([_long(a, "v").drop(columns="chunk_idx"), _long(b, "v").drop(columns="chunk_idx")]).to_parquet(fp)
    sm, _ = _load([fp], "a+b", "stimulus_id", drop={"s4", "s7"})
    assert sm.n == 18 and "s4" not in sm.labels and sm.dim == 5  # b's second column survives
    np.testing.assert_allclose(sm.X.mean(0), 0, atol=1e-12)
    np.testing.assert_allclose(sm.X.std(0), 1, atol=1e-12)


def test_boundary_scores_a_film_with_no_cut():
    from psytwill.bench.boundary import boundary

    rng = np.random.default_rng(44)
    sm, bd, cuts, dur = _films_with_events(rng)
    items, _ = boundary(sm, bd, cuts[cuts["stimulus_id"] != "film0"], dur, level="C", window=0.5, n_perm=50,
                        n_boot=20)
    f0 = items[items["stimulus_id"] == "film0"]
    assert len(f0) == 6 and not f0["dropped"].any() and (f0["n_pool"] >= 3).all()


@pytest.mark.parametrize("k", ["query_segments", "query_window", "drop_ids"])
def test_compare_refuses_retrieval_runs_that_pooled_or_dropped_the_query_side_differently(k):
    base = {"n_splits": 5, "seed": 0, "within_stimulus": True, "target_segments": "s.csv", "target_window": 0.5,
            "query_segments": "s.csv", "query_window": 1.0, "drop_ids": None}
    C.check_params("retrieval", base, dict(base))
    with pytest.raises(BenchError, match=k):
        C.check_params("retrieval", base, base | {k: "other"})


def test_split_half_reliability_survives_anticorrelated_halves_and_ignores_non_raters():
    from psytwill.bench.rating import split_half_reliability

    # two participants rate one way, two the opposite: some halves correlate at exactly -1
    R = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [3.0, 2.0, 1.0], [3.0, 2.0, 1.0]])
    rel = split_half_reliability(R, n_splits=50)
    assert np.isnan(rel["reliability"]) or rel["reliability"] < 1
    # an affine anti-correlated pair whose floating-point r lands just above -1 is undefined too, not ~ -1e15
    x = np.array([1.0, 2.0, 4.0])
    y = -1.3 * x + 0.1
    assert -1 < np.corrcoef(x, y)[0, 1] < -1 + 1e-12
    near = split_half_reliability(np.array([x, x, y, y]), n_splits=50)
    assert near["lo"] >= -1e6 and near["reliability"] == pytest.approx(1.0)
    # a participant who rated nothing on this dimension is not one of its raters
    rng = np.random.default_rng(25)
    truth = rng.normal(size=40)
    raters = truth + 0.5 * rng.normal(size=(6, 40))
    with_blank = np.vstack([raters, np.full((6, 40), np.nan)])
    a = split_half_reliability(raters, n_splits=30, seed=1)
    b = split_half_reliability(with_blank, n_splits=30, seed=1)
    assert b["half_size"] == 3 and b["reliability"] == pytest.approx(a["reliability"])
    with pytest.raises(BenchError, match="at least 4"):
        split_half_reliability(np.vstack([raters[:3], np.full((3, 40), np.nan)]))


def _shared_space_pairs(rng, n_img=40, subjects=2):
    """Each subject pairs every image once with a random word, in one shared space."""
    Z = rng.normal(size=(n_img, 4))
    image = _sm("img", [f"img{i:03d}" for i in range(n_img)], Z)
    word = _sm("w", [f"w{i:03d}" for i in range(n_img)], Z + 0.3 * rng.normal(size=Z.shape))
    rows = []
    for s in range(subjects):
        for i, j in zip(range(n_img), rng.permutation(n_img)):
            c = Z[i] @ Z[j] / (np.linalg.norm(Z[i]) * np.linalg.norm(Z[j]))
            rows.append({"subject": f"s{s}", "image_id": f"img{i:03d}", "word_id": f"w{j:03d}",
                         "rating": c + 0.2 * rng.normal(), "recall": rng.normal()})
    return image, word, pd.DataFrame(rows)


def test_congruence_zero_shot_leaves_out_an_undefined_cosine_and_records_cosine():
    rng = np.random.default_rng(26)
    image, word, pairs = _shared_space_pairs(rng)
    X = image.X.copy()
    X[0] = 0.0  # an all-zero embedding has no direction
    image = _sm("img", image.labels, X)
    items, s = congruence(image, word, pairs, ["rating"], mode="zero-shot", metric="correlation", n_boot=50)
    hit = items["image_id"] == "img000"
    assert hit.any() and items.loc[hit, "congruence"].isna().all()
    for sub in s["rating"]["per_subject"].values():
        assert np.isfinite(sub["rho"])  # one undefined pair does not void its subject
    assert s["rating"]["per_subject"]["s0"]["n"] == int(((items["subject"] == "s0") & ~hit).sum())
    assert s["metric"] == "cosine"  # zero-shot always reads cosine, whatever --metric says


def test_congruence_bootstrap_of_an_outcome_does_not_depend_on_the_others_listed():
    rng = np.random.default_rng(27)
    image, word, pairs = _shared_space_pairs(rng)
    _, both = congruence(image, word, pairs, ["rating", "recall"], mode="zero-shot", n_boot=50)
    _, alone = congruence(image, word, pairs, ["recall"], mode="zero-shot", n_boot=50)
    assert both["recall"]["lo"] == alone["recall"]["lo"] and both["recall"]["hi"] == alone["recall"]["hi"]
    a, _ = congruence(image, word, pairs, ["rating", "recall"], mode="zero-shot", n_boot=10)
    b = a.assign(congruence=a["congruence"] + rng.normal(size=len(a)))
    _, c_both = C.compare_congruence(a, b, ["rating", "recall"], n_boot=50)
    _, c_alone = C.compare_congruence(a, b, ["recall"], n_boot=50)
    assert c_both["recall"]["diff"] == c_alone["recall"]["diff"]


def test_compare_congruence_refuses_runs_scored_against_different_outcomes():
    rng = np.random.default_rng(28)
    image, word, pairs = _shared_space_pairs(rng)
    a, _ = congruence(image, word, pairs, ["rating"], mode="zero-shot", n_boot=10)
    b = a.assign(rating=a["rating"] + 1.0)
    with pytest.raises(BenchError, match="different"):
        C.compare_congruence(a, b, ["rating"], n_boot=10)
    with pytest.raises(BenchError, match="outcome"):
        C.compare_congruence(a, b.drop(columns="rating"), ["rating"], n_boot=10)


def test_compare_congruence_leaves_out_an_undefined_congruence():
    rng = np.random.default_rng(29)
    image, word, pairs = _shared_space_pairs(rng)
    a, _ = congruence(image, word, pairs, ["rating"], mode="zero-shot", n_boot=10)
    b = a.copy()
    b.loc[0, "congruence"] = np.nan
    _, s = C.compare_congruence(a, b, ["rating"], n_boot=20)
    assert all(np.isfinite(v["diff"]) for v in s["rating"]["per_subject"].values())
    # the interval's n counts the pairs it was drawn from, not the one left out
    assert s["rating"]["diff"]["n"] == int(a["rating"].notna().sum()) - 1


def test_boundary_drops_a_boundary_with_fewer_than_min_pool_controls():
    from psytwill.bench.boundary import MIN_POOL, match

    rng = np.random.default_rng(45)
    v = rng.normal(size=30)  # 15 s at 0.5 s bins
    df = match({"f": v}, {"f": np.array([7.5])}, {"f": np.array([7.5])}, {"f": np.array([7.5, 12.25])},
               {"f": "a"}, window=0.5, tol=1.0, exclude=2.0)
    r = df.iloc[0]
    assert 0 < r["n_pool"] < MIN_POOL  # two controls, 12.0 and 12.5 s, at the widest caliper
    assert r["dropped"] and np.isnan(r["delta"])


def test_cli_boundary_reports_a_subset_with_too_few_films(tmp_path):
    pytest.importorskip("pyarrow")
    rng = np.random.default_rng(46)
    sm, bd, _, dur = _films_with_events(rng, n_films=4)
    cuts = bd[["stimulus_id", "onset"]].rename(columns={"onset": "time"})  # every boundary sits on a cut
    fp = tmp_path / "grid_frames_features.parquet"
    _long_grid(sm, "x").to_parquet(fp, index=False)
    paths = {}
    for name, df in (("b", bd), ("c", cuts), ("d", dur)):
        paths[name] = tmp_path / f"{name}.csv"
        df.to_csv(paths[name], index=False)
    out = tmp_path / "out"
    assert main(["bench", "boundary", "--features", str(fp), "--model", "g", "--window", "0.5", "--boundaries",
                 str(paths["b"]), "--level", "C", "--cuts", str(paths["c"]), "--durations", str(paths["d"]), "-o",
                 str(out), "--tag", "oncut", "--n-boot", "20", "--n-perm", "50"]) == 0
    side = json.loads((out / "boundary__oncut.json").read_text())
    assert side["summary"]["change"]["far_from_cut_film_sd"] == {"n_films": 0}


def test_cli_retrieval_records_both_sides_of_one_concatenated_spec(tmp_path):
    pytest.importorskip("pyarrow")
    rng = np.random.default_rng(47)
    ids = [f"s{i:02d}" for i in range(40)]
    Z = rng.normal(size=(40, 4))
    tables = {}
    for side, nan_col in (("q", False), ("t", True)):
        Xb = Z @ rng.normal(size=(4, 3)) + 0.1 * rng.normal(size=(40, 3))
        if nan_col:
            Xb[3, 2] = np.nan
        a = _sm("a", ids, Z @ rng.normal(size=(4, 5)) + 0.1 * rng.normal(size=(40, 5)))
        tables[side] = tmp_path / f"{side}_features.parquet"
        pd.concat([_long(a, "v"), _long(_sm("b", ids, Xb), "v")]).drop(columns="chunk_idx").to_parquet(tables[side])
    out = tmp_path / "out"
    assert main(["bench", "retrieval", "--query-features", str(tables["q"]), "--query-model", "a+b",
                 "--target-features", str(tables["t"]), "--target-model", "a+b", "--target-key", "stimulus_id",
                 "-o", str(out), "--tag", "self", "--n-boot", "20"]) == 0
    rec = json.loads((out / "retrieval__self.json").read_text())["summary"]["concatenated"]["a+b"]
    assert rec["query"]["nan_columns_dropped"]["b"] == 0 and rec["target"]["nan_columns_dropped"]["b"] == 1


def _rating_runs(rng, ids):
    from psytwill.bench.rating import rating

    X = rng.normal(size=(len(ids), 4))
    R = pd.DataFrame([(f"p{p}", s, float(X[k, 0] + rng.normal()), float(rng.normal()))
                      for p in range(4) for k, s in enumerate(ids)],
                     columns=["participant", "stimulus_id", "valence", "arousal"])
    good, _ = rating(_sm("g", ids, X), R, ["valence"], n_boot=20, n_reliability_splits=5)
    noisy, _ = rating(_sm("n", ids, X + 2 * rng.normal(size=X.shape)), R, ["valence"], n_boot=20,
                      n_reliability_splits=5)
    return X, R, good, noisy


def test_compare_rating_joins_ids_read_back_as_numbers():
    from psytwill.bench.rating import compare_rating

    rng = np.random.default_rng(48)
    ids = [str(k) for k in range(1, 31)]
    _, _, good, noisy = _rating_runs(rng, ids)
    back = noisy.assign(stimulus_id=noisy["stimulus_id"].astype(int))  # what a default read_csv gives
    _, s = compare_rating(good, back, n_boot=50)
    _, ref = compare_rating(good, noisy, n_boot=50)
    assert s["valence"]["diff"] == ref["valence"]["diff"]


def test_cli_compare_rating_keeps_zero_padded_ids(tmp_path):
    pytest.importorskip("pyarrow")
    rng = np.random.default_rng(49)
    ids = [f"{k:03d}" for k in range(1, 31)]
    X, R, _, _ = _rating_runs(rng, ids)
    fp = tmp_path / "set_features.parquet"
    pd.concat([_long(_sm("g", ids, X), "v"), _long(_sm("n", ids, X + 2 * rng.normal(size=X.shape)), "v")]).drop(
        columns="chunk_idx").to_parquet(fp)
    rp = tmp_path / "ratings.parquet"
    R.to_parquet(rp)
    out = tmp_path / "out"
    for m in ("g", "n"):
        assert main(["bench", "rating", "--features", str(fp), "--model", m, "--ratings", str(rp), "--outcomes",
                     "valence", "-o", str(out), "--tag", m, "--n-boot", "20", "--n-reliability-splits", "5"]) == 0
    assert main(["bench", "compare", str(out / "rating__g.json"), str(out / "rating__n.json"), "-o", str(out),
                 "--tag", "g-n", "--n-boot", "20"]) == 0
    joined = pd.read_csv(out / "compare_rating__g-n.items.csv", dtype={"stimulus_id": str})
    assert set(joined["stimulus_id"]) == set(ids)


def test_reconstruct_counts_fit_rows_after_incomplete_rows_are_dropped():
    from psytwill.bench.reconstruct import MIN_FIT_ROWS, fit_reconstruction

    rng = np.random.default_rng(50)
    n = MIN_FIT_ROWS + 20
    ids = [f"img{i:04d}" for i in range(n)]
    S = rng.normal(size=(n, 4))
    Y = S @ rng.normal(size=(4, 6))
    Y[:40, 0] = np.nan  # declared nulls leave fewer complete rows than the floor
    with pytest.raises(BenchError, match="fit rows"):
        fit_reconstruction(_sm("V", ids, S), _sm("m", ids, Y), cv_rows=200)


def test_select_best_refuses_a_retrieval_statistic_where_higher_is_not_better():
    rng = np.random.default_rng(51)
    q, t = _segment_sets(rng)
    good, _ = retrieval(q, t, within_stimulus=True, n_boot=20)
    bad, _ = retrieval(_sm("q", q.labels, rng.normal(size=q.X.shape)), t, within_stimulus=True, n_boot=20)
    for stat in ("rank", "n_candidates", "fold"):
        with pytest.raises(BenchError, match="pct_beaten"):
            select_best({"good": good, "bad": bad}, "retrieval", statistic=stat, within_stimulus=True, n_splits=4)


def test_next_window_counts_scored_films_and_refuses_when_none_has_a_candidate():
    rng = np.random.default_rng(52)
    long_ = _films(rng, n_films=4, T=40)
    short = _sm("m", [f"short|{t * 0.5}" for t in range(5)], rng.normal(size=(5, 12)))
    emb = _sm("m", long_.labels + short.labels, np.vstack([long_.X, short.X]))
    items, s = next_window(emb, horizon=1, gap=4, n_boot=20, window=0.5)
    assert "short" not in set(items["stimulus_id"])  # 5 bins leave no candidate beyond the gap
    assert s["n_films"] == 4
    shorts = _sm("m", short.labels + [lab.replace("short", "other") for lab in short.labels],
                 np.vstack([short.X, short.X[::-1]]))
    with pytest.raises(BenchError, match="candidate"):
        next_window(shorts, horizon=1, gap=4, n_boot=20, window=0.5)


def test_write_reconstruction_keeps_a_string_key_column(tmp_path):
    pytest.importorskip("pyarrow")
    from psytwill.bench.core import fit_map
    from psytwill.bench.reconstruct import write_reconstruction

    rng = np.random.default_rng(53)
    lm = fit_map(rng.normal(size=(30, 3)), rng.normal(size=(30, 2)))
    labels = [f"w{i}|{v}" for i in range(5) for v in ("f", "m")]
    apply = _sm("pspace_a", labels, rng.normal(size=(10, 3)))
    member = _sm("m", labels, rng.normal(size=(10, 2)))
    out = tmp_path / "r_m_features.parquet"
    write_reconstruction(lm, apply, name="r_m", member=member, key=["stimulus_id", "voice"], out=out, provenance={})
    df = pd.read_parquet(out)
    assert set(df["voice"]) == {"f", "m"} and len(df) == 10 * 2


def test_cli_rating_reads_zero_padded_ids_from_a_csv(tmp_path):
    pytest.importorskip("pyarrow")
    rng = np.random.default_rng(54)
    ids = [f"{k:03d}" for k in range(1, 31)]
    X, R, _, _ = _rating_runs(rng, ids)
    fp = tmp_path / "set_features.parquet"
    _long(_sm("g", ids, X), "v").drop(columns="chunk_idx").to_parquet(fp)
    rp = tmp_path / "ratings.csv"
    R.to_csv(rp, index=False)
    out = tmp_path / "out"
    assert main(["bench", "rating", "--features", str(fp), "--model", "g", "--ratings", str(rp), "--outcomes",
                 "valence", "-o", str(out), "--tag", "g", "--n-boot", "20", "--n-reliability-splits", "5"]) == 0


def test_cli_compare_and_select_keep_zero_padded_ids(tmp_path):
    pytest.importorskip("pyarrow")
    rng = np.random.default_rng(55)
    q, t, _ = _pair_sets(rng, n=60)
    pad = {lab: lab[1:] for lab in q.labels}  # "s007" -> "007": numeric-looking ids
    q = _sm("q", [pad[lab] for lab in q.labels], q.X)
    t = _sm("t", [pad[lab.split("|")[0]] + "|" + lab.split("|")[1] for lab in t.labels], t.X)
    noisy = _sm("qn", q.labels, rng.normal(size=q.X.shape))
    qp, tp = tmp_path / "q_features.parquet", tmp_path / "t_chunks_features.parquet"
    pd.concat([_long(q, "viz2psy"), _long(noisy, "viz2psy")]).drop(columns="chunk_idx").to_parquet(qp, index=False)
    _long(t, "word2psy").to_parquet(tp, index=False)
    out = tmp_path / "out"
    for m in ("q", "qn"):
        assert main(["bench", "retrieval", "--query-features", str(qp), "--query-model", m, "--target-features",
                     str(tp), "--target-model", "t", "-o", str(out), "--tag", f"m_{m}", "--n-boot", "20"]) == 0
    a, b = str(out / "retrieval__m_q.json"), str(out / "retrieval__m_qn.json")
    assert main(["bench", "compare", a, b, "-o", str(out), "--tag", "q-qn", "--n-boot", "20"]) == 0
    assert main(["bench", "select", a, b, "--statistic", "pct_beaten", "-o", str(out), "--tag", "b2"]) == 0
    for f in ("compare_retrieval__q-qn.items.csv", "retrieval__b2.items.csv"):
        assert set(pd.read_csv(out / f, dtype={"stimulus_id": str})["stimulus_id"]) == set(q.labels)



def test_cli_compare_and_select_refuse_runs_from_different_bench_schemas(tmp_path, capsys):
    import json

    from psytwill.bench import BENCH_SCHEMA_VERSION

    pytest.importorskip("pyarrow")
    rng = np.random.default_rng(62)
    q, t, _ = _pair_sets(rng, n=40)
    noisy = _sm("qn", q.labels, rng.normal(size=q.X.shape))
    qp, tp = tmp_path / "q_features.parquet", tmp_path / "t_chunks_features.parquet"
    pd.concat([_long(q, "viz2psy"), _long(noisy, "viz2psy")]).drop(columns="chunk_idx").to_parquet(qp, index=False)
    _long(t, "word2psy").to_parquet(tp, index=False)
    out = tmp_path / "out"
    for m in ("q", "qn"):
        assert main(["bench", "retrieval", "--query-features", str(qp), "--query-model", m, "--target-features",
                     str(tp), "--target-model", "t", "-o", str(out), "--tag", f"m_{m}", "--n-boot", "20"]) == 0
    a, b = out / "retrieval__m_q.json", out / "retrieval__m_qn.json"
    assert json.loads(a.read_text())["bench_schema_version"] == BENCH_SCHEMA_VERSION == "0.3"
    side = json.loads(b.read_text())
    compare = ["bench", "compare", str(a), str(b), "-o", str(out), "--n-boot", "20"]
    select = ["bench", "select", str(a), str(b), "--statistic", "pct_beaten", "-o", str(out)]
    for older in ("0.2", None):  # an older schema, or none recorded
        b.write_text(json.dumps({k: v for k, v in side.items() if k != "bench_schema_version"}
                                | ({} if older is None else {"bench_schema_version": older})))
        capsys.readouterr()
        assert main([*compare, "--tag", "x"]) == 1
        err = capsys.readouterr().err
        assert "different bench schemas" in err and "rerun the older side (b)" in err
        assert main([*select, "--tag", "x"]) == 1
        assert f"rerun the older side ({b})" in capsys.readouterr().err
    assert not list(out.glob("*__x.json"))  # nothing written
    b.write_text(json.dumps(side))  # the same schema on both sides passes
    assert main([*compare, "--tag", "y"]) == 0
    assert main([*select, "--tag", "y"]) == 0


def test_cli_select_refuses_older_member_runs_and_compare_carries_their_schema(tmp_path, capsys):
    import json

    from psytwill.bench import BENCH_SCHEMA_VERSION

    pytest.importorskip("pyarrow")
    rng = np.random.default_rng(63)
    q, t, _ = _pair_sets(rng, n=40)
    noisy = _sm("qn", q.labels, rng.normal(size=q.X.shape))
    qp, tp = tmp_path / "q_features.parquet", tmp_path / "t_chunks_features.parquet"
    pd.concat([_long(q, "viz2psy"), _long(noisy, "viz2psy")]).drop(columns="chunk_idx").to_parquet(qp, index=False)
    _long(t, "word2psy").to_parquet(tp, index=False)
    out = tmp_path / "out"
    for m in ("q", "qn"):
        assert main(["bench", "retrieval", "--query-features", str(qp), "--query-model", m, "--target-features",
                     str(tp), "--target-model", "t", "-o", str(out), "--tag", f"m_{m}", "--n-boot", "20"]) == 0
    a, b = out / "retrieval__m_q.json", out / "retrieval__m_qn.json"
    older = "0.2"
    assert older != BENCH_SCHEMA_VERSION
    for p in (a, b):  # both member runs written under an older schema
        p.write_text(json.dumps(json.loads(p.read_text()) | {"bench_schema_version": older}))
    # select re-runs current fold logic, so older member runs are refused, not relabelled
    capsys.readouterr()
    assert main(["bench", "select", str(a), str(b), "--statistic", "pct_beaten", "-o", str(out),
                 "--tag", "b2"]) == 1
    assert "rerun the member runs" in capsys.readouterr().err
    assert not (out / "retrieval__b2.json").exists()
    # compare only reads its runs, so it carries their schema
    assert main(["bench", "compare", str(a), str(b), "-o", str(out), "--n-boot", "20", "--tag", "ab"]) == 0
    ab = out / "compare_retrieval__ab.json"
    assert json.loads(ab.read_text())["bench_schema_version"] == older
    # current member runs select fine, stamped current
    for m in ("q", "qn"):
        assert main(["bench", "retrieval", "--query-features", str(qp), "--query-model", m, "--target-features",
                     str(tp), "--target-model", "t", "-o", str(out), "--tag", f"c_{m}", "--n-boot", "20"]) == 0
    assert main(["bench", "select", str(out / "retrieval__c_q.json"), str(out / "retrieval__c_qn.json"),
                 "--statistic", "pct_beaten", "-o", str(out), "--tag", "b2c"]) == 0
    assert json.loads((out / "retrieval__b2c.json").read_text())["bench_schema_version"] == BENCH_SCHEMA_VERSION


def test_check_schema_names_every_older_run():
    from psytwill.bench.compare import check_schema

    check_schema({"a": {"bench_schema_version": "0.2"}, "b": {"bench_schema_version": "0.2"}})  # agree: fine
    with pytest.raises(BenchError, match=r"rerun the older side \(r1, r3\)"):
        check_schema({"r1": {"bench_schema_version": "0.2"}, "r2": {"bench_schema_version": "0.10"},
                      "r3": {}})

# ------------------------------------------------ boundary windows on the grid


def test_boundary_window_spans_as_many_bins_as_a_control_window():
    from psytwill.bench.boundary import match

    # a null: the statistic spikes at every cut bin and nowhere else, and boundaries sit on cuts, off the grid
    window, tol = 0.5, 1.0
    v = np.zeros(400)
    cuts = np.arange(10, 190, 7.0) + 0.23
    v[np.floor(cuts / window).astype(int)] = 1.0
    bt = cuts[::3]
    df = match({"f": v}, {"f": bt}, {"f": bt}, {"f": cuts}, {"f": "a"}, window=window, tol=tol, exclude=2.0)
    kept = df[~df["dropped"]]
    assert len(kept) == len(bt)
    # both windows hold the one spike among 5 bins, so nothing tied to the boundaries is left
    np.testing.assert_allclose(kept["window_value"], 1 / 5)
    np.testing.assert_allclose(kept["delta"], 0.0, atol=1e-12)


def test_boundary_too_near_a_film_edge_for_a_full_window_is_dropped_and_counted():
    from psytwill.bench.boundary import boundary, match

    rng = np.random.default_rng(47)
    v = rng.normal(size=60)  # 30 s at 0.5 s bins; half = 2 bins
    b = np.array([0.6, 15.0, 29.1])  # bins 1 and 58 are within 2 bins of an end
    df = match({"f": v}, {"f": b}, {"f": b}, {"f": np.array([])}, {"f": "a"}, window=0.5, tol=1.0, exclude=2.0)
    assert df["dropped"].tolist() == [True, False, True]
    assert df.loc[df["dropped"], "delta"].isna().all() and df.loc[df["dropped"], "window_value"].isna().all()
    sm, bd, cuts, dur = _films_with_events(rng, n_films=4)
    bd = pd.concat([bd, pd.DataFrame([("film0", "C", 0.5, "a1")], columns=bd.columns)], ignore_index=True)
    items, s = boundary(sm, bd, cuts, dur, level="C", window=0.5, n_perm=20, n_boot=10)
    edge = items[(items["stimulus_id"] == "film0") & (items["time"] == 0.5)]
    assert edge["dropped"].all() and s["change"]["n_dropped"] >= 1


def test_compare_retrieval_marks_top1_not_comparable_across_candidate_counts():
    rng = np.random.default_rng(56)
    n = 100
    Z = rng.normal(size=(n, 8))
    ids = [f"s{i:03d}" for i in range(n)]
    q = _sm("q", ids, Z + 0.8 * rng.normal(size=Z.shape))
    t = _sm("t", ids, Z + 0.8 * rng.normal(size=Z.shape))
    zs, _ = retrieval(q, t, mode="zero-shot", n_boot=20)  # every item among 100 candidates
    mp, _ = retrieval(q, t, mode="mapped", n_boot=20)  # among its fold's 20
    _, s = C.compare_retrieval(zs, mp, within_stimulus=False, n_boot=100,
                               subsets={"some": set(ids[:30])})
    for block in (s, s["subsets"]["some"]):
        assert block["top1_comparable"] is False and block["top1"]["verdict"] == "n/a"
        assert np.isfinite(block["top1"]["diff"]["mean"])  # the difference itself is still reported
        assert block["pct_beaten"]["verdict"] in {"win", "loss", "tie"}
    mp2, _ = retrieval(_sm("q", ids, Z + 1.5 * rng.normal(size=Z.shape)), t, mode="mapped", n_boot=20)
    _, same = C.compare_retrieval(mp, mp2, within_stimulus=False, n_boot=100)
    assert same["top1_comparable"] is True and same["top1"]["verdict"] in {"win", "loss", "tie"}


# ------------------------------------------------ the seed sets grouped folds too


def test_grouped_folds_follow_the_seed_and_keep_groups_whole():
    from psytwill.bench.core import folds

    g = np.repeat(np.arange(10), 3)  # 10 groups of 3 rows

    def test_sets(seed):
        return sorted(tuple(sorted(set(g[te]))) for _, te in folds(g, 5, seed))

    assert test_sets(0) == test_sets(0)
    assert test_sets(0) != test_sets(123)
    for _, te in folds(g, 5, 7):
        assert all((g == k).sum() == (g[te] == k).sum() for k in set(g[te]))  # a group is never split
    assert len({k for _, te in folds(g, 5, 7) for k in g[te]}) == 10


def test_nextwindow_ridge_folds_follow_the_seed():
    rng = np.random.default_rng(57)
    emb = _films(rng, n_films=10, T=30)
    kw = {"horizon": 1, "predictors": ("ridge",), "n_boot": 5, "n_splits": 5}
    a, _ = next_window(emb, seed=0, **kw)
    a2, _ = next_window(emb, seed=0, **kw)
    b, _ = next_window(emb, seed=5, **kw)
    pd.testing.assert_frame_equal(a, a2)
    assert not np.allclose(a["pct_beaten"], b["pct_beaten"])


# ------------------------------------------------ odd-one-out ties share the credit


def test_oddoneout_tie_gives_fractional_credit_whatever_the_column_order():
    emb = _sm("k", ["a", "b", "c"], np.ones((3, 4)))  # every pair is equally similar
    tri = pd.DataFrame([{"item1": "a", "item2": "b", "item3": "c", "odd": o} for o in ("a", "b", "c")])
    items, s = oddoneout(emb, tri, n_boot=10)
    np.testing.assert_allclose(items["correct"], 1 / 3)
    assert s["accuracy"]["mean"] == pytest.approx(1 / 3) and s["n_tied"] == 3 and items["tied"].all()
    # a two-way tie for most similar: half credit for either of the two named, none for the third
    X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])  # a.c == b.c > a.b: tie between leaving out a and b
    two = pd.DataFrame([{"item1": "a", "item2": "b", "item3": "c", "odd": o} for o in ("a", "b", "c")])
    items, _ = oddoneout(_sm("t", ["a", "b", "c"], X), two, n_boot=10)
    np.testing.assert_allclose(items["correct"], [0.5, 0.5, 0.0])
    # no tie: the full hit or miss as before
    X = np.array([[1.0, 0.0], [1.0, 0.1], [0.0, 1.0]])
    items, _ = oddoneout(_sm("u", ["a", "b", "c"], X), two, n_boot=10)
    assert items["correct"].tolist() == [0.0, 0.0, 1.0] and not items["tied"].any()


# ------------------------------------------------ prototypes keep their rows' magnitude


def test_prototypes_average_directions_and_keep_the_rows_mean_norm():
    from psytwill.bench.core import prototypes

    # a 1-D model with one row per item is its rows, not their signs
    one = _sm("k", ["a", "b", "c", "d"], np.array([[0.1], [3.0], [-2.0], [0.0]]))
    ids, P, n = prototypes(one)
    assert ids == ["a", "b", "c", "d"] and n.tolist() == [1, 1, 1, 1]
    np.testing.assert_allclose(P[:, 0], [0.1, 3.0, -2.0, 0.0])
    # replicates: the mean of unit directions (a long row does not steer it), times the rows' mean norm
    rep = _sm("r", ["x|0", "x|1", "y|0"], np.array([[3.0, 4.0], [0.0, 1.0], [0.0, -2.0]]))
    ids, P, n = prototypes(rep)
    assert ids == ["x", "y"] and n.tolist() == [2, 1]
    np.testing.assert_allclose(P[0], np.array([0.3, 0.9]) * 3.0)
    np.testing.assert_allclose(P[1], [0.0, -2.0])


# ------------------------------------------------ RDM ceilings average ranks, not raw dissimilarities


def test_rdm_ceilings_ignore_each_participants_response_scale():
    from psytwill.bench.rdm import rdm

    rng = np.random.default_rng(58)
    ids, Z, pairs = _judged(rng, n=12, n_part=3, noise=1.5)
    emb = _sm("g", ids, Z)
    _, s = rdm(emb, pairs, n_boot=30)
    # one participant answers on a 1000x wider, monotonically warped scale: only ranks are read
    wide = pairs.assign(dissimilarity=np.where(pairs["participant"] == "p1",
                                               np.exp(pairs["dissimilarity"]) * 1000, pairs["dissimilarity"]))
    _, s2 = rdm(emb, wide, n_boot=30)
    for key in ("ceiling_lower", "ceiling_upper", "share_of_ceiling_lower", "share_of_ceiling_upper"):
        for f in ("mean", "lo", "hi"):
            assert s2[key][f] == pytest.approx(s[key][f])
    assert s2["rho"] == s["rho"]


def _exact_scaled_rank_mean(rows: pd.DataFrame, cols: list, full: pd.DataFrame | None = None) -> np.ndarray:
    """Per row of a (pair x participant) table, the mean over ``cols`` of rank / (m + 1), as the float of the
    exact fraction. Ranks are taken over each participant's judged pairs in ``full`` (default ``rows``).

    A float mean (pandas) is not a reference here: r0/46 + r1/46 can split pairs whose exact means tie.
    """
    from fractions import Fraction

    full = rows if full is None else full
    sc = {}
    for c in cols:
        x = full[c].dropna()
        sc[c] = {i: Fraction(int(round(2 * v)), 2 * (len(x) + 1)) for i, v in x.rank().items()}
    out = []
    for i in rows.index:
        v = [sc[c][i] for c in cols if i in sc[c]]
        out.append(float(sum(v) / len(v)) if v else np.nan)
    return np.array(out)


def test_rdm_ceilings_rank_each_participant_over_the_pairs_they_judged():
    from scipy.stats import spearmanr

    from psytwill.bench.rdm import rdm

    rng = np.random.default_rng(59)
    ids, Z, pairs = _judged(rng, n=10, n_part=3, noise=1.0)
    keep = (pairs["participant"] != "p2") | (rng.random(len(pairs)) < 0.5)  # p2 judged about half the pairs
    part = pairs[keep].reset_index(drop=True)
    _, s = rdm(_sm("g", ids, Z), part, n_boot=10)
    w = part.pivot_table(index=["image_a", "image_b"], columns="participant", values="dissimilarity")
    r = w.rank()  # each participant ranked over the pairs they judged; unjudged stay NaN
    moved = 0
    for c in w.columns:
        ok = w[c].notna()
        # ... and scaled to (0, 1) over those m pairs, r / (m + 1)
        up = spearmanr(w[c][ok], _exact_scaled_rank_mean(w[ok], list(w.columns), full=w))[0]
        loo = spearmanr(w[c][ok], _exact_scaled_rank_mean(w[ok], [q for q in w.columns if q != c], full=w))[0]
        assert s["per_participant"][c]["ceiling_upper"] == pytest.approx(up)
        assert s["per_participant"][c]["ceiling_lower"] == pytest.approx(loo)
        # plain ranks would let p0 and p1, with about twice p2's pairs, weigh about twice as much
        plain_up = spearmanr(w[c][ok], r[ok].mean(axis=1))[0]
        moved += abs(up - plain_up) > 1e-3
    assert moved  # the pair-count weighting moved a ceiling, and it is gone


def test_rdm_ceilings_on_complete_rdms_are_the_plain_rank_ceilings_with_ties_kept():
    from scipy.stats import spearmanr

    from psytwill.bench.rdm import rdm

    # coarse ratings: many tied ranks within a participant, and equal rank sums across participants
    rng = np.random.default_rng(60)
    ids = [f"i{k}" for k in range(7)]
    ii, jj = np.triu_indices(7, k=1)
    pairs = pd.DataFrame([(f"p{p}", ids[a], ids[b], float(rng.integers(1, 4))) for p in range(4)
                          for a, b in zip(ii, jj)], columns=["participant", "image_a", "image_b", "dissimilarity"])
    _, s = rdm(_sm("g", ids, rng.normal(size=(7, 3))), pairs, n_boot=5)
    w = pairs.pivot_table(index=["image_a", "image_b"], columns="participant", values="dissimilarity")
    # every participant judged all 21 pairs: scaling by 1/22 is one common constant (and not a power of two,
    # so a float sum of the scaled ranks would split exact ties)
    r = w.rank()
    for c in w.columns:
        up = spearmanr(w[c], r.mean(axis=1))[0]
        loo = spearmanr(w[c], r.drop(columns=c).mean(axis=1))[0]
        assert s["per_participant"][c]["ceiling_upper"] == pytest.approx(up, abs=1e-12)
        assert s["per_participant"][c]["ceiling_lower"] == pytest.approx(loo, abs=1e-12)


@pytest.mark.parametrize("sizes", [(15, 15, 12), (430, 426, 420, 418, 412, 400)])  # float64 path; Python-int path
def test_rdm_rank_means_are_the_exact_fraction_means(sizes):
    from psytwill.bench.rdm import _rank_means

    rng = np.random.default_rng(61)
    h = np.full((len(sizes), max(sizes)), np.nan)
    for k, m in enumerate(sizes):
        h[k, rng.permutation(h.shape[1])[:m]] = rng.integers(1, 5, size=m)  # coarse: ties everywhere
    mean_all, others = _rank_means(h)
    w = pd.DataFrame(h.T)
    np.testing.assert_array_equal(mean_all, _exact_scaled_rank_mean(w, list(w.columns)))  # bit for bit
    for k in w.columns:
        np.testing.assert_array_equal(others[k], _exact_scaled_rank_mean(w, [q for q in w.columns if q != k]))


# ------------------------------------------- efficiency: equal to the previous implementations
#
# Each reference below is the previous (dense or scalar) implementation, kept so the
# streaming or vectorised replacement is held to it on inputs that include the edge cases.


def _noise_ceiling_dense_reference(triplets, *, n_boot=2000, seed=0):
    from psytwill.bench.oddoneout import TRIPLET_COLUMNS

    tri = triplets.astype({c: str for c in TRIPLET_COLUMNS})
    key = ["|".join(sorted(t)) for t in zip(tri["item1"], tri["item2"], tri["item3"])]
    d = pd.DataFrame({"triplet": key, "odd": tri["odd"].to_numpy()})
    counts = d.groupby(["triplet", "odd"]).size().unstack(fill_value=0)
    n = counts.sum(axis=1)
    rep = counts[n >= 2]
    if rep.empty:
        raise BenchError("no triplet is answered more than once; a noise ceiling needs repeats")
    consistency = rep.max(axis=1) / rep.sum(axis=1)
    return {"ceiling": bootstrap_mean(consistency.to_numpy(), n_boot=n_boot, seed=seed),
            "n_triplets_repeated": int(len(rep)), "n_triplets_single": int((n < 2).sum()),
            "answers_per_triplet_median": float(rep.sum(axis=1).median()), "unit": "triplet"}


def _random_triplets(rng, n_items, n_unique, max_rep=4):
    names = np.array([f"it{i:03d}" for i in range(n_items)])
    tri = np.array([rng.choice(n_items, 3, replace=False) for _ in range(n_unique)])
    tri = np.repeat(tri, rng.integers(1, max_rep + 1, size=n_unique), axis=0)
    tri = np.array([rng.permutation(t) for t in tri])  # the same triplet listed in different orders
    odd = tri[np.arange(len(tri)), rng.integers(0, 3, len(tri))]
    return pd.DataFrame({"item1": names[tri[:, 0]], "item2": names[tri[:, 1]], "item3": names[tri[:, 2]],
                         "odd": names[odd]})


@pytest.mark.parametrize("case", ["random", "ties", "numeric_ids", "categorical", "one_repeated", "unsorted_index"])
def test_noise_ceiling_long_counts_equal_the_dense_table(case):
    rng = np.random.default_rng(70)
    df = _random_triplets(rng, 12, 60)
    if case == "ties":  # every repeated triplet split evenly: the modal share is a tie
        df = pd.DataFrame([("a", "b", "c", "a"), ("c", "b", "a", "b"), ("d", "e", "f", "d"), ("e", "f", "d", "e"),
                           ("e", "d", "f", "f"), ("x", "y", "z", "z")], columns=list(df.columns))
    elif case == "numeric_ids":
        df = df.apply(lambda c: c.str.removeprefix("it").astype("Int64"))
    elif case == "categorical":
        df = df.astype("category")
    elif case == "one_repeated":
        df = pd.DataFrame([("a", "b", "c", "c"), ("b", "c", "a", "c")], columns=list(df.columns))
    elif case == "unsorted_index":
        df = df.sample(frac=1, random_state=3).set_index(np.arange(len(df))[::-1] * 7)
    assert noise_ceiling(df, n_boot=300, seed=4) == _noise_ceiling_dense_reference(df, n_boot=300, seed=4)


@pytest.mark.parametrize("rows", [[], [("x", "y", "z", "z"), ("p", "q", "r", "q")]])
def test_noise_ceiling_long_counts_refuse_what_the_dense_table_refused(rows):
    df = pd.DataFrame(rows, columns=["item1", "item2", "item3", "odd"], dtype=str)
    with pytest.raises(BenchError) as new:
        noise_ceiling(df)
    with pytest.raises(BenchError) as old:
        _noise_ceiling_dense_reference(df)
    assert str(new.value) == str(old.value)


def _bootstrap_mean_whole_reference(values, groups=None, *, n_boot=2000, seed=0, level=0.95):
    v = np.asarray(values, dtype=float)
    ok = ~np.isnan(v)
    v = v[ok]
    if v.size == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0, "n_units": 0}
    rng = np.random.default_rng(seed)
    if groups is None:
        idx = rng.integers(0, v.size, size=(n_boot, v.size))
        boots = v[idx].mean(1)
        n_units = v.size
    else:
        g = np.asarray(groups)[ok]
        uniq, inv = np.unique(g, return_inverse=True)
        sums = np.bincount(inv, weights=v)
        cnts = np.bincount(inv).astype(float)
        pick = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
        boots = sums[pick].sum(1) / cnts[pick].sum(1)
        n_units = len(uniq)
    a = (1 - level) / 2
    return {"mean": float(v.mean()), "lo": float(np.quantile(boots, a)), "hi": float(np.quantile(boots, 1 - a)),
            "n": int(v.size), "n_units": int(n_units)}


def _paired_bootstrap_whole_reference(a, b, groups=None, *, chance=None, n_boot=2000, seed=0, level=0.95):
    va, vb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = ~(np.isnan(va) | np.isnan(vb))
    va, vb = va[ok], vb[ok]
    if va.size == 0:
        raise BenchError("no item carries a score in both arms")
    rng = np.random.default_rng(seed)
    if groups is None:
        pick = rng.integers(0, va.size, size=(n_boot, va.size))
        ma, mb = va[pick].mean(1), vb[pick].mean(1)
        n_units = va.size
    else:
        g = np.asarray(groups)[ok]
        uniq, inv = np.unique(g, return_inverse=True)
        cnt = np.bincount(inv).astype(float)
        sa, sb = np.bincount(inv, weights=va), np.bincount(inv, weights=vb)
        pick = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
        den = cnt[pick].sum(1)
        ma, mb = sa[pick].sum(1) / den, sb[pick].sum(1) / den
        n_units = len(uniq)
    q = (1 - level) / 2

    def iv(point, draws):
        return {"mean": float(point), "lo": float(np.nanquantile(draws, q)),
                "hi": float(np.nanquantile(draws, 1 - q)), "n": int(va.size), "n_units": int(n_units)}

    out = {"a": iv(va.mean(), ma), "b": iv(vb.mean(), mb), "diff": iv(va.mean() - vb.mean(), ma - mb)}
    if chance is not None:
        with np.errstate(invalid="ignore", divide="ignore"):
            out["retention"] = iv((va.mean() - chance) / (vb.mean() - chance), (ma - chance) / (mb - chance))
        out["retention_chance"] = chance
        out["retention_defined"] = bool(out["b"]["lo"] > chance)
    return out


def _same(x, y):
    """Dicts equal bit for bit, NaN equal to NaN."""
    assert x.keys() == y.keys()
    for k in x:
        if isinstance(x[k], dict):
            _same(x[k], y[k])
        elif isinstance(x[k], float) and np.isnan(x[k]):
            assert isinstance(y[k], float) and np.isnan(y[k]), k
        else:
            assert x[k] == y[k] and type(x[k]) is type(y[k]), k


def _bootstrap_inputs():
    rng = np.random.default_rng(71)
    v = rng.normal(size=203)
    v[[3, 50, 51]] = np.nan
    w = rng.normal(size=203) + 0.3
    w[[7, 50]] = np.nan
    g = np.array([f"g{i % 17:02d}" for i in rng.permutation(203)])
    return {
        "nan_rows": (v, w, None),
        "grouped_str": (v, w, g),
        "grouped_categorical": (v, w, pd.Categorical(g)),
        "grouped_int": (v, w, rng.integers(0, 9, 203)),
        "ties": (np.round(v, 0), np.round(w, 0), None),
        "single_row": (v[:1], w[:1], None),
        "single_group": (v, w, np.zeros(203, int)),
        "int64_values": (pd.array(rng.integers(0, 3, 40), dtype="Int64").astype(float),
                         pd.Series(rng.integers(0, 2, 40), dtype="Int64").to_numpy(dtype=float), None),
        "series_input": (pd.Series(v, index=np.arange(203)[::-1]), pd.Series(w), pd.Series(g)),
    }


@pytest.mark.parametrize("block_cells", [1, 7, 203 * 3 + 1, 1 << 22])  # one draw per block ... all draws in one
@pytest.mark.parametrize("case", list(_bootstrap_inputs()))
def test_blocked_bootstraps_equal_the_whole_draw_bit_for_bit(monkeypatch, block_cells, case):
    from psytwill.bench import core

    monkeypatch.setattr(core, "BOOT_BLOCK_CELLS", block_cells)
    v, w, g = _bootstrap_inputs()[case]
    for n_boot, seed in [(301, 0), (1, 5), (0, 2)]:
        if n_boot == 0:  # no draws: the same refusal from the quantile of nothing
            with pytest.raises(IndexError):
                _bootstrap_mean_whole_reference(v, g, n_boot=0)
            with pytest.raises(IndexError):
                bootstrap_mean(v, g, n_boot=0)
            continue
        _same(bootstrap_mean(v, g, n_boot=n_boot, seed=seed),
              _bootstrap_mean_whole_reference(v, g, n_boot=n_boot, seed=seed))
        for chance in (None, 0.0):
            _same(core.paired_bootstrap(v, w, g, chance=chance, n_boot=n_boot, seed=seed),
                  _paired_bootstrap_whole_reference(v, w, g, chance=chance, n_boot=n_boot, seed=seed))


def test_blocked_bootstraps_refuse_what_the_whole_draw_refused():
    from psytwill.bench.core import paired_bootstrap

    nan = np.full(4, np.nan)
    _same(bootstrap_mean(nan), _bootstrap_mean_whole_reference(nan))
    _same(bootstrap_mean([]), _bootstrap_mean_whole_reference([]))
    with pytest.raises(BenchError, match="no item carries a score in both arms"):
        paired_bootstrap(nan, np.ones(4))
    for f in (bootstrap_mean, _bootstrap_mean_whole_reference):
        with pytest.raises(ValueError, match="negative dimensions are not allowed"):
            f(np.ones(3), n_boot=-1)


def _congruence_reference(image, word, pairs, outcomes, *, mode="mapped", map_image=None, map_text=None,
                          metric="correlation", n_splits=5, alphas=(0.1, 1.0, 10.0), n_boot=2000, seed=0):
    """The previous congruence: the (n, n) similarity for its diagonal, one Spearman call per draw."""
    from psytwill.bench.congruence import _lookup, _spearman
    from psytwill.bench.core import fit_map, folds, similarity

    p = pairs.astype({"subject": str, "image_id": str, "word_id": str}).reset_index(drop=True)
    i_pos, I = _lookup(image)
    w_pos, W = _lookup(word)
    ii = p["image_id"].map(i_pos).to_numpy()
    wi = p["word_id"].map(w_pos).to_numpy()
    cong = np.full(len(p), np.nan)
    fold_of = np.full(len(p), -1)
    if mode == "zero-shot":
        Ii, Ww = I[ii], W[wi]
        with np.errstate(invalid="ignore", divide="ignore"):
            cong = (Ii * Ww).sum(1) / (np.linalg.norm(Ii, axis=1) * np.linalg.norm(Ww, axis=1))
    else:
        mi_pos, MI = _lookup(map_image)
        mt_pos, MT = _lookup(map_text)
        train_ids = np.array(sorted(set(mi_pos) & set(mt_pos)))
        fold_img = {}
        for f, (_, te) in enumerate(folds(len(train_ids), n_splits, seed)):
            for s in train_ids[te]:
                fold_img[s] = f
        tr_X = MI[[mi_pos[s] for s in train_ids]]
        tr_Y = MT[[mt_pos[s] for s in train_ids]]
        fid = np.array([fold_img.get(s, -1) for s in p["image_id"]])
        for f in sorted(set(fid)):
            keep = np.array([fold_img[s] != f for s in train_ids])
            lm = fit_map(tr_X[keep], tr_Y[keep], alphas)
            rows = np.where(fid == f)[0]
            pred = lm.predict(I[ii[rows]])
            S = similarity(pred, W[wi[rows]], metric)
            cong[rows] = np.diag(S)
            fold_of[rows] = f
    items = p.copy()
    items["congruence"] = cong
    items["fold"] = fold_of
    summary = {"n_pairs": int(len(items)), "n_subjects": int(items["subject"].nunique()), "mode": mode,
               "metric": "cosine" if mode == "zero-shot" else metric,
               "statistic": "within-subject Spearman(congruence, outcome)"}
    for oc in outcomes:
        rng = np.random.default_rng(seed)
        per_sub, boots = {}, []
        for s, d in items.groupby("subject"):
            d = d[d[oc].notna() & np.isfinite(d["congruence"])]
            x, y = d["congruence"].to_numpy(), d[oc].to_numpy(dtype=float)
            rho = _spearman(x, y)
            b = np.array([_spearman(x[k], y[k]) for k in rng.integers(0, len(x), size=(n_boot, len(x)))]) \
                if len(x) >= 3 else np.full(n_boot, np.nan)
            boots.append(b)
            per_sub[s] = {"rho": rho, "lo": float(np.nanquantile(b, .025)) if len(x) >= 3 else float("nan"),
                          "hi": float(np.nanquantile(b, .975)) if len(x) >= 3 else float("nan"), "n": int(len(x))}
        mean_b = np.nanmean(np.vstack(boots), axis=0)
        rhos = [v["rho"] for v in per_sub.values()]
        summary[oc] = {"mean_rho": float(np.nanmean(rhos)), "lo": float(np.nanquantile(mean_b, .025)),
                       "hi": float(np.nanquantile(mean_b, .975)), "per_subject": per_sub,
                       "ci": "pairs resampled within subject; subjects fixed"}
    return items, summary


def _close(x, y, rtol=1e-12, path=""):
    """Nested summaries equal: floats to rtol (NaN equal to NaN), everything else exactly."""
    if isinstance(x, dict):
        assert list(x) == list(y), path
        for k in x:
            _close(x[k], y[k], rtol, f"{path}.{k}")
    elif isinstance(x, float):
        assert isinstance(y, float), path
        np.testing.assert_allclose(x, y, rtol=rtol, atol=0, equal_nan=True, err_msg=path)
    else:
        assert x == y and type(x) is type(y), path


def _congruence_cases():
    rng = np.random.default_rng(72)
    image, caps, word, pairs = _pairs(rng, n_img=60, subjects=4, per=40)
    pairs["rating_int"] = np.round(pairs["rating"] * 3)  # coarse: tied outcomes everywhere
    pairs["sparse"] = pd.array(np.where(rng.random(len(pairs)) < 0.3, None,
                                        rng.integers(0, 4, len(pairs))), dtype="Int64")  # NaN rows, Int64
    pairs.loc[pairs["subject"] == "s3", "flat"] = 1.0  # one subject's outcome is constant: rho NaN
    pairs.loc[pairs["subject"] != "s3", "flat"] = rng.normal(size=int((pairs["subject"] != "s3").sum()))
    pairs.loc[pairs.index[pairs["subject"] == "s2"][2:], "few"] = np.nan  # a subject with 2 scored pairs
    pairs.loc[pairs["subject"] != "s2", "few"] = rng.normal(size=int((pairs["subject"] != "s2").sum()))
    pairs.loc[pairs.index[pairs["subject"] == "s2"][:2], "few"] = [0.1, 0.2]
    dup = pairs[pairs["subject"] == "s1"].head(5)  # one subject sees five pairs twice
    pairs = pd.concat([pairs, dup], ignore_index=True)
    outs = ["rating", "noise", "rating_int", "sparse", "flat", "few"]
    zs_img, zs_word, zs_pairs = _shared_space_pairs(rng, n_img=30, subjects=3)
    X = zs_img.X.copy()
    X[0] = 0.0  # an undefined cosine
    zs_img = _sm("img", zs_img.labels, X)
    zs_pairs["subject"] = pd.Categorical(zs_pairs["subject"])
    return {
        "mapped": dict(image=image, word=word, pairs=pairs, outcomes=outs, mode="mapped", map_image=image,
                       map_text=caps),
        "mapped_part_outside_map": dict(image=image, word=word, pairs=pairs, outcomes=outs, mode="mapped",
                                        map_image=_sm("img", image.labels[:40], image.X[:40]),
                                        map_text=_sm("cap", caps.labels[:40], caps.X[:40]), metric="cosine"),
        "zero_shot": dict(image=zs_img, word=zs_word, pairs=zs_pairs, outcomes=["rating", "recall"],
                          mode="zero-shot"),
    }


def _congruence_duplicate_heavy_case():
    """Large folds with many repeated pairs, where a GEMM diagonal can split copies of one pair by an ulp.

    3 subjects x 600 pairs plus 25% of them repeated, 300 images (37 dims) mapped
    into a 29-dim word space by a map trained on 200 of them, so the pairs whose
    image is outside the map's set form one fold of several hundred rows.
    """
    rng = np.random.default_rng(77)
    n_img, n_sub, per = 300, 3, 600
    Z = rng.normal(size=(n_img, 5))
    Bi, Bt = rng.normal(size=(5, 37)), rng.normal(size=(5, 29))
    ids = [f"img{i:03d}" for i in range(n_img)]
    image = _sm("img", ids, Z @ Bi + 0.05 * rng.normal(size=(n_img, 37)))
    caps = _sm("cap", ids, Z @ Bt + 0.05 * rng.normal(size=(n_img, 29)))
    Wz = rng.normal(size=(n_img, 5))
    word = _sm("w", [f"w{i:03d}" for i in range(n_img)], Wz @ Bt + 0.05 * rng.normal(size=(n_img, 29)))
    i, j = rng.integers(n_img, size=n_sub * per), rng.integers(n_img, size=n_sub * per)
    c = (Z[i] * Wz[j]).sum(1) / (np.linalg.norm(Z[i], axis=1) * np.linalg.norm(Wz[j], axis=1))
    pairs = pd.DataFrame({"subject": np.repeat([f"s{s}" for s in range(n_sub)], per),
                          "image_id": np.array(ids)[i], "word_id": [f"w{k:03d}" for k in j],
                          "rating": c + 0.2 * rng.normal(size=len(c)), "noise": rng.normal(size=len(c))})
    pairs = pd.concat([pairs, pairs.sample(frac=0.25, random_state=1)], ignore_index=True)
    pairs = pairs.sample(frac=1.0, random_state=2).reset_index(drop=True)
    return dict(image=image, word=word, pairs=pairs, outcomes=["rating", "noise"], mode="mapped",
                map_image=_sm("img", ids[:200], image.X[:200]), map_text=_sm("cap", ids[:200], caps.X[:200]))


@pytest.mark.parametrize("case", [*_congruence_cases(), "duplicate_heavy"])
def test_congruence_vectorised_bootstrap_equals_the_previous_code_bit_for_bit(monkeypatch, case):
    from psytwill.bench import congruence as cg

    kw = _congruence_duplicate_heavy_case() if case == "duplicate_heavy" else _congruence_cases()[case]
    runs = [(300, 1 << 18)] if case == "duplicate_heavy" else [(150, 1 << 18), (37, 50)]  # 50: single-draw blocks
    for n_boot, cells in runs:
        monkeypatch.setattr(cg, "SPEARMAN_BLOCK_CELLS", cells)
        seed = 1 if case == "duplicate_heavy" else 3
        new_items, new = congruence(**kw, n_boot=n_boot, seed=seed, alphas=(0.1, 1.0, 10.0))
        old_items, old = _congruence_reference(**kw, n_boot=n_boot, seed=seed, alphas=(0.1, 1.0, 10.0))
        pd.testing.assert_frame_equal(new_items, old_items, check_exact=True)
        _close(new, old, rtol=0)


def test_spearman_draws_equal_one_spearman_per_draw():
    from psytwill.bench.congruence import _spearman, _spearman_draws

    rng = np.random.default_rng(73)
    for x, y in [(rng.normal(size=25), rng.normal(size=25)),
                 (rng.integers(0, 3, 25).astype(float), rng.integers(0, 2, 25).astype(float)),  # ties, constant draws
                 (np.array([1.0, 2.0, 3.0]), np.array([3.0, 1.0, np.inf])),  # the smallest n; an infinite outcome
                 (np.full(6, 0.5), rng.normal(size=6))]:  # constant x: every draw NaN
        draws = rng.integers(0, len(x), size=(400, len(x)))
        np.testing.assert_allclose(_spearman_draws(x, y, draws), [_spearman(x[k], y[k]) for k in draws],
                                   rtol=1e-12, atol=0, equal_nan=True)


def _rdm_scores_reference(models, H, a, b, **_):
    """The previous _scores: every correlation ranks both its vectors afresh; ceilings always computed."""
    from scipy.stats import rankdata

    from psytwill.bench.rdm import _rank_means

    def rank_corr(x, y):
        ok = ~(np.isnan(x) | np.isnan(y))
        x, y = x[ok], y[ok]
        if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
            return float("nan")
        return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])

    n_p = H.shape[0]
    h = H[:, a, b]
    mean_all, others = _rank_means(h)
    out = {"model": [np.array([rank_corr(M[a, b], h[k]) for k in range(n_p)]) for M in models]}
    lower, upper = np.empty(n_p), np.empty(n_p)
    for k in range(n_p):
        lower[k] = rank_corr(others[k], h[k])
        upper[k] = rank_corr(mean_all, h[k])
    out["lower"], out["upper"] = lower, upper
    return out


def _rdm_items(rng, n_items=9, n_part=4, frac=1.0, coarse=False):
    ids = [f"it{i:02d}" for i in range(n_items)]
    ii, jj = np.triu_indices(n_items, k=1)
    model = rng.random(len(ii))
    model_b = model + 0.3 * rng.random(len(ii))
    rows = []
    for p in range(n_part):
        keep = rng.random(len(ii)) < frac
        keep[:3] = True
        d = rng.integers(1, 4, len(ii)).astype(float) if coarse else rng.random(len(ii))
        rows += [(f"p{p}", ids[ii[q]], ids[jj[q]], d[q], model[q], model_b[q]) for q in np.flatnonzero(keep)]
    df = pd.DataFrame(rows, columns=["participant", "image_a", "image_b", "dissimilarity", "model_dissimilarity",
                                     "model_b"])
    return df


def _rdm_cases():
    rng = np.random.default_rng(75)
    complete = _rdm_items(rng)
    partial = _rdm_items(rng, n_items=10, n_part=5, frac=0.6)
    coarse = _rdm_items(rng, n_items=8, n_part=4, coarse=True)  # tied dissimilarities everywhere
    flat = _rdm_items(rng, n_items=8, n_part=3)
    flat.loc[flat["participant"] == "p1", "dissimilarity"] = 2.0  # a participant with one answer: NaN rho
    nan_model = _rdm_items(rng, n_items=9, n_part=3)
    first = (nan_model["image_a"] == "it00") & (nan_model["image_b"] == "it01")
    nan_model.loc[first, ["model_dissimilarity", "model_b"]] = np.nan  # a pair the model gives no value
    single = _rdm_items(rng, n_items=8, n_part=1)  # one participant: no leave-one-out mean
    numeric = _rdm_items(rng, n_items=8, n_part=3)
    numeric["participant"] = numeric["participant"].str.removeprefix("p").astype(int) * 10  # sorted as text
    return {"complete": complete, "partial": partial, "coarse": coarse, "flat": flat, "nan_model": nan_model,
            "single_participant": single, "numeric_participants": numeric}


@pytest.mark.parametrize("case", list(_rdm_cases()))
def test_rdm_ranked_once_and_compare_without_ceilings_equal_the_previous_scores(monkeypatch, case):
    from psytwill.bench import rdm as R

    items = _rdm_cases()[case]
    a = items.drop(columns="model_b")
    b = items.drop(columns="model_dissimilarity").rename(columns={"model_b": "model_dissimilarity"})
    with np.errstate(all="ignore"):
        new_s = R.summarize(a, n_boot=60, seed=2)
        new_m, new_c = R.compare_rdm(a, b, n_boot=60, seed=2)
        monkeypatch.setattr(R, "_scores", _rdm_scores_reference)
        old_s = R.summarize(a, n_boot=60, seed=2)
        old_m, old_c = R.compare_rdm(a, b, n_boot=60, seed=2)
    _same(new_s, old_s)
    _same(new_c, old_c)
    pd.testing.assert_frame_equal(new_m, old_m)


def test_rdm_ranked_vector_reranks_when_the_mask_changes():
    from scipy.stats import rankdata

    from psytwill.bench.rdm import _Ranked

    v = np.array([3.0, 1.0, np.nan, 2.0, 2.0])
    r = _Ranked(v)
    m1 = np.array([True, True, False, True, True])
    m2 = np.array([True, False, False, True, True])
    np.testing.assert_array_equal(r.ranks(m1), rankdata(v[m1]))
    np.testing.assert_array_equal(r.ranks(m2), rankdata(v[m2]))
    np.testing.assert_array_equal(r.ranks(m1.copy()), rankdata(v[m1]))


def _write_reconstruction_list_reference(lm, apply, *, name, member, key, out):
    """The previous long-table build (value_str from an n-element list of None); the table only, no sidecar."""
    from psytwill import __version__

    ok = np.isfinite(apply.X).all(axis=1)
    Y = np.full((apply.n, member.dim), np.nan)
    Y[ok] = lm.predict(apply.X[ok])
    feats = [f"{name}_{j:04d}" for j in range(member.dim)]
    parts = [lab.split("|") for lab in apply.labels]
    wide = pd.DataFrame(Y, columns=feats)
    for j, k in enumerate(key):
        col = [p[j] for p in parts]
        if k != "stimulus_id":
            try:
                col = pd.to_numeric(col)
            except ValueError:
                pass
        wide.insert(j, k, col)
    long = wide.melt(id_vars=list(key), var_name="feature", value_name="value")
    long.insert(len(key), "model", name)
    long["value_str"] = pd.Series([None] * len(long), dtype="string")
    long["modality"] = member.modality
    long["extractor"] = "psytwill-bench-reconstruct"
    long["extractor_version"] = __version__
    long.to_parquet(out, index=False)


@pytest.mark.parametrize("case", ["string_key", "numeric_key", "unplaced_rows", "one_item", "no_items"])
def test_write_reconstruction_table_equals_the_previous_build(tmp_path, case):
    pytest.importorskip("pyarrow")
    from psytwill.bench.core import fit_map
    from psytwill.bench.reconstruct import write_reconstruction

    rng = np.random.default_rng(76)
    lm = fit_map(rng.normal(size=(30, 3)), rng.normal(size=(30, 4)))
    key = ["stimulus_id", "voice"] if case == "string_key" else ["stimulus_id", "chunk_idx"]
    labels = [f"s{i:03d}|{v}" for i in range(6) for v in (("f", "m") if case == "string_key" else ("0", "1.0"))]
    X = rng.normal(size=(len(labels), 3))
    if case == "unplaced_rows":
        X[[1, 4]] = np.nan
    n = {"one_item": 1, "no_items": 0}.get(case, len(labels))
    apply = _sm("pspace_a", labels[:n], X[:n])
    member = SpaceMatrix(name="m", labels=[], X=np.zeros((0, 4)), features=list("abcd"), modality="image")
    new, old = tmp_path / "new.parquet", tmp_path / "old.parquet"
    write_reconstruction(lm, apply, name="r_m", member=member, key=key, out=new, provenance={})
    _write_reconstruction_list_reference(lm, apply, name="r_m", member=member, key=key, out=old)
    pd.testing.assert_frame_equal(pd.read_parquet(new), pd.read_parquet(old))
    assert new.read_bytes() == old.read_bytes()  # the same file, byte for byte


def _load_concat_per_member_reference(features, models, *, key=("stimulus_id",), window=None, drop_ids=frozenset()):
    """The previous load_concat: every member loaded on its own (one scan and one read per member)."""
    from psytwill.bench.core import _without, load_model

    parts = {m: load_model(features, m, key=key, window=window) for m in models}
    if drop_ids:
        parts = {m: _without(p, set(drop_ids)) for m, p in parts.items()}
    common = set.intersection(*(set(p.labels) for p in parts.values()))
    if not common:
        raise BenchError(f"models {list(models)} share no row label")
    labels = sorted(common)
    blocks, names, info = [], [], {"members": list(models), "n_rows": len(labels), "rows_lost": {},
                                   "nan_columns_dropped": {}, "constant_columns_dropped": {}}
    for m, p in parts.items():
        pos = {lab: i for i, lab in enumerate(p.labels)}
        X = p.X[[pos[lab] for lab in labels]]
        info["rows_lost"][m] = len(p.labels) - len(labels)
        nan_col = np.isnan(X).any(axis=0)
        sd = np.nanstd(X, axis=0)
        const = ~nan_col & (sd == 0)
        keep = ~nan_col & ~const
        info["nan_columns_dropped"][m] = int(nan_col.sum())
        info["constant_columns_dropped"][m] = int(const.sum())
        if not keep.any():
            raise BenchError(f"member {m!r} keeps no column on these rows (all NaN or constant)")
        Xk = X[:, keep]
        blocks.append((Xk - Xk.mean(0)) / Xk.std(0))
        names += [f"{m}:{f}" for f, k in zip(p.features, keep) if k]
    sm = SpaceMatrix(name="+".join(models), labels=labels, X=np.hstack(blocks), features=names)
    info["n_columns"] = sm.dim
    return sm, info


def _load_concat_tables(tmp_path):
    """Three tables: members split across them, one member in two tables, nulls, a constant, a string model."""
    rng = np.random.default_rng(77)
    ids = [f"s{i:02d}" for i in range(24)]

    def long(name, labels, X):
        return _long(_sm(name, labels, X), "v").drop(columns="chunk_idx")

    Xb = rng.normal(size=(22, 3))
    Xb[4, 1] = np.nan
    Xc = rng.normal(size=(24, 2))
    Xc[:, 0] = 5.0  # constant
    t0 = pd.concat([long("a", ids, rng.normal(size=(24, 3)) * 50), long("b", ids[:22], Xb),
                    long("d", ids[:12], rng.normal(size=(12, 4)))])
    t1 = pd.concat([long("c", ids, Xc), long("d", ids[12:], rng.normal(size=(12, 4)))])
    words = long("w", ids, np.zeros((24, 1)))
    words["value"], words["value_str"] = np.nan, pd.array(["x"] * len(words), dtype="string")
    t2 = pd.concat([long("e", ids[::-1], rng.normal(size=(24, 2))), words])
    t2 = t2.astype({"model": "category", "feature": "category", "stimulus_id": "category"})  # dictionary-encoded
    paths = []
    for i, t in enumerate((t0, t1, t2)):
        paths.append(tmp_path / f"t{i}_features.parquet")
        t.to_parquet(paths[-1])
    return paths


@pytest.mark.parametrize("members,drop", [(["a", "b", "c", "d", "e"], frozenset()), (["e", "a"], frozenset()),
                                          (("d", "b"), {"s03", "s15"}), (["c"], frozenset()),
                                          (["a", "a", "b"], frozenset())])
def test_load_concat_reads_each_table_once_and_equals_per_member_loads(tmp_path, monkeypatch, members, drop):
    pytest.importorskip("pyarrow")
    import psytwill.bench.core as core

    paths = _load_concat_tables(tmp_path)
    calls = []
    real = core.load_spaces
    monkeypatch.setattr(core, "load_spaces", lambda path, **kw: calls.append(path) or real(path, **kw))
    sm, info = load_concat(paths, members, drop_ids=drop)
    assert len(calls) == len(set(calls))  # each table read at most once
    monkeypatch.setattr(core, "load_spaces", real)
    ref, ref_info = _load_concat_per_member_reference(paths, members, drop_ids=drop)
    assert info == ref_info
    assert (sm.name, sm.labels, sm.features) == (ref.name, ref.labels, ref.features)
    np.testing.assert_array_equal(sm.X, ref.X)


@pytest.mark.parametrize("members", [["a", "w"], ["a", "nope"], ["b", "x_only"]])
def test_load_concat_reads_each_table_once_and_refuses_what_per_member_loads_refused(tmp_path, members):
    pytest.importorskip("pyarrow")
    paths = _load_concat_tables(tmp_path)
    if "x_only" in members:  # the same rows in two tables
        dup = pd.read_parquet(paths[0])
        dup[dup["model"] == "b"].assign(model="x_only").to_parquet(paths[1].with_name("u_features.parquet"))
        dup[dup["model"] == "b"].assign(model="x_only").to_parquet(paths[1].with_name("v_features.parquet"))
        paths = [*paths, paths[1].with_name("u_features.parquet"), paths[1].with_name("v_features.parquet")]
    with pytest.raises(BenchError) as new:
        load_concat(paths, members)
    with pytest.raises(BenchError) as old:
        _load_concat_per_member_reference(paths, members)
    assert str(new.value) == str(old.value)


def test_load_concat_reads_each_table_once_on_a_binned_time_grid(tmp_path):
    pytest.importorskip("pyarrow")
    rng = np.random.default_rng(78)
    labels = [f"film{f}|{t * 0.25:.2f}" for f in range(3) for t in range(16)]
    paths = []
    for i, names in enumerate((["a", "b"], ["c"])):
        rows = []
        for name in names:
            X = rng.normal(size=(len(labels), 2))
            for lab, x in zip(labels, X):
                sid, t = lab.split("|")
                rows += [(sid, float(t), name, f"{name}_{j}", float(v)) for j, v in enumerate(x)]
        df = pd.DataFrame(rows, columns=["stimulus_id", "time", "model", "feature", "value"])
        df["value_str"] = pd.Series(pd.NA, index=df.index, dtype="string")
        paths.append(tmp_path / f"g{i}_features.parquet")
        df.to_parquet(paths[-1])
    kw = dict(key=("stimulus_id", "time"), window=0.5)
    sm, info = load_concat(paths, ["c", "a", "b"], **kw)
    ref, ref_info = _load_concat_per_member_reference(paths, ["c", "a", "b"], **kw)
    assert info == ref_info and sm.labels == ref.labels and sm.features == ref.features
    np.testing.assert_array_equal(sm.X, ref.X)


def _film_test_loop_reference(df, col, *, n_perm=10_000, n_boot=2000, seed=0):
    """The previous film_test: one rng.choice per annotator per bootstrap draw."""
    f = df.dropna(subset=[col]).groupby("stimulus_id").agg(d=(col, "mean"), annotator=("annotator", "first"))
    if len(f) < 2:
        return {"n_films": int(len(f))}
    codes, names = pd.factorize(f["annotator"])
    na = len(names)
    d = f["d"].to_numpy()
    M = np.zeros((na, len(d)))
    M[codes, np.arange(len(d))] = 1
    M /= M.sum(1, keepdims=True)
    w = M.T @ np.full(na, 1 / na)
    t_obs = float(d @ w)
    rng = np.random.default_rng(seed)
    flips = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    p = float((1 + np.sum((flips * d) @ w >= t_obs)) / (1 + n_perm))
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(codes == a) for a in range(na)]
    boots = np.empty(n_boot)
    for i in range(n_boot):
        boots[i] = np.mean([d[rng.choice(g, size=len(g), replace=True)].mean() for g in groups])
    per_ann = f.groupby("annotator")["d"].mean()
    return {"mean": t_obs, "lo": float(np.quantile(boots, .025)), "hi": float(np.quantile(boots, .975)),
            "p_sign_flip": p, "n_films": int(len(f)), "n_boundaries": int(df[col].notna().sum()),
            "per_annotator": {k: float(v) for k, v in per_ann.items()},
            "n_annotators_positive": int((per_ann > 0).sum()), "n_annotators": na}


def _compare_boundary_loop_reference(a, b, *, col="delta_std", n_boot=2000, seed=0):
    """The previous compare_boundary: one rng.choice per annotator per draw."""
    from psytwill.bench.compare import verdict

    key = ["stat", "stimulus_id", "time"]
    m = a[[*key, "annotator", col]].merge(b[[*key, col]], on=key, suffixes=("_a", "_b"))
    summary = {"unit": col, "ci_unit": "films within annotator; same draws for both arms", "n_items": int(len(m))}
    for st, d in m.groupby("stat"):
        d = d.dropna(subset=[f"{col}_a", f"{col}_b"])
        f = d.groupby("stimulus_id").agg(a=(f"{col}_a", "mean"), b=(f"{col}_b", "mean"),
                                         annotator=("annotator", "first"))
        codes, names = pd.factorize(f["annotator"])
        groups = [np.flatnonzero(codes == k) for k in range(len(names))]
        va, vb = f["a"].to_numpy(), f["b"].to_numpy()

        def stat(idx_sets, v):
            return float(np.mean([v[i].mean() for i in idx_sets]))

        rng = np.random.default_rng(seed)
        ba, bb = np.empty(n_boot), np.empty(n_boot)
        for i in range(n_boot):
            draw = [rng.choice(g, size=len(g), replace=True) for g in groups]
            ba[i], bb[i] = stat(draw, va), stat(draw, vb)
        pa, pb = stat(groups, va), stat(groups, vb)

        def iv(point, draws):
            return {"mean": float(point), "lo": float(np.nanquantile(draws, .025)),
                    "hi": float(np.nanquantile(draws, .975)), "n": int(len(d)), "n_units": int(len(f))}

        diff = iv(pa - pb, ba - bb)
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = iv(pa / pb, ba / bb)
        b_int = iv(pb, bb)
        summary[st] = {"a": pa, "b": pb, "a_interval": iv(pa, ba), "b_interval": b_int, "diff": diff,
                       "verdict": verdict(diff), "ratio": ratio, "ratio_defined": bool(b_int["lo"] > 0),
                       "n_boundaries_both": int(len(d)), "n_films": int(len(f))}
    return m, summary


def _boundary_items(rng, films_per_annotator=(5, 1, 3, 1), per_film=4):
    rows = []
    f = 0
    for a, n_f in enumerate(films_per_annotator):
        for _ in range(n_f):
            for t in np.sort(rng.uniform(1, 60, per_film)):
                for st in ("change", "pe_sfa"):
                    rows.append({"stat": st, "stimulus_id": f"film{f:02d}", "annotator": f"ann{(7 * a) % 5}",
                                 "time": float(t), "delta": rng.normal(), "delta_std": rng.normal() + 0.2})
            f += 1
    df = pd.DataFrame(rows)
    df.loc[rng.random(len(df)) < 0.15, ["delta", "delta_std"]] = np.nan  # dropped boundaries
    return df


@pytest.mark.parametrize("sizes", [(5, 1, 3, 1), (4,), (1, 1), (2, 7, 1, 1, 3, 1)])
def test_film_test_stratified_draws_equal_the_choice_loop_bit_for_bit(sizes):
    from psytwill.bench.boundary import film_test

    rng = np.random.default_rng(79)
    df = _boundary_items(rng, sizes)
    for col in ("delta", "delta_std"):
        for n_boot, seed in [(250, 0), (1, 4)]:
            _same(film_test(df, col, n_perm=300, n_boot=n_boot, seed=seed),
                  _film_test_loop_reference(df, col, n_perm=300, n_boot=n_boot, seed=seed))
    one_film = df[df["stimulus_id"] == "film00"]
    assert film_test(one_film, "delta") == _film_test_loop_reference(one_film, "delta") == {"n_films": 1}
    with pytest.raises(IndexError):  # no draws: the quantile of nothing, as before
        film_test(df, "delta", n_boot=0)


@pytest.mark.parametrize("sizes", [(5, 1, 3, 1), (1, 1), (3,)])
def test_compare_boundary_stratified_draws_equal_the_choice_loop_bit_for_bit(sizes):
    from psytwill.bench.boundary import compare_boundary

    rng = np.random.default_rng(80)
    a = _boundary_items(rng, sizes)
    b = a.assign(delta_std=a["delta_std"] + rng.normal(size=len(a)), delta=a["delta"] - 0.1)
    b.loc[rng.random(len(b)) < 0.1, "delta_std"] = np.nan
    a.loc[a["stat"] == "pe_sfa", "delta"] = np.nan  # a statistic with no boundary scored in both runs
    for col in ("delta_std", "delta"):
        with np.errstate(all="ignore"):
            new_m, new = compare_boundary(a, b, col=col, n_boot=200, seed=3)
            old_m, old = _compare_boundary_loop_reference(a, b, col=col, n_boot=200, seed=3)
        pd.testing.assert_frame_equal(new_m, old_m)
        _same(new, old)
