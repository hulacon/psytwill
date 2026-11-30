"""Relations between fitted blocks: a frozen CV-CCA map, pinned to its inputs.

What these pin: the shared prefix is recovered and nothing is invented (k = 0
is refused, not saved); the frozen map reproduces itself on its own rows;
pooling is declared, never inferred; and a score table projected through a
different block, or read in a different view (whitened vs covariance), cannot
be read through the relation. Plus a regression on
`cv_cca`, whose fold loop now runs through the shared `fit_cca`.
"""

import json

import numpy as np
import pandas as pd
import pytest

from psytwill.cli import main
from psytwill.decompose import cv_cca, fit_cca
from psytwill.exceptions import SpaceError
from psytwill.relate import (
    add_registers,
    check_relation,
    fit_relation,
    load_relation,
    read_scores,
    relate_tables,
    save_relation,
)

N_ITEMS, K_SHARED, D_A, D_B, CAPS = 400, 3, 12, 10, 4


def _latents(seed=0, n=N_ITEMS, k=K_SHARED, d_a=D_A, d_b=D_B, noise=0.15):
    rng = np.random.RandomState(seed)
    z = rng.randn(n, k)
    A = np.hstack([z, rng.randn(n, d_a - k)]) @ rng.randn(d_a, d_a) + noise * rng.randn(n, d_a)
    B = np.hstack([z, rng.randn(n, d_b - k)]) @ rng.randn(d_b, d_b)
    return A, B, rng


def _write_block(tmp_path, block, X, key_cols: dict, tag="v1", view=None):
    """A score table + sidecar + the (stand-in) block manifest it names.

    ``view`` is written to the sidecar as `space project` writes it; None
    writes a sidecar without the field, as before `--view` existed.
    """
    manifest = tmp_path / f"{block}_{tag}.json"
    manifest.write_text(json.dumps({"block": block, "tag": tag}))
    df = pd.DataFrame(X, columns=[f"{block}_{j:03d}" for j in range(X.shape[1])])
    for j, (name, vals) in enumerate(key_cols.items()):
        df.insert(j, name, vals)
    stem = f"{block}_{tag}_scores" + (f"_{view}" if view else "")
    path = tmp_path / f"{stem}.parquet"
    df.to_parquet(path, index=False)
    meta = {"space": str(manifest), "block": block, "k": X.shape[1], "key": ",".join(key_cols), "rows": len(df)}
    if view:
        meta["view"] = view
    (tmp_path / f"{stem}.meta.json").write_text(json.dumps(meta))
    return path


@pytest.fixture
def tables(tmp_path):
    """Side a: one row per item. Side b: CAPS noisy 'captions' per item."""
    A, B, rng = _latents()
    ids = [f"ext-test-{i:04d}" for i in range(N_ITEMS)]
    a = _write_block(tmp_path, "P", A, {"stimulus_id": ids})
    Bc = np.repeat(B, CAPS, axis=0) + 0.1 * rng.randn(N_ITEMS * CAPS, D_B)
    b = _write_block(tmp_path, "Q", Bc, {"stimulus_id": np.repeat(ids, CAPS), "chunk_idx": np.tile(np.arange(CAPS), N_ITEMS)})
    return a, b, A, Bc


# --- the count and the refusal ---------------------------------------------


def test_planted_prefix_is_recovered():
    A, B, _ = _latents()
    fit = fit_relation(A, B, name="PQ", n_perm=100)
    assert fit.k == K_SHARED
    assert fit.map.U.shape[1] == K_SHARED and fit.map.Vt.shape[0] == K_SHARED
    r = fit.manifest["r_cv"]
    assert min(r[:K_SHARED]) >= fit.manifest["r_min"] > r[K_SHARED]


def test_independent_blocks_are_refused_not_saved():
    rng = np.random.RandomState(1)
    with pytest.raises(SpaceError, match="measured shared k is 0"):
        fit_relation(rng.randn(300, 8), rng.randn(300, 6), name="PQ", n_perm=100)


def test_k_rule_gates_on_the_permutation_p_as_cv_cca_does():
    """The first component clears the interpolated q99 but has p = 2/101 > .01: decompose
    calls it not shared, so relate's k rule does too (k = 0, refused)."""
    rng = np.random.RandomState(7)
    z = rng.randn(200, 1)
    a = np.hstack([z + 4.5 * rng.randn(200, 1), rng.randn(200, 3)])
    b = np.hstack([z + 4.5 * rng.randn(200, 1), rng.randn(200, 3)])
    res = cv_cca(a, b, n_perm=100, rank_cap=20)
    assert res.r_cv[0] > res.null_q[0] and res.p_values[0] > 0.01 and res.shared_dims == 0
    with pytest.raises(SpaceError, match=r"does not clear the permutation null \(p 0.0198"):
        fit_relation(a, b, name="PQ", n_perm=100, r_min=0.0)
    with pytest.raises(SpaceError, match="minimum permutation p"):
        fit_relation(a, b, name="PQ", n_perm=50, r_min=0.0)  # 1/51 > prefix_alpha .01
    fit = fit_relation(*_latents()[:2], name="PQ", n_perm=100)
    assert fit.manifest["k_rule"] == "prefix: held-out r >= r_min and permutation p <= prefix_alpha"


def test_prefix_not_count():
    """A component past the first failure is never kept, even if it passes."""
    A, B, _ = _latents()
    hi = fit_relation(A, B, name="PQ", n_perm=0)
    r2 = hi.manifest["r_cv"][1]
    fit = fit_relation(A, B, name="PQ", n_perm=0, r_min=r2 + 1e-9)  # component 2 now fails
    assert fit.k == 1


def test_subspace_stability_is_reported_and_high_when_planted():
    A, B, _ = _latents()
    st = fit_relation(A, B, name="PQ", n_perm=0).manifest["subspace_stability"]
    for side in "ab":
        assert len(st[side]["per_fold"]) == 5
        assert 0.95 < st[side]["min"] <= st[side]["mean"] <= 1.0


# --- the frozen map ---------------------------------------------------------


def test_round_trip_reproduces_the_fit(tmp_path):
    A, B, _ = _latents()
    fit = fit_relation(A, B, name="PQ", n_perm=0)
    _, manifest = save_relation(fit, tmp_path, stem="PQ_v0.1")
    back = load_relation(manifest)
    assert back.k == fit.k
    np.testing.assert_allclose(back.project(A, "a"), fit.project(A, "a"))
    np.testing.assert_allclose(back.project(B, "b"), fit.project(B, "b"))
    res = check_relation(back, A, B, n_perm=20)
    np.testing.assert_allclose(res.r, back.manifest["r_insample"], atol=1e-10)
    assert res.prefix == res.count == fit.k


def test_check_scores_held_out_rows_without_refit():
    A, B, _ = _latents(n=600)
    fit = fit_relation(A[:500], B[:500], name="PQ", n_perm=0)
    res = check_relation(fit, A[500:], B[500:], n_perm=50)
    assert res.n == 100 and res.prefix == K_SHARED
    assert (res.r > res.null_q).all()


# --- pairing and provenance -------------------------------------------------


def test_check_counts_only_components_that_clear_the_null():
    """On 4 held-out rows the null quantile reaches r: components at r >= r_min that do not
    exceed it are not counted, as the fit's k rule would not count them."""
    A, B, _ = _latents()
    fit = fit_relation(A[4:], B[4:], name="PQ", n_perm=0)
    assert fit.k == K_SHARED
    res = check_relation(fit, A[:4], B[:4], n_perm=200)
    rm = fit.manifest["r_min"]
    assert (res.r[:2] >= rm).all() and res.r[2] < rm
    assert not (res.r > res.null_q).any()
    assert res.count == 0 and res.prefix == 0
    plain = check_relation(fit, A[:4], B[:4], n_perm=0)  # no null: r_min alone, as before
    assert plain.count == 2 and plain.prefix == 2


def test_repeated_keys_need_a_declared_pool(tables):
    a, b, _, _ = tables
    with pytest.raises(SpaceError, match="Declare how they pool"):
        relate_tables(read_scores(a), read_scores(b), name="PQ", join=["stimulus_id"], n_perm=0)


def test_mean_pool_matches_hand_pooling(tables):
    a, b, A, Bc = tables
    fit = relate_tables(read_scores(a), read_scores(b), name="PQ", join=["stimulus_id"], pool_b="mean", n_perm=0)
    hand = fit_relation(A, Bc.reshape(N_ITEMS, CAPS, D_B).mean(axis=1), name="PQ", n_perm=0)
    assert fit.k == hand.k
    np.testing.assert_allclose(fit.manifest["r_cv"], hand.manifest["r_cv"], atol=1e-10)
    assert fit.manifest["pairing"]["rows_per_key_b"] == CAPS
    assert fit.manifest["sides"]["b"]["pool"] == "mean"


def test_cli_fit_check_project_and_provenance(tables, tmp_path, capsys):
    a, b, A, _ = tables
    out = tmp_path / "rel"
    assert main(["space", "relate", "fit", "--a", str(a), "--b", str(b), "--name", "PQ", "--pool-b", "mean",
                 "--n-perm", "100", "--scope", "test pairing", "-o", str(out), "--stem", "PQ_v0.1"]) == 0
    m = json.loads((out / "PQ_v0.1.json").read_text())
    assert m["k"] == K_SHARED and m["scope"] == "test pairing"
    assert m["sides"]["a"]["block"] == "P" and len(m["sides"]["a"]["manifest_sha256"]) == 64

    assert main(["space", "relate", "check", "--relation", str(out / "PQ_v0.1.json"), "--a", str(a), "--b", str(b),
                 "--n-perm", "20", "-o", str(out / "check.csv")]) == 0
    assert len(pd.read_csv(out / "check.csv")) == K_SHARED

    # --alpha sets the null quantile: q95 sits at or below q99 on the same permutations
    capsys.readouterr()
    assert main(["space", "relate", "check", "--relation", str(out / "PQ_v0.1.json"), "--a", str(a), "--b", str(b),
                 "--n-perm", "20", "--alpha", "0.05", "-o", str(out / "check95.csv")]) == 0
    printed = capsys.readouterr().out
    assert "null q95 max" in printed
    assert f"components at r >= {m['r_min']:.3f} and > null q95, prefix" in printed  # the rule count uses
    assert main(["space", "relate", "check", "--relation", str(out / "PQ_v0.1.json"), "--a", str(a), "--b", str(b),
                 "--n-perm", "0"]) == 0
    assert f"components at r >= {m['r_min']:.3f}, prefix" in capsys.readouterr().out  # no null, r_min alone
    q95, q99 = pd.read_csv(out / "check95.csv"), pd.read_csv(out / "check.csv")
    assert (q95.alpha == 0.05).all() and (q99.alpha == 0.01).all()
    assert (q95.null_q <= q99.null_q + 1e-12).all()

    proj = out / "P_in_PQ.parquet"
    assert main(["space", "relate", "project", "--relation", str(out / "PQ_v0.1.json"), "--side", "a",
                 "--scores", str(a), "-o", str(proj)]) == 0
    P = pd.read_parquet(proj)
    assert list(P.columns) == ["stimulus_id"] + [f"PQ_{j:03d}" for j in range(K_SHARED)]
    assert len(P) == N_ITEMS

    # a table projected through a different block manifest is refused
    other = _write_block(tmp_path, "P", A, {"stimulus_id": P.stimulus_id.to_numpy()}, tag="v2")
    capsys.readouterr()
    assert main(["space", "relate", "project", "--relation", str(out / "PQ_v0.1.json"), "--side", "a",
                 "--scores", str(other), "-o", str(out / "x.parquet")]) == 1
    assert "Re-project the table" in capsys.readouterr().err
    # and so is the right table on the wrong side
    assert main(["space", "relate", "project", "--relation", str(out / "PQ_v0.1.json"), "--side", "b",
                 "--scores", str(a), "-o", str(out / "y.parquet")]) == 1


# --- cv_cca through the shared fit -------------------------------------------


def test_cv_cca_unchanged_by_fit_cca_refactor():
    """Values pinned from psytwill 0.30.1, before the fold loop called fit_cca."""
    rng = np.random.RandomState(0)
    z = rng.randn(500, 3)
    A = np.hstack([z, rng.randn(500, 17)]) @ rng.randn(20, 20) + 0.3 * rng.randn(500, 20)
    B = np.hstack([z, rng.randn(500, 27)]) @ rng.randn(30, 30) + 0.3 * rng.randn(500, 30)
    g = np.repeat(np.arange(25), 20)
    ung = cv_cca(A, B, n_perm=100, rank_cap=16, random_state=0)
    grp = cv_cca(A, B, groups=g, n_perm=100, rank_cap=16, random_state=0)
    np.testing.assert_allclose(ung.r_cv[:4], [0.48141377792295853, 0.49675668675239154,
                                              0.2793962651393823, 0.02345702065099453], rtol=1e-9)
    np.testing.assert_allclose(grp.r_cv[:4], [0.4845029201444371, 0.48697230332125796,
                                              0.3097067814164539, 0.08176737766990819], rtol=1e-9)
    np.testing.assert_allclose(ung.r_train[:2], [0.6164819487849129, 0.5746333577106509], rtol=1e-9)
    assert ung.shared_dims == grp.shared_dims == 3


def test_fit_cca_variates_are_unit_variance_and_paired():
    A, B, _ = _latents()
    cm = fit_cca(A, B, rank_cap=64)
    Pa, Pb = cm.transform_a(A, 3), cm.transform_b(B, 3)
    np.testing.assert_allclose(Pa.std(axis=0, ddof=1), 1.0, atol=1e-8)
    r = [np.corrcoef(Pa[:, j], Pb[:, j])[0, 1] for j in range(3)]
    n = len(A)
    np.testing.assert_allclose(r, cm.r[:3] * n / (n - 1), atol=1e-8)  # see CcaMap.r


def test_fixed_k_freezes_the_map_and_still_records_the_prefix():
    A, B, _ = _latents()
    measured = fit_relation(A, B, name="PQ", n_perm=0)
    k = measured.k
    fixed = fit_relation(A, B, name="PQ", n_perm=0, fixed_k=k + 2)
    assert fixed.k == k + 2 and fixed.manifest["fixed_k"] == k + 2
    assert fixed.manifest["prefix_k"] == k and measured.manifest["prefix_k"] == k
    assert fixed.manifest["k_rule"].startswith("fixed")
    with pytest.raises(SpaceError, match="outside"):
        fit_relation(A, B, name="PQ", n_perm=0, fixed_k=10_000)
    # a fixed k is honoured even where nothing is shared, so a baseline is never refused for it
    rng = np.random.RandomState(1)
    none = fit_relation(rng.randn(300, 8), rng.randn(300, 6), name="PQ", n_perm=0, fixed_k=2)
    assert none.k == 2 and none.manifest["prefix_k"] == 0


# --- per-register coupling (relate schema 1.2) --------------------------------


def _two_registers(n=300, seed=3):
    """One shared latent block; register 'x' couples tightly, register 'y' loosely."""
    rng = np.random.RandomState(seed)
    z = rng.randn(2 * n, K_SHARED)
    noise = np.r_[np.full(n, 0.2), np.full(n, 1.0)][:, None]
    A = np.hstack([z, rng.randn(2 * n, D_A - K_SHARED)]) @ rng.randn(D_A, D_A)
    zb = z + noise * rng.randn(2 * n, K_SHARED)
    B = np.hstack([zb, rng.randn(2 * n, D_B - K_SHARED)]) @ rng.randn(D_B, D_B)
    return A, B, np.r_[["x"] * n, ["y"] * n]


def test_registers_keep_their_own_coupling_and_leave_the_map_alone():
    A, B, reg = _two_registers()
    plain = fit_relation(A, B, name="PQ", n_perm=0, fixed_k=K_SHARED)
    fit = fit_relation(A, B, name="PQ", n_perm=0, fixed_k=K_SHARED, registers=reg, register_key="test")
    np.testing.assert_allclose(fit.project(A, "a"), plain.project(A, "a"))
    assert fit.manifest["r_cv"] == plain.manifest["r_cv"]
    assert plain.manifest["per_register"] is None and plain.manifest["register_key"] is None
    pr = fit.manifest["per_register"]
    assert fit.manifest["register_key"] == "test" and set(pr) == {"x", "y"}
    assert pr["x"]["n"] == pr["y"]["n"] == 300 and pr["x"]["full_rank"]
    assert min(pr["x"]["r"]) > max(pr["y"]["r"])  # the tight register couples more strongly on every direction


def test_conditional_is_the_within_register_regression():
    A, B, reg = _two_registers()
    fit = fit_relation(A, B, name="PQ", n_perm=0, fixed_k=K_SHARED, registers=reg)
    Pa, Pb = fit.project(A, "a"), fit.project(B, "b")
    for r in ("x", "y"):
        a, b = Pa[reg == r], Pb[reg == r]
        # full: ordinary least squares of b on a within the register, residual covariance of its residuals
        coef, icpt, resid = fit.conditional(r, given="a")
        X1 = np.c_[np.ones(len(a)), a]
        beta = np.linalg.lstsq(X1, b, rcond=None)[0]
        np.testing.assert_allclose(icpt, beta[0], atol=1e-10)
        np.testing.assert_allclose(coef, beta[1:].T, atol=1e-10)
        np.testing.assert_allclose(resid, np.cov(b - X1 @ beta, rowvar=False), atol=1e-10)
        # diagonal: l-hub settle 4's register model, mu = my + sy r (p - mp) / sp, var = sy^2 (1 - r^2)
        coef_d, icpt_d, resid_d = fit.conditional(r, given="a", diagonal=True)
        my, sy, mp, sp = b.mean(0), b.std(0, ddof=1), a.mean(0), a.std(0, ddof=1)
        rr = np.array([np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(K_SHARED)])
        np.testing.assert_allclose(icpt_d + a @ coef_d.T, my + sy * rr * (a - mp) / sp, atol=1e-10)
        np.testing.assert_allclose(np.diag(resid_d), sy ** 2 * (1 - rr ** 2), atol=1e-10)
        np.testing.assert_allclose(fit.manifest["per_register"][r]["r"], rr, atol=1e-10)
        # and the other direction
        coef_b, icpt_b, _ = fit.conditional(r, given="b")
        beta_b = np.linalg.lstsq(np.c_[np.ones(len(b)), b], a, rcond=None)[0]
        np.testing.assert_allclose(coef_b, beta_b[1:].T, atol=1e-10)


def test_registers_round_trip_and_refuse_what_they_cannot_say(tmp_path):
    A, B, reg = _two_registers()
    reg = reg.astype(object)  # a "<U1" array would truncate the new label
    reg[:5] = "tiny"  # 5 rows <= 2k: a singular joint covariance
    fit = fit_relation(A, B, name="PQ", n_perm=0, fixed_k=K_SHARED, registers=reg)
    assert fit.manifest["per_register"]["tiny"]["full_rank"] is False
    _, manifest = save_relation(fit, tmp_path, stem="PQ_v0.2")
    back = load_relation(manifest)
    for r in ("x", "y"):
        for got, want in zip(back.conditional(r), fit.conditional(r)):
            np.testing.assert_allclose(got, want, atol=1e-12)
    with pytest.raises(SpaceError, match="singular"):
        back.conditional("tiny")
    back.conditional("tiny", diagonal=True)  # the per-direction coupling is still defined
    with pytest.raises(SpaceError, match="no register 'z'"):
        back.conditional("z")
    with pytest.raises(SpaceError, match="one label per row"):
        fit_relation(A, B, name="PQ", n_perm=0, fixed_k=K_SHARED, registers=reg[:-1])


def test_cli_registers_from_label(tmp_path):
    A, B, _ = _latents()
    half = N_ITEMS // 2
    ids = [f"ext-{'librispeech' if i < half else 'musopen'}-{i:04d}" for i in range(N_ITEMS)]
    a = _write_block(tmp_path, "P", A, {"stimulus_id": ids})
    b = _write_block(tmp_path, "Q", B, {"stimulus_id": ids})
    out = tmp_path / "rel"
    assert main(["space", "relate", "fit", "--a", str(a), "--b", str(b), "--name", "PQ", "--n-perm", "100",
                 "--registers-from-label", "-o", str(out), "--stem", "PQ_v0.2"]) == 0
    m = json.loads((out / "PQ_v0.2.json").read_text())
    assert m["relate_schema_version"] == "1.4" and m["register_key"].startswith("corpus")
    assert all(v["fit"] for v in m["per_register"].values())
    assert {r: v["n"] for r, v in m["per_register"].items()} == {"librispeech": half, "musopen": N_ITEMS - half}
    w = np.load(out / "PQ_v0.2.npz")
    assert w["reg::musopen::cov"].shape == (2 * m["k"], 2 * m["k"])


# --- coupling-only registers (`relate registers`) ------------------------------


def test_added_register_is_the_frozen_maps_moments_and_leaves_the_fit_alone():
    """Fit on register x only; add y through the frozen map. y's moments are those of the
    map's variates on y's rows, exactly as a fit register's are, and nothing else moves."""
    A, B, reg = _two_registers()
    x, y = reg == "x", reg == "y"
    fit = fit_relation(A[x], B[x], name="PQ", n_perm=0, fixed_k=K_SHARED, registers=reg[x], register_key="test")
    Yb = B[y].copy()
    Yb[:7, 0] = np.nan  # rows with a NaN side are dropped, and counted
    out = add_registers(fit, A[y], Yb, reg[y], key="given", tables={"a": {"scores": "a.parquet"}},
                        source={"manifest": "PQ_v0.1.json", "manifest_sha256": "0" * 64})
    np.testing.assert_allclose(out.project(A, "a"), fit.project(A, "a"))
    for f in ("k", "r_cv", "r_insample", "prefix_k", "n_rows", "register_key"):
        assert out.manifest[f] == fit.manifest[f]
    Pa, Pb = fit.project(A[y][7:], "a"), fit.project(B[y][7:], "b")
    J = np.c_[Pa, Pb]
    np.testing.assert_allclose(out.registers["y"].mean, J.mean(0), atol=1e-12)
    np.testing.assert_allclose(out.registers["y"].cov, np.cov(J, rowvar=False), atol=1e-12)
    pr = out.manifest["per_register"]
    assert pr["x"]["fit"] is True and pr["y"]["fit"] is False
    assert pr["y"]["n"] == y.sum() - 7 and pr["y"]["n_dropped_nan"] == 7 and pr["y"]["key"] == "given"
    rr = [np.corrcoef(Pa[:, j], Pb[:, j])[0, 1] for j in range(K_SHARED)]
    np.testing.assert_allclose(pr["y"]["r"], rr, atol=1e-10)
    assert out.manifest["derived_from"] == [{"manifest": "PQ_v0.1.json", "manifest_sha256": "0" * 64}]
    assert out.manifest["relate_schema_version"] == "1.4"
    # the loose register couples less than the tight one it was not fitted on
    assert max(pr["y"]["r"]) < min(pr["x"]["r"])
    # the source fit is untouched
    assert set(fit.registers) == {"x"} and set(fit.manifest["per_register"]) == {"x"}
    # conditional reads an added register as it reads a fit one
    coef, icpt, _ = out.conditional("y", given="a")
    beta = np.linalg.lstsq(np.c_[np.ones(len(Pa)), Pa], Pb, rcond=None)[0]
    np.testing.assert_allclose(coef, beta[1:].T, atol=1e-10)


def test_added_registers_refuse_a_name_already_held_and_ragged_labels():
    A, B, reg = _two_registers()
    fit = fit_relation(A, B, name="PQ", n_perm=0, fixed_k=K_SHARED, registers=reg)
    with pytest.raises(SpaceError, match="already has register"):
        add_registers(fit, A, B, reg, key="given")
    with pytest.raises(SpaceError, match="one label per paired row"):
        add_registers(fit, A, B, np.full(len(A) - 1, "z"), key="given")
    plain = fit_relation(A, B, name="PQ", n_perm=0, fixed_k=K_SHARED)  # fitted without registers
    out = add_registers(plain, A, B, np.full(len(A), "z"), key="given")
    assert set(out.manifest["per_register"]) == {"z"} and out.manifest["register_key"] is None


def test_cli_registers_derives_a_pinned_version_and_never_overwrites(tables, tmp_path, capsys):
    a, b, A, Bc = tables
    out = tmp_path / "rel"
    assert main(["space", "relate", "fit", "--a", str(a), "--b", str(b), "--name", "PQ", "--pool-b", "mean",
                 "--n-perm", "100", "-o", str(out), "--stem", "PQ_v0.1"]) == 0
    src = out / "PQ_v0.1.json"
    before = src.read_bytes()
    # another corpus's rows, scored through the same blocks (byte-identical block manifests)
    A2, B2, rng = _latents(seed=9)
    ids = [f"ext-other-{i:04d}" for i in range(N_ITEMS)]
    od = tmp_path / "other"
    od.mkdir()
    a2 = _write_block(od, "P", A2, {"stimulus_id": ids}, tag="v1")
    b2 = _write_block(od, "Q", B2, {"stimulus_id": ids}, tag="v1")
    assert main(["space", "relate", "registers", "--relation", str(src), "--a", str(a2), "--b", str(b2),
                 "--register", "other", "-o", str(out), "--stem", "PQ_v0.1_reg"]) == 0
    assert "added 1 coupling-only register" in capsys.readouterr().out
    assert src.read_bytes() == before
    m = json.loads((out / "PQ_v0.1_reg.json").read_text())
    v = m["per_register"]["other"]
    assert v["fit"] is False and v["n"] == N_ITEMS and len(v["tables"]["a"]["sha256"]) == 64
    assert m["derived_from"][0]["manifest"] == str(src.resolve())
    back = load_relation(out / "PQ_v0.1_reg.json")
    assert set(back.registers) == {"other"} and back.k == m["k"]
    np.testing.assert_allclose(back.project(A, "a"), load_relation(src).project(A, "a"))
    # never over the source, never over an existing version, and the same name never twice
    assert main(["space", "relate", "registers", "--relation", str(src), "--a", str(a2), "--b", str(b2),
                 "--register", "other", "-o", str(out), "--stem", "PQ_v0.1"]) == 1
    assert "never over it" in capsys.readouterr().err
    assert main(["space", "relate", "registers", "--relation", str(src), "--a", str(a2), "--b", str(b2),
                 "--register", "other", "-o", str(out), "--stem", "PQ_v0.1_reg"]) == 1
    assert "not overwritten" in capsys.readouterr().err
    assert main(["space", "relate", "registers", "--relation", str(out / "PQ_v0.1_reg.json"), "--a", str(a2),
                 "--b", str(b2), "--register", "other", "-o", str(out), "--stem", "PQ_v0.1_reg2"]) == 1
    assert "already has register" in capsys.readouterr().err
    # a table projected through another block is refused, as for check / project
    other = _write_block(od, "P", A2, {"stimulus_id": ids}, tag="v2")
    assert main(["space", "relate", "registers", "--relation", str(src), "--a", str(other), "--b", str(b2),
                 "--register", "x", "-o", str(out), "--stem", "PQ_v0.1_x"]) == 1
    assert "Re-project the table" in capsys.readouterr().err


def test_read_scores_orders_columns_numerically_past_999(tmp_path):
    X = np.zeros((2, 1001))
    t = read_scores(_write_block(tmp_path, "P", X, {"stimulus_id": ["a", "b"]}))
    assert t.columns == [f"P_{j:03d}" for j in range(1001)]  # P_100 is not followed by P_1000


def test_null_join_keys_are_refused_not_dropped(tmp_path):
    from psytwill.relate import pair_tables

    rng = np.random.default_rng(0)
    a = read_scores(_write_block(tmp_path, "P", rng.normal(size=(3, 2)),
                                 {"stimulus_id": ["s1", "s2", "s3"], "chunk_idx": [0, 0, 0]}))
    b = read_scores(_write_block(tmp_path, "Q", rng.normal(size=(3, 2)),
                                 {"stimulus_id": ["s1", "s2", "s3"], "chunk_idx": [0.0, 0.0, np.nan]}))
    with pytest.raises(SpaceError, match="null join key"):
        pair_tables(a, b, ["stimulus_id", "chunk_idx"])


# --- the score view each side was fitted on ----------------------------------


def _view_tables(tmp_path):
    """Side a in both views (the whitened one rescaled per column, as `block_view`
    does), side b in covariance; one block manifest per side."""
    A, B, _ = _latents()
    ids = [f"ext-test-{i:04d}" for i in range(N_ITEMS)]
    lam = np.linspace(4.0, 0.5, D_A)
    a_cov = _write_block(tmp_path, "P", A * np.sqrt(lam), {"stimulus_id": ids}, view="covariance")
    a_wht = _write_block(tmp_path, "P", A, {"stimulus_id": ids}, view="whitened")
    a_old = _write_block(tmp_path, "P", A * np.sqrt(lam), {"stimulus_id": ids})  # pre-`--view` sidecar
    b = _write_block(tmp_path, "Q", B, {"stimulus_id": ids}, view="covariance")
    return a_cov, a_wht, a_old, b


def _fit_cli(tmp_path, a, b, stem):
    out = tmp_path / "rel"
    assert main(["space", "relate", "fit", "--a", str(a), "--b", str(b), "--name", "PQ", "--n-perm", "0",
                 "-o", str(out), "--stem", stem]) == 0
    return out / f"{stem}.json"


def _project_cli(rel, scores, out):
    return main(["space", "relate", "project", "--relation", str(rel), "--side", "a", "--scores", str(scores),
                 "-o", str(out)])


def test_each_side_records_the_view_it_was_fitted_on(tmp_path):
    a_cov, a_wht, a_old, b = _view_tables(tmp_path)
    m = json.loads(_fit_cli(tmp_path, a_wht, b, "PQ_w").read_text())
    assert m["sides"]["a"]["view"] == "whitened" and m["sides"]["b"]["view"] == "covariance"
    # a sidecar from before `--view` existed is the covariance view, the only one there was
    m = json.loads(_fit_cli(tmp_path, a_old, b, "PQ_o").read_text())
    assert m["sides"]["a"]["view"] == "covariance"


def test_scores_in_the_other_view_are_refused(tmp_path, capsys):
    a_cov, a_wht, a_old, b = _view_tables(tmp_path)
    rel = _fit_cli(tmp_path, a_wht, b, "PQ_w")
    capsys.readouterr()
    assert _project_cli(rel, a_cov, tmp_path / "x.parquet") == 1
    err = capsys.readouterr().err
    assert "whitened" in err and "--view whitened" in err
    assert not (tmp_path / "x.parquet").exists()
    # so is a pre-`--view` table, which is covariance
    assert _project_cli(rel, a_old, tmp_path / "y.parquet") == 1
    # and `relate check` refuses the same mix
    assert main(["space", "relate", "check", "--relation", str(rel), "--a", str(a_cov), "--b", str(b),
                 "--n-perm", "0"]) == 1


def test_scores_in_the_fitted_view_project_and_say_so(tmp_path):
    a_cov, a_wht, a_old, b = _view_tables(tmp_path)
    rel = _fit_cli(tmp_path, a_wht, b, "PQ_w")
    out = tmp_path / "P_in_PQ.parquet"
    assert _project_cli(rel, a_wht, out) == 0
    assert json.loads((tmp_path / "P_in_PQ.meta.json").read_text())["view"] == "whitened"
    rel_c = _fit_cli(tmp_path, a_cov, b, "PQ_c")
    assert _project_cli(rel_c, a_old, tmp_path / "old.parquet") == 0  # covariance either way


def _legacy(rel):
    """The same relation as a schema-1.2 manifest: no `view` on its sides."""
    m = json.loads(rel.read_text())
    m["relate_schema_version"] = "1.2"
    for side in m["sides"].values():
        del side["view"]
    rel.write_text(json.dumps(m))
    return rel


def test_a_manifest_without_views_is_read_as_covariance(tmp_path, capsys):
    a_cov, a_wht, a_old, b = _view_tables(tmp_path)
    rel = _legacy(_fit_cli(tmp_path, a_cov, b, "PQ_c"))
    assert _project_cli(rel, a_cov, tmp_path / "c.parquet") == 0
    assert _project_cli(rel, a_old, tmp_path / "o.parquet") == 0
    capsys.readouterr()
    assert _project_cli(rel, a_wht, tmp_path / "w.parquet") == 1
    assert "--view covariance" in capsys.readouterr().err


def test_require_side_compares_views(tmp_path):
    from psytwill.relate import require_side, side_view

    a_cov, a_wht, a_old, b = _view_tables(tmp_path)
    fit = relate_tables(read_scores(a_wht), read_scores(b), name="PQ", join=["stimulus_id"], n_perm=0)
    assert side_view(fit.manifest, "a") == "whitened"
    require_side(fit, read_scores(a_wht), "a")
    with pytest.raises(SpaceError, match="view"):
        require_side(fit, read_scores(a_cov), "a")


def test_a_sidecar_naming_an_unknown_view_is_refused(tmp_path):
    from psytwill.exceptions import InputError

    path = _write_block(tmp_path, "P", np.zeros((2, 2)), {"stimulus_id": ["a", "b"]}, view="correlation")
    with pytest.raises(InputError, match="view"):
        read_scores(path)


# --- degenerate inputs --------------------------------------------------------


def _moment_fit(k, n, cov, mean=None):
    from psytwill.relate import RegisterMoments, RelationFit

    mean = np.zeros(2 * k) if mean is None else mean
    return RelationFit(name="PQ", k=k, map=None, manifest={},
                       registers={"r": RegisterMoments(n=n, mean=mean, cov=np.asarray(cov, dtype=float))})


def test_conditional_refuses_a_register_with_fewer_than_two_rows():
    fit = _moment_fit(1, 1, np.full((2, 2), np.nan))
    with pytest.raises(SpaceError, match="fit row"):
        fit.conditional("r", diagonal=True)


def test_conditional_refuses_a_zero_variance_given_variate():
    fit = _moment_fit(1, 10, [[0.0, 0.0], [0.0, 1.0]])
    with pytest.raises(SpaceError, match="variance"):
        fit.conditional("r", diagonal=True)
    with pytest.raises(SpaceError, match="variance"):
        fit.conditional("r")


def test_conditional_names_a_singular_covariance():
    cov = np.eye(4)
    cov[:2, :2] = [[1.0, 1.0], [1.0, 1.0]]  # the two given variates are collinear
    fit = _moment_fit(2, 50, cov)
    with pytest.raises(SpaceError, match="singular"):
        fit.conditional("r")


def test_pairing_an_empty_table_is_refused():
    from pathlib import Path

    from psytwill.relate import ScoreTable, _pooled

    t = ScoreTable(path=Path("P_scores.parquet"), frame=pd.DataFrame({"stimulus_id": [], "P_000": []}),
                   block="P", key=["stimulus_id"], columns=["P_000"], manifest=Path("P.json"), manifest_sha256="0")
    with pytest.raises(SpaceError, match="no rows"):
        _pooled(t, ["stimulus_id"], "none")


@pytest.mark.parametrize("n_rows", [0, 1, 2])
def test_check_refuses_too_few_finite_rows(n_rows):
    A, B, _ = _latents()
    fit = fit_relation(A, B, name="PQ", n_perm=0)
    Xh, Yh = A[:4].copy(), B[:4].copy()
    Xh[n_rows:] = np.nan
    with pytest.raises(SpaceError, match="finite"):
        check_relation(fit, Xh, Yh, n_perm=10)


def test_fit_refuses_sides_of_different_lengths():
    A, B, _ = _latents()
    with pytest.raises(SpaceError, match="rows"):
        fit_relation(A, B[:-1], name="PQ", n_perm=0)
    with pytest.raises(SpaceError, match="groups"):
        fit_relation(A, B, name="PQ", n_perm=0, groups=np.arange(len(A) - 1))


def test_k_zero_from_the_null_alone_says_so():
    # r_min -1 passes every component on r alone; only the null can refuse them
    rng = np.random.RandomState(1)
    with pytest.raises(SpaceError, match="null"):
        fit_relation(rng.randn(300, 8), rng.randn(300, 6), name="PQ", n_perm=100, r_min=-1.0)


def test_fit_refuses_a_full_map_with_fewer_directions_than_k():
    # A relative whitener tolerance plus the between-group mean shift that
    # all-row centring adds to the top singular value can leave the full fit
    # with a lower rank than every fold reached: k must not exceed its map.
    rng = np.random.RandomState(0)
    g = np.repeat([0, 1], 100)
    z0, z1 = rng.randn(200), rng.randn(200)
    X = np.c_[z0 + 1e4 * g, 1e-6 * z1]
    Y = np.c_[z0 + 0.3 * rng.randn(200), z1 + 0.3 * rng.randn(200)]
    with pytest.raises(SpaceError, match="whitener rank"):
        fit_relation(X, Y, name="PQ", groups=g, n_splits=2, n_perm=0)


# --- equivalence: fold fits reused, null without per-permutation re-centring ----------


def _ref_stability(X, Y, fit, *, groups=None, n_splits=5, random_state=0, rank_cap=None):
    """The pre-reuse stability loop: refit every training fold after cv_cca has fitted it."""
    from psytwill.decompose import cv_splits
    from psytwill.relate import _subspace_overlap

    keep = np.isfinite(X).all(axis=1) & np.isfinite(Y).all(axis=1)
    X, Y = X[keep], Y[keep]
    g = None if groups is None else np.asarray(groups)[keep]
    rc = rank_cap or max(X.shape[1], Y.shape[1]) + 16
    Pa, Pb = fit.map.transform_a(X), fit.map.transform_b(Y)
    out = {"a": [], "b": []}
    for train, _ in cv_splits(len(X), g, n_splits, random_state):
        fm = fit_cca(X[train], Y[train], rc)
        out["a"].append(_subspace_overlap(fm.transform_a(X, fit.k), Pa))
        out["b"].append(_subspace_overlap(fm.transform_b(Y, fit.k), Pb))
    return out


@pytest.mark.parametrize("case", ["plain", "grouped_nan", "rank_cap", "fixed_k", "float32"])
def test_fit_relation_stability_matches_a_fresh_refit_of_each_fold(case):
    A, B, rng = _latents(seed=3)
    kw = {}
    if case == "float32":  # the CV fits float64 copies; the stability read keeps the caller's dtype
        A, B = A.astype(np.float32), B.astype(np.float32)
    if case == "grouped_nan":
        A = A.copy()
        A[[5, 6]] = np.nan
        B = B.copy()
        B[40, 0] = np.inf
        kw["groups"] = np.repeat(np.arange(20), N_ITEMS // 20)
    elif case == "rank_cap":
        kw["rank_cap"] = 8
    elif case == "fixed_k":
        kw["fixed_k"] = 1
    fit = fit_relation(A, B, name="PQ", n_perm=99, **kw)
    ref = _ref_stability(A, B, fit, groups=kw.get("groups"), rank_cap=kw.get("rank_cap"))
    st = fit.manifest["subspace_stability"]
    for side in "ab":
        assert st[side]["per_fold"] == [round(v, 6) for v in ref[side]]  # bit-identical before rounding
        assert st[side]["mean"] == float(np.mean(ref[side]))
        assert st[side]["min"] == float(np.min(ref[side]))
    res = cv_cca(*(M[np.isfinite(A).all(1) & np.isfinite(B).all(1)] for M in (A, B)), n_perm=99,
                 groups=None if "groups" not in kw else kw["groups"][np.isfinite(A).all(1) & np.isfinite(B).all(1)],
                 rank_cap=kw.get("rank_cap") or max(D_A, D_B) + 16)
    assert fit.manifest["r_cv"] == res.r_cv and fit.manifest["null_q"] == res.null_q


def _ref_check_null(fit, X, Y, n_perm, block_size, random_state):
    from psytwill.compare import block_permutation
    from psytwill.decompose import _colwise_corr

    keep = np.isfinite(X).all(axis=1) & np.isfinite(Y).all(axis=1)
    Pa, Pb = fit.project(X[keep], "a"), fit.project(Y[keep], "b")
    rng = np.random.RandomState(random_state)
    return np.array([_colwise_corr(Pa, Pb[block_permutation(len(Pb), rng, block_size)]) for _ in range(n_perm)])


@pytest.mark.parametrize("n_perm,block_size,seed", [(200, None, 0), (150, 7, 4), (0, None, 0), (50, None, 9)])
def test_check_relation_matches_the_recentring_null(n_perm, block_size, seed):
    A, B, _ = _latents()
    fit = fit_relation(A, B, name="PQ", n_perm=0)
    Ah, Bh = A[300:].copy(), B[300:].copy()
    Ah[2] = np.nan  # a dropped row
    res = check_relation(fit, Ah, Bh, n_perm=n_perm, block_size=block_size, random_state=seed, alpha=0.05)
    null = _ref_check_null(fit, Ah, Bh, n_perm, block_size, seed)
    alpha = 0.05
    q = np.quantile(null, 1 - alpha, axis=0) if n_perm else np.full(fit.k, np.nan)
    np.testing.assert_allclose(res.null_q, q, rtol=1e-12, atol=0)
    rm = fit.manifest["r_min"]
    ok = (res.r >= rm) & (res.r > q) if n_perm else res.r >= rm
    assert res.count == int(ok.sum()) and res.n == 99
