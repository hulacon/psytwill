"""CV-CCA decomposition: recovers a planted shared subspace, and nothing else.

The measure exists because plain CCA is catastrophically optimistic in-sample
— at modest n it finds near-perfect correlations between independent spaces.
The tests here plant a known number of shared dimensions and require the
cross-validated count to find exactly that many, and to find zero where zero
were planted. If either fails, the count is reading fit, not structure.
"""

import json

import numpy as np
import pytest

from psytwill.decompose import (
    COMPONENT_COLUMNS,
    SUMMARY_COLUMNS,
    CvCcaResult,
    cv_cca,
    decompose_spaces,
    shared_prefix,
    write_decomposition,
)
from psytwill.exceptions import SpaceError
from psytwill.store import SpaceMatrix


@pytest.fixture
def rng():
    return np.random.RandomState(0)


def planted_pair(rng, n=600, k=3, d_a=20, d_b=30, noise=0.3):
    """Two spaces sharing exactly ``k`` latent dimensions."""
    z = rng.randn(n, k)
    Xa = np.hstack([z, rng.randn(n, d_a - k)]) @ rng.randn(d_a, d_a)
    Xb = np.hstack([z, rng.randn(n, d_b - k)]) @ rng.randn(d_b, d_b)
    Xa += noise * rng.randn(*Xa.shape)
    Xb += noise * rng.randn(*Xb.shape)
    return Xa, Xb


# --- the count -------------------------------------------------------------


def test_recovers_planted_shared_dimensions(rng):
    Xa, Xb = planted_pair(rng, k=3)
    res = cv_cca(Xa, Xb, n_perm=100)
    assert res.shared_dims == 3


def test_independent_spaces_share_nothing(rng):
    Xa = rng.randn(400, 15)
    Xb = rng.randn(400, 25)
    res = cv_cca(Xa, Xb, n_perm=100)
    assert res.shared_dims == 0


def test_correlated_scalars_share_one_dimension(rng):
    a = rng.randn(300, 1)
    b = a + 0.2 * rng.randn(300, 1)
    res = cv_cca(a, b, n_perm=100)
    assert res.n_components == 1
    assert res.shared_dims == 1


def test_independent_scalars_share_zero(rng):
    res = cv_cca(rng.randn(300, 1), rng.randn(300, 1), n_perm=100)
    assert res.shared_dims == 0


def test_train_correlations_are_optimistic_and_cv_is_not(rng):
    """The reason this measure is cross-validated at all."""
    Xa = rng.randn(120, 40)
    Xb = rng.randn(120, 40)
    res = cv_cca(Xa, Xb, n_perm=0)
    assert res.r_train[0] > 0.7  # in-sample CCA "finds" a strong correlation
    assert abs(res.r_cv[0]) < 0.5  # held-out, it is noise
    assert res.shared_dims == -1  # no null, no count


def test_prefix_rule_stops_at_first_failure():
    r_cv = np.array([0.9, 0.1, 0.8])
    null_q = np.array([0.2, 0.2, 0.2])
    assert shared_prefix(r_cv, null_q) == 1


# --- structure handling ----------------------------------------------------


def test_nan_rows_are_dropped_and_counted(rng):
    Xa, Xb = planted_pair(rng, k=2)
    Xb[5, 0] = np.nan
    res = cv_cca(Xa, Xb, n_perm=100)
    assert res.n_used == Xa.shape[0] - 1
    assert res.n_dropped == 1


def test_grouped_folds_hold_whole_groups_out(rng):
    Xa, Xb = planted_pair(rng, n=600, k=2)
    groups = np.repeat(np.arange(10), 60)
    res = cv_cca(Xa, Xb, groups=groups, n_perm=100, block_size=20)
    assert res.grouped
    assert res.shared_dims == 2


def test_single_group_is_refused(rng):
    Xa, Xb = planted_pair(rng)
    with pytest.raises(SpaceError):
        cv_cca(Xa, Xb, groups=np.zeros(Xa.shape[0]))


def test_rank_cap_bounds_the_component_count(rng):
    Xa, Xb = planted_pair(rng, d_a=30, d_b=30)
    res = cv_cca(Xa, Xb, rank_cap=5, n_perm=0)
    assert res.n_components == 5
    assert res.rank_x == 5 and res.rank_y == 5


def test_deterministic_under_a_seed(rng):
    Xa, Xb = planted_pair(rng, k=2)
    a = cv_cca(Xa, Xb, n_perm=100, random_state=7)
    b = cv_cca(Xa, Xb, n_perm=100, random_state=7)
    assert a.r_cv == b.r_cv and a.null_q == b.null_q


def test_constant_space_is_refused(rng):
    with pytest.raises(SpaceError):
        cv_cca(np.ones((100, 3)), rng.randn(100, 3), n_perm=0)


# --- driver ----------------------------------------------------------------


def space(name, X):
    return SpaceMatrix(
        name=name,
        labels=[str(i) for i in range(X.shape[0])],
        X=X,
        features=[f"f{j}" for j in range(X.shape[1])],
        modality="visual",
        extractor="test",
    )


@pytest.fixture
def inventory(rng):
    z = rng.randn(300, 2)
    return {
        "ebind": space("ebind", np.hstack([z, rng.randn(300, 8)])),
        "twin": space("twin", np.hstack([z, rng.randn(300, 4)])),
        "alien": space("alien", rng.randn(300, 6)),
    }


def test_driver_runs_source_against_every_other_space(inventory):
    res = decompose_spaces(inventory, "ebind", n_perm=100)
    assert sorted(res.summary["target"]) == ["alien", "twin"]
    assert set(res.summary["source"]) == {"ebind"}
    by_target = res.summary.set_index("target")["shared_dims"]
    assert by_target["twin"] == 2
    assert by_target["alien"] == 0


def test_driver_component_rows_match_summary_counts(inventory):
    res = decompose_spaces(inventory, "ebind", n_perm=100)
    for row in res.summary.itertuples():
        comp = res.components[res.components["target"] == row.target]
        assert len(comp) == row.n_components
        assert int(comp["shared"].sum()) == row.shared_dims


def test_driver_refuses_an_unloaded_source(inventory):
    with pytest.raises(SpaceError):
        decompose_spaces(inventory, "nope")


def test_columns_are_the_declared_schema(inventory):
    res = decompose_spaces(inventory, "ebind", n_perm=100)
    assert tuple(res.components.columns) == COMPONENT_COLUMNS
    assert tuple(res.summary.columns) == SUMMARY_COLUMNS


def test_cli_decompose_writes_all_three_outputs(tmp_path):
    import pandas as pd

    from psytwill.cli import main

    rng = np.random.RandomState(0)
    stimuli = [f"img{i:03d}" for i in range(30)]
    rows = [
        {
            "stimulus_id": s,
            "modality": "visual",
            "extractor": "viz2psy",
            "model": model,
            "feature": f"{model}_{d:03d}",
            "value": float(rng.randn()),
            "value_str": None,
        }
        for model, dim in (("ebind", 5), ("gist", 4))
        for s in stimuli
        for d in range(dim)
    ]
    pd.DataFrame(rows).to_parquet(tmp_path / "image.parquet", index=False)

    out = tmp_path / "decomp"
    rc = main(
        [
            "decompose",
            f"{tmp_path/'image.parquet'}:image",
            "-o",
            str(out),
            "--source",
            "image:ebind",
            "--permutations",
            "100",
            "--n-splits",
            "3",
        ]
    )
    assert rc == 0
    summ = pd.read_parquet(out / "space_decomposition.summary.parquet")
    assert list(summ["target"]) == ["image:gist"]
    meta = json.loads((out / "space_decomposition.meta.json").read_text())
    assert meta["config"]["source"] == "image:ebind"
    assert "load_report" in meta


def test_write_round_trips_with_a_versioned_sidecar(inventory, tmp_path):
    import pandas as pd

    res = decompose_spaces(inventory, "ebind", n_perm=100)
    paths = write_decomposition(
        res, tmp_path, name="t", inputs=["a.parquet"], labels=["0", "1"]
    )
    meta = json.loads((tmp_path / "t.meta.json").read_text())
    assert meta["schema_version"] == "1.0"
    assert meta["table"] == "space_decomposition"
    assert meta["config"]["source"] == "ebind"
    comp = pd.read_parquet(paths["components"])
    summ = pd.read_parquet(paths["summary"])
    assert tuple(comp.columns) == COMPONENT_COLUMNS
    assert tuple(summ.columns) == SUMMARY_COLUMNS


def test_driver_refuses_spaces_whose_rows_are_in_a_different_order(inventory):
    t = inventory["twin"]
    flipped = SpaceMatrix(name="twin", labels=t.labels[::-1], X=t.X[::-1].copy(), features=t.features)
    with pytest.raises(SpaceError, match="labels"):
        decompose_spaces({"ebind": inventory["ebind"], "twin": flipped}, "ebind", n_perm=0)


@pytest.mark.parametrize("rank_cap", [0, -1])
def test_rank_cap_below_one_is_refused(rng, rank_cap):
    X, Y = rng.randn(60, 4), rng.randn(60, 3)
    with pytest.raises(SpaceError, match="rank_cap"):
        cv_cca(X, Y, rank_cap=rank_cap, n_perm=0)


def test_a_space_with_no_columns_is_refused(rng):
    with pytest.raises(SpaceError, match="column"):
        cv_cca(np.empty((60, 0)), rng.randn(60, 3), n_perm=0)


# --- the gate is the reported p ----------------------------------------------


def _boundary_pair(seed=7, n=200):
    """One weak shared latent whose held-out r sits within a null draw of the q99."""
    rng = np.random.RandomState(seed)
    z = rng.randn(n, 1)
    a = np.hstack([z + 4.5 * rng.randn(n, 1), rng.randn(n, 3)])
    b = np.hstack([z + 4.5 * rng.randn(n, 1), rng.randn(n, 3)])
    return a, b


def test_shared_is_gated_on_the_reported_p():
    """r_cv clears the interpolated q99 but two null draws reach it: p = 2/101 > .01."""
    a, b = _boundary_pair()
    res = cv_cca(a, b, n_perm=100, rank_cap=4)
    assert res.r_cv[0] > res.null_q[0]  # the quantile alone would have called it shared
    assert res.p_values[0] > res.prefix_alpha
    assert res.shared_dims == 0
    for seed in range(5):
        r = cv_cca(*planted_pair(np.random.RandomState(seed), k=2), n_perm=100)
        ok = np.asarray(r.p_values) <= r.prefix_alpha
        assert r.shared_dims == int(np.argmin(np.append(ok, False)))


def test_perm_floor_above_alpha_is_refused(rng):
    Xa, Xb = planted_pair(rng, k=2)
    with pytest.raises(SpaceError, match="minimum permutation p"):
        cv_cca(Xa, Xb, n_perm=50)  # 1/51 > .01
    with pytest.raises(SpaceError, match="minimum permutation p"):
        cv_cca(Xa, Xb, n_perm=19, prefix_alpha=0.04)
    assert cv_cca(Xa, Xb, n_perm=99).shared_dims == 2  # 1/100 = .01 can reach alpha
    assert cv_cca(Xa, Xb, n_perm=19, prefix_alpha=0.05).shared_dims == 2
    assert cv_cca(Xa, Xb, n_perm=0).shared_dims == -1  # no null, nothing to floor


def test_cli_help_describes_the_p_gate_and_the_permutation_floor():
    import argparse

    from psytwill.cli import build_parser

    sub = next(a for a in build_parser()._actions if isinstance(a, argparse._SubParsersAction))
    opts = {o: a.help for a in sub.choices["decompose"]._actions for o in a.option_strings}
    assert "p <= alpha" in opts["--prefix-alpha"]
    assert "permutation floor" in opts["--prefix-alpha"]
    assert "ceil(1/alpha) - 1" in opts["--permutations"]
    assert "refused" in opts["--permutations"]


# --- equivalence with the re-centring null and the per-target source refit -----------


def _ref_cv_cca(X, Y, *, groups=None, n_splits=5, rank_cap=128, n_perm=250, block_size=None,
                prefix_alpha=0.01, random_state=0):
    """The pre-cache cv_cca: every fold refits both whiteners, every permutation re-centres both sides."""
    from psytwill.compare import _align, block_permutation
    from psytwill.decompose import _colwise_corr, check_perm_floor, cv_splits, fit_cca

    if n_perm:
        check_perm_floor(n_perm, prefix_alpha)
    A, B, g, n_dropped = _align(X, Y, groups)
    n = A.shape[0]
    if n < 6:
        raise SpaceError(f"Need at least 6 usable rows; {n} survived NaN removal.")
    splits = cv_splits(n, g, n_splits, random_state)
    per_fold, fits = [], []
    for train, test in splits:
        cm = fit_cca(A[train], B[train], rank_cap)
        fits.append(cm)
        per_fold.append((np.clip(cm.r, 0.0, 1.0), cm.transform_a(A[test]), cm.transform_b(B[test])))
    C = min(min(len(s), Pa.shape[1], Pb.shape[1]) for s, Pa, Pb in per_fold)
    r_train = np.mean([s[:C] for s, _, _ in per_fold], axis=0)
    r_cv = np.mean([_colwise_corr(Pa[:, :C], Pb[:, :C]) for _, Pa, Pb in per_fold], axis=0)
    null = np.empty((n_perm, C))
    if n_perm:
        rng = np.random.RandomState(random_state)
        for p in range(n_perm):
            draws = []
            for _, Pa, Pb in per_fold:
                perm = block_permutation(Pa.shape[0], rng, block_size)
                draws.append(_colwise_corr(Pa[:, :C], Pb[perm, :C]))
            null[p] = np.mean(draws, axis=0)
        null_q = np.quantile(null, 1.0 - prefix_alpha, axis=0)
        p_values = (1 + (null >= r_cv[None, :]).sum(axis=0)) / (n_perm + 1)
        shared = int(np.argmin(np.append(p_values <= prefix_alpha, False)))
    else:
        null_q, p_values, shared = np.full(C, np.nan), np.full(C, np.nan), -1
    return dict(r_train=r_train, r_cv=r_cv, null_q=null_q, p_values=p_values, shared_dims=shared,
                n_components=C, n_used=n, n_dropped=n_dropped, n_splits=len(splits)), null, fits


def _assert_matches_ref(res, ref):
    # the fold fits and held-out r are computed exactly as before: bit-identical
    np.testing.assert_array_equal(res.r_train, ref["r_train"])
    np.testing.assert_array_equal(res.r_cv, ref["r_cv"])
    # the null differs only in the order a permuted column's mean is summed: rounding
    np.testing.assert_allclose(res.null_q, ref["null_q"], rtol=1e-12, atol=0)
    np.testing.assert_array_equal(res.p_values, ref["p_values"])
    for f in ("shared_dims", "n_components", "n_used", "n_dropped", "n_splits"):
        assert getattr(res, f) == ref[f], f


def _equivalence_cases():
    rng = np.random.RandomState(7)
    Xa, Xb = planted_pair(rng, n=240, k=2, d_a=9, d_b=7)
    groups = np.repeat(np.arange(12), 20)
    nan_a = Xa.copy()
    nan_a[[3, 50, 51]] = np.nan
    nan_b = Xb.copy()
    nan_b[100, 2] = np.nan
    const = Xb.copy()
    const[:, 0] = 0.1  # a constant column: whitened away, never a NaN r
    one = rng.randn(240, 1)
    return {
        "ungrouped": (Xa, Xb, {}),
        "grouped": (Xa, Xb, {"groups": groups}),
        "grouped_blocks": (Xa, Xb, {"groups": groups, "block_size": 5}),
        "nan_rows": (nan_a, nan_b, {"groups": groups}),
        "constant_column": (Xa, const, {}),
        "single_column": (one, one + 0.5 * rng.randn(240, 1), {}),
        "rank_cap_1": (Xa, Xb, {"rank_cap": 1}),
        "alpha_05": (Xa, Xb, {"n_perm": 19, "prefix_alpha": 0.05, "random_state": 3}),
        "no_null": (Xa, Xb, {"n_perm": 0}),
        "string_groups": (Xa, Xb, {"groups": np.array([f"g{i % 7}" for i in range(240)], dtype=object)}),
    }


@pytest.mark.parametrize("case", list(_equivalence_cases()))
def test_cv_cca_matches_the_recentring_reference(case):
    X, Y, kw = _equivalence_cases()[case]
    kw = {"n_perm": 199, **kw}
    ref, _, _ = _ref_cv_cca(X, Y, **kw)
    _assert_matches_ref(cv_cca(X, Y, **kw), ref)


def test_cv_cca_null_ties_with_an_identity_permutation_are_kept():
    """Six rows, two per fold: a permutation that leaves Pb as it is scores exactly r_cv, as before."""
    rng = np.random.RandomState(1)
    a = rng.randn(6, 1)
    b = a + 0.3 * rng.randn(6, 1)
    ref, null, _ = _ref_cv_cca(a, b, n_splits=3, n_perm=99)
    assert (null[:, 0] == ref["r_cv"][0]).any()  # the fixture does hold exact ties
    _assert_matches_ref(cv_cca(a, b, n_splits=3, n_perm=99), ref)


def test_cv_cca_refusals_are_unchanged(rng):
    Xa, Xb = planted_pair(rng, n=60, k=1)
    with pytest.raises(SpaceError, match="minimum permutation p"):
        cv_cca(Xa, Xb, n_perm=50)
    with pytest.raises(SpaceError, match="at least 6 usable rows"):
        cv_cca(Xa[:5], Xb[:5], n_perm=0)
    with pytest.raises(SpaceError, match="single group"):
        cv_cca(Xa, Xb, groups=np.zeros(60), n_perm=0)


def test_decompose_spaces_matches_per_target_reference():
    """One source against targets with their own NaN rows: the cached source whiteners change nothing."""
    rng = np.random.RandomState(11)
    n = 200
    z = rng.randn(n, 2)
    labels = [f"row_{i}" for i in range(n)]

    def space(name, d, nan_rows=()):
        X = np.hstack([z, rng.randn(n, d - 2)]) @ rng.randn(d, d) + 0.3 * rng.randn(n, d)
        X[list(nan_rows)] = np.nan
        return SpaceMatrix(name=name, labels=labels, X=X, features=[f"{name}_{j:03d}" for j in range(d)])

    spaces = {"src": space("src", 8, nan_rows=[0]), "t1": space("t1", 6), "t2": space("t2", 5),
              "t3": space("t3", 7, nan_rows=[10, 11]), "t4": space("t4", 4)}
    groups = np.repeat(np.arange(10), 20)
    out = decompose_spaces(spaces, "src", groups=groups, n_perm=99, rank_cap=6)
    for tgt in ("t1", "t2", "t3", "t4"):
        ref, _, _ = _ref_cv_cca(spaces["src"].X, spaces[tgt].X, groups=groups, n_perm=99, rank_cap=6)
        comp = out.components[out.components["target"] == tgt]
        np.testing.assert_array_equal(comp["r_train"], ref["r_train"])
        np.testing.assert_array_equal(comp["r_cv"], ref["r_cv"])
        np.testing.assert_allclose(comp["null_q"], ref["null_q"], rtol=1e-12, atol=0)
        np.testing.assert_array_equal(comp["p_value"], ref["p_values"])
        summ = out.summary[out.summary["target"] == tgt].iloc[0]
        assert summ["shared_dims"] == ref["shared_dims"]
        assert summ["n_used"] == ref["n_used"] and summ["n_dropped"] == ref["n_dropped"]
    assert list(out.summary["target"]) == ["t1", "t2", "t3", "t4"]
