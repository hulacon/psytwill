"""Private-block fit tests (psytwill.space).

Synthetic members are linear read-outs of one low-rank latent plus noise, so
the fitted block must subsume every member at a small k, and a member built
from an independent latent must fail the criterion.
"""

import json

import numpy as np
import pytest

from psytwill.space import (
    BLOCK_VIEWS,
    MIN_ROWS_PER_K,
    MIN_SUPPORT,
    MIN_SPREAD,
    OOF_FOLD,
    BlockFit,
    _check_present,
    _fold_frame,
    _pairwise_block_pca,
    apply_structural_fill,
    column_support,
    detect_structural_columns,
    drop_low_support,
    prepare_member,
    check_fit,
    check_member,
    DEFAULT_N_SPLITS,
    FOLD_DEFAULTS_RULE,
    TEMPERED_EXPONENT,
    corpus_row_weights,
    corpus_weight_shares,
    resolve_weight_exponent,
    eval_subsample,
    fit_block,
    fit_block_map,
    fit_whitener,
    block_view,
    load_fit,
    member_spread,
    resolve_member_windows,
    save_fit,
    structural_fill_values,
    unscoreable_reason,
)
from psytwill.compare import neighbor_overlap_null
from psytwill.exceptions import SpaceError
from psytwill.store import SpaceMatrix

N, LATENT = 600, 4


def _member(name, rng, Z, dim, noise=0.05):
    W = rng.normal(size=(Z.shape[1], dim))
    X = Z @ W + noise * rng.normal(size=(Z.shape[0], dim))
    return SpaceMatrix(name=name, labels=[f"s{i:04d}" for i in range(Z.shape[0])],
                       X=X, features=[f"{name}_{j:03d}" for j in range(dim)])


@pytest.fixture
def members():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(N, LATENT))
    return {
        "a": _member("a", rng, Z, 64),
        "b": _member("b", rng, Z, 12),
        "c": _member("c", rng, Z, 6),
    }, Z


def _undefined():
    return {"means": "undefined", "when": "gate off"}


def _missing():
    return {"means": "missing", "when": "extraction failed"}


def _fit_kwargs():
    # small null / subset so the suite stays fast; the criterion is unchanged.
    # These tests pin the 0.2.x ridge criterion (kept to rebuild 0.2.x fits);
    # the variance-kept default is tests/test_variance_kept.py's
    return dict(n_splits=3, n_perm=150, eval_n=None, k_nn=10, k_schedule=(2, 4, 8, 16), criterion="ridge")


class TestWhitener:
    def test_whitened_rank_follows_participation_ratio(self, members):
        sp, _ = members
        w = fit_whitener(sp["a"], sp["a"].X)
        assert 1 <= w.rank <= 8  # 4 latent dims + noise: PR is a little above 4
        Z = w.transform(sp["a"].X)
        assert Z.shape == (N, w.rank)
        cov = np.cov(Z, rowvar=False)
        assert np.allclose(np.diag(cov), 1.0, atol=1e-6)

    def test_constant_columns_do_not_blow_up(self, members):
        sp, _ = members
        X = sp["b"].X.copy()
        X[:, 0] = 3.0
        w = fit_whitener(sp["b"], X)
        assert np.isfinite(w.transform(X)).all()


class TestFit:
    def test_shared_latent_is_subsumed_at_small_k(self, members):
        sp, _ = members
        fit = fit_block(sp, ["a", "b", "c"], block="T", **_fit_kwargs())
        assert fit.manifest["subsumes_all_members"]
        assert fit.k <= 8
        assert fit.manifest["k_below_pr_bound"]
        for m in fit.members:
            assert fit.manifest["per_member"][m]["passed_all_folds"]
        assert all(r["k"] <= fit.k for r in fit.curve)  # walk stopped at the first pass

    def test_independent_member_raises_k(self, members):
        # a block is the union of its members: an unrelated member is still
        # subsumed, but only once k grows to cover its own latent
        sp, _ = members
        rng = np.random.default_rng(1)
        Z2 = rng.normal(size=(N, LATENT))
        sp = dict(sp)
        sp["d"] = _member("d", rng, Z2, 10)
        alone = fit_block(sp, ["a"], block="T", r2_min=0.9, **_fit_kwargs())
        both = fit_block(sp, ["a", "d"], block="T", r2_min=0.9, **_fit_kwargs())
        assert both.manifest["subsumes_all_members"]
        assert both.k > alone.k
        assert both.k >= 2 * LATENT

    def test_lenient_r2_retains_fewer_dims(self, members):
        # the pre-registered R^2 >= .5 accepts half the latent; a stricter
        # threshold pushes k up to the true latent rank — the threshold is
        # part of the retention rule, not just the verdict
        sp, _ = members
        kw = _fit_kwargs()
        lenient = fit_block(sp, ["a", "b", "c"], block="T", r2_min=0.5, **kw)
        strict = fit_block(sp, ["a", "b", "c"], block="T", r2_min=0.9, **kw)
        assert lenient.k <= strict.k
        assert strict.k >= LATENT

    def test_project_and_roundtrip(self, members, tmp_path):
        sp, Z = members
        fit = fit_block(sp, ["a", "b", "c"], block="T", r2_min=0.9, **_fit_kwargs())
        S, labels = fit.project(sp)
        assert S.shape == (N, fit.k)
        assert labels == sp["a"].labels
        # block scores span the latent: ridge from scores recovers Z
        from sklearn.linear_model import Ridge
        r2 = Ridge(alpha=1e-3).fit(S, Z).score(S, Z)
        assert r2 > 0.95
        npz, manifest, curve = save_fit(fit, tmp_path)
        assert npz.exists() and manifest.exists() and curve.exists()
        back = load_fit(manifest)
        assert isinstance(back, BlockFit)
        S2, _ = back.project(sp)
        assert np.allclose(S, S2)

    def test_check_on_a_fresh_table(self, members, tmp_path):
        sp, _ = members
        fit = fit_block(sp, ["a", "b"], block="T", **_fit_kwargs())
        rng = np.random.default_rng(7)
        Z = rng.normal(size=(200, LATENT))
        # fresh rows from the same generative model, same feature columns
        fresh = {}
        for m in ("a", "b"):
            W = np.linalg.lstsq(np.random.default_rng(0).normal(size=(N, LATENT)), sp[m].X, rcond=None)[0]
            fresh[m] = SpaceMatrix(name=m, labels=[f"f{i}" for i in range(200)], X=Z @ W,
                                   features=sp[m].features)
        rows = check_fit(fit, fresh, n_perm=150, eval_n=None, k_nn=10)
        assert {r["member"] for r in rows} == {"a", "b"}
        assert all(r["passed"] for r in rows)

    def test_feature_mismatch_is_refused(self, members):
        sp, _ = members
        fit = fit_block(sp, ["a"], block="T", **_fit_kwargs())
        bad = {"a": SpaceMatrix(name="a", labels=sp["a"].labels, X=sp["a"].X[:, :10],
                                features=sp["a"].features[:10])}
        with pytest.raises(Exception):
            check_fit(fit, bad, n_perm=150, eval_n=None)


    def test_permutation_floor_is_refused(self, members):
        sp, _ = members
        with pytest.raises(Exception, match="cannot beat alpha"):
            fit_block(sp, ["a"], n_perm=50, alpha=0.01, eval_n=None, n_splits=3, criterion="ridge")


class TestNaNPolicy:
    def test_mostly_undefined_column_is_dropped_and_recorded(self, members):
        sp, _ = members
        X = sp["b"].X.copy()
        X[:, 0] = np.nan
        X[::50, 0] = 1.0  # defined for 2 % of rows
        X[::7, 1] = np.nan  # sparse gaps stay; b is absent from those rows
        sp = dict(sp)
        sp["b"] = SpaceMatrix(name="b", labels=sp["b"].labels, X=X, features=sp["b"].features)
        kept, dropped = prepare_member(sp["b"])
        assert dropped == ["b_000"] and kept.dim == 11
        nulls = {"b": {c: _missing() for c in ("b_000", "b_001")}}
        fit = fit_block(sp, ["a", "b"], block="T", r2_min=0.9, nulls=nulls, **_fit_kwargs())
        assert fit.manifest["per_member"]["b"]["dropped_columns"] == ["b_000"]
        assert fit.manifest["subsumes_all_members"]
        # projecting the original (13-column) table selects the kept columns by name
        S, _ = fit.project(sp)
        assert np.isfinite(S).all() and S.shape[1] == fit.k
        rows = check_fit(fit, sp, n_perm=150, eval_n=None, k_nn=10)
        assert all(r["passed"] for r in rows)



class TestMinimumSupport:
    """A column almost every fit row holds at one value is dropped before
    whitening (DECIDED 2026-10-01): V_v0.6 standardized `yolo_hair_drier` on
    one positive NSD image, and one friends frame with a hair dryer then sat
    268 SDs out and sank unrelated members' held-out R^2."""

    def _with_rare(self, sp, n_pos):
        X = np.c_[sp["b"].X, np.zeros(N)]
        X[:n_pos, -1] = 1.0
        return SpaceMatrix(name="b", labels=sp["b"].labels, X=X,
                           features=sp["b"].features + ["b_rare"])

    def test_support_counts_rows_off_the_modal_value(self, members):
        sp, _ = members
        b = self._with_rare(sp, 3)
        sup = column_support(b)
        assert sup[-1] == 3
        assert (sup[:-1] == N - 1).all()  # continuous: every value distinct

    def test_low_support_column_is_dropped_and_recorded(self, members):
        sp, _ = members
        sp = dict(sp)
        sp["b"] = self._with_rare(sp, 1)
        kept, dropped = drop_low_support(sp["b"])
        assert dropped == ["b_rare"] and kept.dim == 12
        fit = fit_block(sp, ["a", "b"], block="T", r2_min=0.9, **_fit_kwargs())
        assert fit.manifest["per_member"]["b"]["low_support_columns"] == ["b_rare"]
        assert fit.manifest["min_support"] == MIN_SUPPORT
        assert "b_rare" not in fit.map.whiteners["b"].features
        # a later table where the rare column fires is read without it
        X = sp["b"].X.copy()
        X[:, -1] = 1.0
        hot = dict(sp, b=SpaceMatrix(name="b", labels=sp["b"].labels, X=X, features=sp["b"].features))
        S0, _ = fit.project(sp)
        S1, _ = fit.project(hot)
        assert np.allclose(S0, S1)

    def test_column_at_the_floor_is_kept_and_rule_can_be_switched_off(self, members):
        sp, _ = members
        b = self._with_rare(sp, MIN_SUPPORT)
        assert drop_low_support(b)[1] == []
        assert drop_low_support(self._with_rare(sp, 1), 0)[1] == []

    def test_member_with_no_supported_column_is_refused(self):
        b = SpaceMatrix(name="b", labels=[f"s{i}" for i in range(50)], X=np.zeros((50, 2)),
                        features=["b_000", "b_001"])
        with pytest.raises(SpaceError, match="minimum support"):
            drop_low_support(b)


class TestRankMetricRule:
    """Cosine neighbour graphs are degenerate below whitened rank 3.

    In one dimension cosine similarity takes only +/-1, so every pair ties and
    the stable argsort hands back the same index list for every row. The graph
    is then a constant and its overlap with anything is chance. DECIDED
    2026-09-12: score those members with Euclidean neighbours instead.
    """

    def test_metric_selected_by_rank(self):
        from psytwill.space import EUCLIDEAN_RANK_BELOW, metric_for_rank

        assert EUCLIDEAN_RANK_BELOW == 3
        assert [metric_for_rank(r) for r in (1, 2)] == ["euclidean", "euclidean"]
        assert [metric_for_rank(r) for r in (3, 4, 91)] == ["cosine"] * 3

    def test_cosine_graph_is_constant_on_a_one_column_member(self):
        """The defect itself, pinned: an all-positive 1-d member yields one
        neighbour set for (almost) every row, so overlap cannot beat its null."""
        from collections import Counter

        from psytwill.compare import knn_indices

        rng = np.random.default_rng(0)
        y = 5.0 + 2.0 * rng.normal(size=(N, 1))  # an all-positive rating scale
        cos = [tuple(r) for r in knn_indices(y, k=10, metric="cosine")]
        euc = [tuple(r) for r in knn_indices(y, k=10, metric="euclidean")]
        assert Counter(cos).most_common(1)[0][1] / len(cos) > 0.95  # ~one set
        assert len(set(euc)) == len(euc)  # a genuine ordering, all distinct

    def test_rank_one_member_subsumes_under_the_rule(self, members):
        """A 1-d member that is a clean read-out of the shared latent must pass.

        Under cosine it cannot, at any k -- which is what stalled the 2026-09-10
        V fit -- so this is the regression test for the rule.
        """
        sp, Z = members
        rng = np.random.default_rng(7)
        y = Z @ rng.normal(size=Z.shape[1]) + 0.02 * rng.normal(size=Z.shape[0])
        sp = dict(sp)
        sp["d"] = SpaceMatrix(name="d", labels=sp["a"].labels,
                              X=(10.0 + y)[:, None], features=["d_000"])
        fit = fit_block(sp, ["a", "b", "c", "d"], block="V", **_fit_kwargs())
        assert fit.map.whiteners["d"].rank == 1
        assert fit.manifest["per_member"]["d"]["metric"] == "euclidean"
        assert fit.manifest["per_member"]["a"]["metric"] == "cosine"
        assert fit.manifest["per_member"]["d"]["passed_all_folds"]
        assert fit.manifest["subsumes_all_members"]


class TestPRBasisAndReporting:
    """The bound is summed on the same basis as the whitening (DECIDED
    2026-09-12), and the numbers that carry the compression claim are
    reported alongside it."""

    def test_bound_matches_the_whitener_participation_ratios(self, members, tmp_path):
        sp, _ = members
        fit = fit_block(sp, list(sp), block="V", **_fit_kwargs())
        assert fit.manifest["pr_basis"] == "correlation"
        pr_sum = sum(fit.map.whiteners[m].participation_ratio for m in fit.members)
        assert fit.manifest["pr_sum_bound"] == pytest.approx(pr_sum)
        # and the persisted member_pr must agree, or a reader can derive two bounds
        _, manifest, _ = save_fit(fit, tmp_path, stem="V_v0.1")
        import json

        meta = json.loads(manifest.read_text())
        assert sum(meta["member_pr"].values()) == pytest.approx(meta["pr_sum_bound"])
        assert meta["space_schema_version"] == "1.27"

    def test_compression_numbers_are_reported(self, members):
        sp, _ = members
        fit = fit_block(sp, list(sp), block="V", **_fit_kwargs())
        man = fit.manifest
        assert man["n_raw_columns"] == 64 + 12 + 6
        assert man["concat_rank"] >= man["k"]
        # the block's own effective dimensionality sits at or below its rank
        assert 0 < man["block_pr"] <= man["concat_rank"]

    def test_eval_rows_recorded_per_member(self, members):
        sp, _ = members
        fit = fit_block(sp, list(sp), block="V", **_fit_kwargs())
        for m in fit.members:
            rows = fit.manifest["per_member"][m]["eval_rows"]
            assert rows and all(r > 0 for r in rows)


class TestContractBNulls:
    """Contract B 1.1 (DECIDED 2026-09-22): the fit acts on declared `nulls`.

    `undefinable` -> the row is dropped from fit and criterion; a NaN with no
    declaration refuses the fit; the corpus-contrast detector only warns about
    `missing` columns that look gated. Since 2026-09-24 (schema 1.4)
    `undefined` and `missing` cells are MASKED: the member is absent from the
    row, and no value is ever filled (see TestMasking).
    """

    N_ON, N_OFF = 250, 350  # gate-on rows, gate-off rows (off majority)

    @pytest.fixture
    def gated(self):
        rng = np.random.default_rng(7)
        Z = rng.normal(size=(self.N_ON + self.N_OFF, LATENT))
        sp = {
            "a": _member("a", rng, Z, 64),
            "b": _member("b", rng, Z, 12),
        }
        corpora = ["on"] * self.N_ON + ["off"] * self.N_OFF
        X = sp["b"].X.copy()
        # b_000 is gated: null on every gate-off row and 4 % of gate-on rows
        X[self.N_ON:, 0] = np.nan
        X[: self.N_ON : 25, 0] = np.nan
        # b_001 has sparse incidental gaps everywhere
        X[::20, 1] = np.nan
        sp["b"] = SpaceMatrix(name="b", labels=sp["b"].labels, X=X, features=sp["b"].features)
        nulls = {"a": {}, "b": {"b_000": _undefined(), "b_001": _missing()}}
        return sp, corpora, nulls

    def test_undeclared_nan_refuses_the_fit(self, gated):
        sp, _, nulls = gated
        with pytest.raises(SpaceError, match=r"b: b_000, b_001 \(2\).*1\.0 input\): \['b'\]"):
            fit_block(sp, ["a", "b"], block="T", **_fit_kwargs())  # no maps at all
        with pytest.raises(SpaceError, match=r"b: b_001 \(1\)"):
            fit_block(sp, ["a", "b"], block="T", nulls={"b": {"b_000": _undefined()}},
                      **_fit_kwargs())

    def test_detection_needs_corpus_contrast(self, gated):
        sp, corpora, _ = gated
        assert detect_structural_columns(sp["b"], corpora) == ["b_000"]
        assert detect_structural_columns(sp["a"], corpora) == []
        assert detect_structural_columns(sp["b"], ["one"] * sp["b"].n) == []

    def test_fill_sits_below_the_defined_range(self, gated):
        sp, _, _ = gated
        fills = structural_fill_values(sp["b"], ["b_000"])
        col = sp["b"].X[:, 0]
        assert fills["b_000"] == pytest.approx(np.nanmean(col) - 3 * np.nanstd(col))
        assert fills["b_000"] < np.nanpercentile(col, 1)
        filled = apply_structural_fill(sp["b"], fills)
        assert not np.isnan(filled.X[:, 0]).any()
        assert np.isnan(filled.X[:, 1]).any()  # sparse gaps untouched

    def test_undefined_and_missing_are_masked_not_filled(self, gated):
        sp, _, nulls = gated
        fit = fit_block(sp, ["a", "b"], block="T", nulls=nulls, **_fit_kwargs())
        pm = fit.manifest["per_member"]["b"]
        assert pm["masked_columns"] == ["b_000", "b_001"] and pm["dropped_columns"] == []
        assert pm["dim"] == 12 and pm["nulls_declared"]
        complete = ~np.isnan(sp["b"].X).any(axis=1)
        assert pm["rows_present"] == int(complete.sum())
        assert fit.manifest["null_policy"]["n_member_rows_absent"] == {
            "a": 0, "b": int((~complete).sum())}
        assert fit.manifest["null_policy"]["block_cov"] == "pairwise"
        assert fit.map.whiteners["b"].structural_fill == {}
        assert "fill_z" not in fit.manifest["null_policy"]
        # b is scored on its present rows only, in every fold
        n_b = sum(r["n_rows"] + r["n_absent"] + r["n_unplaced"] for r in fit.curve
                  if r["member"] == "b" and r["k"] == fit.k)
        assert n_b == self.N_ON + self.N_OFF
        assert all(r["n_absent"] == 0 for r in fit.curve if r["member"] == "a")
        assert fit.manifest["subsumes_all_members"]
        # the same gated column declared `missing` is dropped (pooled null 0.60 > 0.5)
        as_missing = {"a": {}, "b": {"b_000": _missing(), "b_001": _missing()}}
        fit2 = fit_block(sp, ["a", "b"], block="T", nulls=as_missing, **_fit_kwargs())
        assert "b_000" in fit2.manifest["per_member"]["b"]["dropped_columns"]

    def test_gated_missing_declaration_warns_but_does_not_change_the_fit(self, gated):
        sp, corpora, _ = gated
        as_missing = {"a": {}, "b": {"b_000": _missing(), "b_001": _missing()}}
        with pytest.warns(UserWarning, match="declared `missing` but their nulls look gated"):
            fit = fit_block(sp, ["a", "b"], block="T", corpora=corpora, nulls=as_missing,
                            **_fit_kwargs())
        pm = fit.manifest["per_member"]["b"]
        assert pm["suspected_gated_missing"] == ["b_000"]
        assert "b_000" in pm["dropped_columns"]  # warning only
        assert fit.manifest["null_policy"]["gated_missing_detector"]["effect"] == "warning only"

    def test_a_row_with_an_undefined_cell_has_no_member_coordinates(self, gated):
        sp, _, nulls = gated
        fit = fit_block(sp, ["a", "b"], block="T", nulls=nulls, **_fit_kwargs())
        w = fit.map.whiteners["b"]
        base = np.nanmean(np.asarray(sp["b"].X, dtype=float), axis=0)[None, :]
        undefined = base.copy()
        undefined[0, 0] = np.nan  # gate off: no value
        assert np.isnan(w.transform(undefined)).all()  # absent, not the mean
        assert np.isfinite(w.transform(base)).all()

    def test_roundtrip_project_and_check_on_a_null_bearing_table(self, gated, tmp_path):
        sp, _, nulls = gated
        fit = fit_block(sp, ["a", "b"], block="T", nulls=nulls, **_fit_kwargs())
        _, manifest, _ = save_fit(fit, tmp_path)
        loaded = load_fit(manifest)
        assert loaded.map.whiteners["b"].structural_fill == {}
        assert loaded.map.block_cov == "pairwise"
        S_fit, lab_fit = fit.project(sp)
        S_loaded, lab_loaded = loaded.project(sp)
        assert np.isfinite(S_loaded).all() and lab_loaded == lab_fit
        np.testing.assert_allclose(S_loaded, S_fit, atol=1e-10)
        rows = {r["member"]: r for r in check_fit(loaded, sp, n_perm=150, eval_n=None, k_nn=10)}
        assert all(r["passed"] for r in rows.values())
        complete = ~np.isnan(sp["b"].X).any(axis=1)
        assert rows["a"]["n_rows"] == self.N_ON + self.N_OFF
        assert rows["b"]["n_rows"] == int(complete.sum())
        assert rows["b"]["n_absent"] == int((~complete).sum())

    def test_undefinable_rows_are_dropped_from_fit_projection_and_check(self, members, tmp_path):
        sp, _ = members
        X = sp["c"].X.copy()
        trailing = np.arange(59, N, 60)  # one "trailing window" per 60-row clip
        X[trailing, :] = np.nan
        sp = dict(sp)
        sp["c"] = SpaceMatrix(name="c", labels=sp["c"].labels, X=X, features=sp["c"].features)
        pos = {"means": "undefinable", "when": "trailing window"}
        nulls = {"a": {}, "b": {}, "c": {f: pos for f in sp["c"].features}}
        fit = fit_block(sp, list(sp), block="T", nulls=nulls, **_fit_kwargs())
        assert fit.manifest["n_rows"] == N - trailing.size
        assert fit.manifest["per_member"]["c"]["undefinable_rows_dropped"] == trailing.size
        assert fit.manifest["per_member"]["a"]["undefinable_rows_dropped"] == 0
        assert fit.manifest["null_policy"]["n_undefinable_rows_dropped"] == trailing.size
        assert fit.manifest["subsumes_all_members"]
        _, manifest, _ = save_fit(fit, tmp_path)
        loaded = load_fit(manifest)
        assert loaded.map.whiteners["c"].undefinable == sorted(sp["c"].features)
        S, labels = loaded.project(sp)
        assert S.shape[0] == N - trailing.size and np.isfinite(S).all()
        assert not ({sp["c"].labels[i] for i in trailing} & set(labels))
        rows = check_fit(loaded, sp, n_perm=150, eval_n=None, k_nn=10)
        assert all(r["n_rows"] == N - trailing.size for r in rows)

    def test_declared_never_null_is_recorded(self, members):
        sp, _ = members
        nulls = {"a": {"a_000": _undefined()}, "b": {}, "c": {}}
        fit = fit_block(sp, list(sp), block="V", nulls=nulls, **_fit_kwargs())
        assert fit.manifest["per_member"]["a"]["declared_never_null"] == ["a_000"]
        assert fit.manifest["per_member"]["b"]["nulls_declared"]

    def test_null_free_table_needs_no_declarations(self, members, tmp_path):
        sp, _ = members
        fit = fit_block(sp, list(sp), block="V", **_fit_kwargs())
        assert all(fit.manifest["per_member"][m]["masked_columns"] == []
                   for m in fit.members)
        assert fit.manifest["null_policy"]["block_cov"] == "complete"
        assert not fit.manifest["per_member"]["a"]["nulls_declared"]
        _, manifest, _ = save_fit(fit, tmp_path)
        assert load_fit(manifest).map.whiteners["a"].structural_fill == {}


class TestContiguousEvalBlocks:
    """With ``block_size`` set, the overlap subsample is whole grid blocks.

    Before 0.18.2 the subsample was drawn row-wise and then cut into blocks,
    so a "block" held rows from unrelated clips and the block null was a row
    null in disguise (MEASURED on the A v0.1 fit: overlap p at the permutation
    floor in all 680 criterion rows).
    """

    @staticmethod
    def _smooth(rng, n, dim, width):
        kernel = np.ones(width) / width
        noise = rng.normal(size=(n + width - 1, dim))
        return np.stack([np.convolve(noise[:, j], kernel, mode="valid") for j in range(dim)], axis=1)

    def test_draws_whole_blocks_on_the_grid(self):
        sub, how = eval_subsample(1000, 250, 20, np.random.default_rng(0))
        assert how == "blocks"
        blocks = sub.reshape(-1, 20)
        assert blocks.shape[0] == 250 // 20
        assert (blocks[:, 0] % 20 == 0).all()
        np.testing.assert_array_equal(blocks - blocks[:, :1], np.tile(np.arange(20), (len(blocks), 1)))
        assert len(np.unique(blocks[:, 0])) == len(blocks)

    def test_trailing_partial_block_is_never_drawn(self):
        sub, _ = eval_subsample(1010, 1000, 20, np.random.default_rng(0))
        assert sub.size == 1000 and sub.max() < 1000

    def test_row_path_is_unchanged(self):
        sub, how = eval_subsample(1000, 250, None, np.random.default_rng(7))
        expected = np.sort(np.random.default_rng(7).choice(1000, size=250, replace=False))
        assert how == "rows"
        np.testing.assert_array_equal(sub, expected)
        assert eval_subsample(100, 250, 20, np.random.default_rng(0))[1] == "all"

    def test_too_few_blocks_is_refused_before_fitting(self, members, tmp_path):
        sp, _ = members
        kw = {**_fit_kwargs(), "eval_n": 100, "block_size": 20}
        with pytest.raises(SpaceError, match="only 5 blocks"):
            fit_block(sp, list(sp), **kw)
        fit = fit_block(sp, list(sp), **_fit_kwargs())
        with pytest.raises(SpaceError, match="only 5 blocks"):
            check_fit(fit, sp, n_perm=150, eval_n=100, block_size=20)

    def test_independent_smooth_spaces_fail_the_block_null(self):
        rng = np.random.default_rng(1)
        X, Y = self._smooth(rng, 6000, 8, 20), self._smooth(rng, 6000, 8, 20)
        mc = check_member(X, Y, member="y", k=8, fold=0, k_nn=10, n_perm=200,
                          eval_n=1200, block_size=40, random_state=0)
        assert mc.eval_sampling == "blocks"
        assert not mc.overlap_p < 0.01
        # the same contiguous rows against a ROW null: temporal adjacency alone "passes"
        sub, _ = eval_subsample(6000, 1200, 40, np.random.default_rng(0))
        row = neighbor_overlap_null(X[sub], Y[sub], k=10, n_perm=200, block_size=None)
        assert row.p_value < 0.01

    def test_shared_signal_still_passes_the_block_null(self):
        rng = np.random.default_rng(2)
        # a latent that revisits similar states in unrelated blocks
        Z = np.repeat(rng.normal(size=(6000 // 5, 3)), 5, axis=0)
        X = Z @ rng.normal(size=(3, 8)) + 0.05 * rng.normal(size=(6000, 8))
        Y = Z @ rng.normal(size=(3, 6)) + 0.05 * rng.normal(size=(6000, 6))
        mc = check_member(X, Y, member="y", k=8, fold=0, k_nn=10, n_perm=200,
                          eval_n=1200, block_size=40, random_state=0)
        assert mc.eval_sampling == "blocks"
        assert mc.overlap_p < 0.01

    def test_null_spread_is_carried_through(self, members):
        rng = np.random.default_rng(2)
        Z = np.repeat(rng.normal(size=(6000 // 5, 3)), 5, axis=0)
        X = Z @ rng.normal(size=(3, 8)) + 0.05 * rng.normal(size=(6000, 8))
        Y = Z @ rng.normal(size=(3, 6)) + 0.05 * rng.normal(size=(6000, 6))
        mc = check_member(X, Y, member="y", k=8, fold=0, k_nn=10, n_perm=200,
                          eval_n=1200, block_size=40, random_state=0)
        # the same subsample and seed through the null directly
        sub, _ = eval_subsample(6000, 1200, 40, np.random.default_rng(0))
        direct = neighbor_overlap_null(X[sub], Y[sub], k=10, n_perm=200, block_size=40, random_state=0)
        assert mc.null_sd == pytest.approx(direct.null_sd)
        assert mc.null_q99 == pytest.approx(np.quantile(direct.null, 0.99))
        assert mc.null_mean <= mc.null_q99 <= max(direct.null)
        sp, _ = members
        fit = fit_block(sp, list(sp), **_fit_kwargs())
        assert all(np.isfinite(r["null_sd"]) and np.isfinite(r["null_q99"]) for r in fit.curve)

    def test_sampling_is_recorded_in_manifest_and_curve(self, members):
        sp, _ = members
        fit = fit_block(sp, list(sp), **{**_fit_kwargs(), "eval_n": 150, "block_size": 10})
        assert fit.manifest["criterion"]["eval_sampling"] == "blocks"
        assert {r["eval_sampling"] for r in fit.curve} == {"blocks"}
        assert fit_block(sp, list(sp), **_fit_kwargs()).manifest["criterion"]["eval_sampling"] == "all"


class TestMasking:
    """No consumer-created values (DECIDED 2026-09-24, schema 1.4).

    A member with a null in a row is absent from that row. The block PCA uses
    the pairwise-complete covariance, a row is placed by least squares over
    the members it has, and a row those members cannot place at k is left out
    rather than given a minimum-norm (block-mean) answer.
    """

    def test_pairwise_pca_equals_the_svd_on_complete_data(self, members):
        from psytwill.space import _pairwise_block_pca

        rng = np.random.default_rng(3)
        W = rng.normal(size=(400, 6)) @ rng.normal(size=(6, 6))
        mean, comps, eig, n_neg = _pairwise_block_pca(W)
        _, s, vt = np.linalg.svd(W - W.mean(axis=0), full_matrices=False)
        np.testing.assert_allclose(mean, W.mean(axis=0), atol=1e-12)
        np.testing.assert_allclose(eig, s ** 2 / (W.shape[0] - 1), rtol=1e-8)
        np.testing.assert_allclose(np.abs((comps * vt).sum(axis=1)), 1.0, atol=1e-8)
        assert n_neg == 0

    def test_never_co_present_columns_refuse(self):
        from psytwill.space import _pairwise_block_pca

        W = np.ones((10, 2))
        W[:5, 0] = np.nan
        W[5:, 1] = np.nan
        with pytest.raises(SpaceError, match="unidentifiable without filling"):
            _pairwise_block_pca(W)

    @pytest.fixture
    def gated_member(self, members):
        sp, Z = members
        sp = dict(sp)
        X = sp["b"].X.copy()
        off = np.zeros(N, dtype=bool)
        off[::3] = True  # b wholly undefined on a third of the rows (a gate)
        X[off] = np.nan
        sp["b"] = SpaceMatrix(name="b", labels=sp["b"].labels, X=X, features=sp["b"].features)
        nulls = {"a": {}, "b": {f: _undefined() for f in sp["b"].features}, "c": {}}
        return sp, nulls, off

    def test_absent_rows_are_placed_from_the_present_members_only(self, gated_member):
        sp, nulls, off = gated_member
        fit = fit_block(sp, list(sp), block="T", nulls=nulls, **_fit_kwargs())
        assert fit.manifest["subsumes_all_members"]
        bm = fit.map
        W = bm.concat(sp)
        assert np.isnan(W[off]).any() and not np.isnan(W[~off]).any()
        S = bm.scores_from_concat(W, fit.k)
        # an absent row: least squares over the a and c blocks, by hand
        r = int(np.flatnonzero(off)[0])
        pat = ~np.isnan(W[r])
        V = bm.block_components[: fit.k].T[pat]
        manual = np.linalg.lstsq(V, (W[r] - bm.block_mean)[pat], rcond=None)[0]
        np.testing.assert_allclose(S[r], manual, atol=1e-10)
        # a complete row: the plain projection
        c = int(np.flatnonzero(~off)[0])
        np.testing.assert_allclose(S[c], (W[c] - bm.block_mean) @ bm.block_components[: fit.k].T,
                                   atol=1e-10)

    def test_rows_the_present_members_cannot_place_are_left_out(self, members):
        sp, _ = members
        sp = {"b": sp["b"], "c": sp["c"]}
        Xb = sp["b"].X.copy()
        only_c = np.arange(0, N, 4)
        Xb[only_c] = np.nan  # c alone on these rows
        sp["b"] = SpaceMatrix(name="b", labels=sp["b"].labels, X=Xb, features=sp["b"].features)
        nulls = {"b": {f: _undefined() for f in sp["b"].features}, "c": {}}
        fit = fit_block(sp, ["b", "c"], block="T", nulls=nulls, **_fit_kwargs())
        rank_c = fit.map.whiteners["c"].rank
        # the full map (k_max = rank b + rank c) exceeds what c alone can place
        full = fit_block_map(sp, ["b", "c"], np.arange(N))
        assert full.k_max > rank_c
        S = full.scores(sp, k=rank_c + 1)
        assert np.isnan(S[only_c]).all()  # unplaced, not zero
        assert np.isfinite(np.delete(S, only_c, axis=0)).all()
        assert np.isfinite(full.scores(sp, k=rank_c)).all()  # c places rank_c directions
        # every curve row accounts for all test rows of the member it scores
        for r in fit.curve:
            if r["member"] == "c":
                assert r["n_absent"] == 0
        S_proj, labels = fit.project(sp)
        assert np.isfinite(S_proj).all() and len(labels) == S_proj.shape[0]

    def test_a_smaller_projection_k_places_rows_the_fit_k_cannot(self, members):
        sp, _ = members
        sp = {"b": sp["b"], "c": sp["c"]}
        Xb = sp["b"].X.copy()
        only_c = np.arange(0, N, 4)
        Xb[only_c] = np.nan  # c alone on these rows
        sp["b"] = SpaceMatrix(name="b", labels=sp["b"].labels, X=Xb, features=sp["b"].features)
        nulls = {"b": {f: _undefined() for f in sp["b"].features}, "c": {}}
        rank_c = fit_block_map(sp, ["b", "c"], np.arange(N)).whiteners["c"].rank
        fit = fit_block(sp, ["b", "c"], block="T", nulls=nulls, fixed_k=rank_c + 1, score=False, **_fit_kwargs())
        S_fit, lab_fit = fit.project(sp)
        assert len(lab_fit) == N - len(only_c)  # c alone cannot place rank_c + 1 directions
        S, labels = fit.project(sp, k=rank_c)
        assert S.shape == (N, rank_c) and np.isfinite(S).all() and labels == sp["c"].labels
        # where b is present, the first rank_c columns of the fit-k projection, unchanged
        both = [labels.index(lab) for lab in lab_fit]
        np.testing.assert_allclose(S[both], S_fit[:, :rank_c], atol=1e-10)
        for bad in (0, fit.k + 1):
            with pytest.raises(SpaceError, match="can only drop components"):
                fit.project(sp, k=bad)

    def test_nothing_is_filled_anywhere(self, gated_member, tmp_path):
        sp, nulls, off = gated_member
        fit = fit_block(sp, list(sp), block="T", nulls=nulls, **_fit_kwargs())
        assert all(w.structural_fill == {} for w in fit.map.whiteners.values())
        # b's whitener saw only b's complete rows
        np.testing.assert_allclose(fit.map.whiteners["b"].mean, sp["b"].X[~off].mean(axis=0),
                                   atol=1e-12)
        _, manifest, _ = save_fit(fit, tmp_path)
        import json

        meta = json.loads(manifest.read_text())
        assert "member_structural_fill" not in meta and meta["block_cov"] == "pairwise"
        assert meta["space_schema_version"] == "1.27"



def test_member_splits_resolve():
    from psytwill.space import MEMBER_SPLITS, member_source, split_members

    assert split_members(["clip", "faces", "llstat"]) == ["clip", "faces_extent", "faces_layout", "llstat"]
    assert member_source("faces_layout") == ("faces", ("faces_center_dist", "faces_mutual_dist"))
    assert member_source("faces") == ("faces", None)  # a whole-model member still loads whole
    cols = [c for parts in MEMBER_SPLITS["faces"].values() for c in parts]
    assert len(cols) == len(set(cols)) == 5


class TestDeferredMembers:
    """A deferred member is scored but does not choose k (DECIDED 2026-09-24)."""

    def _with_independent(self, members):
        sp, _ = members
        rng = np.random.default_rng(1)
        sp = dict(sp)
        sp["d"] = _member("d", rng, rng.normal(size=(N, LATENT)), 10)
        return sp

    def test_deferred_failure_does_not_walk_k_up(self, members):
        sp = self._with_independent(members)
        full = fit_block(sp, ["a", "b", "d"], block="T", r2_min=0.9, **_fit_kwargs())
        dfr = fit_block(sp, ["a", "b", "d"], block="T", r2_min=0.9, defer=["d"], **_fit_kwargs())
        base = fit_block(sp, ["a", "b"], block="T", r2_min=0.9, **_fit_kwargs())
        assert dfr.k == base.k < full.k
        m = dfr.manifest
        assert m["deferred_members"] == ["d"]
        assert m["subsumes_non_deferred"] is True
        # deferring changes who chooses k, never what the block claims to cover
        assert m["subsumes_all_members"] is False
        assert m["per_member"]["d"]["passed_all_folds"] is False
        assert len(m["per_member"]["d"]["r2_per_fold"]) == 3

    def test_deferred_member_that_passes_keeps_the_full_claim(self, members):
        sp, _ = members
        fit = fit_block(sp, ["a", "b", "c"], block="T", defer=["c"], **_fit_kwargs())
        assert fit.manifest["subsumes_all_members"] is True

    def test_no_deferral_is_unchanged(self, members):
        sp, _ = members
        a = fit_block(sp, ["a", "b", "c"], block="T", **_fit_kwargs())
        assert a.manifest["deferred_members"] == []
        assert a.manifest["subsumes_all_members"] == a.manifest["subsumes_non_deferred"]

    def test_unknown_or_all_deferred_is_refused(self, members):
        sp, _ = members
        with pytest.raises(SpaceError, match="not block members"):
            fit_block(sp, ["a", "b"], block="T", defer=["z"], **_fit_kwargs())
        with pytest.raises(SpaceError, match="every member is deferred"):
            fit_block(sp, ["a"], block="T", defer=["a"], **_fit_kwargs())


class TestPerCorpus:
    """The criterion scored within each corpus (DECIDED 2026-09-26): a pooled
    fold counts the offset between corpora as explained variance."""

    @staticmethod
    def _two_registers():
        # a and b read the shared latent plus a corpus offset; d is the offset
        # plus variance of its own inside each corpus, which no other member
        # carries. Pooled, d looks explained (the offset dominates it);
        # within either corpus it is not.
        rng = np.random.default_rng(1)
        corpora = np.array(["x"] * (N // 2) + ["y"] * (N // 2))
        off = np.where(corpora == "x", 3.0, -3.0)[:, None]
        Z = np.hstack([rng.normal(size=(N, LATENT)), off])
        sp = {"a": _member("a", rng, Z, 24), "b": _member("b", rng, Z, 12)}
        d = off @ rng.normal(size=(1, 6)) + rng.normal(size=(N, 6))
        sp["d"] = SpaceMatrix(name="d", labels=sp["a"].labels, X=d,
                              features=[f"d_{j:03d}" for j in range(6)])
        return sp, corpora.tolist()

    def test_pooled_passes_what_per_corpus_fails(self):
        sp, corpora = self._two_registers()
        pooled = fit_block(sp, ["a", "b", "d"], block="T", corpora=corpora, **_fit_kwargs())
        per = fit_block(sp, ["a", "b", "d"], block="T", corpora=corpora, per_corpus=True,
                        **_fit_kwargs())
        assert pooled.manifest["subsumes_all_members"] is True
        assert pooled.manifest["criterion"]["scope"] == "pooled"
        assert per.manifest["subsumes_all_members"] is False
        assert per.manifest["criterion"]["scope"] == "per_corpus"
        assert per.manifest["criterion"]["corpus_rows"] == {"x": N // 2, "y": N // 2}
        d = per.manifest["per_member"]["d"]
        assert d["passed_all_folds"] is False
        assert not d["per_corpus"]["x"]["passed"]
        # the pooled row is still reported, and still passes, at the same k
        assert min(d["r2_per_fold"]) >= 0.5

    def test_curve_rows_carry_their_scope(self):
        sp, corpora = self._two_registers()
        per = fit_block(sp, ["a", "b"], block="T", corpora=corpora, per_corpus=True,
                        **_fit_kwargs())
        scopes = {r["corpus"] for r in per.curve}
        assert scopes == {"all", "x", "y"}
        pooled = fit_block(sp, ["a", "b"], block="T", **_fit_kwargs())
        assert {r["corpus"] for r in pooled.curve} == {"all"}
        assert "per_corpus" not in pooled.manifest["per_member"]["a"]

    def test_needs_corpora(self, members):
        sp, _ = members
        with pytest.raises(SpaceError, match="corpus label per row"):
            fit_block(sp, ["a", "b"], block="T", per_corpus=True, **_fit_kwargs())

    def test_thin_corpus_is_refused(self, members):
        sp, _ = members
        corpora = ["x"] * (N - 2) + ["y"] * 2
        with pytest.raises(SpaceError, match=r"cannot score y \(2 rows"):
            fit_block(sp, ["a", "b"], block="T", corpora=corpora, per_corpus=True,
                      **_fit_kwargs())

    def test_each_corpus_is_scored_once_out_of_fold(self):
        sp, corpora = self._two_registers()
        per = fit_block(sp, ["a", "b"], block="T", corpora=corpora, per_corpus=True,
                        **_fit_kwargs())
        rows = [r for r in per.curve if r["corpus"] != "all"]
        assert {r["fold"] for r in rows} == {OOF_FOLD}
        for k in {r["k"] for r in rows}:
            for m in ("a", "b"):
                mine = [r for r in rows if r["k"] == k and r["member"] == m]
                assert sorted(r["corpus"] for r in mine) == ["x", "y"]
                assert all(r["n_rows"] == N // 2 for r in mine)
        crit = per.manifest["criterion"]
        assert crit["corpus_scoring"] == "out_of_fold_procrustes"
        assert len(crit["fold_frame_r2"]) == 3 and min(crit["fold_frame_r2"]) > 0.99
        pc = per.manifest["per_member"]["a"]["per_corpus"]["x"]
        assert set(pc) == {"n_rows", "r2", "overlap", "overlap_p", "passed", "unscoreable", "spread"}
        assert pc["unscoreable"] == ""

    @staticmethod
    def _thin_share():
        # corpus t is 64 rows in recordings of 20, 20, 20, 2 and 2 rows, so
        # one test fold holds a sliver of it split unevenly over three
        # recordings -- the shape of L_v0.4's narratives fold 2 (2026-09-28)
        rng = np.random.default_rng(0)
        Z = rng.normal(size=(N, LATENT))
        sp = {m: _member(m, rng, Z, d, noise=0.5) for m, d in (("a", 64), ("b", 12), ("c", 6))}
        sizes = [20, 20, 20, 2, 2]
        n_t = sum(sizes)
        groups = [f"x{i // 20}" for i in range(N - n_t)]
        for gi, s in enumerate(sizes):
            groups += [f"t{gi}"] * s
        return sp, ["x"] * (N - n_t) + ["t"] * n_t, groups

    def test_a_thin_fold_share_no_longer_fails_a_member_the_block_carries(self):
        sp, corpora, groups = self._thin_share()
        kw = _fit_kwargs()
        # t's 64 rows are below the 10*k scoring floor at this k; the floor is
        # lowered so the test isolates what out-of-fold scoring changed
        fit = fit_block(sp, ["a", "b", "c"], block="T", corpora=corpora, groups=groups,
                        per_corpus=True, min_rows_per_k=1, **kw)
        t = {m: fit.manifest["per_member"][m]["per_corpus"]["t"] for m in "abc"}
        assert all(v["passed"] and v["n_rows"] == 64 and v["r2"] > 0.85 for v in t.values())
        # the artifact the out-of-fold scoring replaces: t's share of a test
        # fold that holds it as a sliver over uneven recordings (20 + 2 + 2
        # rows), scored alone, fails members that pass on the whole corpus.
        # The split is built by hand: which fold GroupKFold gives each
        # recording differs between scikit-learn versions (1.7 vs 1.9).
        g, corp = np.asarray(groups), np.asarray(corpora)
        held = np.isin(g, ["t2", "t3", "t4"]) | np.isin(g, [f"x{i}" for i in range(0, 26, 3)])
        tr, te = np.flatnonzero(~held), np.flatnonzero(held)
        S = fit_block_map(sp, ["a", "b", "c"], tr).scores(sp, te, k=fit.k)
        sel = corp[te] == "t"
        assert sel.sum() == 24
        ok = np.ones(int(sel.sum()), dtype=bool)
        r2 = [_check_present(S[sel], sp[m].X[te][sel], ok, ok, groups=g[te][sel], member=m,
                             k=fit.k, fold=0, n_perm=kw["n_perm"], eval_n=None,
                             k_nn=kw["k_nn"]).r2 for m in "abc"]
        assert min(r2) < 0.5

    def test_fold_frames_put_held_out_scores_in_the_reference_basis(self, members):
        sp, _ = members
        idx = np.arange(N)
        ref = fit_block_map(sp, ["a", "b", "c"], idx[: 2 * N // 3])
        fm = fit_block_map(sp, ["a", "b", "c"], idx[N // 3:])
        k = min(ref.k_max, fm.k_max)
        frame = _fold_frame(fm, ref, sp, idx[N // 3: 2 * N // 3], k)
        held = idx[: N // 3]  # the reference trained on these; fm and the rotation did not
        S, r2 = frame.apply(fm.scores(sp, held, k=4), 4)
        target = ref.scores(sp, held, k=4)
        assert r2 > 0.99
        assert np.linalg.norm(S - target) / np.linalg.norm(target) < 0.05


class TestUnscoreable:
    """A member too thin on a table is set aside, not scored and not fatal
    (DECIDED 2026-09-29, Ben). The case it answers: A_v0.3 on musopen, a
    speech-free corpus where speech_emotion is present in one clip; the
    grouped ridge refused the single group and `check_fit` raised, so no
    member of the corpus was read."""

    CLIP = 30  # rows per clip; N // CLIP = 20 clips

    @classmethod
    def _gated_in_one_clip(cls, sp, rows=None):
        """``c`` present only in the first clip of ``rows`` (default: all rows)."""
        rows = np.arange(N) if rows is None else rows
        X = sp["c"].X.copy()
        off = np.zeros(N, dtype=bool)
        off[rows[cls.CLIP:]] = True
        X[off] = np.nan
        out = dict(sp)
        out["c"] = SpaceMatrix(name="c", labels=sp["c"].labels, X=X, features=sp["c"].features)
        nulls = {"a": {}, "b": {}, "c": {f: _undefined() for f in sp["c"].features}}
        return out, nulls

    def test_reason_names_each_floor(self):
        assert unscoreable_reason(80, 5, 8, None) == ""
        assert unscoreable_reason(79, 5, 8, None) == "79 rows < 10*k = 80"
        assert unscoreable_reason(800, 4, 8, None) == "4 groups < 5"
        assert unscoreable_reason(800, None, 8, None) == ""  # ungrouped: no group floor
        assert unscoreable_reason(590, 20, 8, 60) == "9 blocks of 60 < 10"
        assert unscoreable_reason(600, 20, 8, 60) == ""
        assert unscoreable_reason(10, 1, 64, 60).count(";") == 2
        assert unscoreable_reason(79, 5, 8, None, min_rows_per_k=1) == ""
        assert unscoreable_reason(800, 5, 8, None, spread=0.02) == ""
        assert unscoreable_reason(800, 5, 8, None, spread=0.0003) == "spread 0.0003 < 0.01 of the fit's"
        assert unscoreable_reason(800, 5, 8, None, spread=float("nan")) == ""  # too few rows to measure

    @staticmethod
    def _flattened(sp, m, rows, factor=1e-3):
        """``m`` shrunk toward its mean on ``rows``: present, but almost flat there."""
        X = sp[m].X.copy()
        mu = X.mean(axis=0)
        X[rows] = mu + factor * (X[rows] - mu)
        out = dict(sp)
        out[m] = SpaceMatrix(name=m, labels=sp[m].labels, X=X, features=sp[m].features)
        return out

    def test_check_sets_aside_a_member_flat_on_the_table(self, members):
        # A's `speech` on musopen: present on every row, but the table holds
        # almost none of its variation, so R^2 has nothing to explain
        sp, _ = members
        fit = fit_block(sp, ["a", "b", "c"], block="T", **_fit_kwargs())
        table = self._flattened(sp, "c", np.arange(N))
        rows = {r["member"]: r for r in check_fit(fit, table, n_perm=150, eval_n=None, k_nn=10)}
        assert rows["c"]["passed"] is None and rows["c"]["n_rows"] == N
        assert rows["c"]["spread"] < MIN_SPREAD
        assert rows["c"]["unscoreable"].startswith("spread ")
        assert rows["a"]["passed"] is True and rows["b"]["passed"] is True
        # on the fit's own rows every member holds all of its variation
        full = check_fit(fit, sp, n_perm=150, eval_n=None, k_nn=10)
        assert all(r["spread"] == pytest.approx(1.0, abs=1e-6) for r in full)
        # the floor is adjustable
        off = {r["member"]: r for r in check_fit(fit, table, n_perm=150, eval_n=None, k_nn=10,
                                                  min_spread=0.0)}
        assert off["c"]["passed"] is not None

    def test_check_scores_every_other_member(self, members):
        sp, _ = members
        fit = fit_block(sp, ["a", "b", "c"], block="T", **_fit_kwargs())
        table, _ = self._gated_in_one_clip(sp)
        groups = [f"clip{i // self.CLIP:02d}" for i in range(N)]
        rows = {r["member"]: r for r in check_fit(fit, table, groups=groups, n_perm=150,
                                                   eval_n=None, k_nn=10)}
        assert rows["a"]["passed"] is True and rows["b"]["passed"] is True
        assert rows["a"]["unscoreable"] == "" and rows["a"]["n_groups"] == N // self.CLIP
        c = rows["c"]
        assert c["passed"] is None
        assert c["n_rows"] == self.CLIP and c["n_groups"] == 1
        assert "1 groups < 5" in c["unscoreable"]
        assert c["unscoreable"] == unscoreable_reason(self.CLIP, 1, fit.k, None)
        assert np.isnan(c["r2"]) and np.isnan(c["overlap_p"])

    def test_check_floor_is_adjustable(self, members):
        # ungrouped, 30 rows clears a floor of 1*k: c is scored again
        sp, _ = members
        fit = fit_block(sp, ["a", "b", "c"], block="T", **_fit_kwargs())
        table, _ = self._gated_in_one_clip(sp)
        rows = {r["member"]: r for r in check_fit(fit, table, n_perm=150, eval_n=None, k_nn=10,
                                                   min_rows_per_k=1)}
        assert rows["c"]["passed"] is not None and rows["c"]["unscoreable"] == ""

    def test_per_corpus_fit_sets_the_thin_member_aside_in_that_corpus_only(self, members):
        sp, _ = members
        corpora = np.array(["x"] * (N // 2) + ["y"] * (N // 2))
        table, nulls = self._gated_in_one_clip(sp, rows=np.flatnonzero(corpora == "y"))
        groups = [f"clip{i // self.CLIP:02d}" for i in range(N)]
        fit = fit_block(table, ["a", "b", "c"], block="T", nulls=nulls, corpora=corpora.tolist(),
                        groups=groups, per_corpus=True, **_fit_kwargs())
        pm = fit.manifest["per_member"]
        assert fit.manifest["subsumes_all_members"]
        c = pm["c"]["per_corpus"]
        assert c["y"]["passed"] is None and "1 groups < 5" in c["y"]["unscoreable"]
        assert c["x"]["passed"] is True and c["x"]["unscoreable"] == ""
        assert pm["c"]["passed_all_folds"] is True  # the verdict is over the scored corpora
        assert all(pm[m]["per_corpus"][cc]["passed"] for m in "ab" for cc in "xy")
        assert fit.manifest["criterion"]["scoreable"] == {
            "min_rows_per_k": MIN_ROWS_PER_K, "min_groups": 5, "min_blocks": 10,
            "min_spread": MIN_SPREAD}
        # the pooled folds are not guarded
        assert all(r["unscoreable"] == "" for r in fit.curve if r["corpus"] == "all")

    def test_per_corpus_fit_sets_a_flat_member_aside_in_that_corpus_only(self, members):
        sp, _ = members
        corpora = np.array(["x"] * (N // 2) + ["y"] * (N // 2))
        table = self._flattened(sp, "c", np.flatnonzero(corpora == "y"))
        fit = fit_block(table, ["a", "b", "c"], block="T", corpora=corpora.tolist(),
                        per_corpus=True, **_fit_kwargs())
        c = fit.manifest["per_member"]["c"]["per_corpus"]
        assert c["y"]["passed"] is None and c["y"]["unscoreable"].startswith("spread ")
        assert c["x"]["passed"] is True and c["x"]["spread"] > 0.5
        assert fit.manifest["criterion"]["scoreable"]["min_spread"] == MIN_SPREAD

    def test_a_member_no_corpus_can_score_does_not_pass_k(self, members):
        # every member below the floor in every corpus: there is no evidence
        # for any k, so the walk must not claim one
        sp, _ = members
        corpora = ["x"] * (N // 2) + ["y"] * (N // 2)
        fit = fit_block(sp, ["a", "b", "c"], block="T", corpora=corpora, per_corpus=True,
                        min_rows_per_k=10 * N, **_fit_kwargs())
        pm = fit.manifest["per_member"]
        assert all(pm[m]["passed_all_folds"] is None for m in "abc")
        assert fit.manifest["subsumes_non_deferred"] is False
        assert fit.manifest["subsumes_all_members"] is False


def _same_directions(A, B, atol=1e-6):
    """Rows of A and B span the same directions, row by row, up to sign."""
    return np.allclose(np.abs(np.sum(A * B, axis=1)), 1.0, atol=atol)


class TestCorpusWeights:
    """Row weights in the whiteners and the block covariance (DECIDED
    2026-09-28 for L's caption-heavy mix)."""

    def test_unit_weights_match_the_unweighted_whitener(self, members):
        sp, _ = members
        a = fit_whitener(sp["a"], sp["a"].X)
        b = fit_whitener(sp["a"], sp["a"].X, weights=np.ones(N))
        assert a.rank == b.rank
        assert np.allclose(a.mean, b.mean) and np.allclose(a.std, b.std)
        assert np.allclose(a.scales, b.scales)
        assert np.isclose(a.participation_ratio, b.participation_ratio)
        assert _same_directions(a.components, b.components)

    def test_integer_weights_equal_repeated_rows(self, members):
        sp, _ = members
        X = sp["b"].X
        w = np.where(np.arange(N) % 3 == 0, 2.0, 1.0)
        rep = np.repeat(X, w.astype(int), axis=0)
        a = fit_whitener(sp["b"], X, weights=w)
        b = fit_whitener(sp["b"], rep)
        assert np.allclose(a.mean, b.mean) and np.allclose(a.std, b.std)
        assert np.isclose(a.participation_ratio, b.participation_ratio)
        assert a.rank == b.rank
        assert _same_directions(a.components, b.components)

    def test_block_map_weights_equal_repeated_rows(self, members):
        sp, _ = members
        w = np.where(np.arange(N) % 3 == 0, 2.0, 1.0)
        idx = np.repeat(np.arange(N), w.astype(int))
        a = fit_block_map(sp, ["a", "b"], np.arange(N), weights=w)
        b = fit_block_map(sp, ["a", "b"], idx)
        assert np.allclose(a.block_mean, b.block_mean)
        top = min(4, a.k_max)
        assert _same_directions(a.block_components[:top], b.block_components[:top])

    def test_pairwise_unit_weights_match_unweighted(self):
        rng = np.random.default_rng(3)
        W = rng.normal(size=(200, 5)) @ rng.normal(size=(5, 5))
        W[:40, :2] = np.nan
        m0, v0, e0, n0 = _pairwise_block_pca(W)
        m1, v1, e1, n1 = _pairwise_block_pca(W, weights=np.ones(200))
        assert np.allclose(m0, m1) and np.allclose(e0, e1) and n0 == n1
        assert _same_directions(v0, v1)
        # w_both - sum(w^2)/w_both is n - 1 at w = 1; the weighted product runs on a new
        # array, so multithreaded BLAS can differ in the last bits: compare to rounding
        assert np.allclose(m0, m1, rtol=1e-12, atol=1e-14) and np.allclose(e0, e1, rtol=1e-12, atol=1e-14)

    def test_weighted_pairwise_entries_use_the_reliability_weighted_bessel_term(self):
        # each entry is sum(w x y) / (V1 - V2 / V1) over the rows where both of
        # its columns are present (V1 = sum w, V2 = sum w^2 there): a gated pair
        # on few low-weight rows is scaled like the fully present entries
        rng = np.random.default_rng(5)
        corpora = np.array(["x"] * 240 + ["y"] * 40 + ["z"] * 20)
        W = rng.normal(size=(300, 4)) @ rng.normal(size=(4, 4))
        W[:200, 2:] = np.nan  # columns 2 and 3 present on 40 x-rows and every y and z row
        w = corpus_row_weights(corpora, "tempered")
        w = w * (W.shape[0] / w.sum())
        mean, comps, eig, n_neg = _pairwise_block_pca(W, weights=w)
        P = ~np.isnan(W)
        W0 = np.where(P, W - mean, 0.0)
        want = np.empty((4, 4))
        for i in range(4):
            for j in range(4):
                both = P[:, i] & P[:, j]
                v1, v2 = w[both].sum(), (w[both] ** 2).sum()
                want[i, j] = (w[both] * W0[both, i] * W0[both, j]).sum() / (v1 - v2 / v1)
        assert n_neg == 0 and comps.shape[0] == 4
        np.testing.assert_allclose(comps.T @ np.diag(eig) @ comps, want, rtol=1e-10, atol=1e-12)

    def test_weighted_complete_block_uses_the_reliability_weighted_bessel_term(self, members):
        # a fully present weighted block divides by V1 - V2/V1 over all N rows,
        # the term the pairwise path uses, so its eigenvalue scale does not jump
        # when one cell of the concatenation becomes absent
        sp, _ = members
        rng = np.random.default_rng(11)
        w = rng.uniform(0.05, 3.0, size=N)
        bm = fit_block_map(sp, ["b", "c"], np.arange(N), weights=w)
        assert bm.block_cov == "complete"
        W = np.concatenate([bm.whiteners[m].transform(sp[m].X) for m in ("b", "c")], axis=1)
        wn = w * (N / w.sum())
        v1, v2 = wn.sum(), (wn ** 2).sum()
        W0 = W - (wn[:, None] * W).sum(axis=0) / v1
        want = ((W0 * wn[:, None]).T @ W0) / (v1 - v2 / v1)
        got = bm.block_components.T @ np.diag(bm.block_eigenvalues) @ bm.block_components
        np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-12)
        _, _, e_pw, _ = _pairwise_block_pca(W, weights=wn)
        np.testing.assert_allclose(bm.block_eigenvalues[: e_pw.size], e_pw, rtol=1e-9)

    def test_weighted_complete_block_with_effective_count_below_two_refuses(self, members):
        # one row carries nearly all the weight: (sum w)^2 / sum w^2 is ~1, so
        # V1 - V2/V1 is ~0 and the block covariance is unidentifiable
        sp, _ = members
        w = np.ones(N)
        w[0] = 1e7
        given = {m: fit_whitener(sp[m], sp[m].X) for m in ("b", "c")}  # reach the block's own guard
        with pytest.raises(SpaceError, match="block's rows have effective"):
            fit_block_map(sp, ["b", "c"], np.arange(N), weights=w, whiteners=given)

    def test_unweighted_complete_block_is_unchanged(self, members):
        # the unweighted complete path divides by N - 1, and unit weights give
        # V1 - V2/V1 = N - 1 exactly
        from psytwill.linalg import thin_svd
        sp, _ = members
        bm = fit_block_map(sp, ["b", "c"], np.arange(N))
        W = np.concatenate([bm.whiteners[m].transform(sp[m].X) for m in ("b", "c")], axis=1)
        mean = W.mean(axis=0)
        _, s, vt = thin_svd(W - mean)
        assert np.array_equal(bm.block_mean, mean)
        assert np.array_equal(bm.block_eigenvalues, (s ** 2) / (N - 1))
        assert np.array_equal(bm.block_components, vt)
        u = fit_block_map(sp, ["b", "c"], np.arange(N), weights=np.ones(N))
        # unit weights take the weighted branch: equal to rounding, not to the bit
        assert np.allclose(u.block_eigenvalues, bm.block_eigenvalues, rtol=1e-12, atol=1e-14)

    def test_weighted_whitener_uses_the_reliability_weighted_bessel_term(self, members):
        # a weighted whitener's eigenvalues divide by V1 - V2/V1 over its rows,
        # the block's estimator, so its whitened directions have unit variance
        # under that estimator; unweighted it divides by N - 1, bit for bit,
        # and unit weights give N - 1 exactly
        from psytwill.linalg import thin_svd
        sp, _ = members
        X = sp["b"].X
        rng = np.random.default_rng(13)
        w = rng.uniform(0.05, 3.0, size=N)
        wh = fit_whitener(sp["b"], X, weights=w)
        wn = w * (N / w.sum())
        v1, v2 = wn.sum(), (wn ** 2).sum()
        Y = wh.whiten(X)
        Y0 = Y - (wn @ Y) / v1
        np.testing.assert_allclose(((Y0 * wn[:, None]).T @ Y0) / (v1 - v2 / v1), np.eye(wh.rank),
                                   atol=1e-10)
        a = fit_whitener(sp["b"], X)
        Z = (X - np.nanmean(X, axis=0)) / np.nanstd(X, axis=0)
        _, s, vt = thin_svd(Z)
        assert np.array_equal(a.eigenvalues, ((s ** 2) / (N - 1))[: a.rank])
        assert np.array_equal(a.scales, 1.0 / np.sqrt(a.eigenvalues))
        assert np.array_equal(a.components, vt[: a.rank])
        u = fit_whitener(sp["b"], X, weights=np.ones(N))
        Zu = (X - u.mean) / u.std
        _, su_, _ = thin_svd(Zu)
        assert np.array_equal(u.eigenvalues, ((su_ ** 2) / (N - 1))[: u.rank])

    def test_weighted_whitener_with_effective_count_below_two_refuses(self, members):
        # one row carries nearly all the weight: V1^2 / V2 is ~1, so the
        # member's covariance is unidentifiable
        sp, _ = members
        w = np.ones(N)
        w[0] = 1e7
        with pytest.raises(SpaceError, match="'b': the training rows have effective"):
            fit_whitener(sp["b"], sp["b"].X, weights=w)

    def test_weighted_pair_with_effective_count_below_two_refuses(self):
        # two co-present rows, one of them nearly weightless: n_both is 2 but the
        # effective count (sum w)^2 / sum w^2 is ~1, so the entry is unidentifiable
        W = np.arange(40, dtype=float).reshape(20, 2) % 7
        W[2:, 1] = np.nan
        w = np.ones(20)
        w[1] = 1e-3
        with pytest.raises(SpaceError, match="effective"):
            _pairwise_block_pca(W, weights=w)
        _pairwise_block_pca(W)  # unweighted, the same two rows identify it

    def test_minority_corpus_directions_are_kept_under_equal_weights(self):
        # corpus x (540 rows) and y (60 rows) vary along different latent
        # directions of one member. Pooled, x dominates the covariance and the
        # PR rank keeps x's directions; weighted equally, y's are kept too.
        rng = np.random.default_rng(4)
        n_x, n_y = 540, 60
        L = rng.normal(size=(8, 32))
        Zx = np.hstack([rng.normal(size=(n_x, 4)), np.zeros((n_x, 4))])
        Zy = np.hstack([np.zeros((n_y, 4)), rng.normal(size=(n_y, 4))])
        X = np.vstack([Zx, Zy]) @ L + 0.05 * rng.normal(size=(n_x + n_y, 32))
        sp = SpaceMatrix(name="m", labels=[f"s{i:04d}" for i in range(n_x + n_y)], X=X,
                         features=[f"m_{j:03d}" for j in range(32)])
        corpora = np.array(["x"] * n_x + ["y"] * n_y)
        pooled = fit_whitener(sp, X)
        equal = fit_whitener(sp, X, weights=corpus_row_weights(corpora))
        assert equal.rank > pooled.rank

        def captured(w):
            Zc = (X[n_x:] - w.mean) / w.std
            Zc = Zc - Zc.mean(axis=0)
            return ((Zc @ w.components.T) ** 2).sum() / (Zc ** 2).sum()

        assert captured(equal) > captured(pooled) + 0.2

    def test_corpus_row_weights_give_each_corpus_equal_total(self):
        w = corpus_row_weights(["x"] * 30 + ["y"] * 10 + ["z"] * 5)
        c = np.array(["x"] * 30 + ["y"] * 10 + ["z"] * 5)
        totals = [w[c == k].sum() for k in "xyz"]
        assert np.allclose(totals, 1.0)

    def test_fit_records_the_weighting(self, members):
        sp, _ = members
        corpora = ["x"] * (N - 100) + ["y"] * 100
        fit = fit_block(sp, ["a", "b"], block="T", corpora=corpora, corpus_weights="equal",
                        **_fit_kwargs())
        assert fit.manifest["corpus_weights"] == {"scheme": "equal", "exponent": 0.0,
                                                  "corpus_rows": {"x": N - 100, "y": 100},
                                                  "corpus_shares": {"x": 0.5, "y": 0.5}}
        plain = fit_block(sp, ["a", "b"], block="T", **_fit_kwargs())
        assert plain.manifest["corpus_weights"] is None

    def test_tempered_weights_give_each_corpus_n_to_the_0_3(self):
        c = np.array(["x"] * 1000 + ["y"] * 10)
        w = corpus_row_weights(c, "tempered")
        tx, ty = w[c == "x"].sum(), w[c == "y"].sum()
        assert np.isclose(tx / ty, (1000 / 10) ** 0.3)
        assert np.allclose(w[c == "x"], 1000 ** -0.7) and np.allclose(w[c == "y"], 10 ** -0.7)
        shares = corpus_weight_shares(c, "tempered")
        assert np.isclose(shares["x"], 1000 ** 0.3 / (1000 ** 0.3 + 10 ** 0.3))
        assert np.isclose(sum(shares.values()), 1.0)
        assert corpus_weight_shares(c, "tempered", 0.5)["y"] == pytest.approx(10 ** 0.5 / (1000 ** 0.5 + 10 ** 0.5))

    def test_equal_weights_are_bit_identical_to_one_over_n(self):
        c = np.array(["x"] * 7 + ["y"] * 3)
        assert np.array_equal(corpus_row_weights(c), np.where(c == "x", 1.0 / 7, 1.0 / 3))

    def test_exponents_are_checked(self):
        with pytest.raises(SpaceError, match="strictly between 0"):
            corpus_row_weights(["x"], "tempered", 1.0)
        with pytest.raises(SpaceError, match="exponent needs 'tempered'"):
            corpus_row_weights(["x"], "equal", 0.3)
        assert resolve_weight_exponent("tempered") == TEMPERED_EXPONENT == 0.3

    def test_fit_records_a_tempered_weighting(self, members):
        sp, _ = members
        corpora = ["x"] * (N - 100) + ["y"] * 100
        fit = fit_block(sp, ["a", "b"], block="T", corpora=corpora, corpus_weights="tempered",
                        **_fit_kwargs())
        cw = fit.manifest["corpus_weights"]
        assert cw["scheme"] == "tempered" and cw["exponent"] == 0.3
        assert cw["corpus_shares"]["y"] == pytest.approx(100 ** 0.3 / ((N - 100) ** 0.3 + 100 ** 0.3), abs=1e-6)
        equal = fit_block(sp, ["a", "b"], block="T", corpora=corpora, corpus_weights="equal", **_fit_kwargs())
        assert not np.allclose(fit.map.whiteners["a"].mean, equal.map.whiteners["a"].mean)
        with pytest.raises(SpaceError, match="needs corpus_weights='tempered'"):
            fit_block(sp, ["a", "b"], block="T", corpora=corpora, corpus_weight_exponent=0.5, **_fit_kwargs())

    def test_fold_defaults_are_declared(self, members):
        sp, _ = members
        fd = fit_block(sp, ["a", "b"], block="T", **_fit_kwargs()).manifest["fold_defaults"]
        assert fd["rule"] == FOLD_DEFAULTS_RULE
        assert fd["n_splits"]["default"] == DEFAULT_N_SPLITS == 5
        assert fd["n_splits"]["value"] == 3 and fd["n_splits"]["kept"] is False  # _fit_kwargs' 3 folds
        assert fd["grouped"]["value"] is False

    def test_weighting_needs_corpora_and_a_known_scheme(self, members):
        sp, _ = members
        with pytest.raises(SpaceError, match="corpus_weights needs one corpus label"):
            fit_block(sp, ["a", "b"], block="T", corpus_weights="equal", **_fit_kwargs())
        with pytest.raises(SpaceError, match="unknown corpus weighting"):
            fit_block(sp, ["a", "b"], block="T", corpora=["x"] * N, corpus_weights="size",
                      **_fit_kwargs())

    def test_bad_weights_are_refused(self, members):
        sp, _ = members
        with pytest.raises(SpaceError, match="finite and positive"):
            fit_whitener(sp["a"], sp["a"].X, weights=np.zeros(N))
        with pytest.raises(SpaceError, match="one entry per row"):
            fit_whitener(sp["a"], sp["a"].X, weights=np.ones(N - 1))


class TestMemberScalingAndFixedK:
    """The structure-free baseline (B0): z-score members only, at a k given from outside."""

    def test_zscore_whitener_is_the_z_score(self, members):
        spaces, _ = members
        a = spaces["a"]
        w = fit_whitener(a, a.X, scaling="zscore")
        assert w.rank == a.dim
        Z = (a.X - a.X.mean(0)) / a.X.std(0)
        np.testing.assert_allclose(w.transform(a.X), Z, atol=1e-10)
        with pytest.raises(SpaceError, match="unknown member scaling"):
            fit_whitener(a, a.X, scaling="raw")

    def test_zscore_weighs_members_by_width(self):
        # two members on independent latents: a wide one (64 columns) and a narrow one (4)
        rng = np.random.default_rng(1)
        wide = _member("wide", rng, rng.normal(size=(N, 2)), 64)
        narrow = _member("narrow", rng, rng.normal(size=(N, 2)), 4)
        spaces = {"wide": wide, "narrow": narrow}
        share = {}
        for scaling in ("pr", "zscore"):
            bm = fit_block_map(spaces, ["wide", "narrow"], np.arange(N), member_scaling=scaling)
            top = bm.block_components[0]
            n_wide = bm.whiteners["wide"].rank
            share[scaling] = float((top[:n_wide] ** 2).sum())  # loading of the top component on "wide"
        assert share["zscore"] > 0.95  # the wide member owns the top direction
        assert share["pr"] < share["zscore"]

    def test_fixed_k_holds_without_criterion(self, members):
        spaces, _ = members
        fit = fit_block(spaces, ["a", "b", "c"], member_scaling="zscore", fixed_k=5, score=False,
                        **_fit_kwargs())
        assert fit.k == 5 and fit.map.k_max == 5
        m = fit.manifest
        assert m["member_scaling"] == "zscore" and m["fixed_k"] == 5 and m["criterion_scored"] is False
        assert m["subsumes_all_members"] is None and m["concat_rank"] is None
        assert all(pm["passed_all_folds"] is None for pm in m["per_member"].values())
        assert fit.curve == []
        with pytest.raises(SpaceError, match="nothing can choose k"):
            fit_block(spaces, ["a", "b", "c"], score=False, **_fit_kwargs())

    def test_fixed_k_with_criterion_is_a_diagnostic(self, members):
        spaces, _ = members
        low = fit_block(spaces, ["a", "b", "c"], fixed_k=1, **_fit_kwargs())
        assert low.k == 1 and low.manifest["subsumes_all_members"] is False  # k stays put though it fails
        ok = fit_block(spaces, ["a", "b", "c"], fixed_k=8, **_fit_kwargs())
        assert ok.k == 8 and ok.manifest["subsumes_all_members"] is True
        assert {r["k"] for r in ok.curve} == {8}


class TestPcsScalingAndBlockViews:
    """0.2.0 format (DECIDED 2026-10-10): member PCs stored unscaled, block scores read in a view."""

    def test_pcs_keeps_the_pr_directions_at_their_variance(self, members):
        spaces, _ = members
        a = spaces["a"]
        pr = fit_whitener(a, a.X, scaling="pr")
        pcs = fit_whitener(a, a.X, scaling="pcs")
        assert pcs.rank == pr.rank and pcs.scaling == "pcs" and pr.scaling == "pr"
        np.testing.assert_array_equal(pcs.components, pr.components)
        np.testing.assert_array_equal(pcs.eigenvalues, pr.eigenvalues)
        np.testing.assert_allclose(pcs.transform(a.X), pr.transform(a.X) * np.sqrt(pr.eigenvalues), atol=1e-10)
        # the variance on the fit rows is each direction's eigenvalue
        np.testing.assert_allclose(pcs.transform(a.X).var(axis=0, ddof=1), pcs.eigenvalues, rtol=1e-8)
        # either scaling reads the same whitened coordinates
        np.testing.assert_allclose(pcs.whiten(a.X), pr.transform(a.X), atol=1e-10)
        np.testing.assert_allclose(pr.whiten(a.X), pr.transform(a.X), atol=1e-12)
        # and converts to the other exactly
        np.testing.assert_allclose(pcs.rescaled("pr").transform(a.X), pr.transform(a.X), atol=1e-10)
        np.testing.assert_allclose(pr.rescaled("pcs").transform(a.X), pcs.transform(a.X), atol=1e-10)
        z = fit_whitener(a, a.X, scaling="zscore")
        assert z.eigenvalues is None
        with pytest.raises(SpaceError, match="cannot rescale"):
            z.rescaled("pr")
        with pytest.raises(SpaceError, match="cannot rescale"):
            pr.rescaled("zscore")

    def test_pcs_weighs_strong_directions_like_zscore(self):
        rng = np.random.default_rng(1)
        wide = _member("wide", rng, rng.normal(size=(N, 2)), 64)
        narrow = _member("narrow", rng, rng.normal(size=(N, 2)), 4)
        spaces = {"wide": wide, "narrow": narrow}
        share = {}
        for scaling in ("pr", "pcs", "zscore"):
            bm = fit_block_map(spaces, ["wide", "narrow"], np.arange(N), member_scaling=scaling)
            n_wide = bm.whiteners["wide"].rank
            share[scaling] = float((bm.block_components[0][:n_wide] ** 2).sum())
        assert share["pcs"] > 0.95 and share["pr"] < share["pcs"]

    def test_spread_floor_reads_whitened_coordinates(self, members):
        spaces, _ = members
        a = spaces["a"]
        for scaling in ("pr", "pcs"):
            w = fit_whitener(a, a.X, scaling=scaling)
            assert member_spread(w, a.X) == pytest.approx(1.0, rel=1e-8), scaling
        # z-scores use the population std, so the ddof=1 spread reads n/(n-1)
        z = fit_whitener(a, a.X, scaling="zscore")
        assert member_spread(z, a.X) == pytest.approx(N / (N - 1), rel=1e-8)

    def test_pcs_fit_round_trips_with_its_eigenvalues(self, members, tmp_path):
        spaces, _ = members
        fit = fit_block(spaces, ["a", "b", "c"], member_scaling="pcs", fixed_k=4, score=False,
                        **_fit_kwargs())
        assert fit.manifest["member_scaling"] == "pcs"
        npz, manifest, _ = save_fit(fit, tmp_path)
        assert "w::a::eigenvalues" in np.load(npz).files
        back = load_fit(manifest)
        for m in ("a", "b", "c"):
            w, wb = fit.map.whiteners[m], back.map.whiteners[m]
            assert wb.scaling == "pcs"
            np.testing.assert_array_equal(wb.eigenvalues, w.eigenvalues)
            np.testing.assert_allclose(wb.transform(spaces[m].X), w.transform(spaces[m].X), atol=1e-12)
        np.testing.assert_allclose(back.project(spaces)[0], fit.project(spaces)[0], atol=1e-10)

    def test_a_pre_1_13_pr_fit_recovers_its_eigenvalues(self, members, tmp_path):
        spaces, _ = members
        fit = fit_block(spaces, ["a", "b", "c"], fixed_k=4, score=False, **_fit_kwargs())
        npz, manifest, _ = save_fit(fit, tmp_path)
        data = dict(np.load(npz))
        for m in ("a", "b", "c"):
            del data[f"w::{m}::eigenvalues"]
        np.savez_compressed(npz, **data)
        meta = json.loads(manifest.read_text())
        del meta["member_scaling"]  # schema <= 1.11 wrote none
        manifest.write_text(json.dumps(meta))
        back = load_fit(manifest)
        for m in ("a", "b", "c"):
            np.testing.assert_allclose(back.map.whiteners[m].eigenvalues, fit.map.whiteners[m].eigenvalues,
                                       rtol=1e-10)
            assert back.map.whiteners[m].scaling == "pr"

    def test_block_views(self, members):
        spaces, _ = members
        fit = fit_block(spaces, ["a", "b", "c"], fixed_k=4, score=False, **_fit_kwargs())
        S, labels = fit.project(spaces)
        Sw, labels_w = fit.project(spaces, view="whitened")
        assert labels_w == labels and BLOCK_VIEWS == ("covariance", "whitened")
        np.testing.assert_allclose(S.var(axis=0, ddof=1), fit.map.block_eigenvalues[:4], rtol=1e-8)
        np.testing.assert_allclose(Sw.var(axis=0, ddof=1), np.ones(4), rtol=1e-8)
        np.testing.assert_array_equal(block_view(S, fit.map.block_eigenvalues), S)
        with pytest.raises(SpaceError, match="unknown block view"):
            block_view(S, fit.map.block_eigenvalues, "correlation")


class TestMemberWindows:
    """0.2.0 format (DECIDED 2026-10-10): each member's context window is declared in its manifest."""

    def test_battery_fallback_and_undeclared(self):
        got = resolve_member_windows(["clap", "egemaps", "faces_extent", "a"])
        assert got["clap"] == {"window_sec": 10.0, "window_source": "battery"}
        assert got["egemaps"] == {"window_sec": "grid", "window_source": "battery"}  # pinned explicitly
        # a split member reads its source model; faces has no pin, so it is undeclared, not "no window"
        assert got["faces_extent"] == {"window_sec": None, "window_source": "undeclared"}
        assert got["a"] == {"window_sec": None, "window_source": "undeclared"}

    def test_an_unpinned_registry_entry_is_undeclared_not_grid(self):
        """Contract B 1.4: rhythm mixes 3 / 8.92 / 4 s windows and cannot be pinned;
        before 1.17 it resolved to ("battery", None), which a release read as "no window"."""
        for m in ("rhythm", "psychoacoustic", "onsets", "conversation", "speech_rate"):
            assert resolve_member_windows([m])[m] == {"window_sec": None, "window_source": "undeclared"}, m
        assert resolve_member_windows(["tonal"])["tonal"] == {"window_sec": 3.0, "window_source": "battery"}
        with pytest.raises(SpaceError, match="battery registry pins grid"):
            resolve_member_windows(["loudness"], {"loudness": {2.0}})

    def test_sidecar_declaration_wins_when_it_agrees(self):
        got = resolve_member_windows(["clap", "a"], {"clap": {10.0}, "a": {3.0}})
        assert got["clap"] == {"window_sec": 10.0, "window_source": "sidecar"}
        assert got["a"] == {"window_sec": 3.0, "window_source": "sidecar"}

    def test_disagreements_are_refused(self):
        with pytest.raises(SpaceError, match="battery registry pins 10.0"):
            resolve_member_windows(["clap"], {"clap": {2.0}})
        with pytest.raises(SpaceError, match="one window"):
            resolve_member_windows(["a"], {"a": {1.0, 2.0}})


# --- outside targets (schema 1.15) ------------------------------------------


def test_outside_target_is_scored_but_never_part_of_the_block(members):
    spaces, _ = members
    rng = np.random.default_rng(5)
    spaces = dict(spaces, d=_member("d", rng, rng.normal(size=(N, LATENT)), 6))  # an unrelated latent
    base = fit_block(spaces, ["a", "b"], random_state=0, **_fit_kwargs())
    fit = fit_block(spaces, ["a", "b"], targets=["c", "d"], random_state=0, **_fit_kwargs())
    # the targets change nothing about the block: same k, same map
    assert fit.k == base.k and fit.members == ["a", "b"]
    np.testing.assert_allclose(fit.map.block_components, base.map.block_components, atol=1e-10)
    assert set(fit.map.whiteners) == {"a", "b"}
    m = fit.manifest
    assert m["outside_targets"] == ["c", "d"] and set(m["per_target"]) == {"c", "d"}
    assert set(m["per_member"]) == {"a", "b"}
    # c reads out the block's latent, d does not
    assert m["per_target"]["c"]["covered_at_k"] is True
    assert m["per_target"]["d"]["covered_at_k"] is False
    assert max(m["per_target"]["d"]["r2_per_fold"]) < 0.2
    roles = {(r["member"], r["role"]) for r in fit.curve}
    assert ("c", "target") in roles and ("a", "member") in roles and ("c", "member") not in roles
    # member rows are scored exactly as without targets
    key = lambda r: (r["member"], r["k"], r["fold"])
    want = {key(r): r["r2"] for r in base.curve}
    for r in fit.curve:
        if r["role"] == "member":
            assert r["r2"] == pytest.approx(want[key(r)], abs=1e-12)


def _rows(space, keep):
    keep = np.asarray(keep, dtype=bool)
    return SpaceMatrix(name=space.name, labels=[lab for lab, k in zip(space.labels, keep) if k],
                       X=space.X[keep], features=list(space.features))


def test_block_target_rows_never_narrow_the_block(members):
    """--target-rows block (schema 1.19): a target on part of the rows is absent from
    the rest; the block's rows, map and member scores are those of the fit without it."""
    spaces, _ = members
    half = np.arange(N) < N // 2
    spaces = dict(spaces, c=_rows(spaces["c"], half))
    base = fit_block(spaces, ["a", "b"], random_state=0, **_fit_kwargs())
    fit = fit_block(spaces, ["a", "b"], targets=["c"], target_rows="block", random_state=0,
                    **_fit_kwargs())
    narrow = fit_block(spaces, ["a", "b"], targets=["c"], random_state=0, **_fit_kwargs())
    assert narrow.manifest["n_rows"] == N // 2  # the default still narrows (unchanged behaviour)
    assert fit.manifest["n_rows"] == N and fit.k == base.k
    np.testing.assert_allclose(fit.map.block_components, base.map.block_components, atol=1e-10)
    key = lambda r: (r["member"], r["k"], r["fold"])
    want = {key(r): r["r2"] for r in base.curve}
    for r in fit.curve:
        if r["role"] == "member":
            assert r["r2"] == pytest.approx(want[key(r)], abs=1e-12)
    tr = fit.manifest["target_rows"]
    assert tr == {"mode": "block", "rows_absent": {"c": N - N // 2}}
    pt = fit.manifest["per_target"]["c"]
    assert pt["rows_present"] == N // 2 and pt["covered_at_k"] is True
    assert narrow.manifest["target_rows"] == {"mode": "narrow", "rows_absent": None}


def test_block_target_undefinable_rows_make_the_target_absent_not_the_row_dropped(members):
    sp, _ = members
    X = sp["c"].X.copy()
    hole = np.arange(5, N, 7)
    X[hole, :] = np.nan
    sp = dict(sp, c=SpaceMatrix(name="c", labels=sp["c"].labels, X=X, features=sp["c"].features))
    pos = {"means": "undefinable", "when": "test"}
    nulls = {"a": {}, "b": {}, "c": {f: pos for f in sp["c"].features}}
    fit = fit_block(sp, ["a", "b"], targets=["c"], target_rows="block", nulls=nulls,
                    random_state=0, **_fit_kwargs())
    assert fit.manifest["n_rows"] == N  # the block keeps every row
    assert fit.manifest["target_rows"]["rows_absent"] == {"c": hole.size}
    assert fit.manifest["per_target"]["c"]["rows_present"] == N - hole.size
    narrow = fit_block(sp, ["a", "b"], targets=["c"], nulls=nulls, random_state=0, **_fit_kwargs())
    assert narrow.manifest["n_rows"] == N - hole.size


def test_block_target_rows_refusals(members):
    spaces, _ = members
    with pytest.raises(SpaceError, match="target_rows must be one of"):
        fit_block(spaces, ["a", "b"], targets=["c"], target_rows="wide", **_fit_kwargs())
    other = SpaceMatrix(name="c", labels=[f"x{i}" for i in range(N)], X=spaces["c"].X,
                        features=spaces["c"].features)
    with pytest.raises(SpaceError, match="holds none of the block's rows"):
        fit_block(dict(spaces, c=other), ["a", "b"], targets=["c"], target_rows="block",
                  **_fit_kwargs())


def test_a_failing_target_never_moves_k(members):
    spaces, _ = members
    rng = np.random.default_rng(6)
    spaces = dict(spaces, d=_member("d", rng, rng.normal(size=(N, LATENT)), 6))
    fit = fit_block(spaces, ["a", "b", "c"], targets=["d"], random_state=0, **_fit_kwargs())
    alone = fit_block(spaces, ["a", "b", "c"], random_state=0, **_fit_kwargs())
    assert fit.k == alone.k and fit.manifest["subsumes_all_members"] is True


def test_targets_are_refused_when_they_are_members_or_unscored(members):
    spaces, _ = members
    with pytest.raises(SpaceError, match="also block members"):
        fit_block(spaces, ["a", "b"], targets=["b"], **_fit_kwargs())
    with pytest.raises(SpaceError, match="not in the loaded spaces"):
        fit_block(spaces, ["a", "b"], targets=["zz"], **_fit_kwargs())
    with pytest.raises(SpaceError, match="scored by the criterion"):
        fit_block(spaces, ["a", "b"], targets=["c"], fixed_k=4, score=False, **_fit_kwargs())


class TestLabelWindows:
    """Contract B 1.4: a member's window summary comes from its per-column labels (space schema 1.17)."""

    @staticmethod
    def cols(**wins):
        out = {}
        for c, w in wins.items():
            e = {"interpretability": "nameable", "derivation": "formula"}
            if w is not None:
                e["window_sec"] = w
                if not isinstance(w, str):
                    e["window_align"] = "centred"
            out[c] = e
        return out

    def test_longest_window_and_counts(self):
        from psytwill.space import label_windows

        got = label_windows(self.cols(r_pulse=3.0, r_beat=8.92, r_nov=4.0))
        assert got["window_sec"] == 8.92 and got["window_align"] == "centred"
        assert got["window_columns"] == {"grid": 0, "event": 0, "windowed": 3}
        assert got["window_source"] == "labels" and got["window_undeclared_columns"] == []
        got = label_windows(self.cols(rate="grid", dur="event"))
        assert got["window_sec"] == "event" and got["window_align"] is None
        assert label_windows(self.cols(a="grid", b="grid"))["window_sec"] == "grid"

    def test_unlabelled_or_windowless_members_fall_back(self):
        from psytwill.space import label_windows

        assert label_windows(None) is None
        assert label_windows(self.cols(a=None, b=None)) is None

    def test_a_partly_declared_member_is_undeclared(self):
        from psytwill.space import label_windows

        got = label_windows(self.cols(a="grid", b=None))
        assert got["window_source"] == "undeclared" and got["window_undeclared_columns"] == ["b"]

    def test_labels_must_agree_with_the_model_level_declaration(self):
        from psytwill.space import label_windows

        assert label_windows(self.cols(a=3.0, b=3.0), {"window_sec": 3.0, "window_source": "battery"})
        assert label_windows(self.cols(a="grid"), {"window_sec": "grid", "window_source": "battery"})
        with pytest.raises(SpaceError, match="contradict the battery window_sec grid"):
            label_windows(self.cols(a="grid", b=2.0), {"window_sec": "grid", "window_source": "battery"})
        with pytest.raises(SpaceError, match="contradict the sidecar window_sec 10.0"):
            label_windows(self.cols(a=2.0), {"window_sec": 10.0, "window_source": "sidecar"})


def test_ridge_record_reads_the_walked_k_when_the_final_map_has_fewer_directions(members, monkeypatch):
    # the final map (fitted on every row) can hold fewer directions than the
    # fold maps the curve was scored on; the per-member record must still read
    # the curve rows at the k they were scored at
    import psytwill.space as space_mod

    sp, _ = members
    orig = space_mod.fit_block_map

    def short_final(*a, **kw):
        bm = orig(*a, **kw)
        if kw.get("k_max") is not None:
            bm.block_components = bm.block_components[:kw["k_max"] - 1]
            bm.block_eigenvalues = bm.block_eigenvalues[:kw["k_max"] - 1]
        return bm

    monkeypatch.setattr(space_mod, "fit_block_map", short_final)
    fit = fit_block(sp, ["a", "b", "c"], block="T", **_fit_kwargs())
    walked = max(r["k"] for r in fit.curve)
    assert fit.k == walked - 1
    for m in fit.members:
        pm = fit.manifest["per_member"][m]
        assert len(pm["r2_per_fold"]) == 3
        assert pm["passed_all_folds"]


def test_unweighted_whitener_survives_a_gesdd_failure(members, monkeypatch):
    # a gesdd non-convergence is retried with gesvd by thin_svd; nothing in the
    # unweighted whitener may run a bare SVD ahead of it
    sp, _ = members
    real = np.linalg.svd

    def failing(M, *a, **kw):
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(np.linalg, "svd", failing)
    with pytest.warns(RuntimeWarning, match="gesvd"):
        w = fit_whitener(sp["b"], sp["b"].X)
    monkeypatch.setattr(np.linalg, "svd", real)
    ref = fit_whitener(sp["b"], sp["b"].X)
    assert w.rank == ref.rank
    assert w.participation_ratio == pytest.approx(ref.participation_ratio, rel=1e-10)


def test_fixed_k_below_one_is_refused(members):
    sp, _ = members
    for fk in (0, -1):
        with pytest.raises(SpaceError, match="fixed k"):
            fit_block(sp, ["a", "b"], block="T", fixed_k=fk, score=False, **_fit_kwargs())


def test_scores_from_concat_at_k_zero_and_below(members):
    sp, _ = members
    bm = fit_block_map(sp, ["a", "b"], np.arange(N))
    W = bm.concat(sp)
    W[:5, :bm.whiteners["a"].rank] = np.nan  # member a absent from five rows
    assert bm.scores_from_concat(W, 0).shape == (N, 0)
    with pytest.raises(SpaceError, match="k"):
        bm.scores_from_concat(W, -1)
    with pytest.raises(SpaceError, match="k"):
        bm.scores(sp, k=-1)


def test_an_all_event_member_agrees_with_an_event_declaration():
    from psytwill.space import label_windows

    cols = TestLabelWindows.cols(a="event", b="event")
    got = label_windows(cols, {"window_sec": "event", "window_source": "battery"})
    assert got["window_sec"] == "event"
    with pytest.raises(SpaceError, match="contradict"):
        label_windows(TestLabelWindows.cols(a="event", b="grid"), {"window_sec": "event", "window_source": "battery"})


def test_load_fit_keeps_the_pairwise_negative_eigenvalue_count(members, tmp_path):
    sp, _ = members
    sp = dict(sp)
    X = sp["b"].X.copy()
    X[:100] = np.nan
    sp["b"] = SpaceMatrix(name="b", labels=sp["b"].labels, X=X, features=sp["b"].features)
    nulls = {"b": {f: _undefined() for f in sp["b"].features}}
    fit = fit_block(sp, ["a", "b"], block="T", nulls=nulls, fixed_k=4, score=False, **_fit_kwargs())
    assert fit.map.block_cov == "pairwise" and fit.map.n_negative_eigenvalues > 0
    _, manifest, _ = save_fit(fit, tmp_path, stem="T")
    assert load_fit(manifest).map.n_negative_eigenvalues == fit.map.n_negative_eigenvalues


def test_circular_flag_reads_only_the_columns_that_entered_the_fit(members):
    # a column derived from another member's checkpoint but dropped before
    # whitening (here: constant, so no support) cannot make the block circular
    sp, _ = members
    sp = dict(sp)
    X = sp["c"].X.copy()
    X[:, 0] = 1.0
    sp["c"] = SpaceMatrix(name="c", labels=sp["c"].labels, X=X, features=sp["c"].features)
    labels = {"a": {"default": {"interpretability": "opaque", "derivation": "embedding"}},
              "c": {"default": {"interpretability": "nameable", "derivation": "formula"},
                    "columns": {"c_000": {"derivation": "probe", "derived_from": "ckpt-a"}}}}
    fit = fit_block(sp, ["a", "c"], block="T", fixed_k=2, score=False, column_labels=labels,
                    checkpoints={"a": "ckpt-a", "c": None}, **_fit_kwargs())
    pm = fit.manifest["per_member"]["c"]
    assert "c_000" in pm["low_support_columns"]
    assert pm["circular_with"] == {}


def test_legacy_structural_fill_places_the_row_but_is_not_presence(members):
    # a schema <= 1.3 fit fills a structural column's NaN with a frozen sentinel;
    # the row is placed through it, but the member is not present there
    from dataclasses import replace

    sp, _ = members
    sp = {m: sp[m] for m in ("a", "b")}
    fit = fit_block(sp, ["a", "b"], block="T", fixed_k=4, score=False, **_fit_kwargs())
    fit.map.whiteners["b"] = replace(fit.map.whiteners["b"], structural_fill={"b_000": 0.0})
    X = sp["b"].X.copy()
    X[:20, 0] = np.nan
    sp["b"] = SpaceMatrix(name="b", labels=sp["b"].labels, X=X, features=sp["b"].features)
    S, labels, present = fit.project(sp, return_present=True)
    assert len(labels) == N and np.isfinite(S).all()
    filled = dict(sp, b=SpaceMatrix(name="b", labels=sp["b"].labels, X=np.nan_to_num(X, nan=0.0),
                                    features=sp["b"].features))
    np.testing.assert_allclose(S, fit.project(filled)[0], atol=1e-12)  # placed through the sentinel
    assert not present["b"][:20].any() and present["b"][20:].all() and present["a"].all()


# --------------------------------------------------------------------------
# efficiency rewrites: each is pinned bit for bit to the implementation it replaced
# --------------------------------------------------------------------------

def _ref_scores_from_concat(bm, W, k=None):
    """BlockMap.scores_from_concat as it was before patterns were deduplicated on packed rows."""
    from psytwill.placement import EXISTS_TOL

    k = bm.k_max if k is None else min(int(k), bm.k_max)
    if k == 0:
        return np.zeros((np.asarray(W).shape[0], 0))
    Wc = np.asarray(W, dtype=float) - bm.block_mean
    present = ~np.isnan(Wc)
    if present.all():
        return Wc @ bm.block_components[:k].T
    V = bm.block_components[:k].T
    S = np.full((Wc.shape[0], k), np.nan)
    pats, inv = np.unique(present, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    for p, pat in enumerate(pats):
        rows = np.flatnonzero(inv == p)
        if pat.all():
            S[rows] = Wc[rows] @ V
            continue
        Vp = V[pat]
        sv = np.linalg.svd(Vp, compute_uv=False) if Vp.size else np.zeros(0)
        if sv.size < k or sv[-1] <= EXISTS_TOL:
            continue
        S[rows] = np.linalg.lstsq(Vp, Wc[np.ix_(rows, pat)].T, rcond=None)[0].T
    return S


def _gated_block(seed, n, dims, weighted=False, pairwise=False):
    """A block map on synthetic members, and its concatenation with gated members masked."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 8))
    sp = {}
    for i, d in enumerate(dims):
        m = f"m{i}"
        X = Z @ rng.normal(size=(8, d)) + 0.3 * rng.normal(size=(n, d))
        sp[m] = SpaceMatrix(name=m, labels=[f"s{j:04d}" for j in range(n)], X=X,
                            features=[f"{m}_{j:03d}" for j in range(d)])
    gates = [rng.random(n) < 0.7 for _ in dims]
    gates[0][:] = True
    if pairwise:  # absent members on the fit rows too: the pairwise-covariance path
        for i, m in enumerate(sp):
            sp[m].X[~gates[i]] = np.nan
    w = rng.uniform(0.2, 3.0, size=n) if weighted else None
    bm = fit_block_map(sp, list(sp), np.arange(n), weights=w)
    W = bm.concat(sp)
    off = np.cumsum([0] + [bm.whiteners[m].rank for m in bm.members])
    for i in range(1, len(dims)):
        W[~gates[i], off[i]:off[i + 1]] = np.nan
    return bm, W


@pytest.mark.parametrize("seed,n,dims,weighted,pairwise", [
    (0, 300, (6, 5, 4), False, False),
    (1, 400, (10, 3, 2, 1), True, False),
    (2, 250, (5, 5, 5), False, True),
    (3, 350, (7, 4, 3), True, True),
])
def test_scores_from_concat_matches_the_unpacked_pattern_dedupe(seed, n, dims, weighted, pairwise):
    bm, W = _gated_block(seed, n, dims, weighted, pairwise)
    rng = np.random.default_rng(seed + 10)
    W2 = W.copy()
    W2[rng.random(W.shape) < 0.02] = np.nan  # a NaN inside a member's slice: its own pattern
    W2[5] = np.nan  # an all-absent row
    for X in (W, W2, W2[:1], W2[5:6], W2[:0]):
        for k in (None, 1, 2, 3, bm.k_max - 1, bm.k_max + 5):
            got, want = bm.scores_from_concat(X, k), _ref_scores_from_concat(bm, X, k)
            assert got.shape == want.shape and got.dtype == want.dtype
            np.testing.assert_array_equal(got, want)
    # more columns than one byte holds, and widths that do and do not fill the last byte
    from psytwill.space import _unique_patterns

    for cols in (1, 7, 8, 9, 64, 203):
        P = rng.random((500, cols)) < 0.5
        P[::3] = P[0]  # duplicate rows
        want_p, want_i = np.unique(P, axis=0, return_inverse=True)
        got_p, got_i = _unique_patterns(P)
        assert got_p.dtype == bool
        np.testing.assert_array_equal(got_p, want_p)
        np.testing.assert_array_equal(got_i, np.asarray(want_i).ravel())


def _gated_members(seed, n, dims, gated=(1,)):
    """Members over one latent; members at ``gated`` positions undefined (masked) on a third of the rows."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 5))
    sp, nulls = {}, {}
    for i, d in enumerate(dims):
        m = f"m{i}"
        X = Z @ rng.normal(size=(5, d)) + 0.2 * rng.normal(size=(n, d))
        feats = [f"{m}_{j:03d}" for j in range(d)]
        nulls[m] = {}
        if i in gated:
            X[np.arange(n) % 3 == i % 3] = np.nan
            nulls[m] = {f: {"means": "undefined", "when": "gate off"} for f in feats}
        sp[m] = SpaceMatrix(name=m, labels=[f"s{j:04d}" for j in range(n)], X=X, features=feats)
    return sp, nulls


def _same_rows(a, b):
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


@pytest.mark.parametrize("extra", [
    dict(),
    dict(eval_n=120, block_size=None),
    dict(eval_n=120, block_size=6),
    dict(per_corpus=True),
    dict(corpus_weights="equal"),
    dict(targets=("m2",)),
])
def test_ridge_criterion_with_cached_member_graphs_equals_rebuilding_them(monkeypatch, extra):
    """The member side's neighbour graph is cached across the k schedule; every curve row is unchanged."""
    import psytwill.compare as compare
    import psytwill.space as space

    sp, nulls = _gated_members(4, 360, (6, 5, 4))
    corpora = np.where(np.arange(360) < 180, "c1", "c2")
    kw = dict(n_splits=3, n_perm=120, eval_n=None, k_nn=8, k_schedule=(1, 2, 3, 4, 6, 8), criterion="ridge",
              r2_min=1.01, nulls=nulls, corpora=corpora, member_gates={"m0": (), "m1": (), "m2": ()})
    kw.update(extra)
    members = [m for m in sp if m not in kw.get("targets", ())]
    real_knn, n_knn = compare.knn_indices, [0]

    def counted(*a, **k):
        n_knn[0] += 1
        return real_knn(*a, **k)

    monkeypatch.setattr(compare, "knn_indices", counted)
    monkeypatch.setattr(space, "knn_indices", counted)
    got = fit_block(sp, members, block="T", **kw)
    n_cached = n_knn[0]
    real_check = space.check_member

    def uncached(*a, knn_cache=None, **k):
        return real_check(*a, **k)

    monkeypatch.setattr(space, "check_member", uncached)
    n_knn[0] = 0
    want = fit_block(sp, members, block="T", **kw)
    assert n_cached < n_knn[0]  # the cache was used
    assert len(got.curve) == len(want.curve) > 0
    assert _same_rows(got.curve, want.curve)
    assert _same_rows(got.manifest, {**want.manifest, "fitted_at": got.manifest["fitted_at"]})
    assert got.k == want.k


def test_check_member_with_a_knn_cache_refuses_in_the_same_order_as_without():
    # the cached member graph is built before the null runs, so the null's own argument check
    # must still come first: a call failing both the n_perm and the k_nn check names n_perm either way
    rng = np.random.default_rng(0)
    S, Y = rng.normal(size=(40, 3)), rng.normal(size=(40, 4))
    msgs = []
    for cache in (None, {}):
        with pytest.raises(SpaceError) as e:
            check_member(S, Y, member="m", k=3, fold=0, n_perm=0, k_nn=0, knn_cache=cache)
        msgs.append(str(e.value))
    assert msgs[0] == msgs[1] and "n_perm" in msgs[0]
