"""The variance-kept criterion (psytwill-space 0.3.0 rules 5.1-5.3, 5.7).

k is the smallest k (the schedule brackets it, then every integer inside the
bracket is read) at which every non-deferred member keeps >= .80 of its
variance in the block's reconstruction, worst fold, pooled and per corpus; a
binding member of whitened rank <= 2 moves to the attached tier, and the
block is the walk that ships the fewest columns (k plus attached columns).
What these pin: the estimator against an independent computation, the
skip and row-floor rules, the walk's stopping point at both resolutions, the
auto-attach move (a real refit without the member, rows kept) and the
net-width rule, the binding record, and the CLI paths that must rebuild the
same block (`--like` at a fixed k).
"""

import json

import numpy as np
import pandas as pd
import pytest

from psytwill.cli import main
from psytwill.exceptions import SpaceError
from psytwill.space import (
    AUTO_ATTACH_MAX_RANK,
    DEFAULT_CRITERION,
    DEFAULT_K_RESOLUTION,
    LOW_VARIANCE_RATIO,
    MIN_CELL_ROWS,
    SPACE_SCHEMA_VERSION,
    VAR_KEPT_FLOOR,
    VARIANCE_KEPT_K_SCHEDULE,
    _binding_member,
    _held_out,
    _folds,
    fit_block,
    fit_block_map,
    load_fit,
    member_present,
    save_fit,
    variance_kept_cells,
)
from psytwill.store import SpaceMatrix

N, LATENT = 600, 4


def _member(name, rng, Z, dim, noise=0.05):
    W = rng.normal(size=(Z.shape[1], dim))
    X = Z @ W + noise * rng.normal(size=(Z.shape[0], dim))
    return SpaceMatrix(name=name, labels=[f"s{i:04d}" for i in range(Z.shape[0])],
                       X=X, features=[f"{name}_{j:03d}" for j in range(dim)])


@pytest.fixture
def spaces():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(N, LATENT))
    sp = {"a": _member("a", rng, Z, 64), "b": _member("b", rng, Z, 12), "c": _member("c", rng, Z, 6)}
    # an independent member of whitened rank 2: the block carries it only once k grows for it
    sp["r"] = _member("r", rng, rng.normal(size=(N, 1)), 3, noise=0.01)
    # an independent member of whitened rank >= 3
    sp["d"] = _member("d", rng, rng.normal(size=(N, 3)), 8, noise=0.01)
    # r again, but 6 columns wide: the same k cost is worth less than its columns
    sp["r6"] = _member("r6", rng, rng.normal(size=(N, 1)), 6, noise=0.01)
    return sp


def _matrix(name, X):
    return SpaceMatrix(name=name, labels=[f"s{i:04d}" for i in range(X.shape[0])], X=X,
                       features=[f"{name}_{j:03d}" for j in range(X.shape[1])])


KW = dict(n_splits=3, k_schedule=(2, 4, 8, 16))
# a move's gain at step resolution is a whole schedule step (8 -> 4 for r below), so whether
# it pays does not hang on the order of tied unit-variance directions, which BLAS builds break
# differently; the integer read is pinned on its own (TestWalk, the binding-record test)
STEP = dict(KW, k_resolution="schedule")
CORPORA = ["x"] * (N // 2) + ["y"] * (N // 2)


def _reference_var_kept(bm, aligned, test, m, k):
    """The settle-4 prototype's estimator, written independently (pooled scope)."""
    W = bm.concat(aligned, test) - bm.block_mean
    S = bm.scores_from_concat(W + bm.block_mean, k)
    placed = np.isfinite(S).all(axis=1)
    R = np.where(placed[:, None], S, 0.0) @ bm.block_components[:k]
    o = sum(bm.whiteners[x].rank for x in bm.members[:bm.members.index(m)])
    sl = slice(o, o + bm.whiteners[m].rank)
    s0 = np.sqrt(bm.whiteners[m].eigenvalues)
    rows = np.flatnonzero(member_present(aligned[m])[test] & placed)
    T, Y = W[rows, sl] * s0, R[rows, sl] * s0
    return 1.0 - ((T - Y) ** 2).sum() / (T ** 2).sum()


class TestEstimator:
    def test_matches_the_prototype_formula(self, spaces):
        mem = ["a", "b", "c", "d"]
        folds = _folds(N, 3, None, 0)
        train, test = folds[0]
        bm = fit_block_map(spaces, mem, train)
        ho = _held_out(bm, spaces, test)
        present = {m: member_present(spaces[m]) for m in mem}
        for k in (2, 4, 8):
            rows = {r["member"]: r for r in variance_kept_cells(ho, k, mem, present)}
            for m in mem:
                assert rows[m]["var_kept"] == pytest.approx(_reference_var_kept(bm, spaces, test, m, k), abs=1e-10)

    def test_full_rank_keeps_everything_at_any_scaling(self, spaces):
        mem = ["a", "b", "d"]
        train, test = _folds(N, 3, None, 0)[0]
        present = {m: member_present(spaces[m]) for m in mem}
        for scaling in ("pr", "pcs", "zscore"):
            bm = fit_block_map(spaces, mem, train, member_scaling=scaling)
            rows = variance_kept_cells(_held_out(bm, spaces, test), bm.k_max, mem, present)
            assert all(r["var_kept"] == pytest.approx(1.0, abs=1e-8) for r in rows), scaling

    def test_masked_rows_are_scored_where_the_member_is_present(self, spaces):
        sp = dict(spaces)
        X = sp["b"].X.copy()
        X[:100] = np.nan
        sp["b"] = SpaceMatrix(name="b", labels=sp["b"].labels, X=X, features=sp["b"].features)
        mem = ["a", "b"]
        train, test = _folds(N, 3, None, 0)[0]
        bm = fit_block_map(sp, mem, train)
        present = {m: member_present(sp[m]) for m in mem}
        rows = {r["member"]: r for r in variance_kept_cells(_held_out(bm, sp, test), 4, mem, present)}
        assert rows["b"]["n_rows"] == int(present["b"][test].sum()) < test.size
        assert rows["a"]["n_rows"] == test.size  # a places every row on its own at k 4
        assert rows["b"]["var_kept"] == pytest.approx(_reference_var_kept(bm, sp, test, "b", 4), abs=1e-10)

    def test_low_variance_and_thin_cells_do_not_decide(self, spaces):
        sp = dict(spaces)
        X = sp["c"].X.copy()
        corp = np.array(["x"] * 590 + ["y"] * 10)
        # c barely varies inside corpus x relative to its pooled spread (a corpus offset only)
        X[corp == "x"] = X[corp == "x"].mean(axis=0) + 1e-3 * np.random.default_rng(3).normal(size=(590, X.shape[1]))
        X[corp == "y"] += 50.0
        sp["c"] = SpaceMatrix(name="c", labels=sp["c"].labels, X=X, features=sp["c"].features)
        mem = ["a", "c"]
        train, test = _folds(N, 3, None, 0)[0]
        bm = fit_block_map(sp, mem, train)
        present = {m: member_present(sp[m]) for m in mem}
        rows = variance_kept_cells(_held_out(bm, sp, test), 2, mem, present, corp[test])
        cell = {(r["member"], r["corpus"]): r for r in rows}
        assert cell[("c", "x")]["status"] == "low_variance"
        assert cell[("c", "x")]["var_ratio"] < LOW_VARIANCE_RATIO
        assert cell[("c", "y")]["status"] == "too_few_rows" and cell[("c", "y")]["n_rows"] < MIN_CELL_ROWS
        assert cell[("c", "y")]["var_kept"] is None
        assert cell[("c", "all")]["status"] == "scored"  # the pooled cell is never skipped for variance


class TestWalk:
    def test_k_is_the_smallest_integer_every_member_keeps_the_floor(self, spaces):
        fit = fit_block(spaces, ["a", "b", "c", "d"], block="T", auto_attach_max_rank=None, **KW)
        man = fit.manifest
        assert man["criterion"]["name"] == DEFAULT_CRITERION == "variance_kept"
        assert man["criterion"]["k_resolution"] == DEFAULT_K_RESOLUTION == "integer"
        assert man["space_schema_version"] == SPACE_SCHEMA_VERSION == "1.27"
        worst = pd.DataFrame([r for r in fit.curve if r["status"] == "scored"]).groupby(["k", "member"])["var_kept"].min()
        assert fit.k not in KW["k_schedule"]  # read inside the bracket, not at a step
        assert (worst.loc[fit.k] >= VAR_KEPT_FLOOR).all()
        # every integer between the last failing step and k was read, and failed
        last_fail = max(k for k in KW["k_schedule"] if k < fit.k)
        for k in range(last_fail, fit.k):
            assert (worst.loc[k] < VAR_KEPT_FLOOR).any()
        assert max(worst.index.get_level_values("k")) <= max(x for x in KW["k_schedule"] if x >= fit.k)
        for m in fit.members:
            pm = man["per_member"][m]
            assert pm["passed_all_folds"] is True
            assert pm["var_kept_worst"] == pytest.approx(worst.loc[(fit.k, m)])
            assert "r2_per_fold" not in pm

    def test_schedule_resolution_stops_at_the_step(self, spaces):
        fine = fit_block(spaces, ["a", "b", "c", "d"], block="T", auto_attach_max_rank=None, **KW)
        fit = fit_block(spaces, ["a", "b", "c", "d"], block="T", auto_attach_max_rank=None,
                        k_resolution="schedule", **KW)
        ks = sorted({r["k"] for r in fit.curve})
        assert fit.manifest["criterion"]["k_resolution"] == "schedule"
        assert ks[-1] == fit.k in KW["k_schedule"] and set(ks) <= set(KW["k_schedule"])
        assert ks[-2] < fine.k <= fit.k
        with pytest.raises(SpaceError, match="k resolution"):
            fit_block(spaces, ["a", "b"], block="T", k_resolution="half", **KW)

    def test_the_schedules_first_step_is_its_floor(self, spaces):
        # a, b and c share 4 latent directions: k 4 passes, so a first step of 5 is never refined below
        fit = fit_block(spaces, ["a", "b", "c"], block="T", n_splits=3, k_schedule=(5, 16))
        assert fit.k == 5 and {r["k"] for r in fit.curve} == {5}

    def test_default_schedule_reaches_past_256(self):
        assert {288, 320, 384, 448} <= set(VARIANCE_KEPT_K_SCHEDULE)

    def test_per_corpus_cells_decide_when_the_rows_name_two_corpora(self, spaces):
        fit = fit_block(spaces, ["a", "b", "c"], block="T", corpora=CORPORA, **KW)
        assert fit.manifest["criterion"]["scope"] == "pooled_and_per_corpus"
        assert {r["corpus"] for r in fit.curve} == {"all", "x", "y"}
        assert set(fit.manifest["per_member"]["a"]["per_corpus"]) == {"x", "y"}
        one = fit_block(spaces, ["a", "b", "c"], block="T", corpora=["x"] * N, **KW)
        assert one.manifest["criterion"]["scope"] == "pooled" and {r["corpus"] for r in one.curve} == {"all"}

    def test_deferred_member_neither_decides_nor_moves(self, spaces):
        fit = fit_block(spaces, ["a", "b", "r"], block="T", defer=["r"], **KW)
        assert "r" in fit.members and fit.manifest["auto_attached"] == []
        assert fit.k <= 4

    def test_outside_targets_are_read_by_rule_6_4(self, spaces):
        """c shares the block's latent space (covered); d is independent of it (not covered)."""
        fit = fit_block(spaces, ["a", "b"], block="T", targets=["c", "d"], fixed_k=8, **KW)
        pt = fit.manifest["per_target"]
        assert pt["c"]["covered"] is True and pt["c"]["var_kept_worst"] > 0.95
        assert pt["d"]["covered"] is False and pt["d"]["var_kept_worst"] < 0.2
        assert pt["c"]["k"] == 8 and "ols_member_scale" in pt["c"]["estimator"]
        assert len(pt["c"]["var_kept_per_fold"]) == 3
        rows = [r for r in fit.curve if r["role"] == "target"]
        assert rows and not any(r["decides"] for r in rows) and "c" not in fit.members

    def test_target_estimator_matches_an_independent_ols(self, spaces):
        from psytwill.space import (_fit_target_whitener, _folds, fit_block_map, target_variance_kept_cells)
        from psytwill.store import align_spaces

        aligned, _ = align_spaces({m: spaces[m] for m in ("a", "b", "d")})
        (train, test), *_ = _folds(N, 3, None, 0)
        bm = fit_block_map(aligned, ["a", "b"], train)
        w = _fit_target_whitener(aligned["d"], train, None, "pr")
        present = {m: member_present(aligned[m]) for m in aligned}
        (cell,) = target_variance_kept_cells(bm, {"d": w}, aligned, ["d"], train, test, present, 4)
        S_tr, S_te = bm.scores(aligned, rows=train, k=4), bm.scores(aligned, rows=test, k=4)
        own = np.sqrt(w.eigenvalues)  # pr: 1/scales
        T_tr = w.transform(aligned["d"].X[train])
        T_te = w.transform(aligned["d"].X[test]) * own
        X = np.column_stack([np.ones(len(train)), S_tr])
        B = np.linalg.pinv(X) @ T_tr
        Y = (np.column_stack([np.ones(len(test)), S_te]) @ B) * own
        ref = 1 - ((T_te - Y) ** 2).sum() / (T_te ** 2).sum()
        assert cell["var_kept"] == pytest.approx(ref, abs=1e-10) and cell["status"] == "scored"

    def test_target_absent_rows_are_not_scored(self, spaces):
        sp = dict(spaces)
        X = sp["c"].X.copy()
        X[: N // 4] = np.nan
        sp["c"] = SpaceMatrix(name="c", labels=sp["c"].labels, X=X, features=sp["c"].features)
        nulls = {"a": None, "b": None, "c": {f: {"means": "undefined", "when": "gate"} for f in sp["c"].features}}
        fit = fit_block(sp, ["a", "b"], block="T", targets=["c"], fixed_k=8, target_rows="block",
                        nulls=nulls, **KW)
        pt = fit.manifest["per_target"]["c"]
        assert pt["rows_present"] == N - N // 4
        assert sum(pt["n_rows_per_fold"]) == N - N // 4 and pt["covered"] is True

    def test_unplaced_target_rows_recover_nothing(self, spaces):
        """The V finding (build log 11-29): at k = the block's rank, a row lacking a gated member is unplaced.
        It still counts for the target, as recovering nothing, so coverage can't rise by scoring fewer rows."""
        sp = dict(spaces)
        X = sp["b"].X.copy()
        X[N // 3:] = np.nan  # b present on the first third only
        sp["b"] = SpaceMatrix(name="b", labels=sp["b"].labels, X=X, features=sp["b"].features)
        nulls = {"a": None, "b": {f: {"means": "undefined", "when": "gate"} for f in sp["b"].features}, "c": None}
        kw = dict(block="T", targets=["c"], target_rows="block", nulls=nulls, n_splits=3)
        top = fit_block(sp, ["a", "b"], fixed_k=500, cap_fixed_k=True, **kw)  # k = rank: needs b present
        low = fit_block(sp, ["a", "b"], fixed_k=4, **kw)  # a alone places every row
        t_top, t_low = top.manifest["per_target"]["c"], low.manifest["per_target"]["c"]
        assert sum(t_top["scored_per_fold"]) == sum(t_low["scored_per_fold"]) == N
        assert t_top["placed_share"] == pytest.approx(1 / 3, abs=0.02) and t_low["placed_share"] == 1.0
        assert t_low["covered"] is True and t_low["var_kept_worst"] > 0.95
        # two thirds of c's rows recover nothing at the top k: about a third of c's variance is kept, not a
        # negative value (the unplaced rows predict c's mean over every present training row, 11-29 fix)
        assert t_top["covered"] is False and 0.2 < t_top["var_kept_worst"] < 0.5

    def test_place_all_k_places_every_row_a_thin_gated_member_would_leave(self, spaces):
        """Rule 6.5's guard k (DECIDED 2026-12-10): the k at which every scored row is placed, stably."""
        sp = dict(spaces)
        X = sp["b"].X.copy()
        X[N // 3:] = np.nan  # b present on the first third only
        sp["b"] = SpaceMatrix(name="b", labels=sp["b"].labels, X=X, features=sp["b"].features)
        nulls = {"a": None, "b": {f: {"means": "undefined", "when": "gate"} for f in sp["b"].features}, "c": None}
        kw = dict(block="T", targets=["c"], target_rows="block", nulls=nulls, n_splits=3)
        top = fit_block(sp, ["a", "b"], fixed_k=500, cap_fixed_k=True, **kw)
        pa = fit_block(sp, ["a", "b"], fixed_k=500, cap_fixed_k=True, fixed_k_rule="place_all", **kw)
        rec = pa.manifest["fixed_k_place_all"]
        assert rec["used"] == pa.k < top.k <= rec["asked"]  # asked: the fold maps' capped k
        assert rec["binding"]["absent"] == ["b"] and rec["rows_no_member"] == 0
        assert {tuple(x["absent"]) for x in rec["patterns"]} == {(), ("b",)}
        t = pa.manifest["per_target"]["c"]
        assert t["placed_share"] == 1.0 and sum(t["scored_per_fold"]) == N
        assert t["covered"] is True and top.manifest["fixed_k_place_all"] is None
        with pytest.raises(SpaceError, match="needs the variance-kept criterion and at least one target"):
            fit_block(sp, ["a", "b"], fixed_k=8, fixed_k_rule="place_all", block="T", nulls=nulls, n_splits=3)

    def test_thin_target_below_the_rows_per_parameter_floor_is_unscoreable(self, spaces):
        sp = dict(spaces)
        X = sp["c"].X.copy()
        X[60:] = np.nan  # c present on 60 rows: ~40 training rows per fold
        sp["c"] = SpaceMatrix(name="c", labels=sp["c"].labels, X=X, features=sp["c"].features)
        nulls = {"a": None, "b": None, "c": {f: {"means": "undefined", "when": "gate"} for f in sp["c"].features}}
        kw = dict(block="T", targets=["c"], target_rows="block", nulls=nulls, n_splits=3)
        thin = fit_block(sp, ["a", "b"], fixed_k=8, **kw)  # 40 < 10 x 9
        t = thin.manifest["per_target"]["c"]
        assert t["covered"] is None and t["var_kept_worst"] is None and t["rows_per_param_floor"] == 10
        assert all(n < 90 for n in t["map_train_rows_per_fold"])
        ok = fit_block(sp, ["a", "b"], fixed_k=8, target_rows_per_param=4, **kw)  # 40 >= 4 x 9
        assert ok.manifest["per_target"]["c"]["covered"] is not None

    def test_fixed_k_above_rank_is_capped_only_when_asked(self, spaces):
        with pytest.raises(SpaceError, match="exceeds"):
            fit_block(spaces, ["c", "r"], block="T", fixed_k=40, **KW)
        fit = fit_block(spaces, ["c", "r"], block="T", fixed_k=40, cap_fixed_k=True, targets=["b"], **KW)
        cap = fit.manifest["fixed_k_capped"]
        assert cap["asked"] == 40 and cap["used"] == fit.k < 40
        assert fit.manifest["per_target"]["b"]["k"] == fit.k

    def test_fixed_k_is_a_diagnostic_and_moves_nothing(self, spaces):
        fit = fit_block(spaces, ["a", "b", "r"], block="T", fixed_k=2, **KW)
        assert fit.k == 2 and fit.members == ["a", "b", "r"]
        assert fit.manifest["auto_attached"] == [] and fit.manifest["binding"] is None
        assert fit.manifest["subsumes_non_deferred"] is False
        assert {r["k"] for r in fit.curve} == {2}


class TestAttach:
    def test_rank_two_binder_moves_out_and_the_block_is_refitted(self, spaces):
        fit = fit_block(spaces, ["a", "b", "c", "r"], block="T", **STEP)
        man = fit.manifest
        assert fit.members == ["a", "b", "c"] and man["members_declared"] == ["a", "b", "c", "r"]
        (mv,) = man["auto_attached"]
        assert mv["member"] == "r" and mv["whitened_rank"] <= AUTO_ATTACH_MAX_RANK and mv["basis"] == "auto"
        assert mv["var_kept"] < VAR_KEPT_FLOOR and mv["k_with"] > mv["k_without"] == fit.k
        assert mv["k_cost"] == mv["k_with"] - mv["k_without"]
        # the net-width rule: the move saved more k than the 3 columns it attaches
        assert mv["width"] == 3 and mv["net_gain"] == mv["k_cost"] - 3 > 0
        w0, w1 = man["k_walks"]
        assert (w0["n_members"], w1["n_members"]) == (4, 3) and w1["kept"] and not w0["kept"]
        assert w0["shipped_width"] == w0["k"] and w1["shipped_width"] == w1["k"] + 3 < w0["shipped_width"]
        assert man["criterion"]["attach_rule"].startswith("least shipped width")
        assert {r["walk"] for r in fit.curve} == {0, 1}
        assert "r" not in fit.map.members and "r" not in man["per_member"]
        # the rows stay those aligned on every declared member
        alone = fit_block(spaces, ["a", "b", "c"], block="T", **STEP)
        assert man["n_rows"] == alone.manifest["n_rows"] and fit.k == alone.k
        assert np.allclose(fit.map.block_components, alone.map.block_components, atol=1e-10)

    def test_a_move_that_does_not_shrink_what_ships_is_considered_not_kept(self, spaces):
        # DECIDED 2026-12-11 (Ben): a move pays only if k falls by more than the
        # columns it attaches. r6 costs what r costs (one step, 8 -> 4) but has 6 columns
        fit = fit_block(spaces, ["a", "b", "c", "r6"], block="T", **STEP)
        man = fit.manifest
        assert "r6" in fit.members and man["auto_attached"] == []
        (nk,) = man["auto_attach_not_kept"]
        assert nk["member"] == "r6" and nk["width"] == 6 and nk["net_gain"] == nk["k_cost"] - 6 <= 0
        assert [w["kept"] for w in man["k_walks"]] == [True, False]
        assert man["binding"]["member"] == "r6" and man["binding"]["material"] is False
        assert man["per_member"]["r6"]["passed_all_folds"] is True

    def test_a_move_that_buys_no_k_is_considered_not_kept(self):
        # DECIDED 2026-11-28 (Ben): keep moves only up to the earliest walk at the lowest k.
        # After r moves (k 3 -> 2), the next binder is a core rank-2 member whose move
        # leaves k at 2: the prototype rule moved it, stripping the block to one member
        rng = np.random.default_rng(5)
        Z = rng.normal(size=(N, 2))
        sp = {"m1": _member("m1", rng, Z, 3, noise=0.01), "m2": _member("m2", rng, Z, 3, noise=0.01),
              "r": _member("r", rng, rng.normal(size=(N, 1)), 3, noise=0.01)}
        fit = fit_block(sp, ["m1", "m2", "r"], block="T", n_splits=3, k_schedule=(1, 2, 3),
                        k_resolution="schedule")
        man = fit.manifest
        assert fit.k == 2 and fit.members == ["m1", "m2"]
        assert [mv["member"] for mv in man["auto_attached"]] == ["r"] and man["auto_attached"][0]["k_cost"] > 0
        (nk,) = man["auto_attach_not_kept"]
        assert nk["member"] in fit.members and nk["k_cost"] == 0 and nk["k_with"] == nk["k_without"] == 2
        assert [w["kept"] for w in man["k_walks"]] == [False, True, False]
        assert man["binding"]["member"] == nk["member"]
        # the per-member record is the kept walk's
        assert all(man["per_member"][m]["passed_all_folds"] for m in fit.members)

    def test_the_refit_reuses_whiteners_exactly(self, spaces):
        train, _ = _folds(N, 3, None, 0)[0]
        with_r = fit_block_map(spaces, ["a", "b", "r"], train)
        reused = fit_block_map(spaces, ["a", "b"], train, whiteners=with_r.whiteners)
        fresh = fit_block_map(spaces, ["a", "b"], train)
        assert np.array_equal(reused.block_components, fresh.block_components)
        assert np.array_equal(reused.block_eigenvalues, fresh.block_eigenvalues)

    def test_higher_rank_binder_stays_with_k_with_and_without_it(self, spaces):
        fit = fit_block(spaces, ["a", "b", "d"], block="T", **KW)
        b = fit.manifest["binding"]
        assert fit.manifest["auto_attached"] == [] and "d" in fit.members
        assert b["member"] == "d" and b["whitened_rank"] > AUTO_ATTACH_MAX_RANK
        assert b["k_with"] == fit.k and b["k_without"] < fit.k and b["var_kept"] < VAR_KEPT_FLOOR
        # d's 8 columns outweigh the k it costs (recorded; a rank >= 3 binder stays either way)
        assert b["width"] == 8 and b["net_gain"] == b["k_with"] - b["k_without"] - 8 and b["material"] is False
        # k_without is read at integer resolution too: one below it fails without d
        worst = pd.DataFrame([r for r in fit.curve if r["status"] == "scored"]).groupby(["k", "member"])["var_kept"].min()
        assert (worst.loc[b["k_without"]].drop("d") >= VAR_KEPT_FLOOR).all()
        assert (worst.loc[b["k_without"] - 1].drop("d") < VAR_KEPT_FLOOR).any()

    def test_binding_record_net_width(self):
        """The record's arithmetic on a hand-made curve: material when k falls by
        more than the member's columns, or when no k passes with it."""
        ok, bad = ({"var_kept": v, "corpus": "all", "fold": 0, "n_rows": 50} for v in (0.9, 0.5))

        def curve(rows):
            return {k: dict(zip(("x", "y"), v)) for k, v in rows.items()}

        wb = curve({8: (bad, bad), 16: (ok, bad), 24: (ok, ok)})
        rank, width = {"x": 5, "y": 3}, {"x": 40, "y": 2}
        read = {}

        def passes(k, who):  # y passes from 20 on, x from 9 on
            read[k] = who
            return all((k >= 20) if m == "y" else (k >= 9) for m in who)

        b = _binding_member(wb, 24, ["x", "y"], VAR_KEPT_FLOOR, rank, width=width, passes=passes)
        assert b["member"] == "y" and b["k_without"] == 9 and set(read) == set(range(9, 10))
        assert b["width"] == 2 and b["net_gain"] == 24 - 9 - 2 and b["material"] is True
        b = _binding_member(wb, 24, ["x", "y"], VAR_KEPT_FLOOR, rank, width={"x": 40, "y": 15})
        assert b["k_without"] == 16 and b["net_gain"] == -7 and b["material"] is False
        b = _binding_member(curve({8: (bad, bad), 16: (ok, bad)}), None, ["x", "y"], VAR_KEPT_FLOOR, rank,
                            width=width)
        assert b["k_with"] is None and b["net_gain"] is None and b["material"] is True

    def test_auto_attach_off_keeps_the_binder(self, spaces):
        fit = fit_block(spaces, ["a", "b", "c", "r"], block="T", auto_attach_max_rank=None, **KW)
        assert "r" in fit.members and fit.manifest["auto_attached"] == []
        assert fit.manifest["binding"]["member"] == "r"

    def test_given_attach_rebuilds_the_moved_block_at_its_k(self, spaces):
        walked = fit_block(spaces, ["a", "b", "c", "r"], block="T", **STEP)
        again = fit_block(spaces, ["a", "b", "c", "r"], block="T", attach=["r"], fixed_k=walked.k, **STEP)
        assert again.members == walked.members and again.manifest["attached_given"] == ["r"]
        assert np.array_equal(again.map.block_components, walked.map.block_components)

    def test_manifest_round_trips(self, spaces, tmp_path):
        fit = fit_block(spaces, ["a", "b", "c", "r"], block="T", corpora=CORPORA, **STEP)
        _, mpath, cpath = save_fit(fit, tmp_path, stem="T")
        back = load_fit(mpath)
        assert back.members == fit.members and back.k == fit.k
        assert back.manifest["auto_attached"][0]["member"] == "r"
        curve = pd.read_csv(cpath)
        assert {"walk", "status", "var_kept", "var_ratio", "criterion"} <= set(curve.columns)


# ---------------------------------------------------------------- CLI

N_STIM, N_BINS = 24, 6


def _table(path, corpus, rng, W, solo):
    rows = []
    for s in range(N_STIM):
        sid = f"ext-{corpus}-{s:03d}"
        for b in range(N_BINS):
            z = rng.normal(size=2)
            for model, w in W.items():
                x = (rng.normal(size=1) @ w if model in solo else z @ w) + 0.02 * rng.normal(size=w.shape[1])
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
def tables(tmp_path):
    rng = np.random.default_rng(0)
    # r: one column of its own; at the steps (2, 4) keeping it costs 2 dimensions, so its move pays
    W = {"a": rng.normal(size=(2, 6)), "b": rng.normal(size=(2, 3)), "r": rng.normal(size=(1, 1))}
    return [_table(tmp_path / f"{c}_audio_frames_features.parquet", c, rng, W, solo={"r"})
            for c in ("librispeech", "musopen")]


ARGS = ["--key", "stimulus_id,time", "--window", "0.5", "--groups-from-label",
        "--k-schedule", "2,4", "--k-resolution", "schedule", "--n-splits", "3"]


class TestCLI:
    def test_default_criterion_scores_per_corpus_and_moves_the_binder(self, tables, tmp_path, capsys):
        out = tmp_path / "space"
        assert main(["space", "fit", "--features", *map(str, tables), "--members", "a,b,r", "--block", "T",
                     *ARGS, "-o", str(out), "--stem", "T"]) == 0
        man = json.loads((out / "T.json").read_text())
        assert man["criterion"]["name"] == "variance_kept"
        assert man["criterion"]["scope"] == "pooled_and_per_corpus"
        assert set(man["criterion"]["corpus_rows"]) == {"librispeech", "musopen"}
        assert [a["member"] for a in man["auto_attached"]] == ["r"] and man["members"] == ["a", "b"]
        assert all(mv["member"] in man["members"] and mv["k_cost"] == 0 for mv in man["auto_attach_not_kept"])
        text = capsys.readouterr().out
        assert "ATTACHED r (rank" in text and "kept " in text

    def test_like_at_its_k_rebuilds_the_moved_block(self, tables, tmp_path):
        out = tmp_path / "space"
        assert main(["space", "fit", "--features", *map(str, tables), "--members", "a,b,r", "--block", "T",
                     *ARGS, "-o", str(out), "--stem", "T"]) == 0
        assert main(["space", "fit", "--like", str(out / "T.json"), "-o", str(out), "--stem", "T2"]) == 0
        a, b = (json.loads((out / f"{s}.json").read_text()) for s in ("T", "T2"))
        assert b["members"] == a["members"] and b["k"] == a["k"] and b["n_rows"] == a["n_rows"]
        assert b["attached_given"] == ["r"] and b["like"]["attached"] == ["r"]
        assert b["criterion"]["name"] == "variance_kept"
        wa, wb = (np.load(out / f"{s}.npz") for s in ("T", "T2"))
        assert np.array_equal(wa["block_components"], wb["block_components"])
        # a walk re-derives the move from the declared members
        assert main(["space", "fit", "--like", str(out / "T.json"), "--k-schedule", "2,4", "-o", str(out),
                     "--stem", "T3"]) == 0
        c = json.loads((out / "T3.json").read_text())
        assert c["attached_given"] == [] and [x["member"] for x in c["auto_attached"]] == ["r"]
        assert c["criterion"]["k_resolution"] == a["criterion"]["k_resolution"] == "schedule"

    def test_like_rewalks_at_the_sources_resolution(self, tables, tmp_path):
        out = tmp_path / "space"
        assert main(["space", "fit", "--features", *map(str, tables), "--members", "a,b", "--block", "T",
                     *ARGS, "--k-resolution", "integer", "-o", str(out), "--stem", "T"]) == 0
        a = json.loads((out / "T.json").read_text())
        assert a["criterion"]["k_resolution"] == "integer"
        assert main(["space", "fit", "--like", str(out / "T.json"), "--k-schedule", "1,4", "-o", str(out),
                     "--stem", "T2"]) == 0
        assert json.loads((out / "T2.json").read_text())["criterion"]["k_resolution"] == "integer"
        # a source from before space schema 1.27 walked to a schedule step, and a re-walk does too
        old = dict(a, criterion={k: v for k, v in a["criterion"].items() if k != "k_resolution"})
        (out / "OLD.json").write_text(json.dumps(old))
        (out / "OLD.npz").write_bytes((out / "T.npz").read_bytes())
        assert main(["space", "fit", "--like", str(out / "OLD.json"), "--k-schedule", "1,4", "-o", str(out),
                     "--stem", "T3"]) == 0
        d = json.loads((out / "T3.json").read_text())
        assert d["criterion"]["k_resolution"] == "schedule" and d["k"] in (1, 4)

    def test_ridge_source_keeps_ridge_and_switching_walks(self, tables, tmp_path):
        out = tmp_path / "space"
        assert main(["space", "fit", "--features", *map(str, tables), "--members", "a,b", "--block", "T",
                     *ARGS, "--criterion", "ridge", "--n-perm", "150", "--k-nn", "10", "--eval-n", "0",
                     "-o", str(out), "--stem", "R"]) == 0
        r = json.loads((out / "R.json").read_text())
        assert r["criterion"]["name"] == "ridge" and "r2_per_fold" in r["per_member"]["a"]
        assert main(["space", "fit", "--like", str(out / "R.json"), "-o", str(out), "--stem", "R2"]) == 0
        assert json.loads((out / "R2.json").read_text())["criterion"]["name"] == "ridge"
        assert main(["space", "fit", "--like", str(out / "R.json"), "--criterion", "variance_kept",
                     "-o", str(out), "--stem", "V"]) == 0
        v = json.loads((out / "V.json").read_text())
        assert v["criterion"]["name"] == "variance_kept" and v["fixed_k"] is None
        assert v["like"]["source_criterion"] == "ridge" and v["k_walks"]

    def test_leave_out_and_drop_members_score_the_left_out(self, tables, tmp_path, capsys):
        out = tmp_path / "space"
        assert main(["space", "fit", "--features", *map(str, tables), "--members", "a,b,r", "--block", "T",
                     *ARGS, "-o", str(out), "--stem", "T"]) == 0
        base = json.loads((out / "T.json").read_text())
        # LOMO: b left out of the block, scored at the base k (r stays attached, as the source moved it)
        assert main(["space", "fit", "--like", str(out / "T.json"), "--leave-out", "b", "--target-rows", "block",
                     "--cap-k-at-rank", "-o", str(out), "--stem", "L_b"]) == 0
        lo = json.loads((out / "L_b.json").read_text())
        assert lo["members"] == ["a"] and lo["outside_targets"] == ["b"] and lo["like"]["left_out"] == ["b"]
        assert lo["per_target"]["b"]["covered"] is not None
        assert lo["per_target"]["b"]["k"] == lo["k"] <= base["k"]
        # the guard's form: drop a without scoring it, score b
        assert main(["space", "fit", "--like", str(out / "T.json"), "--leave-out", "b", "--drop-members", "r",
                     "--target-rows", "block", "--cap-k-at-rank", "-o", str(out), "--stem", "G_b"]) == 0
        g = json.loads((out / "G_b.json").read_text())
        assert g["outside_targets"] == ["b"] and g["like"]["dropped"] == ["r"] and "r" not in g["members"]
        capsys.readouterr()
        assert main(["space", "fit", "--features", *map(str, tables), "--members", "a", "--drop-members", "b",
                     "--block", "T", *ARGS, "-o", str(out)]) != 0
        assert "--drop-members" in capsys.readouterr().err

    def test_per_corpus_flag_is_the_ridge_criterions(self, tables, tmp_path, capsys):
        assert main(["space", "fit", "--features", *map(str, tables), "--members", "a,b", "--block", "T",
                     *ARGS, "--per-corpus", "-o", str(tmp_path)]) != 0
        assert "ridge criterion" in capsys.readouterr().err
