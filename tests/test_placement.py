"""The placement contract by gate class (psytwill-space 0.3.0 rule 5.4).

What these pin: gate classes come from declared gates closed under
`implies` (never from data); k' by bisection equals a linear scan and the
existence k' is where least squares really stops placing; a complete class
keeps its k at cond 1; what a class keeps at k' is rule 5.1's estimator on
masked, re-placed held-out rows; the census counts every fit row once and
lists undeclared patterns; the battery's gate declarations are consistent.
"""

import json

import numpy as np
import pytest

from psytwill.battery import BATTERY, CANDIDATES, GATES, SPLIT_MEMBER_GATES, Gate, _gate_order, to_records
from psytwill.exceptions import BatteryError, SpaceError
from psytwill.placement import (
    STABLE_COND_MAX,
    _cond,
    _column_mask,
    gate_classes,
    k_prime,
    placement_contract,
)
from psytwill.space import (
    MEMBER_SPLITS,
    _folds,
    _held_out,
    fit_block,
    fit_block_map,
    load_fit,
    member_present,
    save_fit,
)
from psytwill.store import SpaceMatrix

N, LATENT = 600, 6

TABLE = {
    "g1": Gate("g1", "first detector"),
    "g2": Gate("g2", "second detector", implies=("g1",)),
    "h": Gate("h", "a free detector"),
}


def _member(name, rng, Z, dim, noise=0.05):
    W = rng.normal(size=(Z.shape[1], dim))
    X = Z @ W + noise * rng.normal(size=(Z.shape[0], dim))
    return SpaceMatrix(name=name, labels=[f"s{i:04d}" for i in range(Z.shape[0])],
                       X=X, features=[f"{name}_{j:03d}" for j in range(dim)])


def _undefined():
    return {"means": "undefined", "when": "gate off"}


@pytest.fixture
def gated():
    """a ungated; b off where g1 is off (1/3 of rows); c off where g2 is off (g2 => g1)."""
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(N, LATENT))
    sp = {"a": _member("a", rng, Z, 10), "b": _member("b", rng, Z, 6), "c": _member("c", rng, Z, 5)}
    g1 = np.arange(N) % 3 != 0
    g2 = g1 & (np.arange(N) % 3 != 1)
    for m, on in (("b", g1), ("c", g2)):
        sp[m].X[~on] = np.nan
    nulls = {"a": {}, "b": {f: _undefined() for f in sp["b"].features},
             "c": {f: _undefined() for f in sp["c"].features}}
    return sp, nulls


GATES_GIVEN = {"a": (), "b": ("g1",), "c": ("g2",)}


class TestGateClasses:
    def test_classes_are_closed_under_implies(self, monkeypatch):
        import psytwill.battery as battery

        monkeypatch.setattr(battery, "GATES", TABLE)
        got = gate_classes(["a", "b", "c", "d"], {"a": (), "b": ("g1",), "c": ("g2",), "d": ("h",)}, TABLE)
        by = {c.name: c for c in got}
        # g2 without g1 is not closed, so no class has c without b
        assert all(not ("c" in c.present and "b" not in c.present) for c in got)
        assert set(by) == {"ungated", "g1", "g2", "h", "g1+h", "complete"}
        assert by["ungated"].present == ("a",)
        assert by["g2"].present == ("a", "b", "c") and by["g2"].gates == ("g1", "g2")
        assert by["complete"].absent == ()

    def test_a_block_without_gated_members_has_one_class(self):
        (c,) = gate_classes(["x", "y"], {"x": (), "y": ()}, TABLE)
        assert c.name == "complete" and c.present == ("x", "y")

    def test_classes_with_the_same_members_are_one(self):
        # h is carried by no member here, so it never changes who is present
        got = gate_classes(["a", "b"], {"a": (), "b": ("g2",)}, TABLE)
        assert [c.name for c in got] == ["ungated", "complete"]

    def test_unknown_gate_is_refused(self):
        with pytest.raises(SpaceError, match="unknown gate"):
            gate_classes(["a"], {"a": ("nope",)}, TABLE)

    def test_battery_a_chain_reproduces_the_scoping_any_audio_class(self):
        A = ["ebind_audio", "clap", "egemaps", "timbre", "conversation", "psychoacoustic", "onsets",
             "speech_rate", "speech_emotion", "tonal", "rhythm", "pitch", "music_emotion", "loudness", "speech"]
        by = {c.name: c for c in gate_classes(A)}
        ungated9 = {"ebind_audio", "clap", "timbre", "onsets", "tonal", "rhythm", "music_emotion",
                    "loudness", "speech"}  # the scoping prototype's "any audio" list
        assert set(by["not_silent+chroma"].present) == ungated9
        assert set(by["sone"].present) == ungated9 | {"psychoacoustic"}
        assert set(by["voiced"].present) == ungated9 | {"psychoacoustic", "pitch"}
        assert by["complete"].absent == ()

    def test_battery_a_declares_the_emitted_voicing_splits(self):
        # 2026-11-28 audit: pYIN can be unvoiced where speech passes, and egemaps' openSMILE voicing is
        # its own detector, so pitch-only and egemaps-only absences are declared classes
        A = ["ebind_audio", "clap", "egemaps", "timbre", "conversation", "psychoacoustic", "onsets",
             "speech_rate", "speech_emotion", "tonal", "rhythm", "pitch", "music_emotion", "loudness", "speech"]
        absents = {c.absent for c in gate_classes(A)}
        assert ("pitch",) in absents and ("egemaps",) in absents and ("egemaps", "pitch") in absents


class TestKPrime:
    @pytest.fixture
    def bm(self):
        rng = np.random.default_rng(2)
        Z = rng.normal(size=(800, 12))
        sp = {m: _member(m, rng, Z, d) for m, d in (("a", 8), ("b", 6), ("c", 4))}
        return fit_block_map(sp, ["a", "b", "c"], np.arange(800))

    def test_complete_pattern_keeps_k_at_cond_one(self, bm):
        got = k_prime(bm, ["a", "b", "c"], 10)
        assert got["k_prime_stable"] == got["k_prime_exists"] == 10
        assert got["cond_at_k"] == pytest.approx(1.0)

    def test_bisection_equals_a_linear_scan(self, bm):
        for present in (["a"], ["b"], ["a", "c"], ["b", "c"]):
            k = bm.k_max
            rank_sum = sum(bm.whiteners[m].rank for m in present)
            Vp = bm.block_components[:k].T[_column_mask(bm, present)]
            # while V[present, :j] is tall (j <= rank sum) cond is non-decreasing in j;
            # past it the solve does not exist and cond means nothing
            conds = [_cond(Vp[:, :j]) for j in range(1, min(k, rank_sum) + 1)]
            assert all(np.diff(conds) >= -1e-9)
            want = max([j for j, c in enumerate(conds, 1) if c <= STABLE_COND_MAX], default=0)
            got = k_prime(bm, present, k)
            assert got["k_prime_stable"] == want
            assert got["k_prime_exists"] <= rank_sum

    def test_existence_matches_where_least_squares_stops_placing(self, bm):
        rng = np.random.default_rng(3)
        rows = rng.normal(size=(5, sum(bm.whiteners[m].rank for m in bm.members)))
        mask = _column_mask(bm, ["b"])
        rows[:, ~mask] = np.nan
        ke = k_prime(bm, ["b"])["k_prime_exists"]
        assert np.isfinite(bm.scores_from_concat(rows, ke)).all()
        if ke < bm.k_max:
            assert np.isnan(bm.scores_from_concat(rows, ke + 1)).all()

    def test_cond_max_moves_only_the_stable_leg(self, bm):
        lo, hi = k_prime(bm, ["a"], cond_max=1.5), k_prime(bm, ["a"], cond_max=50.0)
        assert lo["k_prime_stable"] <= hi["k_prime_stable"] <= hi["k_prime_exists"] == lo["k_prime_exists"]


class TestFit:
    @pytest.fixture(autouse=True)
    def toy_gates(self, monkeypatch):
        import psytwill.battery as battery

        monkeypatch.setattr(battery, "GATES", TABLE)

    def test_manifest_carries_the_contract(self, gated, tmp_path):
        sp, nulls = gated
        fit = fit_block(sp, ["a", "b", "c"], block="T", nulls=nulls, n_splits=3, k_schedule=(2, 4, 8),
                        member_gates=GATES_GIVEN)
        pl = fit.manifest["placement"]
        assert pl["gates_source"] == "given" and pl["cond_max"] == STABLE_COND_MAX
        names = [c["name"] for c in pl["classes"]]
        assert names[-1] == "complete"
        comp = pl["classes"][-1]
        assert comp["k_prime_stable"] == fit.k and comp["cond_at_k"] == pytest.approx(1.0)
        for c in pl["classes"]:
            assert c["k_prime_stable"] <= c["k_prime_exists"] <= fit.k
            assert set(c["keeps"]) == set(c["present"])
        # the census counts every fit row once, all in declared classes here
        cen = pl["census"]
        assert sum(v["n_rows"] for v in cen["classes"].values()) == cen["n_rows"] == fit.manifest["n_rows"]
        assert cen["undeclared"] == [] and cen["classes"]["ungated"]["n_rows"] == N // 3
        # json-safe, and it survives a save / load
        json.dumps(pl, allow_nan=False)
        _, man, _ = save_fit(fit, tmp_path)
        assert load_fit(man).manifest["placement"] == json.loads(json.dumps(pl))

    def test_complete_class_keeps_what_the_coverage_leg_scores(self, gated):
        sp, nulls = gated
        fit = fit_block(sp, ["a", "b", "c"], block="T", nulls=nulls, n_splits=3, k_schedule=(2, 4, 8),
                        member_gates=GATES_GIVEN)
        comp = fit.manifest["placement"]["classes"][-1]
        # c is present only on rows with every member present, so the complete
        # class scores c on exactly the coverage leg's rows (b and a also on others)
        for m in ("c",):
            assert comp["keeps"][m]["var_kept_worst"] == pytest.approx(
                fit.manifest["per_member"][m]["var_kept_worst"], abs=1e-12)

    def test_keeps_masks_the_absent_members_and_replaces(self, gated):
        sp, nulls = gated
        fit = fit_block(sp, ["a", "b", "c"], block="T", nulls=nulls, n_splits=3, k_schedule=(2, 4, 8),
                        member_gates=GATES_GIVEN)
        cls = next(c for c in fit.manifest["placement"]["classes"] if c["name"] == "ungated")
        kp = cls["k_prime_stable"]
        assert kp >= 1
        # independent: fold 0's held-out rows where `a` is present, b and c hidden, placed at k'
        aligned, _ = fit.aligned(sp)
        folds = _folds(N, 3, None, 0)
        members = fit.members
        train, test = folds[0]
        fm = fit_block_map(aligned, members, train)
        W = fm.concat(aligned, test)
        o = fm.whiteners["a"].rank
        W[:, o:] = np.nan
        S = fm.scores_from_concat(W, kp)
        pres = member_present(aligned["a"])[test] & np.isfinite(S).all(axis=1)
        own = 1.0 / np.asarray(fm.whiteners["a"].scales)
        T = (W[pres, :o] - fm.block_mean[:o]) * own
        Y = (S[pres] @ fm.block_components[:kp, :o]) * own
        want = 1.0 - ((T - Y) ** 2).sum() / (T ** 2).sum()
        assert cls["keeps"]["a"]["var_kept_per_fold"][0] == pytest.approx(want, abs=1e-10)

    def test_an_undeclared_pattern_is_listed_with_its_k_prime(self, gated):
        sp, nulls = gated
        # declare c ungated: rows without c (but with b) are then no declared class
        fit = fit_block(sp, ["a", "b", "c"], block="T", nulls=nulls, n_splits=3, k_schedule=(2, 4, 8),
                        member_gates={"a": (), "b": ("g1",), "c": ()})
        cen = fit.manifest["placement"]["census"]
        # the declared classes are {a, c} and {a, b, c}; rows with a alone or
        # a + b are neither
        got = {tuple(x["absent"]): x for x in cen["undeclared"]}
        assert set(got) == {("b", "c"), ("c",)}
        assert all(x["n_rows"] == N // 3 and x["k_prime_stable"] >= 1 for x in got.values())
        assert cen["n_rows_undeclared"] == 2 * N // 3

    def test_census_per_corpus(self, gated):
        sp, nulls = gated
        corpora = ["x"] * (N // 2) + ["y"] * (N // 2)
        fit = fit_block(sp, ["a", "b", "c"], block="T", nulls=nulls, n_splits=3, k_schedule=(2, 4, 8),
                        member_gates=GATES_GIVEN, corpora=corpora)
        cen = fit.manifest["placement"]["census"]
        assert cen["corpora"] == ["x", "y"]
        for v in cen["classes"].values():
            assert sum(v["per_corpus"].values()) == v["n_rows"]

    def test_ridge_fit_writes_the_data_free_contract_only(self, gated):
        sp, nulls = gated
        fit = fit_block(sp, ["a", "b", "c"], block="T", nulls=nulls, n_splits=3, k_schedule=(2, 4),
                        member_gates=GATES_GIVEN, criterion="ridge", n_perm=100, eval_n=None)
        pl = fit.manifest["placement"]
        assert pl["classes"] and all("keeps" not in c for c in pl["classes"])

    def test_recomputed_from_a_saved_map(self, gated, tmp_path):
        sp, nulls = gated
        fit = fit_block(sp, ["a", "b", "c"], block="T", nulls=nulls, n_splits=3, k_schedule=(2, 4, 8),
                        member_gates=GATES_GIVEN)
        _, man, _ = save_fit(fit, tmp_path)
        again = placement_contract(load_fit(man).map, fit.k, gates=GATES_GIVEN)
        for a, b in zip(again["classes"], fit.manifest["placement"]["classes"]):
            assert a["k_prime_stable"] == b["k_prime_stable"] and a["present"] == b["present"]


class TestBatteryGates:
    def test_every_gate_is_used_and_every_model_gate_is_known(self):
        used = {g for m in [*BATTERY.values(), *CANDIDATES.values()] for g in m.gates} | {g for v in SPLIT_MEMBER_GATES.values() for g in v}
        assert used <= set(GATES)
        implied = {h for g in GATES.values() for h in g.implies}
        assert set(GATES) <= used | implied

    def test_split_member_gates_name_the_split_members(self):
        splits = {m for parts in MEMBER_SPLITS.values() for m in parts}
        assert set(SPLIT_MEMBER_GATES) == splits

    def test_records_carry_gates(self):
        recs = {r["model"]: r for r in to_records()}
        assert recs["pitch"]["gates"] == ["voiced"] and recs["clap"]["gates"] == []

    def test_a_cycle_is_refused(self):
        with pytest.raises(BatteryError, match="cycle"):
            _gate_order({"x": Gate("x", "d", implies=("y",)), "y": Gate("y", "d", implies=("x",))})


def test_k_prime_at_k_zero_is_json_safe_and_negative_k_is_refused():
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(200, 3))
    sp = {"a": _member("a", rng, Z, 6), "b": _member("b", rng, Z, 5)}
    bm = fit_block_map(sp, ["a", "b"], np.arange(200))
    kp = k_prime(bm, ["a"], k=0)
    assert kp["k_prime_exists"] == 0 and kp["cond_at_k"] is None
    json.dumps(kp, allow_nan=False)
    with pytest.raises(SpaceError, match="k"):
        k_prime(bm, ["a"], k=-1)


def _small_map():
    rng = np.random.default_rng(4)
    Z = rng.normal(size=(200, 3))
    sp = {"a": _member("a", rng, Z, 6), "b": _member("b", rng, Z, 5)}
    return fit_block_map(sp, ["a", "b"], np.arange(200))


def test_a_custom_gate_table_is_not_stamped_with_the_battery_version():
    bm = _small_map()
    pc = placement_contract(bm, gate_table=TABLE)
    assert pc["battery_version"] is None
    assert placement_contract(bm)["battery_version"] is not None
    # the battery's own table, passed explicitly, is still the battery's
    assert placement_contract(bm, gate_table=GATES)["battery_version"] is not None


def test_a_cyclic_custom_gate_table_is_refused():
    cyc = {"x": Gate("x", "one", implies=("y",)), "y": Gate("y", "two", implies=("x",))}
    with pytest.raises(SpaceError, match="cycle"):
        gate_classes(["a", "b"], {"a": (), "b": ("x",)}, cyc)


def test_row_census_refuses_corpora_of_the_wrong_length():
    from psytwill.placement import row_census

    bm = _small_map()
    pc = placement_contract(bm, gates={"a": (), "b": ()})
    present = {"a": np.ones(10, bool), "b": np.ones(10, bool)}
    with pytest.raises(SpaceError, match="corpora"):
        row_census(pc, bm, 2, present, ["c1", "c2"] * 4)


def _thin_slice_map(eps):
    """Two rank-2 members; a holds only ``eps`` of the first component (V has orthonormal columns)."""
    from types import SimpleNamespace

    from psytwill.space import BlockMap

    comps = np.array([[eps, 0.0, np.sqrt(1.0 - eps ** 2), 0.0],
                      [0.0, 1.0, 0.0, 0.0]])
    return BlockMap(members=["a", "b"], whiteners={m: SimpleNamespace(rank=2) for m in ("a", "b")},
                    block_mean=np.zeros(4), block_components=comps, block_eigenvalues=np.array([2.0, 1.0]),
                    block_cov="pairwise")


class TestAbsoluteGate:
    """Existence and stability read V's singular values absolutely: V has
    orthonormal columns, so sigma_max(V[present, :j]) <= 1 and 1/sigma_min is
    the least-squares solve's error amplification even where the slice's own
    sigma_max / sigma_min is ~1 (one column, or uniformly small values)."""

    def test_a_vanishing_single_column_slice_does_not_exist(self):
        kp = k_prime(_thin_slice_map(1e-12), ["a"], 1)
        assert kp["k_prime_exists"] == 0 and kp["k_prime_stable"] == 0
        assert kp["cond_at_k"] is None

    def test_a_small_single_column_slice_exists_but_is_unstable(self):
        kp = k_prime(_thin_slice_map(1e-3), ["a"], 1)
        assert kp["k_prime_exists"] == 1 and kp["k_prime_stable"] == 0
        assert kp["cond_at_k"] == pytest.approx(1e3)

    def test_cond_is_the_larger_of_the_ratio_and_one_over_sigma_min(self):
        Vp = np.array([[0.5, 0.0], [0.0, 0.25], [0.0, 0.0]])
        assert _cond(Vp) == pytest.approx(4.0)  # 1/0.25 beats 0.5/0.25
        assert _cond(np.eye(3)[:, :2]) == pytest.approx(1.0)

    def test_scores_from_concat_leaves_a_vanishing_slice_unplaced(self):
        row = np.array([[1.0, 0.5, np.nan, np.nan]])  # b absent
        assert np.isnan(_thin_slice_map(1e-12).scores_from_concat(row, 1)).all()
        got = _thin_slice_map(1e-3).scores_from_concat(row, 1)
        np.testing.assert_allclose(got, [[1e3]])  # exists: placed, however unstable


@pytest.mark.parametrize("weights", [None, "equal"])
def test_class_keeps_on_shared_held_out_rows_equals_its_own_concatenation(gated, monkeypatch, weights):
    """fit_block concatenates each fold once for every class; the keeps equal class_keeps' own per-class reads."""
    import psytwill.battery as battery
    import psytwill.placement as placement

    monkeypatch.setattr(battery, "GATES", TABLE)
    sp, nulls = gated
    real, calls = placement.class_keeps, []

    def checked(fold_maps, aligned, folds, present, corpora, cls, **kw):
        got = real(fold_maps, aligned, folds, present, corpora, cls, **kw)
        assert kw.get("held") is not None
        kw.pop("held")
        assert got == real(fold_maps, aligned, folds, present, corpora, cls, **kw)  # exact, not approx
        calls.append(cls["name"])
        return got

    monkeypatch.setattr(placement, "class_keeps", checked)
    corpora = np.where(np.arange(N) < N // 2, "c1", "c2")
    fit_block(sp, ["a", "b", "c"], block="T", nulls=nulls, n_splits=3, k_schedule=(2, 4, 8),
              member_gates=GATES_GIVEN, corpora=corpora, corpus_weights=weights)
    assert len(calls) == len(set(calls)) >= 3


class TestNoneClass:
    """Rows with no member present: a declared class (`none`, k' 0) when every member is gated."""

    def _census(self, gates, corpora=None):
        from psytwill.placement import row_census

        bm = _small_map()
        pc = placement_contract(bm, gates=gates, gate_table=TABLE)
        on = np.arange(10) % 5 != 0  # rows 0 and 5: no member present
        present = {"a": on, "b": on & (np.arange(10) % 2 == 0)}
        return pc, row_census(pc, bm, 2, present, corpora)

    def test_every_member_gated(self):
        from psytwill.placement import NONE_CLASS, none_declared

        pc, cen = self._census({"a": ("g1",), "b": ("g2",)}, ["x"] * 5 + ["y"] * 5)
        assert none_declared(pc) and NONE_CLASS not in [c["name"] for c in pc["classes"]]
        assert cen["classes"][NONE_CLASS]["n_rows"] == 2
        assert cen["classes"][NONE_CLASS]["per_corpus"] == {"x": 1, "y": 1}
        assert cen["classes"][NONE_CLASS]["share"] == pytest.approx(.2)
        assert cen["undeclared"] == [] and cen["n_rows_undeclared"] == 0
        assert sum(v["n_rows"] for v in cen["classes"].values()) == cen["n_rows"] == 10

    def test_an_ungated_member_keeps_the_all_absent_pattern_undeclared(self):
        from psytwill.placement import NONE_CLASS, none_declared

        pc, cen = self._census({"a": (), "b": ("g1",)})
        assert not none_declared(pc) and NONE_CLASS not in cen["classes"]
        assert [(u["absent"], u["n_rows"], u["k_prime_stable"]) for u in cen["undeclared"]] == [(["a", "b"], 2, None)]

    def test_pattern_name(self):
        from psytwill.placement import _pattern_name

        gated = {"member_gates": {"a": ["g1"], "b": ["g2"]}, "classes": []}
        assert _pattern_name(gated, [], ["a", "b"]) == "none"
        assert _pattern_name({**gated, "member_gates": {"a": [], "b": ["g2"]}}, [], ["a", "b"]) == "undeclared"
        assert _pattern_name(None, [], ["a", "b"]) == "undeclared"
