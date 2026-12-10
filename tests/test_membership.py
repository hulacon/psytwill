"""The membership pass (psytwill-space 0.3.0 rules 6.1-6.10).

What these pin:
- the prereg is read strictly, and a candidate declares rule 6.10's fields;
- `plan` writes one leave-one-out fit per incumbent, one guard per nameable
  incumbent with a nameable rest, and one coverage fit per candidate, all at
  the base block's k;
- `decide` applies rule 6.2's order. Covered members that the guard does not
  protect go to the external rescue; pruned nameable members keep a
  glossary label; candidates need V0, no coverage and a gap gain; the prune
  set is checked jointly (the 0.2.x precedent);
- nothing is decided while evidence or fits are missing, and the prereg
  cannot change after `plan`.
"""

import json
import shlex
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from psytwill.cli import main
from psytwill.exceptions import SpaceError
from psytwill.membership import (
    brain_target_verdict,
    decide,
    gap_verdict,
    holm,
    load_prereg,
    plan,
    rescue_verdict,
    validity_verdict,
)


class TestRules:
    def test_holm(self):
        assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
        assert holm([0.5]) == [0.5]

    def test_validity_needs_one_column_past_holm_item_level_and_beyond_nearest(self):
        ev = {"candidate": "x", "columns": [
            {"column": "c0", "p_perm": 0.001, "item_level": True, "beyond_nearest": True},
            {"column": "c1", "p_perm": 0.001, "item_level": False, "beyond_nearest": True},
            {"column": "c2", "p_perm": 0.02, "item_level": True, "beyond_nearest": True}]}
        v = validity_verdict(ev, 0.01)
        assert v["passed"] and v["passing_columns"] == ["c0"]  # c2: Holm keeps .02 (rank 3, x 1) > .01
        assert not validity_verdict({**ev, "columns": ev["columns"][1:]}, 0.01)["passed"]

    def test_gap_needs_a_positive_gain_past_holm(self):
        ev = {"candidate": "x", "register": "dev_rows",
              "targets": [{"target": "t0", "p": 0.01, "gain": 0.01}, {"target": "t1", "p": 0.001, "gain": -0.1}]}
        v = gap_verdict(ev, 0.05)
        assert v["passed"] and v["passing_targets"] == ["t0"]

    def test_rescue_share_and_median(self):
        rule = {"holm_alpha": 0.025, "min_subject_share": 2 / 3, "min_median_delta_r2": 0.002}
        subs = [{"subject": s, "p_values": p, "delta_r2": d} for s, p, d in
                (("1", [0.001, 0.5], 0.004), ("2", [0.01, 0.2], 0.003), ("3", [0.3, 0.4], 0.0))]
        v = rescue_verdict({"member": "m", "subjects": subs}, rule)
        assert v["subject_share"] == pytest.approx(2 / 3) and v["median_delta_r2"] == 0.003 and v["passed"]
        subs[1]["p_values"] = [0.02, 0.02]  # Holm: .04 -> subject 2 fails
        assert not rescue_verdict({"member": "m", "subjects": subs}, rule)["passed"]


    def test_validity_max_t_is_not_holmed_again_and_must_match_the_prereg(self):
        cols = [{"column": f"c{i}", "p_perm": 0.004, "item_level": True, "beyond_nearest": True} for i in range(5)]
        ev = {"candidate": "x", "adjustment": "max_t", "columns": cols}
        v = validity_verdict(ev, 0.01, "max_t")
        assert v["passed"] and len(v["passing_columns"]) == 5 and v["adjusted_p"]["c0"] == 0.004
        with pytest.raises(SpaceError, match="prereg fixed 'holm'"):
            validity_verdict(ev, 0.01, "holm")
        # Holm on the same raw p: .004 x 5 = .02 > .01
        assert not validity_verdict({**ev, "adjustment": None}, 0.01, "holm")["passed"]

    def test_brain_form_needs_share_and_floor_in_one_target(self):
        sub = lambda p, d: [{"subject": s, "p": p, "delta_r2": d} for s in ("1", "2", "3")]  # noqa: E731
        # noise: every p passes Holm, but the gain is a third of the floor (0.2.x 11-13)
        noise = [{"target": "MT+", "subjects": sub(0.001, 0.0006)}, {"target": "Dorsal", "subjects": sub(0.5, 0.0)}]
        assert not brain_target_verdict(noise, 0.025, 2 / 3, 0.002)["passed"]
        # share in one target, floor in another: no target has both
        split = [{"target": "MT+", "subjects": sub(0.001, 0.0005)}, {"target": "Dorsal", "subjects": sub(0.5, 0.01)}]
        assert not brain_target_verdict(split, 0.025, 2 / 3, 0.002)["passed"]
        ok = [{"target": "MT+", "subjects": sub(0.001, 0.004)}, {"target": "Dorsal", "subjects": sub(0.5, 0.0)}]
        v = gap_verdict({"candidate": "x", "form": "brain", "targets": ok}, 0.05, "brain")
        assert v["passed"] and v["passing_targets"] == ["MT+"]
        with pytest.raises(SpaceError, match="declared 'feature'"):
            gap_verdict({"candidate": "x", "form": "brain", "targets": ok}, 0.05, "feature")
        assert rescue_verdict({"member": "m", "targets": ok},
                              {"holm_alpha": 0.025, "min_subject_share": 2 / 3, "min_median_delta_r2": 0.002})["passed"]
        with pytest.raises(SpaceError, match="every target needs every subject"):
            brain_target_verdict([ok[0], {"target": "Dorsal", "subjects": sub(0.5, 0.0)[:2]}], 0.025, 2 / 3, 0.002)


# --- end to end -------------------------------------------------------------

N_STIM, N_BINS = 30, 8


def _table(path, rng, models, latent):
    rows = []
    for s in range(N_STIM):
        for b in range(N_BINS):
            z = {name: rng.normal(size=d) for name, d in latent.items()}
            for model, (lat, W) in models.items():
                x = z[lat] @ W + 0.05 * rng.normal(size=W.shape[1])
                for j, v in enumerate(x):
                    rows.append((f"ext-musopen-{s:03d}", 0.25 + 0.5 * b, model, f"{model}_{j:02d}", float(v)))
    df = pd.DataFrame(rows, columns=["stimulus_id", "time", "model", "feature", "value"])
    df["value_str"] = pd.Series([None] * len(df), dtype="string")
    df["modality"], df["extractor"], df["extractor_version"] = "audio", "testx", "0.0"
    df.to_parquet(path, index=False)
    return path


@pytest.fixture
def world(tmp_path):
    """a, b, c share latent z (each covered by the other two); d is on its own latent;
    candidate e is on z (covered), candidate f on its own latent (not covered)."""
    pytest.importorskip("pyarrow")
    rng = np.random.default_rng(4)
    W = lambda r, c: rng.normal(size=(r, c))  # noqa: E731
    models = {"a": ("z", W(2, 6)), "b": ("z", W(2, 4)), "c": ("z", W(2, 4)), "d": ("u", W(3, 5)),
              "e": ("z", W(2, 3)), "f": ("v", W(3, 4))}
    # one draw of the latents feeds every model: build rows once, split tables after
    path = _table(tmp_path / "all.parquet", rng, models, {"z": 2, "u": 3, "v": 3})
    df = pd.read_parquet(path)
    base_t, cand_t = tmp_path / "corp_audio_frames_features.parquet", tmp_path / "cand_audio_frames_features.parquet"
    df[df.model.isin(list("abcd"))].to_parquet(base_t, index=False)
    df[df.model.isin(list("ef"))].to_parquet(cand_t, index=False)
    out = tmp_path / "space"
    assert main(["space", "fit", "--features", str(base_t), "--members", "a,b,c,d", "--block", "T",
                 "--key", "stimulus_id,time", "--window", "0.5", "--groups-from-label", "--k-schedule", "2,4,6",
                 "--n-splits", "3", "-o", str(out), "--stem", "T"]) == 0
    return tmp_path, out / "T.json", cand_t


def _prereg(tmp, base, cand_t, *, nameable=("b", "c", "d"), rescue=True):
    cand = lambda n: f"""  # noqa: E731
[[candidate]]
name = "{n}"
construct = "test construct {n}"
grain = "frame"
window = 0.5
columns = ["{n}_00"]
validity_reference = "a reference"
gap = {{ name = "gap {n}", register = "dev_rows" }}
gates = []
interpretability = "nameable"
features = ["{cand_t}"]
"""
    text = f"""
[pass]
name = "test-0.3.0"
block = "T"
base = "{base}"
out = "{tmp / 'pass'}"

[nameable]
source = "declared"
members = {json.dumps(list(nameable))}

[rescue]
available = {str(rescue).lower()}

[[attached]]
member = "e"
basis = "decided"
note = "declined, kept beside the block"
""" + cand("e") + cand("f")
    p = tmp / "prereg.toml"
    p.write_text(text)
    return p


def _run(lines_file):
    for line in Path(lines_file).read_text().splitlines():
        argv = shlex.split(line)[1:]
        assert main(argv) == 0, line


def _evidence(tmp, *, rescue_pass):
    ev = tmp / "pass" / "evidence"
    for sub in ("validity", "gap", "rescue"):
        (ev / sub).mkdir(parents=True, exist_ok=True)
    for n in ("e", "f"):
        (ev / "validity" / f"{n}.json").write_text(json.dumps({"kind": "validity", "candidate": n, "columns": [
            {"column": f"{n}_00", "p_perm": 0.001, "item_level": True, "beyond_nearest": True}]}))
        (ev / "gap" / f"{n}.json").write_text(json.dumps({"kind": "gap", "candidate": n, "register": "dev_rows",
                                                         "targets": [{"target": "t", "p": 0.001, "gain": 0.02}]}))
    for m, ok in rescue_pass.items():
        subs = [{"subject": s, "p_values": [0.001 if ok else 0.5], "delta_r2": 0.01 if ok else 0.0}
                for s in ("1", "2", "3")]
        (ev / "rescue" / f"{m}.json").write_text(json.dumps({"kind": "rescue", "member": m, "subjects": subs}))


def test_prereg_is_strict(world, tmp_path):
    tmp, base, cand_t = world
    p = _prereg(tmp, base, cand_t)
    assert load_prereg(p)["pass"]["covered_floor"] == 0.80
    bad = tmp_path / "bad.toml"
    bad.write_text(p.read_text().replace('construct = "test construct e"\n', ""))
    with pytest.raises(SpaceError, match="rule 6.10"):
        load_prereg(bad)
    bad.write_text(p.read_text() + "\n[surprise]\nx = 1\n")
    with pytest.raises(SpaceError, match="unknown prereg sections"):
        load_prereg(bad)


def test_the_pass_end_to_end(world, capsys):
    tmp, base, cand_t = world
    pre = _prereg(tmp, base, cand_t)
    assert main(["space", "membership", "plan", "--prereg", str(pre)]) == 0
    pl = json.loads((tmp / "pass" / "plan.json").read_text())
    ids = [f["id"] for f in pl["fits"]]
    assert ids == ["lomo__a", "lomo__b", "lomo__c", "lomo__d", "guard__b", "guard__c", "guard__d",
                   "cand__e", "cand__f"]
    guard_b = next(f for f in pl["fits"] if f["id"] == "guard__b")
    assert guard_b["rest"] == ["c", "d"] and "--drop-members" in guard_b["argv"]
    assert guard_b["argv"][guard_b["argv"].index("--fixed-k-rule") + 1] == "place-all"
    assert all("--fixed-k-rule" not in f["argv"] for f in pl["fits"] if f["kind"] != "guard")
    _run(tmp / "pass" / "fits.txt")
    k = json.loads(base.read_text())["k"]
    lomo_a = json.loads((tmp / "pass" / "fits" / "lomo__a.json").read_text())
    assert lomo_a["per_target"]["a"]["k"] <= k and lomo_a["like"]["left_out"] == ["a"]

    # before any evidence: nothing is decided, and every missing file is named
    with pytest.raises(SpaceError, match="not yet in") as e:
        decide(tmp / "pass" / "plan.json")
    assert "validity/e.json" in str(e.value) and "gap/f.json" in str(e.value)

    # a (opaque, covered) rescued; b and c (nameable, each covered by the nameable rest) not rescued
    _evidence(tmp, rescue_pass={"a": True, "b": False, "c": False})
    with pytest.raises(SpaceError, match="not yet in") as e:
        decide(tmp / "pass" / "plan.json")
    # b and c cover each other: pruning both needs the joint fit
    assert "joint__" in str(e.value)
    _run(tmp / "pass" / "fits_joint.txt")
    assert main(["space", "membership", "decide", "--plan", str(tmp / "pass" / "plan.json")]) == 0
    doc = json.loads((tmp / "pass" / "membership.json").read_text())
    inc = doc["incumbents"]
    assert inc["a"]["disposition"] == "keep" and inc["a"]["reason"] == "rescued_external_brain"
    assert inc["d"]["disposition"] == "keep" and inc["d"]["reason"] == "not_covered"
    pruned = [m for m in ("b", "c") if inc[m]["disposition"] == "prune"]
    # a still carries z, so the joint fit leaves b and c both covered
    assert pruned == ["b", "c"] and all(inc[m]["axis_glossary_label"] for m in pruned)
    assert doc["joint_prune"]["pruned_set"] == sorted(pruned, key=doc["joint_prune"]["order"].index)
    cands = doc["candidates"]
    assert cands["e"]["disposition"] == "decline" and cands["e"]["reason"] == "covered_by_block"
    assert cands["e"]["attached"] == "decided"
    assert cands["f"]["disposition"] == "admit"
    assert doc["members_after"] == ["a", "d", "f"] and doc["admitted"] == ["f"]
    assert {"member": "e", "basis": "decided", "note": "declined, kept beside the block"} in doc["attached"]
    out = capsys.readouterr().out
    assert "pruned ['b', 'c']" in out


def test_joint_prune_keeps_what_the_set_would_lose(world):
    """No rescue for a, b or c: singly each is covered, but pruning all three loses z."""
    tmp, base, cand_t = world
    pre = _prereg(tmp, base, cand_t, nameable=("d",), rescue=False)
    plan(pre)
    pl = json.loads((tmp / "pass" / "plan.json").read_text())
    assert [f["id"] for f in pl["fits"] if f["kind"] == "guard"] == []  # d has no nameable rest
    _run(tmp / "pass" / "fits.txt")
    _evidence(tmp, rescue_pass={})
    for _ in range(3):
        try:
            decide(tmp / "pass" / "plan.json")
            break
        except SpaceError as e:
            assert "joint__" in str(e)
            _run(tmp / "pass" / "fits_joint.txt")
    doc = json.loads((tmp / "pass" / "membership.json").read_text())
    reasons = {m: doc["incumbents"][m]["reason"] for m in "abc"}
    assert sum(r == "covered_no_external_rescue_set" for r in reasons.values()) == 2
    assert sum(r == "kept_joint_coverage" for r in reasons.values()) == 1
    assert len(doc["joint_prune"]["pruned_set"]) == 2


def test_nothing_is_amended_mid_pass(world):
    tmp, base, cand_t = world
    pre = _prereg(tmp, base, cand_t)
    plan(pre)
    pre.write_text(pre.read_text().replace('covered_floor', 'covered_floor').replace("test-0.3.0", "test-0.3.1"))
    with pytest.raises(SpaceError, match="amended mid-pass"):
        decide(tmp / "pass" / "plan.json")
    with pytest.raises(SpaceError, match="another prereg"):
        plan(pre)


def test_unscoreable_coverage_keeps_incumbents_and_declines_candidates(world):
    tmp, base, cand_t = world
    pre = _prereg(tmp, base, cand_t)
    pre.write_text(pre.read_text().replace('block = "T"\n', 'block = "T"\nrows_per_param = 1000\n', 1))
    plan(pre)
    assert "--target-rows-per-param 1000" in (tmp / "pass" / "fits.txt").read_text()
    _run(tmp / "pass" / "fits.txt")
    _evidence(tmp, rescue_pass={})
    doc = json.loads(decide(tmp / "pass" / "plan.json").read_text())
    assert {r["reason"] for r in doc["incumbents"].values()} == {"coverage_unscoreable"}
    assert {r["reason"] for r in doc["candidates"].values()} == {"coverage_unscoreable"}
    assert doc["members_after"] == ["a", "b", "c", "d"] and doc["admitted"] == []


def test_prereg_candidate_members_and_waived_validity(world, tmp_path):
    tmp, base, cand_t = world
    p = _prereg(tmp, base, cand_t)
    text = p.read_text()
    bad = tmp_path / "bad.toml"
    bad.write_text(text.replace('name = "e"\n', 'name = "e"\nmembers = ["pose_person"]\n'))
    with pytest.raises(SpaceError, match="its own split members"):
        load_prereg(bad)
    bad.write_text(text.replace('name = "e"\n', 'name = "e"\nsurprise = 1\n'))
    with pytest.raises(SpaceError, match="unknown keys"):
        load_prereg(bad)
    bad.write_text(text.replace('name = "e"\n', 'name = "e"\nvalidity_waived = " "\n'))
    with pytest.raises(SpaceError, match="names the reason"):
        load_prereg(bad)
    pose = text.replace('name = "e"\n', 'name = "pose"\nmembers = ["pose_people", "pose_pair"]\n'
                        'validity_waived = "test: no construct"\n')
    pose = pose.replace('gap = { name = "gap e", register = "dev_rows" }',
                        'gap = { name = "gap e", register = "brain_dev", form = "brain" }')
    bad.write_text(pose)
    pr = load_prereg(bad)
    c = next(x for x in pr["candidate"] if x["name"] == "pose")
    assert c["members"] == ["pose_people", "pose_pair"] and c["gap"]["form"] == "brain"
    assert next(x for x in pr["candidate"] if x["name"] == "f")["gap"]["form"] == "feature"
    assert pr["validity"]["adjustment"] == "holm" and pr["entry"]["brain_min_median_delta_r2"] == 0.002
    pl = json.loads(plan(bad).read_text())
    cf = next(f for f in pl["fits"] if f["id"] == "cand__pose")
    assert cf["targets"] == ["pose_people", "pose_pair"]
    assert cf["argv"][cf["argv"].index("--targets") + 1] == "pose_people,pose_pair"
    assert not any("validity/pose.json" in x for x in pl["evidence_always_needed"])


def test_evidence_must_cover_exactly_the_declared_columns_and_targets(world):
    tmp, base, cand_t = world
    p = _prereg(tmp, base, cand_t)
    p.write_text(p.read_text().replace('gap = { name = "gap f", register = "dev_rows" }',
                                       'gap = { name = "gap f", register = "dev_rows", targets = ["t", "u"] }'))
    plan(p)
    _run(tmp / "pass" / "fits.txt")
    _evidence(tmp, rescue_pass={"a": True, "b": False, "c": False})
    _run(tmp / "pass" / "fits_joint.txt") if (tmp / "pass" / "fits_joint.txt").exists() else None
    with pytest.raises(SpaceError, match=r"gap of 'f': evidence targets differ.*missing \['u'\]"):
        decide(tmp / "pass" / "plan.json")
    ev = tmp / "pass" / "evidence"
    (ev / "gap" / "f.json").write_text(json.dumps({"kind": "gap", "candidate": "f", "register": "dev_rows",
        "targets": [{"target": "t", "p": 0.001, "gain": 0.02}, {"target": "u", "p": 0.5, "gain": 0.0}]}))
    (ev / "validity" / "f.json").write_text(json.dumps({"kind": "validity", "candidate": "f", "columns": [
        {"column": "f_00", "p_perm": 0.001, "item_level": True, "beyond_nearest": True},
        {"column": "f_01", "p_perm": 0.001, "item_level": True, "beyond_nearest": True}]}))
    with pytest.raises(SpaceError, match=r"validity of 'f'.*extra \['f_01'\]"):
        decide(tmp / "pass" / "plan.json")
    bad = tmp / "bad.toml"
    bad.write_text(p.read_text().replace('targets = ["t", "u"]', 'sections = ["t"]'))
    with pytest.raises(SpaceError, match="unknown gap keys"):
        load_prereg(bad)


def test_a_one_member_block_keeps_its_member_without_a_fit(tmp_path):
    pytest.importorskip("pyarrow")
    rng = np.random.default_rng(5)
    W = lambda r, c: rng.normal(size=(r, c))  # noqa: E731
    path = _table(tmp_path / "all.parquet", rng, {"a": ("z", W(2, 6)), "f": ("v", W(3, 4))}, {"z": 2, "v": 3})
    df = pd.read_parquet(path)
    base_t, cand_t = tmp_path / "corp_audio_frames_features.parquet", tmp_path / "cand_audio_frames_features.parquet"
    df[df.model == "a"].to_parquet(base_t, index=False)
    df[df.model == "f"].to_parquet(cand_t, index=False)
    out = tmp_path / "space"
    assert main(["space", "fit", "--features", str(base_t), "--members", "a", "--block", "T",
                 "--key", "stimulus_id,time", "--window", "0.5", "--groups-from-label", "--k-schedule", "1,2",
                 "--n-splits", "3", "-o", str(out), "--stem", "T"]) == 0
    text = _prereg(tmp_path, out / "T.json", cand_t, nameable=("a",), rescue=False)
    text.write_text("\n".join(text.read_text().split("[[candidate]]")[:1]) + "[[candidate]]"
                    + text.read_text().split("[[candidate]]")[2])
    pl = json.loads(plan(text).read_text())
    assert [f["id"] for f in pl["fits"]] == ["cand__f"]
    _run(tmp_path / "pass" / "fits.txt")
    _evidence(tmp_path, rescue_pass={})
    doc = json.loads(decide(tmp_path / "pass" / "plan.json").read_text())
    assert doc["incumbents"]["a"]["reason"] == "sole_member" and doc["incumbents"]["a"]["disposition"] == "keep"
    assert doc["candidates"]["f"]["disposition"] == "admit"
