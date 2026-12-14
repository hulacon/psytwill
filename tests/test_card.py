"""The release card, E3 and the schema 1.9 pins (rule 8.3; M18b.1).

What these pin: E3 splits each block direction exactly over the block's columns
(shares sum to 1) and groups them by declared window; the card is generated
from the manifests and pinned; views, membership, pass manifest, superseded
files and labels are pinned, and a changed one is refused on load.
"""

import json

import numpy as np
import pytest

from psytwill.card import column_windows, e3_rows, e3_summary
from psytwill.cli import main
from psytwill.exceptions import SpaceError
from psytwill.release import build_release, load_release, write_release
from psytwill.space import load_fit
from psytwill.views import add_view, as_stored, views_path_for
from tests.conftest import write_usage
from tests.test_exclusions import FIT, _features


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("card")
    rng = np.random.default_rng(3)
    ids = [f"ext-t-{i:03d}" for i in range(150)]
    f = _features(tmp / "f.parquet", ids, {"a": 4, "b": 3}, rng)
    out = tmp / "sp"
    assert main(["space", "fit", "--features", str(f), "--block", "V", "--members", "a,b", "-o", str(out),
                 "--stem", "V_t", *FIT]) == 0
    m = out / "V_t.json"
    # declare per-column windows, as Contract B 1.4 labels would (b mixes a grid column with 2 s ones)
    meta = json.loads(m.read_text())
    meta["per_member"]["a"]["labels"] = {c: {"window_sec": 10.0} for c in meta["member_features"]["a"]}
    meta["per_member"]["b"]["labels"] = {c: {"window_sec": "grid" if i == 0 else 2.0}
                                         for i, c in enumerate(meta["member_features"]["b"])}
    m.write_text(json.dumps(meta))
    write_usage(tmp)
    return {"tmp": tmp, "manifest": m}


def test_e3_is_an_exact_split_by_declared_window(fitted):
    m = fitted["manifest"]
    meta = json.loads(m.read_text())
    assert column_windows(meta, "b", meta["member_features"]["b"]) == ["untimed"] * 3  # keyed without time
    meta["key"] = "stimulus_id,time"  # a time-keyed copy beside it (same weights)
    assert column_windows(meta, "b", meta["member_features"]["b"])[:2] == ["grid", "2 s"]
    m = m.with_name("V_timed.json")
    m.write_text(json.dumps(meta))
    rows = e3_rows(m)
    k = meta["k"]
    by_dir = {}
    for r in rows:
        by_dir.setdefault(r["direction"], {})[r["window"]] = r["share"]
    assert sorted(by_dir) == list(range(1, k + 1))
    for shares in by_dir.values():
        assert set(shares) <= {"10 s", "grid", "2 s"}
        assert abs(sum(shares.values()) - 1) < 1e-12
    # the share of member a's columns equals its part of the unit block direction
    bm = load_fit(m).map
    ra = bm.whiteners["a"].rank
    v = bm.block_components[0]
    assert by_dir[1]["10 s"] == pytest.approx(float((v[:ra] ** 2).sum()) / float((v ** 2).sum()), abs=1e-12)
    s = e3_summary(rows)["V"]
    assert s["k"] == k and abs(sum(s["mean_share"].values()) - 1) < 1e-12
    assert sum(s["directions_led"].values()) == k


def test_release_card_and_pins(fitted, tmp_path, capsys):
    m = fitted["manifest"]
    add_view(views_path_for(m), as_stored(), m)
    mb = tmp_path / "membership.json"
    mb.write_text(json.dumps({"block": "V", "pass": "test pass", "members_after": ["a", "b"]}))
    pm = tmp_path / "pass.toml"
    pm.write_text('pass_schema_version = "1.0"\nname = "sp 0.3.0"\n[producers]\nviz2psy = "1.0.0"\n'
                  '\n[[cell]]\ncorpus = "fma"\nsource = "audio"\nmodels = ["*"]\nstage = "pass"\n'
                  'decided = "test"\nadded = "2026-11-27"\n')
    old = tmp_path / "sp_0.2.1_ERRATUM.txt"
    old.write_text("provenance note\n")
    out = tmp_path / "rel"
    assert main(["space", "release", "write", "--name", "sp", "--version", "0.3.0", "--blocks", str(m),
                 "--membership", str(mb), "--pass-manifest", str(pm), "--supersedes", str(old),
                 "--tier", "C=pending", "--tier", "B=read", "-o", str(out)]) == 0
    assert "card " in capsys.readouterr().out
    rel = json.loads((out / "sp_0.3.0.json").read_text())
    assert rel["release_schema_version"] == "1.10" and rel["tiers"] == {"C": "pending", "B": "read"}
    assert rel["views"]["V"]["names"] == ["fitted"] and rel["views"]["V"]["revision"] == 1
    assert rel["membership"]["V"]["matches_block"] is True
    assert rel["pass_manifest"]["name"] == "sp 0.3.0" and rel["pass_manifest"]["frozen"] is None
    assert rel["supersedes"][0]["kind"] == "erratum"
    card = (out / rel["card"]["file"]).read_text()
    for part in ("# sp 0.3.0 — release card", "Tiers: C pending, B read", "### V", "Placement (rule 5.4)",
                 "E3, window share", "| untimed | 1.000 |", "## Exclusions and row arithmetic", "| block V | 150 |",
                 "**not frozen**", "member windows: untimed (block keyed without time)",
                 "attached (given): none; attached by the walk: none", "`sp_0.2.1_ERRATUM.txt` (erratum", "named views: `V_t.views.json` revision 1"):
        assert part in card, part
    import pandas as pd

    e3 = pd.read_csv(out / rel["e3"]["file"])
    assert list(e3.columns) == ["block", "direction", "window", "share"]
    assert (e3.groupby(["block", "direction"]).share.sum() - 1).abs().max() < 1e-12  # written at full precision
    load_release(out / "sp_0.3.0.json")
    # every pinned file is checked on load
    for f in (out / rel["card"]["file"], views_path_for(m), mb, pm, old):
        saved = f.read_text()
        f.write_text(saved + "\n")
        with pytest.raises(SpaceError, match="has changed since the release"):
            load_release(out / "sp_0.3.0.json")
        f.write_text(saved)
    load_release(out / "sp_0.3.0.json")


def test_pins_are_checked_at_write(fitted, tmp_path):
    m = fitted["manifest"]
    stray = tmp_path / "other.views.json"
    add_view(stray, as_stored(), m)
    stray.write_text(json.dumps({**json.loads(stray.read_text()), "fit_manifest_sha256": "0" * 64}))
    with pytest.raises(SpaceError, match="names views of fit"):
        build_release(name="sp", version="0.3.0", blocks=[m], views={"V": stray}, parity=False)
    with pytest.raises(SpaceError, match="not in this release"):
        build_release(name="sp", version="0.3.0", blocks=[m], views={"Z": stray}, parity=False)
    mb = tmp_path / "membership.json"
    mb.write_text(json.dumps({"block": "V", "members_after": ["a"]}))
    rel = build_release(name="sp", version="0.3.0", blocks=[m], membership=[mb], parity=False)
    assert rel["membership"]["V"]["matches_block"] is False
    path = write_release(rel, tmp_path / "rel")
    assert "differs from the released block's members" in (path.parent / rel["card"]["file"]).read_text()
    mb2 = tmp_path / "m2.json"
    mb2.write_text(json.dumps({"block": "Q", "members_after": []}))
    with pytest.raises(SpaceError, match="not in this release"):
        build_release(name="sp", version="0.3.0", blocks=[m], membership=[mb2], parity=False)


def test_placed_share_counts_rows_in_no_declared_class():
    from psytwill.card import _placement_lines

    m = {"placement": {"rule": "5.4", "cond_max": 2.3, "battery_version": "0.5", "classes": [
        {"name": "ungated", "gates": [], "absent": ["g"], "k_prime_exists": 8, "k_prime_stable": 6,
         "cond_at_k_prime_stable": 1.5},
        {"name": "complete", "gates": ["gate"], "absent": [], "k_prime_exists": 0, "k_prime_stable": 0,
         "cond_at_k_prime_stable": None}],
        "census": {"classes": {"ungated": {"n_rows": 90, "per_corpus": {"c1": 90}, "share": .9},
                               "complete": {"n_rows": 5, "per_corpus": {"c1": 5}, "share": .05}},
                   "undeclared": [{"absent": ["x"], "n_rows": 3, "per_corpus": {"c1": 3}, "k_prime_stable": 4},
                                  {"absent": ["y"], "n_rows": 2, "per_corpus": {"c1": 2}, "k_prime_stable": 0}],
                   "n_rows_undeclared": 5}}}
    row = [l for l in _placement_lines(m) if l.startswith("| c1 ")][0]
    # placed: 90 (ungated) + 3 (undeclared pattern with k' > 0) of 100; 5 rows in no declared class
    assert row == "| c1 | 93 | 100 | 0.930 **< .95** | 5 |"


def _one_gated_member_manifest(census):
    return {"placement": {"rule": "5.4", "cond_max": 2.3, "battery_version": "0.8",
                          "member_gates": {"motion": ["motion_energy"]},
                          "classes": [{"name": "complete", "gates": ["motion_energy"], "absent": [],
                                       "k_prime_exists": 5, "k_prime_stable": 5, "cond_at_k_prime_stable": 1.0}],
                          "census": census}}


@pytest.mark.parametrize("census", [
    # written before the `none` class: the all-absent rows were filed as undeclared
    {"n_rows": 100, "classes": {"complete": {"n_rows": 92, "per_corpus": {"c1": 92}, "share": .92}},
     "undeclared": [{"absent": ["motion"], "n_rows": 8, "per_corpus": {"c1": 8}, "k_prime_stable": None}],
     "n_rows_undeclared": 8},
    # written with it (space schema 1.26)
    {"n_rows": 100, "classes": {"complete": {"n_rows": 92, "per_corpus": {"c1": 92}, "share": .92},
                                "none": {"n_rows": 8, "per_corpus": {"c1": 8}, "share": .08}},
     "undeclared": [], "n_rows_undeclared": 0},
], ids=["old", "new"])
def test_rows_with_every_gate_off_are_the_none_class_not_undeclared(census):
    from psytwill.card import _placement_lines

    lines = _placement_lines(_one_gated_member_manifest(census))
    assert "| none | every gate off | motion | 0 | 0 | — | 8 | 0.080 |" in lines
    # counted as rows, not placed, and not as rows in no declared class
    assert [l for l in lines if l.startswith("| c1 ")] == ["| c1 | 92 | 100 | 0.920 **< .95** | 0 |"]
    assert not any(l.strip().startswith("Rows in no declared class") for l in lines)
