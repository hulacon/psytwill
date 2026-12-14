"""Contract B 1.2 per-column labels through psytwill.

Reader validation, carry-through into the features sidecar (with the
stacking rule), ``features --refresh-labels``, bookkeeping exclusion,
``space fit --select``, the ``circular_with`` flag, and the labels export.
Fixtures are synthetic (``tests.test_contract.labelled_fixture``).
"""

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from psytwill.cli import main
from psytwill.exceptions import InputError, SpaceError
from psytwill.features import FEATURES_SCHEMA_VERSION, build_features, group_labels
from psytwill.labels import parse_select, select_text
from tests.test_contract import CLIP_CKPT, labelled_fixture, labelled_models

FAST = ["--n-splits", "3", "--no-criterion", "--fixed-k", "2"]


def _features(tmp_path, csvs, name="features.parquet"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        build_features(csvs, tmp_path / name)
    return tmp_path / name


def _fit(tmp_path, table, stem, *extra, members="clip,aesthetics,llstat"):
    out = tmp_path / "space"
    argv = ["space", "fit", "--features", str(table), "--block", "V", "--members", members,
            "-o", str(out), "--stem", stem, *FAST, *extra]
    assert main(argv) == 0
    return json.loads((out / f"{stem}.json").read_text()), out


# --- reader -----------------------------------------------------------------


@pytest.mark.parametrize("mutate, match", [
    (lambda m: m["llstat"]["labels"]["default"].update(interpretability="obvious"), "interpretability='obvious'"),
    (lambda m: m["llstat"]["labels"]["default"].update(derivation="magic"), "derivation='magic'"),
    (lambda m: m["aesthetics"]["labels"]["default"].pop("derived_from"), "requires `derived_from`"),
    (lambda m: m["llstat"]["labels"]["default"].update(derived_from=CLIP_CKPT), "only allowed"),
    # pattern-aware: clip's inventory is `clip_{NNN}`, so a non-numeric suffix is not a column
    (lambda m: m["clip"]["labels"].setdefault("columns", {}).update(clip_extra={"Units": "x"}),
     "'clip_extra' is not a column"),
    (lambda m: m["llstat"]["labels"]["columns"].update(llstat_nope={"Units": "x"}), "'llstat_nope' is not"),
    (lambda m: m["clip"]["labels"]["default"].pop("derivation"), "no `derivation`"),
])
def test_malformed_producer_labels_fail_loudly(tmp_path, mutate, match):
    models = labelled_models()
    mutate(models)
    csv = labelled_fixture(tmp_path, models=models)
    with pytest.raises(InputError, match=match):
        build_features([csv], tmp_path / "f.parquet")


def test_labels_are_carried_into_the_features_sidecar(tmp_path):
    table = _features(tmp_path, [labelled_fixture(tmp_path)])
    meta = json.loads(table.with_suffix(".meta.json").read_text())
    assert meta["schema_version"] == FEATURES_SCHEMA_VERSION  # a fresh table is at the current schema
    assert meta["model_labels"]["clip"]["default"]["derivation"] == "embedding"
    assert meta["model_labels_from"]["clip"]["created_at"].startswith("2026-01-01")
    digest = meta["inputs"][0]["models"]["clip"]["labels_sha256"]
    assert isinstance(digest, str) and len(digest) == 16
    labels, _ = group_labels(table)
    assert set(labels) == {"clip", "aesthetics", "llstat"}


def test_1_1_input_is_unlabelled_not_an_error(tmp_path):
    table = _features(tmp_path, [labelled_fixture(tmp_path, schema="1.1")])
    labels, origin = group_labels(table)
    assert labels == {"aesthetics": None, "clip": None, "llstat": None} and origin == {}
    meta = json.loads(table.with_suffix(".meta.json").read_text())
    assert meta["inputs"][0]["models"]["clip"]["labels_sha256"] is None
    # and fits normally without a selection
    manifest, _ = _fit(tmp_path, table, "V_unl")
    assert manifest["per_member"]["clip"]["labelled"] is False
    assert manifest["per_member"]["clip"]["labels"] is None and manifest["selection"] is None


def test_a_table_built_before_1_2_reads_as_unlabelled(tmp_path):
    table = _features(tmp_path, [labelled_fixture(tmp_path)])
    side = table.with_suffix(".meta.json")
    meta = json.loads(side.read_text())
    for key in ("model_labels", "model_labels_from"):
        meta.pop(key)
    meta["schema_version"] = "1.1"
    side.write_text(json.dumps(meta))
    assert group_labels(table)[0] == {"aesthetics": None, "clip": None, "llstat": None}


# --- stacking -----------------------------------------------------------------


def test_structural_label_difference_refuses_the_stack(tmp_path):
    a = labelled_fixture(tmp_path, name="a.csv")
    models = labelled_models()
    models["llstat"]["labels"]["columns"]["llstat_contrast"] = {"interpretability": "opaque"}
    b = labelled_fixture(tmp_path, name="b.csv", models=models, ids=[f"other{i:03d}" for i in range(60)])
    with pytest.raises(SpaceError, match=r"`labels` mismatch for model 'llstat'.*llstat_contrast\.interpretability"):
        build_features([a, b], tmp_path / "f.parquet")


def test_labelled_and_unlabelled_inputs_of_one_model_refuse(tmp_path):
    a = labelled_fixture(tmp_path, name="a.csv")
    b = labelled_fixture(tmp_path, name="b.csv", schema="1.1", ids=[f"other{i:03d}" for i in range(60)])
    with pytest.raises(SpaceError, match="declares labels and .* declares none"):
        build_features([a, b], tmp_path / "f.parquet")


def test_descriptive_difference_warns_and_the_newer_sidecar_wins(tmp_path):
    old = labelled_fixture(tmp_path, name="a.csv", created_at="2026-01-01T00:00:00+00:00")
    models = labelled_models()
    models["clip"]["labels"]["default"]["Description"] = "CLIP ViT-B/32 image embedding"
    new = labelled_fixture(tmp_path, name="b.csv", models=models, created_at="2026-03-01T00:00:00+00:00",
                           ids=[f"other{i:03d}" for i in range(60)])
    # newer input first: order does not decide, created_at does
    with pytest.warns(UserWarning, match="descriptive labels differ.*keeping the newer"):
        build_features([new, old], tmp_path / "f.parquet")
    labels, origin = group_labels(tmp_path / "f.parquet")
    assert labels["clip"]["default"]["Description"] == "CLIP ViT-B/32 image embedding"
    assert origin["clip"]["path"].endswith("b.meta.json")


def test_tables_with_structurally_different_labels_refuse_a_fit(tmp_path, capsys):
    a = _features(tmp_path, [labelled_fixture(tmp_path, name="a.csv")], name="a_features.parquet")
    models = labelled_models()
    models["clip"]["labels"]["default"]["interpretability"] = "nameable"
    b = _features(tmp_path, [labelled_fixture(tmp_path, name="b.csv", models=models,
                                              ids=[f"other{i:03d}" for i in range(60)])],
                  name="b_features.parquet")
    argv = ["space", "fit", "--features", str(a), str(b), "--block", "V", "--members", "clip,llstat",
            "-o", str(tmp_path / "space"), *FAST]
    assert main(argv) == 1
    assert "`labels` mismatch for model 'clip'" in capsys.readouterr().err


# --- refresh ------------------------------------------------------------------


def test_refresh_labels_rewrites_only_the_sidecar(tmp_path, capsys):
    csv = labelled_fixture(tmp_path, schema="1.1")
    table = _features(tmp_path, [csv])
    before = table.read_bytes()
    assert group_labels(table)[0]["clip"] is None
    # the producer refresh: same values, a 1.2 sidecar
    side = csv.with_suffix(".meta.json")
    meta = json.loads(side.read_text())
    meta["schema_version"] = "1.2"
    meta["models"] = labelled_models()
    side.write_text(json.dumps(meta))
    assert main(["features", "--refresh-labels", str(table)]) == 0
    labels, _ = group_labels(table)
    assert labels["llstat"]["default"]["derivation"] == "formula"
    out = json.loads(table.with_suffix(".meta.json").read_text())
    assert out["schema_version"] == FEATURES_SCHEMA_VERSION  # a refresh never lowers it
    assert out["refreshed"][-1]["fields"][-2:] == ["model_labels", "model_labels_from"]
    assert out["inputs"][0]["models"]["clip"]["labels_sha256"]
    assert table.read_bytes() == before
    assert "3/3 models declare labels" in capsys.readouterr().out


# --- selection grammar --------------------------------------------------------


def test_select_grammar():
    c = parse_select(["interpretability=nameable", "derivation!=zero-shot,probe"])
    assert select_text(c) == "interpretability=nameable;derivation!=probe,zero-shot"
    assert select_text(parse_select(select_text(c))) == select_text(c)
    assert parse_select("interpretability=nameable; derivation != probe") == parse_select(
        "interpretability=nameable;derivation!=probe")
    for bad, match in (("colour=red", "not one of"), ("derivation=magic", "vocabulary"),
                       ("interpretability", "does not parse"), ("derivation=bookkeeping", "never swept")):
        with pytest.raises(SpaceError, match=match):
            parse_select(bad)


# --- fits ---------------------------------------------------------------------


@pytest.fixture
def labelled_table(tmp_path):
    return _features(tmp_path, [labelled_fixture(tmp_path)])


def test_bookkeeping_is_never_swept_in_and_probes_are_flagged_circular(labelled_table, tmp_path, capsys):
    manifest, _ = _fit(tmp_path, labelled_table, "V_all")
    assert manifest["space_schema_version"] == "1.27"
    aes = manifest["per_member"]["aesthetics"]
    assert aes["bookkeeping_columns"] == ["aesthetics_n_crops"]
    assert "aesthetics_n_crops" not in manifest["member_features"]["aesthetics"]
    assert "aesthetics_n_crops" not in aes["labels"]
    # probe and zero-shot columns derived from clip's checkpoint, with clip in the block
    assert aes["circular_with"] == {c: ["clip"] for c in
                                    ("aesthetics_artistic", "aesthetics_quality", "aesthetics_score")}
    assert manifest["per_member"]["clip"]["circular_with"] == {}
    assert manifest["per_member"]["clip"]["checkpoint"] == CLIP_CKPT
    assert manifest["per_member"]["llstat"]["labels"]["llstat_luminance_mean"]["Units"] == "arbitrary"
    assert manifest["selection"] is None
    text = capsys.readouterr().out
    assert "bookkeeping column(s) left out: aesthetics_n_crops" in text and "circular_with" in text


def test_no_circular_flag_without_the_parent_member(labelled_table, tmp_path):
    manifest, _ = _fit(tmp_path, labelled_table, "V_nc", members="aesthetics,llstat")
    assert manifest["per_member"]["aesthetics"]["circular_with"] == {}


def test_select_nameable_is_column_level(labelled_table, tmp_path):
    manifest, _ = _fit(tmp_path, labelled_table, "V_name", "--select", "interpretability=nameable")
    sel = manifest["selection"]
    assert sel["expression"] == "interpretability=nameable"
    assert sel["dropped_members"] == ["clip"]  # every clip column is opaque
    assert manifest["members"] == ["aesthetics", "llstat"]
    assert manifest["member_features"]["llstat"] == ["llstat_colorfulness", "llstat_contrast",
                                                    "llstat_luminance_mean"]
    assert manifest["per_member"]["llstat"]["deselected_columns"] == ["llstat_hist_00", "llstat_hist_01"]
    assert all(e["interpretability"] == "nameable"
               for m in manifest["members"] for e in manifest["per_member"][m]["labels"].values())
    # the member is whitened on its selected columns alone
    assert manifest["per_member"]["llstat"]["dim"] == 3


def test_select_excluding_a_derivation_set_and_anding(labelled_table, tmp_path):
    manifest, _ = _fit(tmp_path, labelled_table, "V_np", "--select", "derivation!=probe,zero-shot")
    assert manifest["selection"]["dropped_members"] == ["aesthetics"]
    assert manifest["members"] == ["clip", "llstat"]
    both, _ = _fit(tmp_path, labelled_table, "V_and", "--select", "interpretability=nameable",
                   "--select", "derivation!=probe")
    assert both["selection"]["expression"] == "interpretability=nameable;derivation!=probe"
    assert both["member_features"]["aesthetics"] == ["aesthetics_quality"]  # the zero-shot one


def test_like_rebuilds_the_selection_from_the_manifest(labelled_table, tmp_path):
    _, out = _fit(tmp_path, labelled_table, "V_src", "--select", "interpretability=nameable")
    argv = ["space", "fit", "--like", str(out / "V_src.json"), "--no-criterion", "-o", str(out),
            "--stem", "V_copy"]
    assert main(argv) == 0
    copy = json.loads((out / "V_copy.json").read_text())
    assert copy["selection"]["expression"] == "interpretability=nameable"
    assert copy["like"]["selection_from"] == "manifest"
    assert copy["member_features"] == json.loads((out / "V_src.json").read_text())["member_features"]


def test_select_refuses_an_unlabelled_member_naming_its_table(tmp_path, capsys):
    table = _features(tmp_path, [labelled_fixture(tmp_path, schema="1.1")])
    argv = ["space", "fit", "--features", str(table), "--block", "V", "--members", "clip,llstat",
            "-o", str(tmp_path / "space"), "--select", "interpretability=nameable", *FAST]
    assert main(argv) == 1
    err = capsys.readouterr().err
    assert "have none" in err and str(table) in err and "--refresh-labels" in err


def test_select_refusal_message(tmp_path):
    from psytwill.space import apply_labels
    from psytwill.store import SpaceMatrix

    sp = {"a": SpaceMatrix(name="a", labels=["x"], X=np.zeros((1, 1)), features=["a_0"])}
    with pytest.raises(SpaceError, match=r"member\(s\) \['a'\] have none.*a: t\.parquet.*--refresh-labels"):
        apply_labels(sp, ["a"], column_labels={"a": None}, select="interpretability=nameable",
                     label_sources={"a": ["t.parquet"]})


def test_without_select_the_fit_matches_an_unlabelled_one(tmp_path):
    """No bookkeeping column, no --select: labels change nothing in the weights."""
    lab = _features(tmp_path, [labelled_fixture(tmp_path, name="lab.csv")], name="lab.parquet")
    unl = _features(tmp_path, [labelled_fixture(tmp_path, name="unl.csv", schema="1.1")], name="unl.parquet")
    a, out = _fit(tmp_path, lab, "V_lab", members="clip,llstat")
    b, _ = _fit(tmp_path, unl, "V_unl", members="clip,llstat")
    wa, wb = np.load(out / a["weights"]), np.load(out / b["weights"])
    assert sorted(wa.files) == sorted(wb.files)
    for key in wa.files:
        np.testing.assert_array_equal(wa[key], wb[key])


def test_projection_ignores_labels_a_table_gains_later(tmp_path):
    """A frozen fit projects by its recorded columns, whatever the table now declares."""
    unl = _features(tmp_path, [labelled_fixture(tmp_path, name="unl.csv", schema="1.1")], name="unl.parquet")
    manifest, out = _fit(tmp_path, unl, "V_old", members="aesthetics,llstat")
    assert "aesthetics_n_crops" in manifest["member_features"]["aesthetics"]
    lab = _features(tmp_path, [labelled_fixture(tmp_path, name="lab.csv")], name="lab.parquet")
    argv = ["space", "project", "--features", str(lab), "--space", str(out / "V_old.json"),
            "-o", str(tmp_path / "scores.csv")]
    assert main(argv) == 0
    assert len(pd.read_csv(tmp_path / "scores.csv")) == 60


# --- export -------------------------------------------------------------------


def test_space_labels_export(labelled_table, tmp_path):
    _, out = _fit(tmp_path, labelled_table, "V_all")
    assert main(["space", "labels", "--space", str(out / "V_all.json"), "-o", str(tmp_path / "lab.csv")]) == 0
    table = pd.read_csv(tmp_path / "lab.csv")
    assert "stimulus_id" not in table.columns
    assert len(table) == 6 + 3 + 5  # bookkeeping column excluded
    row = table.set_index("column").loc["aesthetics_score"]
    assert row["circular_with"] == "clip" and row["derivation"] == "probe"
    assert json.loads(row["source_validation"])[0]["metric"] == "spearman"
    cols = json.loads((tmp_path / "lab.columns.json").read_text())
    assert set(cols) == set(table["column"])
    lum = cols["llstat_luminance_mean"]
    assert lum["LongName"] == "Mean luminance" and lum["TermURL"].startswith("https://")
    assert lum["interpretability"] == "nameable" and lum["derivation"] == "formula"
    assert "derived_from" not in lum and "circular_with" not in lum
    assert cols["aesthetics_score"]["derived_from"] == CLIP_CKPT


def test_release_write_emits_labels_beside_it(labelled_table, tmp_path):
    _, out = _fit(tmp_path, labelled_table, "V_rel")
    rel_dir = tmp_path / "rel"
    argv = ["space", "release", "write", "--name", "demo", "--version", "0.1.0",
            "--blocks", str(out / "V_rel.json"), "-o", str(rel_dir)]
    assert main(argv) == 0
    rel = json.loads((rel_dir / "demo_0.1.0.json").read_text())
    assert rel["release_schema_version"] == "1.10"
    assert {k: rel["labels"][k] for k in ("table", "columns")} == {
        "table": "demo_0.1.0_labels.csv", "columns": "demo_0.1.0_labels.columns.json"}
    # M18b.1: both files are pinned by sha256 (release schema 1.9)
    assert len(rel["labels"]["table_sha256"]) == len(rel["labels"]["columns_sha256"]) == 64
    table = pd.read_csv(rel_dir / rel["labels"]["table"])
    assert set(table["block"]) == {"V"}
    cols = json.loads((rel_dir / rel["labels"]["columns"]).read_text())
    assert cols["clip_000"]["interpretability"] == "opaque"
    # the release export also runs from `space labels --release`
    assert main(["space", "labels", "--release", str(rel_dir / "demo_0.1.0.json"),
                 "-o", str(tmp_path / "again.csv")]) == 0
    assert pd.read_csv(tmp_path / "again.csv").equals(table)


def test_old_manifests_still_load_and_export_refuses_cleanly(labelled_table, tmp_path, capsys):
    from psytwill.space import load_fit

    _, out = _fit(tmp_path, labelled_table, "V_new")
    path = out / "V_new.json"
    meta = json.loads(path.read_text())
    meta["space_schema_version"] = "1.15"
    meta.pop("selection")
    meta.pop("labels_source")
    for pm in meta["per_member"].values():
        for key in ("labelled", "checkpoint", "labels", "bookkeeping_columns", "deselected_columns",
                    "circular_with"):
            pm.pop(key)
    path.write_text(json.dumps(meta))
    assert load_fit(path).k == 2
    assert main(["space", "labels", "--space", str(path), "-o", str(tmp_path / "x.csv")]) == 1
    assert "no labels to export" in capsys.readouterr().err
    rel_dir = tmp_path / "rel"
    assert main(["space", "release", "write", "--name", "old", "--version", "0.1.0", "--blocks", str(path),
                 "-o", str(rel_dir)]) == 0
    assert json.loads((rel_dir / "old_0.1.0.json").read_text())["labels"] is None


def test_inventory_matcher_covers_word2psy_chunk_inventories():
    """word2psy declares chunk columns outside ``features``: the
    ``chunk_aggregates`` list and ``chunk_pooling``'s count column and pooled
    pattern. Labels keyed on those columns must validate."""
    from psytwill.labels import inventory_matcher, validate_labels

    pooled = {
        "features": {"pattern": "emb_{NNN}", "range": [0, 2], "count": 3, "level": "word"},
        "chunk_pooling": {"stat": "mean", "count_column": "emb_n_pooled",
                          "features": {"pattern": "emb_{NNN}", "range": [0, 2], "count": 3,
                                       "level": "chunk"}},
    }
    m = inventory_matcher(pooled)
    assert m("emb_000") and m("emb_n_pooled") and not m("emb_count")
    validate_labels(
        {"default": {"interpretability": "opaque", "derivation": "embedding"},
         "columns": {"emb_n_pooled": {"derivation": "bookkeeping"}}},
        model="emb", where="t", is_column=m)

    aggregated = {
        "features": {"columns": ["wf_length"], "count": 1, "level": "word"},
        "chunk_aggregates": {"stats": ["mean", "sd"], "columns": ["wf_length_mean", "wf_length_sd"]},
    }
    m = inventory_matcher(aggregated)
    assert m("wf_length") and m("wf_length_mean") and m("wf_length_sd") and not m("wf_length_max")


def test_inventory_matcher_none_without_inventory():
    from psytwill.labels import inventory_matcher

    assert inventory_matcher({"checkpoint": "x"}) is None


# --- Contract B 1.4 window labels ---------------------------


def _windowed_models():
    """The labelled fixture with window labels: llstat_contrast reads 3 s, everything else its grid step."""
    models = labelled_models()
    for m in models.values():
        m["labels"]["default"]["window_sec"] = "grid"
    models["llstat"]["labels"]["columns"]["llstat_contrast"] = {"window_sec": 3.0, "window_align": "centred"}
    return models


@pytest.mark.parametrize("mutate, match", [
    (lambda m: m["llstat"]["labels"]["default"].update(window_sec="soon"), "window_sec='soon'"),
    (lambda m: m["llstat"]["labels"]["default"].update(window_sec=-1.0), "window_sec=-1.0"),
    (lambda m: m["llstat"]["labels"]["columns"]["llstat_contrast"].pop("window_align"), "requires `window_align`"),
    (lambda m: m["clip"]["labels"]["default"].update(window_align="centred"), "only allowed with a numeric"),
    (lambda m: m["llstat"]["labels"]["columns"]["llstat_contrast"].update(window_align="sideways"),
     "window_align='sideways'"),
])
def test_malformed_window_labels_fail_loudly(tmp_path, mutate, match):
    models = _windowed_models()
    mutate(models)
    csv = labelled_fixture(tmp_path, models=models)
    with pytest.raises(InputError, match=match):
        build_features([csv], tmp_path / "f.parquet")


def test_a_window_difference_refuses_the_stack(tmp_path):
    """Declared vs undeclared windows are a structural difference: refresh every input first."""
    a = labelled_fixture(tmp_path, name="a.csv", models=_windowed_models())
    b = labelled_fixture(tmp_path, name="b.csv", ids=[f"other{i:03d}" for i in range(60)])
    with pytest.raises(SpaceError, match=r"`labels` mismatch for model '\w+'.*window_sec"):
        build_features([a, b], tmp_path / "f.parquet")


def test_select_grammar_window_bounds():
    c = parse_select("window_sec<=0.5")
    assert select_text(c) == "window_sec<=0.5" and parse_select(select_text(c)) == c
    assert select_text(parse_select("window_sec=10,event,grid")) == "window_sec=grid,event,10"
    for bad, match in (("window_sec<=grid", "one number"), ("window_sec<=-2", "> 0 s"),
                       ("interpretability<=1", "only window_sec"), ("window_sec=soon", "not seconds")):
        with pytest.raises(SpaceError, match=match):
            parse_select(bad)
    le, ev = parse_select("window_sec<=0.5")[0], parse_select("window_sec=event")[0]
    assert [le.admits({"window_sec": w}) for w in ("grid", 0.5, 3.0, "event")] == [True, True, False, False]
    assert not le.admits({})  # undeclared never passes a window clause
    assert [ev.admits({"window_sec": w}) for w in ("event", "grid", 3.0)] == [True, False, False]


def test_select_by_window_and_the_member_summary(tmp_path):
    table = _features(tmp_path, [labelled_fixture(tmp_path, models=_windowed_models())])
    manifest, _ = _fit(tmp_path, table, "V_win")
    ll = manifest["per_member"]["llstat"]
    assert ll["window_sec"] == 3.0 and ll["window_align"] == "centred" and ll["window_source"] == "labels"
    assert ll["window_columns"] == {"grid": 4, "event": 0, "windowed": 1}
    assert manifest["per_member"]["clip"]["window_sec"] == "grid"
    manifest, _ = _fit(tmp_path, table, "V_clean", "--select", "window_sec<=0.5")
    assert "llstat_contrast" not in manifest["member_features"]["llstat"]
    assert manifest["per_member"]["llstat"]["deselected_columns"] == ["llstat_contrast"]
    assert manifest["per_member"]["llstat"]["window_sec"] == "grid"


def test_cli_member_window_summary_reads_only_the_kept_columns(tmp_path):
    """A windowed column dropped for low support no longer sets the member's window."""
    csv = labelled_fixture(tmp_path, models=_windowed_models())
    df = pd.read_csv(csv)
    df["llstat_contrast"] = 1.0  # constant: under the minimum support, so dropped
    df.to_csv(csv, index=False)
    manifest, _ = _fit(tmp_path, _features(tmp_path, [csv]), "V_drop")
    ll = manifest["per_member"]["llstat"]
    assert ll["low_support_columns"] == ["llstat_contrast"]
    assert ll["window_sec"] == "grid" and ll["window_columns"] == {"grid": 4, "event": 0, "windowed": 0}


def test_a_window_selection_refuses_columns_without_window_labels(labelled_table, tmp_path, capsys):
    argv = ["space", "fit", "--features", str(labelled_table), "--block", "V", "--members",
            "clip,aesthetics,llstat", "-o", str(tmp_path / "space"), "--stem", "V_nowin", *FAST,
            "--select", "window_sec<=0.5"]
    assert main(argv) == 1
    err = capsys.readouterr().err
    assert "reads window_sec, and these columns declare none" in err and "aud2psy >= 0.22.0" in err
    assert not (tmp_path / "space" / "V_nowin.json").exists()


def test_created_at_orders_by_instant_and_unparseable_sorts_oldest():
    from psytwill.labels import _when

    assert _when("not-a-date") < _when("2026-01-01T00:00:00+00:00")
    assert _when(None) <= _when("not-a-date")
    # 10:00 at UTC-5 is 15:00 UTC, later than 12:00 UTC
    assert _when("2026-01-01T10:00:00-05:00") > _when("2026-01-01T12:00:00+00:00")
    assert _when("2026-01-01T12:00:00Z") == _when("2026-01-01T12:00:00+00:00")
    # a naive stamp reads as UTC, so it compares with an aware one
    assert _when("2026-01-01T13:00:00") > _when("2026-01-01T12:00:00+00:00")


def test_window_values_must_be_finite():
    from psytwill.labels import _is_seconds

    assert not _is_seconds(float("inf")) and not _is_seconds(float("nan"))
    for bad in ("nan", "inf"):
        with pytest.raises(SpaceError):
            parse_select(f"window_sec<={bad}")


def test_write_labels_writes_nothing_when_the_column_dictionary_refuses(tmp_path):
    from psytwill.labels import write_labels

    entry = {"interpretability": "nameable", "derivation": "probe", "derived_from": "ck"}
    man = lambda block, deriv: {"block": block, "members": ["m"], "per_member": {"m": {"labels": {
        "m_000": {**entry, "derivation": deriv}}}}}
    csv = tmp_path / "labels.csv"
    with pytest.raises(SpaceError):
        write_labels([man("a", "probe"), man("b", "formula")], csv)
    assert not csv.exists()


def test_refresh_labels_records_an_input_change_the_kept_block_hides(tmp_path):
    # the older input's labels change, but the newer input's block is still the
    # one kept: the table's model_labels do not move, its input digests must
    old = labelled_fixture(tmp_path, name="a.csv", created_at="2026-01-01T00:00:00+00:00")
    new = labelled_fixture(tmp_path, name="b.csv", created_at="2026-03-01T00:00:00+00:00",
                           ids=[f"other{i:03d}" for i in range(60)])
    table = _features(tmp_path, [old, new])
    meta0 = json.loads(table.with_suffix(".meta.json").read_text())
    side = old.with_suffix(".meta.json")
    m = json.loads(side.read_text())
    m["models"]["clip"]["labels"]["default"]["Description"] = "a reworded description"
    side.write_text(json.dumps(m))
    with pytest.warns(UserWarning, match="descriptive labels differ"):
        assert main(["features", "--refresh-labels", str(table)]) == 0
    meta1 = json.loads(table.with_suffix(".meta.json").read_text())
    assert meta1["model_labels"] == meta0["model_labels"]
    sha = lambda m: m["inputs"][0]["models"]["clip"]["labels_sha256"]
    assert sha(meta1) != sha(meta0)
    assert meta1["refreshed"]


# -- stack_labels skips the diff when the two blocks are equal: same winner, refusals and warnings ---------


def _reference_stack_labels(model, held, new, *, what="features table", fix=""):
    """stack_labels as it was before the equal-block shortcut (always diffs)."""
    from psytwill.labels import STRUCTURAL_KEYS, LabelSource, _when, diff_labels

    if held is None:
        return new
    columns = held.columns | new.columns
    fix = fix or ("run `<extractor> sidecar refresh` on every input so they carry the same "
                  "labels, then rebuild or `psytwill features --refresh-labels` the table")
    if (held.labels is None) != (new.labels is None):
        lab, unl = (held, new) if held.labels is not None else (new, held)
        raise SpaceError(
            f"`labels` mismatch for model {model!r}: {lab.path} declares labels and {unl.path} "
            f"declares none (a 1.0/1.1 sidecar). One {what} cannot mix them; {fix}.")
    if held.labels is None:
        return LabelSource(None, new.path, new.created_at, frozenset(columns))
    structural, descriptive = diff_labels(held.labels, new.labels, sorted(columns))
    if structural:
        shown = "; ".join(structural[:4]) + (f"; ... ({len(structural)} in all)" if len(structural) > 4 else "")
        raise SpaceError(
            f"`labels` mismatch for model {model!r} between {held.path} and {new.path}: {shown}. "
            f"{', '.join(STRUCTURAL_KEYS)} must agree for every column; {fix}.")
    winner = new if _when(new.created_at) >= _when(held.created_at) else held
    if descriptive:
        loser = held if winner is new else new
        shown = "; ".join(descriptive[:3]) + (" ..." if len(descriptive) > 3 else "")
        warnings.warn(
            f"model {model!r}: descriptive labels differ between {loser.path} and {winner.path} "
            f"({shown}); keeping the newer sidecar's ({winner.path}).", stacklevel=3)
    return LabelSource(winner.labels, winner.path, winner.created_at, frozenset(columns))


def _stack_outcome(fn, *args, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            got = fn(*args, **kw)
            out = ("ok", None if got is None else (got.labels, got.path, got.created_at, got.columns))
        except (SpaceError, InputError) as exc:
            out = (type(exc).__name__, str(exc))
    return out, [str(w.message) for w in caught]


def test_stack_labels_on_equal_blocks_matches_the_full_diff():
    import copy

    from psytwill.labels import LabelSource, stack_labels

    base = {"default": {"interpretability": "opaque", "derivation": "embedding", "Units": "a.u."},
            "columns": {"m_002": {"interpretability": "nameable", "LongName": "two"},
                        "m_005": {"Units": None}}}
    nan = float("nan")
    shared_nan = {"default": {"interpretability": "opaque", "derivation": "embedding", "Units": nan}}
    unresolved = {"default": {"interpretability": "opaque"},
                  "columns": {"m_001": {"derivation": "embedding"}}}  # m_000 never gets a derivation
    probe = {"default": {"interpretability": "opaque", "derivation": "probe", "derived_from": "ck"},
             "columns": {"m_003": {"derived_from": None}}}  # a probe column left without derived_from
    cols_a = frozenset(f"m_{j:03d}" for j in range(0, 6))
    cols_b = frozenset(f"m_{j:03d}" for j in range(3, 9))
    stamps = [None, "", "not a date", "2026-01-01T10:00:00-05:00", "2026-01-01T12:00:00+00:00",
              "2026-01-01T15:00:00Z"]
    blocks = [base, copy.deepcopy(base), {**base, "columns": {**base["columns"], "m_004": {"LongName": "x"}}},
              {**base, "default": {**base["default"], "derivation": "formula"}}, shared_nan, unresolved, probe,
              {"default": {"interpretability": "opaque", "derivation": "embedding", "Units": 1}},
              {"default": {"interpretability": "opaque", "derivation": "embedding", "Units": 1.0}}, None]
    n = 0
    for i, a in enumerate(blocks):
        for b in (blocks[i], copy.deepcopy(blocks[i]), *blocks):
            for ta, tb in ((stamps[0], stamps[1]), (stamps[3], stamps[4]), (stamps[5], stamps[4]),
                           (stamps[2], stamps[2])):
                for ca, cb in ((cols_a, cols_a), (cols_a, cols_b)):
                    held, new = LabelSource(a, "/in/a.json", ta, ca), LabelSource(b, "/in/b.json", tb, cb)
                    for kw in ({}, {"what": "fit", "fix": "refresh every table"}):
                        assert _stack_outcome(stack_labels, "m", held, new, **kw) == \
                            _stack_outcome(_reference_stack_labels, "m", held, new, **kw)
                        n += 1
    assert stack_labels("m", None, LabelSource(base, "/x", None, cols_a)).labels is base
    assert n > 1000
