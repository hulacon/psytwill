"""compose: sparse runs onto the dense movie grid, grain-driven and generic.

All synthetic and offline: a generic events file that resolves by its own
stimulus_id column (no registry), plus three little item stores — one per
grain — written in the features-table schema.
"""

import json

import numpy as np
import pandas as pd
import pytest

from psytwill.compose import (
    COMPOSE_SCHEMA_VERSION,
    build_composed,
    classify_store,
    read_runs,
    slug_for,
    stream_for,
)
from psytwill.exceptions import InputError

W = 0.5  # test grid width


def _store(path, rows, checkpoints=None):
    """Write a features-schema parquet + minimal sidecar."""
    cols = ["stimulus_id", "voice", "time", "onset", "offset", "chunk_idx",
            "word_idx", "modality", "extractor", "extractor_version",
            "model", "feature", "value", "value_str"]
    df = pd.DataFrame(rows)
    for c in cols:
        if c not in df.columns:
            df[c] = None
    df[cols].to_parquet(path, index=False)
    if checkpoints:
        meta = {"schema_version": "1.0",
                "inputs": [{"models": {m: {"checkpoint": c}
                                       for m, c in checkpoints.items()}}]}
        path.with_name(path.name.replace(".parquet", ".meta.json")).write_text(
            json.dumps(meta))
    return path


@pytest.fixture
def visual_store(tmp_path):
    rows = []
    for sid, a, b in (("imgA", 1.0, 0.0), ("imgB", 0.0, 1.0)):
        for j, v in enumerate((a, b)):
            rows.append({"stimulus_id": sid, "model": "clip",
                         "feature": f"clip_{j:03d}", "value": v,
                         "modality": "visual", "extractor": "viz2psy"})
        rows.append({"stimulus_id": sid, "model": "caption",
                     "feature": "caption_text", "value": None,
                     "value_str": f"a picture of {sid}",
                     "modality": "visual", "extractor": "viz2psy"})
    return _store(tmp_path / "img_features.parquet", rows,
                  checkpoints={"clip": "ViT-test/ckpt"})


@pytest.fixture
def audio_store(tmp_path):
    rows = []
    # cabin exists in two voices; river is voice-blind (voice null).
    for voice, val in (("nova", 0.5), ("echo", 9.9)):
        for t in (0.25, 0.75):
            rows.append({"stimulus_id": "cabin", "voice": voice, "time": t,
                         "model": "loudness", "feature": "loudness_rms",
                         "value": val, "modality": "audio",
                         "extractor": "aud2psy"})
    for t in (0.25, 0.75):
        rows.append({"stimulus_id": "river", "voice": None, "time": t,
                     "model": "loudness", "feature": "loudness_rms",
                     "value": 0.7, "modality": "audio", "extractor": "aud2psy"})
    return _store(tmp_path / "aud_features.parquet", rows)


@pytest.fixture
def text_store(tmp_path):
    rows = []
    for sid, v in (("cabin", 0.1), ("river", 0.2)):
        for j in range(2):
            rows.append({"stimulus_id": sid, "chunk_idx": 0, "word_idx": 0,
                         "model": "fasttext", "feature": f"fasttext_{j:03d}",
                         "value": v + j, "modality": "text",
                         "extractor": "word2psy"})
    return _store(tmp_path / "txt_features.parquet", rows)


@pytest.fixture
def events(tmp_path):
    f = tmp_path / "sub-01_ses-04_task-TBencoding_run-01_events.tsv"
    pd.DataFrame([
        {"onset": 9.0, "duration": 3.0, "stimulus_id": "imgA", "voice": "n/a"},
        {"onset": 9.0, "duration": 0.6, "stimulus_id": "cabin", "voice": "nova"},
        {"onset": 11.0, "duration": 1.0, "stimulus_id": "n/a", "voice": "n/a",
         "trial_type": "rest"},
        {"onset": 13.0, "duration": 3.0, "stimulus_id": "imgB", "voice": "n/a"},
        {"onset": 13.0, "duration": 0.6, "stimulus_id": "river", "voice": "n/a"},
    ]).to_csv(f, sep="\t", index=False)
    return f


SLUG = "sub-01_ses-04_task-TBencoding_run-01"


@pytest.fixture
def img_events(tmp_path):
    """Image-only run, for tests that give only the visual store."""
    f = tmp_path / "sub-01_ses-05_task-TBencoding_run-01_events.tsv"
    pd.DataFrame([
        {"onset": 9.0, "duration": 3.0, "stimulus_id": "imgA"},
        {"onset": 13.0, "duration": 3.0, "stimulus_id": "imgB"},
    ]).to_csv(f, sep="\t", index=False)
    return f


# --------------------------------------------------------------------------
# classification and routing
# --------------------------------------------------------------------------

def test_classify_grains(visual_store, audio_store, text_store):
    assert classify_store(visual_store).set_index("model")["grain"].to_dict() == {
        "clip": "untimed", "caption": "untimed"}
    assert classify_store(audio_store)["grain"].tolist() == ["gridded"]
    assert classify_store(text_store)["grain"].tolist() == ["chunked"]


def test_classify_refuses_mixed_grain(tmp_path):
    p = _store(tmp_path / "mixed_features.parquet", [
        {"stimulus_id": "x", "model": "m", "feature": "f", "value": 1.0,
         "time": 0.0, "modality": "visual"},
        {"stimulus_id": "x", "model": "m", "feature": "f", "value": 1.0,
         "chunk_idx": 0, "modality": "visual"},
    ])
    with pytest.raises(InputError, match="both a time grid and chunk"):
        classify_store(p)


def test_classify_needs_modality_and_takes_overrides(tmp_path):
    p = _store(tmp_path / "nomod_features.parquet", [
        {"stimulus_id": "x", "model": "m", "feature": "f", "value": 1.0},
    ])
    with pytest.raises(InputError, match="--modality-map m="):
        classify_store(p)
    cls = classify_store(p, {"m": "audio"})
    assert cls["modality"].tolist() == ["audio"]


def test_stream_routing_and_refusals():
    assert stream_for("visual", "untimed") == "movies_frames"
    assert stream_for("visual", "gridded") == "movies_frames"
    assert stream_for("audio", "gridded") == "movies_audio_frames"
    assert stream_for("text", "chunked") == "movies_transcript_words"
    assert stream_for("text", "untimed") == "movies_transcript_words"
    with pytest.raises(InputError, match="gridded text"):
        stream_for("text", "gridded")
    with pytest.raises(InputError, match="no composition rule"):
        stream_for("visual", "chunked")


def test_slug_strips_events_suffix():
    assert slug_for("a/b/sub-01_ses-04_task-X_run-01_events.tsv") == \
        "sub-01_ses-04_task-X_run-01"
    assert slug_for("story_listening.tsv") == "story_listening"


# --------------------------------------------------------------------------
# composition
# --------------------------------------------------------------------------

@pytest.fixture
def composed(events, visual_store, audio_store, text_store, tmp_path):
    out = tmp_path / "run_root"
    summary = build_composed([events], [visual_store, audio_store, text_store],
                             out, window=W)
    return out, summary


def test_untimed_expands_onto_the_grid(composed):
    out, _ = composed
    df = pd.read_parquet(out / "features" / "movies_frames_features.parquet")
    a = df[(df["source_stimulus_id"] == "imgA") & (df["feature"] == "clip_000")]
    assert a["time"].tolist() == [9.0, 9.5, 10.0, 10.5, 11.0, 11.5]
    assert (a["value"] == 1.0).all()
    assert (df["stimulus_id"] == SLUG).all()
    cap = df[(df["model"] == "caption") & df["value_str"].notna()]
    assert set(cap["value_str"]) == {"a picture of imgA", "a picture of imgB"}


def test_gridded_shifts_and_respects_voice(composed):
    out, _ = composed
    df = pd.read_parquet(out / "features" / "movies_audio_frames_features.parquet")
    # 0.6 s words: the store's second frame (0.75) lands on a bin the word
    # covers only 20 % of, so it is left empty (majority-coverage rule)
    cabin = df[df["source_stimulus_id"] == "cabin"]
    assert sorted(cabin["time"]) == [9.25]
    assert (cabin["value"] == 0.5).all()  # nova, never the echo 9.9
    river = df[df["source_stimulus_id"] == "river"]
    assert sorted(river["time"]) == [13.25]  # voice-blind rows joined by id
    assert df.loc[df["time"] == 9.75, "value"].isna().all()


def test_chunked_renumbers_and_takes_the_trial_window(composed):
    out, _ = composed
    df = pd.read_parquet(out / "features" / "movies_transcript_words_features.parquet")
    one = df[df["feature"] == "fasttext_000"].sort_values("onset")
    assert one["chunk_idx"].tolist() == [0, 1]
    assert one["word_idx"].tolist() == [0, 1]
    assert one["onset"].tolist() == [9.0, 13.0]
    assert one["offset"].tolist() == [9.6, 13.6]


def test_empty_bins_are_explicit_nan_rows(composed):
    out, _ = composed
    df = pd.read_parquet(out / "features" / "movies_frames_features.parquet")
    # run_end = 16.0 -> 32 bins; every (model, feature) covers every bin.
    per_feat = df.groupby("feature")["time"].nunique()
    assert (per_feat == 32).all()
    gap = df[(df["time"] == 0.0) & (df["feature"] == "clip_000")]
    assert len(gap) == 1 and np.isnan(gap["value"].iloc[0])
    # audio fill stamps bin centers
    aud = pd.read_parquet(out / "features" / "movies_audio_frames_features.parquet")
    assert aud["time"].nunique() == 32
    assert set(np.round((aud["time"] % W).unique(), 6)) == {0.25}


def test_sparse_skips_the_fill(img_events, visual_store, tmp_path):
    out = tmp_path / "sparse_root"
    build_composed([img_events], [visual_store], out, window=W, sparse=True)
    df = pd.read_parquet(out / "features" / "movies_frames_features.parquet")
    assert df["value"].notna().sum() + df["value_str"].notna().sum() == len(df)
    assert df["time"].min() == 9.0


def test_sidecar_carries_contract(composed, visual_store):
    out, summary = composed
    meta = json.loads(
        (out / "features" / "movies_frames_features.meta.json").read_text())
    assert meta["schema_version"] == COMPOSE_SCHEMA_VERSION
    assert meta["table"] == "composed"
    assert meta["grid"] == {"window": W, "stamp": "start", "fill": "full",
                            "min_coverage": 0.5, "contested_bins": 0}
    assert meta["models"]["clip"]["checkpoint"] == "ViT-test/ckpt"
    assert meta["models"]["clip"]["comparable"] is None
    assert meta["runs"][SLUG]["n_presentations"] == 4
    assert meta["runs"][SLUG]["entities"]["subject"] == "01"
    assert meta["inputs_signature"]["params"]["window"] == W
    assert "experimental time" in meta["time_semantics"]


def test_idempotent_until_inputs_change(img_events, visual_store, tmp_path):
    out = tmp_path / "idem_root"
    s1 = build_composed([img_events], [visual_store], out, window=W)
    assert "up_to_date" not in s1
    s2 = build_composed([img_events], [visual_store], out, window=W)
    assert s2["up_to_date"] is True
    # a changed input (different size) recomposes
    df = pd.read_parquet(visual_store)
    pd.concat([df, df.iloc[[0]].assign(value=5.0, stimulus_id="imgC")]
              ).to_parquet(visual_store, index=False)
    s3 = build_composed([img_events], [visual_store], out, window=W)
    assert "up_to_date" not in s3
    s4 = build_composed([img_events], [visual_store], out, window=W, force=True)
    assert "up_to_date" not in s4


def test_dry_run_writes_nothing(img_events, visual_store, tmp_path):
    out = tmp_path / "dry_root"
    summary = build_composed([img_events], [visual_store], out, window=W,
                             dry_run=True)
    assert summary["dry_run"] is True
    assert not out.exists()
    est = summary["streams"]["movies_frames"]
    assert est["estimated_rows_lower_bound"] > 0


def test_unmatched_presentation_is_an_error(events, visual_store, tmp_path):
    # visual store alone: cabin and river have nowhere to compose
    with pytest.raises(InputError, match="no rows in any given store.*cabin"):
        build_composed([events], [visual_store], tmp_path / "x", window=W)


def test_model_collision_across_stores_is_refused(events, visual_store,
                                                  tmp_path):
    dup = _store(tmp_path / "dup_features.parquet", [
        {"stimulus_id": "cabin", "model": "clip", "feature": "clip_000",
         "value": 1.0, "modality": "visual"},
        {"stimulus_id": "river", "model": "clip", "feature": "clip_000",
         "value": 1.0, "modality": "visual"},
    ])
    with pytest.raises(InputError, match="appears in both"):
        build_composed([events], [visual_store, dup], tmp_path / "x", window=W)


def test_models_subset_must_exist(img_events, visual_store, tmp_path):
    with pytest.raises(InputError, match="not found in any given store"):
        build_composed([img_events], [visual_store], tmp_path / "x", window=W,
                       models=["nope"])


# --------------------------------------------------------------------------
# the no-special-case claim
# --------------------------------------------------------------------------

def test_composed_loads_beside_a_real_movie_table(composed, tmp_path):
    from psytwill.store import align_spaces, load_spaces

    out, _ = composed
    movie_rows = []
    for t in np.arange(0.0, 3.0, W):
        for j in range(2):
            movie_rows.append({"stimulus_id": "some-film", "time": t,
                               "model": "clip", "feature": f"clip_{j:03d}",
                               "value": float(j) + t, "modality": "visual",
                               "extractor": "viz2psy"})
    movie = _store(tmp_path / "movie_features.parquet", movie_rows)

    composed_df = pd.read_parquet(out / "features" / "movies_frames_features.parquet")
    both = tmp_path / "both_features.parquet"
    pd.concat([pd.read_parquet(movie), composed_df], ignore_index=True
              ).to_parquet(both, index=False)

    spaces = load_spaces(both, key=("stimulus_id", "time"), window=W,
                         models=["clip"])
    labels = spaces["clip"].labels
    assert any(lab.startswith("some-film|") for lab in labels)
    assert any(lab.startswith(SLUG + "|") for lab in labels)
    aligned, common = align_spaces(spaces)
    assert len(common) == len(labels)


# --------------------------------------------------------------------------
# runs / CLI
# --------------------------------------------------------------------------

def test_two_files_one_slug_is_refused(events, tmp_path):
    other_dir = tmp_path / "elsewhere"
    other_dir.mkdir()
    twin = other_dir / events.name
    twin.write_text(events.read_text())
    with pytest.raises(InputError, match="distinct name"):
        read_runs([events, twin], None)


def test_onset_column_override_and_missing(events):
    with pytest.raises(InputError, match="--onset-column"):
        read_runs([events], None, onset_column="onset_actual")


def test_cli_compose_json(events, visual_store, audio_store, text_store,
                          tmp_path, capsys):
    from psytwill.cli import main

    out = tmp_path / "cli_root"
    rc = main(["compose", str(events), "--stores", str(visual_store),
               str(audio_store), str(text_store), "-o", str(out), "--window",
               str(W), "--json"])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert set(summary["streams"]) == {"movies_frames", "movies_audio_frames",
                                       "movies_transcript_words"}
    assert (out / "features" / "movies_frames_features.parquet").exists()


# --------------------------------------------------------------------------
# bin coverage
# --------------------------------------------------------------------------

def _one_run(tmp_path, rows, name="sub-01_ses-06_task-TBencoding_run-01"):
    f = tmp_path / f"{name}_events.tsv"
    pd.DataFrame(rows).to_csv(f, sep="\t", index=False)
    return f


def test_untimed_takes_bins_the_item_mostly_covers(visual_store, tmp_path):
    ev = _one_run(tmp_path, [
        {"onset": 9.1, "duration": 3.0, "stimulus_id": "imgA"},   # off-grid
        {"onset": 14.0, "duration": 0.6, "stimulus_id": "imgB"},  # 1.2 bins
    ])
    out = tmp_path / "cov_root"
    build_composed([ev], [visual_store], out, window=W, sparse=True)
    df = pd.read_parquet(out / "features" / "movies_frames_features.parquet")
    a = df[(df["source_stimulus_id"] == "imgA") & (df["feature"] == "clip_000")]
    # 9.0 is 80 % covered (kept), 12.0 only 20 % (dropped)
    assert a["time"].tolist() == [9.0, 9.5, 10.0, 10.5, 11.0, 11.5]
    b = df[(df["source_stimulus_id"] == "imgB") & (df["feature"] == "clip_000")]
    assert b["time"].tolist() == [14.0]


def test_short_presentation_keeps_its_best_bin(audio_store, tmp_path):
    ev = _one_run(tmp_path, [
        {"onset": 9.1, "duration": 0.2, "stimulus_id": "river"},  # 40 % of one bin
    ])
    out = tmp_path / "short_root"
    build_composed([ev], [audio_store], out, window=W, sparse=True)
    df = pd.read_parquet(out / "features" / "movies_audio_frames_features.parquet")
    assert sorted(df["time"]) == [9.25]


def test_min_coverage_is_a_parameter_and_is_validated(events, visual_store,
                                                      audio_store, text_store,
                                                      tmp_path):
    out = tmp_path / "loose_root"
    build_composed([events], [visual_store, audio_store, text_store], out,
                   window=W, min_coverage=0.1, sparse=True)
    df = pd.read_parquet(out / "features" / "movies_audio_frames_features.parquet")
    assert sorted(df.loc[df["source_stimulus_id"] == "cabin", "time"]) == [9.25, 9.75]
    with pytest.raises(InputError, match="min-coverage"):
        build_composed([events], [visual_store], tmp_path / "x", window=W,
                       min_coverage=0.0)


# --------------------------------------------------------------------------
# comparability
# --------------------------------------------------------------------------

def _comp(tmp_path, rows):
    p = tmp_path / "comparability.tsv"
    pd.DataFrame(rows).to_csv(p, sep="\t", index=False)
    return p


def test_comparability_labels_land_in_the_sidecar(img_events, visual_store,
                                                   tmp_path):
    comp = _comp(tmp_path, [
        {"model": "clip", "comparable": "item", "note": "id 1.000"},
        {"model": "notcomposed", "comparable": "none", "note": ""},
    ])
    out = tmp_path / "comp_root"
    s = build_composed([img_events], [visual_store], out, window=W,
                       comparability=comp)
    meta = json.loads(
        (out / "features" / "movies_frames_features.meta.json").read_text())
    assert meta["models"]["clip"]["comparable"] == "item"
    assert meta["models"]["clip"]["comparability_note"] == "id 1.000"
    assert meta["models"]["caption"]["comparable"] is None
    assert meta["comparability"]["table"] == str(comp.resolve())
    assert set(meta["comparability"]["labels"]) == {"item", "item+offset",
                                                    "window", "none"}
    assert s["comparability"]["unlabelled"] == ["caption"]


def test_relabel_recomposes(img_events, visual_store, tmp_path):
    comp = _comp(tmp_path, [{"model": "clip", "comparable": "item"}])
    out = tmp_path / "relabel_root"
    build_composed([img_events], [visual_store], out, window=W, comparability=comp)
    s2 = build_composed([img_events], [visual_store], out, window=W,
                        comparability=comp)
    assert s2["up_to_date"] is True
    _comp(tmp_path, [{"model": "clip", "comparable": "none"}])  # same byte count
    s3 = build_composed([img_events], [visual_store], out, window=W,
                        comparability=comp)
    assert "up_to_date" not in s3
    meta = json.loads(
        (out / "features" / "movies_frames_features.meta.json").read_text())
    assert meta["models"]["clip"]["comparable"] == "none"


@pytest.mark.parametrize("rows, match", [
    ([{"model": "clip", "comparable": "maybe"}], "unknown comparable label"),
    ([{"model": "clip"}], "lacks column"),
    ([{"model": "clip", "comparable": "item"},
      {"model": "clip", "comparable": "none"}], "listed twice"),
])
def test_comparability_table_is_validated(img_events, visual_store, tmp_path,
                                          rows, match):
    comp = _comp(tmp_path, rows)
    with pytest.raises(InputError, match=match):
        build_composed([img_events], [visual_store], tmp_path / "x", window=W,
                       comparability=comp)


def test_missing_comparability_table_is_loud(img_events, visual_store, tmp_path):
    with pytest.raises(InputError, match="comparability table not found"):
        build_composed([img_events], [visual_store], tmp_path / "x", window=W,
                       comparability=tmp_path / "nope.tsv")


# --------------------------------------------------------------------------
# projection families: own stems, shared relations, store-driven stamps
# --------------------------------------------------------------------------

@pytest.fixture
def family_stores(tmp_path):
    """A projection family the way a release writes it: an image table with
    a V block + the V side of a relation, a word table with an L block + the
    L side, and a word-audio table stamped at bin STARTS."""
    img, word, aud = [], [], []
    for sid, v in (("imgA", 1.0), ("imgB", 2.0)):
        img += [{"stimulus_id": sid, "model": "pv", "feature": "pv_000",
                 "value": v, "modality": "visual", "extractor": "psytwill"},
                {"stimulus_id": sid, "model": "pvl", "feature": "pvl_000",
                 "value": 10 * v, "modality": "shared", "extractor": "psytwill"}]
    for i, (sid, v) in enumerate((("cabin", 0.1), ("river", 0.2))):
        word += [{"stimulus_id": sid, "chunk_idx": i, "model": "pl",
                  "feature": "pl_000", "value": v, "modality": "text",
                  "extractor": "psytwill"},
                 {"stimulus_id": sid, "chunk_idx": i, "model": "pvl",
                  "feature": "pvl_000", "value": -v, "modality": "shared",
                  "extractor": "psytwill"}]
        for t in (0.0, 0.5):
            aud.append({"stimulus_id": sid, "time": t, "model": "pa",
                        "feature": "pa_000", "value": v if t == 0.0 else None,
                        "modality": "audio", "extractor": "psytwill"})
    return (_store(tmp_path / "fam_img_features.parquet", img),
            _store(tmp_path / "fam_word_features.parquet", word),
            _store(tmp_path / "fam_aud_features.parquet", aud))


def test_family_stems():
    assert stream_for("visual", "untimed", "fam") == "movies_fam_frames"
    assert stream_for("audio", "gridded", "fam") == "movies_fam_audio_frames"
    assert stream_for("text", "chunked", "fam") == "movies_fam_transcript_chunks"
    with pytest.raises(InputError, match="gridded text"):
        stream_for("text", "gridded", "fam")


def test_shared_modality_follows_its_store(family_stores):
    img, word, _ = family_stores
    assert classify_store(img).set_index("model")["modality"].to_dict() == {
        "pv": "visual", "pvl": "visual"}
    assert classify_store(word).set_index("model")["modality"].to_dict() == {
        "pl": "text", "pvl": "text"}


def test_shared_alone_needs_a_map(tmp_path):
    p = _store(tmp_path / "rel_features.parquet", [
        {"stimulus_id": "x", "model": "r", "feature": "r_0", "value": 1.0,
         "modality": "shared"}])
    with pytest.raises(InputError, match="--modality-map r="):
        classify_store(p)


def test_family_composes_beside_the_battery(events, visual_store, audio_store,
                                            text_store, family_stores, tmp_path):
    out = tmp_path / "run_root"
    build_composed([events], [visual_store, audio_store, text_store], out, window=W)
    feat = out / "features"
    before = {p.name: p.stat().st_mtime_ns for p in feat.iterdir()}
    summary = build_composed([events], list(family_stores), out, window=W,
                             family="fam")
    # the battery tables are untouched; three family tables are added
    assert {p.name: p.stat().st_mtime_ns for p in feat.iterdir()
            if p.name in before} == before
    assert sorted(summary["streams"]) == [
        "movies_fam_audio_frames", "movies_fam_frames",
        "movies_fam_transcript_chunks"]
    # the relation composes once per side, each into its side's stream
    assert summary["models"]["pvl@movies_fam_frames"]["store"] == "fam_img_features.parquet"
    assert summary["models"]["pvl@movies_fam_transcript_chunks"]["store"] == "fam_word_features.parquet"
    assert summary["models"]["pv"]["stream"] == "movies_fam_frames"
    fr = pd.read_parquet(feat / "movies_fam_frames_features.parquet")
    a = fr[(fr["source_stimulus_id"] == "imgA") & (fr["model"] == "pvl")]
    assert a["time"].tolist() == [9.0, 9.5, 10.0, 10.5, 11.0, 11.5]
    assert (a["value"] == 10.0).all()
    tx = pd.read_parquet(feat / "movies_fam_transcript_chunks_features.parquet")
    vl = tx[tx["model"] == "pvl"].sort_values("onset")
    assert vl["value"].tolist() == [-0.1, -0.2]
    assert vl["chunk_idx"].tolist() == [0, 1]


def test_family_signature_leaves_battery_params_alone(img_events, visual_store,
                                                      tmp_path):
    out = tmp_path / "sig_root"
    build_composed([img_events], [visual_store], out, window=W)
    meta = json.loads((out / "features" / "movies_frames_features.meta.json").read_text())
    assert "family" not in meta["inputs_signature"]["params"]


def test_grid_stamp_follows_a_start_stamped_store(events, family_stores, tmp_path):
    out = tmp_path / "stamp_root"
    build_composed([events], list(family_stores), out, window=W, family="fam")
    aud = pd.read_parquet(out / "features" / "movies_fam_audio_frames_features.parquet")
    # fill rows and items alike on bin starts: no 0.25 offsets mixed in
    assert set(np.round((aud["time"] % W).unique(), 6)) == {0.0}
    cabin = aud[aud["source_stimulus_id"] == "cabin"]
    assert cabin["time"].tolist() == [9.0] and cabin["value"].tolist() == [0.1]
    meta = json.loads((out / "features" / "movies_fam_audio_frames_features.meta.json").read_text())
    assert meta["grid"]["stamp"] == "start"


def test_grid_stamp_refuses_mixed_stores(events, audio_store, family_stores,
                                         tmp_path):
    _, _, fam_aud = family_stores
    # same stream, one store on centers and one on starts
    with pytest.raises(InputError, match="disagree on stamping"):
        build_composed([events], [audio_store, fam_aud], tmp_path / "mix",
                       window=W, models=["loudness", "pa"])


def test_grid_stamp_refuses_off_grid():
    from psytwill.compose import grid_stamp
    assert grid_stamp(np.array([0.0, 0.5]), W) == "start"
    assert grid_stamp(np.array([0.25, 0.75]), W) == "center"
    assert grid_stamp(np.array([np.nan]), W) is None
    with pytest.raises(InputError, match="neither on bin starts"):
        grid_stamp(np.array([0.1]), W)


def test_comparability_per_stream_and_explicit_null(events, family_stores,
                                                    tmp_path):
    tsv = tmp_path / "comp.tsv"
    pd.DataFrame([
        {"model": "pv", "stream": "", "comparable": "item", "note": "all item"},
        {"model": "pvl", "stream": "movies_fam_frames", "comparable": "item",
         "note": "V side"},
        {"model": "pvl", "stream": "movies_fam_transcript_chunks",
         "comparable": "", "note": "L side unmeasured"},
        {"model": "pl", "stream": "", "comparable": "", "note": "unmeasured"},
        {"model": "pa", "stream": "", "comparable": "window", "note": "w"},
    ]).to_csv(tsv, sep="\t", index=False)
    out = tmp_path / "comp_root"
    summary = build_composed([events], list(family_stores), out, window=W,
                             family="fam", comparability=tsv)
    assert summary["comparability"]["unlabelled"] == []
    feat = out / "features"
    fr = json.loads((feat / "movies_fam_frames_features.meta.json").read_text())
    tx = json.loads((feat / "movies_fam_transcript_chunks_features.meta.json").read_text())
    assert fr["models"]["pvl"]["comparable"] == "item"
    assert fr["models"]["pv"]["comparable"] == "item"
    assert tx["models"]["pvl"]["comparable"] is None
    assert tx["models"]["pvl"]["comparability_note"] == "L side unmeasured"
    assert tx["models"]["pl"]["comparable"] is None


def test_family_name_is_checked(img_events, visual_store, tmp_path):
    with pytest.raises(InputError, match="--family"):
        build_composed([img_events], [visual_store], tmp_path / "x",
                       window=W, family="Bad-Name")


# --------------------------------------------------------------------------
# regressions
# --------------------------------------------------------------------------

def _events(path, rows):
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)
    return path


def test_a_refused_run_leaves_nothing_that_reads_as_up_to_date(visual_store, tmp_path):
    ev = _events(tmp_path / "sub-01_ses-06_task-T_run-01_events.tsv", [
        {"onset": 0.0, "duration": 1.0, "stimulus_id": "imgA"},
        {"onset": 2.0, "duration": 1.0, "stimulus_id": "imgZ"},  # in no store
    ])
    out = tmp_path / "out"
    for _ in range(2):  # the identical re-run must refuse again, not skip
        with pytest.raises(InputError, match="imgZ"):
            build_composed([ev], [visual_store], out, window=W)
    assert not list(out.rglob("*.parquet"))


def test_chunk_idx_names_one_item_across_text_stores(tmp_path):
    def text(path, model, ids):
        return _store(path, [{"stimulus_id": s, "chunk_idx": 0, "model": model,
                              "feature": f"{model}_000", "value": 1.0,
                              "modality": "text", "extractor": "word2psy"} for s in ids])

    full = text(tmp_path / "full.parquet", "minilm", ["A", "B", "C"])
    part = text(tmp_path / "part.parquet", "gpt2", ["B", "C"])  # lacks A
    ev = _events(tmp_path / "sub-01_ses-07_task-T_run-01_events.tsv", [
        {"onset": 2.0 * i, "duration": 1.0, "stimulus_id": s} for i, s in enumerate("ABC")])
    build_composed([ev], [full, part], tmp_path / "out", window=W)
    t = pd.read_parquet(tmp_path / "out" / "features" / "movies_transcript_words_features.parquet")
    per_chunk = t.groupby("chunk_idx")["source_stimulus_id"].unique()
    assert all(len(v) == 1 for v in per_chunk)  # one item per chunk_idx, whichever store
    assert {int(k): v[0] for k, v in per_chunk.items()} == {0: "A", 1: "B", 2: "C"}


def test_grid_fill_is_per_model(tmp_path):
    rows = [{"stimulus_id": s, "model": m, "feature": f"{m}_000", "value": 1.0,
             "modality": "visual", "extractor": "viz2psy"}
            for m, ids in (("clip", ["A", "B"]), ("gated", ["B"])) for s in ids]
    store = _store(tmp_path / "vis.parquet", rows)
    ev = _events(tmp_path / "sub-01_ses-08_task-T_run-01_events.tsv", [
        {"onset": 0.0, "duration": 1.0, "stimulus_id": "A"},
        {"onset": 2.0, "duration": 1.0, "stimulus_id": "B"}])
    build_composed([ev], [store], tmp_path / "out", window=W)
    t = pd.read_parquet(tmp_path / "out" / "features" / "movies_frames_features.parquet")
    n = t.groupby("model")["time"].nunique()
    assert n["gated"] == n["clip"]  # A's bins are NaN rows for gated, not missing
    gated_a = t[(t["model"] == "gated") & (t["time"] < 1.0)]
    assert len(gated_a) and gated_a["value"].isna().all()


def test_an_unreadable_store_sidecar_is_an_error(tmp_path):
    from psytwill.compose import store_checkpoints

    p = tmp_path / "s.parquet"
    p.write_bytes(b"")
    (tmp_path / "s.meta.json").write_text('{"inputs": [')
    with pytest.raises(InputError, match="sidecar"):
        store_checkpoints(p)


def test_gridded_coverage_is_judged_per_model(tmp_path):
    # one store, two gridded models: "long" has a well-covered bin, "short"
    # only a frame landing on a 20 %-covered one; short's best bin must
    # survive on its own merit
    rows = [{"stimulus_id": "A", "time": t, "model": "long", "feature": "long_000",
             "value": 1.0, "modality": "audio", "extractor": "aud2psy"} for t in (0.25, 0.75)]
    rows.append({"stimulus_id": "A", "time": 0.75, "model": "short", "feature": "short_000",
                 "value": 2.0, "modality": "audio", "extractor": "aud2psy"})
    store = _store(tmp_path / "aud.parquet", rows)
    ev = _events(tmp_path / "sub-01_ses-09_task-T_run-01_events.tsv", [
        {"onset": 10.0, "duration": 0.6, "stimulus_id": "A"}])
    build_composed([ev], [store], tmp_path / "out", window=W, sparse=True)
    t = pd.read_parquet(tmp_path / "out" / "features" / "movies_audio_frames_features.parquet")
    assert set(t["model"]) == {"long", "short"}


@pytest.mark.parametrize("dur", ["n/a", "-1.0", "inf"])
def test_a_presentation_without_a_usable_duration_is_refused(visual_store, tmp_path, dur):
    ev = tmp_path / "sub-01_ses-10_task-T_run-01_events.tsv"
    ev.write_text(f"onset\tduration\tstimulus_id\n0.0\t1.0\timgA\n2.0\t{dur}\timgB\n")
    with pytest.raises(InputError, match="duration"):
        read_runs([ev], None)


def test_a_zero_duration_presentation_is_kept_and_counted(tmp_path):
    # an impulse event (duration 0, legal in BIDS) beside a positive-duration
    # showing of the same id: read, covering no bin, and counted per run
    ev = tmp_path / "sub-01_ses-10_task-T_run-01_events.tsv"
    ev.write_text("onset\tduration\tstimulus_id\n10.0\t0.0\tclip-a\n20.0\t30.0\tclip-a\n")
    pres, runs = read_runs([ev], None)
    assert len(pres) == 2
    (info,) = runs.values()
    assert info["n_presentations"] == 2 and info["n_zero_duration"] == 1
    rows = [{"stimulus_id": "clip-a", "time": t, "model": "m", "feature": "m_000",
             "value": 1.0, "modality": "audio", "extractor": "aud2psy"} for t in (0.25, 0.75)]
    store = _store(tmp_path / "aud.parquet", rows)
    build_composed([ev], [store], tmp_path / "out", window=W, sparse=True)
    feat = tmp_path / "out" / "features"
    t = pd.read_parquet(feat / "movies_audio_frames_features.parquet")
    assert len(t) and (t["time"] >= 20.0).all()  # the impulse row covers no bin
    meta = json.loads((feat / "movies_audio_frames_features.meta.json").read_text())
    assert meta["runs"][next(iter(runs))]["n_zero_duration"] == 1


def test_an_edit_that_keeps_the_size_recomposes(img_events, visual_store, tmp_path):
    import os

    out = tmp_path / "same_size_root"
    build_composed([img_events], [visual_store], out, window=W)
    text = img_events.read_text()
    edited = text.replace("13.0", "15.0")
    assert edited != text and len(edited) == len(text)
    st = img_events.stat()
    img_events.write_text(edited)
    os.utime(img_events, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert "up_to_date" not in build_composed([img_events], [visual_store], out, window=W)


def test_grid_stamp_refuses_a_mix_of_starts_and_centers():
    from psytwill.compose import grid_stamp
    with pytest.raises(InputError, match="neither on bin starts"):
        grid_stamp(np.array([0.0, 0.25]), W)


def test_a_presentation_in_a_voice_no_store_holds_is_unmatched(tmp_path):
    rows = [{"stimulus_id": "cabin", "voice": "nova", "time": 0.25, "model": "loudness",
             "feature": "loudness_rms", "value": 1.0, "modality": "audio", "extractor": "aud2psy"}]
    store = _store(tmp_path / "aud.parquet", rows)
    ev = _events(tmp_path / "sub-01_ses-11_task-T_run-01_events.tsv", [
        {"onset": 0.0, "duration": 0.5, "stimulus_id": "cabin", "voice": "nova"},
        {"onset": 2.0, "duration": 0.5, "stimulus_id": "cabin", "voice": "echo"}])
    with pytest.raises(InputError, match="cabin"):
        build_composed([ev], [store], tmp_path / "out", window=W)


def test_family_name_with_a_trailing_newline_is_refused(img_events, visual_store, tmp_path):
    with pytest.raises(InputError, match="--family"):
        build_composed([img_events], [visual_store], tmp_path / "x", window=W, family="fam\n")


def test_gridded_bin_zero_lands_where_untimed_rows_start(tmp_path):
    # an off-grid onset: bin 10.0 is only 20 % covered, so the item's first
    # bin is 10.5, for its gridded frames as for its untimed rows
    rows = [{"stimulus_id": s, "time": t, "model": "frames", "feature": "frames_000",
             "value": float(i), "modality": "audio", "extractor": "aud2psy"}
            for s, n in (("one", 1), ("three", 3)) for i, t in enumerate(0.25 + W * np.arange(n))]
    aud = _store(tmp_path / "aud.parquet", rows)
    img = _store(tmp_path / "img.parquet", [
        {"stimulus_id": s, "model": "static", "feature": "static_000", "value": 1.0,
         "modality": "audio", "extractor": "aud2psy"} for s in ("one", "three")])
    ev = _events(tmp_path / "sub-01_ses-11_task-T_run-01_events.tsv", [
        {"onset": 10.4, "duration": 0.45, "stimulus_id": "one"},
        {"onset": 20.4, "duration": 1.5, "stimulus_id": "three"}])
    build_composed([ev], [aud, img], tmp_path / "out", window=W, sparse=True)
    t = pd.read_parquet(tmp_path / "out" / "features" / "movies_audio_frames_features.parquet")
    def times(sid, model):
        return t[(t["source_stimulus_id"] == sid) & (t["model"] == model)]
    assert times("one", "frames")["time"].tolist() == times("one", "static")["time"].tolist() == [10.75]
    three = times("three", "frames").sort_values("time")
    assert three["time"].tolist() == times("three", "static")["time"].tolist() == [20.75, 21.25, 21.75]
    assert three["value"].tolist() == [0.0, 1.0, 2.0]  # no internal frame is lost


def test_an_on_grid_gridded_item_is_not_moved(tmp_path):
    rows = [{"stimulus_id": "A", "time": t, "model": "m", "feature": "m_000", "value": 1.0,
             "modality": "audio", "extractor": "aud2psy"} for t in (0.25, 0.75)]
    store = _store(tmp_path / "aud.parquet", rows)
    ev = _events(tmp_path / "sub-01_ses-12_task-T_run-01_events.tsv", [
        {"onset": 10.0, "duration": 1.0, "stimulus_id": "A"},
        {"onset": 13.1, "duration": 0.2, "stimulus_id": "A"}])  # covers no bin by half
    build_composed([ev], [store], tmp_path / "out", window=W, sparse=True)
    t = pd.read_parquet(tmp_path / "out" / "features" / "movies_audio_frames_features.parquet")
    assert sorted(t["time"]) == [10.25, 10.75, 13.25]


def test_a_contested_bin_has_one_owner_and_is_counted(tmp_path):
    # run 1: two short items in bin 10.0 (a coverage tie -> the later onset),
    # and a longer item beside a short one in bin 20.0 (larger coverage wins);
    # run 2: adjacent items each covering half of bin 30.5 (tie -> later)
    ids = ("a", "b", "c", "d", "e", "f")
    img = _store(tmp_path / "img.parquet", [
        {"stimulus_id": s, "model": "static", "feature": "static_000", "value": float(i),
         "modality": "visual", "extractor": "viz2psy"} for i, s in enumerate(ids)])
    aud = _store(tmp_path / "aud.parquet", [
        {"stimulus_id": s, "time": t, "model": "frames", "feature": "frames_000",
         "value": float(i), "modality": "audio", "extractor": "aud2psy"}
        for i, s in enumerate(ids) for t in (0.25, 0.75)])
    ev1 = _events(tmp_path / "sub-01_ses-13_task-T_run-01_events.tsv", [
        {"onset": 10.0, "duration": 0.1, "stimulus_id": "a"},
        {"onset": 10.3, "duration": 0.1, "stimulus_id": "b"},
        {"onset": 20.0, "duration": 0.3, "stimulus_id": "c"},
        {"onset": 20.3, "duration": 0.1, "stimulus_id": "d"}])
    ev2 = _events(tmp_path / "sub-01_ses-13_task-T_run-02_events.tsv", [
        {"onset": 30.0, "duration": 0.75, "stimulus_id": "e"},
        {"onset": 30.75, "duration": 0.75, "stimulus_id": "f"}])
    build_composed([ev1, ev2], [img, aud], tmp_path / "out", window=W, sparse=True)
    feat = tmp_path / "out" / "features"
    for stem, model, offset in (("movies_frames", "static", 0.0),
                                ("movies_audio_frames", "frames", W / 2)):
        t = pd.read_parquet(feat / f"{stem}_features.parquet")
        assert not t.duplicated(["stimulus_id", "time", "model", "feature"]).any()
        owner = dict(zip(t["time"] - offset, t["source_stimulus_id"]))
        assert owner[10.0] == "b" and owner[20.0] == "c"
        assert owner[30.0] == "e" and owner[30.5] == "f" and owner[31.0] == "f"
        meta = json.loads((feat / f"{stem}_features.meta.json").read_text())
        assert meta["grid"]["contested_bins"] == 3


def test_a_contested_bin_has_one_owner_across_models(tmp_path):
    # a carries two models and b only one; they tie on bin 10.0, so the later
    # onset (b) owns the whole bin: no model may keep a's rows there
    def rows(models, **extra):
        return [{"stimulus_id": s, "model": m, "feature": f"{m}_000", "value": float(i),
                 **extra} for i, (s, m) in enumerate(models)]
    pairs = [("a", "m1"), ("a", "m2"), ("b", "m1")]
    img = _store(tmp_path / "img.parquet",
                 rows(pairs, modality="visual", extractor="viz2psy"))
    aud = _store(tmp_path / "aud.parquet", [
        {**r, "time": t} for r in rows([(s, "g" + m[1:]) for s, m in pairs],
                                       modality="audio", extractor="aud2psy")
        for t in (0.25, 0.75)])
    ev = _events(tmp_path / "sub-01_ses-13_task-T_run-01_events.tsv", [
        {"onset": 10.0, "duration": 0.1, "stimulus_id": "a"},
        {"onset": 10.3, "duration": 0.1, "stimulus_id": "b"}])
    build_composed([ev], [img, aud], tmp_path / "out", window=W, sparse=True)
    feat = tmp_path / "out" / "features"
    for stem in ("movies_frames", "movies_audio_frames"):
        t = pd.read_parquet(feat / f"{stem}_features.parquet")
        assert not t.duplicated(["stimulus_id", "time", "model", "feature"]).any()
        per_bin = t.groupby(["stimulus_id", "time"])["source_stimulus_id"].nunique()
        assert (per_bin == 1).all()
        assert set(t["source_stimulus_id"]) == {"b"}
        meta = json.loads((feat / f"{stem}_features.meta.json").read_text())
        assert meta["grid"]["contested_bins"] == 1


def test_full_grid_keeps_a_model_whose_only_carrier_loses_every_bin(tmp_path):
    # a carries m1 and m2, b only m1; b owns the one bin a kept, so m2 has no
    # composed rows left. The filled grid must still write m2 as NaN rows.
    def rows(models, **extra):
        return [{"stimulus_id": s, "model": m, "feature": f"{m}_000", "value": float(i),
                 **extra} for i, (s, m) in enumerate(models)]
    pairs = [("a", "m1"), ("a", "m2"), ("b", "m1")]
    img = _store(tmp_path / "img.parquet",
                 rows(pairs, modality="visual", extractor="viz2psy"))
    aud = _store(tmp_path / "aud.parquet", [
        {**r, "time": t} for r in rows([(s, "g" + m[1:]) for s, m in pairs],
                                       modality="audio", extractor="aud2psy")
        for t in (0.25, 0.75)])
    ev = _events(tmp_path / "sub-01_ses-13_task-T_run-01_events.tsv", [
        {"onset": 10.0, "duration": 0.1, "stimulus_id": "a"},
        {"onset": 10.3, "duration": 0.1, "stimulus_id": "b"}])
    build_composed([ev], [img, aud], tmp_path / "out", window=W, sparse=False)
    feat = tmp_path / "out" / "features"
    for stem, lost in (("movies_frames", "m2"), ("movies_audio_frames", "g2")):
        t = pd.read_parquet(feat / f"{stem}_features.parquet")
        meta = json.loads((feat / f"{stem}_features.meta.json").read_text())
        assert set(t["model"]) == set(meta["models"])
        assert not t.duplicated(["stimulus_id", "time", "model", "feature"]).any()
        gone = t[t["model"] == lost]
        kept = t[t["model"] != lost]
        assert len(gone) and gone["value"].isna().all()
        assert gone["source_stimulus_id"].isna().all()
        assert set(gone["time"]) == set(kept["time"])


# --------------------------------------------------------------------------
# vectorised helpers match the earlier implementations
# --------------------------------------------------------------------------

def _number_chunks_tuple_reference(out):
    """The earlier _number_chunks: factorize row tuples."""
    out = out.sort_values(["_slug", "_ord", "_src_chunk", "_src_word"],
                          kind="stable").reset_index(drop=True)
    chunk_key = out[["_slug", "_ord", "_src_chunk"]].apply(tuple, axis=1)
    word_key = out[["_slug", "_ord", "_src_chunk", "_src_word"]].apply(tuple, axis=1)
    for name, key in (("chunk_idx", chunk_key), ("word_idx", word_key)):
        codes = pd.Series(pd.factorize(key)[0], index=out.index)
        out[name] = codes - codes.groupby(out["_slug"]).transform("min")
    return out


@pytest.mark.parametrize("n", [1, 7, 400])
def test_number_chunks_matches_tuple_factorize(n):
    from psytwill.compose import _number_chunks

    rng = np.random.default_rng(n)
    frame = pd.DataFrame({
        "_slug": rng.choice(["run-b", "run-a", "run-c"], n),
        "_ord": rng.integers(0, 4, n),
        "_src_chunk": rng.integers(0, 3, n).astype(float),  # ties on every key
        "_src_word": rng.choice([0.0, 1.0, 2.0], n),
        "model": rng.choice(["m1", "m2"], n),
        "value": rng.standard_normal(n),
    }, index=rng.permutation(n) + 10)  # a non-range index
    pd.testing.assert_frame_equal(_number_chunks(frame.copy()),
                                  _number_chunks_tuple_reference(frame.copy()))


def _fill_grid_scan_reference(frame, runs, window, stamp, feats=None):
    """The earlier fill_grid: one boolean scan of the frame per run."""
    from psytwill.compose import _FEATURE_META, FEATURE_COLUMNS, SOURCE_COLUMN

    if feats is None:
        if not len(frame):
            return frame
        feats = frame[_FEATURE_META]
    feats = feats[_FEATURE_META].drop_duplicates()
    if not len(feats):
        return frame
    offset = window / 2 if stamp == "center" else 0.0
    fills = []
    for slug, info in runs.items():
        n_bins = int(np.ceil(info["run_end"] / window - 1e-9))
        if n_bins <= 0:
            continue
        have = frame.loc[frame["stimulus_id"] == slug, ["model", "time"]]
        bins = np.floor(have["time"].to_numpy(dtype=float) / window + 1e-9).astype(int)
        by_model = pd.Series(bins).groupby(have["model"].astype(str).to_numpy())
        occupied = {m: set(b) for m, b in by_model}
        for model, mfeats in feats.groupby(feats["model"].astype(str), sort=False):
            missing = np.array(sorted(set(range(n_bins)) - occupied.get(model, set())))
            if not len(missing):
                continue
            times = missing * window + offset
            fills.append(pd.DataFrame({"stimulus_id": slug, "time": np.repeat(
                times, len(mfeats))}).assign(**{
                    c: np.tile(mfeats[c].to_numpy(), len(times))
                    for c in mfeats.columns}))
    if not fills:
        return frame
    fill = pd.concat(fills, ignore_index=True)
    fill["value"] = np.nan
    fill["value_str"] = pd.NA
    for c in FEATURE_COLUMNS + [SOURCE_COLUMN]:
        if c not in fill.columns:
            fill[c] = pd.NA if c in ("voice", "value_str", SOURCE_COLUMN) else np.nan
    return pd.concat([frame, fill], ignore_index=True)


def _composed_frame(rows):
    from psytwill.compose import FEATURE_COLUMNS, SOURCE_COLUMN

    df = pd.DataFrame(rows)
    for c in FEATURE_COLUMNS + [SOURCE_COLUMN]:
        if c not in df.columns:
            df[c] = pd.NA if c in ("voice", "value_str", SOURCE_COLUMN) else np.nan
    return df[FEATURE_COLUMNS + [SOURCE_COLUMN]]


@pytest.mark.parametrize("stamp", ["start", "center"])
def test_fill_grid_matches_the_per_run_scan(stamp):
    from psytwill.compose import _FEATURE_META, fill_grid

    off = W / 2 if stamp == "center" else 0.0
    rows = []
    for slug, bins in (("run-b", [0, 1, 1, 4]), ("run-a", [2, 3, 9, -1])):  # 9 past the run, -1 before
        for b in bins:
            for m, f in (("m1", "m1_000"), ("m1", "m1_001"), ("m2", "m2_000")):
                if m == "m2" and b % 2:
                    continue  # m2 leaves odd bins empty
                rows.append(dict(stimulus_id=slug, time=b * W + off, model=m, feature=f,
                                 modality="visual", extractor="x", extractor_version="1",
                                 value=1.0, source_stimulus_id="item"))
    frame = _composed_frame(rows)
    runs = {"run-a": {"run_end": 3.2}, "run-b": {"run_end": 2.5},
            "run-absent": {"run_end": 1.0}, "run-zero": {"run_end": 0.0}}
    feats = pd.concat([frame[_FEATURE_META], pd.DataFrame(
        [dict(model="m3", feature="m3_000", modality="visual", extractor="x",
              extractor_version="1")])], ignore_index=True)  # a model with no rows left
    for fe in (None, feats):
        pd.testing.assert_frame_equal(fill_grid(frame, runs, W, stamp, fe),
                                      _fill_grid_scan_reference(frame, runs, W, stamp, fe))
    empty = frame.iloc[0:0]
    pd.testing.assert_frame_equal(fill_grid(empty, runs, W, stamp, feats),
                                  _fill_grid_scan_reference(empty, runs, W, stamp, feats))
    pd.testing.assert_frame_equal(fill_grid(empty, runs, W, stamp),
                                  _fill_grid_scan_reference(empty, runs, W, stamp))


def test_stream_stamps_read_each_store_once_per_stream(monkeypatch):
    """Stamps equal a fresh read per model; each store is read once per stream
    and dropped after its last model, so reads are not all held at once."""
    from pathlib import Path

    from psytwill import compose

    w = 0.5
    data = {
        Path("s1"): pd.DataFrame({"time": [0.0, 0.5, 0.25, 0.75], "model": ["a", "a", "b", "b"]}),
        Path("s2"): pd.DataFrame({"time": [1.0, 1.5, np.nan], "model": ["c", "c", "d"]}),
        Path("s3"): pd.DataFrame({"time": [0.25], "model": ["e"]}),
    }

    def plan(model, store, stream, modality="audio", grain="gridded"):
        return {"model": model, "store": Path(store), "stream": stream,
                "modality": modality, "grain": grain}

    plans = [
        plan("a", "s1", "movies_frames", "visual"),
        plan("c", "s2", "movies_frames", "visual"),
        plan("x", "s1", "movies_frames", "visual", grain="untimed"),
        plan("d", "s2", "movies_frames", "visual"),
        plan("b", "s1", "movies_audio_frames"),
        plan("e", "s3", "movies_audio_frames"),
        plan("t", "s1", "movies_transcript_words", "text", grain="chunked"),
        plan("z", "s3", "movies_fam_audio_frames", grain="untimed"),
    ]
    import weakref

    reads, live, held_at_read = [], [], []

    def fake_pq(store, cols, ids=None):
        assert cols == ["time", "model"]
        held_at_read.append(sum(r() is not None for r in live))
        reads.append(store)
        df = data[store].copy()
        live.append(weakref.ref(df))
        return df

    monkeypatch.setattr(compose, "_pq", fake_pq)
    got = compose._stream_stamps(plans, w, ["i"])
    # the earlier code: one read per gridded model
    ref = {}
    for stem in sorted({p["stream"] for p in plans}):
        sp = [p for p in plans if p["stream"] == stem]
        if all(p["modality"] == "text" for p in sp):
            continue
        found = {}
        for p in sp:
            if p["grain"] == "gridded":
                t = data[p["store"]]
                st = compose.grid_stamp(t.loc[t["model"] == p["model"], "time"].to_numpy(), w)
                if st is not None:
                    found[p["model"]] = st
        ref[stem] = (found.popitem()[1] if found
                     else compose.STREAM_STAMP[compose.GRID_STREAMS[sp[0]["modality"]]])
    assert got == ref == {"movies_audio_frames": "center", "movies_frames": "start",
                          "movies_fam_audio_frames": "center"}
    assert reads == [Path("s1"), Path("s3"), Path("s1"), Path("s2")]
    # at most the frame the previous model was stamped from is still alive
    assert max(held_at_read) <= 1
