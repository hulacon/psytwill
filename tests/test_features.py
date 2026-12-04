"""`psytwill features` — the long-form feature table (Contract B §4.2.4).

Fixtures reuse the contract-test shapes (CSV + §4.1 sidecar per
extractor). CSV outputs are exercised throughout so the suite stays free
of a pyarrow dependency; one test covers parquet and skips without it.
"""

import json

import numpy as np
import pandas as pd
import pytest

from psytwill.exceptions import InputError, SpaceError
from psytwill.features import (
    FEATURES_SCHEMA_VERSION,
    KEY_COLUMNS,
    OUTPUT_COLUMNS,
    build_features,
)

CLIP_CKPT = "ViT-B-32/laion2b_s34b_b79k"


def _write(path, df, sidecar=None):
    df.to_csv(path, index=False)
    if sidecar is not None:
        path.with_suffix(".meta.json").write_text(json.dumps(sidecar))
    return path


def image_fixture(tmp_path, checkpoint=CLIP_CKPT, name="img_scores.csv"):
    """viz2psy-shaped: stimulus rows, clip embedding + scalar + string."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "stimulus_id": [f"shared{i:04d}_nsd{i:05d}" for i in range(4)],
        "filename": [f"shared{i:04d}_nsd{i:05d}.png" for i in range(4)],
        **{f"clip_{i:03d}": rng.normal(size=4) for i in range(4)},
        "resmem_memorability": rng.uniform(size=4),
        "caption_text": [f"a photo of thing {i}" for i in range(4)],
    })
    sidecar = {
        "schema_version": "1.0",
        "extractor": "viz2psy",
        "extractor_version": "0.7.0",
        "models": {
            "clip": {"checkpoint": checkpoint},
            "resmem": {"checkpoint": "resmem-pretrained"},
            "caption": {"checkpoint": "Salesforce/blip-image-captioning-large",
                        "dtype": "string"},
        },
    }
    return _write(tmp_path / name, df, sidecar)


def frames_fixture(tmp_path):
    """aud2psy-shaped: one movie, time-resolved rows, voice absent."""
    rng = np.random.default_rng(1)
    df = pd.DataFrame({
        "stimulus_id": ["adventure-time"] * 3,
        "time": [0.25, 0.75, 1.25],
        **{f"ebind_audio_{i:04d}": rng.normal(size=3) for i in range(4)},
    })
    sidecar = {
        "schema_version": "1.0",
        "extractor": "aud2psy",
        "extractor_version": "0.13.1",
        "models": {"ebind_audio": {"checkpoint": "encord-team/ebind-full"}},
    }
    return _write(tmp_path / "movie_frames.csv", df, sidecar)


def test_long_table_schema_and_keys(tmp_path):
    out = tmp_path / "features.csv"
    summary = build_features([image_fixture(tmp_path)], out)
    table = pd.read_csv(out)
    assert list(table.columns) == OUTPUT_COLUMNS
    # 4 stimuli x (4 clip + 1 resmem + 1 caption) = 24 rows
    assert len(table) == 24 == summary["rows"]
    assert set(table["model"]) == {"clip", "resmem", "caption"}
    assert (table["modality"] == "visual").all()
    assert (table["extractor"] == "viz2psy").all()
    # String feature lands in value_str, not dropped and not in value.
    captions = table[table["feature"] == "caption_text"]
    assert captions["value"].isna().all()
    assert captions["value_str"].str.startswith("a photo").all()
    # Sidecar carries the features-table schema + provenance.
    meta = json.loads((tmp_path / "features.meta.json").read_text())
    assert meta["schema_version"] == FEATURES_SCHEMA_VERSION
    assert meta["table"] == "features"
    assert meta["output"]["key_columns"] == KEY_COLUMNS
    assert meta["inputs"][0]["models"]["clip"]["checkpoint"] == CLIP_CKPT


def test_multi_input_and_time_key(tmp_path):
    out = tmp_path / "features.csv"
    build_features([image_fixture(tmp_path), frames_fixture(tmp_path)], out)
    table = pd.read_csv(out)
    frames = table[table["model"] == "ebind_audio"]
    assert (frames["modality"] == "audio").all()
    assert sorted(frames["time"].unique()) == [0.25, 0.75, 1.25]
    # Image rows keep a null time; key uniqueness holds across inputs.
    assert table[table["model"] == "clip"]["time"].isna().all()
    assert not table.duplicated(subset=KEY_COLUMNS).any()


def test_duplicate_keys_refused(tmp_path):
    a = image_fixture(tmp_path, name="a.csv")
    b = image_fixture(tmp_path, name="b.csv")
    with pytest.raises(InputError, match="duplicate feature key"):
        build_features([a, b], tmp_path / "features.csv")


def test_checkpoint_mismatch_refused(tmp_path):
    a = image_fixture(tmp_path, name="a.csv")
    b = image_fixture(tmp_path, checkpoint="ViT-L-14/openai", name="b.csv")
    with pytest.raises(SpaceError, match="Checkpoint mismatch"):
        build_features([a, b], tmp_path / "features.csv")


def test_legacy_input_null_provenance(tmp_path):
    rng = np.random.default_rng(2)
    df = pd.DataFrame({
        "chunk_label": [f"c{i}" for i in range(3)],
        **{f"minilm_{i:03d}": rng.normal(size=3) for i in range(3)},
    })
    csv = _write(tmp_path / "plain.csv", df)
    with pytest.warns(UserWarning):
        summary = build_features([csv], tmp_path / "features.csv")
    table = pd.read_csv(tmp_path / "features.csv")
    # No sidecar: embedding detection still attributes the model; the
    # provenance columns stay null and the label chain fills stimulus_id.
    assert (table["model"] == "minilm").all()
    assert table["extractor"].isna().all() and table["modality"].isna().all()
    assert set(table["stimulus_id"]) == {"c0", "c1", "c2"}
    assert summary["inputs"][0]["label_column"] == "chunk_label"


def test_unattributed_column_kept_with_null_model(tmp_path):
    csv = image_fixture(tmp_path)
    df = pd.read_csv(csv)
    df["mystery_score"] = 0.5
    df.to_csv(csv, index=False)
    with pytest.warns(UserWarning, match="mystery_score"):
        build_features([csv], tmp_path / "features.csv")
    table = pd.read_csv(tmp_path / "features.csv")
    mystery = table[table["feature"] == "mystery_score"]
    assert len(mystery) == 4 and mystery["model"].isna().all()


def test_bad_output_suffix_states_fix(tmp_path):
    with pytest.raises(InputError, match=r"\.parquet"):
        build_features([image_fixture(tmp_path)], tmp_path / "features.xlsx")


def test_parquet_roundtrip(tmp_path):
    pytest.importorskip("pyarrow")
    out = tmp_path / "features.parquet"
    build_features([image_fixture(tmp_path), frames_fixture(tmp_path)], out)
    table = pd.read_parquet(out)
    assert list(table.columns) == OUTPUT_COLUMNS
    assert str(table["value"].dtype) == "float64"
    assert str(table["time"].dtype) == "float64"


def test_cli_features_verb(tmp_path, capsys):
    from psytwill.cli import main

    csv = image_fixture(tmp_path)
    out = tmp_path / "features.csv"
    assert main(["features", str(csv), "-o", str(out)]) == 0
    assert out.exists() and out.with_suffix(".meta.json").exists()
    stdout = capsys.readouterr().out
    assert "24 rows" in stdout and "3 models" in stdout


# --------------------------------------------------------------------------
# Streaming writes (psytwill 0.5.0)
#
# build_features used to melt every input, concat, then write. On the
# MMMData store that is ~302 M rows at ~450 B/row resident -- ~135 GB, which
# no node has. Inputs are now melted and written one at a time, so peak
# memory tracks the largest single input instead of the total. These cover
# the guarantees that rewrite had to preserve.
# --------------------------------------------------------------------------

def test_one_row_group_per_input(tmp_path):
    """The streaming write is observable: N inputs -> N parquet row groups."""
    pq = pytest.importorskip("pyarrow.parquet")
    inputs = [image_fixture(tmp_path, name=f"s{i}.csv") for i in range(3)]
    # Disambiguate so the three inputs do not collide on the key.
    for i, path in enumerate(inputs):
        df = pd.read_csv(path)
        df["stimulus_id"] = df["stimulus_id"] + f"_r{i}"
        df.to_csv(path, index=False)

    out = tmp_path / "features.parquet"
    build_features(inputs, out)
    assert pq.ParquetFile(out).num_row_groups == 3


def test_refusal_leaves_no_output_and_no_partial(tmp_path):
    """A mid-stream refusal must not leave a truncated table behind."""
    a = image_fixture(tmp_path, name="a.csv")
    b = image_fixture(tmp_path, checkpoint="ViT-L-14/openai", name="b.csv")
    out = tmp_path / "features.parquet"
    with pytest.raises(SpaceError):
        build_features([a, b], out)
    assert not out.exists()
    assert not list(tmp_path.glob("*.partial"))


def test_refusal_does_not_clobber_an_existing_table(tmp_path):
    """The previous good table survives a failed rebuild."""
    good = image_fixture(tmp_path, name="good.csv")
    out = tmp_path / "features.parquet"
    build_features([good], out)
    before = out.read_bytes()

    a = image_fixture(tmp_path, name="a.csv")
    b = image_fixture(tmp_path, checkpoint="ViT-L-14/openai", name="b.csv")
    with pytest.raises(SpaceError):
        build_features([a, b], out)
    assert out.read_bytes() == before


def test_streaming_matches_a_single_concat(tmp_path):
    """Row-for-row equality with the pre-streaming semantics."""
    inputs = [image_fixture(tmp_path, name=f"s{i}.csv") for i in range(3)]
    for i, path in enumerate(inputs):
        df = pd.read_csv(path)
        df["stimulus_id"] = df["stimulus_id"] + f"_r{i}"
        df.to_csv(path, index=False)

    out = tmp_path / "features.csv"
    summary = build_features(inputs, out)
    table = pd.read_csv(out)

    # The reference: melt each input and concat, the way it used to work.
    from psytwill.features import MODALITY_MAP, _coerce, _melt_input
    parts = [_melt_input(p, MODALITY_MAP)[0] for p in inputs]
    expected = _coerce(pd.concat(parts, ignore_index=True))

    assert len(table) == len(expected) == summary["rows"]
    assert list(table.columns) == OUTPUT_COLUMNS
    assert table["feature"].tolist() == expected["feature"].tolist()
    assert table["stimulus_id"].tolist() == expected["stimulus_id"].tolist()


def test_meta_totals_are_accumulated_not_recomputed(tmp_path):
    """rows / n_stimuli / models come from the stream, not a resident table."""
    inputs = [image_fixture(tmp_path, name=f"s{i}.csv") for i in range(2)]
    for i, path in enumerate(inputs):
        df = pd.read_csv(path)
        df["stimulus_id"] = df["stimulus_id"] + f"_r{i}"
        df.to_csv(path, index=False)

    out = tmp_path / "features.csv"
    summary = build_features(inputs, out)
    table = pd.read_csv(out)
    meta = json.loads((tmp_path / "features.meta.json").read_text())

    assert meta["output"]["rows"] == len(table) == summary["rows"]
    assert meta["n_stimuli"] == table["stimulus_id"].nunique() == 8
    assert meta["models"] == sorted(table["model"].dropna().unique())


def test_duplicate_detection_survives_a_hash_collision(tmp_path, monkeypatch):
    """Candidate collisions are confirmed against real keys, not trusted.

    _key_hash is 64-bit, so distinct keys can collide. Forcing every row to
    one hash must not manufacture a duplicate that is not there.
    """
    import psytwill.features as F

    inputs = [image_fixture(tmp_path, name=f"s{i}.csv") for i in range(2)]
    for i, path in enumerate(inputs):
        df = pd.read_csv(path)
        df["stimulus_id"] = df["stimulus_id"] + f"_r{i}"
        df.to_csv(path, index=False)

    monkeypatch.setattr(
        F, "_key_hash", lambda table: np.zeros(len(table), dtype="uint64")
    )
    out = tmp_path / "features.csv"
    build_features(inputs, out)          # must NOT raise
    assert out.exists()


def test_real_duplicates_still_refused_across_many_inputs(tmp_path):
    """The exact check runs only on suspects, but still catches them."""
    inputs = [image_fixture(tmp_path, name=f"s{i}.csv") for i in range(4)]
    for i, path in enumerate(inputs[1:3], start=1):
        df = pd.read_csv(path)
        df["stimulus_id"] = df["stimulus_id"] + f"_r{i}"
        df.to_csv(path, index=False)
    # inputs[0] and inputs[3] keep the same ids -> one real collision, found
    # only after two unrelated inputs have already streamed out.
    with pytest.raises(InputError, match="duplicate feature key"):
        build_features(inputs, tmp_path / "features.csv")


def test_duplicate_confirmation_is_bounded(tmp_path, monkeypatch):
    """Confirming duplicates must not materialise the whole suspect set.

    When a column is duplicated across every input the suspect set is the
    table -- tens of millions of rows in the MMMData store. An unbounded
    confirmation pass OOMed a 32 GB job; only a sample is inspected now.
    """
    import psytwill.features as F

    monkeypatch.setattr(F, "DUP_CONFIRM_HASHES", 2)
    seen = []
    real_melt = F._melt_input

    def counting_melt(path, mm):
        seen.append(str(path))
        return real_melt(path, mm)

    monkeypatch.setattr(F, "_melt_input", counting_melt)

    # Four identical inputs: every key collides, four ways.
    inputs = [image_fixture(tmp_path, name=f"s{i}.csv") for i in range(4)]
    with pytest.raises(InputError, match="duplicate feature key"):
        build_features(inputs, tmp_path / "features.csv")

    # 4 melts to stream + at most 4 to confirm; never a re-melt per suspect.
    assert len(seen) <= 8


def test_duplicate_count_is_reported_from_the_hash_pass(tmp_path):
    """The count covers all duplicates, not just the confirmed sample."""
    inputs = [image_fixture(tmp_path, name=f"s{i}.csv") for i in range(3)]
    with pytest.raises(InputError) as exc:
        build_features(inputs, tmp_path / "features.csv")
    # 3 identical inputs -> 2 excess rows per key across all keys.
    one = build_features([inputs[0]], tmp_path / "one.csv")
    assert f"~{one['rows'] * 2} duplicate" in str(exc.value)


# --------------------------------------------------------------------------
# Structural ordinals in the key, and empty inputs (psytwill 0.6.0)
# --------------------------------------------------------------------------

def text_fixture(tmp_path, name, n_chunks=2, words_per_chunk=3, timed=False):
    """word2psy-shaped word-level table: untimed unless asked otherwise.

    word2psy times nothing -- only aud2psy transcripts carry real onsets --
    so the default here is the shape that actually dominates the store.
    """
    rows = []
    for c in range(n_chunks):
        for w in range(words_per_chunk):
            rows.append({
                "stimulus_id": "shared0001",
                "chunk_idx": c,
                "word_idx": w,
                "onset": float(c * 10 + w) if timed else None,
                "offset": float(c * 10 + w + 1) if timed else None,
                "wordform_length": float(w + 3),
            })
    df = pd.DataFrame(rows)
    sidecar = {
        "schema_version": "1.0",
        "extractor": "word2psy",
        "extractor_version": "0.5.1",
        "models": {"wordform": {"checkpoint": "builtin",
                                "features": {"columns": ["wordform_length"]}}},
    }
    return _write(tmp_path / name, df, sidecar)


def test_untimed_word_rows_are_keyed_by_their_ordinals(tmp_path):
    """The P2 case: all-null onset, so word_idx must carry the identity."""
    path = text_fixture(tmp_path, "w.csv")
    out = tmp_path / "features.csv"
    summary = build_features([path], out)
    table = pd.read_csv(out)

    assert summary["rows"] == 6                      # 2 chunks x 3 words
    assert not table.duplicated(subset=KEY_COLUMNS).any()
    assert set(table["chunk_idx"]) == {0, 1}
    assert set(table["word_idx"]) == {0, 1, 2}
    assert table["onset"].isna().all()


def test_multiple_untimed_chunks_per_stimulus_survive(tmp_path):
    """The P1 case: five captions of one image, no timing to separate them."""
    rows = [{"stimulus_id": "shared0001", "chunk_idx": i,
             "readability_flesch": float(i)} for i in range(5)]
    sidecar = {
        "schema_version": "1.0", "extractor": "word2psy",
        "extractor_version": "0.5.1",
        "models": {"readability": {"checkpoint": "builtin",
                   "features": {"columns": ["readability_flesch"]}}},
    }
    path = _write(tmp_path / "c.csv", pd.DataFrame(rows), sidecar)
    summary = build_features([path], tmp_path / "features.csv")
    assert summary["rows"] == 5
    assert summary["n_stimuli"] == 1


def test_ordinals_are_in_the_fixed_schema(tmp_path):
    path = text_fixture(tmp_path, "w.csv")
    build_features([path], tmp_path / "features.csv")
    table = pd.read_csv(tmp_path / "features.csv")
    assert list(table.columns) == OUTPUT_COLUMNS
    assert "chunk_idx" in KEY_COLUMNS and "word_idx" in KEY_COLUMNS


def test_ordinals_are_nullable_for_inputs_that_lack_them(tmp_path):
    """Image tables have no chunks; the columns stay null, not absent."""
    path = image_fixture(tmp_path)
    build_features([path], tmp_path / "features.csv")
    table = pd.read_csv(tmp_path / "features.csv")
    assert table["chunk_idx"].isna().all()
    assert table["word_idx"].isna().all()


def test_empty_input_is_skipped_not_fatal(tmp_path):
    """A movie with no speech must not take down its 60-movie group."""
    good = image_fixture(tmp_path, name="good.csv")
    empty = _write(
        tmp_path / "empty.csv",
        pd.DataFrame(columns=["stimulus_id", "clip_000"]),
        {"schema_version": "1.0", "extractor": "viz2psy",
         "extractor_version": "0.7.1",
         "models": {"clip": {"checkpoint": CLIP_CKPT}}},
    )
    out = tmp_path / "features.csv"
    with pytest.warns(UserWarning, match="no rows"):
        summary = build_features([good, empty], out)
    assert summary["rows"] > 0
    assert summary["skipped_empty"] == [str(empty)]
    meta = json.loads((tmp_path / "features.meta.json").read_text())
    assert meta["skipped_empty"] == [str(empty)]


def test_all_inputs_empty_still_writes_a_schema_correct_table(tmp_path):
    empty = _write(
        tmp_path / "empty.csv",
        pd.DataFrame(columns=["stimulus_id", "clip_000"]),
        {"schema_version": "1.0", "extractor": "viz2psy",
         "extractor_version": "0.7.1",
         "models": {"clip": {"checkpoint": CLIP_CKPT}}},
    )
    out = tmp_path / "features.csv"
    with pytest.warns(UserWarning, match="no rows"):
        summary = build_features([empty], out)
    assert summary["rows"] == 0
    assert list(pd.read_csv(out).columns) == OUTPUT_COLUMNS


# --- Contract B 1.1 `nulls` carry-through -----------------------------------

UNDEF = {"means": "undefined", "when": "no face"}


def _declare(csv_path, model, nulls):
    side = csv_path.with_suffix(".meta.json")
    meta = json.loads(side.read_text())
    meta["schema_version"] = "1.1"
    meta["models"][model]["nulls"] = nulls
    side.write_text(json.dumps(meta))


def test_nulls_are_carried_into_the_table_sidecar(tmp_path):
    from psytwill.features import group_nulls

    a = image_fixture(tmp_path, name="a.csv")
    _declare(a, "resmem", {"resmem_memorability": UNDEF})
    _declare(a, "clip", {})
    build_features([a], tmp_path / "features.csv")
    meta = json.loads((tmp_path / "features.meta.json").read_text())
    assert meta["schema_version"] == FEATURES_SCHEMA_VERSION == "1.3"
    assert meta["inputs"][0]["models"]["resmem"]["nulls"] == {"resmem_memorability": UNDEF}
    got = group_nulls(tmp_path / "features.csv")
    assert got["resmem"] == {"resmem_memorability": UNDEF}
    assert got["clip"] == {}  # a positive "never null"
    assert got["caption"] is None  # this input declares nothing for it


def test_nulls_mismatch_across_inputs_is_refused(tmp_path):
    a = image_fixture(tmp_path, name="a.csv")
    b = image_fixture(tmp_path, name="b.csv")
    _declare(a, "resmem", {"resmem_memorability": UNDEF})  # b stays 1.0: declares nothing
    with pytest.raises(SpaceError, match="`nulls` mismatch for model 'resmem'.*1.0 sidecar"):
        build_features([a, b], tmp_path / "features.csv")


def test_refresh_nulls_rewrites_only_the_sidecar(tmp_path, capsys):
    from psytwill.cli import main
    from psytwill.features import group_nulls

    a = image_fixture(tmp_path, name="a.csv")
    out = tmp_path / "features.csv"
    build_features([a], out)
    assert group_nulls(out)["resmem"] is None
    before = out.read_bytes()
    _declare(a, "resmem", {"resmem_memorability": UNDEF})  # the producer refresh
    assert main(["features", "--refresh-nulls", str(out)]) == 0
    assert group_nulls(out)["resmem"] == {"resmem_memorability": UNDEF}
    meta = json.loads(out.with_suffix(".meta.json").read_text())
    assert meta["refreshed"][0]["fields"][-1] == "model_nulls"
    assert out.read_bytes() == before  # the table itself is untouched
    assert "declare nulls" in capsys.readouterr().out


def test_table_without_a_sidecar_declares_nothing(tmp_path):
    from psytwill.features import group_nulls

    with pytest.warns(UserWarning, match="no sidecar"):
        assert group_nulls(tmp_path / "orphan.parquet") == {}


def test_window_sec_is_carried_into_the_table_sidecar(tmp_path):
    from psytwill.features import group_window_sec

    f = frames_fixture(tmp_path)
    side = f.with_suffix(".meta.json")
    meta = json.loads(side.read_text())
    meta["models"]["ebind_audio"]["window_sec"] = 2.0
    side.write_text(json.dumps(meta))
    build_features([f], tmp_path / "frames_features.csv")
    out = json.loads((tmp_path / "frames_features.meta.json").read_text())
    assert out["inputs"][0]["models"]["ebind_audio"]["window_sec"] == 2.0
    assert group_window_sec(tmp_path / "frames_features.csv") == {"ebind_audio": {2.0}}
    # a model whose rows see only their own grid step declares nothing, and nothing is written
    build_features([image_fixture(tmp_path)], tmp_path / "img_features.csv")
    img = json.loads((tmp_path / "img_features.meta.json").read_text())
    assert all("window_sec" not in v for v in img["inputs"][0]["models"].values())
    assert group_window_sec(tmp_path / "img_features.csv") == {}


def test_numeric_looking_stimulus_ids_keep_their_spelling(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("stimulus_id,minilm_000,minilm_001\n001,0.1,0.2\n002,0.3,0.4\n")
    b.write_text("stimulus_id,clip_000,clip_001\n001,0.1,0.2\n,0.3,0.4\n")
    out = tmp_path / "f.csv"
    build_features([a, b], out)  # legacy inputs: warns about missing sidecars
    t = pd.read_csv(out, dtype={"stimulus_id": str})
    ids = t.dropna(subset=["stimulus_id"]).groupby("model")["stimulus_id"].unique()
    assert set(ids["minilm"]) == {"001", "002"} and set(ids["clip"]) == {"001"}


def test_duplicate_key_refused_when_inputs_parse_a_key_with_different_dtypes(tmp_path):
    # One input's voice column is all-numeric (parses as int), the other's is
    # mixed (parses as object): the same key must still be caught.
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("stimulus_id,voice,minilm_000,minilm_001\ns01,1,0.1,0.2\n")
    b.write_text("stimulus_id,voice,minilm_000,minilm_001\ns01,1,0.3,0.4\ns02,x,0.5,0.6\n")
    with pytest.raises(InputError, match="duplicate feature key"):
        build_features([a, b], tmp_path / "f.csv")


def test_duplicate_confirmation_compares_the_coerced_key(tmp_path, monkeypatch):
    # Keys are hashed after coercion, so the exact confirmation must compare
    # coerced keys too: a melted voice of int 1 and str "1" is the same key.
    import psytwill.features as F

    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("stimulus_id,voice,minilm_000,minilm_001\ns01,1,0.1,0.2\n")
    b.write_text("stimulus_id,voice,minilm_000,minilm_001\ns01,1,0.3,0.4\n")
    melt = F._melt_input

    def melt_int_voice(path, modality_map):
        long, entry = melt(path, modality_map)
        if path == a:
            long["voice"] = long["voice"].astype(int)
        return long, entry

    monkeypatch.setattr(F, "_melt_input", melt_int_voice)
    with pytest.raises(InputError, match="duplicate feature key"):
        build_features([a, b], tmp_path / "f.csv")


def test_voice_keeps_its_spelling(tmp_path):
    a = tmp_path / "a.csv"
    a.write_text("stimulus_id,voice,minilm_000,minilm_001\ns01,01,0.1,0.2\ns02,02,0.3,0.4\n")
    build_features([a], tmp_path / "f.csv")
    t = pd.read_csv(tmp_path / "f.csv", dtype={"voice": str})
    assert set(t["voice"]) == {"01", "02"}


def test_ids_that_look_like_missing_values_keep_their_spelling(tmp_path):
    a = tmp_path / "a.csv"
    a.write_text("stimulus_id,voice,minilm_000,minilm_001\nnull,NA,0.1,0.2\nNone,v1,0.3,0.4\n"
                 "nan,v1,0.5,0.6\n,v1,0.7,0.8\n")
    build_features([a], tmp_path / "f.parquet")
    t = pd.read_parquet(tmp_path / "f.parquet")
    assert set(t["stimulus_id"].dropna()) == {"null", "None", "nan"}
    assert t["stimulus_id"].isna().sum() == 2  # the blank cell is a missing id, not the text "nan"
    assert set(t["voice"].dropna()) == {"NA", "v1"}


def _caption_input(tmp_path, name, captions, *, nested=False):
    df = pd.DataFrame({"stimulus_id": [f"s{i:02d}" for i in range(len(captions))],
                       "caption_text": captions,
                       "resmem_memorability": np.linspace(0, 1, len(captions))})
    entry = {"checkpoint": "a-captioner"}
    if nested:
        entry["features"] = {"columns": ["caption_text"], "count": 1, "dtype": "string"}
    else:
        entry["dtype"] = "string"
    sidecar = {"schema_version": "1.0", "extractor": "viz2psy", "extractor_version": "0.7.0",
               "models": {"caption": entry, "resmem": {"checkpoint": "resmem-pretrained"}}}
    return _write(tmp_path / name, df, sidecar)


@pytest.mark.parametrize("nested", [False, True])
def test_declared_string_columns_land_in_value_str_however_they_parse(tmp_path, nested):
    empty = _caption_input(tmp_path, "empty.csv", [None, None], nested=nested)
    numeric = _caption_input(tmp_path, "num.csv", ["1990", "2001"], nested=nested)
    gap = _caption_input(tmp_path, "gap.csv", ["1990", None, "007"], nested=nested)
    for f in (empty, numeric, gap):
        out = tmp_path / f"{f.stem}_features.parquet"
        build_features([f], out)
        t = pd.read_parquet(out)
        cap = t[t["model"] == "caption"]
        assert cap["value"].isna().all(), f.name
        res = t[t["model"] == "resmem"]
        assert res["value"].notna().all() and res["value_str"].isna().all()
    t = pd.read_parquet(tmp_path / "gap_features.parquet")
    assert t.loc[t["model"] == "caption", "value_str"].tolist() == ["1990", pd.NA, "007"]


def test_a_boolean_column_with_a_gap_stays_numeric(tmp_path):
    a = tmp_path / "a.csv"
    a.write_text("stimulus_id,flag_on,minilm_000,minilm_001\ns01,True,0.1,0.2\n"
                 "s02,,0.3,0.4\ns03,False,0.5,0.6\n")
    build_features([a], tmp_path / "f.parquet")
    t = pd.read_parquet(tmp_path / "f.parquet")
    flag = t[t["feature"] == "flag_on"].set_index("stimulus_id")
    assert flag["value_str"].isna().all()
    assert flag.loc["s01", "value"] == 1.0 and flag.loc["s03", "value"] == 0.0
    assert np.isnan(flag.loc["s02", "value"])


def test_a_failed_sidecar_write_keeps_the_previous_sidecar_whole(tmp_path, monkeypatch):
    import psytwill.features as features

    out = tmp_path / "f.csv"
    build_features([image_fixture(tmp_path)], out)
    before = out.with_suffix(".meta.json").read_text()

    dump, dumps = json.dump, json.dumps

    def failing(real):
        def wrapped(obj, *a, **kw):
            if isinstance(obj, dict) and obj.get("table") == "features":
                raise OSError("disk full")  # only the table's own sidecar
            return real(obj, *a, **kw)
        return wrapped

    monkeypatch.setattr(features.json, "dump", failing(dump))
    monkeypatch.setattr(features.json, "dumps", failing(dumps))
    with pytest.raises(OSError):
        build_features([image_fixture(tmp_path)], out)
    assert out.with_suffix(".meta.json").read_text() == before


@pytest.mark.parametrize("reader", ["group_nulls", "group_labels", "group_checkpoints", "group_window_sec",
                                    "group_framing", "refresh_group_nulls", "refresh_group_labels"])
def test_a_table_of_a_newer_schema_major_is_refused(tmp_path, reader):
    import psytwill.features as features

    out = tmp_path / "f.csv"
    build_features([image_fixture(tmp_path)], out)
    side = out.with_suffix(".meta.json")
    meta = json.loads(side.read_text())
    meta["schema_version"] = "2.0"
    side.write_text(json.dumps(meta))
    with pytest.raises(InputError, match="schema_version"):
        getattr(features, reader)(out)


def test_csv_key_columns_round_trip_and_values_keep_six_digits(tmp_path):
    """Keys past 6 significant digits stay distinct; values stay %.6g."""
    times = [1000.125, 100000.0, 100000.5, 12345.678901]
    df = pd.DataFrame({
        "stimulus_id": ["movie"] * 4,
        "time": times,
        "onset": [t - 0.25 for t in times],
        "offset": [t + 1234.5678901 for t in times],
        **{f"ebind_audio_{i:04d}": [1.0 / 3, 2.0 / 3, 1234567.89, 0.5]
           for i in range(2)},
    })
    sidecar = {
        "schema_version": "1.0", "extractor": "aud2psy",
        "extractor_version": "0.13.1",
        "models": {"ebind_audio": {"checkpoint": "encord-team/ebind-full"}},
    }
    path = _write(tmp_path / "long_movie.csv", df, sidecar)
    out = tmp_path / "features.csv"
    build_features([path], out)

    # The reference is the key the build checked for uniqueness in memory.
    from psytwill.features import MODALITY_MAP, _coerce, _melt_input
    held = _coerce(_melt_input(path, MODALITY_MAP)[0])
    held = held[held["feature"] == "ebind_audio_0000"]
    text = pd.read_csv(out, dtype=str, keep_default_na=False)
    for col in ("time", "onset", "offset"):
        written = text[text["feature"] == "ebind_audio_0000"][col].map(float).tolist()
        assert written == held[col].tolist()        # exact, not merely close
    table = pd.read_csv(out)
    assert not table.duplicated(subset=KEY_COLUMNS).any()
    # Value columns are unchanged: six significant digits, as before.
    vals = text[text["feature"] == "ebind_audio_0000"]["value"].tolist()
    assert vals == ["0.333333", "0.666667", "1.23457e+06", "0.5"]


def test_csv_null_keys_stay_empty(tmp_path):
    out = tmp_path / "features.csv"
    build_features([image_fixture(tmp_path)], out)
    text = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert (text[["time", "onset", "offset"]] == "").all().all()


@pytest.mark.parametrize("prefixes", ["clip", [1], {"clip": True}])
def test_prefixes_that_are_not_a_list_of_strings_are_refused(tmp_path, prefixes):
    """A bare string would otherwise attribute by its letters ('c', 'l', ...)."""
    path = image_fixture(tmp_path)
    side = json.loads(path.with_suffix(".meta.json").read_text())
    side["models"]["clip"]["prefixes"] = prefixes
    path.with_suffix(".meta.json").write_text(json.dumps(side))
    with pytest.raises(InputError, match=r"img_scores\.csv: models\.clip\.prefixes must be a list"):
        build_features([path], tmp_path / "features.csv")


def test_declared_extra_prefixes_still_attribute(tmp_path):
    path = image_fixture(tmp_path)
    df = pd.read_csv(path)
    df["sunattr_open"] = 0.5
    df.to_csv(path, index=False)
    side = json.loads(path.with_suffix(".meta.json").read_text())
    side["models"]["resmem"]["prefixes"] = ["sunattr"]
    path.with_suffix(".meta.json").write_text(json.dumps(side))
    build_features([path], tmp_path / "features.csv")
    table = pd.read_csv(tmp_path / "features.csv")
    assert set(table.loc[table["feature"] == "sunattr_open", "model"]) == {"resmem"}


# -- the per-input checks, made incremental: same refusals, same messages, same consolidated maps -----------


def _reference_input_checks(entries):
    """The checks as build_features ran them before: every entry so far, after each new input."""
    from psytwill.sidecar import describe_framing, framing_rule_key
    from psytwill.features import _describe_nulls

    def checkpoints(es):
        seen = {}
        for entry in es:
            for model, info in entry["models"].items():
                checkpoint = info.get("checkpoint")
                if not checkpoint:
                    continue
                if model in seen and seen[model][0] != checkpoint:
                    raise SpaceError(
                        f"Checkpoint mismatch for model {model!r}: "
                        f"{seen[model][1]} used {seen[model][0]!r}, "
                        f"{entry['path']} used {checkpoint!r}. One features "
                        "table cannot mix them; re-extract with matching "
                        "checkpoints or build separate tables.")
                seen.setdefault(model, (checkpoint, entry["path"]))

    def nulls(es):
        seen = {}
        for entry in es:
            for model, info in entry["models"].items():
                got = info.get("nulls")
                if model in seen and seen[model][0] != got:
                    first, path = seen[model]
                    raise SpaceError(
                        f"`nulls` mismatch for model {model!r}: {path} declares "
                        f"{_describe_nulls(first)}, {entry['path']} declares {_describe_nulls(got)}. "
                        "One features table cannot mix them; run `<extractor> sidecar refresh` "
                        "on every input so they all carry the current declaration.")
                seen.setdefault(model, (got, entry["path"]))
        return {model: n for model, (n, _) in sorted(seen.items())}

    def framing(es):
        first = None
        for entry in es:
            rule = entry.get("framing")
            if framing_rule_key(rule) is None:
                continue
            if first is None:
                first = (rule, entry["path"])
            elif framing_rule_key(rule) != framing_rule_key(first[0]):
                raise SpaceError(
                    f"framing mismatch: {first[1]} was extracted with {describe_framing(first[0])}, "
                    f"{entry['path']} with {describe_framing(rule)}. One features table cannot mix "
                    "video inputs framed differently; re-extract them all with the same "
                    "`viz2psy --framing-table`.")
        if first is None:
            return None
        rule = dict(first[0])
        if "framing_table_sha256" in rule:  # the table shas are recorded, not compared (rule 3a.4)
            shas = sorted({e["framing"].get("framing_table_sha256") for e in es
                           if framing_rule_key(e.get("framing")) is not None} - {None})
            rule["framing_table_sha256"] = shas[0] if len(shas) == 1 else None
            rule["framing_table_sha256s"] = shas
        return rule

    held = []
    for entry in entries:
        held.append(entry)
        checkpoints(held)
        nulls(held)
        framing(held)
    return nulls(held), framing(held)


def _new_input_checks(entries):
    from psytwill.features import _assert_framing, _assert_nulls, _check_checkpoints, _check_framing, _check_nulls

    ck, nu, fr = {}, {}, None
    for entry in entries:
        _check_checkpoints(ck, entry)
        _check_nulls(nu, entry)
        fr = _check_framing(fr, entry)
    return _assert_nulls(entries), _assert_framing(entries)


def _outcome(fn, entries):
    try:
        return "ok", fn(entries)
    except SpaceError as exc:
        return "refused", str(exc)


def _random_entries(rng, n):
    video = [None, {"frame_source": "still image", "stage0": "x"},
             {"stage0": "undeclared", "stage0_version": None, "framing_table_sha256": None},
             {"stage0": "letterbox", "stage0_version": 1, "framing_table_sha256": "a" * 64},
             {"stage0": "letterbox", "stage0_version": 2, "framing_table_sha256": "a" * 64},
             {"stage0": "letterbox", "stage0_version": 1, "framing_table_sha256": "b" * 64}]
    out = []
    for i in range(n):
        models = {}
        for m in rng.choice(["clip", "resmem", "ebind", "w2v"], size=rng.integers(0, 4), replace=False):
            models[str(m)] = {"checkpoint": [None, "", "ck1", "ck2"][rng.integers(4)] if rng.random() < 0.3 else "ck1",
                              "nulls": None if rng.random() < 0.1 else {f"{m}_0": "gate"}}
        entry = {"path": f"/in/{i:03d}.csv", "models": models}
        v = video[rng.integers(len(video))] if rng.random() < 0.5 else video[3]
        if v is not None:
            entry["framing"] = dict(v)
        out.append(entry)
    return out


def test_incremental_input_checks_match_the_quadratic_ones():
    rng = np.random.default_rng(0)
    seen = set()
    cases = [[], [{"path": "/in/0.csv", "models": {}}]]
    cases += [_random_entries(rng, int(n)) for n in rng.integers(1, 12, size=400)]
    for entries in cases:
        want = _outcome(_reference_input_checks, entries)
        got = _outcome(_new_input_checks, entries)
        assert got == want
        seen.add(want[0] if want[0] == "ok" else want[1].split(" ")[0])
    assert seen == {"ok", "Checkpoint", "`nulls`", "framing"}  # every refusal was exercised


def test_build_features_refuses_at_the_input_that_introduces_a_clash(tmp_path):
    inputs = [image_fixture(tmp_path, name=f"img{i}.csv") for i in range(3)]
    inputs.append(image_fixture(tmp_path, checkpoint="ViT-L-14/openai", name="img_late.csv"))
    with pytest.raises(SpaceError, match=r"img0.csv used 'ViT-B-32/laion2b_s34b_b79k', .*img_late.csv used"):
        build_features(inputs, tmp_path / "f.csv")


def test_melt_splits_numeric_and_string_columns_in_input_order(tmp_path):
    """Which columns melt to `value` and which to `value_str`, and in what order, computed directly:
    numeric (incl. a True/False column with a blank) first, then text and declared-string columns,
    each in the input's column order."""
    from psytwill.features import MODALITY_MAP, _melt_input

    n = 3
    df = pd.DataFrame({
        "stimulus_id": [f"stim-{i}" for i in range(n)],
        "emb_002": [0.5, np.nan, 1.5], "txt_b": ["x", "y", "z"], "emb_000": [1, 2, 3],
        "flag_00": [True, None, False], "txt_a": ["1990", "1991", None], "emb_001": [np.nan] * n,
        "free_text": ["p", "q", "r"],
    })
    side = {"schema_version": "1.0", "extractor": "testx", "extractor_version": "0",
            "models": {"emb": {"checkpoint": "c"}, "flag": {"checkpoint": "f"},
                       "txt": {"checkpoint": "t", "dtype": "string"}, "free": {"checkpoint": "u"}}}
    path = _write(tmp_path / "mixed.csv", df, side)
    long, _ = _melt_input(path, MODALITY_MAP)
    feature_cols = [c for c in df.columns if c != "stimulus_id"]
    numeric = ["emb_002", "emb_000", "flag_00", "emb_001"]
    strings = [c for c in feature_cols if c not in numeric]
    assert list(dict.fromkeys(long["feature"])) == numeric + strings
    assert long["value"].dtype == "float64" and long["value_str"].dtype == "string"
    is_num = long["feature"].isin(numeric)
    assert long.loc[~is_num, "value"].isna().all() and long.loc[is_num, "value_str"].isna().all()
    assert list(long.loc[long.feature == "txt_a", "value_str"].astype(object)) == ["1990", "1991", pd.NA]
    assert list(long.loc[long.feature == "flag_00", "value"].fillna(-1)) == [1.0, -1, 0.0]
