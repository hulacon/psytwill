"""timelines: events -> registry ids -> ordered presentations with lags.

All synthetic and offline: a three-table registry, a subject's events across
two TB sessions plus one NAT run, and a small psytwill features table.
"""

import json

import numpy as np
import pandas as pd
import pytest

from psytwill.exceptions import InputError
from psytwill.timelines import (
    KEY_COLUMNS,
    TIMELINE_COLUMNS,
    TIMELINES_SCHEMA_VERSION,
    Registry,
    add_context_distance,
    add_lags,
    attach_features,
    build_timeline,
    load_item_features,
    parse_entities,
    read_events,
)


# --------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------

@pytest.fixture
def registry_dir(tmp_path):
    d = tmp_path / "stimulus_registry"
    d.mkdir()
    pd.DataFrame(
        {"stimulus_id": ["shared0001_nsd00001", "shared0002_nsd00002", "shared0003_nsd00003"],
         "image_file": ["images/a.png", "images/b.png", "images/c.png"],
         "mmmId": [1, 2, 3], "nsdId": [1, 2, 3], "cocoId": [11, 12, 13], "cocoSplit": ["val"] * 3}
    ).to_csv(d / "shared1000.tsv", sep="\t", index=False)
    pd.DataFrame(
        {"stimulus_id": ["cabin", "river", "spoon"], "itmno": [1, 2, 3],
         "presented_voice": ["nova", "echo", "onyx"]}
    ).to_csv(d / "twp1000.tsv", sep="\t", index=False)
    pd.DataFrame(
        {"stimulus_id": ["snack-attack", "table-7"],
         "movie_name": ["Snack Attack", "Table 7"],
         "movie_name_variants": ["snack attack|SNACK ATTACK", ""],
         "video_file": ["movie_files/Snack_Attack.mov", "movie_files/Table_7.mov"]}
    ).to_csv(d / "movies.tsv", sep="\t", index=False)
    return d


def _tb_events(path, trials):
    """TB-encoding-shaped events: image + word rows share an onset; rest rows."""
    rows = []
    for i, t in enumerate(trials):
        onset = 9.0 + 4.5 * i
        if t is None:
            rows.append({"onset": onset, "duration": 3.0, "trial_type": "rest", "modality": "n/a",
                         "word": "n/a", "mmmId": "n/a", "voice": "n/a", "pairId": "n/a", "enCon": "n/a"})
            continue
        mmm, word, voice, pair = t
        shared = {"word": word, "mmmId": mmm, "voice": voice, "pairId": pair, "enCon": 1}
        rows.append({"onset": onset, "duration": 3.0, "trial_type": "image", "modality": "visual", **shared})
        rows.append({"onset": onset, "duration": 0.6, "trial_type": "word", "modality": "auditory", **shared})
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)


def _nat_events(path, movies):
    rows = []
    t = 5.0
    for name in movies:
        rows.append({"onset": t, "duration": 2.0, "trial_type": "title", "movie_name": ""})
        rows.append({"onset": t + 2.0, "duration": 240.0, "trial_type": "movie", "movie_name": name})
        rows.append({"onset": t + 242.0, "duration": 10.0, "trial_type": "fixation", "movie_name": ""})
        t += 260.0
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)


@pytest.fixture
def events(tmp_path):
    f = tmp_path / "func"
    f.mkdir()
    e1 = f / "sub-01_ses-04_task-TBencoding_run-01_events.tsv"
    e2 = f / "sub-01_ses-04_task-TBencoding_run-02_events.tsv"
    e3 = f / "sub-01_ses-05_task-TBencoding_run-01_events.tsv"
    e4 = f / "sub-01_ses-19_task-NATencoding_run-01_events.tsv"
    # ses-04 run-01: A, rest, B, A again (repeat within run)
    _tb_events(e1, [(1, "cabin", "nova", 1), None, (2, "river", "echo", 2), (1, "cabin", "nova", 1)])
    # ses-04 run-02: C
    _tb_events(e2, [(3, "spoon", "onyx", 3)])
    # ses-05 run-01: B again (repeat across sessions)
    _tb_events(e3, [(2, "river", "echo", 2)])
    _nat_events(e4, ["SNACK ATTACK", "Table 7"])
    return [e1, e2, e3, e4]


@pytest.fixture
def features_table(tmp_path):
    """Item-level CLIP for images (3-d), voice-specific 'egemaps' for words, a timed row to ignore."""
    rows = []
    emb = {"shared0001_nsd00001": [1, 0, 0], "shared0002_nsd00002": [0, 1, 0], "shared0003_nsd00003": [1, 0, 0]}
    for sid, vec in emb.items():
        for j, v in enumerate(vec):
            rows.append({"stimulus_id": sid, "voice": None, "time": None, "onset": None, "offset": None,
                         "model": "clip", "feature": f"clip_{j:03d}", "value": float(v)})
    for word, voice, val in (("cabin", "nova", 0.5), ("river", "echo", 0.7), ("spoon", "onyx", 0.9)):
        rows.append({"stimulus_id": word, "voice": voice, "time": None, "onset": None, "offset": None,
                     "model": "egemaps", "feature": "egemaps_loudness", "value": val})
    rows.append({"stimulus_id": "snack-attack", "voice": None, "time": 0.0, "onset": None, "offset": None,
                 "model": "clip", "feature": "clip_000", "value": 99.0})  # timed: must be ignored
    p = tmp_path / "features.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


# --------------------------------------------------------------------------
# registry + resolution
# --------------------------------------------------------------------------

def test_registry_loads_all_three_tables(registry_dir):
    reg = Registry.from_dir(registry_dir)
    assert reg.rows == {"shared1000": 3, "twp1000": 3, "movies": 2}
    assert reg.by_mmm_id[2] == "shared0002_nsd00002"
    assert reg.by_movie_name["snack attack"] == "snack-attack"


def test_registry_missing_table_names_the_fix(tmp_path):
    (tmp_path / "shared1000.tsv").write_text("stimulus_id\tmmmId\n")
    with pytest.raises(InputError, match="lacks.*twp1000.tsv.*build_stimulus_registry"):
        Registry.from_dir(tmp_path)


def test_parse_entities_with_and_without_run():
    e = parse_entities("sub-03_ses-04_task-TBencoding_run-01_events.tsv")
    assert e == {"subject": "03", "session": "04", "task": "TBencoding", "run": "01"}
    assert parse_entities("sub-03_ses-30_task-motor_events.tsv")["run"] is None
    # Non-BIDS names get per-file generic entities: no subject, stem as task.
    g = parse_entities("story_listening_events.tsv")
    assert g == {"subject": None, "session": None, "task": "story_listening", "run": None}
    # A malformed BIDS-looking name is still refused, not silently generic.
    with pytest.raises(InputError, match="mentions 'sub-'"):
        parse_entities("sub-03_ses04_task-motor_events.tsv")


def test_resolution_follows_the_three_rules(events, registry_dir):
    tl = read_events(events, Registry.from_dir(registry_dir))
    img = tl[tl["trial_type"] == "image"]
    assert set(img["stimulus_set"]) == {"shared1000"}
    assert img["stimulus_id"].iloc[0] == "shared0001_nsd00001"  # mmmId 1
    wrd = tl[tl["trial_type"] == "word"]
    assert set(wrd["stimulus_set"]) == {"twp1000"}
    assert list(zip(wrd["stimulus_id"], wrd["voice"]))[0] == ("cabin", "nova")
    mov = tl[tl["trial_type"] == "movie"]
    assert list(mov["stimulus_id"]) == ["snack-attack", "table-7"]  # case-insensitive variant
    non = tl[~tl["is_stimulus"]]
    assert set(non["trial_type"]) == {"rest", "title", "fixation"}
    assert non["stimulus_id"].isna().all()


def test_unresolved_reference_is_a_named_error(tmp_path, registry_dir):
    f = tmp_path / "sub-01_ses-04_task-TBencoding_run-01_events.tsv"
    _tb_events(f, [(1, "cabin", "nova", 1), (42, "zebra", "nova", 2)])
    with pytest.raises(InputError, match=r"(?s)2 stimulus reference.*mmmId 42.*zebra"):
        read_events([f], Registry.from_dir(registry_dir))


def test_word_without_voice_is_refused(tmp_path, registry_dir):
    f = tmp_path / "sub-01_ses-04_task-TBencoding_run-01_events.tsv"
    pd.DataFrame([{"onset": 9.0, "duration": 0.6, "trial_type": "word", "word": "cabin", "voice": "n/a"}]).to_csv(
        f, sep="\t", index=False)
    with pytest.raises(InputError, match="without a voice"):
        read_events([f], Registry.from_dir(registry_dir))


def test_order_is_session_run_onset(events, registry_dir):
    tl = read_events(events, Registry.from_dir(registry_dir))
    key = list(zip(tl["session"], tl["run"]))
    assert key == sorted(key, key=lambda k: (int(k[0]), int(k[1])))
    assert tl["row_idx"].tolist() == list(range(len(tl)))


def test_direct_stimulus_id_resolves_without_registry(tmp_path):
    f = tmp_path / "story_listening_events.tsv"
    pd.DataFrame([
        {"onset": 1.0, "duration": 2.0, "stimulus_id": "storyA", "trial_type": "story"},
        {"onset": 4.0, "duration": 1.0, "stimulus_id": "n/a", "trial_type": "rest"},
        {"onset": 6.0, "duration": 2.0, "stimulus_id": "storyB", "trial_type": "story"},
    ]).to_csv(f, sep="\t", index=False)
    tl = read_events([f])
    assert tl.loc[tl["is_stimulus"], "stimulus_id"].tolist() == ["storyA", "storyB"]
    assert tl["stimulus_id"].isna().tolist() == [False, True, False]
    assert tl.loc[tl["is_stimulus"], "stimulus_set"].tolist() == ["events", "events"]
    assert tl["task"].iloc[0] == "story_listening"


def test_stim_file_stem_is_the_fallback_id(tmp_path):
    f = tmp_path / "localizer_events.tsv"
    pd.DataFrame([
        {"onset": 1.0, "duration": 2.0, "stim_file": "images/face_01.png"},
        {"onset": 4.0, "duration": 2.0, "stim_file": "n/a"},
    ]).to_csv(f, sep="\t", index=False)
    tl = read_events([f])
    assert tl["stimulus_id"].iloc[0] == "face_01" and tl["stimulus_id"].isna().iloc[1]
    assert tl["stimulus_set"].iloc[0] == "stim_file" and tl["stimulus_set"].isna().iloc[1]


def test_explicit_stimulus_id_wins_over_registry(tmp_path, registry_dir):
    f = tmp_path / "sub-01_ses-04_task-TBencoding_run-01_events.tsv"
    pd.DataFrame([
        {"onset": 9.0, "duration": 3.0, "trial_type": "image", "mmmId": 1,
         "stimulus_id": "override-id"},
    ]).to_csv(f, sep="\t", index=False)
    tl = read_events([f], Registry.from_dir(registry_dir))
    assert tl["stimulus_id"].tolist() == ["override-id"]


def test_registry_set_reference_without_registry_is_an_error(tmp_path):
    f = tmp_path / "sub-01_ses-04_task-TBencoding_run-01_events.tsv"
    _tb_events(f, [(1, "cabin", "nova", 1)])
    with pytest.raises(InputError, match="no registry was given.*--registry"):
        read_events([f])


def test_generic_files_share_no_clock(tmp_path):
    # Two non-BIDS files: lag_trials spans them, lag_seconds must not —
    # each file is its own scan under the fallback entities.
    a, b = tmp_path / "block1_events.tsv", tmp_path / "block2_events.tsv"
    for f in (a, b):
        pd.DataFrame([
            {"onset": 1.0, "duration": 2.0, "stimulus_id": "itemX"},
        ]).to_csv(f, sep="\t", index=False)
    tl = add_lags(read_events([a, b]))
    again = tl.iloc[1]
    assert again["lag_trials"] == 1
    assert np.isnan(again["lag_seconds"])


def test_build_timeline_without_registry(tmp_path):
    f = tmp_path / "story_listening_events.tsv"
    pd.DataFrame([
        {"onset": 1.0, "duration": 2.0, "stimulus_id": "storyA"},
    ]).to_csv(f, sep="\t", index=False)
    out = tmp_path / "t.parquet"
    summary = build_timeline([f], None, out)
    meta = json.loads(out.with_suffix(".meta.json").read_text())
    assert meta["inputs"]["registry"] is None
    assert summary["presentations"] == 1


# --------------------------------------------------------------------------
# lags
# --------------------------------------------------------------------------

def test_lags_in_trials_and_seconds(events, registry_dir):
    tl = add_lags(read_events(events, Registry.from_dir(registry_dir)))
    a = tl[tl["stimulus_id"] == "shared0001_nsd00001"]
    assert a["n_prior"].tolist() == [0, 1]
    first, second = a.iloc[0], a.iloc[1]
    assert np.isnan(first["lag_trials"]) and np.isnan(first["lag_seconds"])
    # Presentations between A and A within ses-04 run-01: A(word), B(image), B(word) -> A shown 4 later
    assert second["lag_trials"] == 4
    assert second["lag_seconds"] == pytest.approx((9.0 + 4.5 * 3) - 9.0)
    assert second["prev_session"] == "04" and second["prev_run"] == "01"


def test_lag_across_sessions_has_trials_but_no_seconds(events, registry_dir):
    tl = add_lags(read_events(events, Registry.from_dir(registry_dir)))
    b = tl[tl["stimulus_id"] == "shared0002_nsd00002"]
    assert len(b) == 2
    again = b.iloc[1]
    assert again["session"] == "05"
    assert again["lag_trials"] > 0
    assert np.isnan(again["lag_seconds"])  # different run: no shared clock
    assert again["prev_session"] == "04" and again["prev_run"] == "01"


def test_same_run_number_in_another_task_is_another_scan(tmp_path, registry_dir):
    # TB encoding and retrieval number their runs independently: ses-04
    # task-TBencoding_run-01 and task-TBretrieval_run-01 are two scans with
    # two clocks. Found on real data 2026-09-07 (mmmdata-agents cluster-reentry
    # R16): 625 of 1,888 "same-run" lags were across the two files, and the
    # first image of every retrieval run inherited the encoding run's context.
    f = tmp_path / "func2"
    f.mkdir()
    enc = f / "sub-01_ses-04_task-TBencoding_run-01_events.tsv"
    ret = f / "sub-01_ses-04_task-TBretrieval_run-01_events.tsv"
    _tb_events(enc, [(1, "cabin", "nova", 1), (2, "river", "echo", 2)])
    _tb_events(ret, [(1, "cabin", "nova", 1)])  # A again, same onset 9.0 on a different clock
    tl = add_lags(read_events([enc, ret], Registry.from_dir(registry_dir)))
    a = tl[(tl["stimulus_id"] == "shared0001_nsd00001")]
    assert a["task"].tolist() == ["TBencoding", "TBretrieval"]
    again = a.iloc[1]
    assert again["n_prior"] == 1 and again["lag_trials"] > 0
    assert np.isnan(again["lag_seconds"])  # not 0.0: different scan, no shared clock
    assert again["prev_session"] == "04" and again["prev_task"] == "TBencoding" and again["prev_run"] == "01"


def test_context_restarts_at_each_scan_not_each_run_number(tmp_path, registry_dir, features_table):
    f = tmp_path / "func3"
    f.mkdir()
    enc = f / "sub-01_ses-04_task-TBencoding_run-01_events.tsv"
    ret = f / "sub-01_ses-04_task-TBretrieval_run-01_events.tsv"
    _tb_events(enc, [(1, "cabin", "nova", 1), (2, "river", "echo", 2)])
    _tb_events(ret, [(2, "river", "echo", 2), (1, "cabin", "nova", 1)])
    tl = add_lags(read_events([enc, ret], Registry.from_dir(registry_dir)))
    wide, cols = load_item_features(features_table)
    out = add_context_distance(attach_features(tl, wide), "clip", cols["clip"], k=5)
    col = "ctx_clip_k5_cosdist"
    for task in ("TBencoding", "TBretrieval"):
        imgs = out[(out["task"] == task) & out["trial_type"].eq("image")]
        assert np.isnan(imgs[col].iloc[0]), task  # first image of the scan has no context
        assert imgs[col].iloc[1] == pytest.approx(1.0), task


def test_presentation_idx_skips_non_stimulus_rows(events, registry_dir):
    tl = add_lags(read_events(events, Registry.from_dir(registry_dir)))
    assert tl.loc[~tl["is_stimulus"], "presentation_idx"].isna().all()
    stim = tl.loc[tl["is_stimulus"], "presentation_idx"]
    assert stim.tolist() == list(range(len(stim)))


# --------------------------------------------------------------------------
# features + context
# --------------------------------------------------------------------------

def test_item_features_pivot_ignores_timed_rows(features_table):
    wide, model_cols = load_item_features(features_table)
    assert set(model_cols) == {"clip", "egemaps"}
    assert model_cols["clip"] == ["clip_000", "clip_001", "clip_002"]
    snack = wide[wide["stimulus_id"] == "snack-attack"]
    assert snack.empty  # its only row was timed


def test_attach_features_voice_specific_and_not(events, registry_dir, features_table):
    tl = add_lags(read_events(events, Registry.from_dir(registry_dir)))
    wide, _ = load_item_features(features_table)
    out = attach_features(tl, wide)
    img = out[(out["stimulus_id"] == "shared0002_nsd00002")].iloc[0]
    assert [img["clip_000"], img["clip_001"], img["clip_002"]] == [0.0, 1.0, 0.0]
    word = out[(out["stimulus_id"] == "river")].iloc[0]
    assert word["egemaps_loudness"] == 0.7
    assert np.isnan(word["clip_000"])  # images-only space stays NaN on words
    movie = out[out["stimulus_id"] == "table-7"].iloc[0]
    assert np.isnan(movie["clip_000"])  # no item-level features in the table


def test_context_distance_to_preceding_items(events, registry_dir, features_table):
    tl = add_lags(read_events(events, Registry.from_dir(registry_dir)))
    wide, cols = load_item_features(features_table)
    out = add_context_distance(attach_features(tl, wide), "clip", cols["clip"], k=5)
    col = "ctx_clip_k5_cosdist"
    run1 = out[(out["session"] == "04") & (out["run"] == "01") & out["trial_type"].eq("image")]
    # A first: no context. B: context = {A}, orthogonal -> 1.0. A again: context mean of (A, B) -> 1 - 1/sqrt(2)
    assert np.isnan(run1[col].iloc[0])
    assert run1[col].iloc[1] == pytest.approx(1.0)
    assert run1[col].iloc[2] == pytest.approx(1 - 1 / np.sqrt(2))
    # Words carry no clip features: they neither get a value nor enter the context.
    assert out.loc[out["trial_type"] == "word", col].isna().all()
    # A new run starts with no context.
    run2 = out[(out["session"] == "04") & (out["run"] == "02") & out["trial_type"].eq("image")]
    assert np.isnan(run2[col].iloc[0])


def test_context_needs_features_and_a_known_model(events, registry_dir, features_table, tmp_path):
    with pytest.raises(InputError, match="needs --features"):
        build_timeline(events, registry_dir, tmp_path / "t.parquet", context_model="clip")
    with pytest.raises(InputError, match="not among the attached models"):
        build_timeline(events, registry_dir, tmp_path / "t.parquet", features=features_table,
                       models=["clip"], context_model="egemaps")


# --------------------------------------------------------------------------
# end to end
# --------------------------------------------------------------------------

def test_build_timeline_writes_table_and_sidecar(events, registry_dir, features_table, tmp_path):
    out = tmp_path / "sub-01_timeline.parquet"
    summary = build_timeline(events, registry_dir, out, features=features_table,
                             context_model="clip", context_k=3)
    tl = pd.read_parquet(out)
    assert list(tl.columns[: len(TIMELINE_COLUMNS)]) == TIMELINE_COLUMNS
    assert "pairId" in tl.columns and "enCon" in tl.columns  # passthrough survives
    assert "mmmId" not in tl.columns  # consumed by the join
    assert "clip_000" in tl.columns and "ctx_clip_k3_cosdist" in tl.columns
    assert not tl.duplicated(KEY_COLUMNS).any()
    meta = json.loads(out.with_suffix(".meta.json").read_text())
    assert meta["schema_version"] == TIMELINES_SCHEMA_VERSION
    assert meta["table"] == "timelines"
    assert meta["output"]["key_columns"] == KEY_COLUMNS
    assert meta["sets"] == {"shared1000": 5, "twp1000": 5, "movies": 2}
    assert meta["context"] == {"model": "clip", "k": 3}
    assert summary["presentations"] == 12 and summary["models"] == ["clip", "egemaps"]


def test_build_timeline_without_features_and_as_tsv(events, registry_dir, tmp_path):
    out = tmp_path / "t.tsv"
    build_timeline(events, registry_dir, out)
    tl = pd.read_csv(out, sep="\t")
    assert len(tl) > 0 and "lag_trials" in tl.columns
    with pytest.raises(InputError, match="output must be"):
        build_timeline(events, registry_dir, tmp_path / "t.xlsx")


def test_cli_timelines(events, registry_dir, features_table, tmp_path, capsys):
    from psytwill.cli import main

    out = tmp_path / "cli.parquet"
    rc = main(["timelines", *map(str, events), "--registry", str(registry_dir),
               "--features", str(features_table), "--context-model", "clip", "-o", str(out)])
    assert rc == 0
    assert out.exists() and out.with_suffix(".meta.json").exists()
    assert "presentations" in capsys.readouterr().out


def test_generic_events_files_sharing_a_stem_are_refused(tmp_path):
    for d in ("s1", "s2"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "events.tsv").write_text("onset\tduration\tstimulus_id\n0\t1\tA\n")
    with pytest.raises(InputError, match="same name stem"):
        read_events([tmp_path / "s1" / "events.tsv", tmp_path / "s2" / "events.tsv"])


@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
def test_item_features_pool_replicates_by_mean(tmp_path, suffix):
    from psytwill.timelines import load_item_features

    rows = [dict(stimulus_id="001", voice=None, time=np.nan, onset=np.nan, offset=np.nan,
                 chunk_idx=ch, model="minilm", feature="minilm_000", value=v)
            for ch, v in enumerate([1.0, 2.0, 30.0])]
    p = tmp_path / f"feat{suffix}"
    long = pd.DataFrame(rows)
    long.to_csv(p, index=False) if suffix == ".csv" else long.to_parquet(p, index=False)
    wide, _ = load_item_features(p)
    assert list(wide["stimulus_id"]) == ["001"]  # a key, not the number 1
    assert wide["minilm_000"].tolist() == [11.0]


# --------------------------------------------------------------------------
# subjects, NA parsing, index handling
# --------------------------------------------------------------------------

def test_two_subjects_never_share_lags_or_context(tmp_path, registry_dir, features_table):
    f = tmp_path / "subs"
    f.mkdir()
    a = f / "sub-01_ses-01_task-TBencoding_run-01_events.tsv"
    b = f / "sub-02_ses-01_task-TBencoding_run-01_events.tsv"
    _tb_events(a, [(1, "cabin", "nova", 1), (2, "river", "echo", 2)])
    _tb_events(b, [(2, "river", "echo", 2), (1, "cabin", "nova", 1)])
    tl = add_lags(read_events([a, b], Registry.from_dir(registry_dir)))
    # each subject's rows stay together, in that subject's order
    assert tl["subject"].tolist() == ["01"] * 4 + ["02"] * 4
    # the other subject's showing of the same item is not a prior presentation
    assert (tl.loc[tl["is_stimulus"], "n_prior"] == 0).all()
    assert tl["lag_seconds"].isna().all()
    wide, cols = load_item_features(features_table)
    out = add_context_distance(attach_features(tl, wide), "clip", cols["clip"], k=5)
    first = out[(out["subject"] == "02") & out["trial_type"].eq("image")].iloc[0]
    assert np.isnan(first["ctx_clip_k5_cosdist"])  # no context from another subject


def test_words_that_look_like_missing_values_resolve(tmp_path):
    p = tmp_path / "sub-01_ses-01_task-words_run-01_events.tsv"
    p.write_text("onset\tduration\tstimulus_id\tvoice\n0\t1\tnone\tnova\n2\t1\tnan\tn/a\n"
                 "4\t1\tNA\techo\n6\t1\tn/a\tn/a\n")
    tl = read_events([p])
    assert tl["stimulus_id"].tolist()[:3] == ["none", "nan", "NA"]
    assert tl["is_stimulus"].tolist() == [True, True, True, False]
    v = tl["voice"].tolist()
    assert v[0] == "nova" and pd.isna(v[1]) and v[2] == "echo"


def test_registry_words_that_look_like_missing_values(tmp_path, registry_dir):
    pd.DataFrame({"stimulus_id": ["none", "null"], "itmno": [1, 2],
                  "presented_voice": ["nova", "echo"]}).to_csv(
        registry_dir / "twp1000.tsv", sep="\t", index=False)
    p = tmp_path / "sub-01_ses-01_task-TBencoding_run-01_events.tsv"
    p.write_text("onset\tduration\ttrial_type\tword\tvoice\tmmmId\n"
                 "0\t1\tword\tnone\tnova\tn/a\n2\t1\tword\tnull\techo\tn/a\n")
    tl = read_events([p], Registry.from_dir(registry_dir))
    assert tl["stimulus_id"].tolist() == ["none", "null"]


def test_isna_recognises_pandas_na():
    from psytwill.timelines import _isna

    assert _isna(pd.NA) and _isna(None) and _isna(np.nan) and _isna("n/a") and _isna("")
    assert not _isna("none") and not _isna("nan")


def test_lags_and_context_accept_a_non_range_index(events, registry_dir, features_table):
    tl = read_events(events, Registry.from_dir(registry_dir))
    want = add_lags(tl)
    shuffled = tl.set_axis(np.arange(len(tl))[::-1] + 100)
    got = add_lags(shuffled)
    np.testing.assert_array_equal(got["lag_trials"].to_numpy(), want["lag_trials"].to_numpy())
    np.testing.assert_array_equal(got["lag_seconds"].to_numpy(), want["lag_seconds"].to_numpy())
    wide, cols = load_item_features(features_table)
    att = attach_features(want, wide)
    ref = add_context_distance(att, "clip", cols["clip"], k=2)["ctx_clip_k2_cosdist"].to_numpy()
    moved = add_context_distance(att.set_axis(att.index + 7), "clip", cols["clip"], k=2)
    np.testing.assert_array_equal(moved["ctx_clip_k2_cosdist"].to_numpy(), ref)


def test_non_numeric_mmm_id_is_a_named_resolution_error(tmp_path, registry_dir):
    p = tmp_path / "sub-01_ses-01_task-TBencoding_run-01_events.tsv"
    p.write_text("onset\tduration\ttrial_type\tmmmId\n0\t1\timage\tabc\n")
    with pytest.raises(InputError, match="mmmId 'abc'"):
        read_events([p], Registry.from_dir(registry_dir))


def test_feature_named_like_a_context_column_is_not_duplicated(tmp_path):
    ev = tmp_path / "sub-01_ses-01_task-x_run-01_events.tsv"
    ev.write_text("onset\tduration\tstimulus_id\n0\t1\tA\n2\t1\tB\n")
    rows = [dict(stimulus_id=s, model="ctx", feature=f"ctx_{j:03d}", value=float(v))
            for s, vec in (("A", (1, 0)), ("B", (0, 1))) for j, v in enumerate(vec)]
    feats = tmp_path / "f.csv"
    pd.DataFrame(rows).to_csv(feats, index=False)
    out = tmp_path / "tl.csv"
    build_timeline([ev], None, out, features=feats, context_model="ctx", context_k=1)
    cols = json.loads(out.with_suffix(".meta.json").read_text())["output"]["columns"]
    assert len(cols) == len(set(cols))
    assert cols[-3:] == ["ctx_000", "ctx_001", "ctx_ctx_k1_cosdist"]


def test_item_features_csv_keeps_ids_that_look_like_missing_values(tmp_path):
    rows = [dict(stimulus_id=s, voice="", time="", onset="", offset="", model="m",
                 feature="m_000", value=v) for s, v in (("NA", 1.0), ("none", 2.0))]
    p = tmp_path / "feat.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    wide, _ = load_item_features(p)
    assert sorted(wide["stimulus_id"]) == ["NA", "none"]


def test_item_features_csv_reads_nan_values_and_times_as_missing(tmp_path):
    # a CSV written with na_rep="NaN": untimed rows say "NaN" in time, a
    # missing value says "NaN", and an id "NA" is still a key
    p = tmp_path / "feat.csv"
    p.write_text("stimulus_id,voice,time,onset,offset,model,feature,value\n"
                 "NA,,NaN,NaN,NaN,m,m_000,1.0\n"
                 "NA,,NaN,NaN,NaN,m,m_000,NaN\n"
                 "b,,NaN,NaN,NaN,m,m_000,3.0\n"
                 "b,,0.5,NaN,NaN,m,m_000,99.0\n")
    wide, _ = load_item_features(p)
    got = dict(zip(wide["stimulus_id"], wide["m_000"]))
    assert got == {"NA": 1.0, "b": 3.0}


def test_a_trial_type_of_none_falls_back_to_the_reference_column(tmp_path, registry_dir):
    p = tmp_path / "sub-01_ses-01_task-T_run-01_events.tsv"
    p.write_text("onset\tduration\ttrial_type\tmmmId\n0\t1\tnone\t2\n")
    tl = read_events([p], Registry.from_dir(registry_dir))
    assert tl["stimulus_id"].tolist() == ["shared0002_nsd00002"]


# --------------------------------------------------------------------------
# load_item_features: one row per held (stimulus_id, voice), as the pivot had
# --------------------------------------------------------------------------

def _load_item_features_pivot_reference(p):
    """The earlier implementation: every column read, then a pivot without
    dropna, which reindexes to the stimulus x voice product."""
    from psytwill.timelines import _NA_VALUES

    if p.suffix == ".parquet":
        long = pd.read_parquet(p)
    else:
        long = pd.read_csv(p, dtype={"stimulus_id": str, "voice": str})
        ids = [c for c in ("stimulus_id", "voice") if c in long.columns]
        raw = pd.read_csv(p, usecols=ids, dtype=str, keep_default_na=False, na_values=_NA_VALUES)
        for c in ids:
            long[c] = raw[c]
    untimed = long
    for col in ("time", "onset", "offset"):
        if col in untimed.columns:
            untimed = untimed[untimed[col].isna()]
    if "voice" not in untimed.columns:
        untimed = untimed.assign(voice=None)
    wide = untimed.pivot_table(index=["stimulus_id", "voice"], columns="feature", values="value",
                               aggfunc="mean", dropna=False).reset_index()
    wide.columns.name = None
    return wide


def _item_store_rows(categorical=False):
    """Voiceless images, words in two voices, a voiceless text model on words,
    replicates, an all-NaN item, an all-NaN feature, a timed row, and ids
    that look like missing values."""
    rows = []

    def add(sid, voice, model, feats, vals, time=np.nan):
        for f, v in zip(feats, vals):
            rows.append(dict(stimulus_id=sid, voice=voice, time=time, onset=np.nan, offset=np.nan,
                             chunk_idx=np.nan, modality="visual", extractor="x", extractor_version="1",
                             model=model, feature=f, value=v, value_str=None))

    img = ["img_000", "img_001", "img_002"]
    add("img-b", None, "img", img, [1.0, 2.0, np.nan])
    add("img-a", None, "img", img, [3.0, np.nan, np.nan])
    add("img-a", None, "img", img, [5.0, 4.0, np.nan])        # replicate: pooled by mean
    add("img-c", None, "img", img, [np.nan, np.nan, np.nan])  # an item with no value
    add("img-a", None, "img", img, [99.0, 99.0, 99.0], time=0.5)  # timed: ignored
    aud = ["aud_000", "aud_001"]
    add("NA", "v2", "aud", aud, [0.1, 0.2])
    add("NA", "v1", "aud", aud, [0.3, 0.4])
    add("none", "v1", "aud", aud, [0.5, np.nan])
    add("river", "v3", "aud", aud, [0.6, 0.7])
    add("NA", None, "txt", ["txt_000"], [7.0])
    add("river", None, "txt", ["txt_000"], [8.0])
    df = pd.DataFrame(rows)
    if categorical:
        df["stimulus_id"] = df["stimulus_id"].astype("category")
        df["feature"] = df["feature"].astype("category")
    return df


@pytest.mark.parametrize("suffix,categorical", [(".parquet", False), (".parquet", True), (".csv", False)])
def test_item_features_keep_held_rows_of_the_pivot(tmp_path, suffix, categorical):
    df = _item_store_rows(categorical)
    p = tmp_path / f"feat{suffix}"
    df.to_parquet(p, index=False) if suffix == ".parquet" else df.to_csv(p, index=False)
    ref = _load_item_features_pivot_reference(p)
    wide, _ = load_item_features(p)
    # the reference's extra rows are the all-NaN product cells no row holds
    held = {(str(s), None if pd.isna(v) else v) for s, v in zip(df["stimulus_id"], df["voice"])}
    in_data = [(str(s), None if pd.isna(v) else v) in held
               for s, v in zip(ref["stimulus_id"], ref["voice"])]
    assert len(ref) > len(wide)
    assert ref.loc[~np.array(in_data)].drop(columns=["stimulus_id", "voice"]).isna().all().all()
    pd.testing.assert_frame_equal(wide, ref.loc[in_data].reset_index(drop=True))

    # and the timeline the features attach to is unchanged
    tl = pd.DataFrame({
        "row_idx": range(8),
        "stimulus_id": ["img-a", "NA", "river", None, "NA", "img-c", "none", "absent"],
        "voice": [None, "v1", "v3", None, "v2", None, "v2", None],
    })
    pd.testing.assert_frame_equal(attach_features(tl, wide), attach_features(tl, ref))


def test_item_features_single_row_and_no_voice_column(tmp_path):
    df = pd.DataFrame({"stimulus_id": ["a"], "model": ["m"], "feature": ["m_000"], "value": [1.5]})
    p = tmp_path / "one.parquet"
    df.to_parquet(p, index=False)
    wide, cols = load_item_features(p)
    pd.testing.assert_frame_equal(wide, _load_item_features_pivot_reference(p))
    assert cols == {"m": ["m_000"]}
