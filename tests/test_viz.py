"""Tests for the movies timeline viewer (psytwill.viz).

Fully offline: synthetic features parquets + a fake film directory, with
placeholder names throughout (film-a, film-b) per the describe-data-
generically norm.
"""

import json
import os
import re

import numpy as np
import pandas as pd
import pytest

from psytwill.exceptions import InputError
from psytwill.viz import movies as M
from psytwill.viz.build import build_movies_bundle

pytest.importorskip("pyarrow")

COLUMNS = ["stimulus_id", "voice", "time", "onset", "offset", "chunk_idx",
           "word_idx", "modality", "extractor", "extractor_version",
           "model", "feature", "value", "value_str"]


def _rows(stimulus_id, model, feature, points, modality="visual",
          value_str=None, chunk_idx=None, word_idx=None):
    """points: [(time, value), ...]"""
    out = []
    for i, (t, v) in enumerate(points):
        out.append({
            "stimulus_id": stimulus_id, "voice": None, "time": t,
            "onset": None, "offset": None,
            "chunk_idx": chunk_idx[i] if chunk_idx else None,
            "word_idx": word_idx[i] if word_idx else None,
            "modality": modality, "extractor": "x2psy",
            "extractor_version": "0.0", "model": model, "feature": feature,
            "value": v, "value_str": value_str[i] if value_str else None,
        })
    return out


@pytest.fixture
def features_dir(tmp_path):
    d = tmp_path / "psytwill"
    d.mkdir()
    grid = [(i * 0.5, float(i)) for i in range(6)]
    frames = (
        _rows("film-a", "motion", "motion_energy", grid)
        + _rows("film-a", "clip", "clip_000", grid)          # embedding: out
        + _rows("film-a", "saliency", "saliency_00_01", grid)  # grid cell: out
        + _rows("film-a", "caption", "caption_text",
                [(0.0, None), (0.5, None), (1.0, None)],
                value_str=["a scene", "a scene", "another scene"])
        + _rows("film-b", "motion", "motion_energy", grid)
        + _rows("film-b", "clip", "clip_000", grid)
    )
    pd.DataFrame(frames, columns=COLUMNS).to_parquet(
        d / "movies_frames_features.parquet")

    audio = _rows("film-a", "loudness", "loudness_db",
                  [(0.25 + i * 0.5, -20.0 + i) for i in range(6)],
                  modality="audio")
    pd.DataFrame(audio, columns=COLUMNS).to_parquet(
        d / "movies_audio_frames_features.parquet")

    # word grain: word2psy-style GLOBAL chunk_idx (film-a starts at 100)
    # and global word_idx, one extra token vs the transcript CSV in chunk 0
    word_points = [(None, 1.0), (None, 2.0), (None, 3.0), (None, 4.0)]
    chunk_idx, word_idx = [100, 100, 100, 101], [40, 41, 42, 43]
    words = _rows("film-a", "surprise", "surprise_bits", word_points,
                  modality="text", chunk_idx=chunk_idx, word_idx=word_idx)
    for dim in ("minilm_000", "minilm_001"):
        words += _rows("film-a", "minilm", dim,
                       [(None, float(i)) for i in range(4)],
                       modality="text", chunk_idx=chunk_idx, word_idx=word_idx)
    pd.DataFrame(words, columns=COLUMNS).to_parquet(
        d / "movies_transcript_words_features.parquet")
    return d


@pytest.fixture
def films_dir(tmp_path):
    root = tmp_path / "movies"
    for slug in ("film-a", "film-b"):
        film = root / slug
        (film / "frames").mkdir(parents=True)
        for i in range(6):
            (film / "frames" / f"frame_{i * 0.5:.3f}.jpg").write_bytes(b"\xff")
    (root / "film-a" / "audio.m4a").write_bytes(b"\x00")
    (root / "film-a" / "transcribe_transcript_words.csv").write_text(
        "stimulus_id,chunk_idx,word_idx,word,onset,offset,transcribe_probability\n"
        "film-a,0,0,hello,0.10,0.50,0.9\n"
        "film-a,0,1,there,0.50,0.90,0.9\n"
        "film-a,1,0,friend,1.20,1.60,0.9\n")
    (root / "film-a" / "transcribe_transcript.csv").write_text(
        "stimulus_id,chunk_idx,onset,offset,transcribe_text,transcribe_asr_confidence\n"
        "film-a,0,0.10,0.90,hello there,0.9\n"
        "film-a,1,1.20,1.60,friend,0.9\n")
    (root / "film-a" / "diarize_speakers.csv").write_text(
        "stimulus_id,turn_idx,speaker,onset,offset\n"
        "film-a,0,SPEAKER_00,0.0,1.0\n")
    return root


def test_rebuild_leaves_hard_linked_copies_alone(features_dir, films_dir, tmp_path):
    out, shared = tmp_path / "bundle", tmp_path / "shared"
    build_movies_bundle(features_dir, films_dir, out_dir=out, projections={})
    files = sorted(p for p in out.rglob("*") if p.is_file())
    for p in files:
        p.write_text("old")
        p.chmod(0o664)
        link = shared / p.relative_to(out)
        link.parent.mkdir(parents=True, exist_ok=True)
        os.link(p, link)
    build_movies_bundle(features_dir, films_dir, out_dir=out, projections={})
    assert sorted(p for p in out.rglob("*") if p.is_file()) == files
    for p in files:
        assert p.read_text() != "old"
        assert p.stat().st_mode & 0o777 == 0o664
        assert (shared / p.relative_to(out)).read_text() == "old"


def test_scalar_features_excludes_embeddings_and_grid_cells(features_dir):
    names = M.scalar_features(features_dir / "movies_frames_features.parquet")
    assert "motion_energy" in names and "caption_text" in names
    assert "clip_000" not in names
    assert "saliency_00_01" not in names


def test_load_tables_missing_dir_is_loud(tmp_path):
    with pytest.raises(InputError, match=str(tmp_path)):
        M.load_tables(tmp_path)


def test_film_payload_grids_captions_and_media(features_dir, films_dir):
    tables = M.load_tables(features_dir)
    assert M.film_slugs(tables) == ["film-a", "film-b"]
    p = M.film_payload("film-a", tables, films_dir)

    motion = next(s for s in p["series"] if s["f"] == "motion_energy")
    assert motion["align"] == "grid" and motion["t0"] == 0.0 and motion["dt"] == 0.5
    assert motion["v"] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    loud = next(s for s in p["series"] if s["f"] == "loudness_db")
    assert loud["t0"] == 0.25  # the audio grid offset stays visible as data

    # captions collapse to change-points
    assert p["captions"] == [[0.0, "a scene"], [1.0, "another scene"]]

    assert p["media"]["audio"] == "film-a/audio.m4a"
    assert p["media"]["frames_dir"] == "film-a/frames"
    assert p["media"]["frames"][0] == 0.0 and len(p["media"]["frames"]) == 6
    assert [w[4] for w in p["media"]["words"]] == ["hello", "there", "friend"]
    assert p["media"]["speakers"] == [[0.0, 1.0, "SPEAKER_00"]]
    assert p["duration"] >= 2.75


def test_word_alignment_rebases_global_chunk_and_word_indices(features_dir, films_dir):
    tables = M.load_tables(features_dir)
    p = M.film_payload("film-a", tables, films_dir)
    sup = next(s for s in p["series"] if s["f"] == "surprise_bits")
    assert sup["align"] == "word"
    # chunk 100 -> local 0 (words hello, there + one dropped extra token);
    # chunk 101 -> local 1 (word friend)
    assert sup["v"] == [1.0, 2.0, 4.0]


def test_film_without_transcript_or_audio_is_graceful(features_dir, films_dir):
    tables = M.load_tables(features_dir)
    p = M.film_payload("film-b", tables, films_dir)
    assert p["media"]["audio"] is None
    assert p["media"]["words"] == [] and p["media"]["chunks"] == []
    assert any(s["f"] == "motion_energy" for s in p["series"])
    assert not any(s["align"] in ("word", "chunk") for s in p["series"])


def test_payload_js_shape(features_dir, films_dir):
    tables = M.load_tables(features_dir)
    p = M.film_payload("film-a", tables, films_dir)
    js = M.payload_js(p)
    body = json.loads(re.search(r"= (\{.*\});", js, re.S).group(1))
    assert body["slug"] == "film-a"


def test_build_bundle_layout_and_media_root(features_dir, films_dir):
    page = build_movies_bundle(features_dir, films_dir)
    out = films_dir / "viz" / "timeline"
    assert page == out / "index.html"
    html = page.read_text()
    assert 'MEDIA_ROOT = "../.."' in html
    assert "__PSYTWILL_INDEX__" not in html and "__PSYTWILL_VERSION__" not in html
    index = json.loads(re.search(r"INDEX = (\[.*?\]);", html).group(1))
    assert [f["slug"] for f in index] == ["film-a", "film-b"]
    assert (out / "data" / "film-a.js").exists()
    meta = json.loads((out / "viewer.meta.json").read_text())
    assert meta["n_films"] == 2


def test_build_bundle_slug_subset_and_unknown(features_dir, films_dir, tmp_path):
    out = tmp_path / "bundle"
    build_movies_bundle(features_dir, films_dir, out_dir=out, slugs=["film-b"])
    assert not (out / "data" / "film-a.js").exists()
    with pytest.raises(InputError, match="film-zz"):
        build_movies_bundle(features_dir, films_dir, out_dir=out, slugs=["film-zz"])


def test_parse_projection_spec():
    assert M.parse_projection_spec(None) == M.PROJECTION_DEFAULTS
    assert M.parse_projection_spec("none") == {}
    assert M.parse_projection_spec("visual=dinov2") == {"visual": "dinov2"}
    with pytest.raises(InputError, match="haptic"):
        M.parse_projection_spec("haptic=touch2psy")
    with pytest.raises(InputError, match="not"):
        M.parse_projection_spec("clip")


def test_projections_time_and_word_grain(features_dir, films_dir):
    media = {s: M.film_media(films_dir / s) for s in ("film-a", "film-b")}
    proj = M.compute_projections(
        features_dir, {"visual": "clip", "text": "minilm"}, media)

    vis = next(e for e in proj["film-a"] if e["m"] == "visual")
    assert vis["align"] == "times" and vis["model"] == "clip"
    assert vis["t"] == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    assert len(vis["xy"]) == 6 and len(vis["xy"][0]) == 2

    txt = next(e for e in proj["film-a"] if e["m"] == "text")
    assert txt["align"] == "word"
    # 3 CSV words, all reached through the global-index rebase (the extra
    # word2psy token in chunk 0 is dropped)
    assert len(txt["xy"]) == 3 and all(c is not None for c in txt["xy"])

    # film-b has no transcript: only the visual trajectory
    assert [e["m"] for e in proj["film-b"]] == ["visual"]


def test_projections_missing_model_warns_not_raises(features_dir, films_dir):
    media = {"film-a": M.film_media(films_dir / "film-a")}
    with pytest.warns(UserWarning, match="dinov2"):
        proj = M.compute_projections(features_dir, {"visual": "dinov2"}, media)
    assert proj["film-a"] == []


def test_build_bundle_ships_projections(features_dir, films_dir, tmp_path):
    out = tmp_path / "bundle"
    build_movies_bundle(features_dir, films_dir, out_dir=out,
                        projections={"visual": "clip"})
    body = json.loads(re.search(
        r"= (\{.*\});", (out / "data" / "film-a.js").read_text(), re.S).group(1))
    assert [e["model"] for e in body["proj"]] == ["clip"]

    build_movies_bundle(features_dir, films_dir, out_dir=out, projections={})
    body = json.loads(re.search(
        r"= (\{.*\});", (out / "data" / "film-a.js").read_text(), re.S).group(1))
    assert body["proj"] == []


def test_registry_titles(features_dir, films_dir, tmp_path):
    reg = tmp_path / "movies.tsv"
    reg.write_text("stimulus_id\tmovie_name\tstyle\tduration_s\n"
                   "film-a\tFilm A\tAnimated\t120\n")
    rows = M.load_registry(reg)
    tables = M.load_tables(features_dir)
    p = M.film_payload("film-a", tables, films_dir, rows["film-a"])
    assert p["title"] == "Film A"
    assert p["duration"] == 120.0


# ---------------------------------------------------------------------------
# projection families (movies_<family>_<stream>): trajectories, never lanes
# ---------------------------------------------------------------------------

def _family_rows(stimulus_id, model, dims, n, *, time0=0.0, chunk0=None,
                 modality="visual"):
    out = []
    for d in range(dims):
        if chunk0 is None:
            pts = [(time0 + i * 0.5, float((i + 1) * (d + 2) % 7)) for i in range(n)]
            out += _rows(stimulus_id, model, f"{model}_{d:03d}", pts, modality=modality)
        else:
            pts = [(None, float((i + 1) * (d + 2) % 7)) for i in range(n)]
            out += _rows(stimulus_id, model, f"{model}_{d:03d}", pts, modality=modality,
                         chunk_idx=[chunk0 + i for i in range(n)])
    return out


@pytest.fixture
def family_dir(features_dir):
    """A `fam` family beside the battery: frames + audio start-stamped,
    chunks on word2psy's global chunk numbering (film-a starts at 100)."""
    pd.DataFrame(_family_rows("film-a", "fam_v", 3, 6), columns=COLUMNS).to_parquet(
        features_dir / "movies_fam_frames_features.parquet")
    pd.DataFrame(_family_rows("film-a", "fam_a", 3, 6, modality="audio"),
                 columns=COLUMNS).to_parquet(
        features_dir / "movies_fam_audio_frames_features.parquet")
    pd.DataFrame(_family_rows("film-a", "fam_l", 3, 3, chunk0=100, modality="text"),
                 columns=COLUMNS).to_parquet(
        features_dir / "movies_fam_transcript_chunks_features.parquet")
    # not a family stream: a caption corpus table stays unread
    pd.DataFrame(_family_rows("film-a", "other", 3, 6), columns=COLUMNS).to_parquet(
        features_dir / "movies_caption_chunks_features.parquet")
    return features_dir


@pytest.fixture
def films_three_chunks(films_dir):
    path = films_dir / "film-a" / "transcribe_transcript.csv"
    path.write_text(path.read_text() + "film-a,2,2.00,3.00,again,0.9\n")
    return films_dir


def test_discover_families_skips_battery_and_non_streams(family_dir):
    found = [(f, s) for f, s, _ in M.discover_families(family_dir)]
    assert sorted(found) == [("fam", "audio_frames"), ("fam", "frames"),
                             ("fam", "transcript_chunks")]


def test_family_trajectories_stamp_and_chunk_alignment(family_dir, films_three_chunks):
    media = {"film-a": M.film_media(films_three_chunks / "film-a")}
    proj = {e["model"]: e for e in
            M.compute_family_projections(family_dir, media)["film-a"]}
    assert set(proj) == {"fam_v", "fam_a", "fam_l"}
    assert all(e["family"] == "fam" and e["align"] == "times" for e in proj.values())
    # battery frames stamp bin starts: the family's frames stay put
    assert proj["fam_v"]["t"] == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    assert proj["fam_v"]["m"] == "visual"
    # battery audio stamps centers: the start-stamped family moves +window/2
    assert proj["fam_a"]["t"] == [0.25, 0.75, 1.25, 1.75, 2.25, 2.75]
    # chunks 100-102 rebase to the CSV's 0-2 and sit at their midpoints
    assert proj["fam_l"]["t"] == [0.5, 1.4, 2.5]
    assert proj["fam_l"]["m"] == "text"


def _audio_grid(stimulus_id, model, t0, step, n=6):
    return _rows(stimulus_id, model, f"{model}_db",
                 [(t0 + i * step, float(i)) for i in range(n)], modality="audio")


def _family_audio(features_dir, rows):
    pd.DataFrame(rows, columns=COLUMNS).to_parquet(
        features_dir / "movies_fam_audio_frames_features.parquet")


def _battery_audio(features_dir, *groups):
    """One parquet row group per entry of ``groups`` (lists of rows)."""
    rows = [r for g in groups for r in g]
    pd.DataFrame(rows, columns=COLUMNS).to_parquet(
        features_dir / "movies_audio_frames_features.parquet",
        row_group_size=len(groups[0]))


@pytest.mark.parametrize("coarse_first", [True, False])
def test_family_stamp_refuses_battery_models_that_disagree(
        features_dir, films_dir, coarse_first):
    # compose's rule: every battery model's stamp on the family's 0.5 s grid
    # must agree — a 1 s center grid reads as starts there, a 0.5 s center
    # grid as centers — whichever model the writer put first
    coarse = _audio_grid("film-a", "coarse", 0.5, 1.0, n=3)
    fine = _audio_grid("film-a", "loudness", 0.25, 0.5)
    _battery_audio(features_dir, *((coarse, fine) if coarse_first else (fine, coarse)))
    _family_audio(features_dir, _family_rows("film-a", "fam_a", 3, 6, modality="audio"))
    media = {"film-a": M.film_media(films_dir / "film-a")}
    with pytest.raises(InputError, match="disagree"):
        M.compute_family_projections(features_dir, media)


def test_family_stamp_reference_reads_the_shown_films(features_dir, films_dir):
    # the battery's first row group is another film on a start grid; the
    # shown film's battery rows stamp centers, so the family moves +window/2
    _battery_audio(features_dir, _audio_grid("film-b", "loudness", 0.0, 0.5),
                   _audio_grid("film-a", "loudness", 0.25, 0.5))
    _family_audio(features_dir, _family_rows("film-a", "fam_a", 3, 6, modality="audio"))
    media = {"film-a": M.film_media(films_dir / "film-a")}
    (entry,) = M.compute_family_projections(features_dir, media)["film-a"]
    assert entry["t"] == [0.25, 0.75, 1.25, 1.75, 2.25, 2.75]


def test_family_stamp_window_is_inferred_per_film(features_dir, films_dir):
    # film-a's family rows stamp starts, film-b's centers, on one 0.5 s grid:
    # their union steps 0.25 s, which must not become either film's window
    _battery_audio(features_dir, _audio_grid("film-a", "loudness", 0.25, 0.5)
                   + _audio_grid("film-b", "loudness", 0.25, 0.5))
    _family_audio(features_dir,
                  _family_rows("film-a", "fam_a", 3, 6, modality="audio")
                  + _family_rows("film-b", "fam_a", 3, 6, time0=0.25,
                                 modality="audio"))
    media = {slug: M.film_media(films_dir / slug) for slug in ("film-a", "film-b")}
    proj = M.compute_family_projections(features_dir, media)
    centers = [0.25, 0.75, 1.25, 1.75, 2.25, 2.75]
    assert proj["film-a"][0]["t"] == centers   # moved +window/2
    assert proj["film-b"][0]["t"] == centers   # already on the battery's stamp


def test_battery_times_streams_to_the_simple_readers_stamps(
        features_dir, monkeypatch):
    # many features per model share one grid; three films, two shown; small
    # row groups so the reduction spans batches. The streamed reader must
    # give the whole-table read's distinct (model, time) rows and stamps
    # without materializing the table.
    import pyarrow.parquet as pq

    rows = []
    for film, t0 in (("film-a", 0.25), ("film-b", 0.25), ("film-c", 0.0)):
        for feat in range(4):
            rows += _rows(film, "loudness", f"loudness_{feat:03d}",
                          [(t0 + i * 0.5, float(i)) for i in range(6)],
                          modality="audio")
            rows += _rows(film, "pitch", f"pitch_{feat:03d}",
                          [(0.25 + i * 1.0, float(i)) for i in range(3)],
                          modality="audio")
    rows += _rows("film-a", "pitch", "pitch_000", [(None, 1.0)], modality="audio")
    path = features_dir / "movies_audio_frames_features.parquet"
    pd.DataFrame(rows, columns=COLUMNS).to_parquet(path, row_group_size=7)
    assert pq.ParquetFile(path).num_row_groups > 10
    shown = {"film-a": {}, "film-b": {}}
    simple = (pd.read_parquet(path, columns=["model", "time"],
                              filters=[("stimulus_id", "in", list(shown))])
              .dropna().drop_duplicates())

    def whole_table(*a, **k):
        raise AssertionError("battery stamp read materialized the table")
    monkeypatch.setattr(pd, "read_parquet", whole_table)
    monkeypatch.setattr(pq, "read_table", whole_table)
    streamed = M._battery_times(features_dir, "audio_frames", shown)

    def norm(df):
        return (df[["model", "time"]].astype({"model": str, "time": float})
                .sort_values(["model", "time"]).reset_index(drop=True))
    pd.testing.assert_frame_equal(norm(streamed), norm(simple))
    for window in (0.5, 1.0):
        try:
            want = M._battery_stamp(simple, "audio_frames", window)
        except InputError as exc:
            with pytest.raises(InputError, match=re.escape(str(exc)[:40])):
                M._battery_stamp(streamed, "audio_frames", window)
        else:
            assert M._battery_stamp(streamed, "audio_frames", window) == want
    assert M._battery_times(features_dir, "frames_missing", shown) is None


@pytest.mark.parametrize("reference", ["battery", "family"])
def test_family_chunk_trajectory_rebases_on_the_film_not_its_own_rows(
        features_dir, films_three_chunks, reference):
    # the family model has no row for the film's first chunk (100): its
    # points must still sit on chunks 1-3, not slide back to 0-2
    path = films_three_chunks / "film-a" / "transcribe_transcript.csv"
    path.write_text(path.read_text() + "film-a,3,3.00,4.00,more,0.9\n")
    fam = _family_rows("film-a", "fam_l", 3, 3, chunk0=101, modality="text")
    if reference == "battery":   # the lanes' table names chunk 100
        lane = _rows("film-a", "sentiment", "sentiment_score",
                     [(None, float(i)) for i in range(4)], modality="text",
                     chunk_idx=[100, 101, 102, 103])
        pd.DataFrame(lane, columns=COLUMNS).to_parquet(
            features_dir / "movies_transcript_chunks_features.parquet")
    else:   # no battery table: another model of the family names it
        fam += _family_rows("film-a", "fam_m", 3, 4, chunk0=100, modality="text")
    pd.DataFrame(fam, columns=COLUMNS).to_parquet(
        features_dir / "movies_fam_transcript_chunks_features.parquet")
    media = {"film-a": M.film_media(films_three_chunks / "film-a")}
    proj = {e["model"]: e for e in
            M.compute_family_projections(features_dir, media)["film-a"]}
    assert proj["fam_l"]["t"] == [1.4, 2.5, 3.5]


def test_family_tables_never_become_lanes(family_dir, films_three_chunks):
    tables = M.load_tables(family_dir)
    assert not any("fam" in stem for stem in tables)
    p = M.film_payload("film-a", tables, films_three_chunks)
    assert not any(s["model"].startswith("fam_") for s in p["series"])


def test_build_bundle_ships_family_trajectories(family_dir, films_three_chunks, tmp_path):
    out = tmp_path / "bundle"
    build_movies_bundle(family_dir, films_three_chunks, out_dir=out,
                        projections={"visual": "clip"})
    body = json.loads(re.search(
        r"= (\{.*\});", (out / "data" / "film-a.js").read_text(), re.S).group(1))
    assert [e["model"] for e in body["proj"]] == ["clip", "fam_a", "fam_v", "fam_l"]
    meta = json.loads((out / "viewer.meta.json").read_text())
    assert meta["family_tables"] == ["movies_fam_audio_frames",
                                     "movies_fam_frames",
                                     "movies_fam_transcript_chunks"]

    build_movies_bundle(family_dir, films_three_chunks, out_dir=out,
                        projections={"visual": "clip"}, families=False)
    body = json.loads(re.search(
        r"= (\{.*\});", (out / "data" / "film-a.js").read_text(), re.S).group(1))
    assert [e["model"] for e in body["proj"]] == ["clip"]


def test_registry_empty_cells_are_none_so_the_payload_is_strict_json(tmp_path):
    reg = tmp_path / "movies.tsv"
    pd.DataFrame({"stimulus_id": ["f1"], "movie_name": ["Film One"], "style": [None],
                  "duration_s": [2.0]}).to_csv(reg, sep="\t", index=False)
    row = M.load_registry(reg)["f1"]
    assert row["style"] is None
    json.dumps(row, allow_nan=False)


# ---------------------------------------------------------------------------
# the page script, run under node against a minimal DOM stand-in
# ---------------------------------------------------------------------------

_NODE_DRIVER = r"""
const vm = require("vm"), fs = require("fs");
const [page, films, snippet] = [2, 3, 4].map(i => fs.readFileSync(process.argv[i], "utf8"));
const calls = [], els = {}, rafs = new Map();
let rafId = 0;
function makeCtx(owner) {
  const store = {};
  return new Proxy(store, {
    get(t, k) {
      if (k in t) return t[k];
      return (...a) => { calls.push([owner, String(k), ...a]);
                         if (k === "measureText") return {width: 10}; };
    },
    set(t, k, v) { t[k] = v; return true; },
  });
}
function makeEl(tag, id) {
  const listeners = {};
  const el = {
    tagName: String(tag || "div").toUpperCase(), id: id || "", style: {}, dataset: {},
    hidden: false, clientWidth: 800, clientHeight: 400, innerHTML: "", textContent: "",
    value: "", src: "", children: [], paused: true, currentTime: 0, _loads: 0,
    classList: {add() {}, remove() {}},
    addEventListener(t, fn) { (listeners[t] = listeners[t] || []).push(fn); },
    _fire(t, ev) { (listeners[t] || []).forEach(fn => fn(Object.assign(
      {target: el, preventDefault() {}}, ev || {}))); },
    appendChild(c) { el.children.push(c); return c; },
    append(...cs) { el.children.push(...cs); },
    setAttribute(k, v) { el[k] = v; },
    removeAttribute(k) { el[k] = ""; },
    getBoundingClientRect() { return {left: 0, top: 0, right: el.clientWidth,
      bottom: el.clientHeight, width: el.clientWidth, height: el.clientHeight}; },
    getContext() { return el._ctx || (el._ctx = makeCtx(el.id)); },
    pause() { el.paused = true; }, play() { el.paused = false; }, load() { el._loads++; },
  };
  return el;
}
const winListeners = {};
const sandbox = {
  console, JSON, Math, Object, Array, Set, Map, Number, String, isFinite, isNaN,
  parseInt, parseFloat, encodeURIComponent, decodeURIComponent, Infinity, NaN,
  devicePixelRatio: 1, alert() {}, setTimeout() { return 0; },
  location: {hash: ""},
  getComputedStyle() { return {getPropertyValue: () => "#123456"}; },
  matchMedia() { return {addEventListener() {}}; },
  addEventListener(t, fn) { (winListeners[t] = winListeners[t] || []).push(fn); },
  requestAnimationFrame(fn) { rafs.set(++rafId, fn); return rafId; },
  cancelAnimationFrame(id) { rafs.delete(id); },
  document: {
    getElementById(id) { return els[id] || (els[id] = makeEl("div", id)); },
    createElement(tag) { return makeEl(tag); },
    createTextNode(s) { return {textContent: s}; },
    querySelector() { return null; },
    head: makeEl("head"), body: makeEl("body"), documentElement: makeEl("html"),
  },
  __calls: calls, __els: els, __rafs: rafs, __out: null,
  __fireWin(t, ev) { (winListeners[t] || []).forEach(fn => fn(Object.assign(
    {preventDefault() {}}, ev || {}))); },
  PSYTWILL_VIZ: {films: JSON.parse(films)},
};
sandbox.window = sandbox;
vm.createContext(sandbox);
vm.runInContext(page + "\n;__out = (function () {\n" + snippet + "\n})();\n", sandbox);
process.stdout.write(JSON.stringify(sandbox.__out));
"""


def _page_script(index=(), media_root=".."):
    """The viewer's <script> body, placeholders filled as the build does."""
    from importlib import resources

    from psytwill.viz.build import TEMPLATE, render_page

    template = (resources.files("psytwill.viz") / TEMPLATE).read_text("utf-8")
    html = render_page(template, list(index), media_root, "0")
    return re.search(r"<script>(.*)</script>", html, re.S).group(1)


def _run_page(tmp_path, snippet, films=None, index=(), media_root=".."):
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("no node runtime for the page-script tests")
    paths = {}
    for name, text in (("driver.js", _NODE_DRIVER), ("page.js", _page_script(index, media_root)),
                       ("films.json", json.dumps(films or {})), ("snippet.js", snippet)):
        paths[name] = tmp_path / name
        paths[name].write_text(text, encoding="utf-8")
    res = subprocess.run([node, str(paths["driver.js"]), str(paths["page.js"]),
                          str(paths["films.json"]), str(paths["snippet.js"])],
                         capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)


def _js_payload(slug="film-a", duration=10.0, **over):
    p = {"slug": slug, "title": slug, "style": None, "duration": duration,
         "media": {"frames": [], "frames_dir": None, "audio": None,
                   "words": [], "chunks": [], "speakers": []},
         "captions": [], "series": [], "proj": []}
    for k, v in over.items():
        if k in p["media"]:
            p["media"][k] = v
        else:
            p[k] = v
    return p


def test_page_script_harness_boots(tmp_path):
    out = _run_page(tmp_path, "onFilm('film-a'); return [state.film, state.view];",
                    films={"film-a": _js_payload()})
    assert out == ["film-a", [0, 10.0]]


# ---------------------------------------------------------------------------
# payload and page regressions
# ---------------------------------------------------------------------------

def test_frame_stamps_rebuild_their_filenames(tmp_path):
    film = tmp_path / "film-x"
    (film / "frames").mkdir(parents=True)
    names = ["frame_0.000.jpg", "frame_99.875.jpg", "frame_100.333.jpg",
             "frame_1000.250.jpg"]
    for n in names:
        (film / "frames" / n).write_bytes(b"\xff")
    media = M.film_media(film)
    # the page requests frame_<t.toFixed(3)>.jpg for each shipped stamp
    assert {f"frame_{t:.3f}.jpg" for t in media["frames"]} == set(names)


def test_auto_follow_keeps_the_view_span_at_playback_end(tmp_path):
    out = _run_page(tmp_path, """
        onFilm('film-a');
        state.view = [2, 6];
        audio.currentTime = 10; state.playing = true; tick();
        const atEnd = state.view.slice();
        cv._fire('wheel', {deltaY: 200, offsetX: 400});
        return {atEnd, zoomedOut: state.view, step: niceStep(0)};
    """, films={"film-a": _js_payload(duration=10.0)})
    assert out["atEnd"] == [6, 10]
    a, b = out["zoomedOut"]
    assert a is not None and b is not None and b - a > 4
    assert out["step"] is not None and out["step"] > 0


def test_wheel_zooms_out_of_a_sub_second_view(tmp_path):
    out = _run_page(tmp_path, """
        onFilm('film-a'); state.view = [9.5, 10];
        cv._fire('wheel', {deltaY: 200, offsetX: 400});
        return state.view;
    """, films={"film-a": _js_payload(duration=10.0)})
    assert out[1] - out[0] > 0.5


def test_drag_before_a_film_loads_does_not_throw(tmp_path):
    out = _run_page(tmp_path, """
        cv._fire('mousedown', {offsetX: 400, clientX: 400});
        __fireWin('mousemove', {target: {}, offsetX: 3, clientX: 200});
        return state.payload;
    """)
    assert out is None


def test_registry_empty_cells_stay_none_on_all_text_rows(tmp_path):
    # a row whose filled cells are all strings: per-row dtype inference
    # must not turn its empty cells back into NaN
    reg = tmp_path / "movies.tsv"
    reg.write_text("stimulus_id\tmovie_name\tstyle\tduration_s\nf1\tFilm One\t\t\n")
    row = M.load_registry(reg)["f1"]
    assert row["style"] is None and row["duration_s"] is None
    json.dumps(row, allow_nan=False)


def _registry_with_title(tmp_path, slug, title):
    reg = tmp_path / "movies.tsv"
    pd.DataFrame({"stimulus_id": [slug], "movie_name": [title], "style": [None],
                  "duration_s": [None]}).to_csv(reg, sep="\t", index=False)
    return reg


def test_build_page_escapes_injected_title_and_media_root(features_dir, films_dir, tmp_path):
    title = "</script><script>window.pwned = 1</script> __MEDIA_ROOT__ & more"
    reg = _registry_with_title(tmp_path, "film-a", title)
    weird = tmp_path / 'fi"lm\\s'
    films_dir.rename(weird)
    page = build_movies_bundle(features_dir, weird, out_dir=tmp_path / "bundle",
                               registry=reg, projections={})
    html = page.read_text()
    assert html.count("</script") == 1
    index = json.loads(re.search(r"const INDEX = (.*);\n", html).group(1))
    assert index[0]["title"] == title
    media_root = json.loads(re.search(r"const MEDIA_ROOT = (.*);\n", html).group(1))
    assert media_root == '../fi"lm\\s'
    import shutil

    node = shutil.which("node")
    if node:   # the filled-in page script must still parse
        import subprocess
        script = tmp_path / "page.js"
        script.write_text(re.search(r"<script>(.*)</script>", html, re.S).group(1))
        assert subprocess.run([node, "--check", str(script)]).returncode == 0


def test_word_projection_rebases_on_every_model_not_its_own_rows(features_dir, films_dir):
    # the projection model drops the first token of chunk 100 (OOV) that
    # the lanes' models keep: the chunk's base must not move with it
    rows = []
    for dim in ("ft_000", "ft_001"):
        rows += _rows("film-a", "ft", dim,
                      [(None, float(i * (j + 1) % 5)) for j, i in enumerate((1, 2, 4))],
                      modality="text", chunk_idx=[100, 100, 101], word_idx=[41, 42, 43])
    path = features_dir / "movies_transcript_words_features.parquet"
    df = pd.concat([pd.read_parquet(path), pd.DataFrame(rows, columns=COLUMNS)])
    df.to_parquet(path)
    media = {"film-a": M.film_media(films_dir / "film-a")}
    proj = M.compute_projections(features_dir, {"text": "ft"}, media)["film-a"]
    xy = proj[0]["xy"]
    # word 41 -> "there" (chunk 0, pos 1); word 42 -> the extra token, no
    # CSV word; word 43 -> "friend"; "hello" (word 40) has no point
    assert xy[0] is None and xy[1] is not None and xy[2] is not None


def test_projection_reads_only_the_named_model(features_dir, films_dir):
    media = {"film-a": M.film_media(films_dir / "film-a")}
    before = M.compute_projections(features_dir, {"visual": "clip"}, media)["film-a"]
    # a second model whose features happen to carry the clip_NNN names
    path = features_dir / "movies_frames_features.parquet"
    extra = _rows("film-a", "other", "clip_000", [(i * 0.5, float(i % 3)) for i in range(6)])
    pd.concat([pd.read_parquet(path), pd.DataFrame(extra, columns=COLUMNS)]).to_parquet(path)
    after = M.compute_projections(features_dir, {"visual": "clip"}, media)["film-a"]
    assert after == before


def test_projection_model_without_rows_warns(features_dir, films_dir):
    # feature names match the model prefix, but another model carries them
    path = features_dir / "movies_frames_features.parquet"
    extra = _rows("film-a", "other", "solo_000", [(i * 0.5, float(i % 3)) for i in range(6)])
    pd.concat([pd.read_parquet(path), pd.DataFrame(extra, columns=COLUMNS)]).to_parquet(path)
    media = {"film-a": M.film_media(films_dir / "film-a")}
    with pytest.warns(UserWarning, match="no rows of model solo"):
        proj = M.compute_projections(features_dir, {"visual": "solo"}, media)
    assert proj["film-a"] == []


def test_non_finite_values_and_times_never_reach_the_strict_payload(tmp_path):
    feats = tmp_path / "feats"
    feats.mkdir()
    audio = _rows("film-a", "loudness", "loudness_db",
                  [(0.25, -20.0), (0.75, float("-inf")), (1.25, -18.0),
                   (float("nan"), -17.0), (1.75, float("inf"))], modality="audio")
    pd.DataFrame(audio, columns=COLUMNS).to_parquet(
        feats / "movies_audio_frames_features.parquet")
    words = _rows("film-a", "surprise", "surprise_bits",
                  [(None, 1.0), (None, float("inf")), (None, 3.0)],
                  modality="text", chunk_idx=[0, 0, 1], word_idx=[0, 1, 2])
    pd.DataFrame(words, columns=COLUMNS).to_parquet(
        feats / "movies_transcript_words_features.parquet")
    film = tmp_path / "movies" / "film-a"
    film.mkdir(parents=True)
    (film / "transcribe_transcript_words.csv").write_text(
        "stimulus_id,chunk_idx,word_idx,word,onset,offset\n"
        "film-a,0,0,hello,0.10,0.50\n"
        "film-a,0,1,there,,\n"
        "film-a,1,0,friend,1.20,1.60\n")
    with pytest.warns(UserWarning, match="non-finite"):
        p = M.film_payload("film-a", M.load_tables(feats), tmp_path / "movies")
    body = json.loads(re.search(r"= (\{.*\});", M.payload_js(p), re.S).group(1))
    loud = next(s for s in body["series"] if s["f"] == "loudness_db")
    assert loud["align"] == "times"
    assert loud["t"] == [0.25, 1.25] and loud["v"] == [-20.0, -18.0]
    assert [w[4] for w in body["media"]["words"]] == ["hello", "friend"]


@pytest.mark.parametrize("grain", ["time", "chunk", "word"])
def test_projection_points_with_non_finite_values_or_times_are_left_out(grain):
    inf = float("inf")
    rows = []
    for d in range(2):
        for i in range(5):
            v = inf if (i == 1 and d == 0) else float((i + 1) * (d + 2) % 7)
            rows.append({"time": i * 0.5, "chunk_idx": i, "word_idx": i,
                         "feature": f"m_{d:03d}", "value": v})
        if grain == "time":   # a point at an infinite time
            rows.append({"time": inf, "chunk_idx": 9, "word_idx": 9,
                         "feature": f"m_{d:03d}", "value": 1.0})
    sub = pd.DataFrame(rows)
    with pytest.warns(UserWarning, match="non-finite"):
        if grain == "time":
            e = M._project_times(sub, "visual", "m")
        elif grain == "chunk":
            e = M._project_chunks(sub, "text", "m",
                                  {"chunks": [[i, i + 1.0, i, "c"] for i in range(5)]})
        else:
            sub["chunk_idx"] = 0
            e = M._project_words(sub, "text", "m",
                                 {"words": [[i, i + 1.0, 0, i, "w"] for i in range(5)]})
    if grain == "word":
        assert e["xy"][1] is None and sum(p is not None for p in e["xy"]) == 4
    else:
        dropped_t = 0.5 if grain == "time" else 1.5   # point 1 (chunk midpoint)
        assert len(e["t"]) == 4 and dropped_t not in e["t"]
    json.dumps(e, allow_nan=False)


@pytest.mark.parametrize("source", ["words", "chunks", "speakers", "proj"])
def test_duration_covers_every_timed_payload_part(features_dir, films_dir, source):
    film = films_dir / "film-a"
    proj = None
    if source == "words":   # the last CSV row is not the latest word
        (film / "transcribe_transcript_words.csv").write_text(
            "stimulus_id,chunk_idx,word_idx,word,onset,offset\n"
            "film-a,0,0,hello,39.0,40.0\n"
            "film-a,1,0,there,1.20,1.60\n")
    elif source == "chunks":
        (film / "transcribe_transcript.csv").write_text(
            "stimulus_id,chunk_idx,onset,offset,transcribe_text\n"
            "film-a,0,0.10,40.0,hello there\n")
    elif source == "speakers":
        (film / "diarize_speakers.csv").write_text(
            "stimulus_id,turn_idx,speaker,onset,offset\n"
            "film-a,0,SPEAKER_00,0.0,40.0\n")
    else:
        proj = [{"m": "visual", "model": "x", "align": "times",
                 "t": [0.0, 20.0, 40.0], "xy": [[0, 0], [1, 1], [2, 0]]}]
    p = M.film_payload("film-a", M.load_tables(features_dir), films_dir,
                       projections=proj)
    assert p["duration"] == 40.0


def _word_lane_payload(values, align="word"):
    words = [[0.0, 1.0, 0, 0, "a"], [1.0, 2.0, 0, 1, "b"], [2.0, 3.0, 0, 2, "c"]]
    return _js_payload(duration=3.0, words=words, series=[
        {"m": "text", "model": "lane", "f": "lane", "align": align, "v": values}])


def test_all_negative_bars_stay_inside_their_lane(tmp_path):
    out = _run_page(tmp_path, """
        onFilm('film-a'); addSeries(state.payload.series[0]);
        __calls.length = 0; draw();
        const lane = laneBoxes[0];
        const bars = __calls.filter(c => c[0] === 'cv' && c[1] === 'roundRect' && c[6] === 1.5);
        return {y: lane.y, h: lane.h, bars: bars.map(c => [c[3], c[5]])};
    """, films={"film-a": _word_lane_payload([-3.0, -2.0, -1.0])})
    assert len(out["bars"]) == 3
    for top, hh in out["bars"]:
        assert out["y"] <= top and top + hh <= out["y"] + out["h"]


def test_sparse_line_is_drawn_through_a_zoomed_view_and_clipped(tmp_path):
    p = _js_payload(duration=10.0, series=[
        {"m": "visual", "model": "lane", "f": "lane", "align": "times",
         "t": [0.0, 10.0], "v": [1.0, 2.0]}])
    out = _run_page(tmp_path, """
        onFilm('film-a'); addSeries(state.payload.series[0]);
        state.view = [4, 6]; __calls.length = 0; draw();
        const cs = __calls.filter(c => c[0] === 'cv');
        const a = cs.findIndex(c => c[1] === 'clip');
        const b = cs.findIndex((c, i) => i > a && c[1] === 'restore');
        return {clipped: a >= 0 && b > a, W: cv._W, PAD_L, PAD_R,
                path: cs.slice(a + 1, b).filter(c => c[1] === 'moveTo' || c[1] === 'lineTo')
                        .map(c => [c[1], c[2]])};
    """, films={"film-a": p})
    assert out["clipped"]
    # the lane's own path: one segment from a point left of the view to
    # one right of it (both data points lie outside the view)
    path = out["path"]
    assert [op for op, _ in path] == ["moveTo", "lineTo"]
    assert path[0][1] < out["PAD_L"] and path[1][1] > out["W"] - out["PAD_R"]


def test_constant_lane_labels_its_real_value(tmp_path):
    p = _js_payload(duration=10.0, series=[
        {"m": "visual", "model": "lane", "f": "lane", "align": "grid",
         "t0": 0.0, "dt": 1.0, "v": [5.0] * 10}])
    out = _run_page(tmp_path, """
        onFilm('film-a'); addSeries(state.payload.series[0]);
        __calls.length = 0; draw();
        return __calls.filter(c => c[0] === 'cv' && c[1] === 'fillText').map(c => c[2]);
    """, films={"film-a": p})
    assert "6.00" not in out
    assert out.count("5.00") >= 2


def test_late_film_load_does_not_replace_a_newer_selection(tmp_path):
    out = _run_page(tmp_path, """
        const a = window.PSYTWILL_VIZ.films['film-a'];
        delete window.PSYTWILL_VIZ.films['film-a'];
        loadFilm('film-a');
        const el = document.head.children[document.head.children.length - 1];
        loadFilm('film-b');
        window.PSYTWILL_VIZ.films['film-a'] = a; el.onload();
        return state.film;
    """, films={"film-a": _js_payload("film-a"), "film-b": _js_payload("film-b")})
    assert out == "film-b"


def test_switching_to_a_film_without_media_clears_the_last_one(tmp_path):
    a = _js_payload("film-a", frames=[0.0, 1.0], frames_dir="film-a/frames",
                    audio="film-a/audio.m4a")
    out = _run_page(tmp_path, """
        onFilm('film-a'); const had = $('frameImg').src;
        onFilm('film-b');
        return {had, frame: $('frameImg').src, loads: audio._loads, src: audio.src};
    """, films={"film-a": a, "film-b": _js_payload("film-b")})
    assert out["had"].endswith("film-a/frames/frame_0.000.jpg")
    assert out["frame"] == "" and out["src"] == "" and out["loads"] >= 1


def test_slugs_are_url_encoded_in_requests(tmp_path):
    slug = "film #1?"
    p = _js_payload(slug, frames=[0.0], frames_dir=f"{slug}/frames",
                    audio=f"{slug}/audio.m4a")
    out = _run_page(tmp_path, """
        const p = window.PSYTWILL_VIZ.films['film #1?'];
        delete window.PSYTWILL_VIZ.films['film #1?'];
        loadFilm('film #1?');
        const el = document.head.children[document.head.children.length - 1];
        window.PSYTWILL_VIZ.films['film #1?'] = p; el.onload();
        return {script: el.src, audio: audio.src, frame: $('frameImg').src};
    """, films={slug: p}, media_root="../my films")
    assert out["script"] == "data/film%20%231%3F.js"
    assert out["audio"] == "../my%20films/film%20%231%3F/audio.m4a"
    assert out["frame"] == "../my%20films/film%20%231%3F/frames/frame_0.000.jpg"


def test_resize_redraws_the_trajectory_pane(tmp_path):
    p = _js_payload(proj=[{"m": "visual", "model": "clip", "align": "times",
                           "t": [0.0, 1.0, 2.0], "xy": [[0, 0], [1, 1], [2, 0]]}])
    out = _run_page(tmp_path, """
        onFilm('film-a'); const before = $('projCv').width;
        $('projCv').clientWidth = 300; __fireWin('resize');
        return [before, $('projCv').width];
    """, films={"film-a": p})
    assert out == [800, 300]


def test_drag_keeps_panning_when_the_pointer_leaves_the_canvas(tmp_path):
    out = _run_page(tmp_path, """
        onFilm('film-a'); state.view = [2, 6];
        cv._fire('mousedown', {offsetX: 400, clientX: 400});
        __fireWin('mousemove', {target: {}, offsetX: 3, clientX: 200});
        return state.view;
    """, films={"film-a": _js_payload(duration=10.0)})
    assert out[0] > 2 and abs((out[1] - out[0]) - 4) < 1e-9


# ---------------------------------------------------------------------------
# per-film row selection: one grouping pass equals a per-film mask
# ---------------------------------------------------------------------------

def _film_row_frames():
    """Frames whose ``stimulus_id`` is str / object-with-missing /
    categorical (unused category), laid out film-contiguous, interleaved,
    single-row and empty, on a non-default (duplicated) index."""
    ids = ["film-b", "film-a", "film-b", "film-c", "film-a", "film-a", "film-b"]
    base = pd.DataFrame({"stimulus_id": ids, "time": [0.5, 0.0, 1.0, 0.0, 0.5, 1.0, 1.5],
                         "value": [1.0, float("nan"), 3.0, 4.0, 5.0, 6.0, 7.0],
                         "chunk_idx": pd.array([1, None, 2, 3, 4, 5, 6], dtype="Int64")},
                        index=[7, 3, 3, 0, 9, 1, 2])
    contiguous = base.sort_values("stimulus_id", kind="stable")
    with_missing = base.astype({"stimulus_id": object})
    with_missing.iloc[2, 0] = None
    cat = base.astype({"stimulus_id": pd.CategoricalDtype(
        ["film-a", "film-b", "film-c", "film-z"])})
    return {"interleaved": base, "contiguous": contiguous, "missing": with_missing,
            "categorical": cat, "single": base.iloc[[3]], "empty": base.iloc[0:0]}


@pytest.mark.parametrize("name", list(_film_row_frames()))
def test_film_rows_select_exactly_the_per_film_mask(name):
    df = _film_row_frames()[name]
    rows = M._film_rows(df)
    present = set(df["stimulus_id"].dropna().unique())
    assert set(rows) == present
    for slug in ("film-a", "film-b", "film-c", "film-z"):
        ref = df[df["stimulus_id"] == slug]
        if ref.empty:
            assert slug not in rows
            continue
        pd.testing.assert_frame_equal(df.iloc[rows[slug]], ref)
    if name == "contiguous":
        assert all(isinstance(r, slice) for r in rows.values())
    if name == "interleaved":   # film-a sits at positions 1, 4, 5
        assert not isinstance(rows["film-a"], slice)


def _compute_projections_reference(features_dir, spec, slug_media):
    """The per-film-mask loop of compute_projections as it was before the
    one-pass grouping (kept verbatim apart from the helpers it calls)."""
    import pyarrow.parquet as pq

    out = {slug: [] for slug in slug_media}
    for modality, model in spec.items():
        stem = M.PROJECTION_STEMS[modality]
        path = features_dir / f"{stem}_features.parquet"
        if not path.exists():
            continue
        names = pq.read_table(path, columns=["feature"])["feature"].unique().to_pylist()
        dims = sorted(n for n in names if re.fullmatch(re.escape(model) + r"_\d{3,4}", n))
        if not dims:
            continue
        word_grain = stem == "movies_transcript_words"
        cols = ["stimulus_id", "time", "chunk_idx", "word_idx", "feature", "value"]
        df = pd.read_parquet(path, columns=cols, filters=[("feature", "in", dims),
                                                          ("model", "==", model)])
        if df.empty:
            continue
        if word_grain:
            keys = M._film_keys(path, slug_media, ["chunk_idx", "word_idx"])
        for slug, media in slug_media.items():
            sub = df[df["stimulus_id"] == slug]
            if sub.empty:
                continue
            if word_grain:
                entry = M._project_words(sub, modality, model, media, keys.get(slug))
            else:
                entry = M._project_times(sub, modality, model)
            if entry is not None:
                out[slug].append(entry)
    return out


def _interleave_films(features_dir):
    """Rewrite every table with rows ordered by feature, then time, so no
    film's rows are contiguous, and add rows of a film with no directory."""
    for path in features_dir.glob("movies_*_features.parquet"):
        df = pd.read_parquet(path)
        ghost = df[df["stimulus_id"] == "film-a"].assign(stimulus_id="film-ghost")
        df = pd.concat([df, ghost], ignore_index=True)
        df.sort_values(["feature", "time", "word_idx"], kind="stable").to_parquet(
            path, index=False)


@pytest.mark.parametrize("layout", ["as_written", "interleaved"])
def test_projections_match_the_per_film_mask_loop(features_dir, films_dir, layout):
    # a second visual embedding film, so film-b gets a trajectory too
    path = features_dir / "movies_frames_features.parquet"
    extra = [r for d in range(2) for r in _rows(
        "film-b", "clip", f"clip_{d + 1:03d}",
        [(i * 0.5, float((i * (d + 3)) % 5)) for i in range(6)])]
    extra += _rows("film-a", "clip", "clip_001", [(i * 0.5, float(i % 4)) for i in range(6)])
    pd.concat([pd.read_parquet(path), pd.DataFrame(extra, columns=COLUMNS)]).to_parquet(path)
    if layout == "interleaved":
        _interleave_films(features_dir)
    (films_dir / "film-c").mkdir()   # in slug_media, no rows in any table
    media = {s: M.film_media(films_dir / s) for s in ("film-a", "film-b", "film-c")}
    spec = {"visual": "clip", "text": "minilm"}
    new = M.compute_projections(features_dir, spec, media)
    ref = _compute_projections_reference(features_dir, spec, media)
    assert new == ref
    assert [e["m"] for e in new["film-a"]] == ["visual", "text"]
    assert [e["m"] for e in new["film-b"]] == ["visual"] and new["film-c"] == []


@pytest.mark.parametrize("layout", ["as_written", "interleaved"])
def test_per_film_tables_give_the_same_payload_as_the_full_tables(
        features_dir, films_dir, layout):
    from psytwill.viz.build import _film_tables

    if layout == "interleaved":
        _interleave_films(features_dir)
    tables = M.load_tables(features_dir)
    tables["movies_audio_beats"] = pd.DataFrame()   # a table with no scalar rows
    (films_dir / "film-c").mkdir()
    film = _film_tables(tables)
    assert set(film("film-c")) == set()
    assert set(film("film-b")) == {"movies_frames"}
    for slug in ("film-a", "film-b", "film-c"):
        media = M.film_media(films_dir / slug)
        full = M.film_payload(slug, tables, films_dir, media=media)
        split = M.film_payload(slug, film(slug), films_dir, media=media)
        assert M.payload_js(split) == M.payload_js(full)


def test_words_lane_reads_theme_tokens_once_and_colours_as_before(tmp_path):
    # 300 words, a cursor inside word 123: every visible word is filled with
    # the word token and the word under the cursor with the hot token, as a
    # linear scan of the words says, with getComputedStyle read a fixed
    # number of times per draw however many words there are
    words = [[i * 0.5, i * 0.5 + 0.4, i // 10, i % 10, f"w{i}"] for i in range(300)]
    out = _run_page(tmp_path, """
        let n = 0;
        window.getComputedStyle = () => { n++; return {getPropertyValue: k => k}; };
        onFilm('film-a');
        const fills = [];
        ctx.fill = () => fills.push(ctx.fillStyle);
        const runs = [];
        for (const [v0, v1, cur] of [[0, 150, 61.7], [10, 20, 61.7], [0, 150, 0.45], [0, 150, -1]]) {
          state.view = [v0, v1]; state.cursor = cur; fills.length = 0; n = 0;
          draw();
          const w = state.payload.media.words;
          let ref = -1;
          for (let i = 0; i < w.length; i++) if (cur >= w[i][0] && cur < w[i][1]) { ref = i; break; }
          const want = [];
          w.forEach((x, i) => { const a = xOf(x[0]), b = xOf(x[1]);
            if (!(b < PAD_L || a > cv._W - PAD_R)) want.push(i === ref ? '--word-hot' : '--word-fill'); });
          runs.push({got: fills.slice(0, want.length), want, n, hot: ref});
        }
        return runs;
    """, films={"film-a": _js_payload(duration=150.0, words=words)})
    for run in out:
        assert run["got"] == run["want"]
        assert run["n"] < 30
    assert [r["hot"] for r in out] == [123, 123, -1, -1]
    assert out[0]["want"].count("--word-hot") == 1


def test_a_chunk_family_before_a_time_family_keeps_the_stamp_reference(
        features_dir, films_three_chunks):
    # families are read in file-name order: family "aaa"'s chunk table comes
    # before family "zzz"'s frames table, whose stamp needs the battery
    pd.DataFrame(_family_rows("film-a", "aaa_l", 3, 3, chunk0=100, modality="text"),
                 columns=COLUMNS).to_parquet(
        features_dir / "movies_aaa_transcript_chunks_features.parquet")
    pd.DataFrame(_family_rows("film-a", "zzz_v", 3, 6), columns=COLUMNS).to_parquet(
        features_dir / "movies_zzz_frames_features.parquet")
    media = {"film-a": M.film_media(films_three_chunks / "film-a")}
    out = M.compute_family_projections(features_dir, media)["film-a"]
    assert sorted(e["family"] for e in out) == ["aaa", "zzz"]


# ---------------------------------------------------------------------------
# n_jobs: the per-(film, model) MDS calls in a process pool
# ---------------------------------------------------------------------------

@pytest.fixture
def jobs_dir(family_dir):
    """family_dir plus a family with real MDS work: two films, 40 points of
    6 random dimensions each, on the battery's frame stamp."""
    rng = np.random.default_rng(7)
    rows = []
    for slug in ("film-a", "film-b"):
        values = rng.standard_normal((40, 6)).cumsum(axis=0)
        for d in range(6):
            rows += _rows(slug, "big_v", f"big_v_{d:03d}",
                          [(i * 0.5, float(values[i, d])) for i in range(40)])
    pd.DataFrame(rows, columns=COLUMNS).to_parquet(
        family_dir / "movies_big_frames_features.parquet")
    return family_dir


def test_mds_pool_returns_the_serial_arrays_in_order():
    rng = np.random.default_rng(3)
    mats = [rng.standard_normal((n, 8)).cumsum(axis=0) for n in (60, 12, 90, 3, 45)]
    got: dict[int, list] = {1: [], 2: []}
    for n_jobs, out in got.items():
        with M._MDSRunner(n_jobs) as mds:
            for i, mat in enumerate(mats):
                mds.submit(mat, lambda xy, i=i, out=out: out.append((i, xy)))
    assert [i for i, _ in got[2]] == list(range(len(mats)))
    for (_, a), (_, b) in zip(got[1], got[2]):
        assert a.dtype == b.dtype and np.array_equal(a, b)


def test_mds_pool_workers_run_single_threaded(monkeypatch):
    # workers inherit the parent's environment at spawn; the initializer
    # must bring BLAS/OpenMP down to one thread whatever it says
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    import threadpoolctl
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(var, "3")
    with ProcessPoolExecutor(1, mp_context=get_context("spawn"),
                             initializer=M._single_thread_worker) as pool:
        info = pool.submit(threadpoolctl.threadpool_info).result()
        env = [pool.submit(os.getenv, v).result()
               for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")]
    assert info and all(lib["num_threads"] == 1 for lib in info)
    assert env == ["1", "1", "1"]


def test_n_jobs_gives_the_serial_trajectories_and_payload(
        jobs_dir, films_three_chunks, tmp_path):
    media = {slug: M.film_media(films_three_chunks / slug)
             for slug in ("film-a", "film-b")}
    spec = {"visual": "clip", "text": "minilm"}
    serial = M.compute_projections(jobs_dir, spec, media)
    assert serial == M.compute_projections(jobs_dir, spec, media, n_jobs=2)
    fam = M.compute_family_projections(jobs_dir, media)
    assert fam == M.compute_family_projections(jobs_dir, media, n_jobs=2)
    assert sorted(e["model"] for e in fam["film-b"]) == ["big_v"]
    assert len(fam["film-a"][0]["xy"]) == 40

    for n_jobs in (1, 2):
        build_movies_bundle(jobs_dir, films_three_chunks, out_dir=tmp_path / f"j{n_jobs}",
                            projections=spec, n_jobs=n_jobs)
    one, two = tmp_path / "j1" / "data", tmp_path / "j2" / "data"
    names = sorted(p.name for p in one.iterdir())
    assert names == ["film-a.js", "film-b.js"]
    assert names == sorted(p.name for p in two.iterdir())
    for name in names:
        assert (one / name).read_bytes() == (two / name).read_bytes()


@pytest.mark.parametrize("n_jobs", [0, -1, 1.5, True, "2"])
def test_n_jobs_below_one_or_not_a_count_is_refused(
        jobs_dir, films_three_chunks, tmp_path, n_jobs):
    media = {"film-a": M.film_media(films_three_chunks / "film-a")}
    with pytest.raises(InputError, match="n_jobs"):
        M.compute_projections(jobs_dir, {"visual": "clip"}, media, n_jobs=n_jobs)
    with pytest.raises(InputError, match="n_jobs"):
        M.compute_family_projections(jobs_dir, media, n_jobs=n_jobs)
    out = tmp_path / "bundle"
    with pytest.raises(InputError, match="n_jobs"):
        build_movies_bundle(jobs_dir, films_three_chunks, out_dir=out, n_jobs=n_jobs)
    assert not out.exists()  # refused before any work
