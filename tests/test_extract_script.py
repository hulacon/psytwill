"""Offline checks on scripts/fitcorpus/extract.py's aggregate step (no extractors run)."""

import argparse
import csv
import importlib.util
import sys
import types
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "fitcorpus_extract", Path(__file__).parents[1] / "scripts" / "fitcorpus" / "extract.py")
extract = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = extract  # dataclasses resolve annotations through it
_SPEC.loader.exec_module(extract)


def test_aggregate_refuses_a_group_one_of_whose_models_is_missing_units(tmp_path, monkeypatch, capsys):
    durable = tmp_path / "durable"
    units = [extract.Unit(id=f"u{i}", out_dir=durable / "c" / "features" / f"u{i}") for i in range(2)]
    src = extract.Source("c", "image", "viz2psy", "", ["clip", "gist"], "synthetic", lambda: units)
    done = {("u0", "clip"), ("u1", "clip"), ("u0", "gist")}  # gist never finished u1
    for u in units:
        u.out_dir.mkdir(parents=True)
        for m in src.models:
            if (u.id, m) in done:
                (u.out_dir / f"{m}.csv").write_text(f"stimulus_id,{m}_000,{m}_001\nx,1,2\n")
    monkeypatch.setattr(extract, "ROOTS", types.SimpleNamespace(durable=durable, scratch=None, nsd_hdf5=None),
                        raising=False)  # set in main()
    monkeypatch.setattr(extract, "build_sources", lambda: [src])
    monkeypatch.setattr(extract, "is_done", lambda stem, *_: (stem.parent.name, stem.stem) in done)
    monkeypatch.setattr(extract._dir_stems, "cache", {}, raising=False)
    args = argparse.Namespace(model=None, skip_model=None, unit=None, unit_index=None, corpus=None, source=None,
                              allow_partial=False, dry_run=True, redo=False, fail_fast=False)
    assert extract.cmd_aggregate(args) == 1
    assert "INCOMPLETE c/image/main" in capsys.readouterr().out


def _roots(tmp_path, table=None):
    args = argparse.Namespace(durable_root=str(tmp_path / "durable"), scratch_root=None, nsd_hdf5=None,
                              media_root=str(tmp_path / "media"),
                              framing_table=str(table) if table else None)
    return extract.Roots(args)


def _table(tmp_path, sha="f" * 64):
    t = tmp_path / "framing_table.csv"
    t.write_text("path\n")
    (tmp_path / "framing_table.csv.json").write_text(f'{{"sha256": "{sha}"}}')
    return t


def _video_cell(tmp_path):
    unit = extract.Unit(id="bourne01", out_dir=tmp_path / "durable" / "movie10" / "features" / "bourne01",
                        inputs=[str(tmp_path / "media" / "cneuromod" / "bourne01.mkv")])
    src = extract.Source("movie10", "frames", "viz2psy", "", ["clip"], "synthetic", lambda: [unit])
    return src, unit


def test_video_cells_pass_the_framing_table(tmp_path, monkeypatch):
    table = _table(tmp_path)
    monkeypatch.setattr(extract, "ROOTS", _roots(tmp_path, table), raising=False)
    src, unit = _video_cell(tmp_path)
    cmd = extract.command_for(src, unit, "clip")
    assert cmd[cmd.index("--framing-table") + 1] == str(table)
    # staged PNG frames (AVCaps) are stills: no table
    png = extract.Unit(id="u0", out_dir=unit.out_dir, inputs=["a.png", "b.png"])
    assert "--framing-table" not in extract.command_for(src, png, "clip")


def test_video_cell_without_table_refuses(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setattr(extract, "ROOTS", _roots(tmp_path), raising=False)
    src, unit = _video_cell(tmp_path)
    with pytest.raises(SystemExit, match="framing-table"):
        extract.command_for(src, unit, "clip")


_TABLE_COLS = "path,size_bytes,width,height,sar,crop_left,crop_right,crop_top,crop_bottom,box_source,error"


def _boxed_table(tmp_path, rows, sha="f" * 64, name="framing_table.csv"):
    """A framing table with real rows: {video path: (crop_left, crop_right, crop_top, crop_bottom)}."""
    t = tmp_path / name
    lines = [_TABLE_COLS] + [f"{Path(v).absolute()},1,720,480,0.888889,{l},{r},{tp},{bt},detector,"
                             for v, (l, r, tp, bt) in rows.items()]
    t.write_text("\n".join(lines) + "\n")
    (tmp_path / (name + ".json")).write_text(f'{{"sha256": "{sha}"}}')
    return t


def _framed(crop=(6, 4, 0, 0), sha="old" * 8, **over):
    rec = {"frame_source": "raw decode", "stage0_version": "1", "stored_wh": [720, 480], "pixel_aspect": 0.888889,
           "crop": dict(zip(("left", "right", "top", "bottom"), crop)), "framing_table_sha256": sha}
    rec.update(over)
    return rec


def test_video_cell_done_when_its_box_matches_the_current_table(tmp_path, monkeypatch):
    import json

    src, unit = _video_cell(tmp_path)
    # a new table version (another sha) holding the same box for this file
    table = _boxed_table(tmp_path, {unit.inputs[0]: (6, 4, 0, 0)}, sha="new" * 8)
    monkeypatch.setattr(extract, "ROOTS", _roots(tmp_path, table), raising=False)
    monkeypatch.setattr(extract, "check_sidecar", lambda sidecar, source: [])
    stem = extract.stem_for(src, unit, "clip")
    stem.parent.mkdir(parents=True)
    cases = [
        (_framed(), True),  # the table sha differs, the box does not: still done
        (_framed(crop=(6, 4, 1, 0)), False),  # the box moved
        (_framed(stage0_version="0"), False),
        (_framed(frame_source="decoded frames"), False),
        (_framed(pixel_aspect=1.0), False),
        (_framed(stored_wh=[640, 480]), False),
        ({"frame_source": "raw decode"}, False),  # framed before stage 0 was recorded
    ]
    for framing, want in cases:
        extract.sidecar_for(stem).write_text(json.dumps({"input": {"type": "video", "framing": framing}}))
        assert extract.is_done(stem, src, unit) is want, framing
    # a file absent from the current table is not done
    other = _boxed_table(tmp_path, {"/elsewhere.mkv": (6, 4, 0, 0)}, name="other.csv")
    monkeypatch.setattr(extract, "ROOTS", _roots(tmp_path, other), raising=False)
    extract.sidecar_for(stem).write_text(json.dumps({"input": {"type": "video", "framing": _framed()}}))
    assert extract.is_done(stem, src, unit) is False
    # non-video cells ignore framing
    assert extract.is_done(stem) is True


def test_cneuromod_media_comes_from_the_media_root(tmp_path, monkeypatch):
    monkeypatch.setattr(extract, "ROOTS", _roots(tmp_path), raising=False)
    d = tmp_path / "media" / "cneuromod" / "algonauts_2025.competitors" / "stimuli" / "movies" / "movie10" / "bourne"
    d.mkdir(parents=True)
    (d / "bourne01.mkv").write_bytes(b"x")
    got = extract._cneuromod_media("movie10")
    assert got == [d / "bourne01.mkv"]


def test_blender_films_are_units_from_the_media_root(tmp_path, monkeypatch):
    monkeypatch.setattr(extract, "ROOTS", _roots(tmp_path), raising=False)
    d = tmp_path / "media" / "blender"
    d.mkdir(parents=True)
    for name in ("sintel.mkv", "big-buck-bunny.mov", "MANIFEST.sha256", "notes.txt"):
        (d / name).write_bytes(b"x")
    units = extract._video_units("blender")
    assert [u.id for u in units] == ["big-buck-bunny", "sintel"]
    assert units[0].inputs == [str(d / "big-buck-bunny.mov")]
    assert units[0].extra == ["--stimulus-id", "ext-blender-big-buck-bunny"]
    assert units[0].out_dir == tmp_path / "durable" / "blender" / "features" / "big-buck-bunny"
    tr = extract._video_transcript_units("blender")[1]
    assert tr.inputs == [str(tmp_path / "durable" / "blender" / "inputs" / "sintel_transcript.csv")]


def test_blender_runs_like_the_other_video_corpora():
    srcs = {s.key: s for s in extract.build_sources()}
    for source in ("frames", "audio", "transcript", "vlmcap"):
        assert srcs[f"blender/{source}"].models == srcs[f"movie10/{source}"].models
    assert srcs["blender/transcript"].depends == "blender/audio/transcribe"


def test_ava_units_pair_video_and_audio_by_youtube_id(tmp_path, monkeypatch):
    monkeypatch.setattr(extract, "ROOTS", _roots(tmp_path), raising=False)
    inp = tmp_path / "durable" / "ava" / "inputs"
    (inp / "video").mkdir(parents=True)
    (inp / "audio").mkdir()
    for name in ("-Ab_C1.mkv", "xYz.mp4", "noaudio.webm"):  # case-sensitive ids, a leading '-'
        (inp / "video" / name).write_bytes(b"x")
    for name in ("-Ab_C1.flac", "xYz.flac", "novideo.flac"):
        (inp / "audio" / name).write_bytes(b"x")
    v, a = extract._ava_units("video"), extract._ava_units("audio")
    assert [u.id for u in v] == [u.id for u in a] == [extract.ava_native("-Ab_C1"), extract.ava_native("xYz")]
    assert v[0].inputs == [str(inp / "video" / "-Ab_C1.mkv")]
    assert a[0].inputs == [str(inp / "audio" / "-Ab_C1.flac")]
    assert v[0].extra == ["--stimulus-id", f"ext-ava-{extract.ava_native('-Ab_C1')}"]
    assert extract.ava_native("abc") != extract.ava_native("ABC")


def test_ava_sources_are_v_with_motion_and_the_full_a_battery():
    srcs = {s.key: s for s in extract.build_sources()}
    assert "motion" in srcs["ava/frames"].models
    assert extract.CAPTION_VLM not in srcs["ava/frames"].models
    assert srcs["ava/audio"].models == srcs["movie10/audio"].models
    assert not any(k.startswith("ava/") and k.split("/")[1] in ("transcript", "vlmcap") for k in srcs)


# ---- caption_vlm wiring (psytwill-space 0.2.0 caption member) ----------------

def _models_by_source():
    return {s.key: s.models for s in extract.build_sources()}


def test_text_kind_viz2psy_models_never_enter_V():
    assert "caption" not in extract.V_MODELS and "caption_vlm" not in extract.V_MODELS


def test_caption_vlm_runs_on_video_corpora_only():
    by = _models_by_source()
    with_vlm = sorted(k for k, models in by.items() if "caption_vlm" in models)
    assert with_vlm == ["blender/frames", "friends/frames", "movie10/frames"]
    assert "caption_vlm" not in by["nsd/image"] and "caption_vlm" not in by["avcaps/frames"]


def test_vlmcap_sources_score_the_caption_vlm_tables_as_text():
    srcs = {s.key: s for s in extract.build_sources()}
    for corpus in extract.VIDEO_CORPORA:
        s = srcs[f"{corpus}/vlmcap"]
        assert (s.package, s.prefix, s.depends) == ("word2psy", "vlmcap_", f"{corpus}/frames/caption_vlm")
        assert s.models == extract.L_MODELS


def test_caption_vlm_batch_size_is_the_reference_runs(tmp_path):
    src = extract.Source("c", "image", "viz2psy", "", ["clip", "caption_vlm"], "synthetic", lambda: [])
    unit = extract.Unit(id="u", out_dir=tmp_path, inputs=[str(tmp_path / "a.png")])

    def batch(model):
        cmd = extract.command_for(src, unit, model)
        return cmd[cmd.index("--batch-size") + 1]
    assert (batch("caption_vlm"), batch("clip")) == ("32", "64")


def test_caption_vlm_gpu_guard():
    problem = extract.caption_vlm_gpu_problem
    h100, a100 = "NVIDIA H100 80GB HBM3", "NVIDIA A100 80GB PCIe"
    assert problem({"clip"}, []) is None                       # no caption_vlm cell: no check
    assert problem({"caption_vlm"}, [h100], "H100") is None
    assert problem({"caption_vlm"}, [h100], "") is None        # override off
    msg = problem({"caption_vlm", "clip"}, [a100], "H100")
    assert "--skip-model caption_vlm" in msg and "A100" in msg
    assert "no GPU" in problem({"caption_vlm"}, [], "H100")
    assert problem({"caption_vlm"}, [h100, a100], "H100")      # every visible GPU must match


# ---- AVCaps through the video path (viz2psy video sets) ------------------------

def _avcaps_media(tmp_path, split, names):
    d = tmp_path / "media" / "avcaps" / f"{split}_videos" / f"{split}_videos"
    d.mkdir(parents=True, exist_ok=True)
    for n in names:
        (d / n).write_bytes(b"x")
    return d


def test_avcaps_video_units_are_whole_clips_per_split(tmp_path, monkeypatch):
    monkeypatch.setattr(extract, "ROOTS", _roots(tmp_path), raising=False)
    monkeypatch.setattr(extract, "AVCAPS_VIDEO_UNIT", 2)
    tr = _avcaps_media(tmp_path, "train", ["30.mp4", "10.mp4", "20.mp4", "notes.txt"])
    va = _avcaps_media(tmp_path, "val", ["40.mp4"])
    units = extract._avcaps_video_units()
    assert [u.id for u in units] == ["train-000", "train-001", "val-000"]
    assert units[0].inputs == [str(tr / "10.mp4"), str(tr / "20.mp4")]
    assert units[1].inputs == [str(tr / "30.mp4")] and units[2].inputs == [str(va / "40.mp4")]
    assert units[0].extra == ["--id-pattern", "ext-avcaps-{stem}"]
    assert units[0].out_dir == tmp_path / "durable" / "avcaps" / "features" / "video" / "train-000"


def test_avcaps_clip_with_a_bad_native_id_fails(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setattr(extract, "ROOTS", _roots(tmp_path), raising=False)
    _avcaps_media(tmp_path, "test", ["Bad_Name.mp4"])
    with pytest.raises(Exception, match="native id"):
        extract._avcaps_video_units()


def test_avcaps_video_source_is_framed_and_keeps_the_stills_source():
    srcs = {s.key: s for s in extract.build_sources()}
    assert srcs["avcaps/video"].models == srcs["avcaps/frames"].models
    assert "motion" not in srcs["avcaps/video"].models and "caption_vlm" not in srcs["avcaps/video"].models


def test_video_set_cell_command(tmp_path, monkeypatch):
    table = _table(tmp_path)
    monkeypatch.setattr(extract, "ROOTS", _roots(tmp_path, table), raising=False)
    tr = _avcaps_media(tmp_path, "train", ["10.mp4", "20.mp4"])
    src = {s.key: s for s in extract.build_sources()}["avcaps/video"]
    unit = extract._avcaps_video_units()[0]
    assert extract.is_video_cell(src, unit)
    cmd = extract.command_for(src, unit, "clip")
    assert cmd[cmd.index("clip") + 1: cmd.index("clip") + 3] == [str(tr / "10.mp4"), str(tr / "20.mp4")]
    assert cmd[cmd.index("--framing-table") + 1] == str(table)
    assert cmd[cmd.index("--frame-interval") + 1] == str(extract.GRID_HOP)
    assert cmd[cmd.index("--id-pattern") + 1] == "ext-avcaps-{stem}"


def test_video_set_done_only_for_exactly_its_clips_and_their_boxes(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(extract, "check_sidecar", lambda sidecar, source: [])
    tr = _avcaps_media(tmp_path, "train", ["10.mp4", "20.mp4"])
    table = _boxed_table(tmp_path, {tr / "10.mp4": (0, 0, 0, 0), tr / "20.mp4": (0, 0, 8, 8)})
    monkeypatch.setattr(extract, "ROOTS", _roots(tmp_path, table), raising=False)
    src = {s.key: s for s in extract.build_sources()}["avcaps/video"]
    unit = extract._avcaps_video_units()[0]
    stem = extract.stem_for(src, unit, "clip")
    stem.parent.mkdir(parents=True)
    a, b = str((tr / "10.mp4").resolve()), str((tr / "20.mp4").resolve())
    box = {a: (0, 0, 0, 0), b: (0, 0, 8, 8)}
    rule = {k: v for k, v in _framed().items() if k in ("frame_source", "stage0_version", "framing_table_sha256")}

    def video(path, crop=None):
        f = _framed(crop=crop or box[path])
        return {"path": path, **{k: f[k] for k in ("stored_wh", "pixel_aspect", "crop")}}

    for videos, want in [([video(a), video(b)], True), ([video(a)], False), ([video(b), video(a)], False),
                         ([video(a), video(b, crop=(0, 0, 0, 0))], False)]:
        extract.sidecar_for(stem).write_text(json.dumps({"input": {"type": "video_set", "framing": rule,
                                                                   "videos": videos}}))
        assert extract.is_done(stem, src, unit) is want


def _qc_corpus(tmp_path, monkeypatch, texts):
    durable = tmp_path / "durable"
    unit = extract.Unit(id="ep01", out_dir=durable / "friends" / "features" / "ep01",
                        inputs=[str(durable / "friends" / "inputs" / "ep01_transcript.csv")])
    Path(unit.inputs[0]).parent.mkdir(parents=True)
    rows = ["stimulus_id,text,onset,offset"] + [f"ext-friends-ep01,{t},{i}.0,{i}.5" for i, t in enumerate(texts)]
    Path(unit.inputs[0]).write_text("\n".join(rows) + "\n")
    monkeypatch.setattr(extract, "ROOTS", types.SimpleNamespace(durable=durable), raising=False)
    monkeypatch.setattr(extract, "_whisper_transcript_units", lambda: {"friends": [unit], "blender": []})
    return durable, unit


def test_qc_then_exclusions_union_the_base_rows_with_loop_rows(tmp_path, monkeypatch):
    import pandas as pd

    durable, _ = _qc_corpus(tmp_path, monkeypatch, ["Hi."] + ["Airplane."] * 6)
    assert extract.cmd_qc(argparse.Namespace(corpus=None, dry_run=False, allow_partial=False)) == 0
    flags = pd.read_parquet(durable / "friends" / "qc" / "transcript_flags.parquet")
    assert flags["loop_exclude"].sum() == 5 and (flags["unit"] == "ep01").all()

    base = tmp_path / "base.parquet"
    pd.DataFrame({"stimulus_id": ["ext-nsd-000001"], "chunk_idx": [0]}).to_parquet(base)
    out = durable / "space" / "exclusions" / "L_test_exclude_rows.parquet"
    args = argparse.Namespace(base_rows=str(base), base_reason="caption_draw", out=str(out), dry_run=False)
    assert extract.cmd_exclusions(args) == 0
    rows = pd.read_parquet(out)
    assert rows["reason"].value_counts().to_dict() == {"transcript_loop": 5, "caption_draw": 1}
    assert sorted(rows.loc[rows.reason == "transcript_loop", "chunk_idx"]) == [2, 3, 4, 5, 6]
    assert extract.cmd_exclusions(args) == 0  # same rows again: a no-op


def test_exclusions_refuse_flags_older_than_their_inputs(tmp_path, monkeypatch):
    import pandas as pd
    import pytest

    durable, unit = _qc_corpus(tmp_path, monkeypatch, ["Hi."] * 5)
    extract.cmd_qc(argparse.Namespace(corpus=None, dry_run=False, allow_partial=False))
    with open(unit.inputs[0], "a") as f:
        f.write("ext-friends-ep01,Bye.,9.0,9.5\n")  # transcript re-derived after the flags
    base = tmp_path / "base.parquet"
    pd.DataFrame({"stimulus_id": ["x"], "chunk_idx": [0]}).to_parquet(base)
    args = argparse.Namespace(base_rows=str(base), base_reason="r", out=str(tmp_path / "o.parquet"), dry_run=False)
    with pytest.raises(SystemExit, match="predate"):
        extract.cmd_exclusions(args)


def test_exclusions_refuse_to_overwrite_a_written_list(tmp_path, monkeypatch):
    import pandas as pd
    import pytest

    _qc_corpus(tmp_path, monkeypatch, ["Hi."] * 5)
    extract.cmd_qc(argparse.Namespace(corpus=None, dry_run=False, allow_partial=False))
    base = tmp_path / "base.parquet"
    pd.DataFrame({"stimulus_id": ["x"], "chunk_idx": [0]}).to_parquet(base)
    out = tmp_path / "o.parquet"
    extract.cmd_exclusions(argparse.Namespace(base_rows=str(base), base_reason="r", out=str(out), dry_run=False))
    pd.DataFrame({"stimulus_id": ["y"], "chunk_idx": [0]}).to_parquet(base)
    with pytest.raises(SystemExit, match="immutable"):
        extract.cmd_exclusions(argparse.Namespace(base_rows=str(base), base_reason="r", out=str(out), dry_run=False))


def test_roots_resolve_the_nsd_brick(tmp_path, monkeypatch):
    # Regression: 0.50.0 left this assignment after the return in framing_sha256, so
    # Roots never had nsd_hdf5 and every nsd/image unit listing raised AttributeError.
    monkeypatch.delenv("PSYTWILL_NSD_HDF5", raising=False)
    assert _roots(tmp_path).nsd_hdf5 is None
    monkeypatch.setenv("PSYTWILL_NSD_HDF5", str(tmp_path / "nsd.hdf5"))
    roots = _roots(tmp_path)
    assert roots.nsd_hdf5 == tmp_path / "nsd.hdf5"
    monkeypatch.setattr(extract, "ROOTS", roots, raising=False)
    units = extract._nsd_units()
    assert units and units[0].inputs == [str(tmp_path / "nsd.hdf5")]


# ---- per-item corpora: many short units, each model loaded once per batch ------------------

def _per_item_corpus(tmp_path, monkeypatch, n=3, corpus="fma"):
    durable = tmp_path / "durable"
    inputs = durable / corpus / "inputs"
    inputs.mkdir(parents=True)
    rows = ["unit,stimulus_id,path,sr,duration_sec,n_segments,audio_sec"]
    for i in range(n):
        wav = tmp_path / "scratch" / corpus / "items" / f"x-{i}.wav"
        wav.parent.mkdir(parents=True, exist_ok=True)
        wav.write_bytes(b"")
        rows.append(f"x-{i},ext-{corpus}-x-{i},{wav},44100,30.0,1,30.0")
    (inputs / "units.csv").write_text("\n".join(rows) + "\n")
    (inputs / "layout.json").write_text('{"layout": "per-item"}')
    monkeypatch.setattr(extract, "ROOTS", types.SimpleNamespace(durable=durable, scratch=tmp_path / "scratch", pass_=lambda: None,
                                                                nsd_hdf5=None, media=None, framing_table=None),
                        raising=False)
    monkeypatch.setattr(extract, "check_sidecar", lambda sidecar, source: [])
    monkeypatch.setattr(extract._per_item_layout, "cache", {}, raising=False)
    monkeypatch.setattr(extract, "gpu_names", lambda: [])  # no nvidia-smi through the fake run
    return durable


class _FakeAud2psy:
    """Stands in for `python -m aud2psy.cli MODEL --inputs-from M -o DIR`: writes each row's
    family (and a producer's table), records the call. ``fail`` = {(model, stimulus_id)}."""

    def __init__(self, fail=()):
        self.calls, self.fail = [], set(fail)

    def __call__(self, cmd, **kw):
        import csv as _csv

        model = cmd[3]
        manifest = Path(cmd[cmd.index("--inputs-from") + 1])
        out = Path(cmd[cmd.index("-o") + 1])
        rows = list(_csv.DictReader(open(manifest)))
        self.calls.append((model, rows))
        for r in rows:
            if (model, r["stimulus_id"]) in self.fail:
                continue
            stem = out / r["output"]
            stem.parent.mkdir(parents=True, exist_ok=True)
            base = stem.parent / stem.stem
            Path(f"{base}.meta.json").write_text("{}")
            Path(f"{base}_frames.csv").write_text(f"stimulus_id,time,{model}_x\n{r['stimulus_id']},0.25,1\n")
            if model == "diarize":
                Path(f"{base}_speakers.csv").write_text("speaker,onset,offset\n")
            if model == "transcribe":
                Path(f"{base}_transcript_words.csv").write_text("word,onset,offset\n")
        return types.SimpleNamespace(returncode=0)


def _run_args(**kw):
    base = dict(corpus="fma", source="audio", model=None, skip_model=None, unit=None, unit_index=None,
                unit_slice=None, dry_run=False, redo=False, fail_fast=False, batch_items=500)
    base.update(kw)
    return argparse.Namespace(**base)


def test_layout_is_read_from_the_staging_record(tmp_path, monkeypatch):
    _per_item_corpus(tmp_path, monkeypatch)
    assert extract._per_item_layout("fma") is True
    assert extract._per_item_layout("musopen") is False  # nothing staged: the packed default


def test_per_item_cells_run_one_call_per_model_with_producers_first(tmp_path, monkeypatch):
    durable = _per_item_corpus(tmp_path, monkeypatch)
    fake = _FakeAud2psy()
    monkeypatch.setattr(extract.subprocess, "run", fake)
    assert extract.cmd_run(_run_args()) == 0
    models = [m for m, _ in fake.calls]
    assert sorted(models) == sorted(extract._ordered_audio())  # each model once, for all 3 items
    assert models.index("diarize") < min(models.index(m) for m in ("conversation", "egemaps", "speech_emotion"))
    assert models.index("transcribe") < models.index("speech_rate")
    feats = durable / "fma" / "features"
    for model, rows in fake.calls:
        assert [r["stimulus_id"] for r in rows] == [f"ext-fma-x-{i}" for i in range(3)]
        assert [r["output"] for r in rows] == [f"x-{i}/{model}.csv" for i in range(3)]
        if extract._AUDIO_DEPS.get(model) == "diarize":
            assert [r["speakers"] for r in rows] == [str(feats / f"x-{i}" / "diarize_speakers.csv") for i in range(3)]
        else:
            assert "speakers" not in rows[0]
        if model == "speech_rate":
            assert [r["words"] for r in rows] == [str(feats / f"x-{i}" / "transcribe_transcript_words.csv")
                                                  for i in range(3)]
    # every cell is done, so a second run has nothing to do
    fake.calls.clear()
    assert extract.cmd_run(_run_args()) == 0 and fake.calls == []


def test_batches_are_capped(tmp_path, monkeypatch):
    _per_item_corpus(tmp_path, monkeypatch, n=5)
    fake = _FakeAud2psy()
    monkeypatch.setattr(extract.subprocess, "run", fake)
    assert extract.cmd_run(_run_args(model="loudness", batch_items=2)) == 0
    assert [len(rows) for _, rows in fake.calls] == [2, 2, 1]


def test_unit_slice_selects_items_for_an_array_task(tmp_path, monkeypatch):
    _per_item_corpus(tmp_path, monkeypatch, n=5)
    fake = _FakeAud2psy()
    monkeypatch.setattr(extract.subprocess, "run", fake)
    assert extract.cmd_run(_run_args(model="loudness", unit_slice="1:3")) == 0
    assert [r["stimulus_id"] for r in fake.calls[0][1]] == ["ext-fma-x-1", "ext-fma-x-2"]


def test_a_consumer_skips_the_item_whose_producer_failed(tmp_path, monkeypatch, capsys):
    _per_item_corpus(tmp_path, monkeypatch)
    fake = _FakeAud2psy(fail={("diarize", "ext-fma-x-1")})
    monkeypatch.setattr(extract.subprocess, "run", fake)
    assert extract.cmd_run(_run_args(model=None, skip_model=None)) == 1
    eg = next(rows for m, rows in fake.calls if m == "egemaps")
    assert [r["stimulus_id"] for r in eg] == ["ext-fma-x-0", "ext-fma-x-2"]
    out = capsys.readouterr().out
    assert "FAILED fma/audio/diarize[x-1]" in out and "fma/audio/egemaps[x-1] (missing input)" in out


def test_dry_run_writes_no_manifest(tmp_path, monkeypatch, capsys):
    durable = _per_item_corpus(tmp_path, monkeypatch)
    monkeypatch.setattr(extract.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    assert extract.cmd_run(_run_args(dry_run=True)) == 0
    assert not (durable / "fma" / "inputs" / "_batch").exists()
    assert "--inputs-from" in capsys.readouterr().out


def test_packed_corpora_keep_one_call_per_cell(tmp_path, monkeypatch):
    durable = _per_item_corpus(tmp_path, monkeypatch)
    (durable / "fma" / "inputs" / "layout.json").unlink()
    extract._per_item_layout.cache.clear()
    calls = []
    monkeypatch.setattr(extract.subprocess, "run", lambda cmd, **k: calls.append(cmd) or types.SimpleNamespace(returncode=1))
    extract.cmd_run(_run_args(model="loudness"))
    assert len(calls) == 3 and all("--inputs-from" not in c for c in calls)


# ---- the centre rule: an exclusion list for per-item corpora --------------------------------

def _per_item_table(tmp_path, monkeypatch, items, corpus="twp-unpresented", layout="per-item"):
    """``items`` = {unit: (segments rows [(onset, offset, group)], frame centres)}."""
    import json

    import pandas as pd

    from psytwill.windows import record_table_segments

    durable = tmp_path / "durable"
    inputs = durable / corpus / "inputs"
    inputs.mkdir(parents=True)
    if layout:
        (inputs / "layout.json").write_text(json.dumps({"layout": layout}))
    rows = []
    for unit, (segs, centres) in items.items():
        sid = f"ext-{corpus}-{unit}"
        pd.DataFrame([(sid, on, off, g) for on, off, g in segs],
                     columns=["stimulus_id", "onset", "offset", "group"]).to_csv(inputs / f"{unit}_segments.csv",
                                                                                 index=False)
        for t in centres:
            for model in ("clap", "loudness"):
                rows.append((sid, t, model, f"{model}_000", 1.0))
    df = pd.DataFrame(rows, columns=["stimulus_id", "time", "model", "feature", "value"])
    table = durable / corpus / "groups" / f"{corpus}_audio_frames_features.parquet"
    table.parent.mkdir(parents=True)
    df.to_parquet(table, index=False)
    table.with_suffix(".meta.json").write_text("{}")
    record_table_segments(table, inputs)
    monkeypatch.setattr(extract, "ROOTS", types.SimpleNamespace(durable=durable), raising=False)
    return durable, table


def _centre_args(out, corpus=("twp-unpresented",), table=None, dry_run=False):
    return argparse.Namespace(corpus=list(corpus) if corpus else None, table=table, out=str(out), dry_run=dry_run)


def test_centre_rule_lists_the_rows_outside_each_item_on_the_binned_key(tmp_path, monkeypatch):
    import json

    import pandas as pd

    durable, table = _per_item_table(tmp_path, monkeypatch, {
        "echo-abide": ([(0.0, 0.53, "abide")], [0.25, 0.75]),
        "echo-able": ([(0.0, 0.80, "able")], [0.25, 0.75])})
    out = durable / "space" / "exclusions" / "A_test_exclude_rows.parquet"
    assert extract.cmd_centre_rule(_centre_args(out)) == 0
    rows = pd.read_parquet(out)
    assert rows[["stimulus_id", "time"]].values.tolist() == [["ext-twp-unpresented-echo-abide", 0.5]]
    assert (rows["reason"] == "centre_outside_item").all()
    meta = json.loads(out.with_name(out.stem + ".meta.json").read_text())
    c = meta["corpora"]["twp-unpresented"]
    assert (c["n_units"], c["n_rows"], c["n_excluded"], c["layout"]) == (2, 4, 1, "per-item")
    assert c["table"] == str(table) and meta["hop"] == 0.5 and meta["key"] == ["stimulus_id", "time"]
    assert extract.cmd_centre_rule(_centre_args(out)) == 0  # same rows again: a no-op


def test_centre_rule_drops_the_silence_between_packed_items(tmp_path, monkeypatch):
    import pandas as pd

    _, table = _per_item_table(tmp_path, monkeypatch, {
        "u": ([(0.0, 1.2, "a"), (2.0, 3.0, "b")], [0.25, 0.75, 1.25, 1.75, 2.25, 2.75])},
        corpus="librispeech", layout=None)
    out = tmp_path / "o.parquet"
    assert extract.cmd_centre_rule(_centre_args(out, corpus=None, table=[str(table)])) == 0
    assert pd.read_parquet(out)["time"].tolist() == [1.0, 1.5]  # centres 1.25, 1.75: the staged gap


def test_centre_rule_needs_named_corpora(tmp_path, monkeypatch):
    import pytest

    _per_item_table(tmp_path, monkeypatch, {"u": ([(0.0, 0.5, "a")], [0.25])})
    with pytest.raises(SystemExit, match="name the corpora"):
        extract.cmd_centre_rule(_centre_args(tmp_path / "o.parquet", corpus=None))


def test_centre_rule_refuses_a_unit_holding_two_items(tmp_path, monkeypatch):
    import pytest

    _per_item_table(tmp_path, monkeypatch, {"u": ([(0.0, 0.5, "a"), (1.0, 1.5, "b")], [0.25, 1.25])})
    with pytest.raises(SystemExit, match="2 groups"):
        extract.cmd_centre_rule(_centre_args(tmp_path / "o.parquet"))


def test_centre_rule_refuses_a_table_without_recorded_segments(tmp_path, monkeypatch):
    import pytest

    _, table = _per_item_table(tmp_path, monkeypatch, {"u": ([(0.0, 0.5, "a")], [0.25])})
    table.with_suffix(".meta.json").write_text("{}")
    with pytest.raises(SystemExit, match="records no segments"):
        extract.cmd_centre_rule(_centre_args(tmp_path / "o.parquet"))


def test_centre_rule_refuses_to_overwrite_a_written_list(tmp_path, monkeypatch):
    import pytest

    _per_item_table(tmp_path, monkeypatch, {"u": ([(0.0, 0.53, "a")], [0.25, 0.75])})
    out = tmp_path / "o.parquet"
    extract.cmd_centre_rule(_centre_args(out))
    import pandas as pd

    pd.DataFrame({"stimulus_id": ["x"], "time": [0.0], "reason": ["r"]}).to_parquet(out)
    with pytest.raises(SystemExit, match="immutable"):
        extract.cmd_centre_rule(_centre_args(out))


# ---- attached models: never extracted on the fit corpora unless asked ----------------------

def _attached_args(**kw):
    base = dict(corpus=None, source=None, model=None, skip_model=None, unit=None, unit_index=None,
                unit_slice=None, with_attached=False)
    base.update(kw)
    return argparse.Namespace(**base)


def _one_source(monkeypatch, models):
    unit = extract.Unit(id="u0", out_dir=Path("/nonexistent/u0"))
    src = extract.Source("c", "image", "viz2psy", "", models, "synthetic", lambda: [unit])
    monkeypatch.setattr(extract, "build_sources", lambda: [src])
    return src


def test_attached_models_are_skipped_by_default(monkeypatch):
    from psytwill.battery import BATTERY

    attached = sorted(m for m, b in BATTERY.items() if b.attached)
    assert attached  # the battery has some
    _one_source(monkeypatch, ["clip", *attached])
    assert [m for _, _, m in extract._filtered(_attached_args())] == ["clip"]
    assert [m for _, _, m in extract._filtered(_attached_args(with_attached=True))] == ["clip", *attached]
    # naming an attached model is asking for it
    assert [m for _, _, m in extract._filtered(_attached_args(model=attached[0]))] == [attached[0]]


def test_plan_counts_no_attached_cells_by_default(monkeypatch, capsys, tmp_path):
    from psytwill.battery import BATTERY

    attached = sorted(m for m, b in BATTERY.items() if b.attached)
    _one_source(monkeypatch, ["clip", *attached])
    monkeypatch.setattr(extract, "ROOTS", types.SimpleNamespace(durable=tmp_path, pass_=lambda: None), raising=False)
    monkeypatch.setattr(extract, "is_done", lambda *a: False)
    assert extract.cmd_plan(_attached_args()) == 0
    row = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("c/image"))
    assert row.split()[3:5] == ["1", "1"]  # 1 model, 1 cell


# ---- verify and batch done-marking -----------------------------------------------------------

def _verify_root(tmp_path, monkeypatch):
    durable = tmp_path / "durable"
    monkeypatch.setattr(extract, "ROOTS", types.SimpleNamespace(durable=durable), raising=False)
    return durable


def test_verify_checks_sidecars_of_nested_unit_dirs(tmp_path, monkeypatch, capsys):
    durable = _verify_root(tmp_path, monkeypatch)
    meta = durable / "c" / "features" / "video" / "u0" / "clip.meta.json"  # a unit dir one level down
    meta.parent.mkdir(parents=True)
    meta.write_text('{"extractor": "viz2psy", "models": {"not_a_battery_model": {}}}')
    assert extract.cmd_verify(argparse.Namespace()) == 1
    assert "1 sidecars checked against battery pins, 1 with violations" in capsys.readouterr().out


def test_verify_reports_an_unreadable_sidecar(tmp_path, monkeypatch, capsys):
    durable = _verify_root(tmp_path, monkeypatch)
    meta = durable / "c" / "features" / "u0" / "clip.meta.json"
    meta.parent.mkdir(parents=True)
    meta.write_text("{")  # a torn write
    assert extract.cmd_verify(argparse.Namespace()) == 1
    out = capsys.readouterr().out
    assert "unreadable" in out and "1 with violations" in out


def test_a_crashed_batch_does_not_vouch_for_sidecars_left_by_an_earlier_run(tmp_path, monkeypatch, capsys):
    _per_item_corpus(tmp_path, monkeypatch)
    monkeypatch.setattr(extract.subprocess, "run", _FakeAud2psy())
    assert extract.cmd_run(_run_args(model="loudness")) == 0
    # --redo: the call dies before writing anything; the old sidecars are still on disk
    monkeypatch.setattr(extract.subprocess, "run", lambda cmd, **k: types.SimpleNamespace(returncode=1))
    assert extract.cmd_run(_run_args(model="loudness", redo=True)) == 1
    assert "0/3 done, rc=1" in capsys.readouterr().out


def test_a_clean_exit_that_rewrote_nothing_is_not_done_under_redo(tmp_path, monkeypatch):
    _per_item_corpus(tmp_path, monkeypatch)
    monkeypatch.setattr(extract.subprocess, "run", _FakeAud2psy())
    assert extract.cmd_run(_run_args(model="loudness")) == 0
    monkeypatch.setattr(extract.subprocess, "run", _FakeAud2psy(fail={("loudness", "ext-fma-x-1")}))
    assert extract.cmd_run(_run_args(model="loudness", redo=True)) == 1


def _packed_cells(tmp_path, monkeypatch):
    """The per-item fixture read as packed (one call per cell); returns its loudness sidecars."""
    durable = _per_item_corpus(tmp_path, monkeypatch)
    (durable / "fma" / "inputs" / "layout.json").unlink()
    extract._per_item_layout.cache.clear()
    return [extract.sidecar_for(extract.stem_for(s, u, m)) for s, u, m in extract._filtered(_run_args(model="loudness"))]


def test_a_torn_sidecar_from_a_single_cell_counts_one_failure(tmp_path, monkeypatch, capsys):
    metas = _packed_cells(tmp_path, monkeypatch)

    def torn(cmd, **kw):
        for meta in metas:
            meta.parent.mkdir(parents=True, exist_ok=True)
            meta.write_text("{")
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(extract.subprocess, "run", torn)
    assert extract.cmd_run(_run_args(model="loudness")) == 1
    assert "unreadable sidecar" in capsys.readouterr().out


def test_a_single_cell_that_exits_clean_without_rewriting_is_not_done_under_redo(tmp_path, monkeypatch, capsys):
    metas = _packed_cells(tmp_path, monkeypatch)
    for meta in metas:  # an earlier run's sidecars
        meta.parent.mkdir(parents=True, exist_ok=True)
        meta.write_text("{}")
    monkeypatch.setattr(extract.subprocess, "run", lambda cmd, **k: types.SimpleNamespace(returncode=0))
    assert extract.cmd_run(_run_args(model="loudness", redo=True)) == 1
    assert "Done: 0 extracted, 3 failed" in capsys.readouterr().out


def test_batch_manifests_are_named_by_their_first_and_last_unit(tmp_path, monkeypatch):
    durable = _per_item_corpus(tmp_path, monkeypatch, n=4)
    fake = _FakeAud2psy()
    monkeypatch.setattr(extract.subprocess, "run", fake)
    assert extract.cmd_run(_run_args(model="loudness", batch_items=3)) == 0
    names = sorted(p.name for p in (durable / "fma" / "inputs" / "_batch").iterdir())
    assert [n.rsplit("_", 1)[0] for n in names] == ["audio_loudness_x-0_x-2", "audio_loudness_x-3_x-3"]
    fake.calls.clear()
    assert extract.cmd_run(_run_args(model="loudness", batch_items=3, redo=True)) == 0
    assert sorted(p.name for p in (durable / "fma" / "inputs" / "_batch").iterdir()) == names  # same rows, same name


def test_batches_with_the_same_ends_but_other_rows_get_their_own_manifest(tmp_path, monkeypatch):
    durable = _per_item_corpus(tmp_path, monkeypatch, n=3)
    monkeypatch.setattr(extract.subprocess, "run", _FakeAud2psy())
    wav = tmp_path / "scratch" / "fma" / "items" / "x-1.wav"
    wav.rename(wav.with_suffix(".gone"))  # one task sees x-1's input missing: its batch is x-0, x-2
    extract.cmd_run(_run_args(model="loudness"))
    wav.with_suffix(".gone").rename(wav)
    extract.cmd_run(_run_args(model="loudness", redo=True))  # another sees x-0, x-1, x-2
    assert len(list((durable / "fma" / "inputs" / "_batch").iterdir())) == 2


# ---- transcript inputs built lazily by `run` -------------------------------------------------

def _transcript_cell(tmp_path, monkeypatch, corpus):
    durable = tmp_path / "durable"
    unit_dir = durable / corpus / "features" / "u0"
    unit_dir.mkdir(parents=True)
    (unit_dir / "transcribe_transcript.csv").write_text(
        "stimulus_id,transcribe_text,onset,offset\nx,asr words,0.0,1.0\n")
    dst = durable / corpus / "inputs" / "u0_transcript.csv"
    unit = extract.Unit(id="u0", out_dir=unit_dir, inputs=[str(dst)])
    src = extract.Source(corpus, "transcript", "word2psy", "transcript_", ["minilm"], "synthetic", lambda: [unit])
    monkeypatch.setattr(extract, "ROOTS", types.SimpleNamespace(durable=durable, pass_=lambda: None), raising=False)
    monkeypatch.setattr(extract, "build_sources", lambda: [src])
    monkeypatch.setattr(extract, "gpu_names", lambda: [])
    monkeypatch.setattr(extract.subprocess, "run", lambda cmd, **k: types.SimpleNamespace(returncode=1))
    return dst


def test_run_never_substitutes_asr_for_a_missing_curated_transcript(tmp_path, monkeypatch, capsys):
    dst = _transcript_cell(tmp_path, monkeypatch, "librispeech")
    assert extract.cmd_run(_run_args(corpus="librispeech", source="transcript")) == 1
    assert not dst.exists()
    assert "SKIP: input missing" in capsys.readouterr().out


def test_run_redo_rebuilds_a_whisper_transcript_input(tmp_path, monkeypatch):
    dst = _transcript_cell(tmp_path, monkeypatch, "narratives")
    dst.parent.mkdir(parents=True)
    dst.write_text("stimulus_id,text,onset,offset\nx,stale words,0.0,1.0\n")
    extract.cmd_run(_run_args(corpus="narratives", source="transcript", redo=True))
    assert "asr words" in dst.read_text()


# ---- carry --unkeyed link: resumable and safe across array tasks ---------------------------

def _unkeyed_roots(tmp_path):
    old, new = tmp_path / "old" / "c", tmp_path / "new" / "c"
    for name in ("a.csv", "b.csv"):
        p = old / "features" / "frames" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(name)
    (new / "features").mkdir(parents=True)
    return old, new


def test_unkeyed_link_finishes_a_partly_linked_directory(tmp_path):
    old, new = _unkeyed_roots(tmp_path)
    (new / "features" / "frames").mkdir()
    os_link = __import__("os").link
    os_link(old / "features" / "frames" / "a.csv", new / "features" / "frames" / "a.csv")  # interrupted here
    loose = extract._unkeyed(old, new, set())
    assert [s.name for s, _ in loose] == ["frames"]
    assert sum(extract._link_tree(s, d) for s, d in loose) == 1
    assert (new / "features" / "frames" / "b.csv").read_text() == "b.csv"
    assert extract._unkeyed(old, new, set()) == []


def test_unkeyed_link_tolerates_another_task_linking_first(tmp_path):
    old, new = _unkeyed_roots(tmp_path)
    loose = extract._unkeyed(old, new, set())
    for s, d in loose:  # a concurrent task got there between listing and linking
        extract._link_tree(s, d)
    assert sum(extract._link_tree(s, d) for s, d in loose) == 0


def test_unkeyed_link_warns_when_a_different_file_holds_the_name(tmp_path, capsys):
    old, new = _unkeyed_roots(tmp_path)
    dst = new / "features" / "frames" / "a.csv"
    dst.parent.mkdir()
    dst.write_text("written by the new root itself")
    assert extract._link_one(old / "features" / "frames" / "a.csv", dst) == 0
    assert dst.read_text() == "written by the new root itself"  # never overwritten
    assert "not the packed root's file" in capsys.readouterr().err


# ---- unit selection flags agree across verbs -------------------------------------------------

def test_aggregate_refuses_a_unit_slice(tmp_path, monkeypatch):
    _one_source(monkeypatch, ["clip"])
    monkeypatch.setattr(extract, "ROOTS", types.SimpleNamespace(durable=tmp_path), raising=False)
    args = _attached_args(unit_slice="0:1", allow_partial=True, dry_run=True, redo=False, fail_fast=False)
    with pytest.raises(SystemExit, match="per corpus/source"):
        extract.cmd_aggregate(args)


def test_a_negative_unit_index_is_refused_by_plan_and_run_alike(tmp_path, monkeypatch):
    _one_source(monkeypatch, ["clip"])
    monkeypatch.setattr(extract, "ROOTS", types.SimpleNamespace(durable=tmp_path, pass_=lambda: None), raising=False)
    monkeypatch.setattr(extract, "is_done", lambda *a: False)
    with pytest.raises(SystemExit, match="--unit-index"):
        extract._filtered(_attached_args(unit_index=-1))
    with pytest.raises(SystemExit, match="--unit-index"):
        extract.cmd_plan(_attached_args(unit_index=-1))
    assert extract._filtered(_attached_args(unit_index=5)) == []  # past the end: nothing, in both
    assert extract.cmd_plan(_attached_args(unit_index=5)) == 0


def test_carry_parses_its_unit_slice_like_the_other_verbs(tmp_path, monkeypatch):
    durable, old = tmp_path / "new", tmp_path / "old" / "c"
    (old / "features").mkdir(parents=True)
    inputs = durable / "c" / "inputs"
    inputs.mkdir(parents=True)
    (inputs / "layout.json").write_text(f'{{"restaged_from": "{old}"}}')
    (inputs / "recording_map.csv").write_text("new_unit,old_unit\n")
    monkeypatch.setattr(extract, "ROOTS", types.SimpleNamespace(durable=durable), raising=False)
    args = argparse.Namespace(corpus="c", unit_slice="3", force=False, dry_run=True, unkeyed="report")
    with pytest.raises(SystemExit, match="START:END"):
        extract.cmd_carry(args)


def test_an_interrupted_caption_shard_is_rewritten_by_the_next_inputs_run(tmp_path, monkeypatch):
    import pandas as pd

    durable = tmp_path / "durable"
    inputs = durable / "clotho" / "inputs"
    inputs.mkdir(parents=True)
    pd.DataFrame({"stimulus_id": ["ext-clotho-a", "ext-clotho-b"], "caption_type": ["audio"] * 2,
                  "caption": ["a dog barks", "rain falls"]}).to_csv(inputs / "captions.csv", index=False)
    monkeypatch.setattr(extract, "ROOTS", types.SimpleNamespace(durable=durable), raising=False)
    for name in ("_video_units", "_staged_units"):
        monkeypatch.setattr(extract, name, lambda corpus: [])
    monkeypatch.setattr(extract, "_ensure_ava_ids", lambda force=False: 0)
    real = pd.DataFrame.to_csv

    def dies(self, path, **kw):
        Path(path).write_text("stimulus_id,caption\n")  # header only, then the job is killed
        raise KeyboardInterrupt

    monkeypatch.setattr(pd.DataFrame, "to_csv", dies)
    with pytest.raises(KeyboardInterrupt):
        extract.cmd_inputs(argparse.Namespace(force=False))
    monkeypatch.setattr(pd.DataFrame, "to_csv", real)
    extract.cmd_inputs(argparse.Namespace(force=False))
    assert len(pd.read_csv(inputs / "captions" / "audio-000.csv")) == 2


def test_an_interrupted_ava_ids_table_is_rewritten_by_the_next_run(tmp_path, monkeypatch):
    durable = tmp_path / "durable"
    (durable / "ava" / "inputs").mkdir(parents=True)
    media = [(f"yid{i}", tmp_path / f"yid{i}.mp4", tmp_path / f"yid{i}.wav") for i in range(3)]
    monkeypatch.setattr(extract, "ROOTS", types.SimpleNamespace(durable=durable), raising=False)
    monkeypatch.setattr(extract, "_ava_media", lambda: media)
    monkeypatch.setattr(extract, "_video_start_s", lambda path: 0.0)
    real = csv.DictWriter.writerows

    def dies(self, rows):
        self.writerow(next(iter(rows)))  # one row lands, then the job is killed
        raise KeyboardInterrupt

    monkeypatch.setattr(csv.DictWriter, "writerows", dies)
    with pytest.raises(KeyboardInterrupt):
        extract._ensure_ava_ids()
    monkeypatch.setattr(csv.DictWriter, "writerows", real)
    assert extract._ensure_ava_ids() == 3
    with open(durable / "ava" / "inputs" / "ids.csv", newline="") as f:
        assert len(list(csv.DictReader(f))) == 3


# ---- _dir_stems scans only the corpus whose directory is asked for ------------------------------

def _dir_stems_reference(directory):
    """``_dir_stems`` as it was: one pass over every source of every corpus."""
    by_dir: dict = {}
    for s_ in extract.build_sources():
        for u in s_.units():
            by_dir.setdefault(u.out_dir, set()).update(extract.stem_for(s_, u, m).stem for m in s_.models)
    return {d: sorted(stems, key=len, reverse=True) for d, stems in by_dir.items()}


def _every_source_tree(tmp_path):
    """A durable + media tree in which every source of build_sources() has units."""
    import os

    durable, media = tmp_path / "durable", tmp_path / "media"
    staged = [*extract.STAGED_CURATED, *extract.STAGED_WHISPER, *extract.STAGED_MUSIC, *extract.STAGED_CLIPS]
    for c in staged:
        d = durable / c / "inputs"
        (d / "captions").mkdir(parents=True)
        (d / "units.csv").write_text("unit,stimulus_id,path\n" + "".join(
            f"u{k:03d},ext-{c}-u{k:03d},/nowhere/{c}/u{k:03d}.wav\n" for k in range(3)))
        for ctype in extract.CAPTION_TYPES.get(c, ()):
            (d / "captions" / f"{ctype}-000.csv").write_text("stimulus_id,caption\n")
    for c in extract.STAGED_STILLS:
        (durable / c / "inputs").mkdir(parents=True, exist_ok=True)
        (durable / c / "inputs" / "images.csv").write_text(f"unit,path\nu000,/nowhere/ext-{c}-a.png\n")
    for c in set(extract.CAPTION_TYPES) - set(staged):
        (durable / c / "inputs" / "captions").mkdir(parents=True, exist_ok=True)
        for ctype in extract.CAPTION_TYPES[c]:
            (durable / c / "inputs" / "captions" / f"{ctype}-000.csv").write_text("stimulus_id,caption\n")
    fr = durable / "avcaps" / "inputs" / "frames"
    fr.mkdir(parents=True)
    (durable / "avcaps" / "inputs" / "frames_units.csv").write_text("unit\n64x48-000\n")
    (fr / "64x48-000.csv").write_text("stimulus_id,clip_stimulus_id,time,path\nf,c,0.000,/nowhere/f.png\n")
    for split in extract.AVCAPS_SPLITS:
        d = media / "avcaps" / f"{split}_videos" / f"{split}_videos"
        d.mkdir(parents=True)
        (d / f"{split}0001.mp4").touch()
    annex = tmp_path / "annex"
    annex.mkdir()
    for corpus in ("movie10", "friends"):
        d = media / "cneuromod" / "algonauts_2025.competitors" / "stimuli" / "movies" / corpus / "s1"
        d.mkdir(parents=True)
        (annex / corpus).touch()
        os.symlink(annex / corpus, d / f"{corpus}_s01e01a.mkv")
    (media / "vidor").mkdir(parents=True)
    (media / "vidor" / "1001.mp4").touch()
    (media / "blender").mkdir(parents=True)
    (media / "blender" / "big-buck-bunny.mkv").touch()
    for kind, suffix in (("video", ".mkv"), ("audio", ".flac")):
        (durable / "ava" / "inputs" / kind).mkdir(parents=True)
        (durable / "ava" / "inputs" / kind / f"-AbC_dEf01{suffix}").touch()
    return types.SimpleNamespace(durable=durable, media=media, scratch=None, nsd_hdf5=tmp_path / "nsd.hdf5")


def test_every_unit_directory_sits_under_its_sources_corpus(tmp_path, monkeypatch):
    roots = _every_source_tree(tmp_path)
    monkeypatch.setattr(extract, "ROOTS", roots, raising=False)
    seen = set()
    for s_ in extract.build_sources():
        units = s_.units()
        assert units, f"{s_.key}: the fixture gives every source units"
        for u in units:
            assert u.out_dir.relative_to(roots.durable).parts[0] == s_.corpus, (s_.key, u.out_dir)
        seen.add(s_.corpus)
    assert seen == {s_.corpus for s_ in extract.build_sources()}


def test_dir_stems_per_corpus_matches_the_whole_tree_scan(tmp_path, monkeypatch):
    roots = _every_source_tree(tmp_path)
    monkeypatch.setattr(extract, "ROOTS", roots, raising=False)
    monkeypatch.setattr(extract._dir_stems, "cache", {}, raising=False)
    ref = _dir_stems_reference(None)
    assert len({d.relative_to(roots.durable).parts[0] for d in ref}) > 5
    for d, stems in ref.items():
        got = extract._dir_stems(d)
        assert sorted(got) == sorted(stems)
        assert [len(n) for n in got] == sorted((len(n) for n in got), reverse=True)  # longest first
    assert extract._dir_stems(roots.durable / "librispeech" / "features" / "nope") == []
    assert extract._dir_stems(tmp_path / "elsewhere" / "librispeech") == []
    assert extract._dir_stems(roots.durable) == []


def test_dir_stems_lists_only_the_asked_corpus(tmp_path, monkeypatch):
    roots = _every_source_tree(tmp_path)
    monkeypatch.setattr(extract, "ROOTS", roots, raising=False)
    monkeypatch.setattr(extract._dir_stems, "cache", {}, raising=False)
    listed = []
    real = extract.build_sources

    def counting():
        out = real()
        for s_ in out:
            s_.units_fn = (lambda f, k: lambda: listed.append(k) or f())(s_.units_fn, s_.key)
        return out
    monkeypatch.setattr(extract, "build_sources", counting)
    extract._dir_stems(roots.durable / "fma" / "features" / "u000")
    extract._dir_stems(roots.durable / "fma" / "features" / "u001")
    assert listed == ["fma/audio"]


def test_aggregate_lists_a_sources_units_once_for_all_its_tables(tmp_path, monkeypatch, capsys):
    durable = tmp_path / "durable"
    units = [extract.Unit(id=f"u{i}", out_dir=durable / "c" / "features" / f"u{i}") for i in range(2)]
    calls = []
    src = extract.Source("c", "audio", "aud2psy", "", ["clip", "gist"], "synthetic",
                         lambda: calls.append(1) or units)
    done = {("u0", "clip"), ("u1", "clip"), ("u0", "gist")}
    for u in units:
        u.out_dir.mkdir(parents=True)
        for m in src.models:
            if (u.id, m) in done:
                for t in ("", "_frames", "_events"):
                    (u.out_dir / f"{m}{t}.csv").write_text(f"stimulus_id,{m}_000\nx,1\n")
    monkeypatch.setattr(extract, "ROOTS", types.SimpleNamespace(durable=durable, scratch=None, nsd_hdf5=None),
                        raising=False)
    monkeypatch.setattr(extract, "build_sources", lambda: [src])
    monkeypatch.setattr(extract, "is_done", lambda stem, *_: (stem.parent.name, stem.stem) in done)
    monkeypatch.setattr(extract._dir_stems, "cache", {}, raising=False)
    args = argparse.Namespace(model=None, skip_model=None, unit=None, unit_index=None, corpus=None, source=None,
                              allow_partial=False, dry_run=True, redo=False, fail_fast=False)
    n_before = len(calls)
    assert extract.cmd_aggregate(args) == 1
    out = capsys.readouterr().out
    for table in ("main", "frames", "events"):
        assert f"INCOMPLETE c/audio/{table}: units done per model gist 1/2" in out
    assert len(calls) - n_before == 3  # _filtered, _dir_stems, and the check once (was once per table)


# ---- probe heads on a stored backbone (battery 0.6, rule 6.12) --------------------------------

_CKPT = {"vitl14": "ViT-L-14/openai", "context_affect": "ViT-L-14/openai+context_affect_v1",
         "aesthetics": "ViT-L-14/openai+sac+logos+ava1-l14-linearMSE", "clip": "ViT-B-32/laion2b_s34b_b79k"}


def test_every_viz2psy_v_source_stores_the_backbone_before_its_first_head():
    from psytwill.battery import BATTERY

    for s in extract.build_sources():
        heads = [m for m in s.models if m in BATTERY and BATTERY[m].backbone == "vitl14"]
        if s.package != "viz2psy":
            assert "vitl14" not in s.models and not heads
            continue
        assert heads, s.key
        assert s.models.count("vitl14") == 1
        assert s.models.index("vitl14") < min(s.models.index(h) for h in heads), s.key


def _head_unit(tmp_path):
    unit = extract.Unit(id="u0", out_dir=tmp_path / "durable" / "c" / "features" / "u0",
                        inputs=[str(tmp_path / "brick.hdf5")], extra=["--start", "0", "--end", "3"])
    src = extract.Source("c", "image", "viz2psy", "", ["clip", "vitl14", "aesthetics", "context_affect"],
                         "synthetic", lambda: [unit])
    return src, unit


def test_a_head_is_applied_to_its_units_backbone_table(tmp_path):
    src, unit = _head_unit(tmp_path)
    cmd = extract.command_for(src, unit, "context_affect")
    assert cmd[1:] == ["-m", "viz2psy.cli", "head", "context_affect", str(unit.out_dir / "vitl14.csv"),
                       "-o", str(unit.out_dir / "context_affect.csv"), "--quiet"]
    assert "head" not in extract.command_for(src, unit, "vitl14")  # the backbone is scored itself
    # a source that stores no backbone scores the head on images, as before
    bare = extract.Source("c", "image", "viz2psy", "", ["aesthetics"], "synthetic", lambda: [unit])
    assert "head" not in extract.command_for(bare, unit, "aesthetics")


def _write_cell(out_dir, model, rows="stimulus_id,x\na,1\n", backbone_sha=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{model}.csv").write_text(rows)
    meta = {"schema_version": "1.3", "extractor": "viz2psy", "input": {"type": "hdf5_brick"},
            "models": {model: {"checkpoint": _CKPT[model]}}}
    if backbone_sha is not None:
        meta["backbone"] = {"model": "vitl14", "sha256": backbone_sha}
    (out_dir / f"{model}.meta.json").write_text(__import__("json").dumps(meta))


def test_a_head_from_a_backbone_is_done_only_while_that_table_is_unchanged(tmp_path):
    import hashlib

    src, unit = _head_unit(tmp_path)
    _write_cell(unit.out_dir, "vitl14", rows="stimulus_id,vitl14_000\na,0.1\n")
    sha = hashlib.sha256((unit.out_dir / "vitl14.csv").read_bytes()).hexdigest()
    _write_cell(unit.out_dir, "context_affect", backbone_sha=sha)
    stem = extract.stem_for(src, unit, "context_affect")
    assert extract.is_done(stem, src, unit)
    # the backbone is rewritten (same value, re-serialised): the head no longer describes it
    (unit.out_dir / "vitl14.csv").write_text("stimulus_id,vitl14_000\na,0.10\n")
    assert not extract.is_done(stem, src, unit)
    assert extract.is_done(extract.stem_for(src, unit, "vitl14"), src, unit)  # the backbone itself stays done
    (unit.out_dir / "vitl14.csv").unlink()
    assert not extract.is_done(stem, src, unit)


def test_a_head_scored_on_images_is_carried(tmp_path):
    src, unit = _head_unit(tmp_path)
    _write_cell(unit.out_dir, "aesthetics")  # an 0.2.x cell: no backbone block, no vitl14 table
    assert extract.is_done(extract.stem_for(src, unit, "aesthetics"), src, unit)


class _FakeViz2psy:
    """Writes each call's output and a clean sidecar (heads record the backbone's sha)."""

    def __init__(self, fail=()):
        self.calls, self.fail = [], set(fail)

    def __call__(self, cmd, **kw):
        import hashlib

        out = Path(cmd[cmd.index("-o") + 1])
        is_head = cmd[3] == "head"
        model = cmd[4] if is_head else cmd[3]
        self.calls.append(("head" if is_head else "score", model))
        if model in self.fail:
            return types.SimpleNamespace(returncode=1)
        sha = hashlib.sha256(Path(cmd[5]).read_bytes()).hexdigest() if is_head else None
        _write_cell(out.parent, model, backbone_sha=sha)
        return types.SimpleNamespace(returncode=0)


def _head_run(tmp_path, monkeypatch, fake):
    src, unit = _head_unit(tmp_path)
    monkeypatch.setattr(extract, "build_sources", lambda: [src])
    monkeypatch.setattr(extract, "ROOTS", types.SimpleNamespace(durable=tmp_path / "durable", pass_=lambda: None),
                        raising=False)
    monkeypatch.setattr(extract, "gpu_names", lambda: [])
    (tmp_path / "brick.hdf5").write_text("")
    monkeypatch.setattr(extract.subprocess, "run", fake)
    return src, unit


def test_run_scores_the_backbone_then_applies_the_heads(tmp_path, monkeypatch):
    fake = _FakeViz2psy()
    src, unit = _head_run(tmp_path, monkeypatch, fake)
    args = _run_args(corpus="c", source="image", with_attached=True)
    assert extract.cmd_run(args) == 0
    assert fake.calls == [("score", "clip"), ("score", "vitl14"), ("head", "aesthetics"),
                          ("head", "context_affect")]
    assert all(extract.is_done(extract.stem_for(src, unit, m), src, unit) for m in src.models)


def test_a_head_is_skipped_while_its_backbone_is_not_done(tmp_path, monkeypatch, capsys):
    fake = _FakeViz2psy(fail={"vitl14"})
    _head_run(tmp_path, monkeypatch, fake)
    assert extract.cmd_run(_run_args(corpus="c", source="image")) == 1
    assert ("head", "aesthetics") not in fake.calls
    out = capsys.readouterr().out
    assert "aesthetics[u0] SKIP: its backbone vitl14 is not done" in out


def test_a_head_alone_is_a_cpu_job_over_a_stored_backbone(tmp_path, monkeypatch):
    fake = _FakeViz2psy()
    _head_run(tmp_path, monkeypatch, fake)
    assert extract.cmd_run(_run_args(corpus="c", source="image", model="vitl14")) == 0
    fake.calls.clear()
    assert extract.cmd_run(_run_args(corpus="c", source="image", model="context_affect")) == 0
    assert fake.calls == [("head", "context_affect")]


def test_backbones_are_not_aggregated(tmp_path, monkeypatch):
    src, unit = _head_unit(tmp_path)
    monkeypatch.setattr(extract, "build_sources", lambda: [src])
    monkeypatch.setattr(extract, "ROOTS", types.SimpleNamespace(durable=tmp_path / "durable"), raising=False)
    monkeypatch.setattr(extract, "is_done", lambda *a: True)
    monkeypatch.setattr(extract._dir_stems, "cache", {}, raising=False)
    for m in src.models:
        unit.out_dir.mkdir(parents=True, exist_ok=True)
        (unit.out_dir / f"{m}.csv").write_text(f"stimulus_id,{m}_0\na,1\n")
    _, _, units_of = extract.aggregate_groups(_attached_args(with_attached=True))
    assert set(units_of[("c", "image", "main")]) == {"clip", "aesthetics", "context_affect"}


def test_the_cli_takes_a_backbone_as_a_model(tmp_path, monkeypatch, capsys):
    src, _ = _head_unit(tmp_path)
    monkeypatch.setattr(extract, "build_sources", lambda: [src])
    monkeypatch.setattr(extract, "is_done", lambda *a: False)
    for flag in ("--model", "--skip-model"):
        monkeypatch.setattr(sys, "argv", ["extract.py", "--durable-root", str(tmp_path), "plan", flag, "vitl14"])
        assert extract.main() == 0
    assert "c/image" in capsys.readouterr().out


def test_a_faces_cell_below_the_battery_floor_is_todo(tmp_path):
    # battery 0.7: same YuNet checkpoint, but viz2psy < 0.21.0 ran another detector (rule 3c.1)
    import json

    unit = extract.Unit("u000", tmp_path / "u000", inputs=[str(tmp_path / "brick.hdf5")])
    src = extract.Source("c", "image", "viz2psy", "", ["faces"], "synthetic", lambda: [unit])
    stem = extract.stem_for(src, unit, "faces")
    unit.out_dir.mkdir(parents=True)
    (unit.out_dir / "faces.csv").write_text("stimulus_id,faces_count\na,1\n")
    meta = {"schema_version": "1.2", "extractor": "viz2psy", "input": {"type": "hdf5_brick"},
            "models": {"faces": {"checkpoint": "opencv_zoo/face_detection_yunet_2023mar"}}}
    for version, done in (("0.9.1", False), ("0.12.0", False), (None, False), ("0.21.0", True), ("0.24.0", True)):
        (unit.out_dir / "faces.meta.json").write_text(json.dumps({**meta, "extractor_version": version}))
        assert extract.is_done(stem, src, unit) is done, version


# ---- 0.3.0 read sets, registers and TVC ---------------------------------------------------------

def test_the_pass_cells_of_the_owed_corpora_have_sources():
    keys = {s.key: s for s in extract.build_sources()}
    for key, package in {"coco/image": "viz2psy", "coco/humancap": "word2psy", "peterson/image": "viz2psy",
                         "giordano/audio": "aud2psy", "envisounds/audio": "aud2psy",
                         "song-describer/audio": "aud2psy", "song-describer/audiocap": "word2psy",
                         "paraspeechcaps/audio": "aud2psy", "paraspeechcaps/audiocap": "word2psy",
                         "tvc/caption": "word2psy"}.items():
        assert keys[key].package == package
    assert keys["coco/image"].models == keys["nsd/image"].models == keys["peterson/image"].models
    assert keys["things/image"].package == "viz2psy" and keys["things/image"].models == keys["nsd/image"].models
    assert keys["coco/humancap"].prefix == keys["nsd/humancap"].prefix
    # names and prefixes of the caption sources extracted before are unchanged
    assert {k: keys[k].prefix for k in ("clotho/audiocap", "avcaps/audiocap", "avcaps/visualcap",
                                        "avcaps/audio_visualcap")} == {
        "clotho/audiocap": "audiocap_", "avcaps/audiocap": "audiocap_", "avcaps/visualcap": "viscap_",
        "avcaps/audio_visualcap": "avcap_"}


def test_stills_are_scored_per_unit_by_file(tmp_path, monkeypatch):
    d = tmp_path / "coco" / "inputs"
    d.mkdir(parents=True)
    (d / "images.csv").write_text("unit,stimulus_id,path\nu000,a,/x/a.png\nu000,b,/x/b.png\nu001,c,/x/c.png\n")
    monkeypatch.setattr(extract, "ROOTS", types.SimpleNamespace(durable=tmp_path), raising=False)
    src = next(s for s in extract.build_sources() if s.key == "coco/image")
    units = src.units()
    assert [(u.id, u.inputs) for u in units] == [("u000", ["/x/a.png", "/x/b.png"]), ("u001", ["/x/c.png"])]
    cmd = extract.command_for(src, units[0], "dinov2")
    assert cmd[3:6] == ["dinov2", "/x/a.png", "/x/b.png"] and "--framing-table" not in cmd


def test_vidor_is_scored_like_avcaps_video(tmp_path, monkeypatch):
    (tmp_path / "media" / "vidor").mkdir(parents=True)
    for k in range(101):
        (tmp_path / "media" / "vidor" / f"{1000 + k}.mp4").touch()
    monkeypatch.setattr(extract, "ROOTS", types.SimpleNamespace(durable=tmp_path, media=tmp_path / "media"),
                        raising=False)
    keys = {s.key: s for s in extract.build_sources()}
    units = keys["vidor/video"].units()
    assert [(u.id, len(u.inputs)) for u in units] == [("draw-000", 100), ("draw-001", 1)]
    assert units[0].extra == ["--id-pattern", "ext-vidor-{stem}"]
    assert keys["vidor/video"].models == keys["avcaps/video"].models
    assert extract.is_video_cell(keys["vidor/video"], units[0])


def test_caption_shards_hold_whole_stimuli():
    ids = ["a"] * 3 + ["b"] * 3 + ["c"] * 9 + ["d"]
    assert extract.caption_shards(ids, 6, whole=True) == [(0, 6), (6, 15), (15, 16)]
    assert extract.caption_shards(ids, 6, whole=False) == [(0, 6), (6, 12), (12, 16)]
    assert extract.caption_shards([], 6, whole=True) == []
    with pytest.raises(ValueError, match="not contiguous"):
        extract.caption_shards(["a", "b", "a"], 6, whole=True)


@pytest.mark.parametrize("corpus, ctype", [("semeval-2022", "article"), ("semeval-2026", "story")])
def test_passages_are_scored_whole_and_by_sentence(corpus, ctype, tmp_path, monkeypatch):
    d = tmp_path / corpus / "inputs" / "captions"
    d.mkdir(parents=True)
    (d / f"{ctype}-000.csv").write_text("stimulus_id,caption\n")
    monkeypatch.setattr(extract, "ROOTS", types.SimpleNamespace(durable=tmp_path), raising=False)
    keys = {s.key: s for s in extract.build_sources()}
    text, sent = keys[f"{corpus}/text"], keys[f"{corpus}/sentence"]
    assert "--by-sentence" not in extract.command_for(text, text.units()[0], "minilm")
    assert "--by-sentence" in extract.command_for(sent, sent.units()[0], "minilm")
    stems = [{extract.stem_for(s, s.units()[0], m) for m in s.models} for s in (text, sent)]
    assert not stems[0] & stems[1]  # both write into the shard's directory


# ---- unit splits: a root holding fit and non-fit units (fitcorpus.CorpusSpec.unit_splits) ------------

def _split_corpus(tmp_path, monkeypatch, splits_csv: str | None, *, declare=True):
    from psytwill.fitcorpus import CorpusSpec, Role

    durable = tmp_path / "durable"
    units = [extract.Unit(id=f"s{i:02d}", out_dir=durable / "c" / "features" / f"s{i:02d}") for i in range(3)]
    src = extract.Source("c", "frames", "viz2psy", "", ["clip"], "synthetic", lambda: units)
    for u in units:
        u.out_dir.mkdir(parents=True)
        (u.out_dir / "clip.csv").write_text("stimulus_id,clip_000,clip_001\nx,1,2\n")
    if splits_csv is not None:
        (durable / "c" / "inputs").mkdir(parents=True)
        (durable / "c" / "inputs" / extract.UNIT_SPLITS).write_text(splits_csv)
    spec = CorpusSpec("c", tier="b", serves="test",
                      roles=(Role("fit", "V", "fit-part"), Role("brain", "V", "dev-part")), unit_splits=declare)
    monkeypatch.setattr(extract, "CORPORA", {"c": spec})
    monkeypatch.setattr(extract, "ROOTS", types.SimpleNamespace(durable=durable, scratch=None, nsd_hdf5=None),
                        raising=False)
    monkeypatch.setattr(extract, "build_sources", lambda: [src])
    monkeypatch.setattr(extract, "is_done", lambda *_: True)
    monkeypatch.setattr(extract._dir_stems, "cache", {}, raising=False)
    monkeypatch.setattr(extract, "_UNIT_SPLITS_CACHE", {})
    return durable


def _agg_args(**kw):
    a = dict(model=None, skip_model=None, unit=None, unit_index=None, corpus=None, source=None,
             allow_partial=False, dry_run=True, redo=False, fail_fast=False)
    a.update(kw)
    return argparse.Namespace(**a)


def test_aggregate_keeps_non_fit_units_out_of_the_fit_groups(tmp_path, monkeypatch, capsys):
    durable = _split_corpus(tmp_path, monkeypatch, "unit,split\ns00,fit-part\ns01,dev-part\ns02,fit-part\n")
    groups, _, _ = extract.aggregate_groups(_agg_args())
    assert {k: [p.parent.name for p in v] for k, v in groups.items()} == {
        ("c", "frames", "main"): ["s00", "s02"], ("c", "frames", "main", "dev-part"): ["s01"]}
    assert extract.agg_output(("c", "frames", "main")) == durable / "c" / "groups" / "c_frames_features.parquet"
    assert (extract.agg_output(("c", "frames", "main", "dev-part"))
            == durable / "c" / "groups" / "dev-part" / "c_frames_features.parquet")
    # each split is complete against its own units, not the root's
    assert extract.cmd_aggregate(_agg_args()) == 0
    out = capsys.readouterr().out
    assert "c/frames/main " in out and "c/frames/main/dev-part" in out and "INCOMPLETE" not in out


@pytest.mark.parametrize("csv_text, declare, match", [
    (None, True, "needs .*unit_splits.csv"),
    ("unit,split\ns00,fit-part\ns01,dev-part\n", True, "s02 is not in"),
    ("unit,split\ns00,fit-part\ns01,elsewhere\ns02,fit-part\n", True, "not declared"),
    ("unit,split\ns00,fit-part\ns00,dev-part\ns02,fit-part\n", True, "listed once"),
    ("unit,role\ns00,fit-part\n", True, "header is unit,split"),
    ("unit,split\ns00,fit-part\n", False, "does not declare unit_splits"),
])
def test_aggregate_refuses_an_undeclared_or_incomplete_unit_split(tmp_path, monkeypatch, csv_text, declare, match):
    _split_corpus(tmp_path, monkeypatch, csv_text, declare=declare)
    with pytest.raises(SystemExit, match=match):
        extract.aggregate_groups(_agg_args())


def test_a_unit_splits_corpus_names_one_fit_split():
    from psytwill.fitcorpus import CORPORA, CorpusError, CorpusSpec, Role, _validate_registry, fit_split

    assert fit_split(CORPORA["friends"]) == {"fit-episodes"} and CORPORA["friends"].unit_splits
    for roles in ((Role("fit", "V"),), (Role("fit", "V", "a"), Role("fit", "A", "b")), ()):
        with pytest.raises(CorpusError, match="one fit split"):
            _validate_registry({"c": CorpusSpec("c", tier="b", serves="t", roles=roles, unit_splits=True)})
