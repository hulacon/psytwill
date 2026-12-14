"""Offline checks on scripts/fitcorpus/stage.py's captioned-corpus adapters."""

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from psytwill.staging import pack_groups



def _script(name: str):
    spec = importlib.util.spec_from_file_location(
        f"fitcorpus_{name}", Path(__file__).parents[1] / "scripts" / "fitcorpus" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stage, article_text = _script("stage"), _script("article_text")


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def clotho_root(tmp_path):
    root = tmp_path / "scratch" / "clotho"
    root.mkdir(parents=True)
    meta = {"development": ["Car Wash.wav", "car_wash.wav", "Door.wav"],
            "evaluation": ["Door.wav", "Rain.wav"]}  # Door ships in both splits
    for split, names in meta.items():
        _write_csv(root / f"clotho_metadata_{split}.csv",
                   [{"file_name": n, "sound_id": "1"} for n in names])
        _write_csv(root / f"clotho_captions_{split}.csv",
                   [{"file_name": n, **{f"caption_{k}": f"{n} caption {k}" for k in range(1, 6)}}
                    for n in names])
    return root


def _args(tmp_path, **kw):
    return argparse.Namespace(scratch_root=tmp_path / "scratch", durable_root=tmp_path / "durable",
                              dry_run=False, **kw)


class TestClothoIds:
    def test_slug_colliding_names_get_distinct_ids(self):
        a, b = stage.clotho_native("dev", "Car Wash.wav"), stage.clotho_native("dev", "car_wash.wav")
        assert stage.slug("Car Wash") == stage.slug("car_wash")
        assert a != b

    def test_split_is_part_of_the_id(self):
        assert stage.clotho_native("dev", "x.wav").startswith("dev-")
        assert stage.clotho_native("eval", "x.wav") != stage.clotho_native("dev", "x.wav")

    def test_ids_pass_the_namespace_rule(self):
        stage.ext_id("clotho", stage.clotho_native("eval", "Oscar de Ávila (1).wav"))


class TestClothoClips:
    def test_eval_copy_of_a_dev_clip_is_dropped(self, clotho_root):
        clips = list(stage._clotho_clips(clotho_root))
        evals = [fn for _, tag, _, fn, _ in clips if tag == "eval"]
        assert evals == ["Rain.wav"]
        assert len(clips) == 4


class TestClothoHeldOut:
    @pytest.fixture
    def with_validation(self, clotho_root):
        names = ["Wind.wav", "Car Wash.wav"]  # Car Wash also ships in development
        _write_csv(clotho_root / "clotho_metadata_validation.csv",
                   [{"file_name": n, "sound_id": "1"} for n in names])
        _write_csv(clotho_root / "clotho_captions_validation.csv",
                   [{"file_name": n, **{f"caption_{k}": f"{n} caption {k}" for k in range(1, 6)}}
                    for n in names])
        return clotho_root

    def test_validation_alone_with_dev_copies_dropped(self, tmp_path, with_validation):
        args = _args(tmp_path, split="validation")
        clips = list(stage._clotho_clips(with_validation, stage.clotho_splits(args)))
        assert [(tag, fn) for _, tag, _, fn, _ in clips] == [("val", "Wind.wav")]
        assert clips[0][2] == stage.clotho_native("val", "Wind.wav")
        rows = stage.caption_rows("clotho", args)
        assert len(rows) == 5 and {r["split"] for r in rows} == {"validation"}

    def test_default_is_the_fit_roots_pair(self, tmp_path, with_validation):
        assert stage.clotho_splits(_args(tmp_path)) == stage.CLOTHO_SPLITS
        assert len(stage.caption_rows("clotho", _args(tmp_path))) == 4 * 5

    def test_a_fit_split_is_not_a_split_option(self, tmp_path):
        with pytest.raises(SystemExit, match="held out"):
            stage.clotho_splits(_args(tmp_path, split="development"))

    def test_heldout_marker_rules(self, tmp_path):
        root = tmp_path / "durable"
        root.mkdir()
        with pytest.raises(SystemExit, match="held out"):
            stage.check_heldout_root("clotho", "validation", root)
        stage.check_heldout_root("clotho", None, root)
        (root / stage.HELDOUT_MARKER).write_text("")
        stage.check_heldout_root("clotho", "validation", root)
        with pytest.raises(SystemExit, match="held-out root"):
            stage.check_heldout_root("clotho", None, root)

    def test_registry_gate_split_is_stageable(self):
        from psytwill.fitcorpus import CORPORA
        held = {r.split for r in CORPORA["clotho"].roles if r.kind == "gate"}
        assert held <= set(stage.CLOTHO_HELDOUT_SPLITS)


class TestCaptions:
    def test_clotho_rows_follow_kept_clips(self, tmp_path, clotho_root):
        rows = stage.caption_rows("clotho", _args(tmp_path))
        assert len(rows) == 4 * 5
        assert {r["caption_type"] for r in rows} == {"audio"}
        assert not any(r["caption"].startswith("Door") and r["split"] == "evaluation" for r in rows)

    def test_avcaps_rows_keep_human_types_only(self, tmp_path):
        root = tmp_path / "scratch" / "avcaps"
        root.mkdir(parents=True)
        entry = {"audio_captions": ["a dog barks loudly outside", "two\nscenes pasted"],
                 "visual_captions": ["a dog on grass"], "audio_visual_captions": ["a dog barks on grass"],
                 "GPT_AV_captions": ["synthetic"]}
        for split in stage.AVCAPS_SPLITS:
            (root / f"{split}_captions.json").write_text(json.dumps({"123": entry} if split == "test" else {}))
        args = _args(tmp_path)
        rows = stage.caption_rows("avcaps", args)
        assert {r["caption_type"] for r in rows} == {"audio", "visual", "audio_visual"}
        assert all(r["stimulus_id"] == "ext-avcaps-123" for r in rows)
        stage.write_captions("avcaps", args)
        inputs = args.durable_root / "avcaps" / "inputs"
        kept = list(csv.DictReader(open(inputs / "captions.csv", encoding="utf-8")))
        dropped = list(csv.DictReader(open(inputs / "captions_dropped.csv", encoding="utf-8")))
        assert len(kept) == 3 and len(dropped) == 1
        assert dropped[0]["reason"] == "multi-line entry"

    @pytest.mark.parametrize("text,reason", [("A dog barks.", ""), ("  ", "empty"),
                                             ("one\n\nRevised: two", "multi-line entry")])
    def test_drop_reason(self, text, reason):
        assert stage.caption_drop_reason(text) == reason


def test_captioned_corpora_pack_with_the_wide_gap():
    seg = [stage.Segment(segment=f"c{k}", group=f"c{k}", duration=15.2) for k in range(2)]
    unit = pack_groups([(s.group, [s]) for s in seg], target=3600, hop=stage.HOP,
                             gap=stage.GAPS["clotho"])[0]
    assert unit.onsets[1] - unit.offsets[0] >= 10.0


def test_frame_ids_parse_back_to_their_clip():
    from psytwill.fitcorpus import parse_ext_id

    sid = stage.frame_id("avcaps", "10001787725", 12.5)
    assert sid == "ext-avcaps-10001787725-t0012500"
    corpus, native = parse_ext_id(sid)
    assert corpus == "avcaps" and native.rsplit("-t", 1) == ["10001787725", "0012500"]


def test_frame_units_never_mix_sizes():
    clips = [("a", "640x480", 300.0), ("b", "480x640", 30.0), ("c", "640x480", 300.0),
             ("d", "640x480", 10.0), ("e", "480x640", 20.0)]
    units = stage.plan_frame_units(clips, per_unit=1000)
    size = {n: s for n, s, _ in clips}
    for uid, natives in units:
        assert {size[n] for n in natives} == {uid.rsplit("-", 1)[0]}
    assert [u for u, _ in units] == ["480x640-000", "640x480-000", "640x480-001"]
    assert sorted(n for _, ns in units for n in ns) == list("abcde")


# ---- LibriSpeech held-out splits ---------------------------------------------

def _librispeech_split(tmp_path, split, speaker="1089", chapter="134686"):
    """A one-chapter LibriSpeech tree. The .flac files are empty placeholders:
    the adapter only lists them and asks media_duration (stubbed by the
    tests), so no audio library is needed."""
    chap = tmp_path / "scratch" / "librispeech" / split / "LibriSpeech" / split / speaker / chapter
    chap.mkdir(parents=True)
    lines = []
    for k in range(2):
        uid = f"{speaker}-{chapter}-{k:04d}"
        (chap / f"{uid}.flac").write_bytes(b"")
        lines.append(f"{uid} HELLO WORLD {k}")
    (chap / f"{speaker}-{chapter}.trans.txt").write_text("\n".join(lines) + "\n")


class TestLibrispeechSplits:
    @pytest.fixture(autouse=True)
    def _no_audio_io(self, monkeypatch):
        monkeypatch.setattr(stage, "media_duration", lambda path: 1.0)

    def test_held_out_split_reads_its_own_tree(self, tmp_path):
        _librispeech_split(tmp_path, "test-clean")
        sr, plans, _ = stage.adapt_librispeech(_args(tmp_path, split="test-clean"))
        assert sr == 16000 and [p for p, _ in plans] == ["spk1089-"]
        segs = plans[0][1][0][1]
        assert [s.text for s in segs] == ["hello world 0", "hello world 1"]

    def test_default_split_is_the_fit_split(self, tmp_path):
        _librispeech_split(tmp_path, "train-clean-100", speaker="19", chapter="198")
        _, plans, _ = stage.adapt_librispeech(_args(tmp_path))
        assert [p for p, _ in plans] == ["spk19-"]

    def test_held_out_split_refused_without_the_marker(self, tmp_path):
        (tmp_path / "durable").mkdir()
        with pytest.raises(SystemExit, match="held out"):
            stage.check_heldout_root("librispeech", "test-clean", tmp_path / "durable")

    def test_held_out_split_allowed_with_the_marker(self, tmp_path):
        root = tmp_path / "durable"
        root.mkdir()
        (root / stage.HELDOUT_MARKER).write_text("")
        stage.check_heldout_root("librispeech", "test-other", root)

    @pytest.mark.parametrize("split", ["dev-clean", "dev-other", "test-clean", "test-other"])
    def test_every_registered_held_out_split_is_stageable_and_held_out(self, tmp_path, split):
        from psytwill.fitcorpus import CORPORA
        held = {r.split for r in CORPORA["librispeech"].roles if r.kind != "fit"}
        assert split in held and split in stage.LIBRISPEECH_SPLITS
        (tmp_path / "durable").mkdir()
        with pytest.raises(SystemExit, match="held out"):
            stage.check_heldout_root("librispeech", split, tmp_path / "durable")

    def test_fit_split_refused_in_a_held_out_root(self, tmp_path):
        root = tmp_path / "durable"
        root.mkdir()
        (root / stage.HELDOUT_MARKER).write_text("")
        with pytest.raises(SystemExit, match="held-out root"):
            stage.check_heldout_root("librispeech", "train-clean-100", root)
        stage.check_heldout_root("gigaspeech", "train-clean-100", root)  # other corpora: no rule


# ---- per-item staging (E5 "re-extract per item", DECIDED 2026-11-13) -----------------------

ITEM_SR = 22050


def _tone(freqs, seconds, sr=ITEM_SR):
    t = np.arange(int(round(seconds * sr))) / sr
    return (0.2 * sum(np.sin(2 * np.pi * f * t) for f in freqs)).astype(np.float32)


def _item_adapter(items):
    """A fake corpus adapter: ``items`` = [(group, samples)], one file per group."""
    def adapter(args):
        groups = [(g, [stage.Segment(segment=g, group=g, duration=len(y) / ITEM_SR,
                                     extra={"genre": "test"})]) for g, y in items]
        ys = dict(items)
        return ITEM_SR, [("x-", groups)], lambda seg, sr: ys[seg.group]
    return adapter


def _stage_args(root, per_item, max_groups=None, **kw):
    return argparse.Namespace(scratch_root=root / "scratch", durable_root=root / "durable", dry_run=False,
                              force=False, target_minutes=25.0, per_item=per_item, max_groups=max_groups, **kw)


def _stage(monkeypatch, root, items, per_item):
    """Stage ``items`` as fma: per item (True), per recording (False), or ``"packed"`` (the 0.2.x
    layout, which stage.py no longer stages: built here from the library, as a control)."""
    pytest.importorskip("soundfile")  # stage.write_unit writes wavs; CI installs psytwill's deps only
    monkeypatch.setitem(stage.ADAPTERS, "fma", _item_adapter(items))
    if per_item == "packed":
        args = _stage_args(root, False)
        sr, plans, decode = stage.ADAPTERS["fma"](args)
        units = [u for prefix, groups in plans
                 for u in pack_groups(groups, target=3600, hop=stage.HOP, gap=stage.GAP, unit_prefix=prefix)]
        rows = [stage.write_unit("fma", u, sr, decode, args) for u in units]
    else:
        args = _stage_args(root, per_item)
        rows = stage.stage_recordings("fma", args)
    stage.write_manifest("fma", rows, args)
    return rows


def _read_wav(path):
    import soundfile as sf

    y, sr = sf.read(str(path), dtype="float32")
    assert sr == ITEM_SR
    return y


A_ITEM, B_ITEM, C_ITEM = _tone([261.6, 329.6, 392.0], 2.2), _tone([1000.0], 4.0), _tone([466.2, 587.3], 4.0)


class TestPerItemStaging:
    def test_one_wav_per_item_holding_only_that_item(self, tmp_path, monkeypatch):
        rows = _stage(monkeypatch, tmp_path, [("a", A_ITEM), ("b", B_ITEM)], per_item=True)
        assert [r["unit"] for r in rows] == ["x-a", "x-b"]
        assert all(r["n_segments"] == 1 for r in rows)
        for r, y in zip(rows, (A_ITEM, B_ITEM)):
            assert Path(r["path"]).parent.name == "items"  # never beside packed units/
            wav = _read_wav(r["path"])
            assert len(wav) - len(y) < stage.HOP * ITEM_SR  # grid rounding only
            np.testing.assert_allclose(wav[:len(y)], y, atol=1 / 32768)
            assert not wav[len(y):].any()
        inputs = tmp_path / "durable" / "fma" / "inputs"
        segs = list(csv.DictReader(open(inputs / "x-a_segments.csv")))
        assert len(segs) == 1 and float(segs[0]["onset"]) == 0.0 and segs[0]["group"] == "a"
        assert segs[0]["genre"] == "test"  # per-corpus columns ride along as before
        assert json.loads((inputs / stage.LAYOUT_FILE).read_text())["layout"] == "per-item"

    def test_per_item_is_for_the_decided_corpora_only(self, tmp_path):
        assert stage.PER_ITEM_CORPORA == ("twp-unpresented", "fma", "musopen")
        with pytest.raises(SystemExit, match="per-item"):
            stage.check_layout("librispeech", _stage_args(tmp_path, per_item=True))

    @pytest.mark.parametrize("first,second", [(False, True), (True, False)])
    def test_a_root_is_never_staged_in_both_layouts(self, tmp_path, monkeypatch, first, second):
        _stage(monkeypatch, tmp_path, [("a", A_ITEM), ("b", B_ITEM)], per_item=first)
        with pytest.raises(SystemExit, match="layout"):
            _stage(monkeypatch, tmp_path, [("a", A_ITEM), ("b", B_ITEM)], per_item=second)

    def test_max_groups_stages_a_pilot_subset_and_says_so(self, tmp_path, monkeypatch):
        pytest.importorskip("soundfile")
        monkeypatch.setitem(stage.ADAPTERS, "fma", _item_adapter([("a", A_ITEM), ("b", B_ITEM), ("c", C_ITEM)]))
        args = _stage_args(tmp_path, per_item=True, max_groups=2)
        assert [r["unit"] for r in stage.stage_recordings("fma", args)] == ["x-a", "x-b"]
        rec = json.loads((tmp_path / "durable" / "fma" / "inputs" / stage.LAYOUT_FILE).read_text())
        assert rec["max_groups"] == 2  # a pilot root is never mistaken for a full one

    def test_restaging_the_same_layout_is_idempotent(self, tmp_path, monkeypatch):
        _stage(monkeypatch, tmp_path, [("a", A_ITEM)], per_item=True)
        _stage(monkeypatch, tmp_path, [("a", A_ITEM)], per_item=True)


def _centred_window_mean(y, sr, center, w):
    """A windowed member as the producers compute it: a centred window clamped to the clip."""
    dur = len(y) / sr
    lo = 0.0 if dur <= w else min(max(center - w / 2, 0.0), dur - w)
    hi = min(lo + w, dur)
    return float(np.abs(y[int(lo * sr):int(hi * sr)]).mean())


class TestWindowNearAnItemBoundary:
    """A windowed member near an item's end reads only its own item once it is staged
    per item; packed, the same window reads the neighbour (the control)."""

    def _last_row(self, rows, unit_id):
        wav = _read_wav(next(r["path"] for r in rows if r["unit"] == unit_id))
        # the last grid row inside item a (2.2 s long): bin [1.5, 2.0), centre 1.75
        return wav, 1.75

    def test_synthetic_window(self, tmp_path, monkeypatch):
        got = {}
        for neighbour, y in (("b", B_ITEM), ("c", C_ITEM)):
            for per_item in (True, "packed"):
                rows = _stage(monkeypatch, tmp_path / f"{neighbour}-{per_item}", [("a", A_ITEM), (neighbour, y)],
                              per_item=per_item)
                wav, c = self._last_row(rows, "x-a" if per_item is True else "x-000")
                got[neighbour, per_item] = _centred_window_mean(wav, ITEM_SR, c, 3.0)
        assert got["b", True] == got["c", True]  # per item: the neighbour is never read
        assert got["b", "packed"] != got["c", "packed"]  # packed: it is

    def test_real_windowed_member(self, tmp_path, monkeypatch):
        """aud2psy's tonal (a 3 s centred chroma window) on the same layouts."""
        pipeline = pytest.importorskip("aud2psy.pipeline")
        got = {}
        for neighbour, y in (("b", B_ITEM), ("c", C_ITEM)):
            for per_item in (True, "packed"):
                rows = _stage(monkeypatch, tmp_path / f"{neighbour}-{per_item}", [("a", A_ITEM), (neighbour, y)],
                              per_item=per_item)
                path = next(r["path"] for r in rows if r["unit"] == ("x-a" if per_item is True else "x-000"))
                frames = pipeline.score_audio(path, ["tonal"], hop=stage.HOP, show_progress=False).frames_df
                got[neighbour, per_item] = frames[frames["time"] < 2.2].filter(like="tonal_").to_numpy(float)
        np.testing.assert_array_equal(got["b", True], got["c", True])
        assert not np.allclose(got["b", "packed"], got["c", "packed"], equal_nan=True)
        assert not np.allclose(got["b", True], got["b", "packed"], equal_nan=True)


# ---- per recording (rule C, psytwill-space 0.3.0) and re-staging a packed root ----------------


class TestPerRecordingStaging:
    def test_the_default_layout_is_one_unit_per_recording(self, tmp_path, monkeypatch):
        rows = _stage(monkeypatch, tmp_path, [("a", A_ITEM), ("b", B_ITEM)], per_item=False)
        assert [r["unit"] for r in rows] == ["x-a", "x-b"]
        assert all(Path(r["path"]).parent.name == "recordings" for r in rows)
        rec = json.loads((tmp_path / "durable" / "fma" / "inputs" / stage.LAYOUT_FILE).read_text())
        assert rec["layout"] == "per-recording" and "rule C" in rec["decided"]

    def test_clip_corpora_use_the_clip_id(self):
        assert stage.recording_id("clotho", "dev-", "dev-6e1c53a4f5") == "dev-6e1c53a4f5"
        assert stage.recording_id("avcaps", "train-", "10023318885") == "10023318885"
        assert stage.recording_id("librispeech", "spk103-", "1240") == "spk103-1240"
        assert stage.recording_id("gigaspeech", "pod-", "POD0000000004") == "pod-pod0000000004"

    def test_packed_prefix(self):
        assert stage.packed_prefix("spk103-000") == "spk103-"
        with pytest.raises(SystemExit):
            stage.packed_prefix("x-a")


def _packed_root(tmp_path, monkeypatch, items, name="old"):
    """A packed fma root: every item in one unit x-000, plus a lone item in x-001."""
    pytest.importorskip("soundfile")
    root = tmp_path / name
    monkeypatch.setitem(stage.ADAPTERS, "fma", _item_adapter(items))
    args = _stage_args(root, False)
    sr, plans, decode = stage.ADAPTERS["fma"](args)
    groups = plans[0][1]
    units = pack_groups(groups[:-1], target=3600, hop=stage.HOP, gap=stage.GAP, unit_prefix="x-")
    units += [stage.layout_unit("x-001", groups[-1][1], hop=stage.HOP, gap=stage.GAP)]
    rows = [stage.write_unit("fma", u, sr, decode, args) for u in units]
    stage.write_manifest("fma", rows, args)
    tr = root / "durable" / "fma" / "inputs" / "x-000_transcript.csv"  # a transcript for the shift check
    seg = list(csv.DictReader(open(root / "durable" / "fma" / "inputs" / "x-000_segments.csv")))
    tr.write_text("stimulus_id,text,onset,offset\n" + "".join(
        f"ext-fma-x-000,word {r['group']},{r['onset']},{r['offset']}\n" for r in seg))
    return root


def _restage_args(tmp_path, old, new="new", **kw):
    return argparse.Namespace(scratch_root=tmp_path / new / "scratch", durable_root=tmp_path / new / "durable",
                              restage_from=old / "durable", dry_run=False, force=False, per_item=False, **kw)


class TestRestage:
    ITEMS = [("a", A_ITEM), ("b", B_ITEM), ("c", C_ITEM)]

    def test_split_units_are_exact_slices_and_lone_units_stay(self, tmp_path, monkeypatch):
        old = _packed_root(tmp_path, monkeypatch, self.ITEMS)
        args = _restage_args(tmp_path, old)
        rows = stage.restage("fma", args)
        stage.write_manifest("fma", rows, args)
        assert [r["unit"] for r in rows] == ["x-a", "x-b", "x-001"]
        new_in = tmp_path / "new" / "durable" / "fma" / "inputs"
        m = list(csv.DictReader(open(new_in / stage.RECORDING_MAP)))
        assert [(r["new_unit"], r["old_unit"], r["unchanged"]) for r in m] == [
            ("x-a", "x-000", "false"), ("x-b", "x-000", "false"), ("x-001", "x-001", "true")]
        old_wav = _read_wav(next(r["path"] for r in csv.DictReader(open(old / "durable" / "fma" / "inputs" /
                                                                         "units.csv")) if r["unit"] == "x-000"))
        for r in m[:2]:
            new = _read_wav(next(x["path"] for x in rows if x["unit"] == r["new_unit"]))
            a = int(round(float(r["shift_sec"]) * ITEM_SR))
            np.testing.assert_array_equal(new, old_wav[a:a + len(new)])  # sample-exact
        assert float(m[1]["shift_sec"]) > 0
        seg_b = list(csv.DictReader(open(new_in / "x-b_segments.csv")))
        assert seg_b[0]["stimulus_id"] == "ext-fma-x-b" and float(seg_b[0]["onset"]) == 0.0
        assert seg_b[0]["genre"] == "test"
        tr_b = list(csv.DictReader(open(new_in / "x-b_transcript.csv")))
        assert tr_b == [{"stimulus_id": "ext-fma-x-b", "text": "word b", "onset": "0.000",
                         "offset": seg_b[0]["offset"]}]
        lone = next(r for r in rows if r["unit"] == "x-001")
        assert "/old/" in lone["path"]  # the packed wav, read in place
        rec = json.loads((new_in / stage.LAYOUT_FILE).read_text())
        assert rec["layout"] == "per-recording" and rec["recording_map"] == stage.RECORDING_MAP

    def test_a_split_unit_matches_a_fresh_per_recording_staging(self, tmp_path, monkeypatch):
        old = _packed_root(tmp_path, monkeypatch, self.ITEMS)
        rows = stage.restage("fma", _restage_args(tmp_path, old))
        fresh = _stage(monkeypatch, tmp_path / "fresh", self.ITEMS[:2], per_item=False)
        for unit in ("x-a", "x-b"):
            r = next(x for x in rows if x["unit"] == unit)
            f = next(x for x in fresh if x["unit"] == unit)
            assert r["duration_sec"] == f["duration_sec"]
            np.testing.assert_allclose(_read_wav(r["path"]), _read_wav(f["path"]), atol=1 / 32768)

    def test_refusals(self, tmp_path, monkeypatch):
        old = _packed_root(tmp_path, monkeypatch, self.ITEMS)
        with pytest.raises(SystemExit, match="same root"):
            stage.restage("fma", argparse.Namespace(**{**vars(_restage_args(tmp_path, old)),
                                                       "durable_root": old / "durable"}))
        rows = stage.restage("fma", _restage_args(tmp_path, old))
        stage.write_manifest("fma", rows, _restage_args(tmp_path, old))
        with pytest.raises(SystemExit, match="already staged"):
            stage.restage("fma", _restage_args(tmp_path, old))
        with pytest.raises(SystemExit, match="reads a packed root"):
            stage.restage("fma", _restage_args(tmp_path, tmp_path / "new", new="newer"))
        (old / "durable" / stage.HELDOUT_MARKER).write_text("")
        with pytest.raises(SystemExit, match="marker"):
            stage.restage("fma", _restage_args(tmp_path, old, new="third"))

    def test_dry_run_writes_nothing(self, tmp_path, monkeypatch, capsys):
        old = _packed_root(tmp_path, monkeypatch, self.ITEMS)
        args = argparse.Namespace(**{**vars(_restage_args(tmp_path, old)), "dry_run": True})
        assert stage.restage("fma", args) == []
        assert not (tmp_path / "new").exists()
        assert "2 packed units -> 3 per-recording units (1 split, 1 unchanged)" in capsys.readouterr().out


# ---------------------------------------------------------------- carry --

if "fitcorpus_extract" in sys.modules:  # test_extract_script loaded it
    extract = sys.modules["fitcorpus_extract"]
else:
    _XSPEC = importlib.util.spec_from_file_location(
        "fitcorpus_extract", Path(__file__).parents[1] / "scripts" / "fitcorpus" / "extract.py")
    extract = importlib.util.module_from_spec(_XSPEC)
    sys.modules[_XSPEC.name] = extract  # dataclasses resolve annotations through it
    _XSPEC.loader.exec_module(extract)

_PYANNOTE = "pyannote/speaker-diarization-community-1"


def _family(d: Path, stem: str, tables: dict, models: dict, extractor="aud2psy", inp=None, **top):
    """Write one family (tables + sidecar) the way an extractor would."""
    out = {}
    for key, rows in tables.items():
        p = d / f"{stem}_{key}.csv"
        _write_csv(p, rows) if rows else p.write_text("stimulus_id,time\n")
        out[key] = {"path": str(p), "rows": len(rows)}
    sc = {"schema_version": "1.4", "extractor": extractor, "input": inp or {}, "output": out,
          "models": models, **top}
    (d / f"{stem}.meta.json").write_text(json.dumps(sc, indent=2))


def _packed_features(old: Path):
    """Families for the packed fma root: x-000 (a, b) and the lone x-001 (c)."""
    durable = old / "durable" / "fma"
    units = {u["unit"]: u for u in csv.DictReader(open(durable / "inputs" / "units.csv"))}
    for name, u in units.items():
        d = durable / "features" / name
        d.mkdir(parents=True)
        sid, n = u["stimulus_id"], int(np.ceil(float(u["duration_sec"]) / 0.5))
        inp = {"type": "audio", "path": u["path"], "duration_sec": float(u["duration_sec"])}
        frames = lambda col: [{"stimulus_id": sid, "time": repr((k + 0.5) * 0.5), col: f"{name}:{k}"}
                              for k in range(n)]
        _family(d, "loudness", {"frames": frames("loudness_rms")}, inp=inp,
                models={"loudness": {"checkpoint": None, "labels": {"default": {"window_sec": "grid"}}}},
                frames={"hop_sec": 0.5, "n_frames": n, "time": "window center"})
        _family(d, "clap", {"frames": frames("clap_000")}, inp=inp,
                models={"clap": {"checkpoint": "laion/larger_clap_music_and_speech",
                                 "labels": {"default": {"window_sec": 10.0}}}})
        segs = list(csv.DictReader(open(durable / "inputs" / f"{name}_segments.csv")))
        turns = [{"stimulus_id": sid, "turn_idx": str(i), "speaker": f"SPEAKER_0{i}",
                  "onset": s["onset"], "offset": s["offset"]} for i, s in enumerate(segs)]
        _family(d, "diarize", {"speakers": turns}, inp=inp, models={"diarize": {"checkpoint": _PYANNOTE}},
                diarization={"n_speakers": len(turns), "n_turns": len(turns), "speaker_time_sec": {}})
        _family(d, "conversation", {"frames": frames("conversation_n_speakers")}, inp=inp,
                models={"conversation": {"checkpoint": None, "derived_from": "diarize", "n_turns": len(turns),
                                         "turns_source": str(d / "diarize_speakers.csv"),
                                         "labels": {"default": {"window_sec": "grid"}}}},
                frames={"hop_sec": 0.5, "n_frames": n, "time": "window center"})
        tr = durable / "inputs" / f"{name}_transcript.csv"
        if tr.exists():
            rows = list(csv.DictReader(open(tr)))
            chunks = [{"chunk_idx": str(i), "chunk_label": sid, "n_words": "2", "stimulus_id": sid,
                       "onset": r["onset"], "offset": r["offset"], "minilm_000": f"e{i}"} for i, r in enumerate(rows)]
            words = [{"stimulus_id": sid, "word_idx": str(2 * i + j), "word": w, "sentence_idx": str(i),
                      "chunk_idx": str(i), "chunk_label": sid, "onset": "", "offset": ""}
                     for i, r in enumerate(rows) for j, w in enumerate(r["text"].split())]
            _family(d, "transcript_minilm", {"words": words, "chunks": chunks}, extractor="word2psy",
                    inp={"type": "text", "n_words": len(words), "n_chunks": len(chunks),
                         "n_sentences": len(chunks), "path": str(tr)},
                    models={"minilm": {"checkpoint": "sentence-transformers/all-MiniLM-L6-v2"}})
    caps = durable / "features" / "captions" / "audio-000"
    caps.mkdir(parents=True)
    (caps / "minilm.csv").write_text("stimulus_id\next-fma-a\n")  # clip-keyed: no packed unit owns it


class TestCarry:
    ITEMS = TestRestage.ITEMS

    def _setup(self, tmp_path, monkeypatch):
        old = _packed_root(tmp_path, monkeypatch, self.ITEMS)
        _packed_features(old)
        args = _restage_args(tmp_path, old)
        stage.write_manifest("fma", stage.restage("fma", args), args)
        new = tmp_path / "new" / "durable"
        monkeypatch.setattr(extract, "ROOTS", argparse.Namespace(durable=new), raising=False)
        return old / "durable" / "fma", new / "fma"

    @staticmethod
    def _carry(**kw):
        return extract.cmd_carry(argparse.Namespace(**{"corpus": "fma", "unit_slice": None, "force": False,
                                                       "dry_run": False, "unkeyed": "report", **kw}))

    def test_tables_are_carried_and_members_are_left(self, tmp_path, monkeypatch, capsys):
        old, new = self._setup(tmp_path, monkeypatch)
        assert self._carry(unkeyed="link") == 0
        for unit in ("x-a", "x-b"):
            for member in ("loudness", "clap", "conversation"):  # aud2psy members: re-extract per recording
                assert not (new / "features" / unit / f"{member}.meta.json").exists()
            sc = json.loads((new / "features" / unit / "diarize.meta.json").read_text())
            assert sc["carried_from"]["unit"] == "x-000" and sc["carried_from"]["unchanged"] is False
            assert sc["input"]["path"] == next(r["path"] for r in csv.DictReader(open(new / "inputs" / "units.csv"))
                                               if r["unit"] == unit)
            turns = list(csv.DictReader(open(new / "features" / unit / "diarize_speakers.csv")))
            assert [(t["turn_idx"], t["onset"]) for t in turns] == [("0", "0.0")]
            words = list(csv.DictReader(open(new / "features" / unit / "transcript_minilm_words.csv")))
            assert [w["word_idx"] for w in words] == ["0", "1"] and words[1]["word"] == unit[-1]
            for meta in (new / "features" / unit).glob("*.meta.json"):
                assert extract.is_done(meta.with_suffix("").with_suffix(".csv"))
        lone_old, lone_new = old / "features" / "x-001", new / "features" / "x-001"
        assert sorted(p.name for p in lone_new.iterdir()) == sorted(p.name for p in lone_old.iterdir())
        assert (lone_new / "clap_frames.csv").read_bytes() == (lone_old / "clap_frames.csv").read_bytes()
        assert json.loads((lone_new / "clap.meta.json").read_text())["carried_from"]["unchanged"] is True
        assert (new / "features" / "captions" / "audio-000" / "minilm.csv").stat().st_ino == \
            (old / "features" / "captions" / "audio-000" / "minilm.csv").stat().st_ino  # hard link
        out = capsys.readouterr().out
        assert "not carried: clap (aud2psy member: re-extract per recording): 2" in out
        assert "not carried: loudness (aud2psy member: re-extract per recording): 2" in out
        assert "carried: diarize: 3" in out and "hard-linked 1 file(s)" in out

    def test_a_rerun_carries_nothing_twice_and_dry_run_writes_nothing(self, tmp_path, monkeypatch, capsys):
        old, new = self._setup(tmp_path, monkeypatch)
        self._carry(dry_run=True)
        assert not (new / "features").exists()
        assert "3 recording(s) from" in capsys.readouterr().out
        self._carry()
        self._carry()
        assert "already carried: 8" in capsys.readouterr().out

    def test_refuses_a_root_that_was_not_restaged(self, tmp_path, monkeypatch):
        old, new = self._setup(tmp_path, monkeypatch)
        rec = json.loads((new / "inputs" / stage.LAYOUT_FILE).read_text())
        del rec["restaged_from"]
        (new / "inputs" / stage.LAYOUT_FILE).write_text(json.dumps(rec))
        with pytest.raises(SystemExit, match="restaged_from"):
            self._carry()

    def test_a_transcript_row_at_a_boundary_is_staged_and_carried_once(self, tmp_path, monkeypatch):
        # a row starting just below the end of the first recording, within the
        # onset tolerance: stage and carry must agree on which recording (if
        # any) holds it, or carry's row-for-row check stops
        old = _packed_root(tmp_path, monkeypatch, self.ITEMS)
        probe = _restage_args(tmp_path, old, new="probe")
        stage.write_manifest("fma", stage.restage("fma", probe), probe)
        m = list(csv.DictReader(open(tmp_path / "probe" / "durable" / "fma" / "inputs" / stage.RECORDING_MAP)))
        first = next(r for r in m if r["new_unit"] == "x-a")
        hi = float(first["shift_sec"]) + float(first["duration_sec"])
        tr = old / "durable" / "fma" / "inputs" / "x-000_transcript.csv"
        tr.write_text(tr.read_text() + f"ext-fma-x-000,word edge,{hi - 5e-7!r},{hi + 0.2!r}\n")
        _packed_features(old)
        args = _restage_args(tmp_path, old)
        stage.write_manifest("fma", stage.restage("fma", args), args)
        new = tmp_path / "new" / "durable"
        monkeypatch.setattr(extract, "ROOTS", argparse.Namespace(durable=new), raising=False)
        inputs = new / "fma" / "inputs"
        texts = {u: [r["text"] for r in csv.DictReader(open(inputs / f"{u}_transcript.csv"))]
                 for u in ("x-a", "x-b")}
        assert float(first["shift_sec"]) + float(first["duration_sec"]) < float(
            next(r for r in m if r["new_unit"] == "x-b")["shift_sec"])  # a gap between them
        assert not any("word edge" in t for t in texts.values())  # no recording holds it, as in carry
        assert self._carry() == 0

    def test_carried_text_must_match_the_restaged_transcript(self, tmp_path, monkeypatch):
        old, new = self._setup(tmp_path, monkeypatch)
        (new / "inputs" / "x-b_transcript.csv").write_text("stimulus_id,text,onset,offset\n")
        with pytest.raises(SystemExit, match="row for row"):
            self._carry()


# ---- held-out re-stage, stray entries, shared segment names --------------------------------

def test_restage_into_a_held_out_root_needs_no_split_flag(tmp_path, monkeypatch):
    for name in ("old", "new"):
        (tmp_path / name).mkdir()
        (tmp_path / name / stage.HELDOUT_MARKER).write_text("")
    called = []
    monkeypatch.setattr(stage, "restage", lambda corpus, args: called.append(corpus) or [])
    monkeypatch.setattr(sys, "argv", ["stage.py", "librispeech", "--restage-from", str(tmp_path / "old"),
                                      "--durable-root", str(tmp_path / "new"),
                                      "--scratch-root", str(tmp_path / "scratch")])
    assert stage.main() == 0
    assert called == ["librispeech"]  # restage checks the marker on both roots itself


def test_librispeech_skips_stray_entries_in_its_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(stage, "media_duration", lambda path: 1.0)
    _librispeech_split(tmp_path, "train-clean-100", speaker="19", chapter="198")
    root = tmp_path / "scratch" / "librispeech" / "train-clean-100" / "LibriSpeech" / "train-clean-100"
    (root / ".DS_Store").write_bytes(b"")
    (root / "19" / ".DS_Store").write_bytes(b"")
    _, plans, _ = stage.adapt_librispeech(_args(tmp_path))
    assert [p for p, _ in plans] == ["spk19-"] and [g for g, _ in plans[0][1]] == ["198"]


def test_restage_keys_segments_on_group_and_name(tmp_path, monkeypatch):
    """Two recordings of one packed unit whose files share a name: each keeps only its own row."""
    pytest.importorskip("soundfile")
    items = [("a", A_ITEM), ("b", B_ITEM), ("c", C_ITEM)]

    def adapter(args):
        groups = [(g, [stage.Segment(segment="take-1", group=g, duration=len(y) / ITEM_SR)]) for g, y in items]
        ys = dict(items)
        return ITEM_SR, [("x-", groups)], lambda seg, sr: ys[seg.group]

    root = tmp_path / "old"
    monkeypatch.setitem(stage.ADAPTERS, "fma", adapter)
    args = _stage_args(root, False)
    sr, plans, decode = adapter(args)
    units = pack_groups(plans[0][1], target=3600, hop=stage.HOP, gap=stage.GAP, unit_prefix="x-")
    stage.write_manifest("fma", [stage.write_unit("fma", u, sr, decode, args) for u in units], args)
    stage.restage("fma", _restage_args(tmp_path, root))
    new_in = tmp_path / "new" / "durable" / "fma" / "inputs"
    for g in ("a", "b", "c"):
        rows = list(csv.DictReader(open(new_in / f"x-{g}_segments.csv")))
        assert [(r["group"], r["segment"]) for r in rows] == [(g, "take-1")]


# ---- interrupted writes and empty inputs -----------------------------------------------------

def test_an_interrupted_segments_table_is_rewritten_on_rerun(tmp_path, monkeypatch):
    pytest.importorskip("soundfile")
    items = [("a", A_ITEM)]
    monkeypatch.setitem(stage.ADAPTERS, "fma", _item_adapter(items))
    real = stage.csv.writer

    class Dies:
        def __init__(self, f):
            self.w = real(f)

        def writerow(self, row):
            if row[0] != "stimulus_id":  # the header lands, the first data row does not
                raise KeyboardInterrupt
            self.w.writerow(row)

    monkeypatch.setattr(stage.csv, "writer", Dies)
    with pytest.raises(KeyboardInterrupt):
        stage.stage_recordings("fma", _stage_args(tmp_path, False))
    monkeypatch.setattr(stage.csv, "writer", real)
    stage.stage_recordings("fma", _stage_args(tmp_path, False))
    seg = tmp_path / "durable" / "fma" / "inputs" / "x-a_segments.csv"
    assert len(list(csv.DictReader(open(seg)))) == 1


def test_a_clip_that_yields_no_frames_writes_an_empty_table(tmp_path, monkeypatch):
    import types

    fake = types.ModuleType("viz2psy.video")
    fake.extract_frames = lambda *a, **k: []
    monkeypatch.setitem(sys.modules, "viz2psy.video", fake)
    rows = stage._clip_frames(tmp_path / "clip.mp4", tmp_path / "frames" / "123", "avcaps", "123")
    assert rows == []
    done = tmp_path / "frames" / "123" / "frames.csv"
    assert done.read_text().splitlines() == [",".join(stage.FRAME_FIELDS)]


def test_captions_all_dropped_still_write_both_tables(tmp_path):
    root = tmp_path / "scratch" / "avcaps"
    root.mkdir(parents=True)
    entry = {"audio_captions": ["  "], "visual_captions": [], "audio_visual_captions": []}
    for split in stage.AVCAPS_SPLITS:
        (root / f"{split}_captions.json").write_text(json.dumps({"123": entry} if split == "test" else {}))
    args = _args(tmp_path)
    stage.write_captions("avcaps", args)
    inputs = args.durable_root / "avcaps" / "inputs"
    assert list(csv.DictReader(open(inputs / "captions.csv", encoding="utf-8"))) == []
    assert len(list(csv.DictReader(open(inputs / "captions_dropped.csv", encoding="utf-8")))) == 1


def test_an_interrupted_caption_copy_in_a_restage_is_redone_on_rerun(tmp_path, monkeypatch):
    old = _packed_root(tmp_path, monkeypatch, TestRestage.ITEMS)
    body = "stimulus_id,caption_type,caption\n" + "".join(f"ext-fma-{g},audio,caption {g}\n" for g in "abc")
    (old / "durable" / "fma" / "inputs" / "captions.csv").write_text(body)
    real = Path.write_bytes

    def dies(self, data):
        real(self, data[:len(data) // 2])  # half the table lands, then the job is killed
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "write_bytes", dies)
    with pytest.raises(KeyboardInterrupt):
        stage.restage("fma", _restage_args(tmp_path, old))
    monkeypatch.setattr(Path, "write_bytes", real)
    stage.restage("fma", _restage_args(tmp_path, old))
    assert (tmp_path / "new" / "durable" / "fma" / "inputs" / "captions.csv").read_text() == body


def test_clips_that_yield_no_frames_are_listed_at_the_end_of_the_run(tmp_path, monkeypatch, capsys):
    import types

    fake = types.ModuleType("viz2psy.video")
    fake.get_video_info = lambda path: {"width": 4, "height": 4}
    monkeypatch.setitem(sys.modules, "viz2psy.video", fake)
    clips = {"111": tmp_path / "111.mp4", "222": tmp_path / "222.mp4"}
    monkeypatch.setattr(stage, "_avcaps_videos", lambda root, split: clips if split == "test" else {})
    monkeypatch.setattr(stage, "media_duration", lambda path: 2.0)
    monkeypatch.setattr(stage, "_clip_frames", lambda path, clip_dir, corpus, native, force=False: [] if native == "222"
                        else [{"stimulus_id": f"ext-avcaps-{native}-f0", "clip_stimulus_id": f"ext-avcaps-{native}",
                               "time": "0.000", "path": "x.png"}])
    stage.stage_avcaps_frames(_args(tmp_path, force=False, frame_units=None))
    out = capsys.readouterr().out
    assert "1 clip(s) yielded no frames" in out and "222" in out and "--force" in out


# ---- gigaspeech pilot: only the kept groups' audio is read ---------------------------------

def _adapt_gigaspeech_reference(args):
    """The adapter as it was before a pilot read only its own groups' audio (every budgeted segment)."""
    import pyarrow.parquet as pq

    shards = sorted((args.scratch_root / "gigaspeech" / "parquet-data" / "s").glob("train-*.parquet"))
    if not shards:
        sys.exit("ERROR: no GigaSpeech S parquet shards under the scratch root — fetch.py gigaspeech first")
    meta_cols = ["segment_id", "speaker", "text", "begin_time", "end_time",
                 "audio_id", "title", "source", "category"]
    PODCAST = 1
    episodes: dict[str, list] = {}
    for shard in shards:
        d = pq.read_table(shard, columns=meta_cols).to_pydict()
        for i in range(len(d["segment_id"])):
            if d["source"][i] != PODCAST:
                continue
            episodes.setdefault(d["audio_id"][i], []).append(
                (d["begin_time"][i], d["segment_id"][i], d["end_time"][i], d["text"][i],
                 d["speaker"][i], d["title"][i], d["category"][i]))
    budget = args.budget_hours * 3600.0
    total = 0.0
    groups = []
    wanted: set[str] = set()
    for aid in sorted(episodes):
        rows = sorted(episodes[aid])
        dur = sum(e - b for b, _, e, *_ in rows)
        if total + dur > budget:
            continue
        total += dur
        segs = [stage.Segment(segment=stage.slug(sid), group=aid, duration=float(e - b),
                              text=stage.normalize_gigaspeech_text(t),
                              extra={"segment_id": sid, "episode": aid, "speaker": spk,
                                     "title": title, "category": cat,
                                     "source_begin": b, "source_end": e})
                for b, sid, e, t, spk, title, cat in rows]
        groups.append((aid, segs))
        wanted.update(s.extra["segment_id"] for s in segs)
    audio: dict[str, bytes] = {}
    if not args.dry_run:
        for shard in shards:
            t = pq.read_table(shard, columns=["segment_id", "audio"],
                              filters=[("segment_id", "in", list(wanted))])
            for sid, a in zip(t.column("segment_id").to_pylist(), t.column("audio").to_pylist()):
                audio[sid] = a["bytes"]
        missing = wanted - set(audio)
        if missing:
            sys.exit(f"ERROR: {len(missing)} selected segments have no audio rows (e.g. {sorted(missing)[:3]})")
    return stage.RATES["gigaspeech"], [("pod-", groups)], \
        lambda seg, sr: stage.sf_decode(audio[seg.extra["segment_id"]], sr)


def _gigaspeech_shards(root: Path, n_episodes=6, n_segments=3):
    """Synthetic GigaSpeech S shards: podcast and non-podcast episodes, rows shuffled across shards."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    sf = pytest.importorskip("soundfile")
    out = root / "gigaspeech" / "parquet-data" / "s"
    out.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    for e in range(n_episodes):
        for s in range(n_segments):
            buf = io.BytesIO()
            sf.write(buf, (rng.standard_normal(1600 + 160 * s) * 0.1).astype("float32"), 16000,
                     format="WAV", subtype="PCM_16")
            rows.append(dict(segment_id=f"POD{e:010d}_S{s:07d}", speaker="N/A", text=f"WORD {e} {s} <COMMA>",
                             begin_time=0.5 * s, end_time=0.5 * s + 0.1 + 0.01 * s, audio_id=f"POD{e:010d}",
                             title="t", source=2 if e == 1 else 1, category=0,
                             audio={"bytes": buf.getvalue(), "path": None}))
    order = rng.permutation(len(rows))
    rows = [rows[i] for i in order]
    for k in range(3):
        pq.write_table(pa.Table.from_pylist(rows[k::3]), out / f"train-{k:05d}-of-00003.parquet")


def _audio_of(decode) -> dict:
    (cell,) = [c for c in decode.__closure__ if isinstance(c.cell_contents, dict)]
    return cell.cell_contents


@pytest.mark.parametrize("max_groups", [None, 1, 2, 50])
@pytest.mark.parametrize("budget", [1000.0, 0.7 / 3600])
def test_gigaspeech_pilot_reads_only_its_groups_and_matches_the_full_read(tmp_path, max_groups, budget):
    _gigaspeech_shards(tmp_path)
    args = argparse.Namespace(scratch_root=tmp_path, budget_hours=budget, dry_run=False, max_groups=max_groups)
    sr, plans, decode = stage.adapt_gigaspeech(args)
    sr0, plans0, decode0 = _adapt_gigaspeech_reference(args)
    assert sr == sr0 and plans == plans0  # same groups, segments, order and columns
    kept = [s for _, segs in (stage.pilot_groups(plans[0][1], max_groups) if max_groups else plans[0][1])
            for s in segs]
    assert set(_audio_of(decode)) == {s.extra["segment_id"] for s in kept}
    for s in kept:
        a, b = decode(s, sr), decode0(s, sr)
        assert a.dtype == b.dtype and np.array_equal(a, b)


def test_gigaspeech_dry_run_reads_no_audio(tmp_path):
    _gigaspeech_shards(tmp_path)
    args = argparse.Namespace(scratch_root=tmp_path, budget_hours=1000.0, dry_run=True, max_groups=2)
    _, plans, decode = stage.adapt_gigaspeech(args)
    assert _audio_of(decode) == {} and plans == _adapt_gigaspeech_reference(args)[1]


def test_pilot_groups_skips_empty_groups_as_staging_did():
    groups = [("a", []), ("b", ["x"]), ("c", ["y"]), ("d", ["z"])]
    assert stage.pilot_groups(groups, 2) == [g for g in groups if g[1]][:2] == [("b", ["x"]), ("c", ["y"])]
    assert stage.pilot_groups([], 3) == []


# ---- carry: a packed unit's tables are parsed once for all its recordings --------------------

def _carry_unit_reference(m, *, old, new_in, new_wav, force, dry_run, tally, rows_cache=None):
    """``extract._carry_unit`` as it was before the per-unit row cache and the streamed copy."""
    import hashlib

    from psytwill import carry as cr

    piece = cr.Piece(m["old_stimulus_id"], m["new_stimulus_id"], float(m["shift_sec"]),
                     float(m["duration_sec"]))
    unchanged = m["unchanged"] == "true"
    old_dir = old / "features" / m["old_unit"]
    new_dir = new_in.parent / "features" / m["new_unit"]
    metas = sorted(old_dir.glob("*.meta.json"))
    if not metas:
        tally["units without features"] += 1
        return
    for meta in metas:
        raw = meta.read_bytes()
        sc = json.loads(raw)
        model = ",".join(sc.get("models") or {}) or meta.name
        ok, why = (True, "unchanged unit") if unchanged else cr.verdict(sc)
        if not ok:
            tally[f"not carried: {model} ({why})"] += 1
            continue
        target = new_dir / meta.name
        if target.exists() and not force:
            tally["already carried"] += 1
            continue
        outputs = sc.get("output") or {}
        recorded = {k: Path(o["path"]) for k, o in outputs.items()}
        paths = {str(p.parent): str(new_dir) for p in recorded.values()}
        inp = (sc.get("input") or {}).get("path")
        if inp and sc.get("extractor") == "aud2psy":
            paths[inp] = new_wav
        elif inp and sc.get("extractor") == "word2psy":
            paths[inp] = str(new_in / f"{m['new_unit']}_transcript.csv")
        tables, fields, notes = {}, {}, {}
        if not unchanged:
            read = {k: extract._csv_rows(old_dir / p.name) for k, p in recorded.items()}
            fields = {k: f for k, (f, _) in read.items()}
            try:
                tables, notes = cr.slice_family(sc, {k: r for k, (_, r) in read.items()}, piece)
            except ValueError as exc:
                sys.exit(f"ERROR: {meta}: {exc}")
            for k, v in notes.items():
                tally[k.replace("_", " ")] += v
            if sc.get("extractor") == "word2psy":
                tr = new_in / f"{m['new_unit']}_transcript.csv"
                want = extract._csv_rows(tr)[1] if tr.exists() else []
                if [round(float(r["onset"]), 3) for r in want] != \
                        [round(float(c["onset"]), 3) for c in tables["chunks"]]:
                    sys.exit(f"ERROR: {meta}: carried chunks do not match {tr} row for row")
        new = cr.carried_sidecar(sc, piece=piece, paths=paths, tables=tables, old_unit=m["old_unit"],
                                 old_root=str(old), old_sha256=hashlib.sha256(raw).hexdigest(),
                                 unchanged=unchanged, notes=notes)
        problems = extract.check_sidecar(new, source=str(target))
        if problems:
            sys.exit("ERROR: carried sidecar fails the battery check:\n  " + "\n  ".join(problems))
        tally[f"carried: {model}"] += 1
        if dry_run:
            continue
        new_dir.mkdir(parents=True, exist_ok=True)
        for k, p in recorded.items():
            dst = new_dir / p.name
            if unchanged:
                tmp = dst.with_name(dst.name + ".part")
                tmp.write_bytes((old_dir / p.name).read_bytes())
                tmp.rename(dst)
            else:
                extract._write_rows(dst, fields[k], tables[k])
        tmp = target.with_name(target.name + ".part")
        tmp.write_text(json.dumps(new, indent=2) + "\n")
        tmp.rename(target)


def _tree(d: Path) -> dict:
    return {str(p.relative_to(d)): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


@pytest.mark.parametrize("n_items", [3, 6])
@pytest.mark.parametrize("map_order", ["staged", "interleaved"])
def test_carry_matches_the_uncached_carry_byte_for_byte(tmp_path, monkeypatch, capsys, n_items, map_order):
    freqs = [220.0, 330.0, 440.0, 550.0, 660.0, 770.0]
    items = [(chr(ord("a") + i), _tone([freqs[i]], 1.6 + 0.4 * i)) for i in range(n_items)]
    old = _packed_root(tmp_path, monkeypatch, items)
    _packed_features(old)
    args = _restage_args(tmp_path, old)
    stage.write_manifest("fma", stage.restage("fma", args), args)
    new = tmp_path / "new" / "durable" / "fma"
    rmap = new / "inputs" / stage.RECORDING_MAP
    if map_order == "interleaved":  # a packed unit's rows not adjacent: the cache is rebuilt, never reused wrong
        rows = list(csv.DictReader(open(rmap)))
        rows = rows[-1:] + rows[:-1]
        rows = rows[::2] + rows[1::2]
        _write_csv(rmap, rows)
    monkeypatch.setattr(extract, "ROOTS", argparse.Namespace(durable=new.parent), raising=False)
    carry_args = argparse.Namespace(corpus="fma", unit_slice=None, force=False, dry_run=False, unkeyed="report")
    runs = {}
    for name, fn in (("reference", _carry_unit_reference), ("current", extract._carry_unit)):
        shutil.rmtree(new / "features", ignore_errors=True)
        with monkeypatch.context() as mp:
            mp.setattr(extract, "_carry_unit", fn)
            capsys.readouterr()
            assert extract.cmd_carry(carry_args) == 0
            out1 = capsys.readouterr().out
            extract.cmd_carry(argparse.Namespace(**{**vars(carry_args), "force": True}))  # a forced rerun
            out2 = capsys.readouterr().out
        runs[name] = (_tree(new / "features"), out1, out2)
    ref, cur = runs["reference"], runs["current"]
    assert ref[0] and sorted(ref[0]) == sorted(cur[0])
    assert ref == cur
    assert any(k.endswith("diarize_speakers.csv") for k in cur[0])  # a sliced family was carried
    assert any(k.startswith("x-001/") and k.endswith("clap_frames.csv") for k in cur[0])  # a copied one


def test_carry_parses_each_packed_table_once(tmp_path, monkeypatch):
    items = [(c, _tone([220.0 + 110 * i], 1.6)) for i, c in enumerate("abcd")]
    old = _packed_root(tmp_path, monkeypatch, items)
    _packed_features(old)
    args = _restage_args(tmp_path, old)
    stage.write_manifest("fma", stage.restage("fma", args), args)
    new = tmp_path / "new" / "durable"
    monkeypatch.setattr(extract, "ROOTS", argparse.Namespace(durable=new), raising=False)
    seen: list[Path] = []
    real = extract._csv_rows
    monkeypatch.setattr(extract, "_csv_rows", lambda p: seen.append(Path(p)) or real(p))
    extract.cmd_carry(argparse.Namespace(corpus="fma", unit_slice=None, force=False, dry_run=False,
                                         unkeyed="report"))
    packed = [p for p in seen if p.parent.name == "x-000"]
    assert packed and len(packed) == len(set(packed))  # three recordings, each table parsed once


# ---- avcaps probes run a few at a time, in order ---------------------------------------------

def _jittered(fn, seed=0):
    """``fn`` with a random short delay, so parallel calls finish out of order."""
    import random
    import time

    rng = random.Random(seed)
    delays = {}

    def wrapped(p):
        time.sleep(delays.setdefault(str(p), rng.uniform(0, 0.01)))
        return fn(p)
    return wrapped


class _ProbeFail(RuntimeError):
    pass


def _fake_duration(fail=()):
    def duration(p):
        name = Path(p).stem
        if name in fail:
            raise _ProbeFail(f"ffprobe failed on {name}")
        return 1.0 + int(name[1:]) / 7
    return duration


@pytest.mark.parametrize("n", [0, 1, 2, 9, 40])
def test_probe_map_keeps_the_serial_order_and_values(n):
    paths = [Path(f"/x/v{i:03d}.mp4") for i in range(n)]
    fn = _fake_duration()
    assert stage.probe_map(_jittered(fn), paths) == [fn(p) for p in paths]
    assert stage.probe_map(_jittered(fn), (p for p in paths)) == [fn(p) for p in paths]  # a generator


@pytest.mark.parametrize("fail", [("v005",), ("v003", "v017"), ("v000",), ("v039",)])
def test_probe_map_raises_the_first_failure_in_path_order(fail):
    paths = [Path(f"/x/v{i:03d}.mp4") for i in range(40)]
    fn = _fake_duration(fail)
    with pytest.raises(_ProbeFail) as serial:
        [fn(p) for p in paths]
    with pytest.raises(_ProbeFail) as parallel:
        stage.probe_map(_jittered(fn), paths)
    assert str(parallel.value) == str(serial.value) == f"ffprobe failed on {min(fail)}"


def _adapt_avcaps_reference(args):
    root = args.scratch_root / "avcaps"
    plans = []
    for split in stage.AVCAPS_SPLITS:
        groups = []
        for native, path in stage._avcaps_videos(root, split).items():
            groups.append((native, [stage.Segment(segment=native, group=native,
                                                  duration=stage.media_duration(path),
                                                  extra={"path": str(path), "split": split})]))
        plans.append((f"{split}-", groups))
    return stage.RATES["avcaps"], plans


def _fake_avcaps(monkeypatch, n=12, fail=()):
    vids = {s: {f"v{k:03d}": Path(f"/x/{s}/v{k:03d}.mp4") for k in range(i, n, 3)}
            for i, s in enumerate(stage.AVCAPS_SPLITS)}
    monkeypatch.setattr(stage, "_avcaps_videos", lambda root, split: dict(sorted(vids[split].items())))
    monkeypatch.setattr(stage, "media_duration", _jittered(_fake_duration(fail)))
    return vids


def test_avcaps_audio_plan_matches_the_serial_probe(tmp_path, monkeypatch):
    _fake_avcaps(monkeypatch)
    args = _args(tmp_path)
    sr, plans, _ = stage.adapt_avcaps(args)
    assert (sr, plans) == _adapt_avcaps_reference(args)
    _fake_avcaps(monkeypatch, fail=("v004", "v007"))
    with pytest.raises(_ProbeFail, match="v004"):
        stage.adapt_avcaps(args)


def test_avcaps_frames_plan_matches_the_serial_probe(tmp_path, monkeypatch, capsys):
    import types

    sizes = {k: (64 + 16 * (k % 2), 48) for k in range(12)}
    fake = types.ModuleType("viz2psy.video")
    fake.get_video_info = _jittered(lambda p: {"width": sizes[int(Path(p).stem[1:])][0],
                                               "height": sizes[int(Path(p).stem[1:])][1]}, seed=1)
    monkeypatch.setitem(sys.modules, "viz2psy.video", fake)
    vids = _fake_avcaps(monkeypatch)
    want = [(n, "{}x{}".format(*sizes[int(n[1:])]), _fake_duration()(p))
            for s in stage.AVCAPS_SPLITS for n, p in sorted(vids[s].items())]
    seen = []
    monkeypatch.setattr(stage, "plan_frame_units", lambda plan_in: seen.append(plan_in) or [])
    dry = argparse.Namespace(scratch_root=tmp_path / "scratch", durable_root=tmp_path / "durable",
                             dry_run=True, force=False, frame_units=None)
    stage.stage_avcaps_frames(dry)
    assert seen == [want]
    # a clip whose header read fails stops the plan at the first such clip in order, as before
    bad = {"v002", "v010"}
    fake.get_video_info = _jittered(lambda p: (_ for _ in ()).throw(_ProbeFail(f"no header {Path(p).stem}"))
                                    if Path(p).stem in bad else {"width": 4, "height": 4}, seed=2)
    with pytest.raises(_ProbeFail, match="no header v010"):  # val (.., v010) is probed before test (v002, ..)
        stage.stage_avcaps_frames(dry)


@pytest.mark.skipif(not __import__("shutil").which("ffmpeg") or not __import__("shutil").which("ffprobe"),
                    reason="ffmpeg/ffprobe not on PATH")
def test_media_durations_of_real_mp4s_match_serially_and_in_parallel(tmp_path):
    import subprocess

    paths = []
    for k in range(5):
        p = tmp_path / f"v{k}.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
                        f"testsrc=size=32x24:rate=10:duration={1 + 0.3 * k}", "-c:v", "mpeg4", str(p)], check=True)
        paths.append(p)
    serial = [stage.media_duration(p) for p in paths]
    assert stage.probe_map(stage.media_duration, paths) == serial
    with pytest.raises(subprocess.CalledProcessError):
        stage.probe_map(stage.media_duration, paths + [tmp_path / "missing.mp4"])


# ---- 0.3.0 read sets, registers and TVC ---------------------------------------------------------

class TestReadSetRoots:
    @pytest.mark.parametrize("corpus", ["coco", "peterson", "giordano", "envisounds"])
    def test_a_read_set_needs_a_marked_root(self, tmp_path, corpus):
        with pytest.raises(SystemExit, match="held out"):
            stage.check_heldout_root(corpus, None, tmp_path)
        (tmp_path / "HELDOUT").touch()
        stage.check_heldout_root(corpus, None, tmp_path)

    @pytest.mark.parametrize("corpus", ["tvc", "song-describer", "paraspeechcaps", "fma"])
    def test_fit_and_register_corpora_stage_into_the_fit_store(self, tmp_path, corpus):
        stage.check_heldout_root(corpus, None, tmp_path)


def _wav(path: Path, y, sr=8000):
    sf = pytest.importorskip("soundfile")
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(y, dtype="float32"), sr)


class TestEnvisounds:
    def _tree(self, tmp_path, n_cat=53):
        root = tmp_path / "scratch" / "envisounds" / "audio_files"
        for c in range(n_cat):
            for k in range(1, 11):
                tag = "new" if (c, k) == (0, 4) else ""
                _wav(root / "x" / f"Cat{c:02d}_{k:02d}{tag}_MONO.wav", np.zeros(80))

    def test_ids_follow_the_ratings_keys(self, tmp_path):
        self._tree(tmp_path)
        _, [(_, groups)], _ = stage.adapt_envisounds(_args(tmp_path))
        ids = [g for g, _ in groups]
        assert len(set(ids)) == 530 and "cat00-04" in ids  # the replaced recording keeps its number
        assert sum(segs[0].extra["replaced"] for _, segs in groups) == 1

    def test_an_incomplete_grid_is_refused(self, tmp_path):
        self._tree(tmp_path, n_cat=52)
        with pytest.raises(SystemExit, match="52 categories"):
            stage.adapt_envisounds(_args(tmp_path))


class TestParaSpeechCaps:
    REL = "audio_48khz/conversational_vad_segmented/ex04-ex03/fast/ex04-ex03_fast_001_channel2_segment_1.50_2.25.wav"

    def test_a_vad_segment_is_cut_from_its_channel(self, tmp_path):
        cut = stage.psc_cut("expresso", self.REL)
        assert cut == {"file": "audio_48khz/conversational/ex04-ex03/fast/ex04-ex03_fast_001.wav",
                       "channel": 1, "start": 1.5, "end": 2.25}
        y = np.zeros((8000 * 4, 2))
        y[:, 0], y[8000 * 3 // 2:8000 * 9 // 4, 1] = .25, .5
        _wav(tmp_path / "r.wav", y)
        cut.pop("file")
        got = stage.psc_decode(stage.Segment(segment="s", group="s", duration=.75,
                                             extra={"path": str(tmp_path / "r.wav"), **cut}), 8000)
        assert len(got) == 6000 and np.allclose(got, .5, atol=1e-3)

    def test_other_files_are_whole(self):
        assert stage.psc_cut("ears", "p001/emo_awe_freeform.wav") == {"file": "p001/emo_awe_freeform.wav"}

    def test_a_segment_past_the_recording_is_refused(self, tmp_path):
        _wav(tmp_path / "r.wav", np.zeros((8000, 2)))
        with pytest.raises(SystemExit, match="cannot cut"):
            stage.psc_decode(stage.Segment(segment="s", group="s", duration=1, extra={
                "path": str(tmp_path / "r.wav"), "channel": 0, "start": .5, "end": 1.5}), 8000)

    def test_native_ids_name_source_and_split(self):
        stage.ext_id("paraspeechcaps", stage.psc_native("expresso", "dev", self.REL))
        assert stage.psc_native("ears", "holdout", "a").startswith("ears-holdout-")


class TestTvc:
    @pytest.fixture
    def args(self, tmp_path):
        d = tmp_path / "scratch" / "tvc" / "data"
        d.mkdir(parents=True)
        vids = ["friends_s01e02_seg01_clip_00", "friends_s01e04_seg01_clip_00", "friends_s02e12-13_seg01_clip_00",
                "friends_s09e23-24_seg02_clip_33", "s04e04_seg02_clip_12", "castle_s04e20_seg02_clip_13",
                "friends_s01e02_seg02_clip_01"]
        (d / "tvc_train_release.jsonl").write_text("".join(json.dumps(
            {"vid_name": v, "ts": [k, k + 1], "descs": [{"desc": f"{v} a ", "desc_id": 2 * k, "type": "v"},
                                                       {"desc": f"{v} b", "desc_id": 2 * k + 1, "type": "t"}]}) + "\n"
            for k, v in enumerate(vids)))
        (tmp_path / "fit.txt").write_text("s01e02\ns02e12\n")
        return _args(tmp_path, friends_fit_episodes=tmp_path / "fit.txt")

    def test_rows_are_keyed_by_episode_and_brain_episodes_are_held(self, args):
        rows = stage.caption_rows("tvc", args)
        ids = [r["stimulus_id"] for r in rows]
        assert set(ids) == {"ext-tvc-friends-s01e02", "ext-tvc-friends-s09e23-24", "ext-tvc-bbt-s04e04",
                            "ext-tvc-castle-s04e20"}  # s01e04 is not a fit episode; e13 of the double is not either
        assert ids.count("ext-tvc-friends-s01e02") == 4 and ids == sorted(ids)
        assert all(r["caption"] == r["caption"].strip() for r in rows)

    def test_an_unreadable_friends_name_is_an_error(self):
        with pytest.raises(SystemExit, match="cannot read"):
            stage.tvc_held("friends_special", {"s01e02"})


class TestVidorMedia:
    def test_the_media_directory_holds_exactly_the_draw(self, tmp_path):
        src = tmp_path / "src"
        src.mkdir()
        for k in (1, 2):
            (src / f"{k}.mp4").write_bytes(b"v" * k)
        _write_csv(tmp_path / "draw.csv", [{"video_id": k, "path": str(src / f"{k}.mp4")} for k in (1, 2)])
        args = _args(tmp_path, draw_table=tmp_path / "draw.csv", media_root=tmp_path / "media")
        stage.copy_vidor_media(args)
        assert sorted(p.name for p in (tmp_path / "media" / "vidor").iterdir()) == ["1.mp4", "2.mp4"]
        (tmp_path / "media" / "vidor" / "3.mp4").touch()
        with pytest.raises(SystemExit, match="outside the draw"):
            stage.copy_vidor_media(args)


class TestStills:
    def test_the_central_square_at_nsd_size(self):
        pytest.importorskip("cv2")
        img = np.zeros((425, 625, 3), dtype=np.uint8)
        img[:, 100:525] = 200
        got = stage.square_still(img)
        assert got.shape == (425, 425, 3) and (got == 200).all()
        assert stage.square_still(np.full((480, 640, 3), 7, dtype=np.uint8)).shape == (425, 425, 3)

    def test_coco_draw_stages_images_and_captions(self, tmp_path, monkeypatch):
        pytest.importorskip("cv2")
        Image = pytest.importorskip("PIL.Image")
        (tmp_path / "scratch" / "coco" / "val2017").mkdir(parents=True)
        for i in (7, 8):
            Image.new("RGB", (64, 48), (i, 0, 0)).save(tmp_path / "scratch" / "coco" / "val2017" / f"{i:012d}.jpg")
        (tmp_path / "coco.csv").write_text("draw,coco_id,coco_split,width,height\ndraw-1,7,val2017,64,48\n"
                                           "draw-2,8,val2017,64,48\n")
        for split in ("train2017", "val2017"):
            (tmp_path / f"captions_{split}.json").write_text(json.dumps({"annotations": [
                {"id": 2, "image_id": 7, "caption": "second "}, {"id": 1, "image_id": 7, "caption": "first"}]
                if split == "val2017" else []}))
        (tmp_path / "durable").mkdir()
        (tmp_path / "durable" / "HELDOUT").touch()
        argv = ["stage.py", "coco", "--split", "draw-1", "--draw-table", str(tmp_path / "coco.csv"), "--coco-captions",
                str(tmp_path), "--durable-root", str(tmp_path / "durable"), "--scratch-root", str(tmp_path / "scratch")]
        monkeypatch.setattr(sys, "argv", argv)
        assert stage.main() == 0
        rows = stage._read_csv(tmp_path / "durable" / "coco" / "inputs" / "images.csv")
        assert [(r["unit"], r["stimulus_id"]) for r in rows] == [("u000", "ext-coco-000000000007")]
        assert Path(rows[0]["path"]).stem == rows[0]["stimulus_id"]
        with Image.open(rows[0]["path"]) as im:
            assert im.size == (425, 425)
        caps = stage._read_csv(tmp_path / "durable" / "coco" / "inputs" / "captions.csv")
        assert [c["caption"] for c in caps] == ["first", "second"]
        monkeypatch.setattr(sys, "argv", [a for a in argv if a not in ("--split", "draw-1")])
        with pytest.raises(SystemExit, match="needs --split"):
            stage.main()


class TestSemeval2022:
    @pytest.fixture
    def argv(self, tmp_path, monkeypatch):
        d = tmp_path / "scratch" / "semeval-2022"
        d.mkdir(parents=True)
        head = "url1_lang,url2_lang,pair_id,link1,link2,Overall\n"
        # pair 1_2 and pair 1_3 reuse article id 1 for two links; "gone" has no text
        (d / stage.SEMEVAL_2022_TABLES["train"]).write_text(
            head + "en,en,1_2,u/a,u/b,4\nen,en,1_3,u/c,u/gone,1\nde,en,5_6,u/a,u/b,1\n")
        (d / stage.SEMEVAL_2022_TABLES["eval"]).write_text(head + "en,en,7_8,u/b,u/a,2\n")
        sha = {u: hashlib.sha1(u.encode()).hexdigest()[:12] for u in ("u/a", "u/b", "u/c", "u/gone")}
        (d / "article_text.csv").write_text("id,outcome,n_chars,title,text\n" + "".join(
            f"{i},{'short' if u == 'u/gone' else 'ok'},9,t,Text of {u}.\n" for u, i in sha.items()))
        (tmp_path / "durable").mkdir()
        monkeypatch.setattr(sys, "argv", ["stage.py", "semeval-2022", "--durable-root", str(tmp_path / "durable"),
                                          "--scratch-root", str(tmp_path / "scratch")])

    def test_a_pair_needs_both_texts_and_an_article_a_pair(self, argv, tmp_path):
        (tmp_path / "durable" / "HELDOUT").touch()
        assert stage.main() == 0
        inputs = tmp_path / "durable" / "semeval-2022" / "inputs"
        caps = {c["caption"]: c["stimulus_id"] for c in stage._read_csv(inputs / "captions.csv")}
        pairs = stage._read_csv(inputs / "pairs.csv")
        assert set(caps) == {"Text of u/a.", "Text of u/b."}  # u/c lost its only partner
        a, b = caps["Text of u/a."], caps["Text of u/b."]
        assert pairs == [{"pair": "1_2", "split": "train", "a": a, "b": b},
                         {"pair": "7_8", "split": "eval", "a": b, "b": a}]

    def test_it_is_held_out_and_names_a_missing_step(self, argv, tmp_path):
        with pytest.raises(SystemExit, match="held out"):
            stage.main()
        (tmp_path / "durable" / "HELDOUT").touch()
        (tmp_path / "scratch" / "semeval-2022" / "article_text.csv").unlink()
        with pytest.raises(SystemExit, match="article_text.py"):
            stage.main()


class TestArticleText:
    def test_headline_and_paragraphs_close_into_one_line(self):
        body = "A headline\n\tFirst\xa0paragraph.\n \n\u201cQuoted.\u201d\nBy a writer"
        assert article_text.one_line("A Headline", body) == (
            "A headline. First paragraph. \u201cQuoted.\u201d By a writer.")

    def test_a_front_page_is_not_the_article(self):
        cap = "https://web.archive.org/web/20200102030405id_/"
        assert article_text.is_home("http://x.org/a/story", cap + "https://www.x.org/")
        assert not article_text.is_home("http://x.org/a/story", cap + "https://www.x.org/b/story")
        assert not article_text.is_home("x.org/?p=12", cap + "http://x.org/?p=12")

    def test_a_sites_repeated_sentences_go_and_its_copies_of_a_story_stay(self):
        note = "Subscribe today."
        pages = {"a": ("x.org", "One", f"Own text. {note}\nMore."), "b": ("x.org", "Two", note),
                 "c": ("x.org", "Three", f"Third. {note}"), "d": ("y.org", "Four", note),
                 **{f"s{k}": ("z.org", "Same story", "Told again.") for k in range(3)}}
        out = article_text.drop_boilerplate(pages, 3)
        assert out == {"a": "Own text.\nMore.", "b": "", "c": "Third.", "d": note,
                       **{f"s{k}": "Told again." for k in range(3)}}
        assert article_text.drop_boilerplate(pages, 4)["b"] == note
        assert article_text.site("https://web.archive.org/web/20200102030405id_/http://www.x.org/a") == "x.org"

    def test_outcomes(self, tmp_path, monkeypatch):
        (tmp_path / "articles").mkdir()
        cap = "https://web.archive.org/web/20200102030405id_/http://x.org/"
        log = [("a", "unanswered", ""), ("a", "ok", cap + "a"), ("b", "ok", cap + "b"), ("c", "ok", cap),
               ("d", "missing", ""), ("e", "ok", cap + "e")]
        (tmp_path / "articles.jsonl").write_text("".join(json.dumps(
            {"id": i, "link": f"http://x.org/{i}", "outcome": o, "capture": c}) + "\n" for i, o, c in log))
        for i in "abce":
            (tmp_path / "articles" / f"{i}.html").write_text(i)
        monkeypatch.setattr(article_text, "extract", lambda h: (
            "Redirect Notice" if h == b"e" else "T", "No" if h == b"b" else "Long enough."))
        assert article_text.main([str(tmp_path), "--min-chars", "5"]) == 0
        rows = stage._read_csv(tmp_path / "article_text.csv")
        assert {r["id"]: r["outcome"] for r in rows} == {"a": "ok", "b": "short", "c": "home", "d": "missing",
                                                               "e": "redirect"}
        assert [r["text"] for r in rows if r["text"]] == ["T. Long enough."]


class TestSemeval2026:
    @pytest.fixture
    def argv(self, tmp_path):
        d = tmp_path / "scratch" / "semeval-2026" / "dev"
        d.mkdir(parents=True)
        # a label field that cannot be read as a story: staging must not touch it
        (d / "dev_track_a.jsonl").write_text("".join(json.dumps(
            {"anchor_text": a, "text_a": b, "text_b": c, "text_a_is_closer": True}) + "\n"
            for a, b, c in (("One. Two.", "A\n\nstory.", "Other."), ("A story.", "Third.", "One. Two."))))
        (tmp_path / "durable").mkdir()
        return ["stage.py", "semeval-2026", "--split", "dev", "--durable-root", str(tmp_path / "durable"),
                "--scratch-root", str(tmp_path / "scratch")]

    def test_a_recurring_story_is_staged_once_under_one_id(self, argv, tmp_path, monkeypatch):
        (tmp_path / "durable" / "HELDOUT").touch()
        monkeypatch.setattr(sys, "argv", argv)
        assert stage.main() == 0
        inputs = tmp_path / "durable" / "semeval-2026" / "inputs"
        caps, triples = stage._read_csv(inputs / "captions.csv"), stage._read_csv(inputs / "triples.csv")
        assert [c["caption"] for c in caps] == ["One. Two.", "A story.", "Other.", "Third."]
        assert triples[0]["a"] == triples[1]["anchor"] and triples[0]["anchor"] == triples[1]["b"]
        assert {v for t in triples for k, v in t.items() if k != "triple"} == {c["stimulus_id"] for c in caps}
        assert set(triples[0]) == {"triple", "anchor", "a", "b"}

    def test_it_needs_a_split_and_a_marked_root(self, argv, monkeypatch):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit, match="held out"):
            stage.main()
        monkeypatch.setattr(sys, "argv", [a for a in argv if a not in ("--split", "dev")])
        with pytest.raises(SystemExit, match="needs --split"):
            stage.main()


class TestThingsStills:
    def _tree(self, tmp_path, names):
        root = tmp_path / "scratch" / "things" / "reference_images"
        root.mkdir(parents=True)
        for n in names:
            (root / n).write_bytes(b"")
        return root

    def test_one_still_per_concept_keyed_by_concept(self, tmp_path, monkeypatch):
        monkeypatch.setattr(stage, "THINGS_N_CONCEPTS", 3)
        self._tree(tmp_path, ["aardvark_01b.jpg", "air_pump_01s.jpg", "bib_01n.jpg"])
        rows = stage.still_rows("things", _args(tmp_path))
        assert [r["stimulus_id"] for r in rows] == ["ext-things-aardvark", "ext-things-air-pump", "ext-things-bib"]
        assert {r["split"] for r in rows} == {"reference"}

    def test_a_short_or_misnamed_set_is_refused(self, tmp_path, monkeypatch):
        monkeypatch.setattr(stage, "THINGS_N_CONCEPTS", 3)
        self._tree(tmp_path, ["aardvark_01b.jpg", "abacus_01b.jpg"])
        with pytest.raises(SystemExit, match="expected 3"):
            stage.still_rows("things", _args(tmp_path))
        (tmp_path / "scratch" / "things" / "reference_images" / "notes.png").write_bytes(b"")
        with pytest.raises(SystemExit, match="not named"):
            stage.still_rows("things", _args(tmp_path))

    def test_things_is_a_read_set_staged_into_a_marked_root(self, tmp_path):
        with pytest.raises(SystemExit, match="held out"):
            stage.check_heldout_root("things", None, tmp_path)
