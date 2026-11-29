"""media: file resolution and the viewer transcript CSVs (render legs that
need Pillow/ffmpeg are exercised only where the dependency is present)."""

import pandas as pd
import pytest

from psytwill.exceptions import InputError
from psytwill.media import (
    _lookup,
    _write_transcript,
    media_map_from_registry,
    media_map_from_tsv,
    render_run_media,
)


def test_media_map_from_tsv_and_lookup(tmp_path):
    tsv = tmp_path / "map.tsv"
    pd.DataFrame([
        {"stimulus_id": "imgA", "file": "images/a.png", "voice": None},
        {"stimulus_id": "cabin", "file": "audio/cabin_nova.mp3", "voice": "nova"},
    ]).to_csv(tsv, sep="\t", index=False)
    m = media_map_from_tsv(tsv)
    assert _lookup(m, "imgA", None).name == "a.png"
    assert _lookup(m, "imgA", "nova").name == "a.png"  # voiceless fallback
    assert _lookup(m, "cabin", "nova").name == "cabin_nova.mp3"
    assert _lookup(m, "cabin", "echo") is None
    with pytest.raises(InputError, match="not a media map"):
        bad = tmp_path / "bad.tsv"
        pd.DataFrame([{"x": 1}]).to_csv(bad, sep="\t", index=False)
        media_map_from_tsv(bad)


def test_media_map_from_registry(tmp_path):
    reg = tmp_path / "reg"
    reg.mkdir()
    pd.DataFrame({"stimulus_id": ["s1"], "image_file": ["images/s1.png"],
                  "mmmId": [1]}).to_csv(reg / "shared1000.tsv", sep="\t",
                                        index=False)
    pd.DataFrame({"stimulus_id": ["cabin"],
                  "audio_file_nova": ["audio/nova/cabin.mp3"],
                  "audio_file_echo": ["audio/echo/cabin.mp3"]}).to_csv(
        reg / "twp1000.tsv", sep="\t", index=False)
    m = media_map_from_registry(reg, tmp_path / "stimuli")
    assert m[("s1", None)].parts[-3:] == ("shared1000", "images", "s1.png")
    assert m[("cabin", "nova")].parts[-2:] == ("nova", "cabin.mp3")
    assert "twp1000" in m[("cabin", "nova")].parts


def test_write_transcript(tmp_path):
    audio = [{"sid": "river", "onset": 13.0, "dur": 0.6},
             {"sid": "cabin", "onset": 9.0, "dur": 0.6}]
    _write_transcript(tmp_path, audio, "some-run")
    words = pd.read_csv(tmp_path / "transcribe_transcript_words.csv")
    assert words["word"].tolist() == ["cabin", "river"]  # onset order
    assert words["chunk_idx"].tolist() == [0, 1]
    chunks = pd.read_csv(tmp_path / "transcribe_transcript.csv")
    assert chunks["transcribe_text"].tolist() == ["cabin", "river"]


def test_render_frames_with_pillow(tmp_path):
    PIL = pytest.importorskip("PIL")
    from PIL import Image

    img = tmp_path / "a.png"
    Image.new("RGB", (8, 8), (255, 0, 0)).save(img)
    pres = pd.DataFrame([{"_sid": "imgA", "_voice": None, "_onset": 0.5,
                          "_dur": 1.0}])
    media = {("imgA", None): img}
    out = render_run_media(tmp_path / "run", pres, media, run_end=2.0,
                           window=0.5, screen=(64, 40), scale=1.0)
    assert out["image_items"] == 1 and out["unmapped"] == 0
    frames = sorted((tmp_path / "run" / "frames").glob("frame_*.jpg"))
    assert len(frames) == out["frames"] == 5  # 0.0..2.0 inclusive


def test_mux_audio_decodes_same_named_files_separately(tmp_path, monkeypatch):
    """male/dog.wav and female/dog.wav are two sources, not one cached decode."""
    import subprocess
    import sys
    import types
    from pathlib import Path

    import numpy as np

    from psytwill import media

    level = {}
    decoded_from = []

    def fake_run(cmd, check):
        if "-ar" in cmd:  # a source decode: remember which file fed which wav
            src, wav = cmd[cmd.index("-i") + 1], cmd[-1]
            decoded_from.append(src)
            level[wav] = 1.0 if "male" in src and "female" not in src else 0.0
            Path(wav).touch()
        return subprocess.CompletedProcess(cmd, 0)

    def fake_read(path, dtype, always_2d):
        return np.full((10, 2), level[str(path)], dtype=np.float32), media.AUDIO_SR

    monkeypatch.setitem(sys.modules, "soundfile",
                        types.SimpleNamespace(read=fake_read, write=lambda *a, **k: None))
    monkeypatch.setattr(media.shutil, "which", lambda _: "ffmpeg")
    monkeypatch.setattr(media.subprocess, "run", fake_run)
    files = {v: tmp_path / v / "dog.wav" for v in ("male", "female")}
    audio = [{"sid": "dog", "voice": v, "onset": float(i), "dur": 0.3, "file": files[v], "kind": "audio"}
             for i, v in enumerate(("male", "female"))]
    media._mux_audio(tmp_path / "run", audio, run_end=2.0)
    assert sorted(decoded_from) == sorted(str(f) for f in files.values())


@pytest.mark.parametrize("onset, n", [(1.5, 3 * 48000), (-0.5, 48000)])
def test_mux_audio_clips_items_that_run_past_either_end(tmp_path, monkeypatch, onset, n):
    """An item whose audio runs past run_end + 1 s, or starts before 0, is clipped."""
    import subprocess
    import sys
    import types
    from pathlib import Path

    import numpy as np

    from psytwill import media

    written = {}

    def fake_run(cmd, check):
        Path(cmd[-1]).touch()
        return subprocess.CompletedProcess(cmd, 0)

    def fake_read(path, dtype, always_2d):
        return np.full((n, 2), 0.25, dtype=np.float32), media.AUDIO_SR

    def fake_write(path, data, sr):
        written["mix"] = data

    monkeypatch.setitem(sys.modules, "soundfile",
                        types.SimpleNamespace(read=fake_read, write=fake_write))
    monkeypatch.setattr(media.shutil, "which", lambda _: "ffmpeg")
    monkeypatch.setattr(media.subprocess, "run", fake_run)
    audio = [{"sid": "w", "voice": None, "onset": onset, "dur": 0.5,
              "file": tmp_path / "w.wav", "kind": "audio"}]
    media._mux_audio(tmp_path / "run", audio, run_end=1.0)
    mix = written["mix"]
    assert len(mix) == 2 * media.AUDIO_SR
    if onset < 0:  # the half second before 0 is dropped, the rest starts at 0
        assert mix[0, 0] == 0.25 and mix[int(0.5 * media.AUDIO_SR), 0] == 0.0
    else:
        assert mix[-1, 0] == 0.25 and mix[0, 0] == 0.0


def test_media_maps_keep_ids_that_look_like_missing_values(tmp_path):
    tsv = tmp_path / "map.tsv"
    tsv.write_text("stimulus_id\tfile\tvoice\nNA\ta.png\t\nnone\tb.mp3\tnova\n")
    m = media_map_from_tsv(tsv)
    assert set(m) == {("NA", None), ("none", "nova")}
    reg = tmp_path / "reg"
    reg.mkdir()
    (reg / "twp1000.tsv").write_text("stimulus_id\taudio_file_nova\nnull\taudio/null.mp3\n")
    assert set(media_map_from_registry(reg, tmp_path / "stimuli")) == {("null", "nova")}
