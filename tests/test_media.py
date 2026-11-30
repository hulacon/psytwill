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
    assert len(frames) == out["frames"] == 4  # one per bin: ceil(2.0 / 0.5)


def _shown(run_dir):
    """frame stamp -> True where the frame shows the (red) image."""
    from PIL import Image

    out = {}
    for f in sorted((run_dir / "frames").glob("frame_*.jpg")):
        r, g, _ = Image.open(f).convert("RGB").getpixel((32, 20))
        out[f.stem.removeprefix("frame_")] = r > 200 and g < 60
    return out


def test_frames_show_the_image_compose_puts_on_each_bin(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image

    from psytwill.compose import build_composed

    red, blue = tmp_path / "red.png", tmp_path / "blue.png"
    Image.new("RGB", (8, 8), (255, 0, 0)).save(red)
    Image.new("RGB", (8, 8), (0, 0, 255)).save(blue)
    # an off-grid image [0.2, 1.2): compose keeps bins 0.0 (60 %) and 0.5,
    # not 1.0 (40 %); a short image in bin 1.5 loses it to a later, longer one
    rows = [{"onset": 0.2, "duration": 1.0, "stimulus_id": "imgA"},
            {"onset": 1.5, "duration": 0.1, "stimulus_id": "imgB"},
            {"onset": 1.8, "duration": 0.2, "stimulus_id": "imgA"}]
    pres = pd.DataFrame([{"_sid": r["stimulus_id"], "_voice": None, "_onset": r["onset"],
                          "_dur": r["duration"]} for r in rows])
    media = {("imgA", None): red, ("imgB", None): blue}
    out = render_run_media(tmp_path / "run", pres, media, run_end=2.0,
                           window=0.5, screen=(64, 40), scale=1.0)
    shown = _shown(tmp_path / "run")
    assert out["frames"] == len(shown) == 4
    assert shown == {"0.000": True, "0.500": True, "1.000": False, "1.500": True}

    # the same run through compose: the image bins are the ones the frames show
    ev = tmp_path / "sub-01_ses-01_task-T_run-01_events.tsv"
    pd.DataFrame(rows).to_csv(ev, sep="\t", index=False)
    store = tmp_path / "img.parquet"
    pd.DataFrame([{"stimulus_id": s, "voice": None, "time": None, "onset": None, "offset": None,
                   "chunk_idx": None, "word_idx": None, "modality": "visual",
                   "extractor": "viz2psy", "extractor_version": None, "model": "m",
                   "feature": "m_000", "value": 1.0, "value_str": None}
                  for s in ("imgA", "imgB")]).to_parquet(store, index=False)
    build_composed([ev], [store], tmp_path / "root", window=0.5, sparse=True)
    t = pd.read_parquet(tmp_path / "root" / "features" / "movies_frames_features.parquet")
    assert dict(zip(t["time"], t["source_stimulus_id"])) == {0.0: "imgA", 0.5: "imgA", 1.5: "imgA"}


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


def test_frames_are_the_bytes_a_per_frame_encode_writes(tmp_path):
    """Frames written from one encode per display equal a fresh encode of each
    frame's canvas, byte for byte: fixation, a noise image shown over several
    bins and again later, and a second image."""
    pytest.importorskip("PIL")
    import numpy as np
    from PIL import Image, ImageDraw

    rng = np.random.default_rng(0)
    files = []
    for name in ("a.png", "b.jpg"):
        p = tmp_path / name
        Image.fromarray(rng.integers(0, 255, (24, 20, 3), dtype=np.uint8)).save(p)
        files.append(p)
    rows = [(0.5, 1.5, "a"), (3.0, 1.0, "b"), (5.0, 2.0, "a")]
    pres = pd.DataFrame([{"_sid": s, "_voice": None, "_onset": on, "_dur": d} for on, d, s in rows])
    media = {("a", None): files[0], ("b", None): files[1]}
    W, H, frac, bg = 64, 40, 0.6, 191
    out = render_run_media(tmp_path / "run", pres, media, run_end=8.0, window=0.5,
                           screen=(W, H), image_frac=frac, bg_gray=bg, scale=1.0)
    assert out["frames"] == 16

    # the earlier implementation's canvas for each frame, encoded per frame
    img_px, fix_px = int(frac * H), max(2, int(0.01 * H))
    fixation = Image.new("RGB", (W, H), (bg,) * 3)
    ImageDraw.Draw(fixation).ellipse([(W - fix_px) // 2, (H - fix_px) // 2,
                                      (W + fix_px) // 2, (H + fix_px) // 2], fill=(0, 0, 0))

    def canvas(f):
        c = Image.new("RGB", (W, H), (bg,) * 3)
        c.paste(Image.open(f).convert("RGB").resize((img_px, img_px), Image.LANCZOS),
                ((W - img_px) // 2, (H - img_px) // 2))
        return c

    ref = tmp_path / "ref"
    ref.mkdir()
    for b in range(16):
        t = b * 0.5
        shown = next((files[0] if s == "a" else files[1] for on, d, s in rows if on <= t < on + d), None)
        (fixation if shown is None else canvas(shown)).save(ref / f"frame_{t:.3f}.jpg", quality=85)
    got = sorted((tmp_path / "run" / "frames").glob("*.jpg"))
    assert [p.name for p in got] == sorted(p.name for p in ref.glob("*.jpg"))
    for p in got:
        assert p.read_bytes() == (ref / p.name).read_bytes(), p.name


def test_frames_close_every_source_image(tmp_path, monkeypatch):
    """Each source image is closed once its pixels are read, multi-frame files
    (animated GIF and PNG) included, which Pillow keeps open after a load: no
    handle is left to the garbage collector, no ResourceWarning, and the image
    frames are the bytes the earlier unclosed read wrote."""
    pytest.importorskip("PIL")
    import gc
    import os
    import warnings
    from pathlib import Path

    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(1)
    files = []
    for name in ("a.gif", "b.gif", "c.png"):
        frames = [Image.fromarray(rng.integers(0, 255, (24, 20, 3), dtype=np.uint8))
                  for _ in range(3)]
        p = tmp_path / name
        frames[0].save(p, save_all=True, append_images=frames[1:])
        files.append(p)
    rows = [(0.5, 1.5, "a"), (3.0, 1.0, "b"), (4.5, 1.0, "c"), (6.0, 1.0, "a")]
    pres = pd.DataFrame([{"_sid": s, "_voice": None, "_onset": on, "_dur": d} for on, d, s in rows])
    media = {(s, None): f for s, f in zip("abc", files)}
    kw = dict(run_end=8.0, window=0.5, screen=(64, 40), image_frac=0.6, bg_gray=191, scale=1.0)

    def open_sources():
        fd = Path("/proc/self/fd")
        if not fd.is_dir():
            pytest.skip("needs /proc/self/fd")
        held = set()
        for link in fd.iterdir():
            try:
                held.add(Path(os.readlink(link)))
            except OSError:
                pass
        return sorted(str(f) for f in files if f.resolve() in held)

    real_open = Image.open
    opened = []

    def tracking_open(*a, **k):
        im = real_open(*a, **k)
        opened.append(im)  # held here, so only an explicit close releases the file
        return im

    monkeypatch.setattr(Image, "open", tracking_open)
    render_run_media(tmp_path / "run", pres, media, **kw)
    assert len(opened) == 3
    assert open_sources() == []

    # and nothing is left for the collector to close, and so to warn about
    monkeypatch.setattr(Image, "open", real_open)
    opened.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        render_run_media(tmp_path / "run2", pres, media, **kw)
        gc.collect()
    assert not [w for w in caught if issubclass(w.category, ResourceWarning)]

    # the earlier implementation's image frames: the same canvas, unclosed read
    W, H, img_px = 64, 40, int(0.6 * 40)
    ref = tmp_path / "ref"
    ref.mkdir()
    for p in sorted((tmp_path / "run" / "frames").glob("*.jpg")):
        t = float(p.stem.split("_")[1])
        shown = next((media[(s, None)] for on, d, s in rows if on <= t < on + d), None)
        if shown is None:
            continue
        c = Image.new("RGB", (W, H), (191,) * 3)
        c.paste(Image.open(shown).convert("RGB").resize((img_px, img_px), Image.LANCZOS),
                ((W - img_px) // 2, (H - img_px) // 2))
        c.save(ref / p.name, quality=85)
        assert p.read_bytes() == (ref / p.name).read_bytes(), p.name
    assert len(list(ref.glob("*.jpg"))) == 9
