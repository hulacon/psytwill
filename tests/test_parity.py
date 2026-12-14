"""Fit <-> projection parity (rule 8.1): read from cell-sidecar fields, warn-only.

What these pin: the key is read per member from each producer cell's sidecar;
a projection value no fit cell carries is a warning, ``undeclared`` when one
side lacks the field and ``differs`` when both declare it; a side that mixes
values is a warning; a video cell is checked against its own framing table's
row (not across sides); a release records the fit side at write, and
``release verify`` recomputes both sides from the families written from it.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from psytwill import parity as par
from psytwill.cli import main
from psytwill.release import build_release, write_release


@pytest.fixture(autouse=True)
def _fresh_cache():
    par.clear_cache()
    yield
    par.clear_cache()


def _cell(d: Path, model: str, *, table: str = "frames", label_window: float | None = 10.0,
          input_: dict | None = None, **fields) -> Path:
    """One producer cell: ``<model>.meta.json`` + ``<model>_<table>.csv``."""
    d.mkdir(parents=True, exist_ok=True)
    entry = {"checkpoint": "ckpt-1", "window_sec": 10.0, **fields}
    if label_window is not None:
        entry["labels"] = {"default": {"window_sec": label_window, "window_align": "centred"}}
    meta = {"schema_version": "1.4", "extractor": "aud2psy", "extractor_version": "0.17.0",
            "models": {model: entry}}
    if input_ is not None:
        meta["input"] = input_
    (d / f"{model}.meta.json").write_text(json.dumps(meta))
    csv = d / f"{model}_{table}.csv"
    csv.write_text("time,x\n0,1\n")
    return csv


def _table(path: Path, cells: list[tuple[Path, str]], **extra) -> Path:
    """A features-table sidecar naming its input cells (the parquet is never read)."""
    path.with_suffix(".meta.json").write_text(json.dumps({
        "schema_version": "1.0", "models": sorted({m for _, m in cells}),
        "inputs": [{"path": str(c), "models": {m: {}}} for c, m in cells], **extra}))
    return path


def _manifest(tmp: Path, block: str, members: list[str], inputs: list[Path]) -> Path:
    np.savez(tmp / f"{block}.npz", w=np.arange(3.0))
    p = tmp / f"{block}.json"
    p.write_text(json.dumps({"block": block, "k": 2, "members": members, "weights": f"{block}.npz",
                             "psytwill_version": "test", "inputs": [str(i) for i in inputs]}))
    return p


def test_member_model_and_cell_sidecar_rules(tmp_path):
    assert par.member_model("faces_extent") == "faces" and par.member_model("clap") == "clap"
    # never a prefix guess: a table without speech_rate does not feed it its `speech` cells
    t = _table(tmp_path / "t.parquet", [(_cell(tmp_path / "s", "speech"), "speech")])
    assert par.table_cells(t, ["speech_rate"]) == []
    assert [c[2] for c in par.table_cells(t, ["speech", "speech_rate"])] == [("speech",)]
    s = par.side_summary([("A", t, ["speech", "speech_rate"])])
    assert [(u["member"], u["why"]) for u in s["unread"]] == [
        ("speech_rate", "no cell in these tables records its model 'speech_rate'")]
    # family rule: <base>.meta.json beside <base>_<table>.csv
    csv = _cell(tmp_path / "u1", "clap")
    assert par.cell_sidecar(csv, "clap") == tmp_path / "u1" / "clap.meta.json"
    # prefix rule: transcript_<model>_words.csv -> transcript_<model>.meta.json
    d = tmp_path / "u2"
    d.mkdir()
    (d / "transcript_gpt2.meta.json").write_text(json.dumps({"models": {"gpt2": {"checkpoint": "gpt2"}}}))
    (d / "transcript_gpt2_words.csv").write_text("x\n1\n")
    assert par.cell_sidecar(d / "transcript_gpt2_words.csv", "gpt2") == d / "transcript_gpt2.meta.json"


def test_cell_key_reads_fields_and_absent_is_none():
    k = par.cell_key({"models": {"m": {"checkpoint": "c", "preprocessing": {"b": 1, "a": 2},
                                       "labels": {"default": {"window_align": "centred"}}}},
                      "input": {"framing": {"stage0": "framing table", "stage0_version": "1"}}}, "m",
                     layout="per_recording")
    assert k["checkpoint"] == "c" and k["preprocessing"] == {"a": 2, "b": 1}
    assert k["label_window_align"] == "centred" and k["label_window_sec"] is None
    assert k["stage0"] == "framing table" and k["stage0_version"] == "1" and k["layout"] == "per_recording"
    assert set(k) == set(par.PARITY_FIELDS)


def test_same_cells_no_warning_and_two_kinds(tmp_path):
    fit_t = _table(tmp_path / "fit.parquet", [(_cell(tmp_path / f"f{i}", "clap"), "clap") for i in range(3)])
    fit = par.side_summary([("A", fit_t, ["clap"])])
    assert fit["n_cells"] == 3
    assert fit["keys"]["A"]["clap"]["checkpoint"] == {'"ckpt-1"': 3}
    same = _table(tmp_path / "same.parquet", [(_cell(tmp_path / "p0", "clap"), "clap")])
    assert par.compare(fit["keys"], par.side_summary([("A", same, ["clap"])])) == []
    # a different checkpoint (both declare it) and a missing window label (one side lacks it)
    other = _table(tmp_path / "other.parquet",
                   [(_cell(tmp_path / "p1", "clap", checkpoint="ckpt-2", label_window=None), "clap")])
    ws = {w["field"]: w for w in par.compare(fit["keys"], par.side_summary([("A", other, ["clap"])]))}
    assert ws["checkpoint"]["kind"] == "differs"
    assert ws["checkpoint"]["projection"] == [["ckpt-2", 1]] and ws["checkpoint"]["fit"] == [["ckpt-1", 3]]
    assert ws["label_window_sec"]["kind"] == ws["label_window_align"]["kind"] == "undeclared"
    assert set(ws) == {"checkpoint", "label_window_sec", "label_window_align"}
    assert "other.parquet" in par.describe(ws["checkpoint"])
    # the reverse record gap: the fit side lacks a field the projection declares
    nolab = _table(tmp_path / "nolab.parquet", [(_cell(tmp_path / "f9", "clap", label_window=None), "clap")])
    fit2 = par.side_summary([("A", nolab, ["clap"])])
    ws2 = {w["field"]: w for w in par.compare(fit2["keys"], par.side_summary([("A", same, ["clap"])]))}
    assert ws2["label_window_sec"]["kind"] == "undeclared"


def test_within_side_mix_and_layout(tmp_path):
    t = _table(tmp_path / "t.parquet", [(_cell(tmp_path / "a", "clap"), "clap"),
                                        (_cell(tmp_path / "b", "clap", window_sec=5.0), "clap")],
               segments={"dir": "x", "files": {}})
    s = par.side_summary([("A", t, ["clap"])])
    assert s["keys"]["A"]["clap"]["layout"] == {'"packed"': 2}
    ws = par.within_warnings(s, "within_fit")
    assert [(w["field"], w["kind"]) for w in ws] == [("window_sec", "differs")]
    # a packed fit read against a per-recording projection: a layout difference
    p = _table(tmp_path / "p.parquet", [(_cell(tmp_path / "c", "clap"), "clap")])
    lw = [w for w in par.compare(s["keys"], par.side_summary([("A", p, ["clap"])])) if w["field"] == "layout"]
    assert lw and lw[0]["kind"] == "differs"


def test_unreadable_cells_are_warnings_not_errors(tmp_path):
    t = tmp_path / "nometa.parquet"  # a features table with no sidecar
    s = par.side_summary([("A", t, ["clap"])])
    assert s["n_cells"] == 0 and s["unread"][0]["member"] == "clap"
    d = tmp_path / "u"
    d.mkdir()
    (d / "clap.meta.json").write_text(json.dumps({"models": {"other": {}}}))
    (d / "clap_frames.csv").write_text("x\n")
    s2 = par.side_summary([("A", _table(tmp_path / "t.parquet", [(d / "clap_frames.csv", "clap")]), ["clap"])])
    assert s2["unread"] == [{"block": "A", "member": "clap", "why": "the sidecar does not record the model",
                             "n_cells": 1}]
    assert par.unread_warnings(s2, "fit")[0]["kind"] == "undeclared"


def _framing_table(tmp_path, rows):
    p = tmp_path / "framing_table.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def _video_input(path, table, crop=(0, 0, 60, 60), wh=(640, 480), sar=1.0):
    return {"type": "video", "path": str(path),
            "framing": {"frame_source": "raw decode", "stage0": "framing table", "stage0_version": "1",
                        "crop": dict(zip(("left", "right", "top", "bottom"), crop)), "stored_wh": list(wh),
                        "pixel_aspect": sar, "framing_table": str(table), "framing_table_sha256": "abc"}}


def test_box_is_checked_against_its_own_table(tmp_path):
    v = tmp_path / "clip.mkv"
    v.write_bytes(b"")
    table = _framing_table(tmp_path, [{"path": str(v), "crop_left": 0, "crop_right": 0, "crop_top": 60,
                                       "crop_bottom": 60, "width": 640, "height": 480, "sar": 1.0, "error": ""}])
    assert par.box_check({"input": _video_input(v, table)}) is None
    kind, why = par.box_check({"input": _video_input(v, table, crop=(0, 0, 0, 0))})
    assert kind == "differs" and "crop_top 0 vs 60" in why
    assert par.box_check({"input": _video_input(v, tmp_path / "gone.csv")})[0] == "undeclared"
    assert par.box_check({"input": _video_input(tmp_path / "other.mkv", table)})[0] == "undeclared"
    # a still and a non-video cell have no box to check; a video without stage 0 is undeclared
    assert par.box_check({"input": {"type": "image", "framing": {"frame_source": "still image"}}}) is None
    assert par.box_check({"input": {"type": "audio"}}) is None
    # an audio producer reading a film's sound track has no box; a viz2psy video cell without stage 0 does
    assert par.box_check({"extractor": "aud2psy", "input": {"type": "video", "path": str(v)}}) is None
    assert par.box_check({"extractor": "viz2psy", "input": {"type": "video", "path": str(v)}}) == (
        "undeclared", "no stage 0 recorded")
    # in a side summary, a bad box is a `box` warning for every member the cell feeds
    csv = _cell(tmp_path / "cell", "dinov2", input_=_video_input(v, table, crop=(0, 0, 0, 0)))
    s = par.side_summary([("V", _table(tmp_path / "t.parquet", [(csv, "dinov2")]), ["dinov2"])])
    bw = par.box_warnings(s, "fit")
    assert [(w["kind"], w["member"], w["n_cells"]) for w in bw] == [("differs", "dinov2", 1)]
    assert s["box_checked"] == {"V.dinov2": 1}


def test_video_set_boxes(tmp_path):
    a, b = tmp_path / "a.mkv", tmp_path / "b.mkv"
    row = {"crop_left": 0, "crop_right": 0, "crop_top": 0, "crop_bottom": 0, "width": 320, "height": 240,
           "sar": 1.0, "error": ""}
    table = _framing_table(tmp_path, [{"path": str(a), **row}, {"path": str(b), **row}])
    rec = {"crop": {"left": 0, "right": 0, "top": 0, "bottom": 0}, "stored_wh": [320, 240], "pixel_aspect": 1.0}
    inp = {"type": "video_set", "framing": {"frame_source": "raw decode", "stage0": "framing table",
                                            "stage0_version": "1", "framing_table": str(table)},
           "videos": [{"path": str(a), **rec}, {"path": str(b), **rec, "stored_wh": [640, 480]}]}
    kind, why = par.box_check({"input": inp})
    assert kind == "differs" and why.startswith("b.mkv")


def _release_dir(tmp_path, *, fit_kw=None):
    fit_t = _table(tmp_path / "fit.parquet", [(_cell(tmp_path / "fit" / f"u{i}", "clap", **(fit_kw or {})), "clap")
                                              for i in range(2)])
    m = _manifest(tmp_path, "A", ["clap"], [fit_t])
    return m


def test_release_records_fit_side_and_verify_reads_families(tmp_path, capsys):
    m = _release_dir(tmp_path)
    rel = build_release(name="sp", version="0.3.0", blocks=[m])
    assert rel["release_schema_version"] == "1.10"
    assert rel["parity"]["n_fit_cells"] == 2 and rel["parity"]["warnings"] == []
    assert rel["parity"]["fit"]["A"]["clap"]["checkpoint"] == {'"ckpt-1"': 2}
    assert build_release(name="sp", version="0.3.0", blocks=[m], parity=False)["parity"] is None
    path = write_release(rel, tmp_path / "releases")
    # a family written from this release, reading a cell with another checkpoint
    proj_t = _table(tmp_path / "proj.parquet", [(_cell(tmp_path / "store" / "u", "clap", checkpoint="ckpt-2"),
                                                 "clap")])
    from psytwill.relate import sha256_file

    fam = tmp_path / "store" / "set1" / "psytwill_space.meta.json"
    fam.parent.mkdir(parents=True)
    fam.write_text(json.dumps({"extractor": "psytwill", "input": {
        "type": "psytwill-space release projection", "release": str(path), "release_sha256": sha256_file(path),
        "release_name": "sp", "release_version": "0.3.0",
        "grains": {"base": {"block": "A", "features": [str(proj_t)], "members_absent": []}}}}))
    # a family of another release is ignored
    other = tmp_path / "store" / "set2" / "psytwill_space.meta.json"
    other.parent.mkdir(parents=True)
    other.write_text(json.dumps({"input": {"type": "psytwill-space release projection", "release_sha256": "x",
                                           "release_name": "sp", "release_version": "0.2.1", "grains": {}}}))
    capsys.readouterr()
    table = tmp_path / "parity.csv"
    assert main(["space", "release", "verify", str(path), "--families", str(tmp_path / "store"),
                 "--parity-table", str(table)]) == 0
    out = capsys.readouterr().out
    assert "1 family(ies)" in out
    assert "WARN differs [fit_vs_projection] A.clap checkpoint" in out
    t = pd.read_csv(table)
    assert list(t["field"]) == ["checkpoint"] and t["family"].iloc[0] == str(fam)
    # a fit cell changed after the release: a since_write warning
    _cell(tmp_path / "fit" / "u0", "clap", window_sec=3.0)
    par.clear_cache()
    assert main(["space", "release", "verify", str(path), "--no-parity"]) == 0
    assert "parity" not in capsys.readouterr().out
    assert main(["space", "release", "verify", str(path)]) == 0
    out = capsys.readouterr().out
    assert "[since_write] A.clap window_sec" in out and "[within_fit] A.clap window_sec" in out


def test_cli_write_prints_parity(tmp_path, capsys):
    m = _release_dir(tmp_path, fit_kw={"checkpoint": None})
    assert main(["space", "release", "write", "--name", "sp", "--version", "0.3.0", "--blocks", str(m),
                 "-o", str(tmp_path / "rel")]) == 0
    out = capsys.readouterr().out
    assert "parity (fit side at write): 2 fit cells; 0 warning(s)" in out
