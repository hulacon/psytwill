"""Offline checks on scripts/fitcorpus/draw.py."""

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "fitcorpus_draw", Path(__file__).parents[1] / "scripts" / "fitcorpus" / "draw.py")
draw = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(draw)


def test_allocation_sums_and_respects_the_pool():
    got = draw.allocate({"a": 50, "b": 30, "c": 20}, {"a": 100, "b": 10, "c": 100, "d": 100}, 100)
    assert sum(got.values()) == 100
    assert got["b"] == 10 and got["d"] == 0  # b is capped; d is not in the fit set
    assert got["a"] > got["c"]


def test_allocation_refuses_a_pool_too_small():
    with pytest.raises(SystemExit, match="5 eligible"):
        draw.allocate({"a": 1}, {"a": 5}, 6)


def test_draws_are_disjoint_full_and_seeded():
    pool = {i: ("x",) if i % 3 else ("y",) for i in range(1000)}
    a, b = draw.stratified_draws(pool, {("x",): 1, ("y",): 1}, 101, 2, seed=0)
    assert len(a) == len(b) == 101 and not set(a) & set(b)
    assert abs(sum(pool[i] == ("y",) for i in a) - 50) <= 1
    assert [a, b] == draw.stratified_draws(pool, {("x",): 1, ("y",): 1}, 101, 2, seed=0)
    assert [a, b] != draw.stratified_draws(pool, {("x",): 1, ("y",): 1}, 101, 2, seed=1)


@pytest.fixture
def coco(tmp_path):
    rng = np.random.default_rng(0)
    cats = [{"id": 1, "supercategory": "person"}, {"id": 2, "supercategory": "animal"}]
    n = 0
    for split, size in (("train2017", 900), ("val2017", 100)):
        ims, anns = [], []
        for _ in range(size):
            n += 1
            ims.append({"id": n, "width": 640, "height": 480})
            if n == 1000:  # the one image with crowd annotations only
                anns.append({"image_id": n, "category_id": 1, "iscrowd": 1})
                continue
            anns.append({"image_id": n, "category_id": 1 + int(rng.random() < .4), "iscrowd": 0})
        (tmp_path / f"instances_{split}.json").write_text(
            json.dumps({"categories": cats, "images": ims, "annotations": anns}))
    (tmp_path / "fit.txt").write_text("\n".join(map(str, range(1, 401))))
    return ["coco", "--instances", str(tmp_path), "--fit-ids", str(tmp_path / "fit.txt"), "--out",
            str(tmp_path / "out"), "--n", "100"]


def test_coco_draws_are_outside_the_fit_set_and_pinned(coco, tmp_path):
    assert draw.main(coco) == 0
    rows = list(csv.DictReader(open(tmp_path / "out" / "coco.csv")))
    ids = [int(r["coco_id"]) for r in rows]
    assert len(set(ids)) == 200 and min(ids) > 400 and 1000 not in ids
    rec = json.loads((tmp_path / "out" / "coco.json").read_text())
    assert rec["max_abs_prevalence_diff"] <= .02 and rec["seed"] == 0
    assert rec["table_sha256"] == draw.sha256(tmp_path / "out" / "coco.csv")
    with pytest.raises(SystemExit, match="never overwritten"):
        draw.main(coco)


def test_a_draw_off_the_fit_distribution_is_not_written(coco, tmp_path):
    with pytest.raises(SystemExit, match="misses the tolerance"):
        draw.main([*coco, "--tolerance", "-1"])
    assert not (tmp_path / "out").exists()


def _table(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def match(tmp_path):
    rng = np.random.default_rng(1)
    speech = lambda: 0.0 if rng.random() < .4 else rng.random()
    _table(tmp_path / "pool.csv", [{"video_id": i, "duration": 10 + 100 * rng.random(), "speech_share": speech(),
                                    "volume": "" if i == 0 else -20} for i in range(4000)])
    _table(tmp_path / "ref.csv", [{"video_id": -i, "duration": rng.normal(50, 12), "speech_share": speech(),
                                   "volume": -20} for i in range(1500)])
    return ["match", "--pool", str(tmp_path / "pool.csv"), "--reference", str(tmp_path / "ref.csv"), "--on",
            "duration:5", "--on", "speech_share:5", "--range", "duration:22:90", "--range", "volume:-60:0",
            "--n", "400", "--out", str(tmp_path / "draw.csv")]


def test_a_matched_draw_follows_the_reference_and_is_pinned(match, tmp_path):
    assert draw.main(match) == 0
    rows = list(csv.DictReader(open(tmp_path / "draw.csv")))
    d = np.array([float(r["duration"]) for r in rows])
    assert len({r["video_id"] for r in rows}) == 400 and "0" not in {r["video_id"] for r in rows}  # blank volume
    assert d.min() >= 22 and d.max() <= 90 and abs(np.median(d) - 50) < 3
    assert abs(np.mean([float(r["speech_share"]) == 0 for r in rows]) - .4) < .05
    rec = json.loads((tmp_path / "draw.csv.json").read_text())
    assert rec["max_abs_bin_diff"] <= .02 and len(rec["inputs"]) == 2
    with pytest.raises(SystemExit, match="never overwritten"):
        draw.main(match)


def test_a_draw_the_pool_cannot_match_is_refused(match, tmp_path):
    with pytest.raises(SystemExit, match="misses the tolerance"):
        draw.main([*match[:match.index("--n")], "--n", "2300", "--out", str(tmp_path / "x.csv")])
    assert not (tmp_path / "x.csv").exists()
