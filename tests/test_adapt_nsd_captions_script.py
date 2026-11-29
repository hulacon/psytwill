"""Offline checks on scripts/fitcorpus/adapt_nsd_captions.py (synthetic tables only)."""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("pyarrow")

_SPEC = importlib.util.spec_from_file_location(
    "fitcorpus_adapt_nsd_captions",
    Path(__file__).parents[1] / "scripts" / "fitcorpus" / "adapt_nsd_captions.py")
adapt = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(adapt)


def _inputs(tmp_path):
    """Three images (0-based nsdId 0..2), two captions each, in a durable root."""
    info = tmp_path / "stim_info.csv"
    pd.DataFrame({"nsdId": [0, 1, 2], "cocoId": [11, 22, 33],
                  "cocoSplit": ["train2017", "val2017", "train2017"]}).to_csv(info)
    caps = tmp_path / "durable" / "coco-captions"
    caps.mkdir(parents=True)
    anns = {"train2017": [11, 33], "val2017": [22]}
    k = 0
    for split, ids in anns.items():
        rows = []
        for img in ids:
            for j in range(2):
                k += 1
                rows.append({"image_id": img, "id": k, "caption": f" caption {j} of {img} "})
        (caps / f"captions_{split}.json").write_text(json.dumps({"annotations": rows}))
    return info


def _argv(tmp_path, info, *extra):
    return ["--durable-root", str(tmp_path / "durable"), "--nsd-stim-info", str(info), *extra]


def test_a_registry_nsd_id_outside_the_join_is_a_clear_error(tmp_path):
    info = _inputs(tmp_path)
    reg = tmp_path / "registry.tsv"
    pd.DataFrame({"nsdId": [1, 4], "cocoId": [11, 99]}).to_csv(reg, sep="\t", index=False)
    with pytest.raises(SystemExit, match="nsdId"):
        adapt.main(_argv(tmp_path, info, "--check-registry", str(reg)))


def test_an_interrupted_write_leaves_no_table(tmp_path, monkeypatch):
    info = _inputs(tmp_path)

    def dies(self, path, **kw):
        Path(path).write_bytes(b"PAR1")  # a torn parquet
        raise KeyboardInterrupt

    monkeypatch.setattr(pd.DataFrame, "to_parquet", dies)
    with pytest.raises(KeyboardInterrupt):
        adapt.main(_argv(tmp_path, info))
    assert not (tmp_path / "durable" / "nsd" / "inputs" / "coco_captions.parquet").exists()


def test_writes_the_table_and_its_sidecar(tmp_path):
    info = _inputs(tmp_path)
    assert adapt.main(_argv(tmp_path, info)) == 0
    out = tmp_path / "durable" / "nsd" / "inputs" / "coco_captions.parquet"
    df = pd.read_parquet(out)
    assert sorted(df.nsd_id.unique()) == [1, 2, 3] and len(df) == 6
    assert json.loads(out.with_suffix(".meta.json").read_text())["n_captions"] == 6
    assert not list(out.parent.glob("*.part"))
