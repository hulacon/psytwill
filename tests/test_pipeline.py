"""build_quilt and read_scores: selection-scoped checks and argument order."""

import json

import numpy as np
import pandas as pd
import pytest

import psytwill.pipeline as pipeline
from psytwill.exceptions import InputError, SpaceError
from psytwill.pipeline import build_quilt


def _scores(path, clip_ckpt, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"stimulus_id": [f"s{i:02d}" for i in range(4)],
                       **{f"clip_{i:03d}": rng.normal(size=4) for i in range(3)},
                       **{f"minilm_{i:03d}": rng.normal(size=4) for i in range(3)}})
    df.to_csv(path, index=False)
    path.with_suffix(".meta.json").write_text(json.dumps({
        "schema_version": "1.0", "extractor": "viz2psy", "extractor_version": "0.7.0",
        "models": {"clip": {"checkpoint": clip_ckpt}, "minilm": {"checkpoint": "minilm-v2"}}}))
    return path


def test_a_checkpoint_clash_in_an_unselected_space_does_not_refuse(tmp_path):
    a = _scores(tmp_path / "a.csv", "ViT-B-32/one")
    b = _scores(tmp_path / "b.csv", "ViT-B-32/two", seed=1)
    out = build_quilt(a, b, tmp_path / "out", spaces={"minilm": None})
    assert list(out["matrix_files"]) == ["minilm__cosine"]
    with pytest.raises(SpaceError, match="Checkpoint mismatch for clip"):
        build_quilt(a, b, tmp_path / "out2", spaces={"clip": None})


def test_diagonal_without_cross_is_refused_before_any_matrix_is_computed(tmp_path, monkeypatch):
    a = _scores(tmp_path / "a.csv", "ViT-B-32/one")

    def boom(*args, **kwargs):
        raise AssertionError("computed a matrix before validating the arguments")

    monkeypatch.setattr(pipeline, "compute_matrix", boom)
    with pytest.raises(InputError, match="--diagonal requires two inputs"):
        build_quilt(a, None, tmp_path / "out", diagonal=True)
