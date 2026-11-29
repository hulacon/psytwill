"""Upstream sidecar ingestion: malformed shapes fail as InputError."""

import json

import pytest

from psytwill.exceptions import InputError
from psytwill.sidecar import load_sidecar, model_checkpoint, model_nulls


@pytest.mark.parametrize("body", ["[1, 2]", '"text"', '{"models": null}', '{"models": [1]}'])
def test_a_malformed_sidecar_is_an_input_error(tmp_path, body):
    csv = tmp_path / "scores.csv"
    csv.write_text("stimulus_id,a_000,a_001\ns01,1,2\n")
    csv.with_suffix(".meta.json").write_text(body)
    with pytest.raises(InputError, match="scores.meta.json"):
        load_sidecar(csv)


def test_a_sidecar_without_models_still_loads(tmp_path):
    csv = tmp_path / "scores.csv"
    csv.with_suffix(".meta.json").write_text(json.dumps({"schema_version": "1.0"}))
    meta = load_sidecar(csv)
    assert model_checkpoint(meta, "a") is None and model_nulls(meta, "a") is None
