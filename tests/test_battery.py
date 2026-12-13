"""The clamped v0.1 battery: pins, two-sided checks, CLI verb."""

import importlib
import json

import pytest

from psytwill.battery import (
    BACKBONES,
    BATTERY,
    BATTERY_CLAMPED_ON,
    BATTERY_VERSION,
    CANDIDATES,
    EXTRACTOR_VERSIONS,
    NESTED_PREFIX_EXCEPTIONS,
    NOT_ADMITTED,
    BatteryModel,
    _validate,
    version_key,
    check_registry,
    heads_on,
    pinned_model,
    check_sidecar,
    models_seen,
    tie_groups,
    to_records,
)
from psytwill.cli import main
from psytwill.exceptions import BatteryError


class TestPins:
    def test_counts_by_extractor(self):
        by = {}
        for m in BATTERY.values():
            by[m.extractor] = by.get(m.extractor, 0) + 1
        assert by == {"viz2psy": 20, "aud2psy": 20, "word2psy": 14}
        assert len(BATTERY) == 54

    def test_every_learned_model_names_a_checkpoint(self):
        # §4.1: checkpoint REQUIRED for any model with learned weights. The
        # analytic set is closed and named here so a new learned model
        # cannot slip in with checkpoint None.
        analytic = {
            m.model for m in BATTERY.values() if m.checkpoint is None
        }
        assert analytic == {
            "gist", "llstat", "motion", "moten",
            "conversation", "egemaps", "loudness", "onsets", "pitch",
            "psychoacoustic", "rhythm", "spectral", "speech_rate", "timbre",
            "tonal",
            "interaction", "readability", "wordform",
        }

    def test_cross_modal_tie_groups(self):
        ties = tie_groups()
        assert ties["ViT-B-32/laion2b_s34b_b79k"] == ("clip", "clip_text")
        assert ties["encord-team/ebind-full"] == ("ebind", "ebind_audio", "ebind_text")
        assert ties["laion/larger_clap_music_and_speech"] == (
            "clap", "clap_text", "music_emotion", "sound_events"
        )
        assert len(ties) == 3

    def test_prefixes_unique_and_nesting_documented(self):
        prefixes = [p for m in BATTERY.values() for p in m.prefixes]
        assert len(prefixes) == len(set(prefixes)) == 55
        nested = {
            (c, p) for c in prefixes for p in prefixes
            if c != p and c.startswith(p + "_")
        }
        assert nested == set(NESTED_PREFIX_EXCEPTIONS)

    def test_validate_refuses_undocumented_nesting(self):
        bad = dict(BATTERY)
        bad["clip_probe"] = BatteryModel(
            "clip_probe", "viz2psy", "visual", "profile", 3, None
        )
        with pytest.raises(BatteryError, match="nests under 'clip'"):
            _validate(bad)

    def test_validate_refuses_duplicate_prefix(self):
        bad = dict(BATTERY)
        bad["places2"] = BatteryModel(
            "places2", "viz2psy", "visual", "profile", 3, None,
            extra_prefixes=("sunattr",),
        )
        with pytest.raises(BatteryError, match="owned by both"):
            _validate(bad)

    def test_records_export(self):
        rows = to_records()
        assert len(rows) == 54
        assert rows[0]["extractor"] == "viz2psy"
        assert all(r["battery_version"] == BATTERY_VERSION for r in rows)
        assert all(r["extractor_version"] == EXTRACTOR_VERSIONS[r["extractor"]] for r in rows)
        json.dumps(rows)  # plain types only


def _sidecar(model, checkpoint, extractor="viz2psy", **entry):
    return {
        "schema_version": "1.0",
        "extractor": extractor,
        "models": {model: {"checkpoint": checkpoint, **entry}},
    }


class TestCheckSidecar:
    def test_conforming_cell_is_clean(self):
        assert check_sidecar(_sidecar("clip", "ViT-B-32/laion2b_s34b_b79k")) == []
        assert check_sidecar(_sidecar("gist", None)) == []
        assert check_sidecar(_sidecar("gist", "None")) == []  # stringified null

    def test_checkpoint_bump_is_a_violation(self):
        out = check_sidecar(_sidecar("clip", "ViT-L-14/openai"), source="x.meta.json")
        assert len(out) == 1
        assert "x.meta.json: checkpoint_mismatch clip" in out[0]

    def test_unknown_model_is_a_violation(self):
        out = check_sidecar(_sidecar("videomae", "MCG-NJU/videomae-base"))
        assert out == [f"<sidecar>: unknown_model videomae (not in battery {BATTERY_VERSION})"]

    def test_release_coordinates_are_outside_the_clamp(self):
        # psytwill's own release families are derived from the battery, not inputs to it
        ok = {"extractor": "psytwill", "models": {"pspace_v": {"checkpoint": "psytwill-space@0.1.0:V_v0.7"}}}
        assert check_sidecar(ok) == []
        assert check_sidecar({"table": "features", "inputs": [{"path": "s/psytwill_space.csv", **ok}]}) == []
        # ...but only with a release checkpoint, and only from psytwill
        for bad in ({"extractor": "psytwill", "models": {"pspace_v": {"checkpoint": "something"}}},
                    {"extractor": "viz2psy", "models": {"pspace_v": {"checkpoint": "psytwill-space@0.1.0:V_v0.7"}}}):
            assert [line.split()[1] for line in check_sidecar(bad)] == ["unknown_model"]

    def test_extractor_and_prefix_mismatch(self):
        out = check_sidecar(
            _sidecar("places", "wideresnet18_places365", extractor="aud2psy",
                     prefixes=["places"])
        )
        kinds = sorted(line.split()[1] for line in out)
        assert kinds == ["extractor_mismatch", "prefix_mismatch"]

    def test_declared_schema_without_extractor_is_a_violation(self):
        # a §4.1 sidecar (schema_version declared) must name its extractor
        sc = _sidecar("clip", "ViT-B-32/laion2b_s34b_b79k")
        del sc["extractor"]
        out = check_sidecar(sc, source="x.meta.json")
        assert out == [
            "x.meta.json: extractor_missing clip (schema_version '1.0' declared, "
            "no extractor), pinned to viz2psy"
        ]
        sc["extractor"] = None
        assert [line.split()[1] for line in check_sidecar(sc)] == ["extractor_missing"]

    def test_legacy_input_without_sidecar_stays_exempt(self):
        # features.py records schema_version/extractor None for a CSV with no
        # sidecar: the extractor check is skipped, the checkpoint check is not
        legacy = {"path": "a/clip.csv", "extractor": None, "schema_version": None,
                  "models": {"clip": {"checkpoint": "ViT-B-32/laion2b_s34b_b79k"}}}
        group = {"table": "features", "schema_version": "1.2", "inputs": [legacy]}
        assert check_sidecar(group) == []
        no_ckpt = {**legacy, "models": {"clip": {"checkpoint": None}}}
        out = check_sidecar({"table": "features", "inputs": [no_ckpt]})
        assert [line.split()[1] for line in out] == ["checkpoint_mismatch"]
        # the same input summarised from a declared sidecar is not exempt
        declared = {**legacy, "schema_version": "1.0"}
        out = check_sidecar({"table": "features", "inputs": [declared]})
        assert [line.split()[1] for line in out] == ["extractor_missing"]

    def test_group_sidecar_shape(self):
        group = {
            "table": "features",
            "inputs": [
                {"path": "a/clip.csv", "extractor": "viz2psy",
                 "models": {"clip": {"checkpoint": "ViT-B-32/laion2b_s34b_b79k"}}},
                {"path": "a/ebind.csv", "extractor": "viz2psy",
                 "models": {"ebind": {"checkpoint": "encord-team/ebind-tiny"}}},
            ],
        }
        out = check_sidecar(group, source="g.meta.json")
        assert out == [
            "g.meta.json#a/ebind.csv: checkpoint_mismatch ebind found "
            "'encord-team/ebind-tiny', pinned 'encord-team/ebind-full'"
        ]
        assert models_seen([group]) == {"clip", "ebind"}


class TestCheckRegistry:
    def test_both_directions(self):
        live = {m.model for m in BATTERY.values() if m.extractor == "word2psy"}
        assert check_registry("word2psy", live) == (set(), set())
        live2 = (live - {"wordform"}) | {"pos_tags"}
        assert check_registry("word2psy", live2) == ({"pos_tags"}, {"wordform"})

    def test_not_admitted_model_is_accounted_for(self):
        live = {m.model for m in BATTERY.values() if m.extractor == "viz2psy"} | {"vgg19", "vitl14", *CANDIDATES}
        assert check_registry("viz2psy", live) == (set(), set())
        assert check_registry("viz2psy", live, not_admitted={}) == ({"vgg19"}, set())
        # another extractor's exclusion does not excuse it
        assert check_registry("viz2psy", live, not_admitted={"word2psy": {"vgg19": "x"}}) == ({"vgg19"}, set())

    def test_model_both_admitted_and_not_admitted_is_refused(self):
        with pytest.raises(BatteryError, match="both admitted and NOT_ADMITTED"):
            _validate(BATTERY, {"viz2psy": {"clip": "x"}})

    def test_unknown_extractor(self):
        with pytest.raises(BatteryError, match="unknown extractor"):
            check_registry("pliers", [])

    @pytest.mark.parametrize("pkg", ["viz2psy", "aud2psy", "word2psy"])
    def test_live_registry_matches_clamp(self, pkg):
        cli = pytest.importorskip(f"{pkg}.cli")
        assert check_registry(pkg, cli.MODEL_REGISTRY) == (set(), set()), (
            f"{pkg} registry drifted from battery {BATTERY_VERSION}; a new "
            "model enters via the admission test and a battery bump"
        )


class TestCli:
    def test_list_and_json(self, capsys):
        assert main(["battery"]) == 0
        text = capsys.readouterr().out
        assert "clip_text" in text and BATTERY_VERSION in text
        assert main(["battery", "--json"]) == 0
        rows = json.loads(capsys.readouterr().out)
        assert len(rows) == 54

    def test_extractor_versions_are_those_released_by_the_clamp_date(self, capsys):
        # the releases current on BATTERY_CLAMPED_ON (battery 0.8): viz2psy 0.25.0
        # is the first to ship the candidates, and none released after the clamp
        assert BATTERY_CLAMPED_ON == "2026-12-08"
        assert EXTRACTOR_VERSIONS == {"viz2psy": "0.25.0", "aud2psy": "0.24.0", "word2psy": "0.14.0"}
        assert main(["battery"]) == 0
        out = capsys.readouterr().out.splitlines()
        assert out[0].endswith("viz2psy 0.25.0, aud2psy 0.24.0, word2psy 0.14.0")
        backbone = next(line for line in out if line.startswith("backbone "))
        assert backbone.startswith("backbone vitl14 (viz2psy, 768, ViT-L-14/openai)")
        assert backbone.endswith("aesthetics, context_affect, experiential")
        assert [line.split()[1] for line in out if line.startswith("candidate ")] == list(CANDIDATES)
        assert main(["battery", "--json"]) == 0
        rows = {r["model"]: r for r in json.loads(capsys.readouterr().out)}
        assert rows["experiential"]["extractor_version"] == "0.25.0"
        assert rows["experiential"]["backbone"] == "vitl14"
        assert rows["tonal"]["extractor_version"] == "0.24.0"
        assert rows["lexical_norms_experiential"]["extractor_version"] == "0.14.0"

    def test_check_files(self, tmp_path, capsys):
        good = tmp_path / "clip.meta.json"
        good.write_text(json.dumps(_sidecar("clip", "ViT-B-32/laion2b_s34b_b79k")))
        bad = tmp_path / "ebind.meta.json"
        bad.write_text(json.dumps(_sidecar("ebind", "encord-team/ebind-tiny")))
        assert main(["battery", "--check", str(good)]) == 0
        assert "0 violations" in capsys.readouterr().out
        assert main(["battery", "--check", str(good), str(bad)]) == 1
        err = capsys.readouterr()
        assert "checkpoint_mismatch ebind" in err.out
        assert "1 violation" in err.err

    def test_require_all_names_never_seen_models(self, tmp_path, capsys):
        good = tmp_path / "clip.meta.json"
        good.write_text(json.dumps(_sidecar("clip", "ViT-B-32/laion2b_s34b_b79k")))
        assert main(["battery", "--check", str(good), "--require-all"]) == 1
        err = capsys.readouterr().err
        assert "never emitted" in err and "diarize" in err


class TestAttached:
    """Battery 0.4: attached models are pinned (group tables, sidecar checks) but in no block."""

    def test_attached_models_pass_the_clamp(self):
        for name, ckpt in (("context_affect", "ViT-L-14/openai+context_affect_v1"),
                           ("experiential", "ViT-L-14/openai+experiential_v1")):
            assert BATTERY[name].attached
            assert check_sidecar(_sidecar(name, ckpt)) == []
        assert not BATTERY["clip"].attached

    def test_attached_models_are_never_default_or_listed_members(self):
        import argparse

        from psytwill.cli import _space_members
        from psytwill.exceptions import SpaceError

        args = argparse.Namespace(members=None, block="V")
        assert _space_members(args, ["clip", "context_affect", "experiential"]) == ["clip"]
        with pytest.raises(SpaceError, match="attached model"):
            _space_members(argparse.Namespace(members="clip,experiential", block="V"), [])


class TestCheckSidecarMalformed:
    def test_non_mapping_entry_is_a_violation(self):
        sc = {"schema_version": "1.0", "extractor": "viz2psy", "models": {"clip": "ViT-B-32/laion2b_s34b_b79k"}}
        assert [line.split()[1] for line in check_sidecar(sc)] == ["malformed_entry"]

    def test_prefix_order_does_not_matter(self):
        assert check_sidecar(_sidecar("places", "wideresnet18_places365", prefixes=["sunattr", "places"])) == []

    def test_bare_string_prefixes_are_named_as_such(self):
        out = check_sidecar(_sidecar("clip", "ViT-B-32/laion2b_s34b_b79k", prefixes="clip"))
        assert len(out) == 1 and "prefix_mismatch clip declared 'clip' (not a list)" in out[0]


def test_release_checkpoint_refuses_a_trailing_newline():
    from psytwill.battery import is_release_model

    assert is_release_model("psytwill", {"checkpoint": "sp@0.1.0:V_t"})
    assert not is_release_model("psytwill", {"checkpoint": "sp@0.1.0:V_t\n"})


class TestBackbones:
    """Battery 0.6: a backbone is pinned like a member but is never one (rule 6.12)."""

    def test_vitl14_is_a_backbone_not_a_member(self):
        assert set(BACKBONES) == {"vitl14"}
        assert "vitl14" not in BATTERY
        assert heads_on("vitl14") == ["aesthetics", "context_affect", "experiential"]

    def test_its_sidecar_passes_and_a_drifted_one_does_not(self):
        assert check_sidecar(_sidecar("vitl14", "ViT-L-14/openai")) == []
        out = check_sidecar(_sidecar("vitl14", "ViT-L-14/laion2b_s32b_b82k"))
        assert len(out) == 1 and "checkpoint_mismatch vitl14" in out[0]

    def test_registry_counts_it_both_ways(self):
        live = {m.model for m in BATTERY.values() if m.extractor == "viz2psy"} | {"vgg19", "vitl14", *CANDIDATES}
        assert check_registry("viz2psy", live) == (set(), set())
        assert check_registry("viz2psy", live - {"vitl14"}) == (set(), {"vitl14"})
        assert check_registry("viz2psy", live, backbones={}) == ({"vitl14"}, set())

    def test_a_head_on_an_unknown_backbone_is_refused(self):
        bad = dict(BATTERY)
        bad["probe_x"] = BatteryModel("probe_x", "viz2psy", "visual", "profile", 1,
                                      "ViT-L-14/openai+x_v1", backbone="dinov2_cache")
        with pytest.raises(BatteryError, match="not in BACKBONES"):
            _validate(bad)

    def test_a_head_checkpoint_names_its_backbone(self):
        bad = dict(BATTERY)
        bad["probe_x"] = BatteryModel("probe_x", "viz2psy", "visual", "profile", 1, "x_v1", backbone="vitl14")
        with pytest.raises(BatteryError, match="does not name its backbone"):
            _validate(bad)

    def test_a_backbone_cannot_also_be_a_member_or_not_admitted(self):
        with pytest.raises(BatteryError, match="both a backbone and a battery member"):
            _validate({**BATTERY, "vitl14": BACKBONES["vitl14"]})
        with pytest.raises(BatteryError, match="both backbones and NOT_ADMITTED"):
            _validate(BATTERY, {"viz2psy": {"vitl14": "x"}})


class TestVersionFloor:
    """Battery 0.7: a floor catches a semantics change under an unchanged checkpoint."""

    CKPT = "opencv_zoo/face_detection_yunet_2023mar"

    def _faces(self, version, **top):
        return {**_sidecar("faces", self.CKPT), "extractor_version": version, **top}

    def test_faces_carries_the_rule_3c1_floor(self):
        assert BATTERY["faces"].min_version == "0.21.0"
        assert {m.model for m in BATTERY.values() if m.min_version} == {"faces", "moten", "vjepa2"}
        assert [r["min_version"] for r in to_records() if r["model"] == "faces"] == ["0.21.0"]

    @pytest.mark.parametrize("version", ["0.21.0", "0.21", "0.24.0", "0.21.0.dev3", "1.0.0"])
    def test_at_or_above_the_floor_is_clean(self, version):
        assert check_sidecar(self._faces(version)) == []

    @pytest.mark.parametrize("version", ["0.9.1", "0.12.0", "0.20.9", None, "", "unknown"])
    def test_below_or_unknown_is_a_violation(self, version):
        out = check_sidecar(self._faces(version), source="u/faces.meta.json")
        assert out == [f"u/faces.meta.json: version_below_floor faces emitted by viz2psy {version!r}, "
                       "floor 0.21.0"]

    def test_group_inputs_are_checked_per_input(self):
        new = {"path": "a/faces.csv", "extractor": "viz2psy", "extractor_version": "0.23.0",
               "models": {"faces": {"checkpoint": self.CKPT}}}
        old = {**new, "path": "b/faces.csv", "extractor_version": "0.9.1"}
        out = check_sidecar({"table": "features", "inputs": [new, old]}, source="g")
        assert [line.split()[:2] for line in out] == [["g#b/faces.csv:", "version_below_floor"]]

    def test_a_model_without_a_floor_ignores_the_version(self):
        assert check_sidecar({**_sidecar("gist", None), "extractor_version": "0.1.0"}) == []

    def test_version_key(self):
        assert version_key("0.21.0") == (0, 21, 0)
        assert version_key(" 0.9.1rc2") == (0, 9, 1)
        assert version_key("v1") is None and version_key(None) is None

    def test_validate_refuses_a_bad_or_too_high_floor(self):
        from dataclasses import replace
        for bad, msg in (("x.y", "is not a version"), ("9.0.0", "above the clamp")):
            with pytest.raises(BatteryError, match=msg):
                _validate({**BATTERY, "faces": replace(BATTERY["faces"], min_version=bad)})


class TestCandidates:
    """Battery 0.8 brought candidates: pinned for their screen, in no block (rule 6.11).
    Battery 0.9 gave the dispositions: moten and vjepa2 admitted to D, pose and oasis declined."""

    @pytest.fixture
    def a_candidate(self, monkeypatch):
        """A synthetic candidate: the real list is empty once every screen has its disposition."""
        import psytwill.battery as battery

        c = BatteryModel("probe_x", "viz2psy", "visual", "profile", 3, None)
        monkeypatch.setitem(battery.CANDIDATES, "probe_x", c)
        return c

    def test_the_dispositions(self):
        assert CANDIDATES == {}
        assert {"moten", "vjepa2"} <= set(BATTERY)
        assert BATTERY["moten"].min_version == BATTERY["vjepa2"].min_version == "0.25.0"
        assert {"pose", "oasis"} <= set(NOT_ADMITTED["viz2psy"]) and not {"pose", "oasis"} & set(BATTERY)
        assert pinned_model("vjepa2") is BATTERY["vjepa2"]
        assert heads_on("vitl14") == ["aesthetics", "context_affect", "experiential"]

    def test_sidecars_are_checked_like_a_members(self):
        ok = {**_sidecar("moten", None), "extractor_version": "0.25.0"}
        assert check_sidecar(ok) == []
        # an analytic model has no checkpoint: the floor tells a development build apart
        out = check_sidecar({**ok, "extractor_version": "0.24.0"})
        assert [line.split()[1] for line in out] == ["version_below_floor"]
        out = check_sidecar({**_sidecar("vjepa2", "facebook/vjepa2-vitl-fpc64-256"), "extractor_version": "0.25.0"})
        assert [line.split()[1] for line in out] == ["checkpoint_mismatch"]

    def test_pins_match_the_live_extractor(self):
        registry = pytest.importorskip("viz2psy.cli").MODEL_REGISTRY
        for name in ("moten", "vjepa2"):
            pin = BATTERY[name]
            if name not in registry:
                pytest.skip("installed viz2psy predates the admitted D members")
            module_path, class_name, _ = registry[name]
            module = importlib.import_module(module_path)
            cls = getattr(module, class_name)
            assert cls.checkpoint == pin.checkpoint and len(module.FEATURE_NAMES) == pin.dim
            if isinstance(pin.window_sec, float):
                assert module.WINDOW_SEC == pin.window_sec

    def test_pose_split_covers_its_columns_once(self):
        # declined, but its split stays defined: the screen's tables and evidence read through it
        from psytwill.battery import model_gates
        from psytwill.placement import gate_classes
        from psytwill.space import MEMBER_SPLITS, split_members

        cols = [c for part in MEMBER_SPLITS["pose"].values() for c in part]
        assert len(cols) == len(set(cols)) == 8
        members = split_members(["pose"])
        assert [model_gates(m) for m in members] == [(), ("person_facing",), ("pair_facing",)]
        assert [c.present for c in gate_classes(members)] == [tuple(members[:n]) for n in (1, 2, 3)]

    def test_never_a_default_or_listed_member(self, a_candidate):
        import argparse

        from psytwill.cli import _space_members
        from psytwill.exceptions import SpaceError

        assert _space_members(argparse.Namespace(members=None, block="V"), ["clip", "probe_x"]) == ["clip"]
        with pytest.raises(SpaceError, match="not admitted"):
            _space_members(argparse.Namespace(members="clip,probe_x", block="V"), [])

    def test_a_declined_model_is_refused_as_a_member(self):
        import argparse

        from psytwill.cli import _space_members
        from psytwill.exceptions import SpaceError

        for m in ("oasis", "pose_pair"):
            with pytest.raises(SpaceError, match="declined"):
                _space_members(argparse.Namespace(members=f"clip,{m}", block="V"), [])
        assert _space_members(argparse.Namespace(members="motion,moten,vjepa2", block="D"), []) == [
            "motion", "moten", "vjepa2"]

    def test_an_entry_has_one_state(self, a_candidate):
        with pytest.raises(BatteryError, match="both a candidate and a battery member"):
            _validate({**BATTERY, "probe_x": a_candidate}, candidates={"probe_x": a_candidate})
        with pytest.raises(BatteryError, match="both a candidate and NOT_ADMITTED"):
            _validate(BATTERY, {"viz2psy": {"probe_x": "declined"}}, candidates={"probe_x": a_candidate})
