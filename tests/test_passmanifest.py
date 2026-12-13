"""The pass manifest (psytwill.passmanifest) and its gate in scripts/fitcorpus/extract.py."""

import hashlib
import types

import pytest

from psytwill.exceptions import InputError
from psytwill.passmanifest import load_pass
from tests.test_extract_script import _per_item_corpus, _run_args, extract

HEAD = 'pass_schema_version = "1.0"\nname = "sp 0.3.0"\n'


def _write(tmp_path, body, head=HEAD, producers='[producers]\naud2psy = "9.9.9"\nviz2psy = "1.0.0"\n'):
    p = tmp_path / "pass.toml"
    p.write_text(head + producers + body)
    return p


def _cell(corpus="fma", source="audio", models='["*"]', stage="pass", added="2026-11-27", extra=""):
    return (f'\n[[cell]]\ncorpus = "{corpus}"\nsource = "{source}"\nmodels = {models}\nstage = "{stage}"\n'
            f'decided = "log 2026-11-26 class 2d"\nadded = "{added}"\n{extra}')


def test_a_manifest_loads_and_finds_cells(tmp_path):
    pm = load_pass(_write(tmp_path, _cell() + _cell(source="transcript", models='["minilm"]', extra='version = "0.1.0"\n')))
    assert pm.name == "sp 0.3.0" and len(pm.cells) == 2 and len(pm.sha256) == 64
    star = pm.cell_for("fma", "audio", "clap")
    assert star.key == "fma/audio" and pm.version_for(star, "aud2psy") == "9.9.9"
    named = pm.cell_for("fma", "transcript", "minilm")
    assert pm.version_for(named, "word2psy") == "0.1.0"  # the cell's own pin wins
    assert pm.cell_for("fma", "transcript", "clip_text") is None
    assert pm.cell_for("gigaspeech", "audio", "clap") is None
    assert pm.record()["n_cells"] == 2 and pm.record()["deviations"] == []


@pytest.mark.parametrize("body, match", [
    (_cell(stage="extra"), "stage"),
    (_cell(models='"clap"'), "list of model names"),
    (_cell(models='["*", "clap"]'), "stands alone"),
    (_cell(added="27 Nov"), "YYYY-MM-DD"),
    (_cell(stage="screen"), "pinned subset"),
    (_cell(extra='units = "ids.txt"\n'), "units_sha256"),
    (_cell() + _cell(), "already declared"),
    (_cell(models='["moten"]') + _cell(models='["moten"]', stage="top-up"), "only a top-up cell may follow"),
    (_cell(models='["moten"]', stage="top-up") + _cell(models='["moten"]', stage="top-up"), "already declared"),
    (_cell(extra='colour = "red"\n'), "unknown field"),
    ('\n[[cell]]\ncorpus = "fma"\n', "needs"),
])
def test_bad_cells_are_refused(tmp_path, body, match):
    with pytest.raises(InputError, match=match):
        load_pass(_write(tmp_path, body))


def test_header_is_checked(tmp_path):
    with pytest.raises(InputError, match="does not exist"):
        load_pass(tmp_path / "none.toml")
    with pytest.raises(InputError, match="pass_schema_version"):
        load_pass(_write(tmp_path, "", head='name = "x"\n'))
    with pytest.raises(InputError, match="needs a `name`"):
        load_pass(_write(tmp_path, "", head='pass_schema_version = "1.0"\n'))
    with pytest.raises(InputError, match="unknown producer"):
        load_pass(_write(tmp_path, "", producers='[producers]\npsytwill = "1"\n'))


def test_a_cell_added_after_the_freeze_needs_a_deviation(tmp_path):
    head = HEAD + 'frozen = "2026-12-01"\n'
    load_pass(_write(tmp_path, _cell(added="2026-12-01"), head=head))  # on the day is inside
    with pytest.raises(InputError, match="carries no deviation"):
        load_pass(_write(tmp_path, _cell(added="2026-12-02"), head=head))
    pm = load_pass(_write(tmp_path, _cell(added="2026-12-02", extra='deviation = "2026-12-02: a gap read"\n'),
                          head=head))
    assert pm.record()["deviations"] == [{"cell": "fma/audio", "models": ["*"], "deviation": "2026-12-02: a gap read"}]


def test_a_pinned_subset_is_checked_against_its_sha(tmp_path):
    ids = tmp_path / "screen_ids.txt"
    ids.write_text("x-0\nx-2\n")
    sha = hashlib.sha256(ids.read_bytes()).hexdigest()
    pm = load_pass(_write(tmp_path, _cell(stage="screen", extra=f'units = "screen_ids.txt"\nunits_sha256 = "{sha}"\n')))
    assert pm.cells[0].unit_ids() == {"x-0", "x-2"}
    ids.write_text("x-0\nx-1\n")
    with pytest.raises(InputError, match="changed since it was pinned"):
        pm.cells[0].unit_ids()


# --- the gate in extract.py --------------------------------------------------------


def _gate(tmp_path, monkeypatch, body, installed="9.9.9"):
    durable = _per_item_corpus(tmp_path, monkeypatch)
    pm = load_pass(_write(tmp_path, body))
    roots = extract.ROOTS
    monkeypatch.setattr(extract, "ROOTS", types.SimpleNamespace(**{**vars(roots), "pass_": lambda: pm}),
                        raising=False)
    monkeypatch.setattr(extract, "installed_version", lambda package: installed)
    ran = []
    monkeypatch.setattr(extract, "_run_batches",
                        lambda src, model, units, args: (ran.append((model, [u.id for u in units])) or (len(units), 0, [])))
    return durable, ran


def test_run_refuses_cells_outside_the_pass(tmp_path, monkeypatch, capsys):
    _, ran = _gate(tmp_path, monkeypatch, _cell(models='["diarize", "egemaps"]'))
    assert extract.cmd_run(_run_args(model=None)) == 1
    out = capsys.readouterr().out
    assert {m for m, _ in ran} == {"diarize", "egemaps"}
    assert "REFUSED fma/audio/clap[x-0]: not in pass sp 0.3.0" in out
    assert "refused by the pass" in out


def test_run_refuses_a_producer_off_its_pin(tmp_path, monkeypatch, capsys):
    _, ran = _gate(tmp_path, monkeypatch, _cell(), installed="9.9.8")
    assert extract.cmd_run(_run_args(model="diarize")) == 1
    assert ran == []
    assert "runs aud2psy 9.9.9; this interpreter has 9.9.8" in capsys.readouterr().out


def test_run_keeps_a_screen_to_its_pinned_units(tmp_path, monkeypatch, capsys):
    ids = tmp_path / "ids.txt"
    ids.write_text("x-1\n")
    sha = hashlib.sha256(ids.read_bytes()).hexdigest()
    _, ran = _gate(tmp_path, monkeypatch, _cell(stage="screen", extra=f'units = "ids.txt"\nunits_sha256 = "{sha}"\n'))
    assert extract.cmd_run(_run_args(model="diarize")) == 1  # x-0 and x-2 refused
    assert ran == [("diarize", ["x-1"])]
    assert "outside the pinned subset" in capsys.readouterr().out


def test_run_without_a_pass_says_so(tmp_path, monkeypatch, capsys):
    _per_item_corpus(tmp_path, monkeypatch)
    monkeypatch.setattr(extract, "_run_batches", lambda src, model, units, args: (len(units), 0, []))
    assert extract.cmd_run(_run_args(model="diarize")) == 0
    assert "no pass manifest" in capsys.readouterr().out


def test_plan_reports_cells_with_no_driver_source(tmp_path, monkeypatch, capsys):
    _gate(tmp_path, monkeypatch, _cell(models='["diarize"]') + _cell(corpus="coco", source="image")
          + _cell(source="audio2", models='["clap"]'))
    monkeypatch.setattr(extract, "is_done", lambda *a: False)
    args = _run_args(corpus=None, source=None, with_attached=False)
    assert extract.cmd_plan(args) == 0
    out = capsys.readouterr().out
    assert "coco/image" in out and "NO DRIVER SOURCE" in out
    assert "not in pass (carried if done; new extraction refused): fma/audio" in out and "clap" in out


def test_a_datetime_where_a_date_belongs_is_refused(tmp_path):
    head = HEAD + "frozen = 2026-11-20\n"
    body = _cell().replace('added = "2026-11-27"', "added = 2026-11-27T10:00:00")
    with pytest.raises(InputError, match="YYYY-MM-DD"):
        load_pass(_write(tmp_path, body, head=head))


# --- candidates (battery CANDIDATES, rule 6.11) ---------------------------------------


def _as_candidate(monkeypatch, model="moten"):
    """Treat an admitted model as a candidate again: the real list is empty once every
    screen has its disposition (battery 0.9), and the machinery is name-based."""
    import psytwill.battery as battery

    monkeypatch.setitem(battery.CANDIDATES, model, battery.BATTERY[model])


def _candidate_pass(tmp_path, monkeypatch, done=(), extra_cells="", screen_models='["moten"]', candidate=True):
    """A film source of three units, two of them pinned for `moten`, under a pass whose "*" covers the members."""
    if candidate:
        _as_candidate(monkeypatch)
    durable = tmp_path / "durable"
    units = [extract.Unit(id=f"f{i}", out_dir=durable / "ava" / "features" / f"f{i}", inputs=[str(tmp_path / f"f{i}.mkv")])
             for i in range(3)]
    src = extract.Source("ava", "frames", "viz2psy", "", ["clip", "motion", "moten"], "synthetic", lambda: units)
    ids = tmp_path / "ids.txt"
    ids.write_text("f0\nf2\n")
    sha = hashlib.sha256(ids.read_bytes()).hexdigest()
    pm = load_pass(_write(tmp_path, _cell("ava", "frames") + _cell("ava", "frames", models=screen_models, stage="screen",
                          extra=f'units = "ids.txt"\nunits_sha256 = "{sha}"\nversion = "1.1.0"\n') + extra_cells))
    monkeypatch.setattr(extract, "ROOTS", types.SimpleNamespace(durable=durable, pass_=lambda: pm), raising=False)
    monkeypatch.setattr(extract, "build_sources", lambda: [src])
    monkeypatch.setattr(extract, "installed_version", lambda package: "1.1.0")
    monkeypatch.setattr(extract, "is_done", lambda stem, *_: (stem.parent.name, stem.stem) in done)
    return pm, src, units


def test_a_star_cell_never_covers_a_candidate(tmp_path, monkeypatch):
    _as_candidate(monkeypatch)
    pm = load_pass(_write(tmp_path, _cell("friends", "frames")))
    assert pm.cell_for("friends", "frames", "motion") is not None
    assert pm.cell_for("friends", "frames", "moten") is None


def test_a_candidate_runs_only_when_named_and_only_on_its_units(tmp_path, monkeypatch):
    _, src, units = _candidate_pass(tmp_path, monkeypatch)
    args = dict(corpus="ava", source="frames")
    assert {m for _, _, m in extract._filtered(_run_args(**args))} == {"clip", "motion"}
    assert [(u.id, m) for _, u, m in extract._filtered(_run_args(model="moten", **args))] == [
        ("f0", "moten"), ("f1", "moten"), ("f2", "moten")]
    assert extract.pass_problem(src, units[0], "moten") is None
    assert "outside the pinned subset" in extract.pass_problem(src, units[1], "moten")


def test_plan_names_the_positions_a_screen_still_needs(tmp_path, monkeypatch, capsys):
    _candidate_pass(tmp_path, monkeypatch, done={("f0", "moten")})
    assert extract.cmd_plan(_run_args(corpus="ava", source="frames")) == 0
    out = capsys.readouterr().out
    assert "ok, 1/2 units done; todo --unit-index 2" in out
    assert "ava/frames             viz2psy       3      2" in out  # the source's own rows count members only


def test_a_candidates_table_holds_its_pinned_units_and_stays_out_of_the_groups(tmp_path, monkeypatch, capsys):
    import psytwill.features

    done = {("f0", "moten"), ("f1", "moten")}
    _candidate_pass(tmp_path, monkeypatch, done=done)
    built = []
    monkeypatch.setattr(psytwill.features, "build_features", lambda inputs, output: built.append((inputs, output))
                        or {"rows": 1, "n_stimuli": 1})
    args = _run_args(corpus=None, source=None, model="moten", allow_partial=False)
    assert extract.cmd_aggregate(args) == 1 and built == []
    assert "INCOMPLETE ava/frames/moten: 1/2 units done" in capsys.readouterr().out
    done.add(("f2", "moten"))
    assert extract.cmd_aggregate(args) == 0
    (inputs, out), = built
    assert [p.split("/")[-2:] for p in inputs] == [["f0", "moten.csv"], ["f2", "moten.csv"]]  # f1 is done but unpinned
    assert out == tmp_path / "durable" / "ava" / "groups" / "candidates" / "ava_frames_moten_features.parquet"


def test_motion_block_models_are_offered_on_films_only():
    srcs = {s.key: s.models for s in extract.build_sources()}
    films = {k for k, models in srcs.items() if "moten" in models}
    assert films == {k for k, models in srcs.items() if "motion" in models} == {
        "ava/frames", "blender/frames", "friends/frames", "movie10/frames"}
    nsd = srcs["nsd/image"]
    assert "vitl14" in nsd and "moten" not in nsd
    # declined after their screens (battery 0.9): no source offers them any more
    assert not any({"pose", "oasis"} & set(models) for models in srcs.values())


def test_plan_reads_a_declined_model_in_a_screen_cell_as_declined(tmp_path, monkeypatch, capsys):
    _candidate_pass(tmp_path, monkeypatch, done={("f0", "moten"), ("f2", "moten")},
                    screen_models='["moten", "pose"]', candidate=False)
    assert extract.cmd_plan(_run_args(corpus="ava", source="frames")) == 0
    out = capsys.readouterr().out
    assert "UNKNOWN MODEL" not in out
    assert "ok, 2 units done; declined (NOT_ADMITTED): pose" in out


def _topup(added="2026-12-12"):
    return _cell("ava", "frames", models='["moten"]', stage="top-up", added=added,
                 extra='deviation = "2026-12-12: admitted; build log"\nversion = "1.1.0"\n')


def test_a_top_up_cell_may_follow_its_screen_and_then_governs(tmp_path, monkeypatch, capsys):
    pm, src, units = _candidate_pass(tmp_path, monkeypatch, done={("f0", "moten"), ("f2", "moten")},
                                     extra_cells=_topup())
    cell = pm.cell_for("ava", "frames", "moten")
    assert cell.stage == "top-up" and cell.unit_ids() is None  # no subset: every unit of the source
    assert extract.pass_problem(src, units[1], "moten") is None  # outside the screen's subset, inside the top-up
    assert extract.cmd_plan(_run_args(corpus="ava", source="frames")) == 0
    out = capsys.readouterr().out
    assert "screen ava/frames" in out and "top-up ava/frames" in out
    assert "ok, 2/3 units done; todo --unit-index 1" in out


def test_a_second_screen_or_a_pass_cell_still_cannot_redeclare_a_screened_model(tmp_path):
    screen = _cell("ava", "frames", models='["moten"]', stage="screen",
                   extra='units = "ids.txt"\nunits_sha256 = "0"\n')
    for later in (screen, _cell("ava", "frames", models='["moten"]')):
        with pytest.raises(InputError, match="only a top-up cell may follow"):
            load_pass(_write(tmp_path, screen + later))
