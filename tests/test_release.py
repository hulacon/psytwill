"""Space releases: a pinned, immutable set of blocks, relations and absences.

What these pin: a relation can only be released beside the blocks it was
fitted on; a measured absence names real blocks and no relation; a release
file is never overwritten; and a release whose files changed after it was
written is refused on load.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from psytwill.cli import main
from psytwill.exceptions import SpaceError
from psytwill.release import build_release, load_release, parse_absent, write_release
from psytwill.relate import read_scores, relate_tables, save_relation
from tests.conftest import declare_list, write_usage


def _block(tmp_path, block, X, ids, tag="v1"):
    """A stand-in block fit (manifest + weights) and a score table projected through it."""
    np.savez(tmp_path / f"{block}_{tag}.npz", w=np.arange(3.0))
    manifest = tmp_path / f"{block}_{tag}.json"
    manifest.write_text(json.dumps({"block": block, "k": X.shape[1], "members": [f"{block.lower()}1"],
                                    "weights": f"{block}_{tag}.npz", "psytwill_version": "test"}))
    df = pd.DataFrame(X, columns=[f"{block}_{j:03d}" for j in range(X.shape[1])])
    df.insert(0, "stimulus_id", ids)
    scores = tmp_path / f"{block}_{tag}_scores.parquet"
    df.to_parquet(scores, index=False)
    (tmp_path / f"{block}_{tag}_scores.meta.json").write_text(json.dumps(
        {"space": str(manifest), "block": block, "k": X.shape[1], "key": "stimulus_id"}))
    return manifest, scores


@pytest.fixture
def fitted(tmp_path):
    rng = np.random.RandomState(0)
    z = rng.randn(300, 2)
    ids = [f"ext-t-{i:03d}" for i in range(300)]
    P = np.hstack([z, rng.randn(300, 6)]) @ rng.randn(8, 8)
    Q = np.hstack([z, rng.randn(300, 5)]) @ rng.randn(7, 7)
    mP, sP = _block(tmp_path, "P", P, ids)
    mQ, sQ = _block(tmp_path, "Q", Q, ids)
    mR, _ = _block(tmp_path, "R", rng.randn(300, 4), ids)
    fit = relate_tables(read_scores(sP), read_scores(sQ), name="PQ", join=["stimulus_id"], n_perm=0)
    _, mPQ = save_relation(fit, tmp_path / "rel", stem="PQ_v0.1")
    return dict(P=mP, Q=mQ, R=mR, PQ=mPQ, tmp=tmp_path)


def test_release_round_trip(fitted):
    f = fitted
    rel = build_release(name="sp", version="0.1.0", blocks=[f["P"], f["Q"], f["R"]], relations=[f["PQ"]],
                        absent=[parse_absent("P,R: log 2026-10-01")])
    assert rel["relations"]["PQ"]["a"] == "P" and rel["relations"]["PQ"]["b"] == "Q"
    assert rel["absent"] == [{"pair": ["P", "R"], "k": 0, "evidence": "log 2026-10-01"}]
    path = write_release(rel, f["tmp"] / "releases")
    back = load_release(path)
    assert back.label == "sp 0.1.0"
    assert back.relation("PQ").k == rel["relations"]["PQ"]["k"] == 2


def test_relation_needs_its_blocks_in_the_release(fitted):
    with pytest.raises(SpaceError, match="not one of this release's blocks"):
        build_release(name="sp", version="0.1.0", blocks=[fitted["P"], fitted["R"]], relations=[fitted["PQ"]])


def test_absences_are_checked(fitted):
    f = fitted
    with pytest.raises(SpaceError, match="not among this release's blocks"):
        build_release(name="sp", version="0.1.0", blocks=[f["P"], f["Q"]], absent=[parse_absent("P,Z: x")])
    with pytest.raises(SpaceError, match="also has a relation"):
        build_release(name="sp", version="0.1.0", blocks=[f["P"], f["Q"]], relations=[f["PQ"]],
                      absent=[parse_absent("Q,P: x")])
    for bad in ("P,R", "P: x", "P,R:   "):
        with pytest.raises(SpaceError, match="write it as"):
            parse_absent(bad)


def test_release_is_immutable_and_tamper_evident(fitted):
    f = fitted
    rel = build_release(name="sp", version="0.1.0", blocks=[f["P"], f["Q"]], relations=[f["PQ"]])
    path = write_release(rel, f["tmp"] / "releases")
    with pytest.raises(SpaceError, match="immutable"):
        write_release(rel, f["tmp"] / "releases")
    np.savez(f["tmp"] / "Q_v1.npz", w=np.arange(4.0))  # the Q weights change after release
    with pytest.raises(SpaceError, match="Q_v1.npz has changed"):
        load_release(path)


def test_cli_write_and_verify(fitted, capsys):
    f = fitted
    out = f["tmp"] / "releases"
    assert main(["space", "release", "write", "--name", "sp", "--version", "0.1.0",
                 "--blocks", str(f["P"]), str(f["Q"]), str(f["R"]), "--relations", str(f["PQ"]),
                 "--absent", "P,R: log", "Q,R: log", "-o", str(out)]) == 0
    assert "absent P<->R, Q<->R" in capsys.readouterr().out
    assert main(["space", "release", "verify", str(out / "sp_0.1.0.json")]) == 0
    assert "every pinned file matches" in capsys.readouterr().out
    (f["tmp"] / "R_v1.json").write_text("{}")
    assert main(["space", "release", "verify", str(out / "sp_0.1.0.json")]) == 1



# --- 0.2.0 write rules (release schema 1.2) -----------------------------------


def _new_block(tmp_path, block, key, windows, **extra):
    """A stand-in block manifest at space schema 1.14, members with declared windows."""
    np.savez(tmp_path / f"{block}_new.npz", w=np.arange(3.0))
    manifest = tmp_path / f"{block}_new.json"
    manifest.write_text(json.dumps({
        "block": block, "k": 2, "members": list(windows), "weights": f"{block}_new.npz",
        "psytwill_version": "test", "space_schema_version": "1.14", "key": key,
        "per_member": {m: {"window_sec": w, "window_source": src} for m, (w, src) in windows.items()},
        **extra}))
    return manifest


def test_member_windows_are_recorded_and_checked(tmp_path):
    ok = _new_block(tmp_path, "A", "stimulus_id,time",
                    {"clap": (10.0, "battery"), "pitch": ("grid", "battery"), "conv": ("event", "labels")})
    rel = build_release(name="sp", version="0.2.0", blocks=[ok])
    assert rel["release_schema_version"] == "1.10"
    assert rel["blocks"]["A"]["member_windows"] == {"clap": 10.0, "pitch": "grid", "conv": "event"}
    bad = _new_block(tmp_path, "B", "stimulus_id,time", {"x": (None, "undeclared")})
    with pytest.raises(SpaceError, match="x: no window declared"):
        build_release(name="sp", version="0.2.0", blocks=[bad])
    untimed = _new_block(tmp_path, "C", "stimulus_id", {"x": (2.0, "sidecar"), "y": (None, "undeclared")})
    with pytest.raises(SpaceError, match="keyed without time"):
        build_release(name="sp", version="0.2.0", blocks=[untimed])


def test_an_unpinned_battery_window_is_not_read_as_no_window(tmp_path):
    """Contract B 1.4: 1.14-1.16 manifests wrote ("battery", null) for a registry entry with no pin
    (tonal, rhythm, psychoacoustic); that is undeclared, not "grid"."""
    old = _new_block(tmp_path, "A", "stimulus_id,time", {"tonal": (None, "battery")})
    with pytest.raises(SpaceError, match="tonal: no window declared"):
        build_release(name="sp", version="0.2.0", blocks=[old])


def test_a_partly_labelled_member_names_its_undeclared_columns(tmp_path):
    bad = _new_block(tmp_path, "A", "stimulus_id,time", {"rhythm": (None, "undeclared")})
    meta = json.loads(bad.read_text())
    meta["per_member"]["rhythm"]["window_undeclared_columns"] = ["rhythm_novelty"]
    bad.write_text(json.dumps(meta))
    with pytest.raises(SpaceError, match="rhythm: 1 column.*rhythm_novelty"):
        build_release(name="sp", version="0.2.0", blocks=[bad])


def test_a_block_before_schema_1_14_is_recorded_as_undeclared(fitted):
    rel = build_release(name="sp", version="0.1.1", blocks=[fitted["P"]])
    assert rel["blocks"]["P"]["member_windows"] is None and rel["exclusions"] == {}


def test_exclusion_lists_must_live_under_the_data_root(tmp_path):
    root = tmp_path / "fit-corpora"
    (root / "space" / "exclusions").mkdir(parents=True)
    inside = root / "space" / "exclusions" / "ids.txt"
    inside.write_text("ext-t-000\n")
    declare_list(inside)
    outside = tmp_path / "repo" / "ids.txt"
    outside.parent.mkdir()
    outside.write_text("ext-t-000\n")
    w = {"pitch": ("grid", "battery")}
    good = _new_block(tmp_path, "A", "stimulus_id,time", w, exclude_ids_file=str(inside))
    write_usage(root)
    with pytest.raises(SpaceError, match="give the release a data root"):
        build_release(name="sp", version="0.2.0", blocks=[good])
    rel = build_release(name="sp", version="0.2.0", blocks=[good], data_root=root)
    assert list(rel["exclusions"]) == [str(inside.resolve())] and len(rel["exclusions"][str(inside.resolve())]) == 64
    stray = _new_block(tmp_path, "B", "stimulus_id,time", w, exclude_rows_file=str(outside))
    with pytest.raises(SpaceError, match="is outside it"):
        build_release(name="sp", version="0.2.0", blocks=[good, stray], data_root=root)
    # pinned: verify notices an edited list
    path = write_release(rel, tmp_path / "releases")
    assert load_release(path).meta["data_root"] == str(root.resolve())
    inside.write_text("ext-t-000\next-t-001\n")
    with pytest.raises(SpaceError, match="exclusion list ids.txt has changed"):
        load_release(path)


def test_cli_write_takes_a_data_root(tmp_path, capsys):
    root = tmp_path / "fc"
    root.mkdir()
    ids = root / "ids.txt"
    ids.write_text("ext-t-000\n")
    declare_list(ids)
    write_usage(root)
    m = _new_block(tmp_path, "A", "stimulus_id,time", {"pitch": ("grid", "battery")}, exclude_ids_file=str(ids))
    assert main(["space", "release", "write", "--name", "sp", "--version", "0.2.0", "--blocks", str(m),
                 "--data-root", str(root), "-o", str(tmp_path / "rel")]) == 0
    capsys.readouterr()
    assert main(["space", "release", "verify", str(tmp_path / "rel" / "sp_0.2.0.json")]) == 0
    assert "1 exclusion lists" in capsys.readouterr().out


# --- attached members (release schema 1.5) ------------------------------------


def _cell(d, base, model, cols, extractor="viz2psy", tables=("",)):
    """A stand-in producer cell: `<base>.meta.json` naming `model`, plus its tables."""
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{base}.meta.json").write_text(json.dumps({
        "extractor": extractor, "extractor_version": "9.9",
        "models": {model: {"features": {"columns": list(cols), "count": len(cols)}}}}))
    for t in tables:
        pd.DataFrame({"stimulus_id": ["a", "b"], **{c: [0.1, 0.2] for c in cols}}).to_csv(
            d / f"{base}{'_' + t if t else ''}.csv", index=False)


@pytest.fixture
def store(tmp_path):
    root = tmp_path / "stimuli_features"
    _cell(root / "images", "head", "head", ["head_x", "head_y"])
    _cell(root / "films" / "f1", "head", "head", ["head_x", "head_y"])
    # a longer sibling stem in the same dir must not be swept into `head`'s family
    _cell(root / "films" / "f1", "head_other", "other", ["other_z"])
    _cell(root / "text", "caption_norms", "norms", ["norms_a", "norms_b"], extractor="word2psy",
          tables=("chunks", "words"))
    return root


def _entry(**kw):
    return {"model": "head", "basis": "decided", "gap": "V affect", "evidence": "log 2026-11-13", **kw}


def test_attached_members_are_pinned_and_verified(fitted, store):
    rel = build_release(name="sp", version="0.2.0", blocks=[fitted["P"]], attached_root=store,
                        attached=[_entry(), _entry(model="norms", basis="bar", columns=["norms_a"])])
    assert rel["release_schema_version"] == "1.10"
    head, norms = rel["attached"]
    assert (head["n_cells"], head["columns"], head["package"]) == (2, ["head_x", "head_y"], "viz2psy")
    assert sorted(Path(f).name for f in head["files"]) == ["head.csv", "head.csv", "head.meta.json", "head.meta.json"]
    assert norms["columns"] == ["norms_a"] and norms["n_columns_declared"] == 2
    assert sorted(Path(f).name for f in norms["files"]) == [
        "caption_norms.meta.json", "caption_norms_chunks.csv", "caption_norms_words.csv"]
    path = write_release(rel, fitted["tmp"] / "releases")
    assert load_release(path).meta["attached"][0]["basis"] == "decided"
    (store / "images" / "head.csv").write_text("stimulus_id,head_x,head_y\na,9,9\n")
    with pytest.raises(SpaceError, match="attached head: 1 pinned file"):
        load_release(path)


def test_attached_entries_are_checked(fitted, store):
    def build(*entries, blocks=(fitted["P"],)):
        return build_release(name="sp", version="0.2.0", blocks=list(blocks), attached=list(entries),
                             attached_root=store)

    with pytest.raises(SpaceError, match="basis must be one of"):
        build(_entry(basis="maybe"))
    with pytest.raises(SpaceError, match="needs `gap`"):
        build(_entry(gap="  "))
    with pytest.raises(SpaceError, match="needs `evidence`"):
        build(_entry(evidence=None))
    with pytest.raises(SpaceError, match="given twice"):
        build(_entry(), _entry())
    with pytest.raises(SpaceError, match="no sidecar under"):
        build(_entry(model="absent_model"))
    with pytest.raises(SpaceError, match="not declared by the producer"):
        build(_entry(columns=["head_q"]))
    with pytest.raises(SpaceError, match="unknown field"):
        build(_entry(bar="yes"))
    with pytest.raises(SpaceError, match="is a member of a released block"):
        build(_entry(model="p1"))  # the P stand-in block's member
    with pytest.raises(SpaceError, match="not marked attached"):
        build(_entry(model="clip"))
    with pytest.raises(SpaceError, match="give a root"):
        build_release(name="sp", version="0.2.0", blocks=[fitted["P"]], attached=[_entry()])


def test_cli_write_takes_an_attached_spec(fitted, store, capsys):
    spec = fitted["tmp"] / "attached.json"
    spec.write_text(json.dumps({"root": str(store), "attached": [_entry()]}))
    out = fitted["tmp"] / "rel"
    assert main(["space", "release", "write", "--name", "sp", "--version", "0.2.0", "--blocks", str(fitted["P"]),
                 "--attached", str(spec), "-o", str(out)]) == 0
    assert "attached head (decided, 2 col, 2 cells)" in capsys.readouterr().out
    assert main(["space", "release", "verify", str(out / "sp_0.2.0.json")]) == 0
    assert "1 attached" in capsys.readouterr().out
    spec.write_text(json.dumps([_entry()]))
    assert main(["space", "release", "write", "--name", "sp", "--version", "0.2.1", "--blocks", str(fitted["P"]),
                 "--attached", str(spec), "-o", str(out)]) == 1


def test_attached_ignores_psytwill_and_malformed_sidecars(fitted, store):
    # a features aggregate (models as a list), a composed run (models without columns)
    # and a JSON list under the root are not producer cells
    (store / "agg.meta.json").write_text(json.dumps({"extractor": "psytwill", "models": ["head"]}))
    (store / "run").mkdir()
    (store / "run" / "movies_frames_features.meta.json").write_text(json.dumps(
        {"extractor": "psytwill", "models": {"head": {"checkpoint": None}}}))
    (store / "odd.meta.json").write_text("[1, 2]")
    rel = build_release(name="sp", version="0.2.0", blocks=[fitted["P"]], attached_root=store,
                        attached=[_entry()])
    assert rel["attached"][0]["n_cells"] == 2


def test_attached_refuses_producers_that_disagree(fitted, store):
    _cell(store / "audio", "head", "head", ["head_x", "head_y"], extractor="aud2psy")
    with pytest.raises(SpaceError, match="extractors"):
        build_release(name="sp", version="0.2.0", blocks=[fitted["P"]], attached_root=store,
                      attached=[_entry()])


def test_absent_pairs_name_two_blocks_once(fitted):
    with pytest.raises(SpaceError, match="two different blocks"):
        parse_absent("P,P: x")
    with pytest.raises(SpaceError, match="given twice"):
        build_release(name="sp", version="0.1.0", blocks=[fitted["P"], fitted["R"]],
                      absent=[parse_absent("P,R: x"), parse_absent("R,P: y")])


def _resolve_attached_walk_reference(entries, *, root=None, block_members=()):
    """The earlier resolve_attached: one walk and parse of the root per entry."""
    from psytwill.battery import BATTERY
    from psytwill.relate import sha256_file
    from psytwill.release import ATTACHED_BASES, _family_tables

    out, seen = [], set()
    for e in entries:
        unknown = set(e) - {"name", "model", "package", "basis", "gap", "evidence", "root", "columns", "note"}
        if unknown:
            raise SpaceError(f"attached entry {e.get('model')!r}: unknown field(s) {sorted(unknown)}")
        model = e.get("model")
        if not model:
            raise SpaceError(f"attached entry {e}: needs a `model` (the producer model name)")
        name = e.get("name") or model
        if e.get("basis") not in ATTACHED_BASES:
            raise SpaceError(f"attached {name}: basis must be one of {ATTACHED_BASES}, not {e.get('basis')!r}")
        for f in ("gap", "evidence"):
            if not str(e.get(f) or "").strip():
                raise SpaceError(f"attached {name}: needs `{f}`")
        if name in seen:
            raise SpaceError(f"attached {name!r} given twice")
        seen.add(name)
        if model in BATTERY and not BATTERY[model].attached:
            raise SpaceError(f"attached {name}: not marked attached")
        if model in set(block_members):
            raise SpaceError(f"attached {name}: is a member of a released block")
        r = e.get("root") or root
        r = Path(r).resolve()
        sidecars = []
        for p in sorted(r.rglob("*.meta.json")):
            try:
                meta = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            if not isinstance(meta, dict) or meta.get("extractor") == "psytwill":
                continue
            models = meta.get("models")
            if not isinstance(models, dict) or not isinstance(models.get(model), dict):
                continue
            if not e.get("package") or meta.get("extractor") == e["package"]:
                sidecars.append((p, meta))
        if not sidecars:
            raise SpaceError(f"attached {name}: no sidecar under {r} records model {model!r}")
        extractors = sorted({str(meta.get("extractor")) for _, meta in sidecars})
        if len(extractors) > 1:
            raise SpaceError(f"attached {name}: sidecars under {r} from different extractors {extractors} record "
                             f"model {model!r}; give the entry a `package`")
        declared, files, versions, bad = None, {}, set(), []
        for p, meta in sidecars:
            cols = list(((meta["models"][model].get("features") or {}).get("columns")) or [])
            if declared is None:
                declared = cols
            elif cols != declared:
                bad.append(f"{p} declares other columns than {sidecars[0][0]}")
            tables = _family_tables(p)
            if not tables:
                bad.append(f"{p} has no table beside it")
            for f in [p, *tables]:
                files[str(f)] = sha256_file(f)
            versions.add(str(meta.get("extractor_version")))
        if not declared:
            bad.append(f"the sidecars declare no feature columns for {model}")
        columns = list(e["columns"]) if e.get("columns") is not None else list(declared or [])
        missing = [c for c in columns if c not in set(declared or [])]
        if missing:
            bad.append(f"{len(missing)} selected column(s) not declared by the producer, e.g. {missing[0]}")
        if len(set(columns)) != len(columns) or not columns:
            bad.append("the column selection is empty or repeats a column")
        if bad:
            raise SpaceError(f"attached {name}: " + "; ".join(bad))
        out.append({"name": name, "package": sidecars[0][1].get("extractor"), "model": model,
                    "basis": e["basis"], "gap": e["gap"].strip(), "evidence": e["evidence"].strip(),
                    "note": e.get("note"), "root": str(r), "columns": columns,
                    "n_columns_declared": len(declared), "n_cells": len(sidecars),
                    "extractor_versions": sorted(versions), "files": files})
    return out


def test_resolve_attached_walks_each_root_once_with_the_same_result(store, tmp_path, monkeypatch):
    from psytwill.release import resolve_attached

    # psytwill's own, malformed and non-object sidecars; a two-model cell; a second
    # producer of `head` under its own package; a second root
    (store / "agg.meta.json").write_text(json.dumps({"extractor": "psytwill", "models": {"head": {}}}))
    (store / "odd.meta.json").write_text("[1, 2]")
    (store / "bad.meta.json").write_text("{not json")
    (store / "list.meta.json").write_text(json.dumps({"extractor": "viz2psy", "models": ["head"]}))
    _cell(store / "audio", "head", "head", ["head_x", "head_y"], extractor="aud2psy")
    (store / "both").mkdir()
    (store / "both" / "pair.meta.json").write_text(json.dumps({
        "extractor": "viz2psy", "extractor_version": "1.1",
        "models": {"head": {"features": {"columns": ["head_x", "head_y"]}}, "norms": "not a dict"}}))
    (store / "both" / "pair.csv").write_text("stimulus_id,head_x\na,1\n")
    other = tmp_path / "other_root"
    _cell(other, "tone", "tone", ["tone_a"], extractor="aud2psy")
    entries = [
        _entry(package="viz2psy"),
        _entry(name="head_audio", package="aud2psy", note="second producer"),
        _entry(model="norms", basis="bar", columns=["norms_b"]),
        _entry(model="tone", root=str(other)),
    ]
    walks = []
    real = Path.rglob
    monkeypatch.setattr(Path, "rglob", lambda self, pat: walks.append(self) or real(self, pat))
    got = resolve_attached(entries, root=store)
    assert len(walks) == 2  # one per distinct root, not one per entry
    assert got == _resolve_attached_walk_reference(entries, root=store)
    assert [g["n_cells"] for g in got] == [3, 1, 1, 1]
    for bad, match in (([_entry()], "different extractors"),
                       ([_entry(model="absent_model")], "no sidecar under"),
                       ([_entry(package="viz2psy", columns=["head_q"])], "not declared by the producer")):
        with pytest.raises(SpaceError, match=match) as new:
            resolve_attached(bad, root=store)
        with pytest.raises(SpaceError) as old:
            _resolve_attached_walk_reference(bad, root=store)
        assert str(new.value) == str(old.value)


@pytest.mark.parametrize("models", [["head"], "head", 1])
def test_resolve_attached_rereads_with_the_walk_filter(store, monkeypatch, models):
    """A sidecar rewritten between the root walk and the entry's re-read so its
    ``models`` is no longer an object is skipped, as the walk skips it, not a
    crash."""
    from psytwill import release
    from psytwill.release import resolve_attached

    real = release._producer_index

    def walk_then_rewrite(r):
        index = real(r)
        for p in index["head"]:
            meta = json.loads(p.read_text())
            p.write_text(json.dumps({**meta, "models": models}))
        return index

    monkeypatch.setattr(release, "_producer_index", walk_then_rewrite)
    with pytest.raises(SpaceError, match="no sidecar under") as new:
        resolve_attached([_entry()], root=store)
    with pytest.raises(SpaceError) as old:
        _resolve_attached_walk_reference([_entry()], root=store)
    assert str(new.value) == str(old.value)


def test_parse_absent_reads_an_optional_relation_name():
    assert parse_absent("P,R: log") == (["P", "R"], "log", None)
    assert parse_absent("PRs@P,R: log 2026-10-01") == (["P", "R"], "log 2026-10-01", "PRs")
    assert parse_absent("PR_v0.3@P, R: log")[2] == "PR_v0.3"
    for bad in ("@P,R: x", "P R@P,R: x", "PRs@P: x", "PRs@P,R:  "):
        with pytest.raises(SpaceError, match="write it as|plain name"):
            parse_absent(bad)


def test_a_named_absence_may_sit_beside_a_relation_of_the_same_pair(fitted):
    """Two scopes of one block pair: one released (PQ), one measured at k = 0 (PQs)."""
    f = fitted
    rel = build_release(name="sp", version="0.1.0", blocks=[f["P"], f["Q"], f["R"]], relations=[f["PQ"]],
                        absent=[parse_absent("PQs@Q,P: log 2026-12-14"), parse_absent("P,R: log")], parity=False)
    assert rel["release_schema_version"] == "1.10"
    assert rel["absent"] == [{"pair": ["Q", "P"], "k": 0, "evidence": "log 2026-12-14", "name": "PQs"},
                             {"pair": ["P", "R"], "k": 0, "evidence": "log"}]
    path = write_release(rel, f["tmp"] / "releases-named")
    assert load_release(path).relation("PQ").k == 2
    card = (path.parent / rel["card"]["file"]).read_text()
    assert "- PQs (Q ↔ P): log 2026-12-14" in card and "- P ↔ R: log" in card


def test_named_absences_are_checked(fitted):
    f = fitted
    blocks = [f["P"], f["Q"], f["R"]]
    with pytest.raises(SpaceError, match="name it"):  # unnamed on a related pair: the refusal says how
        build_release(name="sp", version="0.1.0", blocks=blocks, relations=[f["PQ"]],
                      absent=[parse_absent("P,Q: x")], parity=False)
    with pytest.raises(SpaceError, match="also a released relation"):
        build_release(name="sp", version="0.1.0", blocks=blocks, relations=[f["PQ"]],
                      absent=[parse_absent("PQ@P,Q: x")], parity=False)
    with pytest.raises(SpaceError, match="given twice"):
        build_release(name="sp", version="0.1.0", blocks=blocks,
                      absent=[parse_absent("PRs@P,R: x"), parse_absent("PRs@P,Q: y")], parity=False)
    for order in (["P,R: x", "PRs@R,P: y"], ["PRs@R,P: y", "P,R: x"]):  # unnamed = the whole pair: no scope beside it
        with pytest.raises(SpaceError, match="given twice"):
            build_release(name="sp", version="0.1.0", blocks=blocks, absent=[parse_absent(a) for a in order],
                          parity=False)
    with pytest.raises(SpaceError, match="not among this release's blocks"):
        build_release(name="sp", version="0.1.0", blocks=blocks, absent=[parse_absent("PZs@P,Z: x")], parity=False)
    # two named scopes of one pair, neither released, are fine
    rel = build_release(name="sp", version="0.1.0", blocks=blocks,
                        absent=[parse_absent("PRa@P,R: x"), parse_absent("PRb@P,R: y")], parity=False)
    assert [a["name"] for a in rel["absent"]] == ["PRa", "PRb"]


def test_cli_write_prints_a_named_absence(fitted, capsys):
    f = fitted
    out = f["tmp"] / "releases-cli-named"
    assert main(["space", "release", "write", "--name", "sp", "--version", "0.1.0",
                 "--blocks", str(f["P"]), str(f["Q"]), str(f["R"]), "--relations", str(f["PQ"]),
                 "--absent", "PQs@P,Q: log", "-o", str(out)]) == 0
    assert "absent PQs@P<->Q" in capsys.readouterr().out
    assert main(["space", "release", "verify", str(out / "sp_0.1.0.json")]) == 0
