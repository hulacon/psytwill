"""Typed exclusion lists and row arithmetic (rules 3d.1-3d.3).

What these pin: a list declares a kind per reason, and every row's reason must
be declared (an id list by a default plus exceptions); ``release write``
refuses an undeclared list and pins the declaration; each writer records
source - listed - counted = kept, and ``release verify`` closes it.
"""

import json

import numpy as np
import pandas as pd
import pytest

from psytwill import exclusions as ex
from psytwill.cli import main
from psytwill.exceptions import SpaceError
from tests.conftest import declare_list, write_usage

RULE = {"rule": "test", "rules_version": "1"}
FIT = ["--k-schedule", "2", "--n-splits", "3", "--n-perm", "150", "--k-nn", "10", "--eval-n", "0", "--seed", "0",
       "--criterion", "ridge"]


def test_id_list_default_and_exceptions(tmp_path):
    p = tmp_path / "ids.txt"
    p.write_text("ext-t-001\next-t-002\next-movie-x\n")
    assert ex.sidecar_path(p) == tmp_path / "ids.meta.json"
    assert ex.problems(p)[0].startswith("ids.txt has no declaration")
    with pytest.raises(SpaceError, match="no reason"):
        ex.declare(p, {"held": {"kind": "holdout", **RULE}})  # no default: three ids undeclared
    ex.declare(p, {"held": {"kind": "holdout", **RULE}, "qc": {"kind": "quality", **RULE}},
               default_reason="held", id_reasons={"ext-movie-x": "qc"})
    assert ex.problems(p) == []
    assert ex.row_reasons(p) == {"held": 2, "qc": 1}
    d = ex.read_declaration(p)
    assert ex.reason_of_id(d, "ext-movie-x") == "qc" and ex.kind_of(d, ex.reason_of_id(d, "ext-t-001")) == "holdout"
    # a different declaration is deliberate
    with pytest.raises(SpaceError, match="already declares"):
        ex.declare(p, {"held": {"kind": "sampling", **RULE}}, default_reason="held")
    ex.declare(p, {"held": {"kind": "sampling", **RULE}}, default_reason="held", replace=True)
    assert ex.read_declaration(p)["reasons"]["held"]["kind"] == "sampling"


def test_rows_list_reasons_must_all_be_declared(tmp_path):
    p = tmp_path / "rows.parquet"
    pd.DataFrame({"stimulus_id": ["a", "b", "c"], "time": [0.0, 0.5, 1.0],
                  "reason": ["draw", "draw", "loop"]}).to_parquet(p)
    # an existing sidecar's other fields are kept
    (tmp_path / "rows.meta.json").write_text(json.dumps({"what": "kept"}))
    with pytest.raises(SpaceError, match="'loop'"):
        ex.declare(p, {"draw": {"kind": "sampling", **RULE}})
    with pytest.raises(SpaceError, match="kind must be one of"):
        ex.declare(p, {"draw": {"kind": "other", **RULE}, "loop": {"kind": "quality", **RULE}})
    with pytest.raises(SpaceError, match="no `rule`"):
        ex.declare(p, {"draw": {"kind": "sampling", "rules_version": "1"}, "loop": {"kind": "quality", **RULE}})
    ex.declare(p, {"draw": {"kind": "sampling", **RULE}, "loop": {"kind": "quality", **RULE}})
    assert json.loads((tmp_path / "rows.meta.json").read_text())["what"] == "kept"
    assert ex.row_reasons(p) == {"draw": 2, "loop": 1}


def test_accounting_closes_or_says_why():
    acc = ex.accounting(source=10, removed=[{"list": "x.txt", "role": "exclude_ids", "reason": "h",
                                             "kind": "holdout", "n": 3}],
                        counted={"undefinable": 1}, kept=6, kept_flagged={"unplaced": 2})
    assert ex.check_accounting(acc, n_rows=6) == [] and ex.by_kind(acc) == {"holdout": 3}
    assert "= 6, but 7 kept" in ex.check_accounting({**acc, "kept": 7})[0]
    assert "!= the artefact's n_rows 5" in ex.check_accounting(acc, n_rows=5)[0]
    assert ex.check_accounting(None) == ["no row accounting recorded"]
    bad = {**acc, "removed": [{**acc["removed"][0], "kind": None}]}
    assert "no declared kind" in ex.check_accounting(bad)[0]


def _features(path, ids, models, rng, drop=None):
    """A long features table: every model on every id, less ``drop`` {model: ids}."""
    rows = []
    for sid in ids:
        for m, d in models.items():
            if sid in (drop or {}).get(m, ()):
                continue
            for j in range(d):
                rows.append((sid, m, f"{m}_{j:02d}", float(rng.normal())))
    df = pd.DataFrame(rows, columns=["stimulus_id", "model", "feature", "value"])
    df["value_str"] = pd.Series([None] * len(df), dtype="string")
    df["modality"], df["extractor"], df["extractor_version"] = "x", "viz2psy", "0.0"
    df.to_parquet(path, index=False)
    return path


def test_fit_records_row_arithmetic(tmp_path, capsys):
    rng = np.random.default_rng(0)
    ids = [f"ext-t-{i:03d}" for i in range(120)]
    # member b lacks 4 rows; 10 ids held out (2 of them a QC call); 6 rows by a rows list
    f = _features(tmp_path / "f.parquet", ids, {"a": 4, "b": 3}, rng, drop={"b": ids[100:104]})
    held = tmp_path / "held.txt"
    held.write_text("\n".join(ids[:10]) + "\n")
    ex.declare(held, {"held": {"kind": "holdout", **RULE}, "qc": {"kind": "quality", **RULE}},
               default_reason="held", id_reasons={ids[0]: "qc", ids[1]: "qc"})
    rows = tmp_path / "rows.parquet"
    pd.DataFrame({"stimulus_id": ids[20:26], "reason": ["draw"] * 6}).to_parquet(rows)
    ex.declare(rows, {"draw": {"kind": "sampling", **RULE}})
    out = tmp_path / "sp"
    assert main(["space", "fit", "--features", str(f), "--block", "V", "--members", "a,b", "--exclude-ids", str(held),
                 "--exclude-rows", str(rows), "-o", str(out), "--stem", "V_t", *FIT]) == 0
    m = json.loads((out / "V_t.json").read_text())
    acc = m["row_accounting"]
    assert acc["source"] == 120 and acc["kept"] == m["n_rows"] == 120 - 10 - 6 - 4
    assert {(r["reason"], r["kind"], r["n"]) for r in acc["removed"]} == {
        ("held", "holdout", 8), ("qc", "quality", 2), ("draw", "sampling", 6)}
    assert acc["counted"] == {"not_in_every_input": 4, "undefinable": 0}
    assert m["n_rows_aligned"] == m["n_rows"] and ex.check_accounting(acc, n_rows=m["n_rows"]) == []

    # a release of it: write refuses an undeclared list, pins the declarations, verify closes the sum
    write_usage(tmp_path)
    undeclared = tmp_path / "undeclared.txt"
    undeclared.write_text(ids[0] + "\n")
    m2 = out / "V_u.json"
    m2.write_text(json.dumps({**m, "exclude_ids_file": str(undeclared)}))
    (out / "V_u.npz").write_bytes((out / m["weights"]).read_bytes())
    m2.write_text(json.dumps({**m, "exclude_ids_file": str(undeclared), "weights": "V_u.npz"}))
    with pytest.raises(SpaceError, match="must declare the kind"):
        from psytwill.release import build_release

        build_release(name="sp", version="0.3.0", blocks=[m2], data_root=tmp_path, parity=False)
    rel_dir = tmp_path / "rel"
    assert main(["space", "release", "write", "--name", "sp", "--version", "0.3.0", "--blocks", str(out / "V_t.json"),
                 "--data-root", str(tmp_path), "-o", str(rel_dir)]) == 0
    rel = json.loads((rel_dir / "sp_0.3.0.json").read_text())
    assert rel["release_schema_version"] == "1.8"
    assert rel["row_accounting"]["blocks"]["V"] == acc
    decl = rel["exclusion_declarations"][str(held.resolve())]
    assert decl["rows_by_reason"] == {"held": 8, "qc": 2} and decl["reasons"]["qc"]["kind"] == "quality"
    capsys.readouterr()
    assert main(["space", "release", "verify", str(rel_dir / "sp_0.3.0.json"), "--no-parity"]) == 0
    v = capsys.readouterr().out
    assert "block V: 120 source - listed (holdout 8, quality 2, sampling 6) - counted (not_in_every_input 4) = 100 kept" in v
    # a changed declaration is a changed release
    ex.declare(held, {"held": {"kind": "sampling", **RULE}, "qc": {"kind": "quality", **RULE}},
               default_reason="held", id_reasons={ids[0]: "qc", ids[1]: "qc"}, replace=True)
    assert main(["space", "release", "verify", str(rel_dir / "sp_0.3.0.json"), "--no-parity"]) == 1
    assert "declaration of held.txt (held.meta.json) has changed" in capsys.readouterr().err


def test_relation_records_row_arithmetic(tmp_path):
    from psytwill.relate import ScoreTable, relate_tables

    rng = np.random.default_rng(1)

    z = {f"ext-t-{i:03d}": rng.normal(size=3) for i in range(100)}  # one latent per id, shared by both sides

    def table(name, ids, k):
        X = np.stack([z[i] for i in ids]) + 0.1 * rng.normal(size=(len(ids), k))
        df = pd.DataFrame(X, columns=[f"{name}_{j:03d}" for j in range(k)])
        df.insert(0, "stimulus_id", ids)
        return ScoreTable(path=tmp_path / f"{name}.parquet", frame=df, block=name, key=["stimulus_id"],
                          columns=list(df.columns[1:]), manifest=tmp_path / f"{name}.json", manifest_sha256="x",
                          view="whitened")

    ids = [f"ext-t-{i:03d}" for i in range(100)]
    a = table("P", ids[:95], 3)
    b = table("Q", ids[3:], 3)  # a-only 3, b-only 5, paired 92
    a.frame.loc[50, "P_000"] = np.nan  # one pair with a NaN
    held = tmp_path / "held.txt"
    held.write_text("\n".join(ids[10:14]) + "\n")
    declare_list(held, reason="held")
    fit = relate_tables(a, b, name="PQ", join=["stimulus_id"], exclude_ids=set(ids[10:14]),
                        exclude_ids_file=str(held), n_perm=0)
    acc = fit.manifest["row_accounting"]
    assert acc["source"] == 100 and acc["counted"] == {"a_only": 3, "b_only": 5, "nan_either_side": 1}
    assert [(r["reason"], r["kind"], r["n"]) for r in acc["removed"]] == [("held", "holdout", 4)]
    assert acc["kept"] == fit.manifest["n_rows"] == 87 and ex.check_accounting(acc, n_rows=87) == []
    assert fit.manifest["pairing"]["n_paired"] == 92 and fit.manifest["pairing"]["n_excluded"] == 4


def test_cli_declare_and_show(tmp_path, capsys):
    p = tmp_path / "ids.txt"
    p.write_text("ext-t-001\next-movie-x\n")
    assert main(["space", "exclusions", "show", str(p)]) == 1
    assert main(["space", "exclusions", "declare", str(p), "--reason", "held", "--kind", "holdout",
                 "--rule", "shared1000", "--rules-version", "1", "--default-reason", "held"]) == 0
    assert "held: holdout (2 row(s))" in capsys.readouterr().out
    assert main(["space", "exclusions", "show", str(p)]) == 0
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"reasons": {"held": {"kind": "holdout", **RULE}, "qc": {"kind": "quality", **RULE}},
                                "default_reason": "held"}))
    assert main(["space", "exclusions", "declare", str(p), "--spec", str(spec),
                 "--id-reason", "ext-movie-x=qc", "--replace"]) == 0
    assert ex.row_reasons(p) == {"held": 1, "qc": 1}
    assert main(["space", "exclusions", "declare", str(p), "--kind", "holdout"]) == 1
