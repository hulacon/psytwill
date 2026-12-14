"""`space release project`: a held-out stimulus set placed in a release, as a §4.1 family.

What these pin: the family reproduces `space project` + `relate project` on the
same rows; ids land on the registry one to one and covering it; a row the fit
was trained on is refused (block and relation leak guards); a sub-stimulus key
the source numbers differently is remapped only through an explicit key map;
`psytwill features` reads the family with no special case; and a later
release moves the earlier family aside instead of overwriting it.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from psytwill.cli import main
from tests.conftest import declare_list, write_usage

N_IMG, N_HELD, N_CAP, LATENT = 240, 40, 2, 2
FIT = ["--k-schedule", "2,4", "--n-splits", "3", "--n-perm", "150", "--k-nn", "10", "--eval-n", "0", "--seed", "0",
       "--criterion", "ridge"]  # synthetic ext-t- ids name no registered corpus, so no per-corpus read


def _long(rows, extractor):
    df = pd.DataFrame(rows, columns=["stimulus_id", "chunk_idx", "model", "feature", "value"])
    df["value_str"] = pd.Series([None] * len(df), dtype="string")
    df["modality"], df["extractor"], df["extractor_version"] = "x", extractor, "0.0"
    return df


def _tables(tmp, rng):
    """V (image grain) and L (caption grain) tables driven by one latent per image."""
    Wv = {"a": rng.normal(size=(LATENT, 6)), "b": rng.normal(size=(LATENT, 3))}
    Wl = {"c": rng.normal(size=(LATENT, 5)), "d": rng.normal(size=(LATENT, 4))}
    v, l = [], []
    for i in range(N_IMG):
        sid, z = f"ext-t-{i:04d}", rng.normal(size=LATENT)
        for m, w in Wv.items():
            for j, x in enumerate(z @ w + 0.05 * rng.normal(size=w.shape[1])):
                v.append((sid, None, m, f"{m}_{j:02d}", float(x)))
        for c in range(N_CAP):
            zc = z + 0.1 * rng.normal(size=LATENT)
            for m, w in Wl.items():
                for j, x in enumerate(zc @ w + 0.05 * rng.normal(size=w.shape[1])):
                    # chunk_idx numbered across the whole source table, as NSD's are
                    l.append((sid, 1000 + N_CAP * i + c, m, f"{m}_{j:02d}", float(x)))
    vp, lp = tmp / "img_features.parquet", tmp / "cap_chunks_features.parquet"
    _long(v, "viz2psy").drop(columns="chunk_idx").to_parquet(vp, index=False)
    _long(l, "word2psy").to_parquet(lp, index=False)
    return vp, lp


@pytest.fixture(scope="module")
def space(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rp")
    vp, lp = _tables(tmp, np.random.default_rng(0))
    held = [f"ext-t-{i:04d}" for i in range(N_HELD)]
    ex = tmp / "held.txt"
    ex.write_text("\n".join(held) + "\n")
    declare_list(ex)
    sp = tmp / "space"
    assert main(["space", "fit", "--features", str(vp), "--block", "V", "--members", "a,b", "--exclude-ids", str(ex),
                 "-o", str(sp), "--stem", "V_t", *FIT]) == 0
    assert main(["space", "fit", "--features", str(lp), "--key", "stimulus_id,chunk_idx", "--block", "L",
                 "--members", "c,d", "--exclude-ids", str(ex), "-o", str(sp), "--stem", "L_t", *FIT]) == 0
    for blk, f, key in (("V", vp, "stimulus_id"), ("L", lp, "stimulus_id,chunk_idx")):
        assert main(["space", "project", "--features", str(f), "--key", key, "--exclude-ids", str(ex),
                     "--space", str(sp / f"{blk}_t.json"), "-o", str(sp / f"{blk}_fitrows.parquet")]) == 0
        # the reference: the same frozen block on every row, held-out ones included
        assert main(["space", "project", "--features", str(f), "--key", key,
                     "--space", str(sp / f"{blk}_t.json"), "-o", str(sp / f"{blk}_all.parquet")]) == 0
    assert main(["space", "relate", "fit", "--a", str(sp / "V_fitrows.parquet"), "--b", str(sp / "L_fitrows.parquet"),
                 "--name", "VL", "--pool-b", "mean", "--n-perm", "0", "-o", str(sp / "rel"), "--stem", "VL_t"]) == 0
    for blk, side in (("V", "a"), ("L", "b")):
        assert main(["space", "relate", "project", "--relation", str(sp / "rel" / "VL_t.json"), "--side", side,
                     "--scores", str(sp / f"{blk}_all.parquet"), "-o", str(sp / f"VL_{blk}_all.parquet")]) == 0
    write_usage(tmp)
    rels = tmp / "releases"
    for version in ("0.1.0", "0.2.0"):
        assert main(["space", "release", "write", "--name", "sp", "--version", version,
                     "--blocks", str(sp / "V_t.json"), str(sp / "L_t.json"),
                     "--relations", str(sp / "rel" / "VL_t.json"), "--data-root", str(tmp), "-o", str(rels)]) == 0
    reg = tmp / "registry.tsv"
    pd.DataFrame({"stimulus_id": [f"img{i + 1:04d}" for i in range(N_HELD)], "tid": range(N_HELD)}).to_csv(
        reg, sep="\t", index=False)
    kmap = tmp / "chunk_map.csv"
    pd.DataFrame([{"src_stimulus_id": f"ext-t-{i:04d}", "src_chunk_idx": 1000 + N_CAP * i + c,
                   "stimulus_id": f"img{i + 1:04d}", "chunk_idx": N_CAP * i + c}
                  for i in range(N_HELD) for c in range(N_CAP)]).to_csv(kmap, index=False)
    return dict(tmp=tmp, vp=vp, lp=lp, sp=sp, rels=rels, reg=reg, kmap=kmap)


def _argv(s, out, *, version="0.1.0", registry=None, vp=None, kmap=True):
    argv = ["space", "release", "project", "--release", str(s["rels"] / f"sp_{version}.json"), "--set", "toy",
            "--registry", str(registry or s["reg"]), "--registry-join", "tid", "--id-pattern", r"ext-t-(\d+)",
            "--grain", "-", "V", "stimulus_id", str(vp or s["vp"]),
            "--grain", "chunks", "L", "stimulus_id,chunk_idx", str(s["lp"]), "-o", str(out)]
    if kmap:
        argv += ["--key-map", f"chunks={s['kmap']}"]
    return argv


@pytest.fixture(scope="module")
def family(space):
    out = space["tmp"] / "store" / "toy" / "psytwill_space"
    assert main(_argv(space, out)) == 0
    return out


def test_family_reproduces_space_and_relate_project(space, family):
    sp = space["sp"]
    img = pd.read_csv(family.parent / "psytwill_space.csv")
    cap = pd.read_csv(family.parent / "psytwill_space_chunks.csv")
    assert list(img["stimulus_id"]) == [f"img{i + 1:04d}" for i in range(N_HELD)]
    assert len(cap) == N_HELD * N_CAP and list(cap["chunk_idx"]) == list(range(N_HELD * N_CAP))
    to_src = {f"img{i + 1:04d}": f"ext-t-{i:04d}" for i in range(N_HELD)}
    for df, ref_v, ref_r, model, rel, keys in (
            (img, "V_all", "VL_V_all", "pspace_v", "pspace_vl", ["stimulus_id"]),
            (cap, "L_all", "VL_L_all", "pspace_l", "pspace_vl", ["stimulus_id", "chunk_idx"])):
        src = df.assign(stimulus_id=df["stimulus_id"].map(to_src))
        if "chunk_idx" in keys:
            src["chunk_idx"] = src["chunk_idx"] + 1000
        for ref, prefix, m in ((ref_v, ref_v[0], model), (ref_r, "VL", rel)):
            r = pd.read_parquet(sp / f"{ref}.parquet")
            r["stimulus_id"] = r["stimulus_id"].astype(str)
            if "chunk_idx" in keys:
                r["chunk_idx"] = r["chunk_idx"].astype(float).astype(int)
            got = src[keys].merge(r, on=keys, how="left")
            cols = sorted(c for c in r.columns if c.startswith(f"{prefix}_"))
            ours = df[[c for c in df.columns if c.startswith(f"{m}_")]].to_numpy()
            np.testing.assert_allclose(ours, got[cols].to_numpy(), rtol=1e-5, atol=1e-5)


def test_sidecar_pins_the_release_and_records_the_guards(space, family):
    meta = json.loads((family.parent / "psytwill_space.meta.json").read_text())
    assert meta["schema_version"] == "1.4" and meta["extractor"] == "psytwill"
    assert meta["input"]["release_version"] == "0.1.0"
    v, vl = meta["models"]["pspace_v"], meta["models"]["pspace_vl"]
    assert v["checkpoint"] == "sp@0.1.0:V_t" and v["modality"] == "visual" and list(v["tables"]) == ["base"]
    assert v["tables"]["base"]["leak_guard"]["rule"].startswith("every projected id")
    # one relation model, two tables: each side keeps its own facts
    assert {t: e["leak_guard"]["side"] for t, e in vl["tables"].items()} == {"base": "a", "chunks": "b"}
    assert set(vl["tables"]["chunks"]["leak_guard"]["scores"]) == {"a", "b"}
    assert v["nulls"]["pspace_v_000"]["means"] == "undefined"
    # parity (rule 8.1) is recorded, warn-only: these stand-in tables have no sidecars,
    # so every member read is an `undeclared` warning and the family is still written
    from psytwill.parity import PARITY_FIELDS

    par = meta["input"]["parity"]
    assert par["fields"] == list(PARITY_FIELDS) and par["fit_keys"] == "release"
    assert par["warnings"] and {w["kind"] for w in par["warnings"]} == {"undeclared"}
    assert {w["scope"] for w in par["warnings"]} == {"unread_projection"}
    # row arithmetic (rule 3d.3): a projection removes no row; unplaced rows are kept and counted beside
    acc = meta["input"]["grains"]["base"]["row_accounting"]
    assert acc["removed"] == [] and acc["source"] == acc["kept"] == meta["output"]["base"]["rows"]
    assert set(acc["kept_flagged"]) == {"unplaced_pspace_v", "below_k_pspace_v", "unplaced_pspace_vl"}
    assert meta["input"]["grains"]["chunks"]["key_map"]["sha256"]


def test_features_reads_the_family_with_no_special_case(family, tmp_path):
    out = tmp_path / "toy_features.parquet"
    assert main(["features", str(family.parent / "psytwill_space.csv"),
                 str(family.parent / "psytwill_space_chunks.csv"), "-o", str(out)]) == 0
    df = pd.read_parquet(out)
    # the per-row placement columns are models of their own, never a block dimension
    assert set(df["model"]) == {"pspace_v", "pspace_l", "pspace_vl", "pspace_k_prime", "pspace_gate_class"}
    mod = df.groupby("model")["modality"].first().to_dict()
    assert mod == {"pspace_v": "visual", "pspace_l": "text", "pspace_vl": "shared", "pspace_k_prime": "n/a",
                   "pspace_gate_class": "n/a"}
    assert df.loc[df["model"] == "pspace_gate_class", "value_str"].notna().all()
    assert (df.loc[df["model"] == "pspace_k_prime", "value"] >= 1).all()
    # the family's labels reach the store table
    labels = json.loads(out.with_suffix(".meta.json").read_text())["model_labels"]
    assert labels["pspace_v"]["default"]["derivation"] == "embedding"
    assert labels["pspace_k_prime"]["default"]["derivation"] == "bookkeeping"


def test_every_family_column_is_labelled(space, family):
    """Contract B 1.2: every model carries labels a strict reader accepts; untimed blocks declare no window;
    each table has a BIDS-style column sidecar naming every non-key column."""
    from psytwill.labels import read_model_labels, resolve

    meta = json.loads((family.parent / "psytwill_space.meta.json").read_text())
    for name, entry in meta["models"].items():
        lab = read_model_labels(meta, name)
        cols = [c for t in meta["output"].values() for c in t["columns"] if c == name or c.startswith(name + "_")]
        res = resolve(lab, cols, model=name)
        assert {e["derivation"] for e in res.values()} == (
            {"bookkeeping"} if entry["kind"] == "placement" else {"embedding"})
        assert all(e["interpretability"] == "opaque" and "window_sec" not in e for e in res.values())
    assert "placed through K" in meta["models"]["pspace_vl"]["labels"]["default"]["Description"]
    assert "placed through the relation side's K" in meta["models"]["pspace_vl"]["nulls"]["pspace_vl_000"]["when"]
    for tname, key in (("base", ["stimulus_id"]), ("chunks", ["stimulus_id", "chunk_idx"])):
        o = meta["output"][tname]
        side = json.loads(Path(o["columns_json"]).read_text())
        assert list(side) == [c for c in o["columns"] if c not in key]
        assert Path(o["columns_json"]).name == Path(o["path"]).with_suffix(".json").name


def test_block_window_labels_takes_the_widest_member_window():
    from psytwill.exceptions import SpaceError
    from psytwill.release_project import block_window_labels

    def man(*wins, key="stimulus_id,time"):
        return {"block": "A", "key": key, "members": [f"m{i}" for i in range(len(wins))],
                "member_features": {f"m{i}": ["c"] for i in range(len(wins))},
                "per_member": {f"m{i}": {"labels": {"c": w}} for i, w in enumerate(wins)}}

    c10, c2 = {"window_sec": 10.0, "window_align": "centred"}, {"window_sec": 2.0, "window_align": "centred"}
    grid, event = {"window_sec": "grid"}, {"window_sec": "event"}
    assert block_window_labels(man(c2, c10, grid), causal=False) == {"window_sec": 10.0, "window_align": "centred"}
    assert block_window_labels(man(c2, c10, grid), causal=True) == {"window_sec": 10.0, "window_align": "trailing"}
    assert block_window_labels(man(c2, event), causal=True) == {"window_sec": "event"}
    assert block_window_labels(man(grid, grid), causal=False) == {"window_sec": "grid"}
    assert block_window_labels(man(c10, {}), causal=False) == {}  # one undeclared column: undeclared
    assert block_window_labels(man(c10, key="stimulus_id"), causal=False) == {}  # untimed block
    trailing = {"window_sec": 8.0, "window_align": "trailing"}
    with pytest.raises(SpaceError, match="centred and trailing"):
        block_window_labels(man(c10, trailing), causal=False)
    assert block_window_labels(man(c10, trailing), causal=True)["window_align"] == "trailing"


def test_fitted_rows_are_refused(space, tmp_path, capsys):
    reg = tmp_path / "leaky.tsv"
    ids = list(range(N_HELD - 1)) + [N_HELD + 5]  # one id the fit trained on
    pd.DataFrame({"stimulus_id": [f"img{i:04d}" for i in ids], "tid": ids}).to_csv(reg, sep="\t", index=False)
    assert main(_argv(space, tmp_path / "f" / "psytwill_space", registry=reg, kmap=False)) == 1
    assert "rows of its fit" in capsys.readouterr().err


def test_registry_must_be_covered(space, tmp_path, capsys):
    reg = tmp_path / "wide.tsv"
    rows = [{"stimulus_id": f"img{i + 1:04d}", "tid": i} for i in range(N_HELD)] + [{"stimulus_id": "img9999", "tid": 99999}]
    pd.DataFrame(rows).to_csv(reg, sep="\t", index=False)
    assert main(_argv(space, tmp_path / "f" / "psytwill_space", registry=reg, kmap=False)) == 1
    assert "have no row in the input" in capsys.readouterr().err


def test_chunk_key_is_kept_without_a_key_map(space, tmp_path):
    out = tmp_path / "nomap" / "psytwill_space"
    assert main(_argv(space, out, kmap=False)) == 0
    cap = pd.read_csv(out.parent / "psytwill_space_chunks.csv")
    assert cap["chunk_idx"].min() == 1000  # the source numbering, untouched


def test_unplaced_rows_are_written_as_declared_nan(space, tmp_path):
    df = pd.read_parquet(space["vp"])
    drop = (df["stimulus_id"] == "ext-t-0003") & (df["model"] == "a")
    vp = tmp_path / "img_partial_features.parquet"
    df[~drop].to_parquet(vp, index=False)
    out = tmp_path / "partial" / "psytwill_space"
    assert main(_argv(space, out, vp=vp)) == 0
    img = pd.read_csv(out.parent / "psytwill_space.csv")
    meta = json.loads((out.parent / "psytwill_space.meta.json").read_text())
    assert len(img) == N_HELD  # the stimulus keeps its row either way
    t = meta["models"]["pspace_v"]["tables"]["base"]
    block = img.filter(like="pspace_v_")
    assert t["n_unplaced"] == int(block.isna().all(axis=1).sum())
    assert t["n_unplaced"] + t["n_below_k"] == int(block.isna().any(axis=1).sum())


def test_a_row_with_an_absent_member_is_placed_at_its_patterns_k_prime(space, tmp_path):
    """Rule 3b.3 / 3e.1: re-placed by least squares at the pattern's stable k', not truncated from k."""
    from psytwill.placement import k_prime
    from psytwill.space import load_fit

    df = pd.read_parquet(space["vp"])
    gone = [f"ext-t-{i:04d}" for i in (3, 7)]
    vp = tmp_path / "img_partial_features.parquet"
    df.loc[df["stimulus_id"].isin(gone) & (df["model"] == "a"), "value"] = np.nan  # a absent there (a gate's NaN)
    df.to_parquet(vp, index=False)
    # a block at k 4: b alone (whitened rank 2 here) cannot carry it
    sp = tmp_path / "space"
    assert main(["space", "fit", "--features", str(space["vp"]), "--block", "V", "--members", "a,b",
                 "--exclude-ids", str(space["tmp"] / "held.txt"), "-o", str(sp), "--stem", "V4", "--fixed-k", "4",
                 "--no-criterion", "--n-splits", "3"]) == 0
    rels = tmp_path / "releases"
    assert main(["space", "release", "write", "--name", "sp", "--version", "0.1.0", "--blocks", str(sp / "V4.json"),
                 "--data-root", str(space["tmp"]), "-o", str(rels)]) == 0
    out = tmp_path / "kp" / "psytwill_space"
    argv = _argv(space, out, vp=vp, kmap=False)
    argv[argv.index("--release") + 1] = str(rels / "sp_0.1.0.json")
    at = argv.index("chunks")
    del argv[at - 1:at + 4]  # the V grain only
    assert main(argv) == 0
    img = pd.read_csv(out.parent / "psytwill_space.csv")
    meta = json.loads((out.parent / "psytwill_space.meta.json").read_text())
    fit = load_fit(sp / "V4.json")
    kp = k_prime(fit.map, ["b"], fit.k)["k_prime_stable"]
    assert fit.k == 4 and 0 < kp < fit.k
    rows = img["stimulus_id"].isin(["img0004", "img0008"])
    assert (img.loc[rows, "pspace_k_prime"] == kp).all() and (img.loc[~rows, "pspace_k_prime"] == fit.k).all()
    assert (img.loc[rows, "pspace_gate_class"] == "undeclared").all()  # a, b name no battery gate
    assert (img.loc[~rows, "pspace_gate_class"] == "complete").all()
    cols = sorted(c for c in img.columns if c.startswith("pspace_v_"))
    assert img.loc[rows, cols[kp:]].isna().all().all() and img.loc[rows, cols[:kp]].notna().all().all()
    ref = tmp_path / "ref_kp.parquet"
    assert main(["space", "project", "--features", str(vp), "--key", "stimulus_id", "--k", str(kp),
                 "--space", str(sp / "V4.json"), "-o", str(ref)]) == 0
    r = pd.read_parquet(ref).set_index("stimulus_id").loc[gone]
    np.testing.assert_allclose(img.loc[rows, cols[:kp]].to_numpy(), r.to_numpy()[:, :kp], rtol=1e-5, atol=1e-6)
    g = meta["input"]["grains"]["base"]
    assert g["alignment"] == "centred"
    pats = {tuple(p["absent"]): p for p in g["placement"]["patterns"]}
    assert pats[("a",)]["n_rows"] == 2 and pats[("a",)]["k_prime_stable"] == kp
    assert pats[()]["n_rows"] == N_HELD - 2 and pats[()]["k_prime_stable"] == fit.k
    assert g["row_accounting"]["kept_flagged"]["below_k_pspace_v"] == 2


def test_a_later_release_moves_the_earlier_family_aside(space, tmp_path):
    out = tmp_path / "ver" / "psytwill_space"
    assert main(_argv(space, out)) == 0
    assert main(_argv(space, out)) == 0  # same release: rewritten in place
    assert not (out.parent / "psytwill_space_0.1.0").exists()
    assert main(_argv(space, out, version="0.2.0")) == 0
    old = out.parent / "psytwill_space_0.1.0"
    assert (old / "psytwill_space.meta.json").exists() and (old / "psytwill_space_chunks.csv").exists()
    assert (old / "psytwill_space.json").exists() and (old / "psytwill_space_chunks.json").exists()
    meta = json.loads((out.parent / "psytwill_space.meta.json").read_text())
    assert meta["input"]["release_version"] == "0.2.0" and meta["input"]["archived_previous"] == str(old)


def test_table_names_must_be_findable(space, tmp_path, capsys):
    argv = _argv(space, tmp_path / "t" / "psytwill_space", kmap=False)
    argv[argv.index("chunks")] = "captions"
    assert main(argv) == 1
    assert "not a §4.1 table suffix" in capsys.readouterr().err


def test_skipped_member_is_masked_and_declared(space, tmp_path, capsys):
    out = tmp_path / "skip" / "psytwill_space"
    argv = _argv(space, out) + ["--skip-member=-=b"]
    assert main(argv) == 0
    img = pd.read_csv(out.parent / "psytwill_space.csv")
    meta = json.loads((out.parent / "psytwill_space.meta.json").read_text())
    assert meta["input"]["grains"]["base"]["members_absent"] == ["b"]
    assert meta["models"]["pspace_v"]["tables"]["base"]["members_absent"] == ["b"]
    # placed from member a alone: every row still has coordinates, and they differ from the full projection
    full = pd.read_csv(space["tmp"] / "store" / "toy" / "psytwill_space.csv")
    v = [c for c in img.columns if c.startswith("pspace_v_")]
    assert np.isfinite(img[v].to_numpy()).all()
    assert not np.allclose(img[v].to_numpy(), full[v].to_numpy())
    assert "members absent by declaration: b" in capsys.readouterr().out
    assert main(_argv(space, tmp_path / "bad" / "psytwill_space") + ["--skip-member=-=zz"]) == 1


def test_partial_coverage_lists_what_is_missing(space, tmp_path):
    reg = tmp_path / "wider.tsv"
    ids = list(range(N_HELD))
    rows = [{"stimulus_id": f"img{i + 1:04d}", "tid": i} for i in ids] + [{"stimulus_id": "img9999", "tid": 99999}]
    pd.DataFrame(rows).to_csv(reg, sep="\t", index=False)
    out = tmp_path / "partial_cov" / "psytwill_space"
    assert main(_argv(space, out, registry=reg) + ["--partial-coverage"]) == 0
    meta = json.loads((out.parent / "psytwill_space.meta.json").read_text())
    assert meta["input"]["grains"]["base"]["registry_uncovered"] == ["img9999"]


def test_baseline_release_writes_its_own_model_prefix(space, tmp_path, capsys):
    sp = space["sp"]
    rels = tmp_path / "rel"
    assert main(["space", "release", "write", "--name", "b0", "--version", "0.1.0", "--model-prefix", "b0",
                 "--blocks", str(sp / "V_t.json"), str(sp / "L_t.json"),
                 "--relations", str(sp / "rel" / "VL_t.json"), "--data-root", str(space["tmp"]), "-o", str(rels)]) == 0
    assert json.loads((rels / "b0_0.1.0.json").read_text())["model_prefix"] == "b0"
    out = tmp_path / "store" / "toy" / "b0"
    argv = _argv(space, out)
    argv[argv.index("--release") + 1] = str(rels / "b0_0.1.0.json")
    assert main(argv) == 0
    img = pd.read_csv(out.parent / "b0.csv")
    assert any(c.startswith("b0_v_") for c in img.columns) and any(c.startswith("b0_vl_") for c in img.columns)
    assert not any(c.startswith("pspace_") for c in img.columns)
    meta = json.loads((out.parent / "b0.meta.json").read_text())
    assert set(meta["models"]) == {"b0_v", "b0_vl", "b0_l", "b0_k_prime", "b0_gate_class"}
    capsys.readouterr()
    assert main(["space", "release", "write", "--name", "x", "--version", "0.1.0", "--model-prefix", "B-0",
                 "--blocks", str(sp / "V_t.json"), "-o", str(rels)]) == 1


def test_a_whitened_relation_is_fed_whitened_block_scores(space, tmp_path):
    """The release projects blocks in the covariance view; a relation side fitted
    on the whitened view gets the block's whitened scores, as `relate project`
    on a `--view whitened` table would."""
    s, sp = space, space["sp"]
    ex = s["tmp"] / "held.txt"
    for blk, f, key in (("V", s["vp"], "stimulus_id"), ("L", s["lp"], "stimulus_id,chunk_idx")):
        for tag, extra in (("fitrows", ["--exclude-ids", str(ex)]), ("all", [])):
            assert main(["space", "project", "--features", str(f), "--key", key, *extra, "--view", "whitened",
                         "--space", str(sp / f"{blk}_t.json"), "-o", str(tmp_path / f"{blk}_{tag}_w.parquet")]) == 0
    assert main(["space", "relate", "fit", "--a", str(tmp_path / "V_fitrows_w.parquet"),
                 "--b", str(tmp_path / "L_fitrows_w.parquet"), "--name", "VL", "--pool-b", "mean", "--n-perm", "0",
                 "-o", str(tmp_path / "rel"), "--stem", "VL_w"]) == 0
    rel = tmp_path / "rel" / "VL_w.json"
    assert main(["space", "relate", "project", "--relation", str(rel), "--side", "a",
                 "--scores", str(tmp_path / "V_all_w.parquet"), "-o", str(tmp_path / "VL_V_all_w.parquet")]) == 0
    rels = tmp_path / "releases"
    assert main(["space", "release", "write", "--name", "sw", "--version", "0.1.0",
                 "--blocks", str(sp / "V_t.json"), str(sp / "L_t.json"), "--relations", str(rel),
                 "--data-root", str(s["tmp"]), "-o", str(rels)]) == 0
    out = tmp_path / "store" / "toy" / "psytwill_space"
    argv = _argv(s, out)
    argv[argv.index("--release") + 1] = str(rels / "sw_0.1.0.json")
    assert main(argv) == 0
    img = pd.read_csv(out.parent / "psytwill_space.csv")
    ref = pd.read_parquet(tmp_path / "VL_V_all_w.parquet")
    ref["stimulus_id"] = ref["stimulus_id"].astype(str)
    to_src = {f"img{i + 1:04d}": f"ext-t-{i:04d}" for i in range(N_HELD)}
    got = img.assign(stimulus_id=img["stimulus_id"].map(to_src))[["stimulus_id"]].merge(ref, on="stimulus_id")
    cols = sorted(c for c in ref.columns if c.startswith("VL_"))
    ours = img[[c for c in img.columns if c.startswith("pspace_vl_")]].to_numpy()
    np.testing.assert_allclose(ours, got[cols].to_numpy(), rtol=1e-5, atol=1e-5)


def _vl_at_k(space, tmp_path, K):
    """VL refitted with side a (V) read at K block components: `space project --k K` tables."""
    s, sp = space, space["sp"]
    ex = s["tmp"] / "held.txt"
    for tag, extra in (("fitrows", ["--exclude-ids", str(ex)]), ("all", [])):
        assert main(["space", "project", "--features", str(s["vp"]), "--key", "stimulus_id", *extra, "--k", str(K),
                     "--space", str(sp / "V_t.json"), "-o", str(tmp_path / f"V_{tag}_K.parquet")]) == 0
    assert main(["space", "relate", "fit", "--a", str(tmp_path / "V_fitrows_K.parquet"),
                 "--b", str(sp / "L_fitrows.parquet"), "--name", "VL", "--pool-b", "mean", "--n-perm", "0",
                 "-o", str(tmp_path / "rel"), "--stem", "VL_K"]) == 0
    return tmp_path / "rel" / "VL_K.json"


def test_a_relation_side_read_below_its_block_k_gets_the_first_k_coordinates(space, tmp_path):
    """Rule 7.2: a side may enter at K < its block's k (the k' of its rows' declared gate class). The release
    feeds that side the block's first K coordinates, as `relate project` reads a `space project --k K` table,
    and records K in the sidecar."""
    s, sp = space, space["sp"]
    k = json.loads((sp / "V_t.json").read_text())["k"]
    assert k >= 2, "the toy V block needs k >= 2 for a side below it"
    K = k - 1
    rel = _vl_at_k(s, tmp_path, K)
    assert json.loads(rel.read_text())["sides"]["a"]["block_k"] == K
    assert main(["space", "relate", "project", "--relation", str(rel), "--side", "a",
                 "--scores", str(tmp_path / "V_all_K.parquet"), "-o", str(tmp_path / "VL_V_all_K.parquet")]) == 0
    rels = tmp_path / "releases"
    assert main(["space", "release", "write", "--name", "sk", "--version", "0.1.0",
                 "--blocks", str(sp / "V_t.json"), str(sp / "L_t.json"), "--relations", str(rel),
                 "--data-root", str(s["tmp"]), "-o", str(rels)]) == 0
    out = tmp_path / "store" / "toy" / "psytwill_space"
    argv = _argv(s, out)
    argv[argv.index("--release") + 1] = str(rels / "sk_0.1.0.json")
    assert main(argv) == 0
    img = pd.read_csv(out.parent / "psytwill_space.csv")
    ref = pd.read_parquet(tmp_path / "VL_V_all_K.parquet")
    ref["stimulus_id"] = ref["stimulus_id"].astype(str)
    to_src = {f"img{i + 1:04d}": f"ext-t-{i:04d}" for i in range(N_HELD)}
    got = img.assign(stimulus_id=img["stimulus_id"].map(to_src))[["stimulus_id"]].merge(ref, on="stimulus_id")
    assert len(got) == len(img) == N_HELD
    cols = sorted(c for c in ref.columns if c.startswith("VL_"))
    ours = img[[c for c in img.columns if c.startswith("pspace_vl_")]].to_numpy()
    np.testing.assert_allclose(ours, got[cols].to_numpy(), rtol=1e-5, atol=1e-5)
    meta = json.loads((out.parent / "psytwill_space.meta.json").read_text())
    guard = meta["models"]["pspace_vl"]["tables"]["base"]["leak_guard"]
    assert guard["side"] == "a" and guard["block_k"] == K and guard["n_rows_placed"] == N_HELD


def test_a_relation_side_read_above_its_block_k_is_refused(space, tmp_path, capsys):
    s, sp = space, space["sp"]
    k = json.loads((sp / "V_t.json").read_text())["k"]
    rel = _vl_at_k(s, tmp_path, k)
    doc = json.loads(rel.read_text())
    doc["sides"]["a"]["block_k"] = k + 1
    rel.write_text(json.dumps(doc))
    capsys.readouterr()
    assert main(["space", "release", "write", "--name", "sk", "--version", "0.1.0",
                 "--blocks", str(sp / "V_t.json"), str(sp / "L_t.json"), "--relations", str(rel),
                 "--data-root", str(s["tmp"]), "-o", str(tmp_path / "releases")]) == 1
    assert f"read at K = {k + 1}, but that block's k is {k}" in capsys.readouterr().err


def test_cli_grain_table_with_no_rows_in_the_set_contributes_nothing(space, family, tmp_path):
    """A grain read from two tables, one holding only stimuli outside the set:
    that table adds no rows, as a whole-table read would, instead of failing."""
    other = pd.read_parquet(space["vp"])
    other = other[other["stimulus_id"].isin([f"ext-t-{i:04d}" for i in range(N_HELD, 2 * N_HELD)])].copy()
    other["stimulus_id"] = other["stimulus_id"].str.replace("ext-t-", "ext-u-", regex=False)
    op = tmp_path / "other_features.parquet"
    other.to_parquet(op, index=False)
    argv = _argv(space, tmp_path / "two" / "psytwill_space")
    at = argv.index(str(space["vp"]))
    argv[at + 1:at + 1] = [str(op)]
    assert main(argv) == 0
    got = pd.read_csv(tmp_path / "two" / "psytwill_space.csv")
    want = pd.read_csv(family.parent / "psytwill_space.csv")
    pd.testing.assert_frame_equal(got, want)


def test_cli_string_valued_member_table_is_refused_not_skipped(space, tmp_path, capsys):
    """A second grain table where a member is string-valued: refused by name,
    not read as a table with no rows on the set."""
    other = pd.read_parquet(space["vp"])
    other = other[other["stimulus_id"].isin([f"ext-t-{i:04d}" for i in range(N_HELD)])].copy()
    other = other[other["model"] == "b"]
    other["value_str"] = other["value"].astype(str).astype("string")
    other["value"] = np.nan
    op = tmp_path / "string_features.parquet"
    other.to_parquet(op, index=False)
    argv = _argv(space, tmp_path / "str" / "psytwill_space")
    at = argv.index(str(space["vp"]))
    argv[at + 1:at + 1] = [str(op)]
    assert main(argv) == 1
    err = capsys.readouterr().err
    assert "string-valued" in err and str(op) in err


def test_cli_registry_ids_are_read_as_written(space, tmp_path):
    """Numeric-looking registry ids keep their leading zeros (read as text, not numbers)."""
    reg = tmp_path / "padded.tsv"
    want = [f"{i + 1:04d}" for i in range(N_HELD)]
    pd.DataFrame({"stimulus_id": want, "tid": range(N_HELD)}).to_csv(reg, sep="\t", index=False)
    out = tmp_path / "padded" / "psytwill_space"
    assert main(_argv(space, out, registry=reg, kmap=False)) == 0
    img = pd.read_csv(out.parent / "psytwill_space.csv", dtype={"stimulus_id": str})
    assert list(img["stimulus_id"]) == want


def test_packed_units_are_item_masked_as_space_project_masks_them(tmp_path):
    """A time-keyed grain over packed units reads each member through its item masks."""
    from tests.test_windows import FIT as WFIT, N_UNITS, _packed_table

    table, inputs = _packed_table(tmp_path)
    assert main(["features", str(table), "--refresh-segments", str(inputs)]) == 0
    held = [f"ext-tc-unit-{u:03d}" for u in range(N_UNITS // 2)]
    ex = tmp_path / "held.txt"
    ex.write_text("\n".join(held) + "\n")
    declare_list(ex)
    sp = tmp_path / "space"
    assert main(["space", "fit", "--features", str(table), *WFIT, "--exclude-ids", str(ex),
                 "-o", str(sp), "--stem", "T_t"]) == 0
    ref = tmp_path / "ref.parquet"
    assert main(["space", "project", "--features", str(table), "--key", "stimulus_id,time", "--window", "0.5",
                 "--space", str(sp / "T_t.json"), "-o", str(ref)]) == 0
    write_usage(tmp_path)
    rels = tmp_path / "releases"
    assert main(["space", "release", "write", "--name", "sp", "--version", "0.1.0", "--blocks",
                 str(sp / "T_t.json"), "--data-root", str(tmp_path), "-o", str(rels)]) == 0
    reg = tmp_path / "registry.tsv"
    pd.DataFrame({"stimulus_id": held}).to_csv(reg, sep="\t", index=False)
    out = tmp_path / "store" / "psytwill_space"
    assert main(["space", "release", "project", "--release", str(rels / "sp_0.1.0.json"), "--set", "toy",
                 "--registry", str(reg), "--grain", "-", "T", "stimulus_id,time", str(table), "-o", str(out)]) == 0
    fam = pd.read_csv(out.parent / "psytwill_space.csv")
    r = pd.read_parquet(ref)
    r = r[r["stimulus_id"].astype(str).isin(held)]
    r = r.assign(stimulus_id=r["stimulus_id"].astype(str), time=r["time"].astype(float))
    got = fam[["stimulus_id", "time"]].merge(r, on=["stimulus_id", "time"], how="left")
    assert len(got) == len(fam) == len(held) * 40
    ours = fam[[c for c in fam.columns if c.startswith("pspace_t_")]].to_numpy()
    np.testing.assert_allclose(ours, got[sorted(c for c in r.columns if c.startswith("T_"))].to_numpy(),
                               rtol=1e-5, atol=1e-5)
    meta = json.loads((out.parent / "psytwill_space.meta.json").read_text())
    assert meta["input"]["grains"]["base"]["window_reads"]["a"]["item_masked_rows"] == 7 * len(held)


def _packed_release(tmp_path, windowed=True):
    from tests.test_windows import FIT as WFIT, N_UNITS, _packed_table

    table, inputs = _packed_table(tmp_path, windowed=windowed)
    assert main(["features", str(table), "--refresh-segments", str(inputs)]) == 0
    held = [f"ext-tc-unit-{u:03d}" for u in range(N_UNITS // 2)]
    ex = tmp_path / "held.txt"
    ex.write_text("\n".join(held) + "\n")
    declare_list(ex)
    sp = tmp_path / "space"
    assert main(["space", "fit", "--features", str(table), *WFIT, "--exclude-ids", str(ex),
                 "-o", str(sp), "--stem", "T_t"]) == 0
    write_usage(tmp_path)
    rels = tmp_path / "releases"
    assert main(["space", "release", "write", "--name", "sp", "--version", "0.1.0", "--blocks",
                 str(sp / "T_t.json"), "--data-root", str(tmp_path), "-o", str(rels)]) == 0
    reg = tmp_path / "registry.tsv"
    pd.DataFrame({"stimulus_id": held}).to_csv(reg, sep="\t", index=False)
    argv = ["space", "release", "project", "--release", str(rels / "sp_0.1.0.json"), "--set", "toy",
            "--registry", str(reg), "--grain", "-", "T", "stimulus_id,time", str(table)]
    return table, sp, held, argv


def test_causal_grain_is_shifted_and_its_lead_rows_placed_at_k_prime(tmp_path):
    """`release project --causal` reads as `space project --causal` does (rule 3b.3): a's centred 4 s
    window moves 2 s later, a is absent on each unit's first 2 s, and those rows are placed at b's
    k', never dropped."""
    from psytwill.placement import k_prime
    from psytwill.space import load_fit
    from tests.test_windows import N_BINS

    table, sp, held, argv = _packed_release(tmp_path)
    out = tmp_path / "store" / "psytwill_space"
    assert main(argv + ["--causal", "-", "-o", str(out)]) == 0
    fam = pd.read_csv(out.parent / "psytwill_space.csv")
    meta = json.loads((out.parent / "psytwill_space.meta.json").read_text())
    g = meta["input"]["grains"]["base"]
    assert g["alignment"] == "causal"
    assert g["window_reads"]["a"]["causal_shifts"]["a_00"]["shift_sec"] == 2.0
    assert g["window_reads"]["a"]["absent_rows"] == 11 * len(held)  # as `space project --causal` counts
    assert len(fam) == len(held) * N_BINS  # every row kept
    fit = load_fit(sp / "T_t.json")
    kp = k_prime(fit.map, ["b"], fit.k)["k_prime_stable"]
    assert sum(p["n_rows"] for p in g["placement"]["patterns"] if p["absent"] == ["a"]) == 11 * len(held)
    assert all(p["k_prime_stable"] == kp for p in g["placement"]["patterns"] if p["absent"] == ["a"])
    lead = fam["time"] < 2.0
    assert (fam.loc[lead, "pspace_k_prime"] == kp).all()
    # the widest member window (a: 4 s centred; b: grid), read trailing on a causal table
    want = {"window_sec": 4.0, "window_align": "trailing"}
    for name in ("pspace_t", "pspace_k_prime", "pspace_gate_class"):
        assert {k: meta["models"][name]["labels"]["default"].get(k) for k in want} == want
    assert meta["models"]["pspace_t"]["window_sec"] == 4.0
    cols = sorted(c for c in fam.columns if c.startswith("pspace_t_"))
    ref = tmp_path / "ref.parquet"
    assert main(["space", "project", "--features", str(table), "--key", "stimulus_id,time", "--window", "0.5",
                 "--space", str(sp / "T_t.json"), "--causal", "-o", str(ref)]) == 0
    r = pd.read_parquet(ref)
    r = r.assign(stimulus_id=r["stimulus_id"].astype(str), time=r["time"].astype(float))
    got = fam[["stimulus_id", "time", "pspace_k_prime"]].merge(r, on=["stimulus_id", "time"], how="left")
    full = (got["pspace_k_prime"] == fit.k).to_numpy()
    np.testing.assert_allclose(fam.loc[full, cols].to_numpy(),
                               got.loc[full, sorted(c for c in r.columns if c.startswith("T_"))].to_numpy(),
                               rtol=1e-5, atol=1e-5)
    centred = tmp_path / "centred" / "psytwill_space"
    assert main(argv + ["-o", str(centred)]) == 0
    c = pd.read_csv(centred.parent / "psytwill_space.csv")
    cmeta = json.loads((centred.parent / "psytwill_space.meta.json").read_text())
    assert cmeta["input"]["grains"]["base"]["alignment"] == "centred"
    assert cmeta["models"]["pspace_t"]["labels"]["default"]["window_align"] == "centred"
    assert not np.allclose(c[cols].to_numpy()[~lead.to_numpy()], fam[cols].to_numpy()[~lead.to_numpy()],
                           equal_nan=True)  # the view changes values, not only the lead rows


def test_causal_is_refused_where_it_cannot_apply(tmp_path, capsys):
    """(A fit without window labels never reaches it: `release write` refuses an undeclared window.)"""
    table, sp, held, argv = _packed_release(tmp_path)
    assert main(argv + ["--causal", "chunks", "-o", str(tmp_path / "b" / "f")]) == 1
    assert "that no --grain writes" in capsys.readouterr().err
    bad = argv[:argv.index("--grain")] + ["--grain", "-", "T", "stimulus_id", str(table), "--causal", "-",
                                          "-o", str(tmp_path / "c" / "f")]
    assert main(bad) == 1
    assert "has none" in capsys.readouterr().err


def test_a_key_map_onto_numeric_looking_registry_ids(space, tmp_path):
    reg = tmp_path / "numeric.tsv"
    pd.DataFrame({"stimulus_id": [str(5000 + i) for i in range(N_HELD)], "tid": range(N_HELD)}).to_csv(
        reg, sep="\t", index=False)
    kmap = tmp_path / "num_map.csv"
    pd.DataFrame([{"src_stimulus_id": f"ext-t-{i:04d}", "src_chunk_idx": 1000 + N_CAP * i + c,
                   "stimulus_id": str(5000 + i), "chunk_idx": N_CAP * i + c}
                  for i in range(N_HELD) for c in range(N_CAP)]).to_csv(kmap, index=False)
    out = tmp_path / "num" / "psytwill_space"
    argv = _argv(space, out, registry=reg, kmap=False) + ["--key-map", f"chunks={kmap}"]
    assert main(argv) == 0
    cap = pd.read_csv(out.parent / "psytwill_space_chunks.csv", dtype={"stimulus_id": str})
    assert cap["stimulus_id"].iloc[0] == "5000"


def test_read_key_map_keeps_ids_as_text_and_refuses_missing_keys(tmp_path):
    from psytwill.release_project import read_key_map
    from psytwill.exceptions import SpaceError

    p = tmp_path / "m.csv"
    p.write_text("src_stimulus_id,src_chunk_idx,stimulus_id,chunk_idx\n007,10,0042,0\n008,11,NA,1\n")
    m = read_key_map(p, ["stimulus_id", "chunk_idx"])
    assert m[("007", 10.0)] == ("0042", 0.0) and m[("008", 11.0)] == ("NA", 1.0)
    p.write_text("src_stimulus_id,src_chunk_idx,stimulus_id,chunk_idx\na,10,x,\nb,11,y,\n")
    with pytest.raises(SpaceError, match="missing"):
        read_key_map(p, ["stimulus_id", "chunk_idx"])


def test_relation_leak_guard_honours_the_fit_exclusion_list(tmp_path):
    from psytwill.exceptions import SpaceError
    from psytwill.release_project import relation_leak_guard

    a, b, ex = tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "ex.txt"
    for p in (a, b):
        p.write_text("stimulus_id,x_000\n001,0.1\n002,0.2\n")
    manifest = {"name": "R", "sides": {"a": {"scores": str(a)}, "b": {"scores": str(b)}}}
    with pytest.raises(SpaceError, match="a leak"):  # ids read as text: "001" is not "1"
        relation_leak_guard(manifest, {"001"})
    ex.write_text("001\n")
    out = relation_leak_guard({**manifest, "exclude_ids_file": str(ex)}, {"001"})
    assert out["exclude_ids_file"] == str(ex)
    with pytest.raises(SpaceError, match="a leak"):
        relation_leak_guard({**manifest, "exclude_ids_file": str(ex)}, {"001", "002"})


def test_a_release_of_another_name_moves_the_family_aside(space, tmp_path):
    rels = tmp_path / "other_releases"
    sp = space["sp"]
    assert main(["space", "release", "write", "--name", "baseline", "--version", "0.1.0", "--model-prefix", "pspace",
                 "--blocks", str(sp / "V_t.json"), str(sp / "L_t.json"), "--relations", str(sp / "rel" / "VL_t.json"),
                 "--data-root", str(space["tmp"]), "-o", str(rels)]) == 0
    out = tmp_path / "named" / "psytwill_space"
    assert main(_argv(space, out)) == 0
    argv = _argv(space, out)
    argv[argv.index("--release") + 1] = str(rels / "baseline_0.1.0.json")
    assert main(argv) == 0
    meta = json.loads((out.parent / "psytwill_space.meta.json").read_text())
    assert meta["input"]["release_name"] == "baseline" and meta["input"]["archived_previous"]
    assert (Path(meta["input"]["archived_previous"]) / "psytwill_space_chunks.csv").exists()


def test_archiving_finds_tables_written_from_another_directory(space, tmp_path, monkeypatch):
    (tmp_path / "sub").mkdir()
    monkeypatch.chdir(tmp_path)
    assert main(_argv(space, Path("rel") / "psytwill_space")) == 0
    monkeypatch.chdir(tmp_path / "sub")
    assert main(_argv(space, Path("..") / "rel" / "psytwill_space", version="0.2.0")) == 0
    old = tmp_path / "rel" / "psytwill_space_0.1.0"
    assert (old / "psytwill_space.csv").exists() and (old / "psytwill_space_chunks.csv").exists()


def test_csv_key_columns_round_trip_and_coordinates_keep_six_digits(space, tmp_path, monkeypatch):
    """Float keys past 6 significant digits stay distinct and exact; coordinates stay %.6g."""
    import psytwill.release_project as rp

    real = rp.project_grain
    times = [1000.125, 100000.0, 100000.5, 12345.678901]

    def timed(release, grain, spaces, id_map):
        res = real(release, grain, spaces, id_map)
        if grain.table:  # keep only the base (V) grain, re-keyed by a fine time grid
            return res
        res.grain = rp.Grain(table="", block=grain.block, key=["stimulus_id", "time"], features=grain.features)
        res.keys = [(sid, times[i % len(times)]) for i, (sid,) in enumerate(res.keys)]
        return res

    monkeypatch.setattr(rp, "project_grain", timed)
    out = tmp_path / "fam"
    assert main(_argv(space, out)) == 0
    text = pd.read_csv(out.parent / "fam.csv", dtype=str, keep_default_na=False)
    assert text["time"].map(float).tolist() == [times[i % len(times)] for i in range(len(text))]  # exact
    assert text["time"].iloc[:4].tolist() == ["1000.125", "100000.0", "100000.5", "12345.678901"]
    fam = pd.read_csv(out.parent / "fam.csv")
    assert not fam.duplicated(subset=["stimulus_id", "time"]).any()
    coord = text[[c for c in text.columns if c.startswith("pspace_v_")]].stack()
    coord = coord[coord != ""]
    assert len(coord) and all(v == "%.6g" % float(v) for v in coord)
    chunks = pd.read_csv(out.parent / "fam_chunks.csv", dtype=str, keep_default_na=False)
    assert chunks["chunk_idx"].str.fullmatch(r"\d+").all()  # integer keys stay integers


def test_features_archives_a_store_table_built_from_another_release(space, tmp_path, capsys):
    """Rule 8.4: rebuilding a store table from a new release first copies the old one to
    _archive/<release>_<version>/ with a checked SHA256SUMS; the same release archives nothing."""
    import hashlib

    fams = {}
    for version in ("0.1.0", "0.2.0"):
        out = tmp_path / version / "psytwill_space"
        assert main(_argv(space, out, version=version)) == 0
        fams[version] = [str(out.parent / "psytwill_space.csv"), str(out.parent / "psytwill_space_chunks.csv")]
    store = tmp_path / "store" / "toy_psytwill_space_features.parquet"
    assert main(["features", *fams["0.1.0"], "-o", str(store)]) == 0
    assert main(["features", *fams["0.1.0"], "-o", str(store)]) == 0  # same release: rebuilt in place
    assert not (store.parent / "_archive").exists()
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (store, store.with_suffix(".meta.json"))}
    capsys.readouterr()
    assert main(["features", *fams["0.2.0"], "-o", str(store)]) == 0
    assert "archived the previous table (sp@0.1.0)" in capsys.readouterr().out
    arch = store.parent / "_archive" / "sp_0.1.0"
    sums = dict(reversed(line.split()) for line in (arch / "SHA256SUMS").read_text().splitlines())
    assert sums == before
    assert {f: hashlib.sha256((arch / f).read_bytes()).hexdigest() for f in sums} == before
    meta = json.loads(store.with_suffix(".meta.json").read_text())
    assert meta["archived_previous"]["release"] == "sp@0.1.0" and meta["archived_previous"]["path"] == str(arch)
    assert {m["checkpoint"].split(":")[0] for e in meta["inputs"] for m in e["models"].values()} == {"sp@0.2.0"}
    # an archive holding other bytes under the same name is never overwritten
    assert main(["features", *fams["0.1.0"], "-o", str(store)]) == 0  # 0.2.0 -> _archive/sp_0.2.0
    (arch / store.name).write_bytes(b"not the table")
    assert main(["features", *fams["0.2.0"], "-o", str(store)]) == 1
    assert "already archived with other bytes" in capsys.readouterr().err


def test_extractor_groups_and_mixed_tables_are_not_archived(tmp_path):
    from psytwill.exceptions import SpaceError
    from psytwill.features import archive_previous_release

    out = tmp_path / "g_features.parquet"
    out.write_bytes(b"x")

    def meta(*cps, extractor="psytwill"):
        out.with_suffix(".meta.json").write_text(json.dumps(
            {"inputs": [{"extractor": extractor, "models": {f"m{i}": {"checkpoint": c} for i, c in enumerate(cps)}}]}))

    meta("ViT-B-32/laion2b_s34b_b79k", extractor="viz2psy")  # an extractor group
    assert archive_previous_release(out, {("sp", "0.2.0")}) is None
    meta("sp@0.1.0:V_t", "sp@0.1.0:placement")
    assert archive_previous_release(out, {("sp", "0.1.0")}) is None  # same release
    meta("sp@0.1.0:V_t", "sp@0.2.0:L_t")
    with pytest.raises(SpaceError, match="several releases"):
        archive_previous_release(out, {("sp", "0.3.0")})
    assert not (tmp_path / "_archive").exists()
