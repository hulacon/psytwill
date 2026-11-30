"""Read-time window handling (Contract B 1.4): item masks and the causal shift.

Synthetic packed units: each unit holds two items (groups) of 9.5 s with the
staging gap of 0.5 s, on a 0.5 s grid. Member ``a`` reads a centred 4 s window
on every column; member ``b`` reads only its grid step.
"""

import json

import numpy as np
import pandas as pd
import pytest

from psytwill.cli import main
from psytwill.exceptions import InputError
from psytwill.store import SpaceMatrix
from psytwill.windows import (causal_shifts, item_masks, numeric_windows, read_absent, record_table_segments,
                              shift_columns, table_segments)

HOP, N_UNITS, N_BINS = 0.5, 8, 40  # 20 s units
SEG = pd.DataFrame({"onset": [0.0, 10.0], "offset": [9.5, 19.5], "group": ["g1", "g2"]})
LAB = {"interpretability": "opaque", "derivation": "embedding"}


def _space(n_units=1, w=4.0):
    labels = [f"u{u:02d}|{b * HOP}" for u in range(n_units) for b in range(N_BINS)]
    X = np.tile(np.arange(N_BINS, dtype=float), n_units)[:, None]
    return SpaceMatrix(name="a", labels=labels, X=X, features=["a_00"])


def test_item_mask_marks_rows_whose_window_reads_two_groups():
    sp = _space()
    masks = item_masks(sp, {"a_00": (4.0, "centred")}, {"u00": SEG}, HOP)
    hit = [lab.split("|")[1] for lab, h in zip(sp.labels, masks["a_00"]) if h]
    # window [c-2, c+2] with c = t + 0.25 reaches both items when 8 < c < 11.5
    assert hit == [str(t) for t in np.arange(8.0, 11.5, 0.5)]
    assert item_masks(sp, {"a_00": (4.0, "centred")}, {}, HOP) == {}  # no segments: one item per clip
    assert item_masks(sp, {}, {"u00": SEG}, HOP) == {}  # no windowed column


def test_per_item_units_need_no_mask():
    """E5's "re-extract per item": the same two items, each its own unit, so even
    A's widest window (10 s, clap) has no other group to read."""
    sp = SpaceMatrix(name="a",
                     labels=[f"{u}|{b * HOP}" for u, n in (("i1", 19), ("i2", 19)) for b in range(n)],
                     X=np.zeros((38, 1)), features=["a_00"])
    per_item = {"i1": pd.DataFrame({"onset": [0.0], "offset": [9.5], "group": ["g1"]}),
                "i2": pd.DataFrame({"onset": [0.0], "offset": [9.5], "group": ["g2"]})}
    for w in (2.0, 4.0, 10.0):
        assert item_masks(sp, {"a_00": (w, "centred")}, per_item, HOP) == {}
        assert item_masks(_space(), {"a_00": (w, "centred")}, {"u00": SEG}, HOP)  # packed: masked

def test_a_trailing_window_masks_only_after_the_boundary():
    masks = item_masks(_space(), {"a_00": (4.0, "trailing")}, {"u00": SEG}, HOP)
    hit = [float(lab.split("|")[1]) for lab, h in zip(_space().labels, masks["a_00"]) if h]
    assert min(hit) >= 9.5 and max(hit) < 14.0  # [c-4, c] reaches g1 until c - 4 >= 9.5



def _item_masks_reference(space, windows, segments, hop):
    """The per-row set count item_masks replaced (0.70.1), kept as its oracle."""
    from psytwill.windows import _row_times, _window_bounds
    sid, t = _row_times(space.labels)
    c = t + hop / 2
    out = {col: np.zeros(len(t), dtype=bool) for col in windows}
    for unit in np.unique(sid):
        seg = segments.get(unit)
        if seg is None:
            continue
        rows = np.flatnonzero(sid == unit)
        on, off = seg["onset"].to_numpy(float), seg["offset"].to_numpy(float)
        grp = seg["group"].astype(str).to_numpy()
        cr = c[rows]
        for col, (w, align) in windows.items():
            lo, hi = _window_bounds(cr, w, align, float(t[rows].max() + hop))
            first = np.searchsorted(off, lo, side="right")
            last = np.searchsorted(on, hi, side="left") - 1
            out[col][rows] = [last[i] > first[i] and len(set(grp[first[i]:last[i] + 1])) > 1
                              for i in range(len(rows))]
    return {col: m for col, m in out.items() if m.any()}


def test_item_masks_match_the_per_row_group_count():
    """Many short segments with repeated and alternating groups, a unit with one
    segment, and one with none: the prefix count of group changes equals the
    distinct-group count on every window and alignment."""
    rng = np.random.RandomState(3)
    labels, segments = [], {}
    for u in range(6):
        labels += [f"u{u}|{b * HOP}" for b in range(N_BINS)]
        if u == 5:
            continue  # no segments for this unit
        n_seg = 1 if u == 4 else 12
        edges = np.sort(rng.uniform(0, N_BINS * HOP, 2 * n_seg))
        segments[f"u{u}"] = pd.DataFrame({"onset": edges[0::2], "offset": edges[1::2],
                                          "group": rng.choice(["g1", "g2", "g3"], n_seg, p=[.6, .3, .1])})
    sp = SpaceMatrix(name="a", labels=labels, X=np.zeros((len(labels), 1)), features=["a_00"])
    wins = {"w1": (1.0, "centred"), "w4": (4.0, "centred"), "w10": (10.0, "trailing")}
    got, ref = item_masks(sp, wins, segments, HOP), _item_masks_reference(sp, wins, segments, HOP)
    assert ref and got.keys() == ref.keys()
    for col in ref:
        np.testing.assert_array_equal(got[col], ref[col])


def test_causal_shift_relabels_centred_values_half_a_window_later():
    sh = causal_shifts({"a_00": (4.0, "centred"), "t": (3.0, "trailing")}, HOP)
    assert sh == {"a_00": {"window_sec": 4.0, "shift_sec": 2.0, "rounding_sec": 0.0}}
    assert causal_shifts({"r": (8.92, "centred")}, HOP)["r"]["shift_sec"] == 4.5  # rounded, recorded
    sp = _space()
    out, absent = shift_columns(sp, sh, HOP)
    assert np.isnan(out.X[:4, 0]).all() and absent[:4].all() and not absent[4:].any()
    assert out.X[4, 0] == 0.0 and out.X[10, 0] == 6.0  # the value at t moved to t + 2 s
    assert sp.X[4, 0] == 4.0  # the input is untouched


def test_masked_values_stay_masked_where_the_shift_lands():
    sp = _space()
    cols = {"a_00": {**LAB, "window_sec": 4.0, "window_align": "centred"}}
    _, absent, rec = read_absent(sp, cols, {"u00": SEG}, HOP, causal=True)
    t = np.array([float(lab.split("|")[1]) for lab in sp.labels])
    # first 2 s (no source) + the 7 masked source rows, now 2 s later
    assert set(t[absent]) == set(np.arange(0.0, 2.0, 0.5)) | set(np.arange(10.0, 13.5, 0.5))
    assert rec["item_masked_rows"] == 7 and rec["absent_rows"] == 11
    assert rec["causal_shifts"]["a_00"]["shift_sec"] == 2.0


def test_grid_and_event_columns_are_never_masked_or_shifted():
    cols = {"g": {**LAB, "window_sec": "grid"}, "e": {**LAB, "window_sec": "event"}}
    assert numeric_windows(cols) == {}


# --- the segments record and the CLI ----------------------------------------------------


def _packed_table(tmp_path, windowed=True):
    rng = np.random.default_rng(0)
    rows = []
    for u in range(N_UNITS):
        sid = f"ext-tc-unit-{u:03d}"
        for b in range(N_BINS):
            z = rng.normal(size=2)
            for model, d in (("a", 4), ("b", 3)):
                x = z @ rng.normal(size=(2, d)) * 0 + np.r_[z, z][:d] + 0.05 * rng.normal(size=d)
                for j, v in enumerate(x):
                    rows.append((sid, 0.25 + HOP * b, model, f"{model}_{j:02d}", float(v)))
    df = pd.DataFrame(rows, columns=["stimulus_id", "time", "model", "feature", "value"])
    df["value_str"] = pd.Series([None] * len(df), dtype="string")
    df["modality"], df["extractor"], df["extractor_version"] = "audio", "testx", "0.0"
    path = tmp_path / "tc" / "groups" / "tc_audio_frames_features.parquet"
    path.parent.mkdir(parents=True)
    df.to_parquet(path, index=False)
    a_win = {"window_sec": 4.0, "window_align": "centred"} if windowed else {}
    meta = {"schema_version": "1.3", "models": ["a", "b"],
            "model_labels": {"a": {"default": {**LAB, **a_win}, "columns": {}},
                             "b": {"default": {**LAB, **({"window_sec": "grid"} if windowed else {})},
                                   "columns": {}}}}
    path.with_suffix(".meta.json").write_text(json.dumps(meta))
    inputs = tmp_path / "tc" / "inputs"
    inputs.mkdir()
    for u in range(N_UNITS):
        SEG.assign(stimulus_id=f"ext-tc-unit-{u:03d}").to_csv(inputs / f"unit-{u:03d}_segments.csv", index=False)
    return path, inputs


FIT = ["--key", "stimulus_id,time", "--window", "0.5", "--members", "a,b", "--block", "T",
       "--fixed-k", "2", "--no-criterion", "--n-splits", "3"]


def test_segments_are_recorded_and_checked(tmp_path):
    table, inputs = _packed_table(tmp_path)
    assert table_segments(table) == {}
    rec = record_table_segments(table, inputs)
    assert len(rec["files"]) == N_UNITS and rec["files"]["ext-tc-unit-000"]["file"] == "unit-000_segments.csv"
    assert list(table_segments(table)["ext-tc-unit-003"]["group"]) == ["g1", "g2"]
    (inputs / "unit-003_segments.csv").write_text("stimulus_id,onset,offset,group\next-tc-unit-003,0,19.5,g1\n")
    with pytest.raises(InputError, match="changed since it was recorded"):
        table_segments(table)
    (inputs / "unit-003_segments.csv").unlink()
    with pytest.raises(InputError, match="is missing"):
        table_segments(table)
    with pytest.raises(InputError, match="holds no"):
        record_table_segments(table, tmp_path)


def test_a_table_of_a_newer_schema_major_is_refused(tmp_path):
    table, inputs = _packed_table(tmp_path)
    record_table_segments(table, inputs)
    side = table.with_suffix(".meta.json")
    side.write_text(json.dumps({**json.loads(side.read_text()), "schema_version": "2.0"}))
    before = side.read_text()
    with pytest.raises(InputError, match="schema_version"):
        table_segments(table)
    with pytest.raises(InputError, match="schema_version"):
        record_table_segments(table, inputs)
    assert side.read_text() == before  # the refresh rewrites nothing


def test_segment_ids_and_groups_that_look_like_missing_values_are_kept(tmp_path):
    from psytwill.windows import segments_record

    table, inputs = _packed_table(tmp_path)
    (inputs / "unit-003_segments.csv").write_text(
        "stimulus_id,onset,offset,group\nNA,0,9.5,NA\nNA,10,19.5,null\n")
    rec = segments_record(inputs, ["NA"])
    assert list(rec["files"]) == ["NA"]
    meta = json.loads(table.with_suffix(".meta.json").read_text())
    table.with_suffix(".meta.json").write_text(json.dumps({**meta, "segments": rec}))
    assert list(table_segments(table)["NA"]["group"]) == ["NA", "null"]


def test_fit_masks_items_and_projection_reads_causally(tmp_path, capsys):
    table, inputs = _packed_table(tmp_path)
    assert main(["features", str(table), "--refresh-segments", str(inputs)]) == 0
    out = tmp_path / "space"
    assert main(["space", "fit", "--features", str(table), *FIT, "-o", str(out), "--stem", "T"]) == 0
    m = json.loads((out / "T.json").read_text())
    assert m["per_member"]["a"]["item_masked_rows"] == 7 * N_UNITS  # 7 rows per unit, as above
    assert m["per_member"]["b"]["item_masked_rows"] == 0
    assert m["n_rows"] == N_UNITS * N_BINS  # masking never drops a row
    assert m["item_masks"]["segments_units_per_table"] == {str(table): N_UNITS}
    assert "window reads two items" in capsys.readouterr().out
    scores = tmp_path / "s.parquet"
    assert main(["space", "project", "--features", str(table), "--key", "stimulus_id,time", "--window", "0.5",
                 "--space", str(out / "T.json"), "--causal", "-o", str(scores)]) == 0
    meta = json.loads((tmp_path / "s.meta.json").read_text())
    assert meta["causal"] is True
    assert meta["window_reads"]["a"]["absent_rows"] == 11 * N_UNITS
    assert meta["window_reads"]["a"]["causal_shifts"]["a_00"]["shift_sec"] == 2.0
    assert "b" not in meta["window_reads"]
    # rows where `a` is absent are still placed by `b` (k 2 from b's 3 columns), not dropped
    assert len(pd.read_parquet(scores)) == N_UNITS * N_BINS


def test_causal_refuses_a_fit_without_window_labels(tmp_path, capsys):
    table, _ = _packed_table(tmp_path, windowed=False)
    out = tmp_path / "space"
    assert main(["space", "fit", "--features", str(table), *FIT, "-o", str(out), "--stem", "T"]) == 0
    assert main(["space", "project", "--features", str(table), "--key", "stimulus_id,time", "--window", "0.5",
                 "--space", str(out / "T.json"), "--causal", "-o", str(tmp_path / "s.parquet")]) == 1
    assert "--causal needs the fit's per-column window labels" in capsys.readouterr().err


# ---- the centre rule (per-item corpora) ---------------------------------------------------

def test_centre_rule_keeps_a_row_only_if_its_centre_is_inside_the_item():
    from psytwill.windows import outside_items

    # bins start at 0, 0.5, ...; a row's centre is its bin start + hop / 2
    labels = ([f"word|{t}" for t in (0.0, 0.5)]            # a 0.53 s word in a 1.0 s clip
              + [f"long|{t}" for t in (0.0, 0.5)]          # a 0.80 s word: both centres inside
              + [f"edge|{t}" for t in (0.0, 0.5)]          # offset exactly on a centre: [onset, offset)
              + [f"late|{t}" for t in (0.0, 0.5, 1.0)]     # an item starting after the unit does
              + [f"track|{t}" for t in (29.5, 30.0)]       # a 30.02 s track's tail bin
              + [f"film|{t}" for t in (0.0, 0.5)])         # no segments: one item per clip
    one = lambda on, off: pd.DataFrame({"onset": [on], "offset": [off], "group": ["g"]})  # noqa: E731
    segs = {"word": one(0.0, 0.53), "long": one(0.0, 0.80), "edge": one(0.0, 0.75),
            "late": one(0.5, 1.5), "track": one(0.0, 30.02)}
    out = outside_items(labels, segs, HOP)
    assert [lab for lab, o in zip(labels, out) if o] == ["word|0.5", "edge|0.5", "late|0.0", "track|30.0"]
    assert not outside_items(labels, {}, HOP).any()


def test_centre_rule_treats_a_gap_between_two_files_of_one_item_as_outside():
    from psytwill.windows import outside_items

    seg = pd.DataFrame({"onset": [0.0, 2.0], "offset": [1.2, 3.0], "group": ["g", "g"]})
    labels = [f"u|{t}" for t in np.arange(0.0, 3.0, HOP)]
    out = outside_items(labels, {"u": seg}, HOP)
    # centres 1.25 and 1.75 sit in the staged silence between the files [1.2, 2.0)
    assert [lab for lab, o in zip(labels, out) if o] == ["u|1.0", "u|1.5"]


def test_fit_records_declarations(tmp_path):
    table, _ = _packed_table(tmp_path)
    out = tmp_path / "space"
    assert main(["space", "fit", "--features", str(table), *FIT, "-o", str(out), "--stem", "T",
                 "--declare", "first", "--declare", "second"]) == 0
    assert json.loads((out / "T.json").read_text())["declarations"] == ["first", "second"]
    assert main(["space", "fit", "--like", str(out / "T.json"), "--no-criterion", "-o", str(out),
                 "--stem", "T2"]) == 0
    assert json.loads((out / "T2.json").read_text())["declarations"] == []  # --like does not carry them


def test_shift_columns_on_an_empty_space():
    sp = SpaceMatrix(name="a", labels=[], X=np.zeros((0, 1)), features=["a_00"])
    out, absent = shift_columns(sp, causal_shifts({"a_00": (4.0, "centred")}, HOP), HOP)
    assert out.X.shape == (0, 1) and absent.shape == (0,)


def test_a_mask_on_a_column_the_space_lacks_makes_no_row_absent():
    sp = _space()
    masks = item_masks(sp.__class__(name="a", labels=sp.labels, X=sp.X, features=["gone"]),
                       {"gone": (4.0, "centred")}, {"u00": SEG}, HOP)
    assert masks["gone"].any()
    for shifts in ({}, causal_shifts({"a_00": (4.0, "centred")}, HOP)):
        _, absent = shift_columns(sp, shifts, HOP, masks)
        assert not absent[4:].any()
    cols = {"gone": {**LAB, "window_sec": 4.0, "window_align": "centred"}}
    _, absent, rec = read_absent(sp, cols, {"u00": SEG}, HOP)
    assert not absent.any() and rec["item_masked_rows"] == 0


def test_masked_source_cells_are_nan_after_the_shift():
    sp = _space()
    cols = {"a_00": {**LAB, "window_sec": 4.0, "window_align": "centred"}}
    out, absent, _ = read_absent(sp, cols, {"u00": SEG}, HOP, causal=True)
    assert np.isnan(out.X[absent, 0]).all()
    assert not np.isnan(out.X[~absent, 0]).any()


# ---- the vectorised readers match the earlier per-row implementations ------------------------

def _outside_items_broadcast_reference(labels, segments, hop):
    from psytwill.windows import _row_times

    sid, t = _row_times(list(labels))
    c = t + hop / 2
    out = np.zeros(len(t), dtype=bool)
    for unit in np.unique(sid):
        seg = segments.get(unit)
        if seg is None:
            continue
        rows = np.flatnonzero(sid == unit)
        on, off = seg["onset"].to_numpy(float), seg["offset"].to_numpy(float)
        inside = ((c[rows, None] >= on[None, :]) & (c[rows, None] < off[None, :])).any(axis=1)
        out[rows] = ~inside
    return out


def _item_masks_per_column_reference(space, windows, segments, hop):
    from psytwill.windows import _row_times, _window_bounds

    if not windows or not segments:
        return {}
    sid, t = _row_times(space.labels)
    c = t + hop / 2
    out = {col: np.zeros(len(t), dtype=bool) for col in windows}
    for unit in np.unique(sid):
        seg = segments.get(unit)
        if seg is None:
            continue
        rows = np.flatnonzero(sid == unit)
        on, off = seg["onset"].to_numpy(float), seg["offset"].to_numpy(float)
        grp = seg["group"].astype(str).to_numpy()
        changes = np.concatenate([[0], np.cumsum(grp[1:] != grp[:-1])])
        duration = float(t[rows].max() + hop)
        cr = c[rows]
        for col, (w, align) in windows.items():
            lo, hi = _window_bounds(cr, w, align, duration)
            first = np.searchsorted(off, lo, side="right")
            last = np.searchsorted(on, hi, side="left") - 1
            hit = np.zeros(len(rows), dtype=bool)
            span = np.flatnonzero(last > first)
            hit[span] = changes[last[span]] > changes[first[span]]
            out[col][rows] = hit
    return {col: m for col, m in out.items() if m.any()}


def _shift_columns_per_column_reference(space, shifts, hop, masks=None):
    from dataclasses import replace

    from psytwill.windows import _row_times

    masks = {c: m for c, m in (masks or {}).items() if c in set(space.features)}
    if not shifts:
        none = np.zeros(space.n, dtype=bool)
        for m in masks.values():
            none |= m
        return space, none
    sid, t = _row_times(space.labels)
    step = np.rint(t / hop).astype(np.int64)
    index = {(s, k): i for i, (s, k) in enumerate(zip(sid, step))}
    X = np.array(space.X, dtype=float, copy=True)
    absent = np.zeros(space.n, dtype=bool)
    col_of = {f: j for j, f in enumerate(space.features)}
    for col, sh in shifts.items():
        if col not in col_of:
            continue
        j = col_of[col]
        k = int(round(sh["shift_sec"] / hop))
        src = np.array([index.get((s, kk - k), -1) for s, kk in zip(sid, step)], dtype=np.int64)
        have = src >= 0
        new = np.full(space.n, np.nan)
        new[have] = space.X[src[have], j]
        bad = ~have
        if col in masks:
            bad[have] |= masks[col][src[have]]
        new[bad] = np.nan
        X[:, j] = new
        absent |= bad
    for col, m in masks.items():
        if col not in shifts:
            absent |= m
    return replace(space, X=X), absent


def _ragged_units():
    """Units in shuffled row order, with unsorted, nested, overlapping, touching and
    NaN-bounded segments, an empty segments table, a unit without one, and a
    duplicated label (the shift's last-row-wins lookup)."""
    rng = np.random.default_rng(3)
    labels = [f"u{u}|{b * HOP}" for u in range(6) for b in range(30)] + ["u0|2.0", "nan-unit|nan"]
    labels = [labels[i] for i in rng.permutation(len(labels))]
    segs = {
        "u0": pd.DataFrame({"onset": [0.0, 10.0], "offset": [9.5, 14.5], "group": ["g1", "g2"]}),
        "u1": pd.DataFrame({"onset": [4.0, 0.0, 1.0, 9.0], "offset": [6.0, 8.0, 2.0, 9.0],  # nested, unsorted, empty span
                            "group": ["b", "a", "a", "c"]}),
        "u2": pd.DataFrame({"onset": [0.0, np.nan, 7.0], "offset": [3.0, 12.0, np.nan],
                            "group": ["a", "b", "c"]}),
        "u3": pd.DataFrame({"onset": pd.Series([], dtype=float), "offset": pd.Series([], dtype=float),
                            "group": pd.Series([], dtype=str)}),
        "u4": pd.DataFrame({"onset": [0.0, 5.0, 5.0], "offset": [5.0, 10.0, 15.0], "group": ["a", "a", "b"]}),
        "nan-unit": pd.DataFrame({"onset": [0.0], "offset": [1.0], "group": ["a"]}),
    }  # u5 has none: one item
    return labels, segs


@pytest.mark.parametrize("hop", [HOP, 0.25])
def test_outside_items_matches_the_row_by_segment_broadcast(hop):
    from psytwill.windows import outside_items

    labels, segs = _ragged_units()
    got = outside_items(labels, segs, hop)
    np.testing.assert_array_equal(got, _outside_items_broadcast_reference(labels, segs, hop))
    assert got.dtype == bool and got.any() and not got.all()
    assert outside_items([], segs, hop).shape == (0,)
    np.testing.assert_array_equal(outside_items(iter(labels), segs, hop), got)  # a generator


def test_item_masks_and_shift_match_the_per_column_loops():
    labels, segs = _ragged_units()
    segs = {u: s.dropna().sort_values("onset", kind="stable").reset_index(drop=True)
            for u, s in segs.items()}  # as table_segments reads them
    feats = ["a", "b", "c", "d", "e"]
    sp = SpaceMatrix(name="m", labels=labels, X=np.arange(len(labels) * 5, dtype=float).reshape(-1, 5),
                     features=feats)
    windows = {"a": (4.0, "centred"), "b": (4.0, "centred"), "c": (2.0, "centred"),
               "d": (3.0, "trailing"), "gone": (4.0, "centred")}
    got = item_masks(sp, windows, segs, HOP)
    ref = _item_masks_per_column_reference(sp, windows, segs, HOP)
    assert got.keys() == ref.keys() and len(got) >= 3
    for col in ref:
        np.testing.assert_array_equal(got[col], ref[col])
    assert got["a"] is not got["b"]  # one array per column, as before
    for shifts in ({}, causal_shifts(windows, HOP)):
        for masks in (None, got):
            out, absent = shift_columns(sp, shifts, HOP, masks)
            r_out, r_absent = _shift_columns_per_column_reference(sp, shifts, HOP, masks)
            np.testing.assert_array_equal(absent, r_absent)
            np.testing.assert_array_equal(out.X, r_out.X)
            assert out.labels == r_out.labels and out.features == r_out.features
