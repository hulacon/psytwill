"""grid->interval projection: pooling, coverage, and the alignment contract.

The projection exists so machine spaces acquire rows at the grain where
irregular annotations natively live. The failure modes it must not have are
all silent: a bin-center stamp landing one interval late, a sparse model
shrinking every other space's n at alignment, a provenance count entering
the geometry as a dimension. Each has a test that fails if the guard goes.
"""

import json

import numpy as np
import pandas as pd
import pytest

from psytwill.exceptions import InputError, SpaceError
from psytwill.project import project_onto_intervals
from psytwill.store import load_spaces


def long_form(rows):
    """(stimulus_id, time, model, feature, value) rows -> store-schema frame."""
    df = pd.DataFrame(rows, columns=["stimulus_id", "time", "model", "feature", "value"])
    df["modality"] = "test"
    df["extractor"] = "testx"
    df["extractor_version"] = "0.0"
    return df


@pytest.fixture
def gridded(tmp_path):
    """Two clips on a 0.5 s grid: one bin-start model, one bin-center model.

    clipA times 0.0..3.5 (8 bins), value = its time, so pooled means are
    arithmetic and checkable by hand. The audio-style model stamps centers
    (0.25, 0.75, ...) with value = the bin-start it belongs to.
    """
    rows = []
    for t in np.arange(0, 4, 0.5):
        rows.append(("clipA", t, "vis", "f0", float(t)))
        rows.append(("clipA", t + 0.25, "aud", "f0", float(t)))
    for t in np.arange(0, 2, 0.5):
        rows.append(("clipB", t, "vis", "f0", float(t)))
    p = tmp_path / "gridded.parquet"
    long_form(rows).to_parquet(p, index=False)
    return p


@pytest.fixture
def intervals(tmp_path):
    """clipA: [0,1) and [1,3); a tail gap [3,4). clipB: one interval [0,2)."""
    df = pd.DataFrame(
        {
            "stimulus_id": ["clipA", "clipA", "clipB"],
            "chunk_idx": [0, 1, 0],
            "onset": [0.0, 1.0, 0.0],
            "offset": [1.0, 3.0, 2.0],
            "model": "desc",
            "feature": "d0",
            "value": [0.1, 0.2, 0.3],
        }
    )
    p = tmp_path / "intervals.parquet"
    df.to_parquet(p, index=False)
    return p


def cell(frame, sid, chunk, model, feature):
    m = frame[
        (frame.stimulus_id == sid)
        & (frame.chunk_idx == chunk)
        & (frame.model == model)
        & (frame.feature == feature)
    ]
    assert len(m) == 1
    return m["value"].iloc[0]


# --- pooling ---------------------------------------------------------------


def test_means_pool_by_containment(gridded, intervals):
    out, meta = project_onto_intervals(gridded, intervals, window=0.5)
    # clipA [0,1): bins 0.0, 0.5 -> mean 0.25; [1,3): bins 1.0..2.5 -> 1.75
    assert cell(out, "clipA", 0, "vis", "f0") == pytest.approx(0.25)
    assert cell(out, "clipA", 1, "vis", "f0") == pytest.approx(1.75)
    assert cell(out, "clipB", 0, "vis", "f0") == pytest.approx(0.75)


def test_bin_center_stamps_land_in_the_same_bins(gridded, intervals):
    """Audio stamps 0.25/0.75/... must pool identically to visual 0.0/0.5/..."""
    out, _ = project_onto_intervals(gridded, intervals, window=0.5)
    assert cell(out, "clipA", 0, "aud", "f0") == pytest.approx(0.25)
    assert cell(out, "clipA", 1, "aud", "f0") == pytest.approx(1.75)


def test_tail_gap_bins_are_dropped(gridded, intervals):
    """clipA bins 3.0/3.5 fall in no interval and must reach no row."""
    out, _ = project_onto_intervals(gridded, intervals, window=0.5)
    n = cell(out, "clipA", 1, "vis", "vis_n_pooled")
    assert n == 4  # bins 1.0..2.5, not 1.0..3.5


# --- the alignment contract ------------------------------------------------


def test_every_interval_is_a_row_even_when_empty(tmp_path, intervals):
    """A model absent from clipB must still emit clipB rows (as NaN)."""
    rows = [("clipA", t, "vis", "f0", float(t)) for t in np.arange(0, 3, 0.5)]
    p = tmp_path / "sparse.parquet"
    long_form(rows).to_parquet(p, index=False)
    out, _ = project_onto_intervals(p, intervals, window=0.5)
    v = cell(out, "clipB", 0, "vis", "f0")
    assert np.isnan(v)
    assert cell(out, "clipB", 0, "vis", "vis_n_pooled") == 0


def test_loads_and_aligns_as_spaces(tmp_path, gridded, intervals):
    """The output round-trips through load_spaces at the interval key, with
    the provenance count dropped into the report, never the geometry."""
    out, _ = project_onto_intervals(gridded, intervals, window=0.5)
    p = tmp_path / "projected.parquet"
    out.to_parquet(p, index=False)
    from psytwill.store import LoadReport

    report = LoadReport()
    spaces = load_spaces(
        p, key=("stimulus_id", "chunk_idx"), prefix="proj", report=report
    )
    assert set(spaces) == {"proj:vis", "proj:aud"}
    assert spaces["proj:vis"].X.shape == (3, 1)  # 3 intervals, f0 only
    assert any(
        c.endswith("_n_pooled")
        for cols in report.dropped_provenance.values()
        for c in cols
    )


# --- the ceiling halves ----------------------------------------------------


def test_odd_even_bins_partition(gridded, intervals):
    full, _ = project_onto_intervals(gridded, intervals, window=0.5)
    odd, _ = project_onto_intervals(gridded, intervals, window=0.5, bins="odd")
    even, _ = project_onto_intervals(gridded, intervals, window=0.5, bins="even")
    n_f = cell(full, "clipA", 1, "vis", "vis_n_pooled")
    n_o = cell(odd, "clipA", 1, "vis", "vis_n_pooled")
    n_e = cell(even, "clipA", 1, "vis", "vis_n_pooled")
    assert n_o + n_e == n_f
    assert abs(n_o - n_e) <= 1
    # the two halves pool disjoint bins, so their means differ by one bin step
    m_o = cell(odd, "clipA", 1, "vis", "f0")
    m_e = cell(even, "clipA", 1, "vis", "f0")
    assert m_o != m_e


# --- input errors say the fix ---------------------------------------------


def test_interval_table_without_spans_is_an_error(tmp_path, gridded):
    df = pd.DataFrame(
        {"stimulus_id": ["c"], "chunk_idx": [0], "model": "m", "feature": "f",
         "value": [1.0]}
    )
    p = tmp_path / "no_spans.parquet"
    df.to_parquet(p, index=False)
    with pytest.raises(SpaceError, match="interval index"):
        project_onto_intervals(gridded, p, window=0.5)


def test_inverted_span_is_an_error(tmp_path, gridded):
    df = pd.DataFrame(
        {"stimulus_id": ["clipA"], "chunk_idx": [0], "onset": [2.0],
         "offset": [1.0], "model": "m", "feature": "f", "value": [1.0]}
    )
    p = tmp_path / "bad.parquet"
    df.to_parquet(p, index=False)
    with pytest.raises(InputError, match="span"):
        project_onto_intervals(gridded, p, window=0.5)


def test_interval_table_as_gridded_input_is_an_error(intervals):
    with pytest.raises(SpaceError, match="'time'"):
        project_onto_intervals(intervals, intervals, window=0.5)


def test_disjoint_stimuli_is_an_error(tmp_path, gridded):
    df = pd.DataFrame(
        {"stimulus_id": ["elsewhere"], "chunk_idx": [0], "onset": [0.0],
         "offset": [5.0], "model": "m", "feature": "f", "value": [1.0]}
    )
    p = tmp_path / "disjoint.parquet"
    df.to_parquet(p, index=False)
    with pytest.raises(SpaceError, match="disjoint|units"):
        project_onto_intervals(gridded, p, window=0.5)


# --- overlap rule ----------------------------------------------------------


def test_overlap_owned_by_latest_start_and_counted(tmp_path, gridded):
    df = pd.DataFrame(
        {
            "stimulus_id": ["clipA", "clipA"],
            "chunk_idx": [0, 1],
            "onset": [0.0, 1.0],
            "offset": [2.0, 3.0],  # [1,2) is covered by both
            "model": "m",
            "feature": "f",
            "value": [1.0, 2.0],
        }
    )
    p = tmp_path / "overlap.parquet"
    df.to_parquet(p, index=False)
    out, meta = project_onto_intervals(gridded, p, window=0.5)
    # chunk 0 keeps only [0,1): bins 0.0, 0.5
    assert cell(out, "clipA", 0, "vis", "f0") == pytest.approx(0.25)
    # chunk 1 owns [1,3): bins 1.0..2.5
    assert cell(out, "clipA", 1, "vis", "f0") == pytest.approx(1.75)
    assert meta["n_overlapped_bins"] > 0


def test_bins_inside_a_long_interval_survive_a_nested_short_one():
    from psytwill.project import _assign_bins

    iv = pd.DataFrame({"stimulus_id": ["m", "m"], "chunk_idx": [0, 1],
                       "onset": [0.0, 2.0], "offset": [10.0, 3.0]})
    bins = pd.DataFrame({"stimulus_id": ["m"] * 20, "t": [i * 0.5 for i in range(20)]})
    out, n_overlap = _assign_bins(bins, iv)
    owner = dict(zip(out["t"], out["chunk_idx"]))
    assert sorted(owner) == list(bins["t"])  # every bin lies inside [0, 10)
    assert owner[2.0] == owner[2.5] == 1  # the latest-starting containing interval
    assert owner[3.0] == owner[9.5] == 0  # the nested one has ended
    assert n_overlap == 2


def test_bins_between_many_nested_intervals_go_to_the_containing_one():
    from psytwill.project import _assign_bins

    # one long interval holding several short ones, plus a later disjoint one
    iv = pd.DataFrame({"stimulus_id": "m", "chunk_idx": [0, 1, 2, 3, 4],
                       "onset": [0.0, 1.0, 3.0, 5.0, 12.0],
                       "offset": [10.0, 2.0, 4.0, 6.0, 13.0]})
    bins = pd.DataFrame({"stimulus_id": "m", "t": np.arange(0.0, 14.0, 0.5)})
    out, _ = _assign_bins(bins, iv)
    owner = dict(zip(out["t"], out["chunk_idx"]))
    expect = {t: (1 if 1 <= t < 2 else 2 if 3 <= t < 4 else 3 if 5 <= t < 6 else 0)
              for t in np.arange(0.0, 10.0, 0.5)}
    expect.update({12.0: 4, 12.5: 4})
    assert owner == expect  # 10.0-11.5 and 13.0+ lie in no interval


def test_a_word_table_as_index_is_refused_not_truncated(tmp_path, gridded):
    words = pd.DataFrame({"stimulus_id": ["clipA"] * 2, "chunk_idx": [0, 0], "word_idx": [0, 1],
                          "onset": [0.0, 1.0], "offset": [1.0, 3.0], "model": "w",
                          "feature": "w0", "value": [0.1, 0.2]})
    p = tmp_path / "words.parquet"
    words.to_parquet(p, index=False)
    with pytest.raises(InputError, match="chunk_idx"):
        project_onto_intervals(gridded, p, window=0.5)


def test_an_all_nan_model_keeps_its_n_pooled_and_its_rows(tmp_path, intervals):
    rows = [("clipA", t, "vis", "f0", float(t)) for t in np.arange(0, 4, 0.5)]
    rows += [("clipA", t, "gone", "g0", np.nan) for t in np.arange(0, 4, 0.5)]
    p = tmp_path / "g.parquet"
    long_form(rows).to_parquet(p, index=False)
    out, meta = project_onto_intervals(p, intervals, window=0.5)
    assert "gone" in meta["models"]
    n = out[out["feature"] == "gone_n_pooled"]
    assert len(n) == 3 and (n["value"] == 0).all()


@pytest.mark.parametrize("half", ["odd", "even"])
def test_a_model_with_no_bins_in_one_half_keeps_its_rows(tmp_path, intervals, half):
    rows = [("clipA", t, "vis", "f0", float(t)) for t in np.arange(0, 4, 0.5)]
    rows += [("clipA", 0.0, "one", "o0", 1.0)]  # a single bin: rank 0 of [0, 1)
    p = tmp_path / "g.parquet"
    long_form(rows).to_parquet(p, index=False)
    out, meta = project_onto_intervals(p, intervals, window=0.5, bins=half)
    assert "one" in meta["models"]
    assert len(out[out["feature"] == "o0"]) == 3
    assert len(out[out["feature"] == "one_n_pooled"]) == 3
    assert out.loc[out["feature"] == "o0", "extractor"].notna().all()


def test_odd_even_ranks_are_shared_across_models(tmp_path, intervals):
    # in [1, 3) "dense" has bins 1.0..2.5 (ranks 0..3); "sparse" has only
    # 1.5 and 2.5, both odd on the shared clock, so its even half is empty
    rows = [("clipA", t, "dense", "d0", float(t)) for t in np.arange(0, 4, 0.5)]
    rows += [("clipA", t, "sparse", "s0", float(t)) for t in (1.5, 2.5)]
    p = tmp_path / "g.parquet"
    long_form(rows).to_parquet(p, index=False)
    odd, _ = project_onto_intervals(p, intervals, window=0.5, bins="odd")
    even, _ = project_onto_intervals(p, intervals, window=0.5, bins="even")
    assert cell(odd, "clipA", 1, "dense", "d0") == pytest.approx(2.0)  # 1.5, 2.5
    assert cell(odd, "clipA", 1, "sparse", "s0") == pytest.approx(2.0)  # the same ticks
    assert cell(even, "clipA", 1, "dense", "d0") == pytest.approx(1.5)  # 1.0, 2.0
    assert np.isnan(cell(even, "clipA", 1, "sparse", "s0"))
    assert cell(even, "clipA", 1, "sparse", "sparse_n_pooled") == 0.0


@pytest.mark.parametrize("window", [0.0, -0.5])
def test_window_must_be_positive(gridded, intervals, window):
    with pytest.raises(InputError, match="window"):
        project_onto_intervals(gridded, intervals, window=window)


def _assign_bins_scan_reference(bins, intervals):
    """The earlier _assign_bins: a boolean slice of the interval index per stimulus."""
    import heapq

    out = []
    n_overlap = 0
    for sid, grp in bins.groupby("stimulus_id", observed=True):
        iv = intervals[intervals["stimulus_id"] == sid]
        if iv.empty:
            continue
        onsets = iv["onset"].to_numpy()
        offsets = iv["offset"].to_numpy()
        t = grp["t"].to_numpy()
        pos = np.searchsorted(onsets, t, side="right") - 1
        reach = np.maximum.accumulate(offsets)
        ok = (pos >= 0) & (t < reach[np.clip(pos, 0, None)])
        owner = pos.copy()
        walk = np.flatnonzero(ok & (t >= offsets[np.clip(pos, 0, None)]))
        heap: list[int] = []
        k = 0
        for i in walk[np.argsort(t[walk], kind="stable")]:
            while k <= pos[i]:
                heapq.heappush(heap, -k)
                k += 1
            while offsets[-heap[0]] <= t[i]:
                heapq.heappop(heap)
            owner[i] = -heap[0]
        prev = owner - 1
        overlapped = ok & (prev >= 0) & (t < reach[np.clip(prev, 0, None)])
        n_overlap += int(overlapped.sum())
        pos = owner
        sel = grp.loc[ok].copy()
        sel["chunk_idx"] = iv["chunk_idx"].to_numpy()[pos[ok]]
        out.append(sel)
    if not out:
        raise SpaceError("No grid bin fell inside any interval.")
    return pd.concat(out, ignore_index=True), n_overlap


@pytest.mark.parametrize("categorical", [False, True])
def test_assign_bins_matches_the_per_stimulus_scan(categorical):
    from psytwill.project import _assign_bins

    rng = np.random.default_rng(7)
    rows = []
    for s in ("b", "a", "c", "only-intervals"):
        on = np.sort(rng.uniform(0, 20, 12))
        for j, o in enumerate(on):  # overlapping and nested spans
            rows.append(dict(stimulus_id=s, chunk_idx=j, onset=o, offset=o + rng.uniform(0.2, 6.0)))
    iv = (pd.DataFrame(rows).sort_values(["stimulus_id", "onset", "chunk_idx"]).reset_index(drop=True))
    t = np.arange(0.0, 24.0, 0.5)
    bins = pd.DataFrame({"stimulus_id": np.repeat(["c", "a", "b", "no-intervals"], len(t)),
                         "t": np.tile(t, 4)}).sample(frac=1.0, random_state=1)  # shuffled, non-range index
    if categorical:
        bins["stimulus_id"] = bins["stimulus_id"].astype("category")
    got, n = _assign_bins(bins, iv)
    ref, n_ref = _assign_bins_scan_reference(bins, iv)
    assert n == n_ref > 0
    pd.testing.assert_frame_equal(got, ref)
    one = bins[bins["stimulus_id"] == "a"].head(1)  # a single bin
    pd.testing.assert_frame_equal(_assign_bins(one, iv)[0], _assign_bins_scan_reference(one, iv)[0])
    with pytest.raises(SpaceError, match="No grid bin fell inside any interval"):
        _assign_bins(bins[bins["stimulus_id"] == "no-intervals"], iv)
