"""Packing short-file corpora into grid-aligned extraction units."""

import pytest

from psytwill.staging import (
    Segment,
    item_units,
    layout_unit,
    normalize_gigaspeech_text,
    normalize_librispeech_text,
    pack_groups,
    split_recordings,
)


def seg(i, group, dur, text=""):
    return Segment(segment=f"s{i:03d}", group=group, duration=dur, text=text)


class TestLayoutUnit:
    def test_every_onset_on_grid_and_gap_respected(self):
        segs = [seg(0, "g", 1.3), seg(1, "g", 0.51), seg(2, "g", 7.0)]
        u = layout_unit("u000", segs, hop=0.5, gap=0.5)
        assert u.onsets == [0.0, 2.0, 3.5]
        for k in range(1, len(segs)):
            assert u.onsets[k] - u.offsets[k - 1] >= 0.5 - 1e-9
            assert abs(u.onsets[k] / 0.5 - round(u.onsets[k] / 0.5)) < 1e-9
        assert u.duration == 11.0  # 3.5 + 7.0 + 0.5 gap, already on grid

    def test_unit_length_is_whole_frames(self):
        u = layout_unit("u", [seg(0, "g", 0.48)], hop=0.5, gap=0.5)
        assert u.duration == 1.0

    def test_empty(self):
        u = layout_unit("u", [], hop=0.5, gap=0.5)
        assert u.duration == 0.0 and u.onsets == []

    def test_bad_params(self):
        with pytest.raises(ValueError):
            layout_unit("u", [], hop=0.0)


class TestPackGroups:
    def test_groups_never_split_and_target_respected(self):
        groups = [(f"g{k}", [seg(k * 10 + j, f"g{k}", 4.0) for j in range(4)])
                  for k in range(5)]  # each group ~ 4 x (4 + 0.5) = 18 s
        units = pack_groups(groups, target=40.0)
        assert [len(u.segments) for u in units] == [8, 8, 4]
        for u in units:
            assert u.duration <= 40.0
            groups_in = {s.group for s in u.segments}
            for g in groups_in:  # whole group present
                assert sum(s.group == g for s in u.segments) == 4

    def test_oversize_group_gets_its_own_unit(self):
        groups = [("a", [seg(0, "a", 2.0)]), ("big", [seg(1, "big", 100.0)]),
                  ("b", [seg(2, "b", 2.0)])]
        units = pack_groups(groups, target=10.0)
        assert [[s.group for s in u.segments] for u in units] == [["a"], ["big"], ["b"]]

    def test_deterministic_ids_with_prefix(self):
        groups = [("a", [seg(0, "a", 1.0)]), ("b", [seg(1, "b", 1.0)])]
        units = pack_groups(groups, target=1.0, unit_prefix="spk12-")
        assert [u.unit for u in units] == ["spk12-000", "spk12-001"]
        assert pack_groups(groups, target=1.0, unit_prefix="spk12-")[0].onsets == units[0].onsets

    def test_group_mismatch_refused(self):
        with pytest.raises(ValueError, match="carries group"):
            pack_groups([("a", [seg(0, "b", 1.0)])], target=5.0)

    def test_empty_groups_skipped(self):
        assert pack_groups([("a", [])], target=5.0) == []


class TestItemUnits:
    """E5's "re-extract per item" (DECIDED 2026-11-13): one unit per item, no neighbour."""

    def test_one_unit_per_group(self):
        groups = [("w1", [seg(0, "w1", 0.6)]), ("w2", [seg(1, "w2", 0.7)]), ("w3", [seg(2, "w3", 1.2)])]
        units = item_units(groups, unit_prefix="echo-")
        assert [u.unit for u in units] == ["echo-w1", "echo-w2", "echo-w3"]
        assert [[s.group for s in u.segments] for u in units] == [["w1"], ["w2"], ["w3"]]
        assert all(u.onsets[0] == 0.0 for u in units)

    def test_no_trailing_gap_only_grid_rounding(self):
        # a packed unit ends one gap after the item (1.0 s here); an item unit
        # ends on the first grid point at or after it, so < one hop of padding
        u = item_units([("w", [seg(0, "w", 0.48)])], hop=0.5, gap=0.5)[0]
        assert u.duration == 0.5
        assert item_units([("w", [seg(0, "w", 1.0)])], hop=0.5)[0].duration == 1.0
        assert layout_unit("u", [seg(0, "w", 0.48)], hop=0.5, gap=0.5).duration == 1.0  # unchanged

    def test_a_multi_file_group_keeps_its_internal_gap(self):
        u = item_units([("ch", [seg(0, "ch", 1.3), seg(1, "ch", 0.51)])], hop=0.5, gap=0.5)[0]
        assert u.onsets == [0.0, 2.0] and u.duration == 3.0  # 2.0 + 0.51, up to the grid

    def test_ids_are_native_ids_and_unique(self):
        with pytest.raises(ValueError, match="native id"):
            item_units([("Bad Key", [seg(0, "Bad Key", 1.0)])])
        with pytest.raises(ValueError, match="twice"):
            item_units([("a", [seg(0, "a", 1.0)]), ("a", [seg(1, "a", 1.0)])])
        with pytest.raises(ValueError, match="native id"):  # `$` would let a trailing newline through
            item_units([("a\n", [seg(0, "a\n", 1.0)])])

    def test_group_mismatch_refused_and_empty_skipped(self):
        with pytest.raises(ValueError, match="carries group"):
            item_units([("a", [seg(0, "b", 1.0)])])
        assert item_units([("a", [])]) == []


class TestTextNormalisation:
    def test_gigaspeech_tokens(self):
        t = "HELLO <COMMA> WORLD <PERIOD> <SIL> REALLY <QUESTIONMARK> YES <EXCLAMATIONPOINT>"
        assert normalize_gigaspeech_text(t) == "hello, world. really? yes!"

    def test_gigaspeech_punctuation_after_a_dropped_tag_attaches(self):
        assert normalize_gigaspeech_text("SO <NOISE> <COMMA> WELL  <PERIOD>") == "so, well."

    def test_librispeech_lowercases_only(self):
        assert normalize_librispeech_text("THE  QUICK BROWN ") == "the quick brown"


class TestSplitRecordings:
    def _rows(self, unit):
        return [{"segment": s.segment, "group": s.group, "onset": on, "offset": on + s.duration}
                for s, on in zip(unit.segments, unit.onsets)]

    def test_each_group_becomes_a_unit_laid_out_as_item_units_would(self):
        groups = [("ch1", [seg(0, "ch1", 3.2), seg(1, "ch1", 2.1)]), ("ch2", [seg(2, "ch2", 4.4)])]
        packed = pack_groups(groups, target=600.0, unit_prefix="spk1-")[0]
        pieces = split_recordings(packed.unit, self._rows(packed), unit_id=lambda g: f"spk1-{g}",
                                  old_duration=packed.duration)
        fresh = item_units(groups, unit_id=lambda g: f"spk1-{g}")
        assert [p.new_unit for p in pieces] == [u.unit for u in fresh] == ["spk1-ch1", "spk1-ch2"]
        for p, u in zip(pieces, fresh):
            assert list(p.onsets) == u.onsets and p.duration == u.duration
            assert p.shift % 0.5 == 0 and not p.unchanged
        assert pieces[1].shift == packed.onsets[2]

    def test_a_one_group_unit_is_unchanged(self):
        u = layout_unit("spk1-000", [seg(0, "ch1", 3.0)])
        (p,) = split_recordings(u.unit, self._rows(u), unit_id=lambda g: "x", old_duration=u.duration)
        assert p.unchanged and p.new_unit == "spk1-000" and p.duration == u.duration and p.shift == 0
        (q,) = split_recordings(u.unit, self._rows(u), unit_id=lambda g: f"clip-{g}", old_duration=u.duration,
                                keep_single=False)  # a clip corpus: the id must become the clip's
        assert not q.unchanged and q.new_unit == "clip-ch1" and q.duration == 3.0

    def test_refusals(self):
        rows = [{"segment": "a", "group": "g1", "onset": 0.0, "offset": 1.0},
                {"segment": "b", "group": "g2", "onset": 1.5, "offset": 2.0},
                {"segment": "c", "group": "g1", "onset": 2.5, "offset": 3.0}]
        with pytest.raises(ValueError, match="not contiguous"):
            split_recordings("u", rows, unit_id=lambda g: g, old_duration=3.5)
        off_grid = [{"segment": "a", "group": "g1", "onset": 0.0, "offset": 1.0},
                    {"segment": "b", "group": "g2", "onset": 1.7, "offset": 2.0}]
        with pytest.raises(ValueError, match="off the"):
            split_recordings("u", off_grid, unit_id=lambda g: g, old_duration=2.5)
        wide = [{"segment": "a", "group": "g1", "onset": 0.0, "offset": 1.0},
                {"segment": "b", "group": "g1", "onset": 5.0, "offset": 6.0},  # a 4 s gap, not the 0.5 s rule
                {"segment": "c", "group": "g2", "onset": 7.0, "offset": 8.0}]
        with pytest.raises(ValueError, match="cannot carry"):
            split_recordings("u", wide, unit_id=lambda g: g, old_duration=8.5)
        with pytest.raises(ValueError, match="native id"):
            split_recordings("u", rows[:2], unit_id=lambda g: g.upper(), old_duration=2.5)
        with pytest.raises(ValueError, match="twice"):
            split_recordings("u", rows[:2], unit_id=lambda g: "same", old_duration=2.5)


# --- the pre-incremental implementations, as equivalence references -------------------------

def _ref_pack_groups(groups, *, target, hop=0.5, gap=0.5, unit_prefix="u"):
    if target <= 0:
        raise ValueError(f"target must be positive, got {target}")
    units, current = [], []

    def flush():
        if current:
            units.append(layout_unit(f"{unit_prefix}{len(units):03d}", current, hop=hop, gap=gap))
            current.clear()

    for key, segs in groups:
        if not segs:
            continue
        for s in segs:
            if s.group != key:
                raise ValueError(f"segment {s.segment!r} carries group {s.group!r}, listed under {key!r}")
        trial = layout_unit("trial", current + list(segs), hop=hop, gap=gap)
        if current and trial.duration > target:
            flush()
        current.extend(segs)
    flush()
    return units


def _ref_split_groups(old_unit, rows):
    # the grouping step of split_recordings before the set lookup
    ordered = sorted(rows, key=lambda r: float(r["onset"]))
    groups = []
    for r in ordered:
        g = str(r["group"])
        if groups and groups[-1][0] == g:
            groups[-1][1].append(r)
        elif any(k == g for k, _ in groups):
            raise ValueError(f"{old_unit}: group {g!r} is not contiguous in onset order")
        else:
            groups.append((g, [r]))
    return groups


def _outcome(fn, *a, **kw):
    try:
        return "ok", fn(*a, **kw)
    except Exception as exc:  # the refusal must be the same exception and message
        return type(exc).__name__, str(exc)


def _random_groups(rng, n_groups, *, max_segs=4):
    groups, i = [], 0
    for g in range(n_groups):
        k = int(rng.integers(0, max_segs + 1))  # 0 = an empty group (skipped)
        segs = []
        for _ in range(k):
            dur = float(rng.choice([rng.uniform(0, 3), rng.integers(0, 7) * 0.5, 0.1 * rng.integers(1, 30), 0.0]))
            segs.append(seg(i, f"g{g}", dur))
            i += 1
        groups.append((f"g{g}", segs))
    return groups


@pytest.mark.parametrize("seed", range(40))
def test_pack_groups_matches_relayout_reference(seed):
    import numpy as np

    rng = np.random.default_rng(seed)
    groups = _random_groups(rng, int(rng.integers(0, 60)))
    for target in (0.5, 1.0, 3.0, 7.25, 20.0, 1e9):
        for hop, gap in ((0.5, 0.5), (0.1, 0.3), (0.5, 0.0), (0.25, 1.0), (1 / 3, 0.2)):
            want = _ref_pack_groups(groups, target=target, hop=hop, gap=gap, unit_prefix="x-")
            got = pack_groups(groups, target=target, hop=hop, gap=gap, unit_prefix="x-")
            assert got == want  # Unit is a dataclass: ids, segments, onsets and durations exactly
            assert pack_groups(iter(groups), target=target, hop=hop, gap=gap, unit_prefix="x-") == want


@pytest.mark.parametrize("case", [
    dict(groups=[("a", [seg(0, "a", 1.0)])], target=0.0),
    dict(groups=[("a", [seg(0, "a", 1.0)])], target=5.0, gap=-0.5),
    dict(groups=[("a", [seg(0, "a", 1.0)])], target=5.0, hop=0.0),
    dict(groups=[("a", [])], target=5.0, hop=0.0),  # nothing to lay out: no refusal either way
    dict(groups=[("a", [seg(0, "a", 1.0)]), ("b", [seg(1, "a", 1.0)])], target=5.0),
    dict(groups=[("a", [seg(0, "a", 1.0)]), ("b", [seg(1, "b", float("nan"))]), ("c", [seg(2, "c", 1.0)])],
         target=5.0),
    dict(groups=[("a", [seg(0, "a", 1.0)]), ("b", [seg(1, "b", float("inf"))])], target=5.0),
    dict(groups=[("a", [seg(0, "a", float("nan")), seg(1, "a", 1.0)])], target=5.0),
])
def test_pack_groups_refusals_match_reference(case):
    case = dict(case)
    groups = case.pop("groups")
    assert _outcome(pack_groups, groups, **case) == _outcome(_ref_pack_groups, groups, **case)


@pytest.mark.parametrize("seed", range(30))
def test_split_recordings_matches_any_scan_reference(seed):
    import random

    import numpy as np

    rng = np.random.default_rng(seed)
    groups = [g for g in _random_groups(rng, int(rng.integers(1, 40))) if g[1]]
    if not groups:
        return
    (unit, *_) = pack_groups(groups, target=1e9, unit_prefix="p-")
    rows = [{"segment": s.segment, "group": s.group, "onset": on, "offset": on + s.duration}
            for s, on in zip(unit.segments, unit.onsets)]
    r = random.Random(seed)
    variants = [rows, list(reversed(rows))]
    if len(rows) > 2:  # a group re-appearing later: not contiguous
        bad = [dict(x) for x in rows]
        bad[-1]["group"] = bad[0]["group"]
        variants.append(bad)
        mixed = [dict(x) for x in rows]  # int-like and str group keys compare as strings
        for x in mixed:
            x["group"] = int(x["group"][1:]) if r.random() < 0.5 else x["group"][1:]
        variants.append(mixed)
    for rs in variants:
        ref = _outcome(_ref_split_groups, unit.unit, rs)
        got = _outcome(split_recordings, unit.unit, rs, unit_id=lambda g: f"p-{g}", old_duration=unit.duration)
        if ref[0] != "ok":
            assert ref[0] == "ValueError" and got == ref
        else:
            assert got[0] == "ok"
            assert [(p.group, p.segments) for p in got[1]] == \
                [(g, tuple(str(x["segment"]) for x in grs)) for g, grs in ref[1]]
