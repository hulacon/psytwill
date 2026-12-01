"""Fit <-> projection parity: is a release's stimulus set read the way its fits were?

A block is fitted on one set of producer cells (the fit corpora) and projects
another (the consumer's stimuli). The projection is only the same space if each
member's cells were made the same way on both sides. The **parity key** says
what "the same way" means, per member. It is read from each cell's sidecar
fields, never from text:

* ``checkpoint`` and ``preprocessing``: the model and what it saw;
* the gate: ``speech_gate``, ``speech_gate_min``, ``speech_gate_window_sec``;
* the window: ``window_sec``, and the Contract B 1.4 window labels
  (``labels.default.window_sec`` / ``window_align``, the alignment);
* framing stage 0: ``input.framing.stage0`` / ``stage0_version`` (V / D cells);
* ``layout``: ``packed`` when the cell's features table records segments
  (several recordings in one file), else ``per_recording``. The segment files'
  sha256s are the table's own record and are not compared across sides.

The producer package version is recorded, not compared: a version bump that
leaves these fields alone does not change a member's output (Contract B).

The framing box is per file, and the two sides frame different files, so it is
not compared across sides. Each video cell's recorded box (crop, stored size,
pixel aspect) is checked against **its own framing table's** row for that file
instead. The table's version and sha256 are recorded, not compared, so a new
table version does not flag cells whose boxes did not change.

Parity **warns and never refuses**. A warning has one of two kinds:

* ``undeclared``: a field present on one side is missing on the other (a record
  gap: the value may well be the same);
* ``differs``: both sides declare the field, with different values.

and one scope: ``fit_vs_projection`` (a value the projection reads that no fit
cell has), ``within_fit`` / ``within_projection`` (one side mixes values for a
member), ``box`` (a cell not framed as its table frames that file) or
``since_write`` (the fit cells changed after the release recorded them).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
from typing import Any, Iterable, Sequence

from psytwill.sidecar import STILL_FRAME_SOURCE, VIDEO_INPUT_TYPES, find_sidecar

#: The parity key fields, in report order.
PARITY_FIELDS = ("checkpoint", "preprocessing", "speech_gate", "speech_gate_min", "speech_gate_window_sec",
                 "window_sec", "label_window_sec", "label_window_align", "stage0", "stage0_version", "layout")
#: The two warning kinds (rule 8.1).
WARNING_KINDS = ("undeclared", "differs")
#: Pixel-aspect tolerance when a recorded box is checked against its table row.
SAR_TOL = 1e-5
#: Threads for reading cell sidecars (I/O bound; a release reads ~1e5 of them).
READ_THREADS = 16


def _canon(v: Any) -> str:
    """A field value as canonical JSON text (``null`` = absent), for comparing and storing."""
    return json.dumps(v, sort_keys=True)


def member_model(member: str) -> str:
    """The producer model a block member is read from: itself, or the model a
    declared split member is cut from (``faces_extent`` -> ``faces``,
    :data:`psytwill.space.MEMBER_SPLITS`). Never a name-prefix guess: a member
    a table does not carry (``speech_rate``) is not read from a model whose name
    prefixes it (``speech``)."""
    from psytwill.space import member_source

    return member_source(member)[0]


def cell_sidecar(csv_path: str | Path, model: str) -> Path | None:
    """The sidecar of one producer cell that records ``model``.

    The Contract B family rule first (``<base>.meta.json`` beside
    ``<base>[_<table>].csv``); then ``<dir>/<prefix><model>.meta.json``, for a
    cell whose table names carry a prefix before the model
    (``transcript_<model>_words.csv`` -> ``transcript_<model>.meta.json``).
    """
    p = Path(csv_path)
    found = find_sidecar(p)
    if found is not None and _records_model(found, model):
        return found
    stem = p.name[:-4] if p.name.endswith(".csv") else p.name
    starts = [i for i in range(len(stem)) if stem.startswith(model, i)
              and (i == 0 or stem[i - 1] == "_")
              and (i + len(model) == len(stem) or stem[i + len(model)] == "_")]
    for i in reversed(starts):
        cand = p.parent / f"{stem[:i + len(model)]}.meta.json"
        if cand.exists():
            return cand
    cand = p.parent / f"{model}.meta.json"
    return cand if cand.exists() else found


_JSON_CACHE: dict[str, Any] = {}


def _read_json(path: str | Path) -> Any:
    key = str(path)
    if key not in _JSON_CACHE:
        try:
            _JSON_CACHE[key] = json.loads(Path(path).read_text())
        except (OSError, ValueError) as e:
            _JSON_CACHE[key] = {"_error": f"{type(e).__name__}: {e}"}
    return _JSON_CACHE[key]


def _records_model(path: Path, model: str) -> bool:
    meta = _read_json(path)
    return isinstance(meta, dict) and isinstance((meta.get("models") or {}).get(model), dict)


def clear_cache() -> None:
    """Forget the sidecars and framing tables read so far (they are cached per process)."""
    _JSON_CACHE.clear()
    _TABLE_ROWS.clear()


def cell_key(sidecar: dict, model: str, *, layout: str | None = None) -> dict[str, Any]:
    """The parity key of one model in one cell sidecar; a missing field is ``None``."""
    m = (sidecar.get("models") or {}).get(model) or {}
    lab = (m.get("labels") or {}).get("default") or {}
    inp = sidecar.get("input") if isinstance(sidecar.get("input"), dict) else {}
    fr = inp.get("framing") if isinstance(inp.get("framing"), dict) else {}
    return {"checkpoint": m.get("checkpoint"), "preprocessing": m.get("preprocessing"),
            "speech_gate": m.get("speech_gate"), "speech_gate_min": m.get("speech_gate_min"),
            "speech_gate_window_sec": m.get("speech_gate_window_sec"), "window_sec": m.get("window_sec"),
            "label_window_sec": lab.get("window_sec"), "label_window_align": lab.get("window_align"),
            "stage0": fr.get("stage0"), "stage0_version": fr.get("stage0_version"), "layout": layout}


_TABLE_ROWS: dict[str, tuple[dict, dict]] = {}


def _framing_rows(table: str) -> tuple[dict, dict]:
    """A framing table's rows, keyed by path as written and by resolved path."""
    if table not in _TABLE_ROWS:
        with open(table, newline="") as fh:
            rows = {r["path"]: r for r in csv.DictReader(fh)}
        _TABLE_ROWS[table] = (rows, {str(Path(p).resolve()): r for p, r in rows.items()})
    return _TABLE_ROWS[table]


def box_differences(record: dict, row: dict) -> list[str]:
    """How a cell's recorded box differs from its framing-table row (empty = the same):
    crop edges, stored size, pixel aspect."""
    out = []
    crop = record.get("crop") or {}
    for e in ("left", "right", "top", "bottom"):
        if int(crop.get(e, -1)) != int(row[f"crop_{e}"]):
            out.append(f"crop_{e} {crop.get(e)} vs {row[f'crop_{e}']}")
    if list(record.get("stored_wh") or []) != [int(row["width"]), int(row["height"])]:
        out.append(f"stored_wh {record.get('stored_wh')} vs {[int(row['width']), int(row['height'])]}")
    if record.get("pixel_aspect") is None or abs(float(record["pixel_aspect"]) - float(row["sar"])) > SAR_TOL:
        out.append(f"pixel_aspect {record.get('pixel_aspect')} vs {row['sar']}")
    return out


def box_check(sidecar: dict) -> tuple[str, str] | None:
    """Check a video cell's recorded box(es) against its own framing table.

    ``None`` when there is nothing to check or every box matches its row.
    Nothing to check: a still, an input that is not video, or a cell that does
    not read frames (an audio or text producer reading a video file's sound
    track: no framing record, and not viz2psy). else ``(kind, why)`` with kind ``undeclared``
    (no stage 0, no table on disk, a file missing from it, a row that records
    an error) or ``differs``.
    """
    inp = sidecar.get("input") if isinstance(sidecar.get("input"), dict) else {}
    fr = inp.get("framing") if isinstance(inp.get("framing"), dict) else {}
    if inp.get("type") not in VIDEO_INPUT_TYPES or fr.get("frame_source") == STILL_FRAME_SOURCE:
        return None
    if not fr and sidecar.get("extractor") != "viz2psy":
        return None
    if "stage0" not in fr:
        return ("undeclared", "no stage 0 recorded")
    table = fr.get("framing_table")
    if not table or not Path(table).is_file():
        return ("undeclared", f"framing table {table!r} is not on disk")
    by_path, by_real = _framing_rows(table)
    if inp.get("type") == "video_set":
        records = [v for v in inp.get("videos") or [] if isinstance(v, dict)]
        if not records:
            return ("undeclared", "a video set with no per-file records")
    else:
        records = [{**fr, "path": inp.get("path")}]
    for rec in records:
        p = str(rec.get("path"))
        row = by_path.get(p) or by_path.get(os.path.abspath(p)) or by_real.get(str(Path(p).resolve()))
        if row is None:
            return ("undeclared", f"{Path(p).name} has no row in {Path(table).name}")
        if row.get("error"):
            return ("undeclared", f"{Path(p).name}: its row in {Path(table).name} records an error")
        diff = box_differences(rec, row)
        if diff:
            return ("differs", f"{Path(p).name}: " + "; ".join(diff))
    return None


def reads_frames(sidecar: dict) -> bool:
    """A video cell whose producer reads its frames (so it has a box to check)."""
    inp = sidecar.get("input") if isinstance(sidecar.get("input"), dict) else {}
    fr = inp.get("framing") if isinstance(inp.get("framing"), dict) else {}
    return (inp.get("type") in VIDEO_INPUT_TYPES and fr.get("frame_source") != STILL_FRAME_SOURCE
            and (bool(fr) or sidecar.get("extractor") == "viz2psy"))


def table_layout(table: str | Path) -> str:
    """``packed`` when a features table records segments (several recordings per
    file), else ``per_recording``."""
    meta = _read_json(Path(table).with_suffix(".meta.json"))
    return "packed" if isinstance(meta, dict) and meta.get("segments") else "per_recording"


def table_cells(table: str | Path, members: Sequence[str]) -> list[tuple[Path | None, str, tuple[str, ...], str]]:
    """The producer cells a features table aggregates, for the given block members:
    ``[(cell sidecar, model, members it feeds, csv path), ...]``."""
    meta = _read_json(Path(table).with_suffix(".meta.json"))
    if not isinstance(meta, dict) or "_error" in meta:
        raise FileNotFoundError(f"{table}: its sidecar {Path(table).with_suffix('.meta.json')} cannot be read "
                                "(the cells it aggregates are named there)")
    source = {m: member_model(m) for m in members}
    out = []
    for e in meta.get("inputs") or []:
        for model in e.get("models") or {}:
            fed = tuple(m for m in members if source[m] == model)
            if fed:
                out.append((cell_sidecar(e["path"], model), model, fed, e["path"]))
    return out


def side_summary(tables: Sequence[tuple[str, str | Path, Sequence[str]]], *, label: str = "") -> dict:
    """Read every cell of the given features tables and summarise its parity keys.

    ``tables`` is ``[(block, features table, block members), ...]``. Returns
    ``{"keys": {block: {member: {field: {value: n_cells}}}}, "where": {...},
    "box": [...], "unread": [...], "n_cells": int}``. A value is canonical JSON
    text (``null`` = the field is absent), so the keys can be stored and compared
    as written. ``where`` holds up to
    three table names per (block, member, field, value), for the report.
    """
    jobs = []
    unread: Counter = Counter()
    for block, table, members in tables:
        try:
            cells = table_cells(table, members)
        except FileNotFoundError as e:
            for m in members:
                unread[(block, m, str(e))] += 1
            continue
        layout = table_layout(table)
        for sc, model, fed, csv_path in cells:
            jobs.append((block, str(table), sc, model, fed, layout, csv_path))
    paths = sorted({str(j[2]) for j in jobs if j[2] is not None})
    with ThreadPoolExecutor(READ_THREADS) as ex:
        list(ex.map(_read_json, paths))
    keys: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    where: dict = defaultdict(set)
    box: Counter = Counter()
    box_example: dict = {}
    box_checked: Counter = Counter()
    for block, table, sc, model, fed, layout, csv_path in jobs:
        meta = None if sc is None else _read_json(sc)
        if not isinstance(meta, dict) or "_error" in meta or not isinstance((meta.get("models") or {}).get(model), dict):
            why = ("no sidecar" if sc is None else meta.get("_error") if isinstance(meta, dict) and "_error" in meta
                   else "the sidecar does not record the model")
            for m in fed:
                unread[(block, m, why)] += 1
            continue
        k = cell_key(meta, model, layout=layout)
        name = Path(table).name if not label else f"{label}:{Path(table).name}"
        for m in fed:
            for f in PARITY_FIELDS:
                v = _canon(k[f])
                keys[block][m][f][v] += 1
                if len(where[(block, m, f, v)]) < 3:
                    where[(block, m, f, v)].add(name)
        if reads_frames(meta):
            for m in fed:
                box_checked[(block, m)] += 1
        bc = box_check(meta)
        if bc is not None:
            for m in fed:
                box[(block, m, bc[0])] += 1
                box_example.setdefault((block, m, bc[0]), f"{Path(csv_path).parent.name}: {bc[1]}")
    asked = {(b, m) for b, _, ms in tables for m in ms}
    for b, m in sorted(asked):
        if m not in keys.get(b, {}) and not any(k[0] == b and k[1] == m for k in unread):
            unread[(b, m, f"no cell in these tables records its model {member_model(m)!r}")] += 1
    return {
        "keys": {b: {m: {f: dict(c) for f, c in fs.items()} for m, fs in ms.items()} for b, ms in keys.items()},
        "where": {k: sorted(v) for k, v in where.items()},
        "box": [{"block": b, "member": m, "kind": kind, "n_cells": n, "example": box_example[(b, m, kind)]}
                for (b, m, kind), n in sorted(box.items())],
        "unread": [{"block": b, "member": m, "why": w, "n_cells": n} for (b, m, w), n in sorted(unread.items())],
        "box_checked": {f"{b}.{m}": n for (b, m), n in sorted(box_checked.items())},
        "n_cells": len(jobs),
    }


def fit_tables(release_meta: dict) -> list[tuple[str, str, list[str]]]:
    """``[(block, features table, members), ...]`` of every block a release pins."""
    out = []
    for b, e in release_meta["blocks"].items():
        manifest = _read_json(e["manifest"])
        for t in manifest.get("inputs") or []:
            out.append((b, t, list(e["members"])))
    return out


def family_tables(family_meta: dict, release_meta: dict) -> list[tuple[str, str, list[str]]]:
    """``[(block, features table, members read), ...]`` of a ``release project`` family."""
    out = []
    for g in (family_meta.get("input") or {}).get("grains", {}).values():
        members = [m for m in release_meta["blocks"][g["block"]]["members"] if m not in set(g.get("members_absent") or [])]
        for t in g["features"]:
            out.append((g["block"], t, members))
    return out


def _kind(extra: Iterable[str], base: Iterable[str]) -> str:
    """``differs`` when a declared value meets a different declared value, else ``undeclared``."""
    null = _canon(None)
    return "differs" if any(v != null for v in extra) and any(v != null for v in base) else "undeclared"


def _decoded(counts: dict[str, int]) -> list[list]:
    return [[json.loads(v), n] for v, n in sorted(counts.items())]


def _where(summary: dict, block: str, member: str, field: str, values: Iterable[str]) -> dict:
    return {v: summary.get("where", {}).get((block, member, field, v), []) for v in values}


def within_warnings(summary: dict, scope: str) -> list[dict]:
    """A member whose cells on one side carry more than one value of a field."""
    out = []
    for b, ms in summary["keys"].items():
        for m, fs in ms.items():
            for f in PARITY_FIELDS:
                vals = fs.get(f, {})
                if len(vals) > 1:
                    out.append({"kind": "undeclared" if _canon(None) in vals else "differs", "scope": scope,
                                "block": b, "member": m, "field": f,
                                ("fit" if scope == "within_fit" else "projection"): _decoded(vals),
                                "where": _where(summary, b, m, f, vals)})
    return out


def compare(fit_keys: dict, proj: dict, *, scope: str = "fit_vs_projection") -> list[dict]:
    """Warnings for every (block, member, field) where the projection reads a value
    no fit cell has. ``fit_keys`` is a summary's ``keys`` (or a release's
    recorded ``parity.fit``); ``proj`` is a :func:`side_summary`."""
    out = []
    for b, ms in proj["keys"].items():
        for m, fs in ms.items():
            fit_fs = (fit_keys.get(b) or {}).get(m)
            if fit_fs is None:
                out.append({"kind": "undeclared", "scope": scope, "block": b, "member": m, "field": "member",
                            "fit": [], "projection": [], "where": {},
                            "why": "the release records no fit cell for this member"})
                continue
            for f in PARITY_FIELDS:
                pv, fv = fs.get(f, {}), fit_fs.get(f, {})
                extra = sorted(set(pv) - set(fv))
                if extra:
                    out.append({"kind": _kind(extra, fv), "scope": scope, "block": b, "member": m, "field": f,
                                "fit": _decoded(fv), "projection": _decoded({v: pv[v] for v in extra}),
                                "where": _where(proj, b, m, f, extra)})
    return out


def box_warnings(summary: dict, side: str) -> list[dict]:
    return [{"kind": r["kind"], "scope": "box", "side": side, "block": r["block"], "member": r["member"],
             "field": "box", "n_cells": r["n_cells"], "example": r["example"]} for r in summary["box"]]


def unread_warnings(summary: dict, side: str) -> list[dict]:
    return [{"kind": "undeclared", "scope": f"unread_{side}", "block": r["block"], "member": r["member"],
             "field": "sidecar", "n_cells": r["n_cells"], "why": r["why"]} for r in summary["unread"]]


def fit_record(release_meta: dict) -> dict:
    """What ``release write`` records: the fit side's keys and its own warnings."""
    s = side_summary(fit_tables(release_meta))
    warnings = within_warnings(s, "within_fit") + box_warnings(s, "fit") + unread_warnings(s, "fit")
    return {"fields": list(PARITY_FIELDS), "n_fit_cells": s["n_cells"], "box_checked": s["box_checked"],
            "fit": s["keys"], "warnings": warnings}


def projection_warnings(fit_keys: dict, tables: Sequence[tuple[str, str, Sequence[str]]],
                        *, label: str = "") -> tuple[list[dict], int, int]:
    """Warnings for one projection's inputs against the fit keys; its cell count; and
    how many (cell, member) reads had a framing box to check."""
    s = side_summary(tables, label=label)
    w = (compare(fit_keys, s) + within_warnings(s, "within_projection") + box_warnings(s, "projection")
         + unread_warnings(s, "projection"))
    return w, s["n_cells"], sum(s["box_checked"].values())


def since_write(recorded: dict, now: dict) -> list[dict]:
    """Fit-side keys that changed after the release recorded them, either way."""
    out = []
    for b in sorted(set(recorded) | set(now)):
        for m in sorted(set(recorded.get(b, {})) | set(now.get(b, {}))):
            r, n = recorded.get(b, {}).get(m, {}), now.get(b, {}).get(m, {})
            for f in PARITY_FIELDS:
                if r.get(f, {}) != n.get(f, {}):
                    out.append({"kind": _kind(set(n.get(f, {})) ^ set(r.get(f, {})), set(r.get(f, {}))),
                                "scope": "since_write", "block": b, "member": m, "field": f,
                                "fit": _decoded(r.get(f, {})), "now": _decoded(n.get(f, {}))})
    return out


def describe(w: dict) -> str:
    """One printable line per warning."""
    head = f"{w['kind']} [{w['scope']}] {w['block']}.{w['member']} {w['field']}"
    if w["scope"] == "box" or w["scope"].startswith("unread_"):
        return f"{head}: {w['n_cells']} {w.get('side', w['scope'][7:])} cell(s); " + (w.get("example") or w.get("why", ""))
    if w["scope"] == "since_write":
        return f"{head}: recorded {_short(w['fit'])}, now {_short(w['now'])}"
    if "why" in w:
        return f"{head}: {w['why']}"
    side = "projection" if "projection" in w and w["scope"] != "within_fit" else "fit"
    msg = f"{head}: {side} {_short(w[side])}"
    if w["scope"] == "fit_vs_projection":
        msg += f" vs fit {_short(w['fit'])}"
    where = sorted({t for ts in (w.get("where") or {}).values() for t in ts})
    return msg + (f" (in {', '.join(where[:3])}{' ...' if len(where) > 3 else ''})" if where else "")


def _short(vals: list[list]) -> str:
    parts = [f"{json.dumps(v, sort_keys=True)[:60]} x{n}" for v, n in vals]
    return "{" + ", ".join(parts[:4]) + (" ..." if len(parts) > 4 else "") + "}"


def warnings_table(warnings: Sequence[dict]) -> list[dict]:
    """Flat rows for a CSV: kind, scope, block, member, field, and the values as JSON."""
    rows = []
    for w in warnings:
        rows.append({"kind": w["kind"], "scope": w["scope"], "block": w["block"], "member": w["member"],
                     "field": w["field"], "side": w.get("side", ""),
                     "fit": json.dumps(w.get("fit"), sort_keys=True) if "fit" in w else "",
                     "projection": json.dumps(w.get("projection"), sort_keys=True) if "projection" in w else "",
                     "now": json.dumps(w.get("now"), sort_keys=True) if "now" in w else "",
                     "n_cells": w.get("n_cells", ""), "where": json.dumps(w.get("where", {}), sort_keys=True),
                     "detail": w.get("example") or w.get("why") or ""})
    return rows
