"""Typed exclusion lists and row arithmetic (psytwill-space rules 3d.1-3d.3).

**A list declares why each row leaves.** An exclusion list (``--exclude-ids``,
a text file of stimulus ids, or ``--exclude-rows``, a parquet / CSV table of row
keys) carries a declaration in its sidecar, ``<list stem>.meta.json``::

    "declaration": {
      "schema": 1,
      "reasons": {"<reason>": {"kind": "holdout|sampling|structural|quality",
                               "rule": "<what the reason removes, in words>",
                               "rules_version": "<version of that rule>"}},
      "default_reason": "<reason>",          # an id list, or a rows list without a reason column
      "id_reasons": {"<stimulus id>": "<reason>"}   # an id list's exceptions to the default
    }

The kind is declared **per reason**, so one list may hold several kinds (a
caption draw beside transcript-loop drops); each row is applied by its own
reason's kind. A rows table with a ``reason`` column must declare every reason
it holds. The kinds mean (rule 3d.4):

- ``holdout``: rows kept out of the fit because a consumer reads them later;
- ``sampling``: rows left out by a draw (a subsample);
- ``structural``: rows that are not stimulus rows (a bin centred outside every item);
- ``quality``: rows a quality rule failed.

At projection, ``holdout`` and ``sampling`` lists never apply; ``structural`` and
``quality`` rows are projected and flagged.

**Row arithmetic.** Each writer records ``row_accounting`` (:func:`accounting`):
the source row count, the rows each list removed per reason (with its kind),
the rows left out for a counted reason (no list: rows not held by every member,
undefinable rows, unpaired keys), and the rows kept. ``release verify`` closes
``source - removed - counted = kept`` (:func:`check_accounting`). Unplaced rows
are kept (as NaN) and counted beside, never subtracted.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping

from psytwill.exceptions import InputError, SpaceError

#: The four exclusion kinds (rule 3d.1).
KINDS = ("holdout", "sampling", "structural", "quality")
#: Kinds that never apply at projection (rule 3d.4).
PROJECTION_SKIPS = ("holdout", "sampling")
DECLARATION_SCHEMA = 1
ROW_ACCOUNTING_SCHEMA = 1
_LIST_SUFFIXES = (".parquet", ".csv", ".tsv", ".txt")


def sidecar_path(list_path: str | Path) -> Path:
    """``<dir>/<stem>.meta.json`` beside a list (``A_exclude_rows.parquet`` -> ``A_exclude_rows.meta.json``)."""
    p = Path(list_path)
    return p.with_name(p.name[: -len(p.suffix)] + ".meta.json") if p.suffix in _LIST_SUFFIXES else \
        p.with_name(p.name + ".meta.json")


def is_id_list(list_path: str | Path) -> bool:
    return Path(list_path).suffix not in (".parquet", ".csv", ".tsv")


def read_ids(list_path: str | Path) -> list[str]:
    return [ln.strip() for ln in Path(list_path).read_text().splitlines() if ln.strip()]


def read_declaration(list_path: str | Path) -> dict | None:
    """The list's declaration, or None when its sidecar is absent or declares none."""
    side = sidecar_path(list_path)
    if not side.exists():
        return None
    try:
        meta = json.loads(side.read_text())
    except ValueError as e:
        raise InputError(f"{side}: not JSON ({e})") from e
    return meta.get("declaration") if isinstance(meta, dict) else None


def _table(list_path: str | Path):
    import pandas as pd

    p = Path(list_path)
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    return pd.read_csv(p, sep="\t" if p.suffix == ".tsv" else ",", dtype=str, keep_default_na=False)


def row_reasons(list_path: str | Path, decl: dict | None = None) -> Counter:
    """How many rows (or ids) of the list carry each reason, as its declaration (or
    ``decl``) assigns them. Undeclared rows count under ``None``."""
    decl = (decl if decl is not None else read_declaration(list_path)) or {}
    default = decl.get("default_reason")
    if is_id_list(list_path):
        overrides = decl.get("id_reasons") or {}
        return Counter(overrides.get(i, default) for i in read_ids(list_path))
    df = _table(list_path)
    if "reason" in df.columns:
        return Counter({str(k): int(v) for k, v in df["reason"].astype(str).value_counts().items()})
    return Counter({default: len(df)})


def problems(list_path: str | Path, decl: dict | None = None) -> list[str]:
    """Why a list is not fully declared (empty = declared); ``decl`` checks a
    declaration not yet written."""
    p = Path(list_path)
    decl = decl if decl is not None else read_declaration(p)
    if decl is None:
        return [f"{p.name} has no declaration in {sidecar_path(p).name} "
                "(write one with `psytwill space exclusions declare`)"]
    out = []
    if decl.get("schema") != DECLARATION_SCHEMA:
        out.append(f"declaration schema {decl.get('schema')!r}, this psytwill reads {DECLARATION_SCHEMA}")
    reasons = decl.get("reasons") or {}
    if not reasons:
        out.append("no reasons declared")
    for r, d in reasons.items():
        if not isinstance(d, dict) or d.get("kind") not in KINDS:
            out.append(f"reason {r!r}: kind must be one of {KINDS}")
            continue
        for f in ("rule", "rules_version"):
            if not str(d.get(f) or "").strip():
                out.append(f"reason {r!r}: no `{f}`")
    for f in ("default_reason",):
        if decl.get(f) is not None and decl[f] not in reasons:
            out.append(f"{f} {decl[f]!r} is not a declared reason")
    for i, r in (decl.get("id_reasons") or {}).items():
        if r not in reasons:
            out.append(f"id {i}: reason {r!r} is not declared")
    if not out:
        undeclared = {r: n for r, n in row_reasons(p, decl).items() if r not in reasons}
        if undeclared:
            what = ", ".join(f"{n} with {'no reason' if r is None else repr(r)}" for r, n in undeclared.items())
            out.append(f"rows whose reason is not declared: {what}"
                       + (" (give the declaration a default_reason)" if None in undeclared else ""))
    return out


def declare(list_path: str | Path, reasons: Mapping[str, Mapping[str, str]], *,
            default_reason: str | None = None, id_reasons: Mapping[str, str] | None = None,
            replace: bool = False) -> dict:
    """Write a list's declaration into its sidecar (other sidecar fields are kept).

    Refuses an existing, different declaration unless ``replace``: a list's
    kinds decide how a release applies it, so changing them is deliberate.
    """
    from psytwill import __version__

    p = Path(list_path)
    if not p.exists():
        raise InputError(f"{p} does not exist")
    decl = {"schema": DECLARATION_SCHEMA,
            "reasons": {r: {"kind": d.get("kind"), "rule": d.get("rule"), "rules_version": d.get("rules_version")}
                        for r, d in reasons.items()}}
    if default_reason is not None:
        decl["default_reason"] = default_reason
    if id_reasons:
        decl["id_reasons"] = dict(id_reasons)
    side = sidecar_path(p)
    meta = json.loads(side.read_text()) if side.exists() else {}
    old = meta.get("declaration")
    if old is not None and {k: v for k, v in old.items() if k != "declared"} != decl and not replace:
        raise SpaceError(f"{side} already declares {json.dumps(old.get('reasons'))}; pass replace to change it")
    bad = problems(p, decl)
    if bad:
        raise SpaceError(f"{p.name}: " + "; ".join(bad))
    decl["declared"] = {"by": f"psytwill {__version__}",
                        "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    meta["declaration"] = decl
    tmp = side.with_name(side.name + ".tmp")
    tmp.write_text(json.dumps(meta, indent=1))
    tmp.replace(side)
    return decl


def reason_of_id(decl: dict | None, stimulus_id: str) -> str | None:
    decl = decl or {}
    return (decl.get("id_reasons") or {}).get(stimulus_id, decl.get("default_reason"))


def kind_of(decl: dict | None, reason: str | None) -> str | None:
    return (((decl or {}).get("reasons") or {}).get(reason) or {}).get("kind")


def removal(list_path: str | Path | None, counts: Mapping[str | None, int], *, role: str) -> list[dict]:
    """``[{list, role, reason, kind, n}, ...]`` for one list's removals by reason."""
    if not list_path:
        return []
    decl = read_declaration(list_path)
    return [{"list": str(list_path), "role": role, "reason": r, "kind": kind_of(decl, r), "n": int(n)}
            for r, n in sorted(counts.items(), key=lambda x: str(x[0])) if n]


def accounting(*, source: int, removed: list[dict], counted: Mapping[str, int], kept: int,
               kept_flagged: Mapping[str, int] | None = None, note: str | None = None) -> dict:
    """A writer's ``row_accounting`` record (see the module docstring)."""
    return {"schema": ROW_ACCOUNTING_SCHEMA, "source": int(source), "removed": list(removed),
            "counted": {k: int(v) for k, v in counted.items()}, "kept": int(kept),
            "kept_flagged": {k: int(v) for k, v in (kept_flagged or {}).items()},
            **({"note": note} if note else {})}


def check_accounting(acc: Any, *, n_rows: int | None = None) -> list[str]:
    """Why a ``row_accounting`` record does not close (empty = it closes)."""
    if not isinstance(acc, dict) or "source" not in acc:
        return ["no row accounting recorded"]
    out = []
    removed = sum(int(r["n"]) for r in acc.get("removed", []))
    counted = sum(int(v) for v in (acc.get("counted") or {}).values())
    if acc["source"] - removed - counted != acc["kept"]:
        out.append(f"source {acc['source']} - listed {removed} - counted {counted} = "
                   f"{acc['source'] - removed - counted}, but {acc['kept']} kept")
    if n_rows is not None and acc["kept"] != n_rows:
        out.append(f"kept {acc['kept']} != the artefact's n_rows {n_rows}")
    for r in acc.get("removed", []):
        if r.get("kind") not in KINDS:
            out.append(f"{Path(r['list']).name}: reason {r.get('reason')!r} has no declared kind")
    return out


def by_kind(acc: dict) -> dict[str, int]:
    """Rows removed per kind (the card's 'exclusions by kind')."""
    out: Counter = Counter()
    for r in acc.get("removed", []):
        out[r.get("kind") or "undeclared"] += int(r["n"])
    return dict(out)
