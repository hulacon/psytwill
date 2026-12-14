"""Space releases: the fitted blocks and relations that together are "the space".

A block fit (``space fit``) and a relation (``space relate fit``) are each a
manifest + weights pair on disk. A release names a set of them as one
versioned object: every file pinned by sha256, every relation checked to have
been fitted on blocks in the same release, and every pair that was measured
and found to share nothing recorded as an **absence** with a pointer to its
evidence. An absence may name the relation it is (``NAME@X,Y``): two
relations can share a block pair in different scopes (say, two corpus
domains), so one scope can be measured absent while another is released. It is what a consumer cites ("psytwill-space 0.1.0") instead of a
list of loose paths, and :func:`load_release` refuses it if any file it names
has changed since.

A release file is immutable: writing over an existing one is refused, and a
change is a new version.

Two write-time rules (DECIDED 2026-10-10, psytwill-space 0.2.0):

- **Exclusion lists live with the fits.** Every exclusion file a pinned fit
  names (`exclude_ids_file`, `exclude_rows_file`) must sit under the release's
  ``data_root`` (the fit-corpora directory), and its sha256 is pinned beside
  the fits, so a list kept in a working tree can no longer hold a release up.
- **Each member's window is declared.** A block fitted at space schema >= 1.14
  carries every member's context window; a time-keyed block whose member has
  none declared, or a block keyed without time holding a windowed member, is
  refused. Older blocks predate the field and are recorded as such.

**Attached members** (release schema 1.5). A screened candidate can ship beside
the space without being in it: an opt-in producer feature, extracted on the
release's stimuli, in no block, relation or refit. Each entry names the producer
model, its ``basis``, the gap it explores and where its evidence is recorded,
and the base feature columns it ships. ``basis`` is ``bar`` when the candidate
met the pre-registered attached bar, and ``decided`` when a decision attached it
without the bar. Keeping the two apart lets a reader tell "a gain at the
uncorrected level" from "attached as an instrument". Every sidecar of the model
under the entry's root, and every table of its family, is pinned by sha256, so
``release verify`` refuses a release whose attached tables changed.

**Registry** (release schema 1.6). The release records the corpus registry it
was written under: each corpus's declared roles, licence, media route and
member training overlap (code), its overlap with the consumer's stimuli and
its read history (the consumer's usage file under ``data_root``), the uses the
pinned manifests show, and the conflict-matrix warnings
(:mod:`psytwill.registry`). They are printed at write and at verify, and never
refuse.

**Parity** (release schema 1.7). The release records the parity key of every
fit cell its blocks read (:mod:`psytwill.parity`): per block member and field,
each value and how many cells carry it. ``release project`` compares a
projection's cells against that record, and ``release verify`` recomputes both
sides. Like the registry, parity warns and never refuses.

**Typed exclusion lists and row arithmetic** (release schema 1.8). Every
exclusion list a pinned fit names must declare the kind of every reason it
holds (:mod:`psytwill.exclusions`); ``release write`` refuses one that does
not, since a list of unknown kind cannot be applied correctly at projection.
The release pins each declaration (its sidecar's sha256) and copies each
artefact's ``row_accounting``; ``release verify`` closes the arithmetic.

**Card, E3 and the remaining pins** (release schema 1.9). ``write_release``
generates the release card and the E3 window-share table beside the release
(:mod:`psytwill.card`, rule 8.3) and pins both. The release also pins each
block's named views (``<fit>.views.json``, refused if they name another fit),
the membership pass that set each block's members, the pass manifest the
fit corpora were extracted under, the labels table and its dictionary
(sha256, M18b.1), and what it supersedes (an earlier release or an erratum
file); it records the tier status (e.g. C pending). :func:`load_release`
refuses a release whose pinned file has changed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Sequence

from psytwill import __version__
from psytwill.exceptions import InputError, SpaceError
from psytwill.relate import RelationFit, load_relation, sha256_file

#: 1.1: `model_prefix` -- the store model names a projection writes
#: (`<prefix>_v`, `<prefix>_vl`, ...). Absent = "pspace".
#: 1.2: `data_root` and `exclusions` ({path: sha256} of every exclusion file a
#: pinned fit names, all under `data_root`, checked by :func:`load_release`);
#: each block entry carries `member_windows` ({member: window_sec}, or null
#: for a block fitted before space schema 1.14).
#: 1.3: `labels` -- null, or {table, columns}: the file names (beside the
#: release) of the per-column Contract B 1.2 labels table of every pinned block
#: and its BIDS-style column dictionary, written by :func:`write_release` when
#: any block recorded labels (space schema >= 1.16).
#: 1.4: `member_windows` values may be "grid" or "event" as well as seconds
#: (Contract B 1.4 window labels, space schema 1.17). A time-keyed block whose
#: member is undeclared -- including a 1.14-1.16 manifest's registry entry with
#: no pin, which those schemas recorded as "battery" with null -- is refused.
#: 1.5: `attached` -- a list of attached members ({name, package, model, basis,
#: gap, evidence, root, columns, n_columns_declared, n_cells, extractor_versions,
#: files {path: sha256}}); see the module docstring.
#: 1.6: `registry` -- {usage_file, usage_sha256, corpora, uses, warnings}: the
#: corpus registry table the release was written under (code facts + the
#: consumer's usage file), the (corpus, product, kind) uses its manifests show,
#: and the warnings of :func:`psytwill.registry.registry_warnings`. Warn-only.
#: 1.7: `parity` -- {fields, n_fit_cells, box_checked, fit, warnings}: the parity key of every
#: fit cell (`fit`: {block: {member: {field: {value: n_cells}}}}, values as
#: canonical JSON text) and the fit side's own warnings (:mod:`psytwill.parity`).
#: Warn-only.
#: 1.8: `exclusion_declarations` -- {list path: {sidecar, sidecar_sha256, reasons,
#: rows_by_reason (ids, for an id list)}}, every list declared (refused otherwise; checked by
#: :func:`load_release`); `row_accounting` -- {"blocks": {name: record | null},
#: "relations": {name: record | null}}, copied from the manifests (rule 3d.3).
#: 1.9: `views` {block: {path, sha256, revision, names} | null}; `membership`
#: {block: {path, sha256, pass, members_after, matches_block}}; `pass_manifest`
#: {path, sha256, name, frozen, n_cells} | null; `supersedes` [{path, sha256,
#: kind}]; `tiers` {tier: status}; `labels` gains `table_sha256` and
#: `columns_sha256`; `card` {file, sha256} and `e3` {file, sha256} (written by
#: :func:`write_release`).
#: 1.10: an `absent` entry may carry `name` -- the relation it is, so one scope of a block pair can be
#: absent while another scope of the same pair is a released relation.
RELEASE_SCHEMA_VERSION = "1.10"
#: The `basis` of an attached member: met the pre-registered bar, or attached by decision.
ATTACHED_BASES = ("bar", "decided")
#: Block / relation manifest fields that name an exclusion file.
EXCLUSION_FIELDS = ("exclude_ids_file", "exclude_rows_file")


def _pinned(manifest: Path) -> tuple[dict, dict]:
    if not manifest.exists():
        raise InputError(f"{manifest} does not exist")
    meta = json.loads(manifest.read_text())
    weights = manifest.parent / meta["weights"]
    if not weights.exists():
        raise InputError(f"{manifest.name} names weights {weights.name}, which is not beside it")
    return meta, {"manifest": str(manifest.resolve()), "manifest_sha256": sha256_file(manifest),
                  "weights": str(weights.resolve()), "weights_sha256": sha256_file(weights)}


def parse_absent(spec: str) -> tuple[list[str], str, str | None]:
    """``"V,A: evidence text"`` -> (["V", "A"], "evidence text", None);
    ``"VAs@V,A: evidence text"`` -> (["V", "A"], "evidence text", "VAs"), an absence that names its relation."""
    head, sep, evidence = spec.partition(":")
    name, at, pair = head.rpartition("@")
    name = name.strip() if at else None
    blocks = [b.strip() for b in pair.split(",") if b.strip()]
    if not sep or len(blocks) != 2 or not evidence.strip() or (at and not name):
        raise SpaceError(f"--absent {spec!r}: write it as '[NAME@]X,Y: <where the measurement is recorded>'")
    if name is not None and not name.replace(".", "_").replace("-", "_").isidentifier():
        raise SpaceError(f"--absent {spec!r}: the relation name {name!r} must be a plain name (letters, digits, "
                         "_ . -), as a relation manifest's name is")
    if blocks[0] == blocks[1]:
        raise SpaceError(f"--absent {spec!r}: an absence is between two different blocks")
    return blocks, evidence.strip(), name


def _schema_at_least(version: str | None, want: tuple[int, int]) -> bool:
    if not version:
        return False
    major, minor = (int(x) for x in str(version).split(".")[:2])
    return (major, minor) >= want


def member_windows(meta: dict) -> dict | None:
    """``{member: window_sec}`` of a block manifest, checked against its key;
    None for a block fitted before members declared windows (schema < 1.14)."""
    if not _schema_at_least(meta.get("space_schema_version"), (1, 14)):
        return None
    timed = "time" in str(meta.get("key") or "").split(",")
    out, bad = {}, []
    for m in meta["members"]:
        pm = meta["per_member"][m]
        w, src = pm.get("window_sec"), pm.get("window_source", "undeclared")
        if timed and (src == "undeclared" or w is None):
            cols = pm.get("window_undeclared_columns") or []
            what = (f"{len(cols)} column(s) without a window label, e.g. {cols[0]}" if cols else
                    "no window declared (no Contract B 1.4 window labels, no producer window_sec, no registry pin)")
            bad.append(f"{m}: {what}")
        if not timed and w is not None:
            bad.append(f"{m}: window_sec {w} in a block keyed without time ({meta.get('key')})")
        out[m] = w
    if bad:
        raise SpaceError(f"block {meta['block']}: " + "; ".join(bad))
    return out


def _exclusions(metas: Sequence[tuple[str, dict]], data_root: str | Path | None) -> dict:
    files = sorted({str(Path(meta[f]).resolve()) for _, meta in metas for f in EXCLUSION_FIELDS if meta.get(f)})
    if not files:
        return {}
    if data_root is None:
        raise SpaceError("pinned fits name exclusion files " + ", ".join(files) + "; give the release a data "
                         "root (`--data-root`, the fit-corpora directory) so they can be checked to live there")
    root = Path(data_root).resolve()
    outside = [f for f in files if not Path(f).is_relative_to(root)]
    missing = [f for f in files if not Path(f).exists()]
    if outside or missing:
        raise SpaceError(
            "exclusion files must exist under the data root " + str(root) + ": "
            + "; ".join([f"{f} is outside it" for f in outside] + [f"{f} does not exist" for f in missing])
            + ". Copy each list beside the fits (e.g. <data root>/space/exclusions/) and refit, so the "
            "fit's manifest names that copy.")
    from psytwill.exclusions import problems

    undeclared = {f: p for f in files if (p := problems(f))}
    if undeclared:
        raise SpaceError(
            "exclusion lists must declare the kind of every reason they hold (rule 3d.1): "
            + "; ".join(f"{Path(f).name}: {'; '.join(p)}" for f, p in undeclared.items())
            + ". Declare each with `psytwill space exclusions declare`.")
    return {f: sha256_file(f) for f in files}


def _declarations(files: Sequence[str]) -> dict:
    from psytwill.exclusions import read_declaration, row_reasons, sidecar_path

    out = {}
    for f in files:
        side = sidecar_path(f)
        decl = read_declaration(f)
        out[f] = {"sidecar": str(side), "sidecar_sha256": sha256_file(side), "reasons": decl["reasons"],
                  "default_reason": decl.get("default_reason"),
                  "rows_by_reason": {str(k): int(v) for k, v in row_reasons(f).items()}}
    return out


def _family_tables(sidecar: Path) -> list[Path]:
    """The tables of a sidecar's family: ``<base>.csv`` and ``<base>_<table>.csv`` beside
    ``<base>.meta.json`` (Contract B §4.1). A file is claimed by the longest sidecar base
    in its directory it matches, so ``caption_x_chunks.csv`` belongs to ``caption_x``,
    not to ``caption``."""
    base = sidecar.name.removesuffix(".meta.json")
    bases = [p.name.removesuffix(".meta.json") for p in sidecar.parent.glob("*.meta.json")]

    def owner(name: str) -> str | None:
        hits = [b for b in bases if name == b + ".csv" or name.startswith(b + "_")]
        return max(hits, key=len) if hits else None

    return sorted(p for p in sidecar.parent.glob(base + "*.csv") if owner(p.name) == base)


def _read_sidecar(p: Path) -> dict | None:
    """A producer cell's sidecar, or None: unreadable, not an object, or one of
    psytwill's own tables (feature aggregates, composed runs, families), which
    name models without declaring them."""
    try:
        meta = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(meta, dict) or meta.get("extractor") == "psytwill":
        return None
    return meta


def _producer_index(r: Path) -> dict[str, list[Path]]:
    """``{model: [sidecar, ...]}`` over the producer cells under ``r``, paths in
    sorted order: one walk of the root for every entry that searches it."""
    index: dict[str, list[Path]] = {}
    for p in sorted(r.rglob("*.meta.json")):
        meta = _read_sidecar(p)
        models = None if meta is None else meta.get("models")
        if not isinstance(models, dict):
            continue
        for model, m in models.items():
            if isinstance(m, dict):
                index.setdefault(model, []).append(p)
    return index


def resolve_attached(entries: Sequence[dict], *, root: str | Path | None = None,
                     block_members: Sequence[str] = ()) -> list[dict]:
    """Check and pin each attached member (see the module docstring).

    An entry is ``{model, basis, gap, evidence}``, with optional ``name`` (default: the
    model), ``package``, ``root`` (default: ``root``), ``columns`` (base feature columns
    to ship; default: every declared one) and ``note``.
    """
    out, seen = [], set()
    walked: dict[Path, dict[str, list[Path]]] = {}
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
                raise SpaceError(f"attached {name}: needs `{f}` (the gap it explores / where its screen "
                                 "numbers and the decision are recorded)")
        if name in seen:
            raise SpaceError(f"attached {name!r} given twice")
        seen.add(name)
        from psytwill.battery import BATTERY

        if model in BATTERY and not BATTERY[model].attached:
            raise SpaceError(f"attached {name}: {model} is a battery member that is not marked attached "
                             "(battery `attached=True`)")
        if model in set(block_members):
            raise SpaceError(f"attached {name}: {model} is a member of a released block; an attached "
                             "member is in no block")
        r = e.get("root") or root
        if r is None:
            raise SpaceError(f"attached {name}: give a root (the stimulus feature store) to find its tables in")
        r = Path(r).resolve()
        if r not in walked:
            walked[r] = _producer_index(r)
        sidecars = []
        # producer cells only: psytwill's own tables (feature aggregates, composed
        # runs, families) and malformed sidecars name models without declaring them
        for p in walked[r].get(model, []):
            meta = _read_sidecar(p)
            models = None if meta is None else meta.get("models")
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


def build_release(*, name: str, version: str, blocks: Sequence[str | Path], relations: Sequence[str | Path] = (),
                  absent: Sequence[tuple] = (), note: str | None = None,
                  model_prefix: str = "pspace", data_root: str | Path | None = None,
                  attached: Sequence[dict] = (), attached_root: str | Path | None = None,
                  registry_usage: str | Path | None = None, parity: bool = True,
                  views: dict[str, str | Path] | None = None, membership: Sequence[str | Path] = (),
                  pass_manifest: str | Path | None = None, supersedes: Sequence[str | Path] = (),
                  tiers: dict[str, str] | None = None) -> dict:
    """Check and pin a release (see the module docstring). ``parity=False`` skips
    reading the fit cells' sidecars and records ``parity: null`` (tests, dry runs). ``absent`` holds
    ``(pair, evidence)`` or ``(pair, evidence, name)`` (:func:`parse_absent`)."""
    if not model_prefix.isidentifier() or model_prefix != model_prefix.lower():
        raise SpaceError(f"model prefix {model_prefix!r} must be a lower-case identifier (it names store models)")
    out: dict = {"release_schema_version": RELEASE_SCHEMA_VERSION, "name": name, "version": version,
                 "model_prefix": model_prefix, "psytwill_version": __version__,
                 "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "note": note, "blocks": {}, "relations": {}, "absent": [],
                 "data_root": None if data_root is None else str(Path(data_root).resolve()), "exclusions": {},
                 "attached": []}
    by_sha: dict[str, str] = {}
    metas: list[tuple[str, dict]] = []
    block_metas: dict[str, dict] = {}
    relation_metas: dict[str, dict] = {}
    for path in blocks:
        meta, pin = _pinned(Path(path))
        if meta.get("kind", "block") != "block" or "block" not in meta:
            raise SpaceError(f"{path} is not a block manifest")
        b = meta["block"]
        if b in out["blocks"]:
            raise SpaceError(f"block {b!r} given twice ({out['blocks'][b]['manifest']} and {path})")
        out["blocks"][b] = {**pin, "k": int(meta["k"]), "members": list(meta["members"]),
                            "fitted_with": meta.get("psytwill_version"),
                            "space_schema_version": meta.get("space_schema_version"),
                            "member_windows": member_windows(meta)}
        by_sha[pin["manifest_sha256"]] = b
        metas.append((str(path), meta))
        block_metas[b] = meta
    pairs: set[frozenset] = set()
    for path in relations:
        meta, pin = _pinned(Path(path))
        if meta.get("kind") != "relation":
            raise SpaceError(f"{path} is not a relation manifest")
        sides = {}
        for side in ("a", "b"):
            sha = meta["sides"][side]["manifest_sha256"]
            if sha not in by_sha:
                raise SpaceError(
                    f"relation {meta['name']} side {side} was fitted on {meta['sides'][side]['manifest']} "
                    f"(block {meta['sides'][side]['block']}), which is not one of this release's blocks "
                    "(or has changed since). Release the blocks it was fitted on, or refit it.")
            sides[side] = by_sha[sha]
            side_k = meta["sides"][side].get("block_k")
            block_k = int(block_metas[sides[side]]["k"])
            if side_k is not None and not 1 <= int(side_k) <= block_k:
                raise SpaceError(
                    f"relation {meta['name']} side {side} was fitted on block {sides[side]} read at K = {side_k}, "
                    f"but that block's k is {block_k}: a side reads the block's first K components, K <= k "
                    "(rule 7.2)")
        if meta["name"] in out["relations"]:
            raise SpaceError(f"relation {meta['name']!r} given twice")
        out["relations"][meta["name"]] = {**pin, "k": int(meta["k"]), "a": sides["a"], "b": sides["b"],
                                          "scope": meta.get("scope"), "fitted_with": meta.get("psytwill_version")}
        pairs.add(frozenset((sides["a"], sides["b"])))
        metas.append((str(path), meta))
        relation_metas[meta["name"]] = meta
    # An unnamed absence says the pair shares nothing, so nothing else may sit on that pair. A named absence
    # is one scope of the pair (one relation) measured at k = 0; it may sit beside a released relation of
    # the same pair, but never beside one of its own name.
    unnamed: set[frozenset] = set()
    named: dict[str, frozenset] = {}
    for entry in absent:
        pair, evidence = entry[0], entry[1]
        name = entry[2] if len(entry) > 2 else None
        unknown = [b for b in pair if b not in out["blocks"]]
        if unknown:
            raise SpaceError(f"absent pair {list(pair)}: {unknown} not among this release's blocks")
        fp = frozenset(pair)
        if name is None:
            if fp in pairs:
                raise SpaceError(f"absent pair {list(pair)} also has a relation in this release; if one scope of "
                                 "the pair was measured absent, name it ('NAME@X,Y: evidence')")
            if fp in unnamed or fp in named.values():
                raise SpaceError(f"absent pair {list(pair)} given twice")
            unnamed.add(fp)
            out["absent"].append({"pair": list(pair), "k": 0, "evidence": evidence})
            continue
        if name in out["relations"]:
            raise SpaceError(f"absent relation {name!r} is also a released relation in this release")
        if name in named:
            raise SpaceError(f"absent relation {name!r} given twice")
        if fp in unnamed:
            raise SpaceError(f"absent pair {list(pair)} given twice")
        named[name] = fp
        out["absent"].append({"pair": list(pair), "k": 0, "evidence": evidence, "name": name})
    out["exclusions"] = _exclusions(metas, data_root)
    out["exclusion_declarations"] = _declarations(sorted(out["exclusions"]))
    out["row_accounting"] = {"blocks": {b: block_metas[b].get("row_accounting") for b in out["blocks"]},
                             "relations": {r: relation_metas[r].get("row_accounting") for r in out["relations"]}}
    out["attached"] = resolve_attached(attached, root=attached_root,
                                       block_members=[m for b in out["blocks"].values() for m in b["members"]])
    from psytwill.registry import record_registry

    out["registry"] = record_registry(
        block_metas, relation_metas, usage=registry_usage, data_root=data_root,
        relation_sides={n: (e["a"], e["b"]) for n, e in out["relations"].items()})
    if parity:
        from psytwill.parity import fit_record

        out["parity"] = fit_record(out)
    else:
        out["parity"] = None
    out["views"] = _pin_views(out["blocks"], views or {})
    out["membership"] = _pin_membership(out["blocks"], membership)
    out["pass_manifest"] = _pin_pass(pass_manifest)
    out["supersedes"] = _pin_supersedes(supersedes)
    out["tiers"] = dict(tiers or {})
    return out


def _pin_views(blocks: dict, given: dict) -> dict:
    """Each block's named views: the given file, else ``<fit>.views.json`` beside the fit, else null."""
    from psytwill.views import load_views, views_path_for

    stray = set(given) - set(blocks)
    if stray:
        raise SpaceError(f"--views for block(s) {sorted(stray)} not in this release")
    out = {}
    for b, e in blocks.items():
        p = Path(given[b]) if b in given else views_path_for(e["manifest"])
        if not p.exists():
            if b in given:
                raise SpaceError(f"views file {p} for block {b} does not exist")
            out[b] = None
            continue
        doc = load_views(p)
        if doc.get("fit_manifest_sha256") != e["manifest_sha256"]:
            raise SpaceError(f"{p.name} names views of fit {doc.get('fit_manifest')} (sha256 "
                             f"{str(doc.get('fit_manifest_sha256'))[:12]}...), not block {b}'s pinned manifest "
                             f"{Path(e['manifest']).name}; write the views on the released fit (`space view`)")
        out[b] = {"path": str(p.resolve()), "sha256": sha256_file(p), "revision": doc.get("revision"),
                  "names": sorted(doc.get("views") or {})}
    return out


def _pin_membership(blocks: dict, paths: Sequence[str | Path]) -> dict:
    out = {}
    for path in paths:
        p = Path(path)
        if not p.exists():
            raise InputError(f"membership file {p} does not exist")
        doc = json.loads(p.read_text())
        b = doc.get("block")
        if b not in blocks:
            raise SpaceError(f"{p.name} is the membership pass of block {b!r}, which is not in this release")
        if b in out:
            raise SpaceError(f"two membership passes given for block {b}")
        after = list(doc.get("members_after") or [])
        out[b] = {"path": str(p.resolve()), "sha256": sha256_file(p), "pass": doc.get("pass"),
                  "members_after": after, "matches_block": sorted(after) == sorted(blocks[b]["members"])}
    return out


def _pin_pass(path: str | Path | None) -> dict | None:
    if path is None:
        return None
    from psytwill.passmanifest import load_pass

    pm = load_pass(path)
    return {"path": str(pm.path.resolve()), "sha256": pm.sha256, "name": pm.name,
            "frozen": None if pm.frozen is None else pm.frozen.isoformat(), "n_cells": len(pm.cells)}


def _pin_supersedes(paths: Sequence[str | Path]) -> list[dict]:
    out = []
    for path in paths:
        p = Path(path)
        if not p.exists():
            raise InputError(f"superseded file {p} does not exist")
        kind = "release" if p.suffix == ".json" else "erratum"
        out.append({"path": str(p.resolve()), "sha256": sha256_file(p), "kind": kind})
    return out


def write_release(release: dict, out_dir: str | Path, *, stem: str | None = None) -> Path:
    """Write the release manifest and, beside it, the labels of its blocks.

    When any pinned block recorded Contract B 1.2 labels, ``<stem>_labels.csv``
    (one stimulus-free row per block member column) and
    ``<stem>_labels.columns.json`` (a BIDS-style dictionary, one entry per
    feature column) are written too, and named under ``labels``.
    """
    from psytwill.labels import has_labels, write_labels

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = stem or release["name"] + "_" + release["version"]
    path = out / f"{stem}.json"
    if path.exists():
        raise SpaceError(f"{path} exists; a release is immutable. Give it a new --version.")
    manifests = [json.loads(Path(e["manifest"]).read_text()) for e in release.get("blocks", {}).values()]
    release["labels"] = None
    if any(has_labels(m) for m in manifests):
        table, columns = write_labels(manifests, out / f"{stem}_labels.csv")
        release["labels"] = {"table": table.name, "columns": columns.name,
                             "table_sha256": sha256_file(table), "columns_sha256": sha256_file(columns)}
    if _schema_at_least(release.get("release_schema_version"), (1, 9)):
        import csv

        from psytwill.card import e3_rows, e3_summary, render_card

        rows, unavailable = [], {}
        for b, e in release.get("blocks", {}).items():
            try:
                rows += e3_rows(e["manifest"])
            except (KeyError, ValueError, OSError) as exc:  # weights without a block map (a stand-in fit)
                unavailable[b] = f"{type(exc).__name__}: {exc}"
        e3_path = out / f"{stem}_e3.csv"
        with open(e3_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["block", "direction", "window", "share"])
            w.writeheader()
            w.writerows({**r, "share": repr(float(r["share"]))} for r in rows)  # full precision: shares sum to 1
        release["e3"] = {"file": e3_path.name, "sha256": sha256_file(e3_path), "unavailable": unavailable}
        card_path = out / f"{stem}_card.md"
        card_path.write_text(render_card(release, e3_summary(rows)))
        release["card"] = {"file": card_path.name, "sha256": sha256_file(card_path)}
    path.write_text(json.dumps(release, indent=2))
    return path


@dataclass
class Release:
    path: Path
    meta: dict

    @property
    def model_prefix(self) -> str:
        return self.meta.get("model_prefix", "pspace")

    @property
    def label(self) -> str:
        return f"{self.meta['name']} {self.meta['version']}"

    def block(self, name: str):
        from psytwill.space import load_fit

        return load_fit(self.meta["blocks"][name]["manifest"])

    def relation(self, name: str) -> RelationFit:
        return load_relation(self.meta["relations"][name]["manifest"])


def load_release(path: str | Path) -> Release:
    """Read a release and refuse it if any file it pins has changed or moved."""
    p = Path(path)
    meta = json.loads(p.read_text())
    if "release_schema_version" not in meta:
        raise InputError(f"{p} is not a release manifest")
    bad = []
    for kind in ("blocks", "relations"):
        for nm, entry in meta[kind].items():
            for f in ("manifest", "weights"):
                fp = Path(entry[f])
                if not fp.exists():
                    bad.append(f"{kind[:-1]} {nm}: {fp} is missing")
                elif sha256_file(fp) != entry[f"{f}_sha256"]:
                    bad.append(f"{kind[:-1]} {nm}: {fp.name} has changed since the release")
    for f, sha in (meta.get("exclusions") or {}).items():  # release schema >= 1.2
        if not Path(f).exists():
            bad.append(f"exclusion list {f} is missing")
        elif sha256_file(f) != sha:
            bad.append(f"exclusion list {Path(f).name} has changed since the release")
    pinned = []  # release schema >= 1.9: (what, path, sha256)
    lab = meta.get("labels") or {}
    for f in ("table", "columns"):
        if lab.get(f"{f}_sha256"):
            pinned.append((f"labels {f}", p.parent / lab[f], lab[f"{f}_sha256"]))
    for f in ("card", "e3"):
        if meta.get(f):
            pinned.append((f, p.parent / meta[f]["file"], meta[f]["sha256"]))
    for b, v in (meta.get("views") or {}).items():
        if v:
            pinned.append((f"views of {b}", Path(v["path"]), v["sha256"]))
    for b, v in (meta.get("membership") or {}).items():
        pinned.append((f"membership pass of {b}", Path(v["path"]), v["sha256"]))
    if meta.get("pass_manifest"):
        pinned.append(("pass manifest", Path(meta["pass_manifest"]["path"]), meta["pass_manifest"]["sha256"]))
    for v in meta.get("supersedes") or []:
        pinned.append((f"superseded {v['kind']}", Path(v["path"]), v["sha256"]))
    for what, fp, sha in pinned:
        if not fp.exists():
            bad.append(f"{what}: {fp} is missing")
        elif sha256_file(fp) != sha:
            bad.append(f"{what}: {fp.name} has changed since the release")
    for f, d in (meta.get("exclusion_declarations") or {}).items():  # release schema >= 1.8
        side = Path(d["sidecar"])
        if not side.exists():
            bad.append(f"the declaration of {Path(f).name} ({side.name}) is missing")
        elif sha256_file(side) != d["sidecar_sha256"]:
            bad.append(f"the declaration of {Path(f).name} ({side.name}) has changed since the release")
    for a in meta.get("attached") or []:  # release schema >= 1.5
        if a.get("basis") not in ATTACHED_BASES:
            bad.append(f"attached {a.get('name')}: basis {a.get('basis')!r} is not one of {ATTACHED_BASES}")
        changed = [f for f, sha in a.get("files", {}).items() if not Path(f).exists() or sha256_file(f) != sha]
        if changed:
            bad.append(f"attached {a.get('name')}: {len(changed)} pinned file(s) missing or changed, "
                       f"e.g. {Path(changed[0]).name}")
    if bad:
        raise SpaceError(f"release {meta['name']} {meta['version']} does not match disk: " + "; ".join(bad)
                         + ". Restore the released files, or write a new release version.")
    return Release(path=p, meta=meta)
