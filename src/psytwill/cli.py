#!/usr/bin/env python3
"""CLI for building relational matrix stacks from sibling scores CSVs.

Examples
--------
    # Self mode: every detected space -> square matrix + transitions
    psytwill matrices scores_chunks.csv -o out/

    # Cross mode: shared/compatible spaces -> rectangular matrices
    psytwill matrices text_chunks.csv frames.csv -o out/

    # Subset spaces; override one space's metric
    psytwill matrices scores_chunks.csv -o out/ --spaces minilm:euclidean,emotion

    # RDM form (1 - similarity)
    psytwill matrices scores_chunks.csv -o out/ --distance

    # Aligned-pairs series for equal-length cross inputs
    psytwill matrices text_chunks.csv frames.csv -o out/ --diagonal

    # Preview which spaces a CSV offers, without computing anything
    psytwill spaces scores_chunks.csv

    # Long-form feature table from N extractor CSVs (Contract B surface)
    psytwill features clip.csv ebind.csv caption.csv -o features.parquet

    # Compose sparse runs onto the movie grid from item stores
    psytwill compose sub-01_..._events.tsv --stores image.parquet word.parquet \\
        --registry stimulus_registry/ -o composed/run_root/

    # How the spaces in N feature tables relate to each other
    psytwill compare image.parquet:image caption.parquet:cap -o geometry/

    # Shared-dimension counts against one source space (CV-CCA)
    psytwill decompose image.parquet:image -o decomp/ --source image:ebind
"""

import argparse
import json
import sys
from pathlib import Path

from psytwill import __version__
from psytwill.exceptions import InputError, PsytwillError, SpaceError

# Copies of compare.DEFAULT_K and decompose.DEFAULT_RANK_CAP: importing those
# modules here would load numpy, pandas and sklearn on every CLI call (even
# --help). tests/test_cli.py pins each copy to its source.
DEFAULT_K = 20
DEFAULT_RANK_CAP = 128


def _parse_spaces(arg: str | None) -> dict[str, str | None] | None:
    """Parse ``--spaces minilm:euclidean,emotion`` into {name: metric?}."""
    if arg is None:
        return None
    requested: dict[str, str | None] = {}
    for item in arg.split(","):
        item = item.strip()
        if not item:
            continue
        name, _, metric = item.partition(":")
        requested[name] = metric or None
    return requested or None


def _run_matrices(args: argparse.Namespace) -> None:
    from psytwill.pipeline import build_quilt

    if len(args.inputs) > 2:
        raise PsytwillError(
            f"Expected 1 input (self mode) or 2 (cross mode), got "
            f"{len(args.inputs)}."
        )
    input_a = args.inputs[0]
    input_b = args.inputs[1] if len(args.inputs) == 2 else None

    summary = build_quilt(
        input_a,
        input_b,
        output_dir=args.output,
        spaces=_parse_spaces(args.spaces),
        metric=args.metric,
        distance=args.distance,
        diagonal=args.diagonal,
    )

    print(f"psytwill matrices ({summary['mode']} mode) -> {summary['output_dir']}/")
    for r in summary["results"]:
        n_a, n_b = r.frame.shape
        nan_note = ""
        if r.n_valid_a < n_a or r.n_valid_b < n_b:
            nan_note = f"  [n_valid {r.n_valid_a}x{r.n_valid_b}]"
        print(
            f"  {summary['matrix_files'][r.key]:<40} {n_a}x{n_b}  "
            f"{r.form}{nan_note}"
        )
    if summary["series_file"]:
        print(f"  {summary['series_file']:<40} ({summary['series_kind']} series)")
    print("  matrices.meta.json")


def _run_spaces(args: argparse.Namespace) -> None:
    from psytwill.pipeline import read_scores
    from psytwill.spaces import detect_spaces

    df = read_scores(args.input)
    spaces = detect_spaces(df.columns)
    if not spaces:
        print(f"No feature spaces detected in {args.input}.")
        return
    print(f"{len(spaces)} space(s) detected in {args.input} ({len(df)} rows):")
    for s in spaces.values():
        cols = (
            f"{s.columns[0]}..{s.columns[-1]}"
            if s.kind == "embedding"
            else ", ".join(s.columns[:4]) + (", ..." if s.n_dims > 4 else "")
        )
        print(
            f"  {s.name:<18} {s.kind:<10} {s.n_dims:>4}d  "
            f"default={s.default_metric:<12} {cols}"
        )


def _parse_modality_map(arg: str | None) -> dict[str, str] | None:
    """Parse ``--modality-map myext=audio,other=text`` into a dict."""
    if arg is None:
        return None
    mapping = {}
    for item in arg.split(","):
        item = item.strip()
        if not item:
            continue
        extractor, sep, modality = item.partition("=")
        if not sep or not extractor or not modality:
            raise PsytwillError(
                f"Bad --modality-map entry {item!r}; expected "
                "EXTRACTOR=MODALITY (e.g. 'myext=audio')."
            )
        mapping[extractor] = modality
    return mapping or None


def _run_features(args: argparse.Namespace) -> None:
    from psytwill.features import build_features, refresh_group_labels, refresh_group_nulls

    if args.refresh_segments:
        from psytwill.windows import record_table_segments

        for table in args.inputs:
            rec = record_table_segments(table, args.refresh_segments)
            print(f"psytwill features --refresh-segments {table}: {len(rec['files'])} unit(s) with segments "
                  f"in {rec['dir']}")
        if not (args.refresh_nulls or args.refresh_labels):
            return
    if args.refresh_nulls or args.refresh_labels:
        for table in args.inputs:
            if args.refresh_nulls:
                got = refresh_group_nulls(table)
                n_decl = sum(v is not None for v in got.values())
                print(f"psytwill features --refresh-nulls {table}: {n_decl}/{len(got)} models declare nulls")
            if args.refresh_labels:
                got = refresh_group_labels(table)
                n_decl = sum(v is not None for v in got.values())
                print(f"psytwill features --refresh-labels {table}: {n_decl}/{len(got)} models declare labels")
        return
    if not args.output:
        raise SystemExit("psytwill features: -o/--output is required (unless --refresh-nulls/--refresh-labels)")
    summary = build_features(
        args.inputs,
        output=args.output,
        modality_map=_parse_modality_map(args.modality_map),
    )
    print(
        f"psytwill features -> {summary['output']}  "
        f"({summary['rows']} rows, {summary['n_stimuli']} stimuli, "
        f"{len(summary['models'])} models)"
    )
    for entry in summary["inputs"]:
        note = "" if entry["extractor"] else "  [legacy: no sidecar]"
        print(
            f"  {entry['path']}: {entry['rows']} rows, "
            f"{entry['n_feature_columns']} feature cols{note}"
        )
    print(f"  {summary['meta_path']}")
    if summary.get("archived_previous"):
        a = summary["archived_previous"]
        print(f"  archived the previous table ({a['release']}) to {a['path']} (SHA256SUMS checked)")
    if args.segments_dir:
        from psytwill.windows import record_table_segments

        rec = record_table_segments(summary["output"], args.segments_dir)
        print(f"  segments: {len(rec['files'])} unit(s) from {rec['dir']}")


def _run_timelines(args: argparse.Namespace) -> None:
    from psytwill.timelines import build_timeline

    summary = build_timeline(
        args.events,
        registry_dir=args.registry,
        output=args.output,
        features=args.features,
        models=args.models.split(",") if args.models else None,
        context_model=args.context_model,
        context_k=args.context_k,
    )
    sets = ", ".join(f"{k}={v}" for k, v in sorted(summary["sets"].items()))
    print(
        f"psytwill timelines -> {summary['output']}  "
        f"({summary['rows']} rows, {summary['presentations']} presentations; {sets})"
    )
    if summary["models"]:
        print(f"  features attached: {', '.join(summary['models'])}")
    print(f"  {summary['meta_path']}")


def _run_compose(args: argparse.Namespace) -> None:
    from psytwill.compose import build_composed

    modality_map = _parse_modality_map(args.modality_map) or None
    summary = build_composed(
        args.events,
        args.stores,
        args.output,
        registry_dir=args.registry,
        window=args.window,
        onset_column=args.onset_column,
        lead_out=args.lead_out,
        models=args.models.split(",") if args.models else None,
        modality_map=modality_map,
        sparse=args.sparse,
        min_coverage=args.min_coverage,
        comparability=args.comparability,
        family=args.family,
        force=args.force,
        dry_run=args.dry_run,
    )

    # Media renders even when the tables are up to date: adding media to an
    # existing compose is a normal second invocation, not a change of inputs.
    if args.media and not args.dry_run:
        summary["media"] = _compose_media(args)

    if args.json:
        print(json.dumps(summary, indent=2))
        return
    note = " [dry run]" if summary.get("dry_run") else (
        " [up to date]" if summary.get("up_to_date") else "")
    print(f"psytwill compose -> {summary['output_dir']}  "
          f"({len(summary['runs'])} run(s)){note}")
    for stem, info in sorted(summary["streams"].items()):
        if info.get("skipped"):
            print(f"  {stem}: up to date ({info['output']})")
        elif summary.get("dry_run"):
            print(f"  {stem}: ~{info['estimated_rows_lower_bound']:,} rows "
                  f"({len(info['models'])} models) -> {info['output']}")
        else:
            print(f"  {stem}: {info['rows']:,} rows "
                  f"({len(info['models'])} models) -> {info['output']}")
    for slug, m in (summary.get("media") or {}).items():
        print(f"  media {slug}: {m['frames']} frames, {m['audio_items']} "
              f"audio items ({m['unmapped']} unmapped)")


def _compose_media(args: argparse.Namespace) -> dict:
    from psytwill.compose import read_runs
    from psytwill.media import (
        media_map_from_registry,
        media_map_from_tsv,
        render_run_media,
    )
    from psytwill.timelines import Registry

    media_map: dict = {}
    if args.registry and args.stimuli_root:
        media_map.update(media_map_from_registry(args.registry, args.stimuli_root))
    if args.media_map:
        media_map.update(media_map_from_tsv(args.media_map))
    if not media_map:
        raise InputError(
            "--media needs a file source: --media-map map.tsv, or --registry "
            "plus --stimuli-root for registry-declared media columns."
        )
    try:
        w, h = (int(v) for v in args.screen.lower().split("x"))
    except ValueError:
        raise InputError(f"--screen must be WxH pixels, got {args.screen!r}")
    registry = Registry.from_dir(args.registry) if args.registry else None
    pres, runs = read_runs(args.events, registry,
                           onset_column=args.onset_column,
                           lead_out=args.lead_out)
    out = {}
    for slug, info in runs.items():
        out[slug] = render_run_media(
            Path(args.output) / "movies" / slug,
            pres[pres["_slug"] == slug],
            media_map,
            info["run_end"],
            window=args.window,
            screen=(w, h),
            image_frac=args.image_frac,
            bg_gray=args.bg_gray,
            scale=args.media_scale,
            min_coverage=args.min_coverage,
        )
    return out


def _run_project(args: argparse.Namespace) -> None:
    from psytwill.project import project_onto_intervals

    frame, meta = project_onto_intervals(
        args.gridded,
        args.intervals,
        window=args.window,
        models=args.models.split(",") if args.models else None,
        bins=args.bins,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)
    meta_path = out.parent / (out.name.removesuffix(".parquet") + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2))
    print(
        f"psytwill project ({meta['bins']} bins) -> {out}  "
        f"({meta['rows']} rows, {meta['n_intervals']} intervals x "
        f"{len(meta['models'])} models, {meta['n_overlapped_bins']} "
        "overlapped bins)"
    )
    print(f"  {meta_path}")


def _parse_table_arg(arg: str) -> tuple[str, str | None]:
    """``path.parquet:prefix`` -> (path, prefix). Prefix is optional."""
    path, sep, prefix = arg.rpartition(":")
    if not sep or len(prefix) > 40 or "/" in prefix or "." in prefix:
        return arg, None
    return path, prefix


def _load_aligned(args: argparse.Namespace):
    """The loading path both geometry verbs share: load, dedupe, align, stride.

    Returns ``(spaces, labels, groups, report)``. Kept as one function so
    ``compare`` and ``decompose`` cannot drift apart in what a row is — the
    decomposition must run on exactly the rows the verdict ran on.
    """
    from psytwill.store import LoadReport, align_spaces, dedupe_spaces, load_spaces

    key = tuple(args.key.split(","))
    models = args.models.split(",") if args.models else None
    report = LoadReport()
    spaces: dict = {}
    for raw in args.inputs:
        path, prefix = _parse_table_arg(raw)
        loaded = load_spaces(
            path,
            key=key,
            models=models,
            pool="mean" if args.pool == "mean" else None,
            prefix=prefix,
            window=args.window,
            report=report,
        )
        clash = set(loaded) & set(spaces)
        if clash:
            raise InputError(
                f"Space name(s) {sorted(clash)} came from two tables. Give each "
                "input a prefix (path.parquet:image) so they cannot collide."
            )
        spaces.update(loaded)
    print(f"loaded {len(spaces)} spaces from {len(args.inputs)} table(s)")

    spaces = dedupe_spaces(spaces, report=report)
    spaces, labels = align_spaces(spaces)
    print(f"  {len(report.deduped)} deduped, {len(report.skipped_string)} string "
          f"families skipped, aligned at n={len(labels)}")
    for name, cols in sorted(report.dropped_provenance.items()):
        print(f"  dropped provenance columns from {name}: {', '.join(cols)}")

    if args.stride > 1:
        # Every Nth surviving row *within* each clip (the label prefix), so
        # the kept rows stay evenly spaced in time and no clip is favored.
        from dataclasses import replace

        idx: list[int] = []
        prev = None
        for i, lab in enumerate(labels):
            clip = lab.split(args.group_sep)[0]
            if clip != prev:
                prev, j = clip, 0
            if j % args.stride == 0:
                idx.append(i)
            j += 1
        labels = [labels[i] for i in idx]
        spaces = {
            name: replace(s, labels=labels, X=s.X[idx])
            for name, s in spaces.items()
        }
        print(f"  stride {args.stride}: kept n={len(labels)} rows")

    groups = None
    if args.group_by:
        groups = [lab.split(args.group_sep)[0] for lab in labels]
        print(f"  folds grouped by label prefix: {len(set(groups))} groups")

    return spaces, labels, groups, report


def _report_dict(report) -> dict:
    return {
        "deduped": report.deduped,
        "skipped_string": report.skipped_string,
        "skipped_empty": report.skipped_empty,
        "pooled": report.pooled,
        "dropped_provenance": report.dropped_provenance,
    }


def _print_progress(done: int, total: int, label: str) -> None:
    if done == 1 or done == total or done % max(1, total // 20) == 0:
        print(f"  [{done:>6d}/{total}] {label}", flush=True)


def _run_compare(args: argparse.Namespace) -> None:
    from psytwill.geometry import compare_spaces, write_geometry

    measures = args.measures.split(",") if args.measures else None
    spaces, labels, groups, report = _load_aligned(args)

    progress = _print_progress

    result = compare_spaces(
        spaces,
        measures=measures,
        k=args.k,
        n_splits=args.n_splits,
        groups=groups,
        n_permutations=args.permutations,
        block_size=args.block_size,
        random_state=args.seed,
        progress=progress,
    )
    paths = write_geometry(
        result,
        args.output,
        name=args.name,
        inputs=args.inputs,
        labels=labels,
        extra={"stride": args.stride, "load_report": _report_dict(report)},
    )
    print(f"wrote {len(result.pairs)} pair rows, {len(result.manifest)} spaces")
    for kind in ("pairs", "manifest", "meta_path"):
        print(f"  {paths[kind]}")


def _run_decompose(args: argparse.Namespace) -> None:
    from psytwill.decompose import decompose_spaces, write_decomposition

    spaces, labels, groups, report = _load_aligned(args)

    result = decompose_spaces(
        spaces,
        args.source,
        groups=groups,
        n_splits=args.n_splits,
        rank_cap=args.rank_cap,
        n_perm=args.permutations,
        block_size=args.block_size,
        prefix_alpha=args.prefix_alpha,
        random_state=args.seed,
        progress=_print_progress,
    )
    paths = write_decomposition(
        result,
        args.output,
        name=args.name,
        inputs=args.inputs,
        labels=labels,
        extra={"stride": args.stride, "load_report": _report_dict(report)},
    )
    print(
        f"wrote {len(result.components)} component rows, "
        f"{len(result.summary)} pair summaries"
    )
    for kind in ("components", "summary", "meta_path"):
        print(f"  {paths[kind]}")


def _run_viz_movies(args: argparse.Namespace) -> None:
    from psytwill.viz.build import build_movies_bundle
    from psytwill.viz.movies import parse_projection_spec

    page = build_movies_bundle(
        features_dir=args.features_dir,
        films_dir=args.films_dir,
        out_dir=args.output,
        registry=args.registry,
        slugs=args.slugs.split(",") if args.slugs else None,
        projections=parse_projection_spec(args.projections),
        families=not args.no_families,
        n_jobs=args.jobs,
    )
    print(f"psytwill viz movies -> {page}")


def _at_least_one(text: str) -> int:
    """argparse type: an integer >= 1 (a worker count)."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"{value}: give at least 1")
    return value


def _run_battery(args: argparse.Namespace) -> None:
    from psytwill.battery import (
        BACKBONES,
        BATTERY,
        BATTERY_CLAMPED_ON,
        CANDIDATES,
        BATTERY_VERSION,
        EXTRACTOR_VERSIONS,
        check_sidecar,
        models_seen,
        to_records,
    )
    from psytwill.exceptions import BatteryError

    if args.check:
        violations: list[str] = []
        sidecars = []
        for path in args.check:
            sidecar = json.loads(Path(path).read_text())
            sidecars.append(sidecar)
            violations += check_sidecar(sidecar, source=str(path))
        for line in violations:
            print(line)
        never = sorted(set(BATTERY) - models_seen(sidecars)) if args.require_all else []
        for name in never:
            print(f"never emitted: {name}", file=sys.stderr)
        n = len(violations)
        print(
            f"battery {BATTERY_VERSION}: {len(args.check)} sidecar(s), "
            f"{n} violation{'s' if n != 1 else ''}"
            + (f", {len(never)} pinned model(s) never emitted" if args.require_all else "")
        )
        if n or never:
            raise BatteryError(
                f"{n} violation{'s' if n != 1 else ''}"
                + (f" + {len(never)} never-emitted" if never else "")
                + f" against battery {BATTERY_VERSION}"
            )
        return

    rows = to_records()
    if args.json:
        print(json.dumps(rows, indent=1))
        return
    print(
        f"psytwill battery {BATTERY_VERSION} (clamped {BATTERY_CLAMPED_ON}): "
        f"{len(rows)} models; "
        + ", ".join(f"{k} {v}" for k, v in EXTRACTOR_VERSIONS.items())
    )
    print(f"{'model':16} {'extractor':9} {'modality':8} {'kind':9} {'dim':>5}  checkpoint")
    for r in rows:
        dim = "-" if r["dim"] is None else r["dim"]
        print(
            f"{r['model']:16} {r['extractor']:9} {r['modality']:8} {r['kind']:9} "
            f"{dim:>5}  {r['checkpoint'] or '(analytic)'}"
        )
    for b in BACKBONES.values():
        heads = sorted(m.model for m in BATTERY.values() if m.backbone == b.model)
        print(f"backbone {b.model} ({b.extractor}, {b.dim}, {b.checkpoint}): stored once, its heads "
              f"applied on CPU: {', '.join(heads) or 'none'}")
    for c in CANDIDATES.values():
        print(f"candidate {c.model} ({c.extractor}, {c.dim}, {c.checkpoint or 'analytic'}): pinned for its screen, "
              "in no block")



# --------------------------------------------------------------------------
# space: private-block fits (psytwill-space v0.1)
# --------------------------------------------------------------------------


def _space_members(args: argparse.Namespace, available: list[str]) -> list[str]:
    """Members from --members, else every available model whose battery pin
    has the block's modality and a numeric kind (embedding | profile)."""
    from psytwill.battery import BATTERY, CANDIDATES, NOT_ADMITTED
    from psytwill.space import member_source, split_members

    if args.members:
        members = [m.strip() for m in args.members.split(",") if m.strip()]
        cands = [m for m in members if member_source(m)[0] in CANDIDATES]
        if cands:
            raise SpaceError(f"{cands}: candidate(s), not admitted to any block; score them as --targets "
                             "(`space membership`). Admission moves the entry to BATTERY")
        declined = [m for m in members if member_source(m)[0] not in BATTERY
                    and any(member_source(m)[0] in d for d in NOT_ADMITTED.values())]
        if declined:
            raise SpaceError(f"{declined}: declined, not admitted to any block (battery NOT_ADMITTED gives "
                             "the reason); a declined model re-enters only through a new screen")
        attached = [m for m in members if m in BATTERY and BATTERY[m].attached]
        if attached:
            raise SpaceError(f"{attached}: attached model(s) are in no block; read them as --targets, "
                             "or ship them through a release's `attached` section")
        return members

    modality = {"V": "visual", "A": "audio", "L": "text"}.get(args.block, args.block)
    want = {name for name, m in BATTERY.items()
            if m.modality == modality and m.kind in ("embedding", "profile") and not m.attached}
    members = [name for name in available if name in want]
    if not members:
        raise SpaceError(
            f"no available model belongs to block {args.block!r} ({modality}); tables hold {sorted(available)}"
        )
    return split_members(members)


def _key_value(x) -> float | str:
    """One key value in comparable form: numbers as float, everything else as str."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return str(x)


def _row_key(label: str) -> tuple:
    return tuple(_key_value(x) for x in label.split("|"))


def _exclude_rows(path: str | None, key: tuple[str, ...]) -> dict[tuple, str | None]:
    """The --exclude-rows file as {comparable key tuple: reason} (empty without a file).
    The reason is the row's `reason` column, else the list's declared default."""
    if not path:
        return {}
    import pandas as pd

    df = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)
    missing = [k for k in key if k not in df.columns]
    if missing:
        raise SpaceError(f"--exclude-rows {path} lacks key column(s) {missing}; it needs {list(key)}")
    if "reason" in df.columns:
        reasons = df["reason"].astype(str).tolist()
    else:
        from psytwill.exclusions import read_declaration

        reasons = [(read_declaration(path) or {}).get("default_reason")] * len(df)
    return {tuple(_key_value(v) for v in row): r
            for row, r in zip(df[list(key)].itertuples(index=False), reasons)}


def _fit_accounting(load: dict | None, manifest: dict, args: argparse.Namespace) -> dict | None:
    """A block fit's ``row_accounting`` (rule 3d.3): the load's sources and list
    removals, then the rows not held by every input, the undefinable rows, kept."""
    if load is None:
        return None
    from psytwill.exclusions import accounting, removal

    aligned = manifest.get("n_rows_aligned")
    undef = int((manifest.get("null_policy") or {}).get("n_undefinable_rows_dropped") or 0)
    counted = {"not_in_every_input": load["left"] - aligned if aligned is not None else 0,
               "undefinable": undef}
    return accounting(
        source=load["source"],
        removed=removal(args.exclude_ids, load["by_ids"], role="exclude_ids")
        + removal(getattr(args, "exclude_rows", None), load["by_rows"], role="exclude_rows"),
        counted=counted, kept=manifest["n_rows"],
        kept_flagged={"unplaced_at_k": int((manifest.get("null_policy") or {}).get("n_rows_unplaced_at_k") or 0)})


def _load_accounting(source: set, ids: set, ids_file: str | None, drop_rows: dict, rows_file: str | None) -> dict:
    """Row arithmetic of one load: every distinct row the members' tables hold,
    less the --exclude-ids rows and then the --exclude-rows rows (each by its
    declared reason), = the rows left for the fit to align."""
    from collections import Counter

    from psytwill.exclusions import read_declaration, reason_of_id

    decl = read_declaration(ids_file) if ids_file else None
    by_id: Counter = Counter()
    after_ids = set()
    for lab in source:
        sid = lab.split("|")[0]
        if sid in ids:
            by_id[reason_of_id(decl, sid)] += 1
        else:
            after_ids.add(lab)
    by_row: Counter = Counter()
    left = 0
    for lab in after_ids:
        k = _row_key(lab)
        if k in drop_rows:
            by_row[drop_rows[k]] += 1
        else:
            left += 1
    return {"source": len(source), "by_ids": dict(by_id), "by_rows": dict(by_row), "left": left}


def _assert_tables_framing(paths: list[str]) -> None:
    """Refuse member tables whose video inputs were framed under different rules.

    Each features table records the rule its video inputs share
    (``input_framing``, psytwill >= 0.50.0). Tables without video inputs
    (stills, audio, text) are ignored, as is a set where no table declares a
    stage 0 (legacy). Once one table declares one, every other video table
    must match it, and a table built before 0.50.0 must be rebuilt first.
    """
    from psytwill.features import group_framing
    from psytwill.sidecar import UNDECLARED, describe_framing, framing_rule_key

    got = {p: group_framing(p) for p in paths}
    declared = {p: r for p, r in got.items()
                if isinstance(r, dict) and framing_rule_key(r) is not None and r.get("stage0") != UNDECLARED}
    if not declared:
        return
    ref_path, ref = next(iter(declared.items()))
    for p, r in got.items():
        if r is None:
            continue
        if r == "unknown":
            raise SpaceError(
                f"{p} was built before psytwill 0.50.0 recorded input framing, and {ref_path} was "
                f"extracted with {describe_framing(ref)}; rebuild {p} with `psytwill features` so "
                "its framing can be compared.")
        if framing_rule_key(r) is not None and framing_rule_key(r) != framing_rule_key(ref):
            raise SpaceError(
                f"framing mismatch across member tables: {ref_path} has {describe_framing(ref)}, "
                f"{p} has {describe_framing(r)}. Re-extract the video corpora with the same "
                "`viz2psy --framing-table`, then rebuild the tables.")


def _space_load(args: argparse.Namespace, members: list[str] | None = None, *,
                partial_features: dict[str, list[str]] | None = None, verbose: bool = True,
                want_labels: bool = False, targets: list[str] | tuple[str, ...] = (),
                memo: dict | None = None, account_rows: bool = False):
    """Load member spaces one model at a time (a 300 M-row group table does
    not fit in pandas whole), dropping --exclude-ids rows. Returns
    (spaces, members, n_excluded, report).

    ``partial_features`` (member -> feature columns) marks a read of one slice
    of the stimuli (``args.include_ids``), as chunked `space project` does: a
    model with no rows in a table's slice contributes nothing from that table
    (a member with none in any comes back with zero rows, carrying these
    columns), and a model all NaN in the slice is kept as NaN rows. Both are
    what the whole-table read holds for those stimuli.

    A member is read from EVERY table that carries it and the rows are
    stacked, so a fit over several corpora (one group table per corpus) sees
    all of them. Before 0.18.1 the first table holding a model won and the
    rest were silently ignored, which would have fit the A block on one
    corpus while reporting seven. Two tables contributing the same row label
    is refused rather than pooled: on a multi-corpus fit a duplicate key
    means the same stimulus was extracted twice, not a replicate.

    ``targets`` names the members that are outside targets (`space fit
    --targets`): only they are read from ``args.target_features`` tables; every
    other member is read from ``args.features`` alone.

    ``memo`` (a dict the caller keeps across calls with the same tables and
    exclusion files, as chunked `space project` does per chunk) holds what does
    not depend on the slice: each table's models and sidecar fields (nulls,
    labels, checkpoints), the framing check of the member tables, and the
    --exclude-ids / --exclude-rows sets, so those are read once rather than
    once per chunk.

    ``account_rows`` (`space fit`) records the row arithmetic of the load in
    ``report.row_accounting``: the distinct rows the members' tables hold, the
    rows each list removed by reason, and the rows left.
    """
    import numpy as np

    from psytwill.features import group_checkpoints, group_labels, group_nulls
    from psytwill.labels import LabelSource, stack_labels
    from psytwill.store import LoadReport, SpaceMatrix, distinct_values, load_spaces

    key = tuple(args.key.split(","))
    rep = LoadReport()
    where: dict[str, list[str]] = {}
    # `space fit --target-features`: tables read for outside targets only
    tables = list(args.features) + list(getattr(args, "target_features", None) or [])
    if memo is None:
        memo = {}

    def sidecar(field, reader, path):
        # sidecar fields are read only (never mutated below), so one parse serves every call
        if (field, str(path)) not in memo:
            memo[field, str(path)] = reader(path)
        return memo[field, str(path)]

    table_nulls = {str(path): sidecar("nulls", group_nulls, path) for path in tables}
    # labels and checkpoints matter only to a fit (projection uses the fit's columns)
    table_labels = {str(path): sidecar("labels", group_labels, path) for path in tables} if want_labels else {}
    table_ckpts = {str(path): sidecar("ckpts", group_checkpoints, path) for path in tables} if want_labels else {}
    # the stage-0 row cache (rule 10.2): whole-table reads only; a slice read (chunked
    # `space project`) is not what an entry holds
    cache = None
    if getattr(args, "row_cache", None) and partial_features is None and getattr(args, "include_ids", None) is None:
        from psytwill.rowcache import RowCache

        cache = RowCache(Path(args.row_cache))
    member_tables = {str(path) for path in args.features}
    table_models = memo.setdefault("models", {})
    for path in tables:
        if cache:
            models_in = cache.models(path, lambda p: distinct_values(p, "model"))
        else:
            if str(path) not in table_models:
                table_models[str(path)] = distinct_values(path, "model")
            models_in = table_models[str(path)]
        for m in sorted(models_in):
            where.setdefault(m, []).append(str(path))
    # a --target-features table feeds the targets only, never a member
    where_members = {model: kept for model, paths in where.items()
                     if (kept := [p for p in paths if p in member_tables])}
    if members is None:
        members = _space_members(args, list(where_members))
    from psytwill.space import member_source, select_features

    source = {m: member_source(m) for m in members}
    tables_of = {m: (where if m in targets else where_members).get(source[m][0], []) for m in members}
    missing = [m for m in members if not tables_of[m]]
    if missing:
        # a non-target is read from --features alone, so list only what those tables offer it
        avail = sorted(where if all(m in targets for m in missing) else where_members)
        raise SpaceError(f"member(s) {missing} not in the given tables; available {avail}")
    framed = tuple(sorted({p for m in members for p in tables_of[m]}))
    if ("framing", framed) not in memo:  # a refusal raises on the first call, so only a pass is kept
        _assert_tables_framing(list(framed))
        memo["framing", framed] = True
    ids: set[str] = set()
    if args.exclude_ids:
        if ("exclude_ids", args.exclude_ids) not in memo:
            memo["exclude_ids", args.exclude_ids] = {
                line.strip() for line in Path(args.exclude_ids).read_text().splitlines() if line.strip()}
        ids = memo["exclude_ids", args.exclude_ids]
    rows_file = getattr(args, "exclude_rows", None)
    if ("exclude_rows", rows_file, key) not in memo:
        memo["exclude_rows", rows_file, key] = _exclude_rows(rows_file, key)
    drop_rows = memo["exclude_rows", rows_file, key]
    source_rows: set | None = set() if account_rows else None
    spaces: dict = {}
    loaded: dict = {}
    for m in members:
        model, cols = source[m]
        tabs = tables_of[m]
        if (model, tuple(tabs)) in loaded:
            parts, part_paths = loaded[model, tuple(tabs)]
        else:
            parts, part_paths = [], []
            for path in tabs:
                n_string = len(rep.skipped_string)
                if cache is not None:
                    got = cache.load(path, model, key=key, window=args.window, report=rep, loader=load_spaces)
                else:
                    got = load_spaces(path, key=key, models=[model], window=args.window, report=rep,
                                      stimulus_ids=getattr(args, "include_ids", None),
                                      keep_all_nan=partial_features is not None)
                if model not in got:
                    # a slice with none of the model's rows adds nothing; a string-valued one is refused
                    if partial_features is not None and model not in rep.skipped_string[n_string:]:
                        continue
                    raise SpaceError(f"model {model!r} in {path} loaded as none of {sorted(got)} "
                                     "(string-valued or empty?)")
                parts.append(got[model])
                part_paths.append(path)
            loaded[model, tuple(tabs)] = parts, part_paths
        if not parts:
            feats = list(partial_features[m])
            spaces[m] = SpaceMatrix(name=m, labels=[], X=np.empty((0, len(feats))), features=feats)
            continue
        if cols is not None:
            # a split member (space.MEMBER_SPLITS): its columns of the model
            parts = [select_features(part, cols) for part in parts]
            for part in parts:
                part.name = m
        sm = parts[0]
        if len(parts) > 1:
            feats = parts[0].features
            for part, path in zip(parts[1:], part_paths[1:]):
                if part.features != feats:
                    raise SpaceError(
                        f"model {m!r} has {len(part.features)} feature columns in {path} but "
                        f"{len(feats)} in {part_paths[0]}; a member must carry the same columns "
                        "in every table it is stacked from")
            labels = [lab for part in parts for lab in part.labels]
            if len(set(labels)) != len(labels):
                from collections import Counter

                dup = sorted(lab for lab, c in Counter(labels).items() if c > 1)[:5]
                raise SpaceError(
                    f"model {m!r} has {len(labels) - len(set(labels))} row label(s) present in more "
                    f"than one table (e.g. {dup}); each table must hold distinct stimuli")
            sm = SpaceMatrix(name=sm.name, labels=labels, X=np.vstack([part.X for part in parts]),
                             features=feats, modality=sm.modality, extractor=sm.extractor,
                             n_replicates=max(part.n_replicates for part in parts))
        if source_rows is not None:
            source_rows.update(sm.labels)
        if ids:
            keep = [i for i, lab in enumerate(sm.labels) if lab.split("|")[0] not in ids]
            if len(keep) != sm.n:
                sm = SpaceMatrix(name=sm.name, labels=[sm.labels[i] for i in keep], X=sm.X[keep],
                                 features=sm.features, modality=sm.modality, extractor=sm.extractor,
                                 n_replicates=sm.n_replicates)
        if drop_rows:
            keep = [i for i, lab in enumerate(sm.labels) if _row_key(lab) not in drop_rows]
            rep.excluded_rows[m] = sm.n - len(keep)
            if len(keep) != sm.n:
                sm = SpaceMatrix(name=sm.name, labels=[sm.labels[i] for i in keep], X=sm.X[keep],
                                 features=sm.features, modality=sm.modality, extractor=sm.extractor,
                                 n_replicates=sm.n_replicates)
        spaces[m] = sm
        declared = [table_nulls[p].get(model) for p in tabs]
        if any(d != declared[0] for d in declared[1:]):
            raise SpaceError(
                f"model {model!r} carries different `nulls` declarations across its tables "
                f"({', '.join(tabs)}); refresh every input so they agree "
                "(`<extractor> sidecar refresh`, then `psytwill features --refresh-nulls`)")
        nulls = declared[0]
        if cols is not None and nulls is not None:
            nulls = {c: v for c, v in nulls.items() if c in cols}
        rep.nulls[m] = nulls
        # Contract B 1.2 labels, stacked across tables by the rule the
        # features aggregation uses (structural disagreement refused)
        held = None
        for p in (tabs if want_labels else []):
            got, origin = table_labels[p]
            held = stack_labels(model, held, LabelSource(got.get(model), p,
                                                         (origin.get(model) or {}).get("created_at"),
                                                         frozenset(sm.features)),
                                what="fit", fix="`psytwill features --refresh-labels` every table")
        rep.labels[m] = held.labels if held is not None else None
        rep.label_sources[m] = list(tabs)
        rep.checkpoints[m] = next((table_ckpts[p][model] for p in tabs
                                   if model in table_ckpts.get(p, {})), None)
        src = f" from {len(parts)} tables" if len(parts) > 1 else ""
        of = f" (split from {model})" if cols is not None else ""
        if verbose:
            print(f"  loaded {m}: {sm.n} rows x {sm.dim} features{src}{of}", flush=True)
    if source_rows is not None:
        rep.row_accounting = _load_accounting(source_rows, ids, getattr(args, "exclude_ids", None),
                                              drop_rows, rows_file)
    if cache is not None:
        rep.row_cache = cache.record()
        if verbose:
            print(f"  row cache {cache.root}: {cache.hits} hit(s), {cache.misses} miss(es)"
                  + (f", {cache.rebuilt} rebuilt" if cache.rebuilt else ""), flush=True)
    return spaces, members, len(ids), rep


#: what `space fit --like` copies from a manifest; passing any of these as well is refused
_LIKE_OWNED = ("features", "block", "members", "defer_members", "key", "window", "exclude_ids",
               "exclude_rows")


def _apply_like(args: argparse.Namespace) -> dict:
    """Fill a fit's settings from another fit's manifest, so a variant differs only where asked.

    The inputs, rows, members, deferrals, folds, corpus handling and criterion
    all come from the manifest; ``--member-scaling``, ``--fixed-k`` (default:
    the manifest's k), ``--k-schedule`` and ``--no-criterion`` are the
    caller's. A ``--k-schedule`` walks the variant to its OWN k under the
    source's criterion (a variant's k need not be its source's), so k is then
    not fixed; so does a ``--criterion`` other than the source's (a manifest
    before schema 1.23 is a ridge fit). The members are the source's DECLARED
    members: at a fixed k the members its walk moved to the attached tier are
    kept out again (``attach``), and a walk re-derives them. Returns the
    provenance recorded in the new manifest.
    """
    import hashlib
    import json

    path = Path(args.like)
    raw = path.read_bytes()
    m = json.loads(raw)
    # --key has a default, so only a non-default value counts as given
    given = [k for k in _LIKE_OWNED if getattr(args, k, None) not in (None, False)
             and not (k == "key" and args.key == "stimulus_id")]
    if given:
        raise SpaceError(f"--like {path.name} sets {', '.join('--' + g.replace('_', '-') for g in given)} "
                         "from the manifest; drop them, or fit without --like")
    crit = m["criterion"]
    source_criterion = crit.get("name", "ridge")  # schema < 1.23: the ridge criterion
    if args.per_corpus and (args.criterion or source_criterion) == "variance_kept":
        raise SpaceError("--per-corpus is the ridge criterion's; variance kept scores per corpus whenever the "
                         "rows hold two or more corpora")
    args.criterion = args.criterion or source_criterion
    switched = args.criterion != source_criterion
    args.features = list(m["inputs"])
    args.block = m["block"]
    declared = list(m.get("members_declared") or m["members"])
    out = [x.strip() for x in (args.leave_out or "").split(",") if x.strip()]
    drop = [x for x in _split(getattr(args, "drop_members", None)) if x not in out]
    unknown = [x for x in out + drop if x not in declared]
    if unknown:
        raise SpaceError(f"--leave-out / --drop-members {unknown}: not members of {path.name} "
                         f"({', '.join(declared)})")
    if (out or drop) and len(set(out + drop)) == len(declared):
        raise SpaceError("--leave-out / --drop-members would leave the block no members")
    gone = set(out) | set(drop)
    args.members = ",".join(x for x in declared if x not in gone)
    args.defer_members = ",".join(x for x in (m.get("deferred_members") or []) if x not in gone)
    # a left-out member is scored as an outside target (leave-one-member-out coverage)
    args.targets = ",".join(dict.fromkeys(out + _split(args.targets)))
    args.key = m["key"]
    args.window = m["window"]
    args.exclude_ids = m.get("exclude_ids_file")
    args.exclude_rows = m.get("exclude_rows_file")
    args.n_splits = m["n_splits"]
    args.groups_from_label = bool(m["grouped"])
    # --per-corpus may ADD per-corpus scoring to a pooled source at a fixed k:
    # it is then a read beside the pooled folds and cannot move k
    added_per_corpus = (args.criterion == "ridge" and bool(args.per_corpus)
                        and (switched or crit.get("scope") != "per_corpus"))
    if added_per_corpus and args.k_schedule:
        raise SpaceError("--per-corpus on a pooled --like source scores beside the source's criterion; "
                         "it cannot choose k, so drop --k-schedule")
    args.per_corpus = args.criterion == "ridge" and (
        (not switched and crit.get("scope") == "per_corpus") or added_per_corpus)
    # the source's weighting unless the caller names one (a diagnostic arm: natural / equal
    # beside a tempered fit, psytwill-space 0.3.0 rule 2.6)
    if args.corpus_weights is None:
        cw = m.get("corpus_weights") or {}
        args.corpus_weights = cw.get("scheme") or "natural"
        if args.corpus_weights == "tempered" and getattr(args, "corpus_weight_exponent", None) is None:
            args.corpus_weight_exponent = cw.get("exponent")
    args.corpora_from_label = bool(args.per_corpus or args.corpus_weights not in (None, "natural"))
    if source_criterion == "ridge":
        for a, c in (("r2_min", "r2_min"), ("alpha", "alpha"), ("k_nn", "k_nn"), ("n_perm", "n_perm"),
                     ("eval_n", "eval_n"), ("block_size", "block_size"), ("seed", "random_state")):
            setattr(args, a, crit[c])
    else:
        args.seed = crit["random_state"]
        if args.var_kept_floor is None:
            args.var_kept_floor = crit["floor"]
        if getattr(args, "k_resolution", None) is None:
            # a manifest before space schema 1.27 walked to a schedule step
            args.k_resolution = crit.get("k_resolution", "schedule")
    if args.k_schedule and args.fixed_k is not None:
        raise SpaceError("--k-schedule walks to the variant's own k; --fixed-k freezes it: give one")
    if args.k_schedule and args.no_criterion:
        raise SpaceError("--k-schedule needs the criterion to choose k; drop --no-criterion")
    if switched and args.no_criterion and args.fixed_k is None:
        raise SpaceError(f"--criterion {args.criterion} walks k afresh; drop --no-criterion or give --fixed-k")
    if args.fixed_k is None and not args.k_schedule and not switched:
        args.fixed_k = int(m["k"])
    # at a fixed k the variant is the source's block: what its walk moved out
    # stays out; a walk (--k-schedule, or another criterion) re-derives it
    moved = list(m.get("attached_given") or []) + [a["member"] for a in m.get("auto_attached") or []]
    args.attach = ([x for x in moved if x not in gone]
                   if args.fixed_k is not None and not switched and args.criterion == "variance_kept" else [])
    # the label selection is part of what the source fit was (an arm is rebuilt
    # from its manifest); a --select given here replaces it
    source_sel = (m.get("selection") or {}).get("expression")
    selection_from = "caller" if args.select else "manifest" if source_sel else None
    if not args.select and source_sel:
        args.select = [source_sel]
    return {"manifest": str(path.resolve()), "manifest_sha256": hashlib.sha256(raw).hexdigest(),
            "block": m["block"], "k": m["k"], "member_scaling": m.get("member_scaling", "pr"),
            "left_out": out, "dropped": drop, "added_per_corpus": added_per_corpus, "selection_from": selection_from,
            "criterion": args.criterion, "source_criterion": source_criterion, "attached": list(args.attach)}


def _split(arg: str | None) -> list[str]:
    return [x.strip() for x in (arg or "").split(",") if x.strip()]


def _space_fit_setup(args: argparse.Namespace, *, curve_to_disk: bool = True) -> tuple[dict, list, dict, dict]:
    """Everything `space fit` reads before it fits: ``(spaces, members, fit_block kwargs, context)``.

    ``context`` carries what the save needs afterwards (``like``, ``windows``,
    ``item_record``, ``rep``, ``n_excl``, ``partial``). With ``curve_to_disk``
    False no partial curve file is made and the walk prints nothing (a caller
    that fits without saving, e.g. `space subspaces`'s half fits).
    """
    from psytwill.space import DEFAULT_CRITERION, SPACE_SCHEMA_VERSION, VAR_KEPT_FLOOR

    like = _apply_like(args) if args.like else None
    args.criterion = getattr(args, "criterion", None) or DEFAULT_CRITERION
    vk = args.criterion == "variance_kept"
    if vk and args.per_corpus:
        raise SpaceError("--per-corpus is the ridge criterion's; variance kept scores per corpus whenever the "
                         "rows hold two or more corpora")
    if not vk and getattr(args, "var_kept_floor", None) is not None and not args.like:
        raise SpaceError("--var-kept-floor sets the variance-kept criterion; drop it or --criterion ridge")
    if getattr(args, "corpus_weights", None) == "natural":  # every row once: no weights
        args.corpus_weights = None
    if getattr(args, "corpus_weight_exponent", None) is not None and args.corpus_weights != "tempered":
        raise SpaceError("--corpus-weight-exponent sets the tempered scheme's exponent: add --corpus-weights tempered")
    if not args.features or not args.block:
        raise SpaceError("space fit needs --features and --block (or --like MANIFEST)")
    if args.no_criterion and args.fixed_k is None:
        raise SpaceError("--no-criterion leaves nothing to choose k: give --fixed-k (or --like)")
    if getattr(args, "drop_members", None) and not args.like:
        raise SpaceError("--drop-members takes members out of a --like fit; without one, list --members")
    if args.leave_out and not args.like:
        raise SpaceError("--leave-out takes members out of a --like fit; without one, list --members")
    targets = _split(args.targets)
    if args.target_features and not targets:
        raise SpaceError("--target-features holds outside targets: name them with --targets")
    if args.target_rows == "block" and not targets:
        raise SpaceError("--target-rows block says how targets meet the block's rows: give --targets")
    if targets and not args.members:
        raise SpaceError("--targets needs the block's --members listed (or --like), so a target "
                         "can never be read as a member")
    if targets:
        spaces, loaded, n_excl, rep = _space_load(args, members=_split(args.members) + targets,
                                                  want_labels=True, targets=targets, account_rows=True)
        members = [m for m in loaded if m not in targets]
    else:
        spaces, members, n_excl, rep = _space_load(args, want_labels=True, account_rows=True)
    from psytwill.features import group_window_sec
    from psytwill.space import resolve_member_windows

    declared: dict = {}
    for path in args.features:
        for model, vals in group_window_sec(path).items():
            declared.setdefault(model, set()).update(vals)
    windows = resolve_member_windows(members, declared)  # refuses before the fit, not after
    absent, item_record = _item_masks_for_fit(args, spaces, members, rep)
    groups = None
    corpora = None
    # None: the criterion's own default schedule (space.fit_block)
    schedule = tuple(int(k) for k in args.k_schedule.split(",")) if args.k_schedule else None
    # rule 5.1 scores pooled AND per corpus: the corpora come from the row ids
    vk_corpora = vk and not args.no_criterion
    if args.groups_from_label or args.corpora_from_label or args.per_corpus or args.corpus_weights or vk_corpora:
        from psytwill.store import align_spaces

        # block mode: the rows are the members' alone (targets never narrow them)
        on_rows = members if args.target_rows == "block" else members + targets
        _, labels = align_spaces({m: spaces[m] for m in on_rows})
        if args.groups_from_label:
            groups = [lab.split("|")[0] for lab in labels]
        if args.corpora_from_label or args.per_corpus or args.corpus_weights or vk_corpora:
            from psytwill.fitcorpus import is_external, parse_ext_id

            ids = [lab.split("|")[0] for lab in labels]
            corpora = [parse_ext_id(i)[0] if is_external(i) else "internal" for i in ids]
            print(f"  corpora ({'criterion + ' if args.per_corpus or vk_corpora else ''}gated-missing warning): "
                  f"{len(set(corpora))} corpora "
                  f"({', '.join(sorted(set(corpora)))})")

    def progress(i, n, what):
        if i == 1 or i % 25 == 0 or i == n:
            print(f"  [{i}/{n}] {what}", flush=True)

    # the walk's rows reach disk as they are scored; save_fit writes the
    # final curve and this partial file is removed once it has
    from pathlib import Path

    stem = args.stem or f"{args.block}_v{SPACE_SCHEMA_VERSION.split('.')[0]}"
    partial = Path(args.output) / f"{stem}_curve.partial.csv"
    if curve_to_disk:
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.unlink(missing_ok=True)

    def on_row(row, _cols=[]):
        import csv

        with partial.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=_cols or list(row))
            if not _cols:
                _cols.extend(row)
                w.writeheader()
            w.writerow(row)

    kw = dict(block=args.block, k_schedule=schedule, n_splits=args.n_splits,
              groups=groups, corpora=corpora, nulls=rep.nulls, r2_min=args.r2_min, alpha=args.alpha, k_nn=args.k_nn,
              n_perm=args.n_perm, eval_n=args.eval_n or None, block_size=args.block_size,
              random_state=args.seed, progress=progress if curve_to_disk else None, per_corpus=args.per_corpus,
              corpus_weights=args.corpus_weights,
              corpus_weight_exponent=getattr(args, "corpus_weight_exponent", None),
              on_row=on_row if curve_to_disk else None,
              defer=[m.strip() for m in (args.defer_members or "").split(",") if m.strip()],
              member_scaling=args.member_scaling, fixed_k=args.fixed_k, score=not args.no_criterion,
              targets=targets, column_labels=rep.labels, checkpoints=rep.checkpoints,
              select=args.select, label_sources=rep.label_sources, absent=absent,
              target_rows=args.target_rows, criterion=args.criterion,
              var_kept_floor=VAR_KEPT_FLOOR if getattr(args, "var_kept_floor", None) is None else args.var_kept_floor,
              attach=getattr(args, "attach", None) or (),
              **({"k_resolution": args.k_resolution} if getattr(args, "k_resolution", None) else {}),
              cap_fixed_k=bool(getattr(args, "cap_k_at_rank", False)),
              fixed_k_rule=("place_all" if getattr(args, "fixed_k_rule", None) == "place-all" else None),
              **({"target_rows_per_param": args.target_rows_per_param}
                 if getattr(args, "target_rows_per_param", None) is not None else {}))
    ctx = {"like": like, "windows": windows, "item_record": item_record, "rep": rep, "n_excl": n_excl,
           "partial": partial}
    return spaces, members, kw, ctx


def _run_space_fit(args: argparse.Namespace) -> None:
    from psytwill.space import fit_block, save_fit

    spaces, members, kw, ctx = _space_fit_setup(args)
    like, windows, item_record, rep, n_excl, partial = (ctx[k] for k in ("like", "windows", "item_record", "rep",
                                                                           "n_excl", "partial"))
    fit = fit_block(spaces, members, **kw)
    targets = kw["targets"]
    sel = fit.manifest["selection"]
    if sel:
        print(f"  selection {sel['expression']!r}"
              + (f": dropped member(s) with no matching column: {', '.join(sel['dropped_members'])}"
                 if sel["dropped_members"] else ""))
    members = list(fit.members)
    windows = {m: w for m, w in windows.items() if m in members}
    for m in members:
        pm = fit.manifest["per_member"][m]
        if pm["bookkeeping_columns"]:
            print(f"  {m}: bookkeeping column(s) left out: {', '.join(pm['bookkeeping_columns'])}")
        if pm["deselected_columns"]:
            print(f"  {m}: {len(pm['deselected_columns'])} column(s) not selected; "
                  f"{len(pm['labels'] or {})} kept")
        for col, others in pm["circular_with"].items():
            print(f"  {m}: {col} is derived_from the checkpoint of {', '.join(others)} (circular_with)")
    for m in members:
        pm = fit.manifest["per_member"][m]
        if pm["masked_columns"]:
            n_abs = fit.manifest["null_policy"]["n_member_rows_absent"][m]
            print(f"  {m}: absent from {n_abs} row(s), masked on {', '.join(pm['masked_columns'])}")
        if pm["low_support_columns"]:
            print(f"  {m}: dropped (support < {fit.manifest['min_support']} rows): "
                  f"{', '.join(pm['low_support_columns'])}")
        if pm["undefinable_rows_dropped"]:
            print(f"  {m}: {pm['undefinable_rows_dropped']} undefinable row(s) dropped")
        if pm["suspected_gated_missing"]:
            print(f"  {m}: WARNING declared `missing` but looks gated: {pm['suspected_gated_missing']}")
    from psytwill.space import member_source

    fit.manifest["member_sources"] = {m: member_source(m)[0] for m in members
                                      if member_source(m)[1] is not None}
    from psytwill.space import label_windows

    for m, w in windows.items():
        pm = fit.manifest["per_member"][m]
        # the columns the fit kept: one dropped for NaNs or low support sets no window
        cols = pm.get("labels")
        kept = set(fit.map.whiteners[m].features)
        lw = label_windows(None if cols is None else {c: e for c, e in cols.items() if c in kept}, w)
        pm.update(lw if lw is not None else w)
    fit.manifest["inputs"] = [str(p) for p in args.features]
    fit.manifest["target_inputs"] = [str(p) for p in (args.target_features or [])]
    fit.manifest["item_masks"] = item_record
    for m in members:
        if fit.manifest["per_member"][m].get("item_masked_rows"):
            print(f"  {m}: absent from {fit.manifest['per_member'][m]['item_masked_rows']} row(s) whose "
                  "window reads two items (item masks)")
    fit.manifest["key"] = args.key
    fit.manifest["window"] = args.window
    fit.manifest["n_excluded_ids"] = n_excl
    fit.manifest["exclude_ids_file"] = args.exclude_ids
    fit.manifest["exclude_rows_file"] = args.exclude_rows
    fit.manifest["n_excluded_rows"] = dict(rep.excluded_rows)
    fit.manifest["row_accounting"] = _fit_accounting(rep.row_accounting, fit.manifest, args)
    fit.manifest["row_cache"] = rep.row_cache
    fit.manifest["like"] = like
    fit.manifest["declarations"] = [d.strip() for d in (args.declare or []) if d.strip()]
    npz, manifest, curve = save_fit(fit, args.output, stem=args.stem)
    partial.unlink(missing_ok=True)
    verdict = ("criterion not scored" if fit.manifest["subsumes_all_members"] is None else
               "SUBSUMES all members" if fit.manifest["subsumes_all_members"] else "does NOT subsume every member")
    failing = [m for m in fit.manifest["deferred_members"]
               if fit.manifest["per_member"][m]["passed_all_folds"] is not True]
    if fit.manifest["subsumes_non_deferred"] and failing:
        verdict = f"subsumes every member except deferred {', '.join(failing)}"
    print(f"psytwill space fit [{args.block}] -> {manifest}")
    print(f"  k={fit.k} ({verdict}); PR bound {fit.manifest['pr_sum_bound']:.1f}; "
          f"n={fit.manifest['n_rows']} rows, {len(members)} members, excluded {n_excl} ids")
    if fit.manifest["criterion"].get("name") == "variance_kept":
        _print_variance_kept(fit)
        _print_placement(fit.manifest["placement"], fit.k)
        print(f"  weights {npz}\n  curve {curve}")
        return
    for m in members:
        pm = fit.manifest["per_member"][m]
        print(f"  {m:<18} PR {pm['participation_ratio']:6.1f} rank {pm['whitened_rank']:>4}  "
              f"R2 {min(pm['r2_per_fold']) if pm['r2_per_fold'] else float('nan'):.3f}  "
              f"overlap {min(pm['overlap_per_fold']) if pm['overlap_per_fold'] else float('nan'):.3f}  "
              f"{_verdict(pm['passed_all_folds'])}"
              + ("  (R2/overlap pooled; verdict over corpora, below)" if args.per_corpus else ""))
        for c, pc in pm.get("per_corpus", {}).items():
            if pc["passed"] is None:
                print(f"      {c:<16} n {pc['n_rows']:>6}  UNSCOREABLE  ({pc['unscoreable']})")
                continue
            print(f"      {c:<16} R2 {pc['r2']:.3f}  overlap p {pc['overlap_p']:.3f}  "
                  f"n {pc['n_rows']:>6}  {_verdict(pc['passed'])}  (out of fold)")
    for t in targets:
        pt = fit.manifest["per_target"][t]
        r2s = pt["r2_per_fold"]
        print(f"  TARGET {t:<11} (outside the block) R2 {min(r2s) if r2s else float('nan'):.3f}  "
              f"{'covered' if pt['covered_at_k'] else 'UNSCOREABLE' if pt['covered_at_k'] is None else 'NOT covered'}"
              f" at k={fit.k}")
        for c, pc in pt.get("per_corpus", {}).items():
            if pc["passed"] is None:
                print(f"      {c:<16} n {pc['n_rows']:>6}  UNSCOREABLE  ({pc['unscoreable']})")
                continue
            print(f"      {c:<16} R2 {pc['r2']:.3f}  overlap p {pc['overlap_p']:.3f}  "
                  f"n {pc['n_rows']:>6}  {_verdict(pc['passed'])}  (out of fold)")
    print(f"  weights {npz}\n  curve {curve}")


def _print_variance_kept(fit) -> None:
    """Per-member worst-cell variance kept, then the rule 5.3 record (moves, binder)."""
    man = fit.manifest
    crit = man["criterion"]

    def f3(v):
        return "  n/a" if v is None else f"{v:.3f}"

    print(f"  criterion variance kept >= {crit['floor']:.2f} ({crit['scope'].replace('_', ' ')}, "
          f"worst of {man['n_splits']} folds)")
    for m in fit.members:
        pm = man["per_member"][m]
        cell = pm["var_kept_worst_cell"]
        where = f"  ({cell['corpus']}, fold {cell['fold']}, n {cell['n_rows']})" if cell else ""
        print(f"  {m:<18} PR {pm['participation_ratio']:6.1f} rank {pm['whitened_rank']:>4}  "
              f"kept {f3(pm['var_kept_worst'])}{where}  {_verdict(pm['passed_all_folds'])}"
              + (f"  [low-variance cells skipped: {', '.join(pm['low_variance_cells'])}]"
                 if pm["low_variance_cells"] else ""))
    for a in man["attached_given"]:
        print(f"  ATTACHED {a} (kept out of the block, as the --like source moved it)")
    def cols(mv):
        return f", {mv['width']} columns" if mv.get("width") is not None else ""

    for mv in man["auto_attached"]:
        print(f"  ATTACHED {mv['member']} (rank {mv['whitened_rank']}{cols(mv)}, rule 5.3): kept "
              f"{f3(mv['var_kept'])} at k={mv['k_below']} in {mv['corpus']} fold {mv['fold']}; k {mv['k_with']} "
              f"with it -> {mv['k_without']} without")
    for mv in man.get("auto_attach_not_kept") or []:
        print(f"  considered {mv['member']} (rank {mv['whitened_rank']}{cols(mv)}): moving it left k at "
              f"{mv['k_without']} (from {mv['k_with']}), so it stays in the block (rule 5.3: only moves that "
              f"shrink what ships)")
    b = man["binding"]
    if b:
        auto = crit["auto_attach_max_rank"]
        not_kept = {mv["member"] for mv in man.get("auto_attach_not_kept") or []}
        material = b.get("material")
        high = auto is None or b["whitened_rank"] > auto
        note = ("stays: rank above the auto-move's (rule 5.3; recorded, not a decision; moving it would "
                "ship fewer columns)" if high and material is not False
                else "stays: rank above the auto-move's, and moving it would not ship fewer columns (rule 5.3)"
                if high
                else "kept: moving it did not shrink what ships" if b["member"] in not_kept
                else "not moved: the last deciding member")
        net = f", net {b['net_gain']:+d} columns" if b.get("net_gain") is not None else ""
        print(f"  binding {b['member']} (rank {b['whitened_rank']}{cols(b)}): kept {f3(b['var_kept'])} at "
              f"k={b['k_below']} in {b['corpus']} fold {b['fold']}; k {b['k_with']} with it, {b['k_without']} "
              f"without{net} -- {note}")


def _print_placement(pl: dict, k: int, *, census: bool = True) -> None:
    """The placement contract (rule 5.4): k' per gate class, then the fit rows' census."""
    print(f"  placement contract (rule 5.4, cond <= {pl['cond_max']:g}; gates: {pl.get('gates_source', 'battery')}"
          + (f" {pl['battery_version']}" if pl.get("battery_version") else "") + ")")
    cen = (pl.get("census") or {}).get("classes", {}) if census else {}
    for c in pl["classes"]:
        share = cen.get(c["name"], {}).get("share")
        keeps = c.get("keeps") or {}
        low = sorted((v["var_kept_worst"], m) for m, v in keeps.items() if v and v["var_kept_worst"] is not None)
        cond = c["cond_at_k_prime_stable"]
        print(f"  {c['name']:<22} k' {c['k_prime_stable']:>4} of {k} (exists {c['k_prime_exists']:>4}, "
              f"rank sum {c['rank_sum']:>4}, cond {'n/a' if cond is None else f'{cond:.2f}'})"
              + (f"  {share:6.1%} of fit rows" if share is not None else "")
              + (f"  least kept {low[0][1]} {low[0][0]:.3f}" if low else "")
              + (f"  absent: {', '.join(c['absent'])}" if c["absent"] else ""))
    none = cen.get("none")
    if none is not None:
        print(f"  {'none':<22} k' {0:>4} of {k} (every gate off: no member present, unplaced)"
              + (f"  {none['share']:6.1%} of fit rows" if none.get("share") is not None else ""))
    und = (pl.get("census") or {}).get("undeclared") or [] if census else []
    for u in und[:10]:
        print(f"  UNDECLARED pattern (absent {', '.join(u['absent']) or 'none'}): {u['n_rows']} fit rows, "
              f"k' {u['k_prime_stable']}")
    if len(und) > 10:
        print(f"  ... {len(und) - 10} more undeclared patterns (manifest `placement.census.undeclared`)")


def _run_space_placement(args: argparse.Namespace) -> None:
    from psytwill.placement import STABLE_COND_MAX, placement_contract
    from psytwill.space import load_fit

    rows = []
    for path in args.space:
        fit = load_fit(path)
        pl = placement_contract(fit.map, fit.k, cond_max=args.cond_max or STABLE_COND_MAX)
        print(f"psytwill space placement [{fit.block}, k={fit.k}] {path}")
        _print_placement(pl, fit.k, census=False)
        for c in pl["classes"]:
            rows.append({"block": fit.block, "manifest": str(path), "k": fit.k, "class": c["name"],
                         "gates": "+".join(c["gates"]), "absent": ";".join(c["absent"]),
                         **{f: c[f] for f in ("rank_sum", "k_prime_exists", "k_prime_stable",
                                               "cond_at_k_prime_stable", "cond_at_k")}})
    if args.output:
        import pandas as pd

        pd.DataFrame(rows).to_csv(args.output, index=False)
        print(f"  {args.output}")


def _verdict(passed: bool | None) -> str:
    return "UNSCOREABLE" if passed is None else "pass" if passed else "FAIL"


def _segments_for(args: argparse.Namespace) -> tuple[dict, dict]:
    """Segments of every input table when rows are on a time grid, and a per-table record."""
    from psytwill.windows import table_segments

    if not args.window or "time" not in str(args.key).split(","):
        return {}, {}
    segs: dict = {}
    record = {}
    for path in args.features:
        got = table_segments(path)
        record[str(path)] = len(got) if got else None
        clash = set(got) & set(segs)
        if clash:
            raise SpaceError(f"stimulus id(s) {sorted(clash)[:3]} carry segments in two tables")
        segs.update(got)
    return segs, record


def _item_masks_for_fit(args: argparse.Namespace, spaces: dict, members: list, rep) -> tuple[dict, dict]:
    """``({member: {column: row labels}}, record)``: rows whose window reads two items."""
    import numpy as np

    from psytwill.labels import resolve
    from psytwill.windows import item_masks, numeric_windows

    segs, per_table = _segments_for(args)
    record = {"hop": args.window, "segments_units_per_table": per_table,
              "note": "null = the table records no segments: each clip is one item"}
    if not segs:
        return {}, record
    absent = {}
    for m in members:
        raw = (rep.labels or {}).get(m)
        cols = resolve(raw, spaces[m].features, model=m, where=f"member {m!r}") if raw else None
        masks = item_masks(spaces[m], numeric_windows(cols), segs, args.window)
        if masks:
            lab = spaces[m].labels
            absent[m] = {c: {lab[i] for i in np.flatnonzero(v)} for c, v in masks.items()}
    return absent, record


def _read_members(fit, spaces: dict, segs: dict, hop: float | None, causal: bool) -> tuple[dict, dict, dict]:
    """Members as a projection reads them: item-masked and, with ``causal``, shifted.

    Returns ``(spaces, {member: absent row labels}, {member: record})``.
    """
    import numpy as np

    from psytwill.windows import read_absent

    if not hop or (not segs and not causal):
        return spaces, {}, {}
    out, absent, record = dict(spaces), {}, {}
    for m in fit.members:
        cols = (fit.manifest.get("per_member", {}).get(m, {}) or {}).get("labels")
        if not cols:
            continue
        sp, mask, rec = read_absent(spaces[m], cols, segs, hop, causal=causal)
        out[m] = sp
        if mask.any():
            absent[m] = {sp.labels[i] for i in np.flatnonzero(mask)}
        if rec.get("absent_rows") or rec.get("causal_shifts"):
            record[m] = rec
    return out, absent, record


def _project_frame(fit, spaces: dict, key: str, view: str, k: int | None = None,
                   absent: dict | None = None, absent_rows: dict | None = None):
    """Block scores, keys first. ``absent_rows`` ({member: count}) accumulates, per member,
    the written rows it was absent from (a metric view fixes its g from them, rule 3e.2)."""
    import pandas as pd

    S, labels, present = fit.project(spaces, view=view, k=k, absent=absent, return_present=True)
    if absent_rows is not None:
        for m, p in present.items():
            absent_rows[m] = absent_rows.get(m, 0) + int((~p).sum())
    df = pd.DataFrame(S, columns=[f"{fit.block}_{j:03d}" for j in range(S.shape[1])])
    parts = [lab.split("|") for lab in labels]
    for j, kname in enumerate(key.split(",")):
        df.insert(j, kname, [p[j] if j < len(p) else None for p in parts])
    return df


def _subspace_frame(fit, objs: dict, spaces: dict, key: str, absent: dict | None = None):
    """Every subspace object's orthonormal coordinates on the aligned rows: ``<object>__<jjj>``
    columns (NaN where the object cannot place a row), keys first."""
    import numpy as np
    import pandas as pd

    from psytwill.shared_unique import project_subspaces

    placed, labels = project_subspaces(objs, fit, spaces, absent=absent)
    blocks = [pd.DataFrame(np.asarray(v, dtype=float), columns=[f"{n}__{j:03d}" for j in range(v.shape[1])])
              for n, v in placed.items() if v.shape[1]]
    parts = [lab.split("|") for lab in labels]
    keys = pd.DataFrame({kname: [p[j] if j < len(p) else None for p in parts]
                         for j, kname in enumerate(key.split(","))})
    return pd.concat([keys, *blocks], axis=1)  # one concat: inserting 275 objects' keys fragments


def _load_subspaces_for(args: argparse.Namespace, fit) -> tuple[dict, dict]:
    """``--subspaces`` read and checked against ``--space``; ``--objects`` keeps the named ones."""
    import hashlib

    from psytwill.shared_unique import load_subspaces

    objs, doc = load_subspaces(args.subspaces)
    sha = hashlib.sha256(Path(args.space).read_bytes()).hexdigest()
    if doc.get("fit_manifest_sha256") != sha:
        raise SpaceError(f"{args.subspaces} was estimated on {doc.get('fit_manifest')} "
                         f"(sha256 {str(doc.get('fit_manifest_sha256'))[:12]}…), not on {args.space} "
                         f"({sha[:12]}…): project through the fit the subspaces belong to")
    if args.objects:
        want = _split(args.objects)
        missing = [n for n in want if n not in objs]
        if missing:
            raise SpaceError(f"--objects: {', '.join(missing)} not in {args.subspaces}")
        objs = {n: objs[n] for n in want}
    return objs, doc


def _run_space_subspaces(args: argparse.Namespace) -> None:
    """Shared and unique subspaces of a frozen block, and their split-half gate (psytwill.shared_unique)."""
    import hashlib
    import json
    import time

    import numpy as np

    from psytwill import shared_unique as su
    from psytwill.space import _take_rows, fit_block, load_fit, select_features
    from psytwill.store import align_spaces

    t0 = time.time()
    like = Path(args.like)
    frozen = load_fit(like)
    stem = args.stem or f"{frozen.block}_subspaces"

    def say(msg):
        print(f"  [{time.time() - t0:.0f} s] {msg}", flush=True)

    # the frozen fit's own inputs and rows, exactly as `space fit --like` reads them
    fit_args = build_parser().parse_args(["space", "fit", "--like", str(like), "--no-criterion",
                                          "-o", str(args.output), "--stem", f"{stem}_refit"]
                                         + (["--row-cache", str(args.row_cache)] if args.row_cache else []))
    spaces, members, kw, _ = _space_fit_setup(fit_args, curve_to_disk=False)
    if kw.get("targets"):
        raise SpaceError(f"{like.name} has outside targets; subspaces read the block's members only")
    full = fit_block(spaces, members, keep_rows=True, **kw)
    if list(full.members) != list(frozen.members):
        raise SpaceError(f"the refit keeps members {full.members}, the frozen fit {frozen.members}: the inputs "
                         f"changed since {like.name} was fitted")
    # a saved fit keeps no row labels: its row count and every member's kept columns stand in for them
    n_frozen = int(frozen.manifest["n_rows"])
    if len(full.labels) != n_frozen:
        raise SpaceError(f"the refit has {len(full.labels)} rows, the frozen fit {n_frozen}: the inputs changed "
                         f"since {like.name} was fitted")
    moved = [m for m in frozen.members
             if list(full.map.whiteners[m].features) != list(frozen.map.whiteners[m].features)]
    if moved:
        raise SpaceError(f"the refit keeps other columns than {like.name} for {', '.join(moved)}: the inputs "
                         f"changed since it was fitted")
    say(f"fit rows {len(full.labels)} over {len(full.members)} members (the frozen fit's count and columns)")

    def concat_through(fit_map):
        return fit_map.concat({m: select_features(full.rows[m], fit_map.whiteners[m].features)
                               for m in fit_map.members})

    W = concat_through(frozen.map)
    weights = full.row_weights
    read_members = _split(args.read_members) if args.read_members else None
    objs, info = su.block_subspaces(frozen.map, W, c=args.shared_c, unique=args.unique,
                                    max_absent=args.max_absent, weights=weights, read_members=read_members)
    Sr, Ur = objs["S"].raw_scores(frozen.map, W), objs["U"].raw_scores(frozen.map, W)
    ok = np.isfinite(Sr).all(axis=1) & np.isfinite(Ur).all(axis=1)
    overlap = {**su.span_overlap(Sr[ok], Ur[ok]), "n_rows": int(ok.sum())}
    k = int(frozen.k)
    Fr, Rr = frozen.map.scores_from_concat(W, k), full.map.scores_from_concat(concat_through(full.map), k)
    ok = np.isfinite(Fr).all(axis=1) & np.isfinite(Rr).all(axis=1)
    refit = {**su.span_overlap(Fr[ok], Rr[ok]), "k": k, "n_rows": int(ok.sum())}
    say(f"S {objs['S'].dim} dims; U {objs['U'].dim} dims over {len(info['read']) - len(info['shared_only'])} "
        f"members; S/U msc {overlap['msc']}; refit vs frozen top-{k} msc {refit['msc']:.4f}")

    gate = None
    gate_meta = None
    if not args.no_gate:
        half = su.unit_halves(full.labels, args.half_seed)
        _, aligned_labels = align_spaces({m: spaces[m] for m in members})
        row_half = su.unit_halves(aligned_labels, args.half_seed)
        read_cols = np.zeros(W.shape[1], dtype=bool)
        for m in info["read"]:
            read_cols[su.member_slices(frozen.map)[m]] = True
        halves, half_info = [], []
        for h in (0, 1):
            sub = {m: _take_rows(sp, su.unit_halves(sp.labels, args.half_seed) == h) for m, sp in spaces.items()}
            kh = dict(kw)
            for key in ("groups", "corpora"):
                if kh.get(key) is not None:
                    kh[key] = [v for v, hh in zip(kh[key], row_half) if hh == h]
            fh = fit_block(sub, members, **kh)
            if list(fh.members) != list(frozen.members):
                raise SpaceError(f"half {h} keeps members {fh.members}; the block has {frozen.members}")
            Wh = concat_through(fh.map)
            oh, ih = su.block_subspaces(fh.map, Wh, c=args.shared_c, unique=args.unique,
                                        max_absent=args.max_absent, weights=weights, rows=half == h, basis=False,
                                        read_members=read_members)
            halves.append((oh, fh.map, Wh))
            half_info.append({"half": h, "n_fit_rows": int(fh.manifest["n_rows"]),
                              "n_units": int(len({su.unit_of(x) for x in fh.labels})), **ih})
            say(f"half {h}: {fh.manifest['n_rows']} rows; S {oh['S'].raw_dim} dims")
        ref = W[:, read_cols]
        gate = su.reproducibility(halves, ref, n_random=args.n_random,
                                  seed=args.half_seed, msc_min=args.gate_msc, margin=args.gate_margin)
        gate.insert(2, "dim", [objs[n].dim if n in objs else 0 for n in gate["object"]])
        for n, p in zip(gate["object"], gate["passed"]):
            if n in objs:
                objs[n].detail["gate_passed"] = None if p is None or p != p else bool(p)
        gate_meta = {"half_seed": args.half_seed, "n_random": args.n_random, "msc_min": args.gate_msc,
                     "margin": args.gate_margin, "halves": half_info}
    draws, draw_info = ({}, None) if not args.draws else su.draw_subspaces(
        objs, frozen.map, W, n=args.draws, seed=args.draw_seed, weights=weights)
    if draws:
        say(f"draws: {args.draws} x (S, U, ref) at d {draw_info['d']}; per-member S draws "
            f"{draw_info['per_member_dim']}")
    raw = like.read_bytes()
    meta = {"block": frozen.block, "fit_manifest": str(like.resolve()),
            "fit_manifest_sha256": hashlib.sha256(raw).hexdigest(), "k": k, "members": list(frozen.members),
            "shared_c": args.shared_c, "unique": args.unique, "max_absent": args.max_absent,
            "read_members": None if read_members is None else objs["S"].reads, "shared_place_k": objs["S"].place_k,
            "n_fit_rows": len(full.labels), "row_weights": (json.loads(raw).get("corpus_weights") or {}).get("scheme"),
            "unique_info": info, "overlap_S_U": overlap, "refit_vs_frozen": refit, "gate_settings": gate_meta,
            "draws": draw_info,
            "seconds": round(time.time() - t0)}
    npz, js = su.save_subspaces({**objs, **draws}, meta, args.output, stem=stem, gate=gate)
    print(f"psytwill space subspaces [{frozen.block}] -> {js}")
    rows = {} if gate is None else {r["object"]: r for r in gate.to_dict("records")}
    if draws:
        print(f"  + {len(draws)} draws (d {draw_info['d']})")
    for n, o in objs.items():
        r = rows.get(n)
        if r is None:
            verdict = ""
        elif r["n_rows"]:
            verdict = f"  msc {r['msc']:.3f} vs random {r['random_msc']:.3f}: {'PASS' if r['passed'] else 'fail'}"
        else:
            verdict = f"  {r['reason']}"
        print(f"  {n}: {o.dim} dims{verdict}")


def _run_space_project(args: argparse.Namespace) -> None:
    import pandas as pd

    from psytwill.space import load_fit
    from psytwill.store import distinct_values

    if args.chunk_size is not None and args.chunk_size < 1:
        raise SpaceError(f"--chunk-size {args.chunk_size}: give a positive number of stimulus_ids per chunk")
    fit = load_fit(args.space)
    k = fit.k if args.k is None else args.k
    if not 1 <= k <= fit.k:
        raise SpaceError(f"--k {k} is outside {args.space}'s 1..{fit.k}; a projection can only drop components")
    subs, sub_doc = (None, None)
    if args.objects and not args.subspaces:
        raise SpaceError("--objects names subspace objects: give --subspaces")
    if args.subspaces:
        if args.k is not None or args.view != "covariance":
            raise SpaceError("--subspaces writes each object's own orthonormal coordinates: drop --k and --view")
        subs, sub_doc = _load_subspaces_for(args, fit)

    absent_rows = {m: 0 for m in fit.members}

    def frame(spaces, absent):
        if subs is not None:
            return _subspace_frame(fit, subs, spaces, args.key, absent)
        return _project_frame(fit, spaces, args.key, args.view, k, absent, absent_rows)

    if args.causal:
        if not args.window or "time" not in args.key.split(","):
            raise SpaceError("--causal shifts windows along time: it needs a time key and --window")
        pm = fit.manifest.get("per_member", {})
        if not any("window_sec" in e for m in fit.members for e in ((pm.get(m) or {}).get("labels") or {}).values()):
            raise SpaceError(f"--causal needs the fit's per-column window labels (Contract B 1.4, space schema "
                             f">= 1.17); {args.space} records none. Refit on refreshed tables.")
    segs, seg_tables = _segments_for(args)
    reads: dict = {}
    chunked = {}
    if args.chunk_size:
        # Every step after the load is row-wise (frozen whiteners, inner row
        # alignment, undefinable and unplaced rows dropped), so projecting
        # disjoint stimulus_id slices and concatenating is the whole-table
        # result; sorted ids keep the whole table's row order.
        ids = sorted(set().union(*(distinct_values(f, "stimulus_id") for f in args.features)))
        chunks = [ids[i:i + args.chunk_size] for i in range(0, len(ids), args.chunk_size)]
        feats = {m: list(fit.map.whiteners[m].features) for m in fit.members}
        frames = []
        memo: dict = {}  # tables' models and exclusion sets, read once for every chunk
        for i, chunk in enumerate(chunks):
            ns = argparse.Namespace(**{**vars(args), "include_ids": set(chunk)})
            spaces, _, _, _ = _space_load(ns, members=fit.members, partial_features=feats, verbose=False,
                                          memo=memo)
            if min(sp.n for sp in spaces.values()) == 0:
                continue  # a member with no rows here: the inner alignment places none of them
            spaces, absent, rec = _read_members(fit, spaces, segs, args.window, args.causal)
            for m, r in rec.items():
                acc = reads.setdefault(m, {"item_masked_rows": 0, "absent_rows": 0})
                acc["item_masked_rows"] += r["item_masked_rows"]
                acc["absent_rows"] += r["absent_rows"]
                if "causal_shifts" in r:
                    acc["causal_shifts"] = r["causal_shifts"]
            frames.append(frame(spaces, absent))
            del spaces
            print(f"  chunk {i + 1}/{len(chunks)}: {len(frames[-1])} rows", flush=True)
        cols = args.key.split(",") + ([f"{n}__{j:03d}" for n, o in subs.items() for j in range(o.dim)]
                                      if subs is not None else [f"{fit.block}_{j:03d}" for j in range(k)])
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)
        chunked = {"chunk_size": args.chunk_size, "chunks": len(chunks)}
    else:
        spaces, _, _, _ = _space_load(args, members=fit.members)
        spaces, absent, reads = _read_members(fit, spaces, segs, args.window, args.causal)
        df = frame(spaces, absent)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".parquet":
        df.to_parquet(out, index=False)
    else:
        df.to_csv(out, index=False)
    # `k` is the columns written (relate.read_scores checks it); `fit_k` names the fit's own when it differs
    meta = {"space": str(Path(args.space).resolve()), "block": fit.block, "k": k, **({"fit_k": fit.k} if k != fit.k else {}),
            "inputs": [str(p) for p in args.features],
            "key": args.key, "window": args.window, "rows": int(len(df)), "view": args.view, **chunked,
            "causal": bool(args.causal), "segments_units_per_table": seg_tables, "window_reads": reads}
    if subs is None:
        import hashlib

        from psytwill.views import as_stored, resolve_view

        # the scores as written are a view too (alpha 1, g 1); `space view apply` reads the rest from here
        meta["space_sha256"] = hashlib.sha256(Path(args.space).read_bytes()).hexdigest()
        meta["member_absent_rows"] = absent_rows
        rv = resolve_view(as_stored(), fit, k_scores=k, members_absent=[m for m, n in absent_rows.items() if n])
        meta["metric_view"] = {**rv.record(), "block": fit.block, "block_view": args.view,
                               "fit_manifest": str(Path(args.space).resolve()),
                               "fit_manifest_sha256": meta["space_sha256"]}
    if subs is not None:
        import hashlib

        meta.pop("k")
        meta["view"] = "subspace (each object's orthonormal coordinates on the fit rows)"
        meta["subspaces"] = {"path": str(Path(args.subspaces).resolve()),
                             "sha256": hashlib.sha256(Path(args.subspaces).read_bytes()).hexdigest(),
                             "schema_version": sub_doc["schema_version"],
                             "objects": {n: {"kind": o.kind, "dim": o.dim, "columns": f"{n}__000..{n}__{o.dim - 1:03d}"
                                             if o.dim else None, "gate_passed": o.detail.get("gate_passed"),
                                             **({"draw_of": o.detail["draw_of"]} if "draw_of" in o.detail else {})}
                                         for n, o in subs.items()}}
        (out.parent / (out.name.removesuffix(out.suffix) + ".meta.json")).write_text(json.dumps(meta, indent=2))
        print(f"psytwill space project [{fit.block}, {len(subs)} subspace objects] -> {out}  ({len(df)} rows)")
        return
    (out.parent / (out.name.removesuffix(out.suffix) + ".meta.json")).write_text(json.dumps(meta, indent=2))
    print(f"psytwill space project [{fit.block}, k={k}{f' of {fit.k}' if k != fit.k else ''}] -> {out}  ({len(df)} rows)")


def _view_spec_from_args(args: argparse.Namespace):
    from psytwill.views import ViewSpec, as_stored

    weights = None
    if args.weights:
        text = args.weights.strip()
        # inline JSON first: a long JSON string is not a usable path (stat raises ENAMETOOLONG)
        weights = json.loads(text if text.startswith("{") else Path(text).read_text())
    if args.as_stored:
        if args.alpha is not None or weights is not None or args.presence:
            raise SpaceError("--as-stored takes no --alpha, --presence or --weights (it is alpha 1, g 1)")
        spec = as_stored(args.name)
        return ViewSpec(**{**spec.to_record(), "k": args.k, "flag": args.flag, "note": args.note})
    if args.presence == (weights is not None):
        raise SpaceError("give one of --as-stored, --presence or --weights")
    if args.presence:
        return ViewSpec(name=args.name, g_rule="presence", alpha=args.alpha, k=args.k, source="presence",
                        flag=args.flag, note=args.note)
    return ViewSpec(name=args.name, g_rule="weights", alpha=args.alpha, weights=weights, k=args.k,
                    source=args.source or "declared", flag=args.flag, note=args.note)


def _run_space_view_add(args: argparse.Namespace) -> None:
    from psytwill.views import add_view, views_path_for

    spec = _view_spec_from_args(args)
    path = Path(args.views) if args.views else views_path_for(args.space)
    doc = add_view(path, spec, args.space, replace=args.replace)
    print(f"psytwill space view add [{doc['block']}] {spec.name} ({spec.g_rule}, source {spec.source}"
          f"{', flagged' if spec.flag else ''}) -> {path}  (revision {doc['revision']}, "
          f"{len(doc['views'])} view(s))")


#: Long rows per row group of a `space view apply` table: pyarrow's default, so
#: the table streamed block by block is the file one whole-frame to_parquet wrote.
_VIEW_ROW_GROUP = 1024 * 1024


def _write_view_table(out: Path, df, keys: list[str], Z, model: str) -> None:
    """Write view scores ``Z`` (one row per ``df`` row) as a long-form features
    table: one row per score row x column, row-major.

    Built and written one row group at a time, so memory holds ``Z`` and one
    block rather than the whole long frame (several hundred bytes a long row).
    The Arrow schema is worked out once, from every score row's keys, so a
    block whose object-dtype key holds only None still takes the column's type.
    Without pyarrow (pandas on another parquet engine) the whole frame is
    written in one to_parquet, as before streaming.
    """
    import numpy as np
    import pandas as pd

    n, r = Z.shape
    w = max(3, len(str(r - 1)))
    # `space project` writes keys as split label strings; the store's sub-stimulus keys (time, chunk_idx...)
    # are numeric, and bench bins `time` arithmetically. stimulus_id stays a string even when it looks numeric.
    total = n * r
    kcols = {}
    for kc in keys:
        col = df[kc]
        if kc != "stimulus_id":
            try:
                col = pd.to_numeric(col)
            except (TypeError, ValueError):
                pass
        # the dtype the whole repeated column would infer (repeating a value changes no inference;
        # with no long rows, the column repeated zero times is empty and infers from nothing)
        values = col.to_numpy()
        kcols[kc] = pd.Series(values if total else values[:0]).array
    names = np.array([f"{model}_{j:0{w}d}" for j in range(r)])
    flat = Z.reshape(-1)

    def block(row, j, value):
        long = pd.DataFrame({kc: v.take(row) for kc, v in kcols.items()})
        long["model"] = model
        long["feature"] = names[j]
        long["value"] = value
        long["value_str"] = pd.Series([None] * len(long), dtype="string")
        long["modality"], long["extractor"], long["extractor_version"] = "space", "psytwill", __version__
        return long

    def rows_of(start, stop):
        return np.divmod(np.arange(start, stop), r) if r else (np.arange(0), np.arange(0))

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        block(*rows_of(0, total), flat).to_parquet(out, index=False)
        return
    # every score row once holds every key value the long frame repeats, so it infers the same
    # Arrow types and pandas metadata; with no long rows (r = 0) the one empty block is the frame
    srow = np.arange(n) if total else np.arange(0)
    schema = pa.Table.from_pandas(block(srow, np.zeros(len(srow), dtype=np.intp),
                                        np.zeros(len(srow), dtype=flat.dtype)), preserve_index=False).schema
    with pq.ParquetWriter(out, schema, compression="snappy") as writer:
        for start in range(0, max(total, 1), _VIEW_ROW_GROUP):
            stop = min(start + _VIEW_ROW_GROUP, total)
            table = pa.Table.from_pandas(block(*rows_of(start, stop), flat[start:stop]), schema=schema,
                                         preserve_index=False)
            writer.write_table(table, row_group_size=_VIEW_ROW_GROUP)
            del table


def _run_space_view_apply(args: argparse.Namespace) -> None:
    import hashlib

    import numpy as np
    import pandas as pd

    from psytwill.space import load_fit
    from psytwill.spaces import EMBEDDING_RE
    from psytwill.views import apply_view, check_views_for_fit, get_view, load_views, resolve_view

    src = Path(args.scores)
    meta_path = src.parent / (src.name.removesuffix(src.suffix) + ".meta.json")
    if not meta_path.exists():
        raise SpaceError(f"{src} has no {meta_path.name}; a view reads a `space project` output and its meta")
    smeta = json.loads(meta_path.read_text())
    if "metric_view" not in smeta or "member_absent_rows" not in smeta:
        raise SpaceError(f"{meta_path} records no per-member presence (written before psytwill 0.80): "
                         "re-project with `space project` so the view can fix its g")
    manifest = Path(smeta["space"])
    sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if sha != smeta["space_sha256"]:
        raise SpaceError(f"{manifest} changed since {src} was projected (sha256 {sha[:12]}… vs "
                         f"{smeta['space_sha256'][:12]}…)")
    fit = load_fit(manifest)
    views_rec = None
    if args.views:
        doc = load_views(args.views)
        check_views_for_fit(doc, manifest)
        spec = get_view(doc, args.name)
        views_rec = {"path": str(Path(args.views).resolve()),
                     "sha256": hashlib.sha256(Path(args.views).read_bytes()).hexdigest(),
                     "revision": doc["revision"]}
        if any(getattr(args, a) for a in ("as_stored", "presence", "weights", "source", "flag", "note")) \
                or args.alpha is not None or args.k is not None:
            raise SpaceError("--views reads the named view; drop the inline view flags "
                             "(--as-stored, --presence, --weights, --alpha, --k, --source, --flag, --note)")
    else:
        spec = _view_spec_from_args(args)
    block_view = smeta.get("view", "covariance")
    if spec.g_rule != "as_stored" and block_view != "covariance":
        raise SpaceError(f"{src} holds {block_view!r} scores; a metric view reads covariance-view scores "
                         "(`space project` without --view)")
    k_scores = int(smeta["k"])
    absent = [m for m, n in smeta["member_absent_rows"].items() if n]
    rv = resolve_view(spec, fit, k_scores=k_scores, members_absent=absent)
    df = pd.read_parquet(src) if src.suffix == ".parquet" else pd.read_csv(src)
    keys = smeta["key"].split(",")
    cols = [f"{fit.block}_{j:03d}" for j in range(k_scores)]
    missing = [c for c in [*keys, *cols] if c not in df.columns]
    if missing:
        raise SpaceError(f"{src} lacks columns {missing[:5]} its meta promises")
    Z = apply_view(df[cols].to_numpy(dtype=float), fit, rv)
    model = args.model or f"{fit.block.lower()}_{spec.name.replace('-', '_')}"
    if EMBEDDING_RE.match(f"{model}_000") is None or EMBEDDING_RE.match(f"{model}_000")["prefix"] != model:
        raise SpaceError(f"model name {model!r} would not read back as one embedding (`<model>_<jjj>` columns)")
    n, r = Z.shape
    out = Path(args.output)
    if out.suffix != ".parquet":
        raise SpaceError("-o: a view table is long-form parquet (what `bench` reads)")
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_view_table(out, df, keys, Z, model)
    record = {**rv.record(), "block": fit.block, "block_view": block_view,
              "fit_manifest": str(manifest.resolve()), "fit_manifest_sha256": sha, "views_file": views_rec,
              "form": "as_stored" if spec.g_rule == "as_stored" else "factor (Z = S L, L Lt = M; Gram-exact)",
              "columns": r, "model": model}
    meta = {"type": "psytwill-space metric view", "psytwill_version": __version__,
            "scores": {"path": str(src.resolve()), "sha256": hashlib.sha256(src.read_bytes()).hexdigest()},
            "key": smeta["key"], "window": smeta.get("window"), "rows": int(n), "model": model,
            "metric_view": record}
    (out.parent / (out.name.removesuffix(out.suffix) + ".meta.json")).write_text(json.dumps(meta, indent=2))
    gtxt = ", ".join(f"{m} {v:g}" for m, v in rv.g.items() if v != 1.0) or "1 on every member"
    print(f"psytwill space view apply [{fit.block}] {spec.name}: alpha {rv.alpha:g}, k' {rv.k}, g {gtxt} "
          f"-> {out}  ({n} rows x {r} columns, model {model})")


def _run_space_membership_plan(args: argparse.Namespace) -> None:
    from psytwill.membership import plan

    path = plan(args.prereg)
    doc = json.loads(path.read_text())
    kinds = {}
    for f in doc["fits"]:
        kinds[f["kind"]] = kinds.get(f["kind"], 0) + 1
    print(f"psytwill space membership plan [{doc['base']['block']}, k {doc['base']['k']}]: "
          + ", ".join(f"{n} {k}" for k, n in kinds.items()) + f" fits -> {path}")
    print(f"  run each line of {path.parent / 'fits.txt'}; file evidence under {doc['evidence_dir']}")


def _run_space_membership_decide(args: argparse.Namespace) -> None:
    from psytwill.membership import decide

    path = decide(args.plan, args.output)
    doc = json.loads(path.read_text())
    print(f"psytwill space membership decide [{doc['block']}]: pruned {doc['pruned'] or 'none'}; "
          f"admitted {doc['admitted'] or 'none'}; {len(doc['members_after'])} members -> {path}")


def _run_space_check(args: argparse.Namespace) -> None:
    from psytwill.space import check_fit, load_fit

    fit = load_fit(args.space)
    spaces, _, _, _ = _space_load(args, members=fit.members)
    groups = None
    if args.groups_from_label:
        from psytwill.store import align_spaces

        _, labels = align_spaces({m: spaces[m] for m in fit.members})
        groups = [lab.split("|")[0] for lab in labels]
    rows = check_fit(fit, spaces, groups=groups, r2_min=args.r2_min, alpha=args.alpha, k_nn=args.k_nn,
                     n_perm=args.n_perm, eval_n=args.eval_n or None, block_size=args.block_size, random_state=args.seed)
    n_pass = sum(r["passed"] is True for r in rows)
    n_fail = sum(r["passed"] is False for r in rows)
    n_unscoreable = len(rows) - n_pass - n_fail
    print(f"psytwill space check [{fit.block}, k={fit.k}] on {rows[0]['n_rows']} rows: "
          f"{n_pass}/{n_pass + n_fail} scored members pass"
          + (f"; {n_unscoreable} UNSCOREABLE on this table" if n_unscoreable else ""))
    for r in rows:
        if r["passed"] is None:
            print(f"  {r['member']:<18} n {r['n_rows']}  UNSCOREABLE  ({r['unscoreable']})")
            continue
        print(f"  {r['member']:<18} R2 {r['r2']:.3f}  overlap {r['overlap']:.3f} (null {r['null_mean']:.3f}, q99 {r['null_q99']:.3f}, p={r['overlap_p']:.3f})  "
              f"{_verdict(r['passed'])}")
    if args.output:
        import pandas as pd

        pd.DataFrame(rows).to_csv(args.output, index=False)
        print(f"  {args.output}")
    if n_fail:
        raise SpaceError(f"{n_fail} member(s) not subsumed")
    if not n_pass:
        raise SpaceError("no member could be scored on this table")


def _read_ids(path: str | None) -> set[str] | None:
    if not path:
        return None
    return {line.strip() for line in Path(path).read_text().splitlines() if line.strip()}


def _run_relate_fit(args: argparse.Namespace) -> None:
    from psytwill.relate import read_scores, relate_tables, save_relation

    a, b = read_scores(args.a), read_scores(args.b)
    fit = relate_tables(a, b, name=args.name, join=args.join.split(","), pool_a=args.pool_a, pool_b=args.pool_b,
                        exclude_ids=_read_ids(args.exclude_ids), exclude_ids_file=args.exclude_ids,
                        groups_from_label=args.groups_from_label,
                        registers_from_label=args.registers_from_label, scope=args.scope, n_splits=args.n_splits,
                        n_perm=args.n_perm, block_size=args.block_size, r_min=args.r_min,
                        rank_cap=args.rank_cap, random_state=args.seed, fixed_k=args.fixed_k)
    npz, manifest = save_relation(fit, args.output, stem=args.stem)
    m = fit.manifest
    st = m["subspace_stability"]
    print(f"psytwill space relate fit [{m['name']}: {a.block} <-> {b.block}] on {m['n_rows']} paired rows: "
          f"k = {fit.k} (prefix at r >= {m['r_min']:.3f}; {m['count_r_ge_min']} components reach it)")
    print(f"  held-out r: first {m['r_cv'][0]:.3f}, k-th {m['r_cv'][fit.k - 1]:.3f}, next {m['r_cv'][fit.k]:.3f}"
          if fit.k < len(m['r_cv']) else f"  held-out r: first {m['r_cv'][0]:.3f}")
    print(f"  subspace stability (fold vs full, mean sq. canonical r): a {st['a']['mean']:.3f} (min {st['a']['min']:.3f}), "
          f"b {st['b']['mean']:.3f} (min {st['b']['min']:.3f})")
    if m["per_register"]:
        print("  per-register r (first, k-th): " + "; ".join(
            f"{r} n={v['n']} {v['r'][0]:.3f}, {v['r'][-1]:.3f}{'' if v['full_rank'] else ' (n <= 2k)'}"
            for r, v in m["per_register"].items()))
    print(f"  {manifest}\n  {npz}")


def _relate_pair(args: argparse.Namespace, *, with_index: bool = False):
    from psytwill.relate import load_relation, pair_tables, read_scores, require_side

    fit = load_relation(args.relation)
    a, b = read_scores(args.a), read_scores(args.b)
    require_side(fit, a, "a")
    require_side(fit, b, "b")
    sides = fit.manifest["sides"]
    idx, X, Y, _ = pair_tables(a, b, fit.manifest["join"], pool_a=sides["a"]["pool"], pool_b=sides["b"]["pool"],
                               exclude_ids=_read_ids(args.exclude_ids))
    return (fit, X, Y, idx, a, b) if with_index else (fit, X, Y)


def _run_relate_registers(args: argparse.Namespace) -> None:
    import numpy as np

    from psytwill.relate import REGISTER_FROM_LABEL, add_registers, register_labels, save_relation, sha256_file

    src = Path(args.relation).resolve()
    target = (Path(args.output) / f"{args.stem}.json").resolve()
    if target == src:
        raise InputError(f"{target} is the relation being read; a derived relation is written beside it "
                         "under a new --stem, never over it")
    if target.exists() or target.with_suffix(".npz").exists():
        raise InputError(f"{target} (or its .npz) already exists; relation versions are not overwritten. "
                         "Pick a new --stem")
    fit, X, Y, idx, a, b = _relate_pair(args, with_index=True)
    if args.registers_from_label:
        labels, key = register_labels(idx), REGISTER_FROM_LABEL
    else:
        labels, key = np.full(len(X), args.register, dtype=object), "given (--register)"
    tables = {side: {"scores": str(t.path), "sha256": sha256_file(t.path)} for side, t in (("a", a), ("b", b))}
    if args.exclude_ids:
        tables["exclude_ids_file"] = args.exclude_ids
    out = add_registers(fit, X, Y, labels, key=key, tables=tables,
                        source={"manifest": str(src), "manifest_sha256": sha256_file(src)})
    npz, manifest = save_relation(out, args.output, stem=args.stem)
    added = [r for r, v in out.manifest["per_register"].items() if not v["fit"] and r not in fit.registers]
    print(f"psytwill space relate registers [{fit.name}, k={fit.k}]: added {len(added)} coupling-only "
          f"register(s) through the frozen map (map and k unchanged)")
    for r in added:
        v = out.manifest["per_register"][r]
        print(f"  {r}: n={v['n']} (dropped {v['n_dropped_nan']} with a NaN side), r first {v['r'][0]:.3f}, "
              f"k-th {v['r'][-1]:.3f}{'' if v['full_rank'] else ' (n <= 2k: per-direction coupling only)'}")
    print(f"  {manifest}\n  {npz}")


def _run_relate_check(args: argparse.Namespace) -> None:
    import pandas as pd

    from psytwill.relate import check_relation

    fit, X, Y = _relate_pair(args)
    res = check_relation(fit, X, Y, n_perm=args.n_perm, block_size=args.block_size, alpha=args.alpha,
                         random_state=args.seed)
    rm = fit.manifest["r_min"]
    q = f"q{100 * (1 - args.alpha):g}"
    print(f"psytwill space relate check [{fit.name}, k={fit.k}] on {res.n} paired rows: "
          f"{res.count} of {fit.k} components at r >= {rm:.3f}{f' and > null {q}' if args.n_perm else ''}, "
          f"prefix {res.prefix} "
          f"(fit: k = {fit.k}); first r {res.r[0]:.3f}, k-th {res.r[-1]:.3f}, null {q} max {res.null_q.max():.3f}")
    if args.output:
        cv = fit.manifest["r_cv"][: fit.k]
        pd.DataFrame({"component": range(1, fit.k + 1), "r": res.r, "null_q": res.null_q,
                      "alpha": args.alpha, "r_fit_cv": cv}).to_csv(args.output, index=False)
        print(f"  {args.output}")


def _run_relate_project(args: argparse.Namespace) -> None:
    import numpy as np

    from psytwill.relate import load_relation, read_scores, require_side

    fit = load_relation(args.relation)
    t = read_scores(args.scores)
    require_side(fit, t, args.side)
    X = t.frame[t.columns].to_numpy(float)
    ok = np.isfinite(X).all(axis=1)
    P = fit.project(X[ok], args.side)
    import pandas as pd

    df = pd.DataFrame(P, columns=[f"{fit.name}_{j:03d}" for j in range(fit.k)])
    for j, kname in enumerate(t.key):
        df.insert(j, kname, t.frame.loc[ok, kname].to_numpy())
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False) if out.suffix == ".parquet" else df.to_csv(out, index=False)
    from psytwill.relate import sha256_file

    meta = {"relation": str(args.relation), "relation_sha256": sha256_file(args.relation), "name": fit.name,
            "side": args.side, "block": t.block, "k": fit.k, "r": fit.manifest["r_insample"],
            "scores": str(t.path), "view": t.view, "key": ",".join(t.key), "rows": int(len(df)),
            "n_dropped_nan": int((~ok).sum())}
    (out.parent / (out.name.removesuffix(out.suffix) + ".meta.json")).write_text(json.dumps(meta, indent=2))
    print(f"psytwill space relate project [{fit.name} side {args.side} ({t.block}), k={fit.k}] -> {out}  ({len(df)} rows)")


def _run_space_labels(args: argparse.Namespace) -> None:
    import json

    from psytwill.labels import write_labels

    if args.release:
        from psytwill.release import load_release

        rel = load_release(args.release)
        paths = [e["manifest"] for e in rel.meta["blocks"].values()]
    else:
        paths = list(args.space)
    manifests = [json.loads(Path(p).read_text()) for p in paths]
    csv_path, json_path = write_labels(manifests, args.output)
    print(f"psytwill space labels [{len(manifests)} block(s)] -> {csv_path}\n  {json_path}")


def _run_exclusions_declare(args: argparse.Namespace) -> None:
    from psytwill.exclusions import declare, row_reasons

    reasons, default, id_reasons = {}, args.default_reason, {}
    if args.spec:
        spec = json.loads(Path(args.spec).read_text())
        if not isinstance(spec, dict) or not isinstance(spec.get("reasons"), dict):
            raise InputError(f"{args.spec}: write it as {{\"reasons\": {{<reason>: {{kind, rule, rules_version}}}}, "
                             "\"default_reason\"?: <reason>, \"id_reasons\"?: {<id>: <reason>}}}")
        reasons = spec["reasons"]
        default = default or spec.get("default_reason")
        id_reasons = dict(spec.get("id_reasons") or {})
    if args.reason:
        if args.reason in reasons:
            raise InputError(f"--reason {args.reason} is also in --spec")
        reasons[args.reason] = {"kind": args.kind, "rule": args.rule, "rules_version": args.rules_version}
    elif any(v is not None for v in (args.kind, args.rule, args.rules_version)):
        raise InputError("--kind / --rule / --rules-version describe a --reason; give it")
    for spec in args.id_reason or []:
        i, sep, r = spec.partition("=")
        if not sep:
            raise InputError(f"--id-reason {spec!r}: write it as ID=REASON")
        id_reasons[i] = r
    if not reasons:
        raise InputError("declare at least one reason (--reason ... or --spec)")
    decl = declare(args.list, reasons, default_reason=default, id_reasons=id_reasons, replace=args.replace)
    _print_declaration(args.list, decl, row_reasons(args.list))


def _print_declaration(path, decl, counts) -> None:
    from psytwill.exclusions import is_id_list

    unit = "id(s)" if is_id_list(path) else "row(s)"
    print(f"psytwill space exclusions {path}")
    for r, d in decl["reasons"].items():
        print(f"  {r}: {d['kind']} ({counts.get(r, 0)} {unit}); rule v{d['rules_version']}: {d['rule']}")
    if decl.get("default_reason"):
        print(f"  default reason: {decl['default_reason']}"
              + (f"; {len(decl.get('id_reasons') or {})} id(s) with their own" if decl.get("id_reasons") else ""))


def _run_exclusions_show(args: argparse.Namespace) -> None:
    from psytwill.exclusions import problems, read_declaration, row_reasons

    decl = read_declaration(args.list)
    if decl is not None:
        _print_declaration(args.list, decl, row_reasons(args.list))
    bad = problems(args.list)
    if bad:
        raise SpaceError(f"{args.list} is not fully declared: " + "; ".join(bad))


def _check_rows(kind: str, name: str, acc, n_rows) -> tuple[list[str], bool]:
    """Printable row-arithmetic lines for one artefact, and whether it failed to close."""
    from psytwill.exclusions import by_kind, check_accounting

    if not acc:
        return [f"    WARN {kind} {name}: no row accounting recorded (written before psytwill 0.85.0)"], False
    bad = check_accounting(acc, n_rows=n_rows)
    kinds = ", ".join(f"{k} {n}" for k, n in sorted(by_kind(acc).items())) or "none"
    counted = ", ".join(f"{k} {v}" for k, v in acc["counted"].items() if v) or "none"
    line = (f"    {kind} {name}: {acc['source']} source - listed ({kinds}) - counted ({counted}) = {acc['kept']} kept"
            + (f"; flagged {', '.join(f'{k} {v}' for k, v in acc['kept_flagged'].items() if v)}"
               if any(acc.get('kept_flagged', {}).values()) else ""))
    return [line] + [f"    FAIL {kind} {name}: {b}" for b in bad], bool(bad)


def _run_release_write(args: argparse.Namespace) -> None:
    from psytwill.release import build_release, parse_absent, write_release

    attached, attached_root = [], None
    if args.attached:
        spec = json.loads(Path(args.attached).read_text())
        if not isinstance(spec, dict) or not isinstance(spec.get("attached"), list):
            raise InputError(f"{args.attached}: write it as {{\"root\": <store>, \"attached\": [<entry>, ...]}}")
        attached, attached_root = spec["attached"], spec.get("root")
    def pairs(specs, flag):
        out = {}
        for spec in specs or []:
            k, sep, v = spec.partition("=")
            if not sep or not k or not v:
                raise InputError(f"{flag} {spec!r}: write it as NAME=VALUE")
            out[k] = v
        return out

    rel = build_release(name=args.name, version=args.version, blocks=args.blocks, relations=args.relations or [],
                        absent=[parse_absent(a) for a in (args.absent or [])], note=args.note,
                        model_prefix=args.model_prefix, data_root=args.data_root,
                        attached=attached, attached_root=attached_root,
                        registry_usage=args.registry_usage, views=pairs(args.views, "--views"),
                        membership=args.membership or [], pass_manifest=args.pass_manifest,
                        supersedes=args.supersedes or [], tiers=pairs(args.tier, "--tier"))
    path = write_release(rel, args.output)
    if rel.get("card"):
        print(f"  card {path.parent / rel['card']['file']}\n  e3 {path.parent / rel['e3']['file']}")
    if rel.get("labels"):
        print(f"  labels {path.parent / rel['labels']['table']}\n  columns {path.parent / rel['labels']['columns']}")
    b = ", ".join(f"{n} k={e['k']}" for n, e in rel["blocks"].items())
    r = ", ".join(f"{n} ({e['a']}<->{e['b']}) k={e['k']}" for n, e in rel["relations"].items()) or "none"
    a = ", ".join((f"{x['name']}@" if x.get("name") else "") + "<->".join(x["pair"]) for x in rel["absent"]) or "none"
    t = ", ".join(f"{x['name']} ({x['basis']}, {len(x['columns'])} col, {x['n_cells']} cells)"
                  for x in rel["attached"]) or "none"
    print(f"psytwill space release {rel['name']} {rel['version']}: blocks {b}; relations {r}; absent {a}; "
          f"attached {t}\n  {path}")
    _print_registry_warnings(rel["registry"]["warnings"])
    _print_parity(rel.get("parity"), "fit side at write")


def _print_parity(record: dict | None, what: str, warnings: list | None = None) -> None:
    """Print parity warnings (rule 8.1: every one is printed; none refuses)."""
    from psytwill.parity import describe

    if record is None and warnings is None:
        print(f"  parity ({what}): none recorded (release schema < 1.7, or written without it)")
        return
    ws = list(warnings if warnings is not None else record["warnings"])
    n = f"{record['n_fit_cells']} fit cells; " if record and "n_fit_cells" in record else ""
    kinds = ", ".join(f"{sum(w['kind'] == k for w in ws)} {k}" for k in ("undeclared", "differs"))
    print(f"  parity ({what}): {n}{len(ws)} warning(s) ({kinds})")
    for w in ws:
        print(f"    WARN {describe(w)}")


def _print_registry_warnings(warnings: list[str] | None) -> None:
    if warnings is None:
        print("  registry: none recorded (release schema < 1.6)")
        return
    print(f"  registry: {len(warnings)} warning(s)")
    for w in warnings:
        print(f"    WARN {w}")


def _release_families(release, roots: list[str]) -> list[Path]:
    """The ``release project`` family sidecars under ``roots`` that were written
    from this release file (matched by its sha256; by name + version for a
    family that predates the sha). A root is a sidecar, or a directory searched
    two levels deep (``<store>/<set>/<family>.meta.json``)."""
    from psytwill.relate import sha256_file

    sha = sha256_file(release.path)
    found = []
    for r in roots:
        r = Path(r)
        cands = [r] if r.is_file() else sorted({*r.glob("*.meta.json"), *r.glob("*/*.meta.json")})
        for c in cands:
            try:
                meta = json.loads(c.read_text())
            except (OSError, ValueError):
                continue
            inp = meta.get("input") if isinstance(meta, dict) else None
            if not isinstance(inp, dict) or inp.get("type") != "psytwill-space release projection":
                continue
            if inp.get("release_sha256") == sha or (inp.get("release_sha256") is None and
                                                    inp.get("release_name") == release.meta["name"] and
                                                    inp.get("release_version") == release.meta["version"]):
                found.append(c)
    return found


def _run_release_verify(args: argparse.Namespace) -> None:
    from psytwill.release import load_release

    rel = load_release(args.release)
    m = rel.meta
    print(f"psytwill space release {rel.label}: {len(m['blocks'])} blocks, {len(m['relations'])} relations, "
          f"{len(m['absent'])} absences"
          + (f", {len(m['exclusions'])} exclusion lists" if m.get("exclusions") else "")
          + (f", {len(m['attached'])} attached" if m.get("attached") else "")
          + "; every pinned file matches")
    from psytwill.registry import release_warnings

    _print_registry_warnings(release_warnings(m))
    lines, failed = [], False
    for kind in ("blocks", "relations"):
        for nm, entry in m[kind].items():
            man = json.loads(Path(entry["manifest"]).read_text())
            got, bad = _check_rows(kind[:-1], nm, man.get("row_accounting"), man.get("n_rows"))
            lines += got
            failed |= bad
    for fam in _release_families(rel, args.families or []):
        fm = json.loads(fam.read_text())
        for table, g in (fm.get("input") or {}).get("grains", {}).items():
            got, bad = _check_rows("projection", f"{fam.parent.name}/{fam.name.removesuffix('.meta.json')}:{table}",
                                   g.get("row_accounting"), None)
            lines += got
            failed |= bad
    print("  row arithmetic (rule 3d.3):")
    for ln in lines:
        print(ln)
    if failed:
        raise SpaceError("row arithmetic does not close for an artefact above (FAIL lines): a writer "
                         "left rows out without counting them")
    if args.no_parity:
        return
    from psytwill import parity as par

    recorded = m.get("parity")
    now = par.side_summary(par.fit_tables(m))
    fit_w = (par.within_warnings(now, "within_fit") + par.box_warnings(now, "fit")
             + par.unread_warnings(now, "fit"))
    if recorded:
        fit_w += par.since_write(recorded["fit"], now["keys"])
    else:
        print("  parity: none recorded at write (release schema < 1.7); the fit side is read now")
    _print_parity({"n_fit_cells": now["n_cells"]}, "fit side now", fit_w)
    print(f"  parity box: {sum(now['box_checked'].values())} fit (cell, member) reads had a framing box to check")
    families = _release_families(rel, args.families or [])
    if args.families:
        print(f"  parity: {len(families)} family(ies) under {', '.join(args.families)} written from this release")
    allw = list(fit_w)
    for fam in families:
        fm = json.loads(fam.read_text())
        label = f"{fam.parent.name}/{fam.name.removesuffix('.meta.json')}"
        ws, n, nbox = par.projection_warnings(now["keys"], par.family_tables(fm, m), label=label)
        for w in ws:
            w["family"] = str(fam)
        _print_parity(None, f"projection {label}, {n} cells, {nbox} box checks", ws)
        allw += ws
    if args.parity_table:
        import pandas as pd

        rows = par.warnings_table(allw)
        for r, w in zip(rows, allw):
            r["family"] = w.get("family", "")
        out = Path(args.parity_table)
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=["kind", "scope", "block", "member", "field", "side", "family", "fit",
                                    "projection", "now", "n_cells", "where", "detail"]).to_csv(out, index=False)
        print(f"  parity table: {out} ({len(rows)} warning(s))")


def _run_release_project(args: argparse.Namespace) -> None:
    import time

    import pandas as pd

    from psytwill.release import load_release
    from psytwill.release_project import parse_grain, project_grain, registry_id_map, uncovered, write_family
    from psytwill.store import distinct_values

    t0 = time.time()
    rel = load_release(args.release)
    key_maps = {}
    for spec in args.key_map or []:
        table, sep, path = spec.partition("=")
        if not sep:
            raise SpaceError(f"--key-map {spec!r}: write it as TABLE=FILE")
        key_maps[table] = path
    skip = {}
    for spec in args.skip_member or []:
        table, sep, members = spec.partition("=")
        if not sep or not members:
            raise SpaceError(f"--skip-member {spec!r}: write it as TABLE=MEMBER[,MEMBER]")
        skip.setdefault(table, []).extend(m for m in members.split(",") if m)
    causal = list(args.causal or [])
    grains = [parse_grain(g, key_maps, skip, causal) for g in args.grain]
    stray = (set(key_maps) | set(skip) | set(causal)) - {g[0] for g in args.grain}
    if stray:
        raise SpaceError(f"--key-map / --skip-member / --causal for table(s) {sorted(stray)} that no --grain writes")
    reg = Path(args.registry)
    # ids as written: no number parsing (leading zeros) and no NA words ("NA", "null")
    registry = pd.read_csv(reg, sep="\t" if reg.suffix in (".tsv", ".tab") else ",", dtype=str,
                           keep_default_na=False, na_values=[""])
    results = []
    for g in grains:
        if g.block not in rel.meta["blocks"]:
            raise SpaceError(f"block {g.block!r} is not in {rel.label} (blocks: {sorted(rel.meta['blocks'])})")
        entry = rel.meta["blocks"][g.block]
        window = json.loads(Path(entry["manifest"]).read_text()).get("window") if "time" in g.key else None
        # map ids first (streamed), then read only the set's rows
        src = sorted(set().union(*(distinct_values(f, "stimulus_id") for f in g.features)))
        id_map = registry_id_map(registry, src, join=args.registry_join, pattern=args.id_pattern,
                                 partial=args.partial_coverage)
        ns = argparse.Namespace(features=g.features, key=",".join(g.key), window=window,
                                exclude_ids=None, exclude_rows=None, include_ids=set(id_map))
        # a read of the set's slice: a table with none of its rows adds nothing, and a
        # member all NaN on it (a gate that never opens) stays as NaN rows
        fit = rel.block(g.block)
        present = [m for m in entry["members"] if m not in g.skip_members]
        spaces, _, _, _ = _space_load(ns, members=present, partial_features={
            m: list(fit.map.whiteners[m].features) for m in present})
        empty = [m for m in present if spaces[m].n == 0]
        if empty:
            raise SpaceError(f"member(s) {empty} of block {g.block} have no rows on the set in "
                             f"{', '.join(map(str, g.features))}; declare them absent with --skip-member")
        res = project_grain(rel, g, spaces, id_map)
        res.uncovered = uncovered(registry, id_map)
        results.append(res)
        del spaces
    from psytwill import parity as par

    recorded = rel.meta.get("parity")
    fit_keys = recorded["fit"] if recorded else par.side_summary(par.fit_tables(rel.meta))["keys"]
    pw, pn, pbox = par.projection_warnings(fit_keys, [(r.grain.block, t, [m for m in rel.meta["blocks"][r.grain.block]
                                                                   ["members"] if m not in r.grain.skip_members])
                                                for r in results for t in r.grain.features])
    side = write_family(rel, results, args.output, set_name=args.set, registry=reg, id_join=args.registry_join,
                        id_pattern=args.id_pattern, runtime_sec=round(time.time() - t0, 1),
                        parity={"fields": list(par.PARITY_FIELDS), "n_cells": pn, "box_checked": pbox,
                                "fit_keys": "release" if recorded else "read at projection (release schema < 1.7)",
                                "warnings": pw})
    meta = json.loads(side.read_text())
    print(f"psytwill space release project [{rel.label} -> {args.set}]")
    for table, out in meta["output"].items():
        ms = [f"{m} k={e['count']} ({e['tables'][table]['n_below_k']} below k, "
              f"{e['tables'][table]['n_unplaced']} unplaced)" for m, e in meta["models"].items()
              if table in e["tables"] and e.get("kind") != "placement"]
        print(f"  {table}: {out['rows']} rows; {', '.join(ms)}\n    {out['path']}")
    for m, e in meta["models"].items():
        for table, te in e["tables"].items():
            if "leak_guard" in te:
                print(f"  leak guard {m} [{table}]: {te['leak_guard']['rule']}")
    for table, gr in meta["input"]["grains"].items():
        pl = gr["placement"]
        print(f"  {table}: {gr['alignment']}; rows by k' (block k {pl['k']}): "
              + ", ".join(f"{p['gate_class']}{'' if p['gate_class'] == 'complete' else ' -' + '-'.join(p['absent'])}"
                          f" {p['n_rows']} at {p['k_prime_stable']}" for p in pl["patterns"][:6])
              + (f" (+{len(pl['patterns']) - 6} patterns)" if len(pl["patterns"]) > 6 else "")
              + (f"; {pl['n_rows_unaligned']} unaligned" if pl["n_rows_unaligned"] else ""))
    for table, gr in meta["input"]["grains"].items():
        if gr["members_absent"]:
            print(f"  {table}: members absent by declaration: {', '.join(gr['members_absent'])}")
        if gr["registry_uncovered"]:
            print(f"  {table}: {len(gr['registry_uncovered'])} registry stimuli have no row "
                  f"(--partial-coverage): {', '.join(gr['registry_uncovered'][:5])}"
                  + (" ..." if len(gr["registry_uncovered"]) > 5 else ""))
    if meta["input"]["archived_previous"]:
        print(f"  previous release's family moved to {meta['input']['archived_previous']}")
    _print_parity(None, f"projection, {pn} cells, {pbox} box checks", pw)
    print(f"  {side}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="psytwill",
        description=(
            "Chunk-by-chunk relational matrices (RDMs, coherence curves) "
            "from word2psy / viz2psy scores CSVs."
        ),
        epilog="Metrics: cosine, correlation, spearman, euclidean.",
    )
    parser.add_argument(
        "--version", action="version", version=f"psytwill {__version__}"
    )
    sub = parser.add_subparsers(dest="command")

    m = sub.add_parser(
        "matrices",
        help="Build the matrix stack (1 CSV = self mode, 2 = cross mode)",
    )
    m.add_argument("inputs", nargs="+", help="1 or 2 scores CSV/TSV files")
    m.add_argument("-o", "--output", required=True, help="Output directory")
    m.add_argument(
        "--spaces",
        help="Comma-separated subset, optional per-space metric "
        "(e.g. 'minilm:euclidean,emotion')",
    )
    m.add_argument("--metric", help="Global metric override")
    m.add_argument(
        "--distance",
        action="store_true",
        help="Write similarity metrics in distance form (1 - sim)",
    )
    m.add_argument(
        "--diagonal",
        action="store_true",
        help="Cross mode: also write the aligned-pairs diagonal series",
    )
    m.set_defaults(func=_run_matrices)

    s = sub.add_parser("spaces", help="List detectable spaces in a CSV")
    s.add_argument("input", help="A scores CSV/TSV file")
    s.set_defaults(func=_run_spaces)

    f = sub.add_parser(
        "features",
        help="Aggregate N extractor CSVs into one long-form feature table",
    )
    f.add_argument("inputs", nargs="+",
                   help="Extractor scores CSV/TSV files (or, with --refresh-nulls, features tables)")
    f.add_argument(
        "-o",
        "--output",
        help="Output table (.parquet preferred, or .csv); "
        "<stem>.meta.json is written alongside",
    )
    f.add_argument(
        "--segments-dir",
        help="the corpus's staging directory of `<unit>_segments.csv` tables (packed short-file corpora): "
             "recorded in the table's sidecar with each file's sha256, so fits and projections mask rows "
             "whose window reads two items")
    f.add_argument(
        "--refresh-segments", metavar="DIR",
        help="record DIR's segments tables into the given features tables' sidecars; JSON only")
    f.add_argument(
        "--refresh-labels",
        action="store_true",
        help="patch the given features tables' sidecars with their inputs' (refreshed) Contract B 1.2 "
        "`labels` (`model_labels`); JSON only, no re-aggregation. Combines with --refresh-nulls",
    )
    f.add_argument(
        "--refresh-nulls",
        action="store_true",
        help="Instead of aggregating: re-read each input's (refreshed) extractor sidecar into "
        "the given features tables' sidecars (Contract B 1.1 `nulls`); JSON only, no re-aggregation",
    )
    f.add_argument(
        "--modality-map",
        help="Extractor->modality overrides, e.g. 'myext=audio,other=text' "
        "(defaults: viz2psy=visual, aud2psy=audio, word2psy=text)",
    )
    f.set_defaults(func=_run_features)

    def add_loading_args(p: argparse.ArgumentParser, default_name: str) -> None:
        """Args shared by the two geometry verbs, so a row means the same thing."""
        p.add_argument(
            "inputs",
            nargs="+",
            help="Long-form feature tables, optionally 'path.parquet:prefix'",
        )
        p.add_argument("-o", "--output", required=True, help="Output directory")
        p.add_argument("--name", default=default_name, help="Output file stem")
        p.add_argument(
            "--key",
            default="stimulus_id",
            help="Row grain, comma-separated (e.g. 'stimulus_id,time')",
        )
        p.add_argument("--models", help="Comma-separated model subset")
        p.add_argument(
            "--pool",
            choices=("mean", "none"),
            default="mean",
            help="Pool replicate rows sharing a key, or refuse them",
        )
        p.add_argument(
            "--window",
            type=float,
            help="Bin 'time' into windows of this many seconds before pooling; "
            "required on a temporal grid (it is the timescale axis, and it "
            "reconciles bin-start vs bin-center time stamps across groups)",
        )
        p.add_argument(
            "--stride",
            type=int,
            default=1,
            help="Keep every Nth aligned row within each clip (label prefix "
            "before --group-sep) before comparing — for running measures at "
            "a grain whose full n cannot afford them",
        )
        p.add_argument(
            "--block-size",
            type=int,
            help="Permute contiguous blocks of this size; required on a temporal grid",
        )
        p.add_argument(
            "--group-by",
            action="store_true",
            help="Group CV folds by the label prefix before --group-sep "
            "(one fold per clip on a movie grid)",
        )
        p.add_argument("--group-sep", default="|", help="Separator for --group-by")
        p.add_argument("--n-splits", type=int, default=5, help="CV folds")
        p.add_argument("--seed", type=int, default=0)

    c = sub.add_parser(
        "compare",
        help="How the spaces in N feature tables relate (Contract B geometry)",
    )
    add_loading_args(c, "space_geometry")
    c.add_argument("--measures", help="Comma-separated measure subset")
    c.add_argument("--k", type=int, default=DEFAULT_K, help="Neighbours for overlap")
    c.add_argument(
        "--permutations",
        type=int,
        default=1000,
        help="Neighbour-overlap null draws (0 skips the null)",
    )
    c.set_defaults(func=_run_compare)

    d = sub.add_parser(
        "decompose",
        help="Shared-dimension counts via cross-validated CCA (constraint-4 "
        "decomposition): one source space against every other",
    )
    add_loading_args(d, "space_decomposition")
    d.add_argument(
        "--source",
        required=True,
        help="Space every other space is decomposed against (e.g. 'frames:ebind')",
    )
    d.add_argument(
        "--rank-cap",
        type=int,
        default=DEFAULT_RANK_CAP,
        help="Max PCA rank per space before whitening",
    )
    d.add_argument(
        "--permutations",
        type=int,
        default=250,
        help="Null draws for each component's permutation p (0 skips; the "
        "shared count is then undefined). Values below ceil(1/alpha) - 1, "
        "with alpha = --prefix-alpha, are refused",
    )
    d.add_argument(
        "--prefix-alpha",
        type=float,
        default=0.01,
        help="Permutation p a component must reach to count as shared "
        "(p <= alpha); it also sets the permutation floor on --permutations",
    )
    d.set_defaults(func=_run_decompose)

    pj = sub.add_parser(
        "project",
        help="Pool a gridded group table onto an interval index (the "
        "time-aware cross mode's irregular half)",
    )
    pj.add_argument("gridded", help="Gridded long-form group table (has 'time')")
    pj.add_argument(
        "--intervals",
        required=True,
        help="Interval-keyed group table supplying (stimulus_id, chunk_idx, "
        "onset, offset); its feature content is ignored",
    )
    pj.add_argument(
        "--window",
        type=float,
        required=True,
        help="Grid width in seconds; stamps are binned before containment, "
        "reconciling bin-start vs bin-center conventions",
    )
    pj.add_argument("--models", help="Comma-separated model subset")
    pj.add_argument(
        "--bins",
        choices=["all", "odd", "even"],
        default="all",
        help="All bins (the measurement) or one parity of the within-interval "
        "bin ranks (a split-half stability ceiling's two halves)",
    )
    pj.add_argument("-o", "--output", required=True, help="Output parquet path")
    pj.set_defaults(func=_run_project)

    b = sub.add_parser(
        "battery",
        help="The clamped feature battery (psytwill-space v0.1 input "
        "declaration): list it, or check sidecars against its pins",
    )
    b.add_argument("--json", action="store_true", help="machine-readable list")
    b.add_argument(
        "--check",
        nargs="+",
        metavar="META_JSON",
        help="§4.1 extractor sidecars and/or psytwill group sidecars to "
        "check for unknown models, checkpoint/extractor/prefix drift "
        "(exit 1 on any violation)",
    )
    b.add_argument(
        "--require-all",
        action="store_true",
        help="with --check: also fail if a pinned model appears in no sidecar",
    )
    b.set_defaults(func=_run_battery)

    tl = sub.add_parser(
        "timelines",
        help="Embed stimulus sets in experimental time: events.tsv -> registry "
        "ids -> ordered presentations with lags (contracts §4.3 item 5)",
    )
    tl.add_argument(
        "events",
        nargs="+",
        help="BIDS events.tsv files for one subject (give every session so "
        "lag_trials spans them); entities are read from the file names",
    )
    tl.add_argument(
        "--registry",
        help="stimuli/stimulus_registry/ directory (shared1000.tsv, twp1000.tsv, "
        "movies.tsv). Optional: events that carry their own stimulus_id (or "
        "BIDS stim_file) column resolve without one",
    )
    tl.add_argument(
        "--features",
        help="A `psytwill features` table (.parquet/.csv); its item-level rows "
        "are attached wide, voice-specific rows by (stimulus_id, voice)",
    )
    tl.add_argument("--models", help="Comma-separated model subset to attach")
    tl.add_argument(
        "--context-model",
        help="Model whose embedding gives ctx_<model>_k<k>_cosdist: cosine "
        "distance to the mean of the preceding k items in the run",
    )
    tl.add_argument("--context-k", type=int, default=5, help="Context width in items (default 5)")
    tl.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output table (.parquet preferred, .csv/.tsv); <stem>.meta.json alongside",
    )
    tl.set_defaults(func=_run_timelines)

    cp = sub.add_parser(
        "compose",
        help="Compose sparse runs onto a dense movie-style grid: events.tsv + "
        "item feature stores -> movie-schema tables a movie consumer loads "
        "with no special case (the dense half of contracts §4.3 item 5)",
    )
    cp.add_argument(
        "events",
        nargs="+",
        help="events.tsv files, one composed run each; BIDS names give "
        "entities, any other name composes under its stem",
    )
    cp.add_argument(
        "--stores",
        nargs="+",
        required=True,
        metavar="TABLE",
        help="`psytwill features` parquet tables holding the presented items; "
        "each model's temporal grain (untimed/gridded/chunk) picks its "
        "composition rule and target stream",
    )
    cp.add_argument(
        "--registry",
        help="stimulus_registry/ directory for events -> id resolution; "
        "optional when events carry stimulus_id or stim_file",
    )
    cp.add_argument("-o", "--output", required=True,
                    help="composed-run root; tables land in <output>/features/, "
                    "media (with --media) in <output>/movies/<slug>/")
    cp.add_argument("--window", type=float, default=0.5,
                    help="grid width in seconds (default 0.5, the movie grid)")
    cp.add_argument("--onset-column", default="onset",
                    help="events column presentations are timed by (default "
                    "onset; e.g. onset_actual where recorded)")
    cp.add_argument("--lead-out", type=float, default=0.0,
                    help="seconds the run continues past the last event "
                    "(default 0; task programs often hold the screen)")
    cp.add_argument("--models", help="comma-separated model subset to compose")
    cp.add_argument("--modality-map",
                    help="model=visual|audio|text overrides for stores whose "
                    "rows carry no usable modality, e.g. 'clip=visual'")
    cp.add_argument("--sparse", action="store_true",
                    help="emit rows only where a stimulus is on; default is "
                    "the full grid with explicit NaN rows in empty bins")
    cp.add_argument("--min-coverage", type=float, default=0.5,
                    help="fraction of a bin a presentation must cover for its "
                    "item to land there (default 0.5; a shorter presentation "
                    "keeps its best-covered bin)")
    cp.add_argument("--comparability", metavar="TSV",
                    help="per-model render-falsifier verdicts (columns model, "
                    "comparable[, note]; labels item, item+offset, window, "
                    "none) written into each sidecar's models.<m>.comparable; "
                    "an optional stream column labels a model per stream, "
                    "an empty comparable cell is an explicit null")
    cp.add_argument("--family", metavar="NAME",
                    help="write movies_<NAME>_{frames,audio_frames,"
                    "transcript_chunks} instead of the battery stems, so a "
                    "projection family (e.g. psytwill_space) composes beside "
                    "the battery tables in the same run root")
    cp.add_argument("--dry-run", action="store_true",
                    help="report the plan (runs, streams, models, row "
                    "estimates) without reading values or writing")
    cp.add_argument("--force", action="store_true",
                    help="recompose even when outputs match this input "
                    "signature")
    cp.add_argument("--json", action="store_true",
                    help="print the machine-readable summary instead of prose")
    cp.add_argument("--media", action="store_true",
                    help="also render viewer media per run (frames/, "
                    "audio.m4a, transcript CSVs); needs Pillow, soundfile, "
                    "ffmpeg")
    cp.add_argument("--media-map",
                    help="TSV mapping stimulus_id[, voice] -> media file "
                    "(paths relative to the TSV)")
    cp.add_argument("--stimuli-root",
                    help="root the registry's media columns resolve under "
                    "(<root>/<set>/<file>)")
    cp.add_argument("--screen", default="2048x1280",
                    help="display geometry in pixels WxH (default 2048x1280)")
    cp.add_argument("--image-frac", type=float, default=0.6,
                    help="image height as a fraction of screen height "
                    "(default 0.6)")
    cp.add_argument("--bg-gray", type=int, default=191,
                    help="background gray 0-255 (default 191, PsychoPy "
                    "[.5,.5,.5])")
    cp.add_argument("--media-scale", type=float, default=0.5,
                    help="render scale vs the true screen (default 0.5)")
    cp.set_defaults(func=_run_compose)

    vz = sub.add_parser(
        "viz",
        help="Static feature viewers: self-contained HTML over the features "
        "tables plus the stimuli themselves (works over file://)",
    )
    vzsub = vz.add_subparsers(dest="viz_verb", required=True)
    vm = vzsub.add_parser(
        "movies",
        help="timeline viewer for the movies set: every modality's scalar "
        "features on one time axis, with frames, audio and transcript",
    )
    vm.add_argument(
        "--features-dir",
        required=True,
        help="directory holding the `psytwill features` movie tables "
        "(movies_*_features.parquet)",
    )
    vm.add_argument(
        "--films-dir",
        required=True,
        help="stimuli_features movies/ directory (per-film folders with "
        "frames/, audio, transcript CSVs)",
    )
    vm.add_argument(
        "--registry",
        help="stimuli/stimulus_registry/ directory or movies.tsv, for film "
        "titles and durations",
    )
    vm.add_argument("--slugs", help="comma-separated film subset (default all)")
    vm.add_argument(
        "--projections",
        help="per-modality embedding model for the 2D MDS trajectories, "
        "e.g. 'visual=clip,audio=clap,text=fasttext' (the default); "
        "'none' disables them",
    )
    vm.add_argument(
        "--no-families",
        action="store_true",
        help="skip the projection-family tables (movies_<family>_<stream>, "
        "e.g. psytwill_space), whose models otherwise each get a trajectory",
    )
    vm.add_argument(
        "--jobs",
        type=_at_least_one,
        default=1,
        metavar="N",
        help="worker processes for the per-film projections (default 1, serial)",
    )
    vm.add_argument(
        "-o",
        "--output",
        help="bundle directory (default <films-dir>/viz/timeline/)",
    )
    vm.set_defaults(func=_run_viz_movies)

    sp = sub.add_parser(
        "space",
        help="Private-block fits, relations and releases (psytwill-space): fit | project | check | relate | release",
    )
    spsub = sp.add_subparsers(dest="space_verb", required=True)

    def _space_common(q: argparse.ArgumentParser, features_required: bool = True, groups: bool = True) -> None:
        q.add_argument("--features", nargs="+", required=features_required, help="`psytwill features` table(s)")
        q.add_argument("--key", default="stimulus_id", help="row grain, comma-separated (default stimulus_id)")
        q.add_argument("--window", type=float, help="bin `time` at this width (needs time in --key)")
        q.add_argument("--exclude-ids", help="file of stimulus_ids to drop (one per line)")
        q.add_argument("--exclude-rows",
                       help="CSV or parquet with one column per --key column; matching rows are dropped "
                            "(numeric key values compare as numbers, so 3 matches 3.0). With --window, "
                            "give the binned key")
        if groups:  # folds and nulls are a fit's or a check's; a projection has neither
            q.add_argument("--groups-from-label", action="store_true",
                           help="grouped folds / block nulls keyed on the first key column (clip id)")

    def _space_criterion(q: argparse.ArgumentParser) -> None:
        q.add_argument("--r2-min", type=float, default=0.5)
        q.add_argument("--alpha", type=float, default=0.01)
        q.add_argument("--k-nn", type=int, default=20)
        q.add_argument("--n-perm", type=int, default=250)
        q.add_argument("--eval-n", type=int, default=5000, help="rows per fold for the kNN overlap (0 = all); with --block-size, drawn as whole contiguous blocks")
        q.add_argument("--block-size", type=int, help="block-permutation width for temporal grids")
        q.add_argument("--seed", type=int, default=0)

    f = spsub.add_parser("fit", help="fit one private block and freeze it")
    _space_common(f, features_required=False)
    f.add_argument("--block", help="V | A | L (battery modality) or a custom name with --members (required "
                                   "unless --like)")
    f.add_argument("--members", help="comma-separated member spaces (default: the block's battery members present)")
    f.add_argument("--k-schedule", help="comma-separated k candidates (default: 8,16,...,256 for the ridge "
                                        "criterion, plus 288,320,384,448 for variance kept; always up to "
                                        "the concatenation's rank)")
    f.add_argument("--criterion", choices=("variance_kept", "ridge"),
                   help="how k is chosen. variance_kept (the default; psytwill-space 0.3.0 rules 5.1-5.3): "
                        "every non-deferred member keeps >= --var-kept-floor of its variance in the worst "
                        "fold, pooled and per corpus (corpora read from the row ids), with rank <= 2 binders "
                        "moved to the attached tier. ridge: the 0.1-0.2.x ridge R2 + neighbour-overlap "
                        "criterion (--r2-min ... --block-size, --per-corpus). With --like: the source's, and "
                        "naming the other one walks k afresh under it")
    f.add_argument("--var-kept-floor", type=float, default=None,
                   help="variance-kept floor (default .80, rule 5.1; a diagnostic arm otherwise)")
    f.add_argument("--k-resolution", choices=("integer", "schedule"), default=None,
                   help="variance kept: 'integer' (the default; rule 5.1) brackets k on the schedule, then "
                        "reads the smallest integer inside the bracket that passes; 'schedule' stops at the "
                        "schedule step. With --like: the source's (a manifest before space schema 1.27 "
                        "walked on the schedule)")
    f.add_argument("--n-splits", type=int, default=5)
    f.add_argument("--targets",
                   help="comma-separated OUTSIDE targets: spaces scored by the block like members at "
                        "every k it walks, but never part of it and never deciding k (needs --members "
                        "or --like); the admission screen's question, `per_target` in the manifest")
    f.add_argument("--target-features", nargs="+", metavar="TABLE",
                   help="`psytwill features` table(s) read for the --targets only (never for members), "
                        "e.g. a candidate extracted outside the battery; allowed with --like. "
                        "Recorded as `target_inputs`")
    f.add_argument("--target-rows", choices=("narrow", "block"), default="narrow",
                   help="narrow (default): the fit's rows are those every member AND target hold, so "
                        "a target can narrow them. block: the members' rows alone; a target is absent "
                        "(masked, never filled) from a row its tables lack or on which it is "
                        "undefinable -- a candidate on part of a mix scored against the unchanged block")
    f.add_argument("--leave-out",
                   help="with --like: drop these members from the block and score each as an outside "
                        "target at the source's k (leave-one-member-out coverage, rule 6.4)")
    f.add_argument("--drop-members",
                   help="with --like: drop these members from the block without scoring them (the "
                        "nameable guard's block: the nameable rest, rule 6.5)")
    f.add_argument("--target-rows-per-param", type=float,
                   help="rule 6.4: an outside target's map is fitted only with this many placed training rows "
                        "per parameter (default 10); thinner folds are too_few_rows")
    f.add_argument("--cap-k-at-rank", action="store_true",
                   help="a fixed k above the block's concatenation rank is lowered to that rank and "
                        "recorded (`fixed_k_capped`), instead of refused")
    f.add_argument("--fixed-k-rule", choices=["place-all"],
                   help="place-all (rule 6.5's guard k): lower the fixed k to the smallest stable k' of the "
                        "presence patterns of the rows an outside target is scored on, so every such row is "
                        "placed; recorded as `fixed_k_place_all`. Needs --targets / --leave-out")
    f.add_argument("--defer-members",
                   help="comma-separated members that are scored but do not decide k; the manifest "
                        "records them as not subsumed when they fail (a future version's work)")
    f.add_argument("--corpora-from-label", action="store_true",
                   help="read the corpus from each row's ext-<corpus>-* stimulus_id "
                        "(non-external ids group as 'internal') for the gated-`missing` "
                        "WARNING only: nulls are handled as the producers declare them "
                        "(Contract B 1.1 `nulls`), never inferred from corpus contrast")
    f.add_argument("--per-corpus", action="store_true",
                   help="score the criterion within each corpus (read as --corpora-from-label "
                        "does), once on all its rows placed out of fold, and choose k only when "
                        "every corpus passes; the pooled folds are still reported. For a "
                        "multi-register mix, where pooled R^2 counts between-corpus differences "
                        "as explained")
    f.add_argument("--corpus-weights", choices=["natural", "equal", "tempered"],
                   help="weight rows by corpus (read as --corpora-from-label does) in the member whiteners "
                        "and the block covariance; the criterion is not weighted. Corpus c's total weight is "
                        "n_c ** p: natural p = 1 (every row once, the default), equal p = 0, tempered p = "
                        "0.3 (psytwill-space 0.3.0 rule 2.6). With --like, the source's scheme unless given")
    f.add_argument("--corpus-weight-exponent", type=float,
                   help="the tempered scheme's exponent p, strictly between 0 and 1 (default 0.3)")
    _space_criterion(f)
    f.add_argument("--member-scaling", choices=["pr", "pcs", "zscore"], default="pr",
                   help="pr: whiten each member to its participation ratio (psytwill-space); pcs: the "
                        "same ceil(PR) directions kept at their own variance (variance-weighted block); "
                        "zscore: z-score only, so members weigh by width (the structure-free baseline)")
    f.add_argument("--fixed-k", type=int,
                   help="freeze at this k instead of walking the schedule; the criterion, when scored, "
                        "is a diagnostic at k")
    f.add_argument("--no-criterion", action="store_true",
                   help="skip the criterion (needs --fixed-k or --like): fit the map on all rows only")
    f.add_argument("--like", metavar="MANIFEST",
                   help="copy inputs, rows, members, folds, corpus handling, criterion and k from this "
                        "fit's manifest; only --member-scaling / --fixed-k / --k-schedule / --no-criterion "
                        "may differ (--k-schedule walks the variant to its own k); --leave-out and "
                        "--targets add outside targets, and --per-corpus adds per-corpus scoring to a "
                        "pooled source at its fixed k")
    f.add_argument("--select", action="append", metavar="EXPR",
                   help="keep only member columns whose Contract B 1.2 labels match, e.g. "
                        "'interpretability=nameable;derivation!=probe,zero-shot'. Clauses (';'-separated, "
                        "or repeat --select) are ANDed; KEY=a,b keeps a value in the set, KEY!=a,b drops "
                        "it; keys interpretability | derivation. Column-level: each member is whitened "
                        "on its selected columns alone, and only their `nulls` act. A member with no "
                        "matching column is dropped; an unlabelled member is refused. Recorded as "
                        "`selection` in the manifest (copied by --like unless given). Bookkeeping "
                        "columns are always left out, with or without --select")
    f.add_argument("--declare", action="append", metavar="TEXT",
                   help="a declaration about the block's inputs or domain, recorded verbatim in the "
                        "manifest's `declarations` (repeatable), e.g. a mismatch between the fit side and "
                        "a projection side, or a register declared out of the block's domain. Not copied "
                        "by --like: a variant repeats the declarations that still hold")
    f.add_argument("--row-cache", metavar="DIR",
                   help="the stage-0 row cache (psytwill-space 0.3.0 rule 10.2): read each (table, model) "
                        "pivot from DIR, or write it there on a miss. Keyed on the table's content sha256, "
                        "the model, --key, --window and the loader + numpy / pandas / pyarrow versions; "
                        "exclusions, selection and alignment run fresh, so they never miss. Recorded as "
                        "`row_cache` in the manifest. Not copied by --like")
    f.add_argument("-o", "--output", required=True, help="output directory")
    f.add_argument("--stem", help="file stem (default <block>_v1)")
    f.set_defaults(func=_run_space_fit)

    sb = spsub.add_parser("subspaces", help="shared and unique subspaces of a frozen block, gated by split-half "
                                            "reproducibility (psytwill.shared_unique)")
    sb.add_argument("--like", required=True, metavar="MANIFEST",
                    help="the frozen block fit (.json); its inputs and rows are re-read as `space fit --like` does, "
                         "and the refit's rows must be the frozen fit's")
    sb.add_argument("--shared-c", type=float, default=0.5,
                    help="S = the leading block directions with eigenvalue >= 1 + c (default 0.5)")
    sb.add_argument("--unique", type=float, default=0.5,
                    help="a direction of a member is unique when >= this share of its variance is residual "
                         "on every other member (default 0.5)")
    sb.add_argument("--max-absent", type=float, default=0.5,
                    help="a member absent from >= this share of the rows gets no unique subspace (default 0.5)")
    sb.add_argument("--read-members", metavar="M,M,...",
                    help="every object reads these members only, on fit rows, half fits and projected rows: the "
                         "members a corpus always defines, when others are gated. S is then solved at their stable "
                         "depth (rule 5.4), and S:all (S from every member a row has) is written beside it "
                         "(default: every member)")
    sb.add_argument("--row-cache", metavar="DIR",
                    help="the stage-0 row cache the refit reads its inputs through (as `space fit --row-cache`)")
    sb.add_argument("--half-seed", type=int, default=0,
                    help="halves = sha256 parity of '<seed>:<stimulus id>' (default 0)")
    sb.add_argument("--n-random", type=int, default=20,
                    help="random-span pairs per object for the gate's reference (default 20)")
    sb.add_argument("--gate-msc", type=float, default=0.5, help="gate: halves' msc >= this (default 0.5)")
    sb.add_argument("--gate-margin", type=float, default=0.25,
                    help="gate: and >= the random pairs' mean msc + this (default 0.25)")
    sb.add_argument("--no-gate", action="store_true", help="the frozen fit's objects only, no half fits")
    sb.add_argument("--draws", type=int, default=20,
                    help="random spans per kind for the brain read, saved with the objects: S@dNNN / U@dNNN at "
                         "d = min(dim S, dim U), ref@dNNN, and S@<member>.dNNN at each unique subspace's dim "
                         "(default 20; 0 = none)")
    sb.add_argument("--draw-seed", type=int, default=0, help="seed of the draws (default 0)")
    sb.add_argument("-o", "--output", required=True, help="output directory")
    sb.add_argument("--stem", help="file stem (default <block>_subspaces)")
    sb.set_defaults(func=_run_space_subspaces)

    pr = spsub.add_parser("project", help="apply a frozen block to a features table")
    _space_common(pr, groups=False)
    pr.add_argument("--space", required=True, help="the fit's .json manifest")
    pr.add_argument("--view", choices=["covariance", "whitened"], default="covariance",
                    help="covariance: scores as stored, each component at its own variance (default); "
                         "whitened: every component at unit variance on the fit rows")
    pr.add_argument("--chunk-size", type=int,
                    help="project this many stimulus_ids at a time and concatenate (same rows and "
                         "scores, bounded memory; a whole-table load of ~500 M long-form rows "
                         "passes 96 G)")
    pr.add_argument("--k", type=int,
                    help="project through the first K block components (1..the fit's k; default the fit's k). "
                         "A row with a masked member is placed when its present members span K directions, "
                         "so a smaller K places rows the fit's k cannot")
    pr.add_argument("--causal", action="store_true",
                    help="read every centred windowed column as trailing: shift it later by half its window "
                         "(Contract B 1.4 labels in the fit manifest), so a row's value reads only audio up to "
                         "the row's end. The first half-window of each clip has no value: the member is absent "
                         "there, never filled")
    pr.add_argument("--subspaces", metavar="JSON",
                    help="write these subspace objects' coordinates instead of block scores (`space subspaces` "
                         "output for this --space): <object>__<jjj> columns, NaN where an object cannot place a "
                         "row; rows are aligned and masked as for block scores")
    pr.add_argument("--objects", help="with --subspaces: only these objects (comma-separated; default all)")
    pr.add_argument("-o", "--output", required=True, help="scores table (.parquet or .csv)")
    pr.set_defaults(func=_run_space_project)

    mb = spsub.add_parser("membership", help="the membership pass (rules 6.1-6.10): plan its fits from one prereg, "
                                             "then decide dispositions from them and the filed evidence")
    mbsub = mb.add_subparsers(dest="membership_command", required=True)
    mp = mbsub.add_parser("plan", help="freeze the prereg + base fit by sha and write plan.json and fits.txt")
    mp.add_argument("--prereg", required=True, help="the pass's prereg (.toml), written before any number")
    mp.set_defaults(func=_run_space_membership_plan)
    md = mbsub.add_parser("decide", help="apply rule 6.2 to the fitted pass and its evidence; write membership.json")
    md.add_argument("--plan", required=True, help="plan.json from `space membership plan`")
    md.add_argument("-o", "--output", help="output path (default membership.json beside the plan)")
    md.set_defaults(func=_run_space_membership_decide)

    vw = spsub.add_parser("view", help="read-time metric views (rules 4.2-4.4, 9.4-9.5): add a named view to a "
                                       "block's views file | apply one to a `space project` table")
    vwsub = vw.add_subparsers(dest="view_command", required=True)

    def _view_flags(q: argparse.ArgumentParser, name_required: bool) -> None:
        q.add_argument("--name", required=name_required, help="view name (letters, digits, '-', '_')")
        q.add_argument("--as-stored", action="store_true", help="the scores as written: alpha 1, g 1 on every member")
        q.add_argument("--presence", action="store_true",
                       help="g 1 on members present on every row of the read, 0 on the rest")
        q.add_argument("--weights", help="per-member g as JSON or a JSON file ({member: weight}; name every "
                                         "member). Members absent from any row of the read still get 0")
        q.add_argument("--source", choices=("learned", "declared"), help="with --weights (default declared)")
        q.add_argument("--alpha", type=float, help="0..1: 1 = members as stored (whitened), 0 = each at its own "
                                                   "variance; required unless --as-stored")
        q.add_argument("--k", type=int, help="read-time k' <= the scores' k (default: all)")
        q.add_argument("--flag", help="a caveat carried with the view (e.g. 'presence g: no learned view')")
        q.add_argument("--note")

    va = vwsub.add_parser("add", help="add a named view to the block's views file (created beside the fit)")
    va.add_argument("--space", required=True, help="the fit's .json manifest")
    va.add_argument("--views", help="views file (default <fit stem>.views.json beside the manifest)")
    va.add_argument("--replace", action="store_true", help="supersede a view of the same name (kept under replaced)")
    _view_flags(va, name_required=True)
    va.set_defaults(func=_run_space_view_add)

    vp = vwsub.add_parser("apply", help="write a view of `space project` scores as a long table bench reads, "
                                         "with the view recorded in its .meta.json")
    vp.add_argument("--scores", required=True, help="a `space project` output (.parquet/.csv beside its .meta.json)")
    vp.add_argument("--views", help="views file to read --name from (else the view is given inline)")
    vp.add_argument("--model", help="model name in the output (default <block>_<view name>)")
    vp.add_argument("-o", "--output", required=True, help="long-form .parquet")
    _view_flags(vp, name_required=True)
    vp.set_defaults(func=_run_space_view_apply)

    lb = spsub.add_parser("labels", help="per-column Contract B 1.2 labels of fitted blocks or a release: "
                                         "a stimulus-free CSV plus a BIDS-style column dictionary")
    lbsrc = lb.add_mutually_exclusive_group(required=True)
    lbsrc.add_argument("--space", nargs="+", help="block .json manifest(s)")
    lbsrc.add_argument("--release", help="release .json (every block it pins; loaded tamper-evident)")
    lb.add_argument("-o", "--output", required=True,
                    help="labels table (.csv); the column dictionary is written beside it as <stem>.columns.json")
    lb.set_defaults(func=_run_space_labels)

    pc = spsub.add_parser("placement", help="the placement contract (rule 5.4) of fitted blocks, from the fit "
                                            "alone: k' per gate class (battery gates), no data read")
    pc.add_argument("--space", nargs="+", required=True, help="block .json manifest(s)")
    pc.add_argument("--cond-max", type=float, default=None,
                    help="the stability leg's cond bound (default: rule 5.4's 2.3)")
    pc.add_argument("-o", "--output", help="one row per (block, class), .csv")
    pc.set_defaults(func=_run_space_placement)

    ck = spsub.add_parser("check", help="the subsumption criterion on any table, no refit")
    _space_common(ck)
    ck.add_argument("--space", required=True, help="the fit's .json manifest")
    _space_criterion(ck)
    ck.add_argument("-o", "--output", help="per-member CSV")
    ck.set_defaults(func=_run_space_check)

    rel = spsub.add_parser("relate", help="relations between fitted blocks: fit | check | registers | project")
    relsub = rel.add_subparsers(dest="relate_verb", required=True)

    def _relate_pair_args(q: argparse.ArgumentParser) -> None:
        q.add_argument("--a", required=True, help="side-a block score table (`space project` output)")
        q.add_argument("--b", required=True, help="side-b block score table")
        q.add_argument("--exclude-ids", help="file of stimulus_ids to drop (one per line), matched on the first join column")

    rf = relsub.add_parser("fit", help="count the shared prefix by CV-CCA and freeze the top-k map")
    _relate_pair_args(rf)
    rf.add_argument("--name", required=True, help="relation name, e.g. VL")
    rf.add_argument("--fixed-k", type=int,
                    help="freeze at this k (a baseline matched to another relation's k); the prefix count "
                         "is still measured and recorded")
    rf.add_argument("--join", default="stimulus_id", help="comma-separated key columns the two tables pair on")
    rf.add_argument("--pool-a", choices=["none", "mean"], default="none",
                    help="how side a's rows pool when several share a join key (refused if needed and unset)")
    rf.add_argument("--pool-b", choices=["none", "mean"], default="none", help="as --pool-a, for side b")
    rf.add_argument("--groups-from-label", action="store_true",
                    help="grouped folds keyed on the first join column (clip id)")
    rf.add_argument("--registers-from-label", action="store_true",
                    help="keep each register's coupling (joint moments of the top-k variates), the register "
                         "read as the corpus of the first join column's ext-<corpus>-* id; k and the map are "
                         "still fitted on all rows")
    rf.add_argument("--n-splits", type=int, default=5)
    rf.add_argument("--n-perm", type=int, default=250)
    rf.add_argument("--block-size", type=int, help="block-permutation width for temporal grids")
    rf.add_argument("--r-min", type=float, default=0.5 ** 0.5, help="held-out r a component must reach (default sqrt(.5))")
    rf.add_argument("--rank-cap", type=int, help="PCA rank per side before CCA (default: the wider side + 16)")
    rf.add_argument("--scope", help="free-text caveat recorded in the manifest (what the pairing does and does not cover)")
    rf.add_argument("--seed", type=int, default=0)
    rf.add_argument("-o", "--output", required=True, help="output directory")
    rf.add_argument("--stem", help="file stem (default <name>_v1)")
    rf.set_defaults(func=_run_relate_fit)

    rc = relsub.add_parser("check", help="per-component r of a frozen relation on any paired tables")
    _relate_pair_args(rc)
    rc.add_argument("--relation", required=True, help="the relation's .json manifest")
    rc.add_argument("--n-perm", type=int, default=200)
    rc.add_argument("--alpha", type=float, default=0.01,
                    help="null quantile is 1 - alpha per component (default .01, i.e. q99)")
    rc.add_argument("--block-size", type=int)
    rc.add_argument("--seed", type=int, default=0)
    rc.add_argument("-o", "--output", help="per-component CSV")
    rc.set_defaults(func=_run_relate_check)

    rr = relsub.add_parser("registers",
                           help="add coupling-only registers to a frozen relation, as a new manifest version")
    _relate_pair_args(rr)
    rr.add_argument("--relation", required=True, help="the relation's .json manifest (read, never rewritten)")
    who = rr.add_mutually_exclusive_group(required=True)
    who.add_argument("--register", help="one register name for every paired row (e.g. friends)")
    who.add_argument("--registers-from-label", action="store_true",
                     help="register per row from the first join column's ext-<corpus>-* id, as `relate fit`")
    rr.add_argument("-o", "--output", required=True, help="output directory for the derived relation")
    rr.add_argument("--stem", required=True, help="file stem of the derived relation (must not exist)")
    rr.set_defaults(func=_run_relate_registers)

    rp = relsub.add_parser("project", help="place one side's rows in the relation's shared coordinates")
    rp.add_argument("--relation", required=True, help="the relation's .json manifest")
    rp.add_argument("--side", required=True, choices=["a", "b"], help="which side the score table belongs to")
    rp.add_argument("--scores", required=True, help="block score table (`space project` output)")
    rp.add_argument("-o", "--output", required=True, help="variates table (.parquet or .csv)")
    rp.set_defaults(func=_run_relate_project)

    rls = spsub.add_parser("release", help="name a set of blocks + relations as one pinned version: write | verify")
    rlsub = rls.add_subparsers(dest="release_verb", required=True)
    rw = rlsub.add_parser("write", help="write an immutable release manifest")
    rw.add_argument("--name", required=True, help="e.g. psytwill-space")
    rw.add_argument("--version", required=True, help="release version, e.g. 0.1.0")
    rw.add_argument("--blocks", nargs="+", required=True, help="block .json manifests")
    rw.add_argument("--relations", nargs="+", help="relation .json manifests (fitted on blocks given here)")
    rw.add_argument("--absent", nargs="+", metavar="'[NAME@]X,Y: evidence'",
                    help="pairs measured to share nothing (k = 0), each with where the measurement is recorded; "
                         "NAME@ names the relation that was measured absent, for one scope of a pair whose other "
                         "scope is a released relation (e.g. 'XYs@X,Y: ...' beside a released XY)")
    rw.add_argument("--note", help="free-text note recorded in the release")
    rw.add_argument("--model-prefix", default="pspace",
                    help="store model names a projection writes, <prefix>_<block> (default pspace); a "
                         "baseline release takes its own, e.g. b0")
    rw.add_argument("--data-root", help="the fit-corpora directory: every exclusion file a pinned fit names must "
                                        "lie under it (required when any does); each is pinned by sha256")
    rw.add_argument("--registry-usage", metavar="USAGE.toml",
                    help="the consumer's corpus usage file (overlap with its stimuli, splits read); default "
                         "<data root>/registry/usage.toml, which must exist when --data-root is given")
    rw.add_argument("--attached", metavar="SPEC.json",
                    help="attached members (opt-in producer features in no block): a JSON file "
                         "{\"root\": <stimulus feature store>, \"attached\": [{model, basis: bar|decided, gap, "
                         "evidence, columns?, name?, package?, root?, note?}, ...]}; every sidecar of each model "
                         "under the root, and its tables, is pinned by sha256")
    rw.add_argument("--views", action="append", metavar="BLOCK=VIEWS.json",
                    help="a block's named views file (default <fit>.views.json beside the fit, when it exists); "
                         "it must name the released fit")
    rw.add_argument("--membership", nargs="+", metavar="MEMBERSHIP.json",
                    help="the membership pass (`space membership decide`) that set a block's members; one per block")
    rw.add_argument("--pass-manifest", metavar="PASS.toml", help="the pass manifest the fit corpora were extracted under")
    rw.add_argument("--supersedes", nargs="+", metavar="FILE",
                    help="what this release supersedes: an earlier release (.json) or an erratum file")
    rw.add_argument("--tier", action="append", metavar="TIER=STATUS", help="tier status for the card, e.g. C=pending")
    rw.add_argument("-o", "--output", required=True, help="output directory (file: <name>_<version>.json)")
    rw.set_defaults(func=_run_release_write)
    rpj = rlsub.add_parser("project", help="place a stimulus set in a release, written as a Contract B family")
    rpj.add_argument("--release", required=True, help="release .json (loaded tamper-evident)")
    rpj.add_argument("--set", required=True, help="stimulus set name, e.g. shared1000 (recorded in the sidecar)")
    rpj.add_argument("--registry", required=True, help="the set's registry (.tsv/.csv with stimulus_id); the family must cover it")
    rpj.add_argument("--registry-join", help="registry column external source ids map onto (e.g. nsdId)")
    rpj.add_argument("--id-pattern", help="regex with one capture group read from each source id and compared to "
                                          "--registry-join (e.g. 'ext-nsd-(\\d+)'; numbers compare as numbers)")
    rpj.add_argument("--grain", nargs="+", action="append", required=True, metavar="ARG",
                     help="TABLE BLOCK KEY FEATURES...: one table of the family (TABLE '-' = <stem>.csv, else a "
                          "§4.1 suffix such as chunks), the release block placing it, its comma-separated key, "
                          "and the `psytwill features` table(s) to read. Repeat per table. Every relation side "
                          "on BLOCK is written into the same table")
    rpj.add_argument("--key-map", action="append", metavar="TABLE=FILE",
                     help="for a table whose sub-stimulus key the source numbers differently: a table of "
                          "src_<key> and <key> columns, one to one")
    rpj.add_argument("--skip-member", action="append", metavar="TABLE=MEMBER[,MEMBER]",
                     help="a block member this set does not carry at all: masked in every row (as an "
                          "`undefined` member is), never filled, and listed in the sidecar")
    rpj.add_argument("--causal", action="append", metavar="TABLE",
                     help="read this time-keyed table causally (rule 3b.3; TABLE '-' = the base table): each "
                          "centred window's value moves to t + w/2, and a member is absent where none lands "
                          "(the first w/2 of each clip); those rows are placed at their pattern's k', never "
                          "dropped. Recorded per table as its `alignment`")
    rpj.add_argument("--partial-coverage", action="store_true",
                     help="allow registry stimuli with no row in the input (a film without dialogue has no "
                          "transcript); they are listed in the sidecar instead of refused")
    rpj.add_argument("-o", "--output", required=True, help="family stem, e.g. <store>/shared1000/psytwill_space")
    rpj.set_defaults(func=_run_release_project)
    rv = rlsub.add_parser("verify", help="check every file a release pins is unchanged; recompute parity")
    rv.add_argument("release", help="release .json")
    rv.add_argument("--families", nargs="+", metavar="PATH",
                    help="`release project` family sidecars, or store directories searched two levels deep; "
                         "each family written from this release is checked for parity against the fit side")
    rv.add_argument("--parity-table", metavar="CSV", help="write every parity warning as a CSV")
    rv.add_argument("--no-parity", action="store_true",
                    help="check the pins only; skip reading the fit cells' sidecars")

    exl = spsub.add_parser("exclusions", help="typed exclusion lists (rule 3d.1): declare | show")
    exsub = exl.add_subparsers(dest="exclusions_verb", required=True)
    exd = exsub.add_parser("declare", help="declare why each row of an exclusion list leaves: kind per reason")
    exd.add_argument("list", help="the list: ids (.txt) or rows (.parquet / .csv / .tsv)")
    exd.add_argument("--spec", metavar="SPEC.json",
                     help="{\"reasons\": {REASON: {kind, rule, rules_version}}, \"default_reason\"?, \"id_reasons\"?}")
    exd.add_argument("--reason", help="one reason (with --kind, --rule, --rules-version)")
    exd.add_argument("--kind", choices=["holdout", "sampling", "structural", "quality"])
    exd.add_argument("--rule", help="what the reason removes, in words")
    exd.add_argument("--rules-version", help="the version of that rule")
    exd.add_argument("--default-reason", help="the reason of every id (an id list), or every row of a rows "
                                              "table without a reason column")
    exd.add_argument("--id-reason", action="append", metavar="ID=REASON",
                     help="an id list's exception to the default reason (repeat)")
    exd.add_argument("--replace", action="store_true", help="replace an existing, different declaration")
    exd.set_defaults(func=_run_exclusions_declare)
    exs = exsub.add_parser("show", help="print a list's declaration; exit 1 if any row is undeclared")
    exs.add_argument("list")
    exs.set_defaults(func=_run_exclusions_show)
    rv.set_defaults(func=_run_release_verify)

    from psytwill.bench.cli import register as _register_bench

    _register_bench(sub)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    try:
        args.func(args)
    except PsytwillError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
