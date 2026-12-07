#!/usr/bin/env python
"""Pinned draws from a source pool (psytwill-space rule: a fresh gate is drawn from the fit corpus's own
source pool, outside its fit rows, matched on measured properties, seed and ids pinned before extraction).

    draw.py coco --instances DIR --fit-ids FILE --out DIR [--n 5000] [--draws 2] [--seed 0] [--tolerance 0.02]

`coco`: ``--draws`` disjoint sets of ``--n`` COCO 2017 images outside the fit set (``--fit-ids``: the COCO
ids already used, one per line). Eligible = at least one non-crowd annotation. The draw is stratified on the
joint pattern of supercategory flags (does the image hold any instance of it), each pattern's share set to
its share of the fit set; a pattern the pool cannot fill is taken whole and the shortfall is spread over the
others. Every draw's prevalence of every supercategory must then lie within ``--tolerance`` of the fit set's,
or nothing is written.

    draw.py probe VIDEO_DIR --out probe.csv [--exclude-ids FILE] [--workers N]
    draw.py match --pool P.csv --reference R.csv --on duration:10 [--on speech_share:5] --range duration:22:90
                  --n 400 --out vidor.csv [--seed 0] [--tolerance 0.02]

`probe`: one row per video under a directory: video_id (the file stem), path, duration, has_audio, mean_volume
(ffmpeg volumedetect, dB).

`match`: ``--n`` pool items whose joint distribution over quantile bins of the ``--on`` columns follows the
reference's. Both tables are first cut to every ``--range`` (a blank or missing value is outside it). Bin edges
are the reference's quantiles (``column:bins``; tied edges merge, so a column with many zeros keeps a zero bin).
Every marginal bin share must then lie within ``--tolerance`` of the reference's, or nothing is written. The
pool's rows are copied whole; ``<out>.json`` records the rule, seed, edges, shares and input sha256s.

`coco` writes ``<out>/coco.csv`` (draw, coco_id, coco_split, width, height) and ``<out>/coco.json`` (rule, seed,
counts, per-draw prevalence differences, sha256 of the table and the inputs). A written draw is never
overwritten: it is what "pinned" means.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

COCO_SPLITS = ("train2017", "val2017")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def allocate(target: dict, available: dict, n: int) -> dict:
    """Integer counts per stratum summing to ``n``: proportional to ``target``, never above ``available``
    (largest remainders; a capped stratum's shortfall goes to the others in proportion to ``target``)."""
    if sum(available.values()) < n:
        raise SystemExit(f"the pool holds {sum(available.values())} eligible items, {n} asked")
    got = {k: 0 for k in available}
    while (left := n - sum(got.values())) > 0:
        room = {k: available[k] - got[k] for k in got if available[k] > got[k]}
        weight = {k: target.get(k, 0) for k in room}
        if not sum(weight.values()):  # only strata the fit set lacks are left
            weight = room
        tot = sum(weight.values())
        share = {k: left * w / tot for k, w in weight.items()}
        take = {k: min(int(share[k]), room[k]) for k in room}
        if not sum(take.values()):  # remainders only: one each, largest first (ties by key)
            for k in sorted((k for k in room if weight[k]), key=lambda k: (-share[k], str(k)))[:left]:
                take[k] = 1
        for k, t in take.items():
            got[k] += t
    return got


def stratified_draws(pool: dict[int, tuple], target: dict, n: int, draws: int, seed: int) -> list[list[int]]:
    """``draws`` disjoint id lists of length ``n`` from ``pool`` ({id: stratum}), strata as ``target``."""
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for i in sorted(pool):
        by[pool[i]].append(i)
    total = allocate(target, {k: len(v) for k, v in by.items()}, n * draws)
    out: list[list[int]] = [[] for _ in range(draws)]
    spare: list[int] = []
    for k in sorted(by, key=str):
        picked = [int(x) for x in rng.permutation(by[k])[:total[k]]]
        whole = len(picked) // draws
        for d in range(draws):
            out[d] += picked[d * whole:(d + 1) * whole]
        spare += picked[draws * whole:]
    for i in rng.permutation(spare):  # leftovers of strata that do not divide: fill the shortest draw
        min(out, key=len).append(int(i))
    return [sorted(d) for d in out]


def load_coco(instances: Path) -> tuple[list[str], dict[int, dict]]:
    sups: set[str] = set()
    images: dict[int, dict] = {}
    for split in COCO_SPLITS:
        path = instances / f"instances_{split}.json"
        if not path.is_file():
            sys.exit(f"ERROR: {path} missing (COCO 2017 annotations_trainval2017.zip)")
        j = json.loads(path.read_text())
        sup = {c["id"]: c["supercategory"] for c in j["categories"]}
        sups |= set(sup.values())
        for im in j["images"]:
            images[im["id"]] = {"split": split, "w": im["width"], "h": im["height"], "sup": set(), "noncrowd": 0}
        for a in j["annotations"]:
            images[a["image_id"]]["sup"].add(sup[a["category_id"]])
            images[a["image_id"]]["noncrowd"] += int(not a["iscrowd"])
    return sorted(sups), images


def draw_coco(args) -> int:
    out_csv, out_json = args.out / "coco.csv", args.out / "coco.json"
    if out_csv.exists() or out_json.exists():
        sys.exit(f"ERROR: {out_csv} is already pinned; a draw is never overwritten")
    sups, images = load_coco(args.instances)
    fit = {int(x) for x in args.fit_ids.read_text().split()}
    unknown = fit - set(images)
    if unknown:
        sys.exit(f"ERROR: {len(unknown)} fit ids are not COCO 2017 train / val images, e.g. {sorted(unknown)[:3]}")

    def flags(i: int) -> tuple:
        return tuple(int(s in images[i]["sup"]) for s in sups)
    target = Counter(flags(i) for i in fit)
    pool = {i: flags(i) for i, im in images.items() if i not in fit and im["noncrowd"]}
    draws = stratified_draws(pool, target, args.n, args.draws, args.seed)

    prev_fit = np.mean([flags(i) for i in sorted(fit)], axis=0)
    diffs = {f"draw-{d}": dict(zip(sups, (np.mean([pool[i] for i in ids], axis=0) - prev_fit).round(5).tolist()))
             for d, ids in enumerate(draws, 1)}
    worst = max(abs(v) for dd in diffs.values() for v in dd.values())
    print(f"coco: {len(pool)} eligible outside {len(fit)} fit images; {args.draws} x {args.n}; "
          f"largest supercategory prevalence difference {worst:.4f} (tolerance {args.tolerance})")
    if worst > args.tolerance:
        sys.exit("ERROR: the draw misses the tolerance; nothing written")
    args.out.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["draw", "coco_id", "coco_split", "width", "height"])
        for d, ids in enumerate(draws, 1):
            w.writerows([f"draw-{d}", i, images[i]["split"], images[i]["w"], images[i]["h"]] for i in ids)
    out_json.write_text(json.dumps({
        "rule": "COCO 2017 outside the fit set, >= 1 non-crowd annotation, stratified on the joint supercategory "
                "flags at the fit set's shares; disjoint draws",
        "seed": args.seed, "n": args.n, "draws": args.draws, "tolerance": args.tolerance,
        "eligible": len(pool), "fit_images": len(fit), "max_abs_prevalence_diff": worst,
        "prevalence_diff": diffs, "numpy": np.__version__, "table_sha256": sha256(out_csv),
        "inputs": {str(p): sha256(p) for p in
                   [args.fit_ids, *(args.instances / f"instances_{s}.json" for s in COCO_SPLITS)]}}, indent=1) + "\n")
    print(f"pinned {out_csv} (sha256 {sha256(out_csv)[:12]})")
    return 0


VIDEO_SUFFIXES = {".mkv", ".mp4", ".mov", ".avi", ".webm", ".m4v"}


def probe_video(path: Path) -> dict:
    row = {"video_id": path.stem, "path": str(path), "duration": "", "has_audio": 0, "mean_volume": ""}
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type:format=duration", "-of", "json",
                        str(path)], capture_output=True, text=True)
    info = json.loads(p.stdout or "{}")
    if "duration" in info.get("format", {}):
        row["duration"] = f"{float(info['format']['duration']):.3f}"
    if any(s.get("codec_type") == "audio" for s in info.get("streams", [])):
        row["has_audio"] = 1
        q = subprocess.run(["ffmpeg", "-nostdin", "-i", str(path), "-vn", "-af", "volumedetect", "-f", "null", "-"],
                           capture_output=True, text=True)
        m = re.search(r"mean_volume: (-?[\d.]+) dB", q.stderr)
        row["mean_volume"] = m[1] if m else ""
    return row


def cmd_probe(args) -> int:
    skip = set(args.exclude_ids.read_text().split()) if args.exclude_ids else set()
    videos = sorted((p for p in args.directory.rglob("*") if p.suffix.lower() in VIDEO_SUFFIXES and p.stem not in skip),
                    key=lambda p: p.stem)
    if len({p.stem for p in videos}) != len(videos):
        sys.exit("ERROR: two videos share a file stem")
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(probe_video, videos))
    if not rows:
        sys.exit(f"ERROR: no video under {args.directory}")
    _write_rows(args.out, rows)
    print(f"probed {len(rows)} videos ({sum(r['has_audio'] for r in rows)} with audio) -> {args.out}")
    return 0


def _read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _in_range(row: dict, ranges: list[tuple[str, float, float]]) -> bool:
    return all(row[c] not in ("", None) and a <= float(row[c]) <= b for c, a, b in ranges)


def cmd_match(args) -> int:
    rec_path = args.out.with_name(args.out.name + ".json")
    if args.out.exists() or rec_path.exists():
        sys.exit(f"ERROR: {args.out} is already pinned; a draw is never overwritten")
    on = [(c, int(k)) for c, _, k in (x.rpartition(":") for x in args.on)]
    ranges = [(c, float(a), float(b)) for c, a, b in (x.rsplit(":", 2) for x in args.range)]
    pool = [r for r in _read_rows(args.pool) if _in_range(r, ranges)]
    ref = [r for r in _read_rows(args.reference) if _in_range(r, ranges)]
    if not ref:
        sys.exit("ERROR: no reference row is inside the ranges")
    edges = {}
    for c, k in on:  # interior edges; a value equal to an edge goes to the bin below it
        edges[c] = np.unique(np.quantile([float(r[c]) for r in ref], np.linspace(0, 1, k + 1)[1:-1]))

    def cell(r: dict) -> tuple:
        return tuple(int(np.searchsorted(edges[c], float(r[c]), side="left")) for c, _ in on)
    cells = dict(enumerate(map(cell, pool)))
    target = Counter(map(cell, ref))
    picked = stratified_draws(cells, target, args.n, 1, args.seed)[0]
    shares, worst = {}, 0.0
    for j, (c, _) in enumerate(on):
        a, b = (np.bincount([x[j] for x in xs], minlength=len(edges[c]) + 1) / len(xs)
                for xs in ([cells[i] for i in picked], list(map(cell, ref))))
        shares[c] = {"edges": edges[c].tolist(), "draw": a.round(4).tolist(), "reference": b.round(4).tolist()}
        worst = max(worst, float(np.abs(a - b).max()))
    print(f"match: {args.n} of {len(pool)} in range, against {len(ref)} reference rows; largest marginal bin "
          f"difference {worst:.4f} (tolerance {args.tolerance})")
    if worst > args.tolerance:
        sys.exit("ERROR: the draw misses the tolerance; nothing written")
    _write_rows(args.out, [pool[i] for i in picked])
    rec_path.write_text(json.dumps({
        "rule": "pool rows stratified on joint quantile bins of the reference", "on": args.on, "range": args.range,
        "seed": args.seed, "n": args.n, "pool_in_range": len(pool), "reference_in_range": len(ref),
        "tolerance": args.tolerance, "max_abs_bin_diff": worst, "bins": shares, "numpy": np.__version__,
        "table_sha256": sha256(args.out),
        "inputs": {str(p): sha256(p) for p in (args.pool, args.reference)}}, indent=1) + "\n")
    print(f"pinned {args.out} (sha256 {sha256(args.out)[:12]})")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="corpus", required=True)
    c = sub.add_parser("coco")
    c.add_argument("--instances", type=Path, required=True, help="directory of instances_{train,val}2017.json")
    c.add_argument("--fit-ids", type=Path, required=True, help="COCO ids of the fit set, one per line")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--n", type=int, default=5000)
    c.add_argument("--draws", type=int, default=2)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--tolerance", type=float, default=0.02)
    c.set_defaults(fn=draw_coco)
    p = sub.add_parser("probe")
    p.add_argument("directory", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--exclude-ids", type=Path, default=None, help="video ids to leave out, one per line")
    p.add_argument("--workers", type=int, default=8)
    p.set_defaults(fn=cmd_probe)
    m = sub.add_parser("match")
    m.add_argument("--pool", type=Path, required=True)
    m.add_argument("--reference", type=Path, required=True)
    m.add_argument("--on", action="append", required=True, metavar="COLUMN:BINS")
    m.add_argument("--range", action="append", default=[], metavar="COLUMN:MIN:MAX")
    m.add_argument("--n", type=int, required=True)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--tolerance", type=float, default=0.02)
    m.set_defaults(fn=cmd_match)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
