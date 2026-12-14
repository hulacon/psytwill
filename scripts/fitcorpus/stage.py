#!/usr/bin/env python
"""Stage short-file audio corpora into extraction units (psytwill-space).

The fit-corpus driver (`extract.py`) runs the aud2psy battery one *unit*
per cell — one media file in, one feature family out. **One unit is one
recording** (rule C, psytwill-space 0.3.0, DECIDED 2026-11-25): a clip, a
chapter, a podcast episode, a track, a movement, a word. A recording's files
are laid end to end with a silence gap, each starting on the 0.5 s frame grid,
and a segments table says where every original file sits. Packing several
recordings into one unit is no longer staged: a member must read only its own
recording, never the next one.

Unit ids: `<prefix><group>` (e.g. `spk103-1240`, a LibriSpeech speaker's
chapter). The clip corpora (clotho, avcaps) use the clip's own native id, so
the unit's `stimulus_id` is the clip's, and the caption tables join on it.

    stage.py librispeech      --scratch-root R --durable-root D [--split train-clean-100]
    stage.py gigaspeech       ... [--budget-hours 40]
    stage.py fma              ... [--per-genre 250]
    stage.py musopen          ... [--budget-hours 8]
    stage.py narratives       ...   (stories are units already; no packing)
    stage.py twp-unpresented  ... --twp-root <bids>/stimuli
    stage.py clotho           ...   (dev + eval clips; also writes captions.csv)
    stage.py avcaps           ...   (MP4 soundtracks; also writes captions.csv)
    stage.py avcaps --frames  ...   (V frames as PNG, viz2psy's own sampler; see below)
    stage.py giordano | envisounds ...       (A metric sets, one sound per unit)
    stage.py song-describer | paraspeechcaps ...   (captioned registers; also captions.csv)
    stage.py coco --split draw-1 --draw-table D/coco.csv --coco-captions DIR ...   (stills + captions)
    stage.py peterson         ...   (stills)
    stage.py things           ...   (stills; reference images linked into <scratch>/things/reference_images)
    stage.py vidor --draw-table T.csv [--media-root M] ...   (soundtracks of a pinned draw; with
                                    --media-root also copies its videos to M/vidor, where extract.py reads them)
    stage.py tvc --friends-fit-episodes FILE ...   (captions only)
    stage.py semeval-2022     ...   (rated articles with text + the pairs that use them; no rating is read)
    stage.py semeval-2026 --split dev|test ...   (stories + the triples that use them; no label is read)
    stage.py fma --per-item   ...   (into a root already staged per item, the 0.2.x name for per recording)
    stage.py librispeech --restage-from OLD_DURABLE --durable-root NEW --scratch-root NEW_SCRATCH
                                    (re-stage a packed root per recording; see below)

Writes (idempotent; a unit whose wav and tables exist is skipped unless
--force):

    <scratch>/<corpus>/units/<unit>.wav            mono PCM16, corpus rate
    <durable>/<corpus>/inputs/<unit>_segments.csv  stimulus_id, segment,
                                                   group, onset, offset,
                                                   duration, text, ...
    <durable>/<corpus>/inputs/<unit>_transcript.csv  (speech corpora only:
                                                   stimulus_id,text,onset,
                                                   offset — the curated text,
                                                   the word2psy input)
    <durable>/<corpus>/inputs/units.csv            the unit manifest the
                                                   driver reads
    <durable>/<corpus>/inputs/captions.csv         (captioned corpora only:
                                                   one row per human caption,
                                                   keyed by the clip's id; the
                                                   word2psy input. Dropped
                                                   captions are listed in
                                                   captions_dropped.csv)

`stimulus_id` is the unit's `ext-<corpus>-<unit>` id throughout: audio
frames and transcript rows share it, and the segments table is the join
to the original files.

Per item (`--per-item`; E5's "re-extract per item", DECIDED 2026-11-13 for
twp-unpresented, fma and musopen): every group (a word in one voice, a track,
a movement) is its own unit `<prefix><group>`, its wav under
`<scratch>/<corpus>/items/`, so a windowed A member never reads across items
and needs no item mask. Each unit still gets a one-row segments table (the
per-corpus columns ride on it), and `<durable>/<corpus>/inputs/layout.json`
records the layout; extract.py reads it to batch the many short units. A
durable root holds one layout per corpus: stage per item into a fresh root,
never over a packed one.

Re-staging a packed root (`--restage-from`): every unit of an existing packed
staging is split into its recordings (`psytwill.staging.split_recordings`),
written into a fresh durable / scratch root:

- a unit holding one recording is kept as it is: same id, wav (read in
  place) and tables. Clip corpora are the exception: their unit id is the
  clip's own, so a lone clip is re-laid out and renamed like the rest;
- a unit holding several is cut sample-exactly from its packed wav, one wav
  per recording. Its segments and transcript rows are shifted to the new
  unit's time and keyed by the new `stimulus_id`;
- `<durable>/<corpus>/inputs/recording_map.csv` records, per new unit, the
  old unit and stimulus id, the group and the `shift_sec` (old time = new
  time + shift) and whether it was `unchanged`. The packed extraction's
  tables (diarize turns, transcribe words, word2psy transcript families)
  carry onto the new units through it (`extract.py carry --corpus C`,
  `psytwill.carry`); every other aud2psy member is extracted again.

The 0.2.x precedent (E5's per-item re-stage) moves the packed corpus aside
first, so the new staging takes its place:
`mv <durable>/C <durable>/_packed-<tag>/C`, then `stage.py C --restage-from
<durable>/_packed-<tag>`, then `extract.py carry --corpus C`.

Held-out LibriSpeech (`--split dev-clean` / `dev-other` / `test-clean` /
`test-other`): staged exactly as
the fit split, but only into a durable root that holds a `HELDOUT` marker file,
and the fit split never into one. A held-out root is laid out like the fit
store, so extract.py runs on it unchanged (point its --durable-root there),
while no fit, which reads only the fit store, can see it. The splits are
speaker-disjoint from train-clean-100 by LibriSpeech's design, so the
`ext-librispeech-spk<N>-<k>` ids cannot collide with the fit units'.

Held-out Clotho (`--split validation`, the AL gate): staged alone into a
`HELDOUT` root the same way, ids `val-<hash>`; a validation clip that also ships
in development is dropped, as eval's is. Without `--split`, clotho stages the
fit root's development + evaluation, never into a `HELDOUT` root.

Read sets (coco, peterson, giordano, envisounds): corpora the registry gives no fit or
register role are staged only into a `HELDOUT` root, one root per split.

Stills (coco, peterson) are written as 425 px PNG, the V fit corpus's own grain (some V members
depend on pixel count), named by stimulus id, ~1,000 per unit; `<durable>/<corpus>/inputs/images.csv`
is the manifest the driver reads. A non-square image is cropped to its central square first. NSD
chose each crop's position per image; a central crop is its choice on 83 % of its non-square images,
and cubic resampling (OpenCV INTER_CUBIC) its pixels to within one grey level on average.

Roots as in extract.py (flags win over env; nothing is guessed):
    --durable-root / $PSYTWILL_FITCORPUS_DURABLE
    --scratch-root / $PSYTWILL_FITCORPUS_SCRATCH
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from psytwill.fitcorpus import CORPORA, ext_id
from psytwill.staging import (
    Segment,
    Unit,
    item_units,
    layout_unit,
    split_recordings,
    normalize_gigaspeech_text,
    normalize_librispeech_text,
)

HOP = 0.5
GAP = 0.5

# A packed unit carries the corpus's native rate; speech corpora are 16 kHz
# (LibriSpeech, GigaSpeech), music 44.1 kHz, the twp recordings 24 kHz.
RATES = {"librispeech": 16000, "gigaspeech": 16000, "fma": 44100,
         "musopen": 44100, "twp-unpresented": 24000, "clotho": 44100, "avcaps": 44100,
         "giordano": 44100, "envisounds": 44100, "song-describer": 44100, "paraspeechcaps": 48000, "vidor": 44100}

# Silence between packed files. 0.5 s keeps one empty frame between files,
# which is enough when files are pooled at frame level. Corpora pooled per
# CLIP need the widest A-member context (10 s: clap / sound_events /
# music_emotion), or edge windows hear the neighbouring clip and clip-pooled
# A carries its neighbour's content (l-hub, DECIDED 2026-10-09).
GAPS = {"clotho": 10.0, "avcaps": 10.0}

# Packed short-item corpora that can be staged one clip per item (E5's
# "re-extract per item", DECIDED 2026-11-13): a word, a track, a movement.
PER_ITEM_CORPORA = ("twp-unpresented", "fma", "musopen")
LAYOUT_FILE = "layout.json"  # in <durable>/<corpus>/inputs/; absent = packed
RECORDING_MAP = "recording_map.csv"  # in <durable>/<corpus>/inputs/ of a re-staged root
#: Corpora whose group key is already the clip's native id: the unit id is the
#: key itself, so the unit's stimulus_id is the clip's (captions join on it).
CLIP_ID_CORPORA = ("clotho", "avcaps", "giordano", "envisounds", "song-describer", "paraspeechcaps", "vidor")
DECIDED = "rule C, one file per recording: psytwill-space 0.3.0 class 3b, DECIDED 2026-11-25"


def recording_id(corpus: str, prefix: str, group: str) -> str:
    """The per-recording unit id for one group: the clip's id, or ``<prefix><group>``."""
    return slug(group) if corpus in CLIP_ID_CORPORA else f"{prefix}{slug(group)}"


def packed_prefix(unit: str) -> str:
    """The plan prefix of a packed unit id ``<prefix><k:03d>`` (``spk103-000`` -> ``spk103-``)."""
    head, sep, tail = unit.rpartition("-")
    if not sep or not tail.isdigit():
        sys.exit(f"ERROR: {unit!r} is not a packed unit id (<prefix>-<k>)")
    return head + "-"


def staged_layout(corpus: str, durable_root: Path) -> str | None:
    """The layout a durable root already holds for ``corpus``: per-item, packed, or None."""
    inputs = durable_root / corpus / "inputs"
    rec = inputs / LAYOUT_FILE
    if rec.exists():
        return json.loads(rec.read_text())["layout"]
    return "packed" if (inputs / "units.csv").exists() else None


def check_layout(corpus: str, args) -> str:
    """The layout to stage (per recording; ``per-item`` into a 0.2.x per-item root), refusing a
    second layout in one root."""
    want = "per-item" if getattr(args, "per_item", False) else "per-recording"
    if want == "per-item" and corpus not in PER_ITEM_CORPORA:
        sys.exit(f"ERROR: --per-item is for the 0.2.x per-item corpora {', '.join(PER_ITEM_CORPORA)}; "
                 f"{corpus} is staged per recording (the default)")
    have = staged_layout(corpus, args.durable_root)
    if have is not None and have != want:
        sys.exit(f"ERROR: {args.durable_root / corpus / 'inputs'} is staged {have}; a root holds one layout "
                 f"per corpus. Stage {want} into a fresh --durable-root (and --scratch-root), never over it")
    return want


@contextmanager
def _atomic_open(path: Path, **kw):
    """Write ``path`` through a ``.part`` file renamed into place on success, so an
    interrupted write never leaves a truncated table that a rerun takes as done."""
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "w", newline="", **kw) as f:
        yield f
    tmp.replace(path)


def slug(s: str) -> str:
    """Lower-case [a-z0-9-] native id, as psytwill.fitcorpus requires."""
    s = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
    return s or "x"


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------

def ffmpeg_decode(path: Path, sr: int) -> np.ndarray:
    """Any file -> mono float32 at ``sr`` (ffmpeg; the aud2psy route)."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1",
           "-ar", str(sr), "-f", "f32le", "-"]
    r = subprocess.run(cmd, capture_output=True, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {path}: {r.stderr.decode(errors='replace')[-300:]}")
    return np.frombuffer(r.stdout, dtype=np.float32)


def sf_decode(src, sr: int) -> np.ndarray:
    """wav/flac (path or bytes) -> mono float32 at ``sr`` via soundfile."""
    import soundfile as sf

    y, fs = sf.read(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else str(src),
                    dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if fs != sr:
        import librosa

        y = librosa.resample(y, orig_sr=fs, target_sr=sr)
    return y


def media_duration(path: Path) -> float:
    import soundfile as sf

    try:
        return float(sf.info(str(path)).duration)
    except Exception:  # noqa: BLE001 — a format libsndfile lacks; ask ffprobe
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                            "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True)
        return float(r.stdout.strip())


#: Probes (ffprobe runs, video header reads) in flight at once. Each is mostly process
#: start-up and file-system wait, so a few overlap well even on one CPU.
PROBE_WORKERS = 8


def probe_map(fn, paths) -> list:
    """``[fn(p) for p in paths]`` with up to PROBE_WORKERS calls in flight.

    Results keep the order of ``paths``, and a failure raises as the serial loop
    would: the first failing path in order, with its own exception.
    """
    paths = list(paths)
    if len(paths) < 2:
        return [fn(p) for p in paths]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=min(PROBE_WORKERS, len(paths))) as ex:
        return list(ex.map(fn, paths))


# ---------------------------------------------------------------------------
# Corpus adapters: each returns (sample_rate, [(unit_prefix, groups)], decode)
#   groups = [(group_key, [Segment])] in packing order; Segment.extra carries
#   what the decoder needs ("path" or "bytes") plus the columns to record.
# ---------------------------------------------------------------------------

LIBRISPEECH_FIT_SPLIT = "train-clean-100"
#: every held-out split is staged the same way; their roles (gate, bar, dev) are
#: the registry's (`psytwill.fitcorpus`), not this script's
LIBRISPEECH_SPLITS = (LIBRISPEECH_FIT_SPLIT, "dev-clean", "dev-other", "test-clean", "test-other")
HELDOUT_MARKER = "HELDOUT"  # a file at a held-out durable root


def check_heldout_root(corpus: str, split: str | None, durable_root: Path) -> None:
    """A held-out split stages only into a marked root; a fit-root staging never does.
    ``split`` None is the corpus's default (librispeech train-clean-100, clotho dev + eval)."""
    if corpus == "librispeech":
        held = (split or LIBRISPEECH_FIT_SPLIT) != LIBRISPEECH_FIT_SPLIT
    elif corpus == "clotho":
        held = split is not None
    elif not {r.kind for r in CORPORA[corpus].roles} & {"fit", "register"}:
        held = True  # a read set: no split of it ever enters the fit store
    else:
        return
    marked = (durable_root / HELDOUT_MARKER).is_file()
    if held and not marked:
        sys.exit(f"ERROR: {corpus} {split or '(every split)'} is held out; stage it into a separate durable root "
                 f"holding a {HELDOUT_MARKER} file, never the fit store ({durable_root})")
    if not held and marked:
        sys.exit(f"ERROR: {durable_root} is a held-out root ({HELDOUT_MARKER}); "
                 f"the fit split {split or 'default'} does not belong there")


def _numbered_dirs(d: Path) -> list[Path]:
    """LibriSpeech speaker / chapter directories in numeric order; strays (.DS_Store) skipped."""
    return sorted((p for p in d.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))


def pilot_groups(groups: list, max_groups: int) -> list:
    """A pilot's groups (``--max-groups N``): the first N groups of a plan that hold a segment."""
    return [g for g in groups if g[1]][:max_groups]


def adapt_librispeech(args) -> tuple[int, list[tuple[str, list]], object]:
    split = getattr(args, "split", None) or LIBRISPEECH_FIT_SPLIT
    root = args.scratch_root / "librispeech" / split / "LibriSpeech" / split
    if not root.is_dir():
        sys.exit(f"ERROR: {root} missing — fetch.py librispeech --subset {split}, then untar the archive in place")
    plans = []
    for spk in _numbered_dirs(root):
        groups = []
        for chap in _numbered_dirs(spk):
            trans = chap / f"{spk.name}-{chap.name}.trans.txt"
            text = {}
            for line in trans.read_text().splitlines():
                uid, _, t = line.partition(" ")
                text[uid] = normalize_librispeech_text(t)
            segs = []
            for flac in sorted(chap.glob("*.flac")):
                uid = flac.stem
                segs.append(Segment(segment=slug(uid), group=chap.name,
                                    duration=media_duration(flac), text=text[uid],
                                    extra={"path": str(flac), "speaker": spk.name,
                                           "chapter": chap.name}))
            groups.append((chap.name, segs))
        plans.append((f"spk{spk.name}-", groups))
    return RATES["librispeech"], plans, lambda seg, sr: sf_decode(seg.extra["path"], sr)


def adapt_gigaspeech(args) -> tuple[int, list[tuple[str, list]], object]:
    import pyarrow.parquet as pq

    shards = sorted((args.scratch_root / "gigaspeech" / "parquet-data" / "s").glob("train-*.parquet"))
    if not shards:
        sys.exit("ERROR: no GigaSpeech S parquet shards under the scratch root — fetch.py gigaspeech first")
    meta_cols = ["segment_id", "speaker", "text", "begin_time", "end_time",
                 "audio_id", "title", "source", "category"]
    PODCAST = 1  # class_label order in the dataset card: audiobook, podcast, youtube
    episodes: dict[str, list] = {}
    for shard in shards:
        d = pq.read_table(shard, columns=meta_cols).to_pydict()
        for i in range(len(d["segment_id"])):
            if d["source"][i] != PODCAST:
                continue
            episodes.setdefault(d["audio_id"][i], []).append(
                (d["begin_time"][i], d["segment_id"][i], d["end_time"][i], d["text"][i],
                 d["speaker"][i], d["title"][i], d["category"][i]))
    budget = args.budget_hours * 3600.0
    total = 0.0
    groups = []
    wanted: set[str] = set()
    for aid in sorted(episodes):  # deterministic: episode id order, whole episodes
        rows = sorted(episodes[aid])
        dur = sum(e - b for b, _, e, *_ in rows)
        if total + dur > budget:
            continue  # first-fit keeps whole episodes; a later short one may still fit
        total += dur
        segs = [Segment(segment=slug(sid), group=aid, duration=float(e - b),
                        text=normalize_gigaspeech_text(t),
                        extra={"segment_id": sid, "episode": aid, "speaker": spk,
                               "title": title, "category": cat,
                               "source_begin": b, "source_end": e})
                for b, sid, e, t, spk, title, cat in rows]
        groups.append((aid, segs))
        wanted.update(s.extra["segment_id"] for s in segs)
    print(f"gigaspeech: {len(episodes)} podcast episodes in S, {len(groups)} taken, "
          f"{total / 3600:.1f} h of {args.budget_hours} h budget, {len(wanted)} segments")
    max_groups = getattr(args, "max_groups", None)
    if max_groups:  # a pilot decodes only the groups stage_recordings keeps: read only their audio
        # (so a pilot checks the audio of its own groups only, not of the whole budget)
        wanted = {s.extra["segment_id"] for _, segs in pilot_groups(groups, max_groups) for s in segs}
    audio: dict[str, bytes] = {}
    if not args.dry_run:
        for shard in shards:
            t = pq.read_table(shard, columns=["segment_id", "audio"],
                              filters=[("segment_id", "in", list(wanted))])
            for sid, a in zip(t.column("segment_id").to_pylist(), t.column("audio").to_pylist()):
                audio[sid] = a["bytes"]
        missing = wanted - set(audio)
        if missing:
            sys.exit(f"ERROR: {len(missing)} selected segments have no audio rows (e.g. {sorted(missing)[:3]})")
    return RATES["gigaspeech"], [("pod-", groups)], lambda seg, sr: sf_decode(audio[seg.extra["segment_id"]], sr)


def adapt_fma(args) -> tuple[int, list[tuple[str, list]], object]:
    import pandas as pd

    root = args.scratch_root / "fma"
    tracks_csv = root / "fma_metadata" / "tracks.csv"
    audio_root = root / "fma_small"
    if not tracks_csv.exists() or not audio_root.is_dir():
        sys.exit(f"ERROR: need {tracks_csv} and {audio_root} — fetch.py fma, then unzip both archives")
    tracks = pd.read_csv(tracks_csv, index_col=0, header=[0, 1])
    small = tracks[tracks[("set", "subset")] == "small"]
    genre = small[("track", "genre_top")]
    rng = np.random.default_rng(args.seed)
    plans = []
    for g in sorted(genre.dropna().unique()):
        ids = np.array(sorted(genre[genre == g].index))
        take = np.sort(rng.choice(ids, size=min(args.per_genre, len(ids)), replace=False))
        groups = []
        for tid in take:
            path = audio_root / f"{tid // 1000:03d}" / f"{tid:06d}.mp3"
            if not path.exists():
                print(f"  fma: track {tid} listed but {path.name} missing — skipped")
                continue
            try:
                dur = media_duration(path)
            except Exception as exc:  # noqa: BLE001 — a handful of fma_small clips are corrupt
                print(f"  fma: {path.name} unreadable ({exc}) — skipped")
                continue
            groups.append((str(tid), [Segment(segment=f"{tid:06d}", group=str(tid), duration=dur,
                                               extra={"path": str(path), "genre": g, "track_id": int(tid)})]))
        plans.append((f"{slug(g)}-", groups))
    return RATES["fma"], plans, lambda seg, sr: ffmpeg_decode(Path(seg.extra["path"]), sr)


def adapt_musopen(args) -> tuple[int, list[tuple[str, list]], object]:
    root = args.scratch_root / "musopen" / "Musopen DVD"
    if not root.is_dir():
        sys.exit(f"ERROR: {root} missing — fetch.py musopen, then unzip the archive")
    # Whole works in directory order until the hour budget is spent (the DVD
    # holds ~17 h; the music arm was sized at 15-25 h *with* fma_small).
    budget = args.budget_hours * 3600.0
    total = 0.0
    groups = []
    n_works = 0
    for work_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        movements = sorted(work_dir.glob("*.mp3"))
        if not movements:
            continue
        durs = [media_duration(m) for m in movements]
        if total + sum(durs) > budget:
            continue
        total += sum(durs)
        n_works += 1
        for mp3, dur in zip(movements, durs):
            sid = slug(f"{work_dir.name}-{mp3.stem}")
            groups.append((sid, [Segment(segment=sid, group=sid, duration=dur,
                                         extra={"path": str(mp3), "work": work_dir.name,
                                                "movement": mp3.stem})]))
    print(f"musopen: {n_works} works taken, {total / 3600:.2f} h of {args.budget_hours} h budget")
    return RATES["musopen"], [("dvd-", groups)], lambda seg, sr: ffmpeg_decode(Path(seg.extra["path"]), sr)


def adapt_twp(args) -> tuple[int, list[tuple[str, list]], object]:
    import pandas as pd

    if args.twp_root is None:
        sys.exit("ERROR: --twp-root <bids>/stimuli is required for twp-unpresented")
    reg = args.twp_root / "stimulus_registry" / "twp1000.tsv"
    media = args.twp_root / "twp1000"
    if not reg.exists():
        sys.exit(f"ERROR: {reg} missing (build_stimulus_registry.py writes it)")
    df = pd.read_csv(reg, sep="\t")
    voices = sorted(c[len("audio_file_"):] for c in df.columns if c.startswith("audio_file_"))
    plans = []
    for v in voices:
        groups = []
        for _, row in df.sort_values("itmno").iterrows():
            if row["presented_voice"] == v:
                continue  # presented pairs stay out: the fit corpus is the never-heard 3,000
            path = media / row[f"audio_file_{v}"]
            word = str(row["stimulus_id"])
            groups.append((word, [Segment(segment=slug(word), group=word, duration=media_duration(path),
                                          text=word, extra={"path": str(path), "voice": v,
                                                            "itmno": int(row["itmno"])})]))
        plans.append((f"{v}-", groups))
    return RATES["twp-unpresented"], plans, lambda seg, sr: ffmpeg_decode(Path(seg.extra["path"]), sr)


#: the fit root's splits (fit dev, D eval), staged together by default
CLOTHO_SPLITS = {"development": "dev", "evaluation": "eval"}
#: held-out splits, each staged alone (`--split`) into a HELDOUT root
CLOTHO_HELDOUT_SPLITS = {"validation": "val"}


def clotho_splits(args) -> dict[str, str]:
    """The splits one Clotho staging run covers: the fit root's pair, or one held-out split."""
    split = getattr(args, "split", None)
    if split is None:
        return CLOTHO_SPLITS
    if split not in CLOTHO_HELDOUT_SPLITS:
        sys.exit(f"ERROR: clotho --split is one of {sorted(CLOTHO_HELDOUT_SPLITS)} (held out); "
                 f"leave it out to stage {' + '.join(CLOTHO_SPLITS)}")
    return {split: CLOTHO_HELDOUT_SPLITS[split]}


def clotho_native(tag: str, file_name: str) -> str:
    """``<dev|eval|val>-`` + 10 hex of sha1(file_name).

    Slugged names collide (names that differ only in case or punctuation, e.g.
    a "Car Wash" and a "car_wash" file) and Freesound ``sound_id`` is "Not
    found" for some clips, so the exact file name is hashed instead.
    """
    return f"{tag}-{hashlib.sha1(file_name.encode('utf-8')).hexdigest()[:10]}"


def _clotho_rows(root: Path, kind: str, split: str) -> list[dict]:
    path = root / f"clotho_{kind}_{split}.csv"
    if not path.exists():
        sys.exit(f"ERROR: {path} missing — fetch.py clotho first")
    # errors="replace": one development metadata row carries a Latin-1 byte in
    # an uploader name; file names and captions are clean UTF-8.
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f))


def _clotho_clips(root: Path, splits: dict[str, str] = CLOTHO_SPLITS):
    """(split, tag, native, file_name, row) per kept clip; a non-development clip
    whose file name also ships in development is dropped, so it stays held out
    (development's metadata is read for that even when it is not staged)."""
    dev_names = {r["file_name"] for r in _clotho_rows(root, "metadata", "development")}
    for split, tag in splits.items():
        for r in _clotho_rows(root, "metadata", split):
            fn = r["file_name"]
            if tag != "dev" and fn in dev_names:
                print(f"  clotho: {fn!r} ships in development AND {split} — dropped from {tag}")
                continue
            yield split, tag, clotho_native(tag, fn), fn, r


def adapt_clotho(args) -> tuple[int, list[tuple[str, list]], object]:
    root = args.scratch_root / "clotho"
    splits = clotho_splits(args)
    plans: dict[str, list] = {tag: [] for tag in splits.values()}
    for split, tag, native, fn, r in _clotho_clips(root, splits):
        path = root / split / fn
        if not path.exists():
            sys.exit(f"ERROR: {path} listed in metadata but missing — re-run fetch.py clotho")
        plans[tag].append((native, [Segment(segment=native, group=native, duration=media_duration(path),
                                            extra={"path": str(path), "split": split, "file_name": fn,
                                                   "sound_id": r["sound_id"]})]))
    for tag, groups in plans.items():
        print(f"clotho {tag}: {len(groups)} clips")
    return RATES["clotho"], [(f"{t}-", g) for t, g in plans.items()], \
        lambda seg, sr: ffmpeg_decode(Path(seg.extra["path"]), sr)


AVCAPS_SPLITS = ("train", "val", "test")
# Human caption fields only; the GPT-4 syntheses are not observations.
AVCAPS_CAPTION_TYPES = {"audio_captions": "audio", "visual_captions": "visual",
                        "audio_visual_captions": "audio_visual"}


def _avcaps_captions(root: Path, split: str) -> dict:
    path = root / f"{split}_captions.json"
    if not path.exists():
        sys.exit(f"ERROR: {path} missing — fetch.py avcaps first")
    return json.loads(path.read_text())


def _avcaps_videos(root: Path, split: str) -> dict[str, Path]:
    vids = {p.stem: p for p in (root / f"{split}_videos").rglob("*.mp4")}
    caps = _avcaps_captions(root, split)
    keys = {Path(k).stem for k in caps}
    if keys != set(vids):
        sys.exit(f"ERROR: avcaps {split}: {len(set(vids) - keys)} videos without captions, "
                 f"{len(keys - set(vids))} captioned ids without a video")
    return dict(sorted(vids.items()))


def adapt_avcaps(args) -> tuple[int, list[tuple[str, list]], object]:
    root = args.scratch_root / "avcaps"
    plans = []
    for split in AVCAPS_SPLITS:
        videos = _avcaps_videos(root, split)
        groups = []
        for (native, path), dur in zip(videos.items(), probe_map(media_duration, videos.values())):
            groups.append((native, [Segment(segment=native, group=native, duration=dur,
                                            extra={"path": str(path), "split": split})]))
        print(f"avcaps {split}: {len(groups)} clips")
        plans.append((f"{split}-", groups))
    return RATES["avcaps"], plans, lambda seg, sr: ffmpeg_decode(Path(seg.extra["path"]), sr)


def adapt_giordano(args) -> tuple[int, list[tuple[str, list]], object]:
    """The 80 sounds as rated (``wav_orig``; the release's other copies are cut to 2 s)."""
    wavs = sorted((args.scratch_root / "giordano" / "data" / "giordano_stimuli" / "wav_orig").glob("*.wav"))
    if len(wavs) != 80:
        sys.exit(f"ERROR: giordano: {len(wavs)} of 80 sounds under data/giordano_stimuli/wav_orig (fetch.py giordano)")
    groups = []
    for w in wavs:
        stim, cat, kind, _ = w.stem.split("_")  # stimNNN_catCC_<ani|ina>_exempEE
        groups.append((stim, [Segment(segment=stim, group=stim, duration=media_duration(w),
                                      extra={"path": str(w), "file_name": w.name, "category": f"{cat}_{kind}"})]))
    return RATES["giordano"], [("", groups)], lambda seg, sr: sf_decode(seg.extra["path"], sr)


_ENVISOUNDS = re.compile(r"^(?P<category>.+)_(?P<n>\d\d)(?P<new>new)?_MONO$")


def adapt_envisounds(args) -> tuple[int, list[tuple[str, list]], object]:
    """53 categories x 10 sounds, ids ``<category>-<NN>`` as the ratings key them. The release's metadata
    table still names the 42 recordings later replaced (files ``..._NNnew_MONO.wav``), so the files are
    the list."""
    groups, grid = [], {}
    for w in sorted((args.scratch_root / "envisounds" / "audio_files").rglob("*.wav")):
        m = _ENVISOUNDS.match(w.stem)
        if m is None:
            sys.exit(f"ERROR: envisounds: {w.name} is not <category>_<NN>[new]_MONO.wav")
        grid.setdefault(m["category"], []).append(m["n"])
        native = f"{slug(m['category'])}-{m['n']}"
        groups.append((native, [Segment(segment=native, group=native, duration=media_duration(w),
                                        extra={"path": str(w), "file_name": w.name, "category": m["category"],
                                               "replaced": int(bool(m["new"]))})]))
    want = [f"{k:02d}" for k in range(1, 11)]
    bad = [c for c, n in grid.items() if sorted(n) != want]
    if len(grid) != 53 or bad:
        sys.exit(f"ERROR: envisounds: {len(grid)} categories (53 expected); not 01-10 in {bad[:3]}")
    return RATES["envisounds"], [("", groups)], lambda seg, sr: sf_decode(seg.extra["path"], sr)


def _song_describer_rows(args) -> list[dict]:
    return _read_csv(args.scratch_root / "song-describer" / "song_describer.csv")


def adapt_song_describer(args) -> tuple[int, list[tuple[str, list]], object]:
    """One unit per track: the released ~2-min excerpt its captions describe."""
    media = {}
    for m in sorted((args.scratch_root / "song-describer" / "audio").rglob("*.mp3")):
        media.setdefault(m.name.split(".")[0], []).append(m)
    tracks = sorted({r["track_id"] for r in _song_describer_rows(args)}, key=int)
    bad = [t for t in tracks if len(media.get(t, [])) != 1]
    if bad:
        sys.exit(f"ERROR: song-describer: {len(bad)} captioned tracks without exactly one audio file, e.g. {bad[:3]}")
    paths = [media[t][0] for t in tracks]
    groups = [(t, [Segment(segment=t, group=t, duration=d, extra={"path": str(m), "file_name": m.name})])
              for t, m, d in zip(tracks, paths, probe_map(media_duration, paths))]
    return RATES["song-describer"], [("", groups)], lambda seg, sr: ffmpeg_decode(Path(seg.extra["path"]), sr)


PSC_SOURCES = ("expresso", "ears")
PSC_SPLITS = ("dev", "holdout")
_PSC_SEGMENT = re.compile(r"^(?P<rec>.+)_channel(?P<ch>[12])_segment_(?P<a>[\d.]+)_(?P<b>[\d.]+)\.wav$")


def psc_native(source: str, split: str, rel: str) -> str:
    return f"{source}-{split}-{hashlib.sha1(rel.encode('utf-8')).hexdigest()[:10]}"


def _psc_rows(args):
    """(native, split, row) per Expresso / EARS utterance of ParaSpeechCaps dev + holdout."""
    import pandas as pd

    for split in PSC_SPLITS:
        table = args.scratch_root / "paraspeechcaps" / "data" / f"{split}-00000-of-00001.parquet"
        if not table.exists():
            sys.exit(f"ERROR: {table} missing — fetch.py paraspeechcaps first")
        df = pd.read_parquet(table, columns=["source", "relative_audio_path", "text_description", "speakerid"])
        for r in df[df.source.isin(PSC_SOURCES)].itertuples():
            yield psc_native(r.source, split, r.relative_audio_path), split, r


def psc_cut(source: str, rel: str) -> dict:
    """Where an utterance sits in the distributed audio: file (relative to its source's root), and for
    Expresso's VAD segments of the stereo conversations the channel and start / end in seconds."""
    m = _PSC_SEGMENT.match(rel) if source == "expresso" and "/conversational_vad_segmented/" in rel else None
    if m is None:
        return {"file": rel}
    return {"file": m["rec"].replace("/conversational_vad_segmented/", "/conversational/") + ".wav",
            "channel": int(m["ch"]) - 1, "start": float(m["a"]), "end": float(m["b"])}


def psc_decode(seg: Segment, sr: int) -> np.ndarray:
    import soundfile as sf

    if "start" not in seg.extra:
        return sf_decode(seg.extra["path"], sr)
    with sf.SoundFile(seg.extra["path"]) as f:
        a, b = (int(round(seg.extra[k] * f.samplerate)) for k in ("start", "end"))
        if b > f.frames + f.samplerate // 100 or f.channels != 2:
            sys.exit(f"ERROR: {seg.extra['path']}: {f.frames / f.samplerate:.2f} s, {f.channels} channel(s); "
                     f"cannot cut {seg.extra['start']}-{seg.extra['end']} s")
        f.seek(a)
        y = f.read(b - a, dtype="float32", always_2d=True)[:, seg.extra["channel"]]
        rate = f.samplerate
    buf = io.BytesIO()
    sf.write(buf, y, rate, format="WAV", subtype="FLOAT")
    return sf_decode(buf.getvalue(), sr)


def adapt_paraspeechcaps(args) -> tuple[int, list[tuple[str, list]], object]:
    root = args.scratch_root / "paraspeechcaps"
    plans: dict[str, list] = {}
    for native, split, r in _psc_rows(args):
        cut = psc_cut(r.source, r.relative_audio_path)
        path = root / r.source / cut.pop("file")
        if not path.exists():
            sys.exit(f"ERROR: {path} missing — re-run fetch.py paraspeechcaps")
        dur = cut["end"] - cut["start"] if cut else media_duration(path)
        plans.setdefault(f"{r.source}-{split}-", []).append((native, [Segment(
            segment=native, group=native, duration=dur,
            extra={"path": str(path), "split": f"{r.source}-{split}", "speaker": r.speakerid,
                   "file_name": r.relative_audio_path, **cut})]))
    return RATES["paraspeechcaps"], list(plans.items()), psc_decode


def adapt_vidor(args) -> tuple[int, list[tuple[str, list]], object]:
    """The soundtracks of a pinned draw (draw.py match: video_id, path), decoded as avcaps's are."""
    rows = sorted(_read_csv(args.draw_table), key=lambda r: r["video_id"])
    paths = [Path(r["path"]) for r in rows]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        sys.exit(f"ERROR: vidor: {len(missing)} drawn videos missing, e.g. {missing[0]}")
    groups = [(r["video_id"], [Segment(segment=r["video_id"], group=r["video_id"], duration=d,
                                       extra={"path": str(p), "split": "draw"})])
              for r, p, d in zip(rows, paths, probe_map(media_duration, paths))]
    return RATES["vidor"], [("", groups)], lambda seg, sr: ffmpeg_decode(Path(seg.extra["path"]), sr)


def copy_vidor_media(args) -> None:
    """The drawn videos under ``<media root>/vidor/`` (the paths a framing table keys on); refuses a
    directory holding any other video, since extract.py takes every video there as the draw."""
    import shutil

    rows = _read_csv(args.draw_table)
    dest = args.media_root / "vidor"
    dest.mkdir(parents=True, exist_ok=True)
    names = {Path(r["path"]).name for r in rows}
    extra = sorted(p.name for p in dest.iterdir() if p.name not in names and not p.name.endswith(".part"))
    if extra:
        sys.exit(f"ERROR: {dest} holds {len(extra)} files outside the draw, e.g. {extra[0]}")
    for r in rows:
        src, out = Path(r["path"]), dest / Path(r["path"]).name
        if out.exists() and out.stat().st_size == src.stat().st_size:
            continue
        tmp = out.with_name(out.name + ".part")
        shutil.copyfile(src, tmp)
        os.replace(tmp, out)
    print(f"vidor: {len(rows)} drawn videos under {dest}")


ADAPTERS = {"vidor": adapt_vidor, "giordano": adapt_giordano, "envisounds": adapt_envisounds, "song-describer": adapt_song_describer,
            "paraspeechcaps": adapt_paraspeechcaps, "librispeech": adapt_librispeech, "gigaspeech": adapt_gigaspeech, "fma": adapt_fma,
            "musopen": adapt_musopen, "twp-unpresented": adapt_twp, "clotho": adapt_clotho,
            "avcaps": adapt_avcaps}


# ---------------------------------------------------------------------------
# Frames (V input for clip corpora whose videos differ in size)
# ---------------------------------------------------------------------------
# viz2psy scores one video per call, so 2,061 short clips x the V battery would
# be ~29k model loads. Instead each clip's frames are written with viz2psy's own
# video sampler (`viz2psy.video.extract_frames`: t = k*hop, frame int(t*fps),
# BGR->RGB, blank/frozen guards) as lossless PNG, and the image path scores
# ~FRAME_UNIT of them per call. Checked against the video path on an AVCaps
# clip: llstat and gist identical, clip within 2e-7 (l-hub log, 2026-10-09).
# Each file is named by its own stimulus id, ``ext-avcaps-<clip>-t<ms:07d>``,
# so viz2psy's default (filename stem) id is the frame id.
#
# A unit never mixes frame sizes. Some viz2psy preprocessors keep aspect ratio
# (depth: a 640x360 frame -> 294x518, a 480x640 one -> 518x686), so a mixed
# batch cannot be stacked, and a model that pads a batch to its largest image
# would make one frame's output depend on its neighbours. Within one size every
# batch looks like the video path's (one clip, one size).
FRAME_UNIT = 1000
FRAME_FIELDS = ["stimulus_id", "clip_stimulus_id", "time", "path"]  # a frames table's columns


def frame_id(corpus: str, clip_native: str, t: float) -> str:
    return ext_id(corpus, f"{clip_native}-t{int(round(t * 1000)):07d}")


def plan_frame_units(clips: list[tuple[str, str, float]], per_unit: int = FRAME_UNIT,
                     hop: float = HOP) -> list[tuple[str, list[str]]]:
    """``clips`` = [(native, "<w>x<h>", duration)] -> [(unit_id, [native, ...])].

    Whole clips, grouped by frame size, about ``per_unit`` frames per unit;
    unit ids are ``<w>x<h>-<k:03d>``.
    """
    by_size: dict[str, list[tuple[str, float]]] = {}
    for native, size, dur in clips:
        by_size.setdefault(size, []).append((native, dur))
    units = []
    for size in sorted(by_size):
        cur, n, k = [], 0.0, 0
        for native, dur in by_size[size]:
            est = dur / hop + 1
            if cur and n + est > per_unit:
                units.append((f"{size}-{k:03d}", cur))
                cur, n, k = [], 0.0, k + 1
            cur.append(native)
            n += est
        if cur:
            units.append((f"{size}-{k:03d}", cur))
    return units


def _clip_frames(path: Path, clip_dir: Path, corpus: str, native: str, force: bool = False) -> list[dict]:
    """One clip's frames in ``clip_dir`` (its own directory, so units are just
    lists); ``frames.csv`` there is the done-marker. Returns the table rows."""
    import shutil
    import tempfile

    from viz2psy.video import extract_frames

    done = clip_dir / "frames.csv"
    if done.exists() and not force:
        with open(done, newline="") as f:
            return list(csv.DictReader(f))
    clip_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="frames_", dir=clip_dir) as tmp:
        frames = extract_frames(path, frame_interval=HOP, save_dir=Path(tmp), quiet=True, frame_format="png")
        rows = []
        for t, src in frames:
            sid = frame_id(corpus, native, t)
            dst = clip_dir / f"{sid}.png"
            shutil.move(str(src), dst)
            rows.append({"stimulus_id": sid, "clip_stimulus_id": ext_id(corpus, native),
                         "time": f"{t:.3f}", "path": str(dst)})
    if not rows:
        print(f"  WARNING: {path} yields no frames", flush=True)
    with _atomic_open(done) as f:
        w = csv.DictWriter(f, fieldnames=FRAME_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return rows


def stage_avcaps_frames(args) -> None:
    from viz2psy.video import get_video_info

    root = args.scratch_root / "avcaps"
    inputs = args.durable_root / "avcaps" / "inputs" / "frames"
    def probe(path: Path) -> tuple[str, float]:
        info = get_video_info(path)
        return f"{info['width']}x{info['height']}", media_duration(path)

    paths, plan_in = {}, []
    for split in AVCAPS_SPLITS:
        videos = _avcaps_videos(root, split)
        for (native, path), (size, dur) in zip(videos.items(), probe_map(probe, videos.values())):
            paths[native] = path
            plan_in.append((native, size, dur))
    units = plan_frame_units(plan_in)
    print(f"avcaps frames: {len(paths)} clips, {len({s for _, s, _ in plan_in})} frame sizes "
          f"-> {len(units)} units of <= ~{FRAME_UNIT} frames")
    if args.dry_run:
        return
    inputs.mkdir(parents=True, exist_ok=True)
    lo, hi = 0, len(units)
    if args.frame_units:  # "START:END" slice of unit indices, for array tasks
        a, _, b = args.frame_units.partition(":")
        lo, hi = int(a or 0), min(int(b or len(units)), len(units))
    manifest, empty = [], []
    for k, (uid, natives) in enumerate(units):
        if not lo <= k < hi:
            continue
        table = inputs / f"{uid}.csv"
        if table.exists() and not args.force:
            with open(table, newline="") as f:
                n_rows = sum(1 for _ in csv.DictReader(f))
        else:
            rows = []
            for native in natives:
                got = _clip_frames(paths[native], root / "frames" / native, "avcaps", native, force=args.force)
                rows += got
                if not got:
                    empty.append(native)
            with _atomic_open(table) as f:
                w = csv.DictWriter(f, fieldnames=FRAME_FIELDS)
                w.writeheader()
                w.writerows(rows)
            n_rows = len(rows)
        manifest.append({"unit": uid, "n_clips": len(natives), "n_frames": n_rows,
                         "first_clip": natives[0], "last_clip": natives[-1]})
        print(f"  {uid}: {n_rows} frames", flush=True)
    if empty:  # each holds an empty frames.csv, its done-marker: only --force decodes it again
        print(f"WARNING: {len(empty)} clip(s) yielded no frames and are marked done: {', '.join(empty)}. "
              "If the decode failure was transient, rerun those clips' units with --force")
    if (lo, hi) != (0, len(units)):
        print(f"staged units [{lo}, {hi}) of {len(units)}; run without --frame-units to write the manifest")
        return
    with _atomic_open(inputs.parent / "frames_units.csv") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    print(f"wrote {inputs.parent / 'frames_units.csv'} ({sum(m['n_frames'] for m in manifest)} frames)")


# ---------------------------------------------------------------------------
# Captions (word2psy input for captioned corpora)
# ---------------------------------------------------------------------------

def caption_drop_reason(text: str) -> str:
    """Why a human caption is not used, or "" to keep it.

    Any caption with an internal line break is dropped: in AVCaps these are a
    mix of LLM-style pastes ("Revised: ...", numbered lists, invented scenes)
    and two-line entries, and one declared rule is safer than judging each.
    """
    if not text.strip():
        return "empty"
    if "\n" in text.strip() or "\r" in text.strip():
        return "multi-line entry"
    return ""


def caption_rows(corpus: str, args) -> list[dict]:
    rows = []
    if corpus == "clotho":
        root = args.scratch_root / "clotho"
        splits = clotho_splits(args)
        kept = {(split, fn): native for split, _, native, fn, _ in _clotho_clips(root, splits)}
        for split in splits:
            for r in _clotho_rows(root, "captions", split):
                native = kept.get((split, r["file_name"]))
                if native is None:
                    continue
                for k in range(1, 6):
                    rows.append({"stimulus_id": ext_id("clotho", native), "split": split,
                                 "caption_type": "audio", "caption_idx": k - 1,
                                 "caption": r[f"caption_{k}"]})
    elif corpus == "avcaps":
        root = args.scratch_root / "avcaps"
        for split in AVCAPS_SPLITS:
            for key, entry in sorted(_avcaps_captions(root, split).items()):
                sid = ext_id("avcaps", Path(key).stem)
                for field_name, ctype in AVCAPS_CAPTION_TYPES.items():
                    for k, text in enumerate(entry.get(field_name, [])):
                        rows.append({"stimulus_id": sid, "split": split, "caption_type": ctype,
                                     "caption_idx": k, "caption": text})
    elif corpus == "song-describer":
        seen: dict[str, int] = {}
        for r in sorted(_song_describer_rows(args), key=lambda r: (int(r["track_id"]), int(r["caption_id"]))):
            k = seen[r["track_id"]] = seen.get(r["track_id"], -1) + 1
            rows.append({"stimulus_id": ext_id(corpus, r["track_id"]), "split": "all", "caption_type": "audio",
                         "caption_idx": k, "caption": r["caption"].strip(), "caption_id": r["caption_id"],
                         "is_valid_subset": r["is_valid_subset"]})
    elif corpus == "paraspeechcaps":
        for native, split, r in _psc_rows(args):
            for k, text in enumerate(r.text_description):
                rows.append({"stimulus_id": ext_id(corpus, native), "split": f"{r.source}-{split}",
                             "caption_type": "audio", "caption_idx": k, "caption": text.strip()})
    elif corpus == "coco":
        captions: dict[int, list[str]] = {}
        for split in ("train2017", "val2017"):
            anns = json.loads((args.coco_captions / f"captions_{split}.json").read_text())["annotations"]
            for a in sorted(anns, key=lambda a: a["id"]):
                captions.setdefault(a["image_id"], []).append(a["caption"])
        for r in coco_draw(args):
            i = int(r["coco_id"])
            if i not in captions:
                sys.exit(f"ERROR: coco image {i} has no caption under {args.coco_captions}")
            for k, text in enumerate(captions[i]):
                rows.append({"stimulus_id": ext_id("coco", f"{i:012d}"), "split": args.split,
                             "caption_type": "human", "caption_idx": k, "caption": text.strip()})
    elif corpus == "tvc":
        rows = tvc_rows(args)
    elif corpus == "semeval-2026":
        stories = {i: text for t in semeval_2026_triples(args) for i, text in t}
        rows = [{"stimulus_id": i, "split": args.split, "caption_type": "story", "caption_idx": 0, "caption": text}
                for i, text in stories.items()]
    elif corpus == "semeval-2022":
        used = {i for p in semeval_2022_pairs(args) for i in (p["a"], p["b"])}
        rows = [{"stimulus_id": ext_id(corpus, i), "split": "all", "caption_type": "article", "caption_idx": 0,
                 "caption": text} for i, text in sorted(semeval_2022_text(args).items()) if ext_id(corpus, i) in used]
    return rows


SEMEVAL_2022_TABLES = {"train": "semeval-2022_task8_train-data_batch.csv", "eval": "final_eval_data.csv"}


def semeval_2022_text(args) -> dict[str, str]:
    """``{article id: text}`` of the articles whose archived page gave a text (article_text.py)."""
    path = args.scratch_root / "semeval-2022" / "article_text.csv"
    if not path.is_file():
        sys.exit(f"ERROR: {path} missing: fetch.py semeval-2022 --articles, then article_text.py")
    csv.field_size_limit(1 << 27)
    with open(path, newline="", encoding="utf-8") as f:
        return {r["id"]: r["text"] for r in csv.DictReader(f) if r["outcome"] == "ok"}


def semeval_2022_pairs(args) -> list[dict]:
    """The English-English pairs with both texts, ``pair, split, a, b``. An article's id is the hash of its link, as
    in fetch.py (the ids inside a pair id are not unique)."""
    text = semeval_2022_text(args)
    out = []
    for split, name in SEMEVAL_2022_TABLES.items():
        with open(args.scratch_root / "semeval-2022" / name, newline="", encoding="utf-8") as f:
            pairs = [(r["pair_id"], [hashlib.sha1(r[k].encode("utf-8")).hexdigest()[:12] for k in ("link1", "link2")])
                     for r in csv.DictReader(f) if r["url1_lang"] == r["url2_lang"] == "en"]
        kept = [{"pair": p, "split": split, "a": ext_id("semeval-2022", a), "b": ext_id("semeval-2022", b)}
                for p, (a, b) in pairs if a in text and b in text]
        print(f"semeval-2022 {split}: {len(kept)} of {len(pairs)} en-en pairs have both texts")
        out += kept
    return out


SEMEVAL_2026_STORIES = ("anchor_text", "text_a", "text_b")


def semeval_2026_triples(args) -> list[list[tuple[str, str]]]:
    """(id, text) of each Track A triple's anchor, a and b. A story's id is a hash of its text, so one story has
    one id wherever it recurs, across triples and across splits. Only the story fields are read."""
    out, text_of = [], {}
    with open(args.scratch_root / "semeval-2026" / args.split / f"{args.split}_track_a.jsonl", encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            triple = []
            for k in SEMEVAL_2026_STORIES:
                text = " ".join(j[k].split())  # one line: a paragraph break is not a dropped caption here
                i = ext_id("semeval-2026", hashlib.sha1(text.encode("utf-8")).hexdigest()[:12])
                if not text or text_of.setdefault(i, text) != text:
                    sys.exit(f"ERROR: semeval-2026 {args.split}: an empty story, or two stories share the id {i}")
                triple.append((i, text))
            out.append(triple)
    return out


def write_semeval_2026_triples(args) -> None:
    rows = [{"triple": k, **{c: i for c, (i, _) in zip(("anchor", "a", "b"), t)}}
            for k, t in enumerate(semeval_2026_triples(args))]
    print(f"semeval-2026 {args.split}: {len(rows)} triples")
    if not args.dry_run:
        _write_csv(args.durable_root / "semeval-2026" / "inputs" / "triples.csv", rows, ["triple", "anchor", "a", "b"])


# CNeuroMod's friends runs cover seasons 1-6; the episodes outside a fit corpus's own are brain
# development data, so their captions stay out of the L fit.
TVC_BRAIN_SEASONS = range(1, 7)
_TVC_FRIENDS = re.compile(r"^friends_s(\d\d)e(\d\d)(?:-(\d\d))?$")


def tvc_episode(vid_name: str) -> str:
    """``friends_s09e23-24_seg02_clip_33`` -> ``friends_s09e23-24``; The Big Bang Theory's names carry
    no show (``s04e04_seg02_clip_12`` -> ``bbt_s04e04``)."""
    ep = vid_name.split("_seg")[0]
    return ep if "_" in ep else f"bbt_{ep}"


def tvc_held(episode: str, fit_episodes: set[str]) -> bool:
    """True for a friends season 1-6 episode outside ``fit_episodes`` (``s01e02``); a double episode is
    held unless both halves are fit episodes."""
    m = _TVC_FRIENDS.match(episode)
    if m is None:
        if episode.startswith("friends"):
            sys.exit(f"ERROR: tvc: cannot read the season and episode of {episode!r}")
        return False
    if int(m[1]) not in TVC_BRAIN_SEASONS:
        return False
    return any(f"s{m[1]}e{e}" not in fit_episodes for e in (m[2], m[3]) if e)


def tvc_rows(args) -> list[dict]:
    """TVC train captions keyed by episode: fits group their folds on ``stimulus_id``, and captions of one
    episode must not sit on both sides of a fold."""
    fit = set(args.friends_fit_episodes.read_text().split())
    if not fit or not all(re.fullmatch(r"s\d\de\d\d", e) for e in fit):
        sys.exit(f"ERROR: {args.friends_fit_episodes} must list episodes as s01e02, one per line")
    rows, held = [], {}
    with open(args.scratch_root / "tvc" / "data" / "tvc_train_release.jsonl", encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            ep = tvc_episode(j["vid_name"])
            if tvc_held(ep, fit):
                held[ep] = held.get(ep, 0) + len(j["descs"])
                continue
            for d in j["descs"]:
                rows.append({"stimulus_id": ext_id("tvc", slug(ep)), "split": "train", "caption_type": "caption",
                             "caption_idx": int(d["desc_id"]), "caption": d["desc"].strip(),
                             "vid_name": j["vid_name"], "onset": j["ts"][0], "offset": j["ts"][1], "kind": d["type"]})
    rows.sort(key=lambda r: (r["stimulus_id"], r["vid_name"], r["onset"], r["caption_idx"]))
    print(f"tvc: {len(rows)} captions of {len({r['stimulus_id'] for r in rows})} episodes; {sum(held.values())} "
          f"captions of {len(held)} friends episodes held out (seasons 1-6, not fit episodes)")
    return rows


# ---------------------------------------------------------------------------
# Stills
# ---------------------------------------------------------------------------

STILL_PX = 425  # NSD's image size: the V fit grain
STILL_UNIT = 1000
IMAGE_CORPORA = ("coco", "peterson", "things")
TEXT_CORPORA = ("tvc", "semeval-2022", "semeval-2026")
SEMEVAL_2026_SPLITS = ("dev", "test")
COCO_DRAWS = ("draw-1", "draw-2")
PETERSON_SETS = ("animals", "automobiles", "fruits", "furniture", "various", "vegetables")


def square_still(img: np.ndarray, px: int = STILL_PX) -> np.ndarray:
    """The central square of an RGB image, at ``px`` x ``px`` (cubic, no antialiasing filter)."""
    import cv2

    h, w = img.shape[:2]
    side = min(h, w)
    top, left = (h - side) // 2, (w - side) // 2
    img = img[top:top + side, left:left + side]
    return img if side == px else cv2.resize(img, (px, px), interpolation=cv2.INTER_CUBIC)


def coco_draw(args) -> list[dict]:
    rows = [r for r in _read_csv(args.draw_table) if r["draw"] == args.split]
    if not rows:
        sys.exit(f"ERROR: {args.draw_table} pins no {args.split}")
    return rows


def still_rows(corpus: str, args) -> list[dict]:
    """(stimulus_id, source file, split, expected size or None) per still, in unit order."""
    if corpus == "coco":
        return [{"stimulus_id": ext_id("coco", f"{int(r['coco_id']):012d}"), "split": args.split,
                 "source": str(args.scratch_root / "coco" / r["coco_split"] / f"{int(r['coco_id']):012d}.jpg"),
                 "wh": (int(r["width"]), int(r["height"]))} for r in coco_draw(args)]
    if corpus == "things":
        return things_still_rows(args)
    import zipfile

    root, rows = args.scratch_root / "peterson" / "images", []
    for name in PETERSON_SETS:
        with zipfile.ZipFile(root / f"{name}.zip") as z:  # the set is the zip: file names do not carry it
            members = sorted(m for m in z.namelist() if not m.endswith("/") and not m.startswith("__MACOSX/"))
        if len(members) != 120:
            sys.exit(f"ERROR: peterson {name}.zip lists {len(members)} images, expected 120")
        rows += [{"stimulus_id": ext_id("peterson", f"{name}-{slug(Path(m).stem)}"), "split": name,
                  "source": str(root / m), "wh": None} for m in members]
    return rows


#: THINGS reference images are named ``<concept>_01<letter>.jpg`` (b, s = substituted, n); one per concept.
THINGS_N_CONCEPTS = 1854
_THINGS_REF = re.compile(r"^(?P<concept>.+)_01[a-z]$")


def things_still_rows(args) -> list[dict]:
    """THINGS: one reference image per concept, in ``<scratch>/things/reference_images`` (media "manual":
    linked in by hand). The id is the concept (``ext-things-<concept>``), the key the triplets name."""
    root = args.scratch_root / "things" / "reference_images"
    files = sorted(p for p in root.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    rows, bad = [], []
    for p in files:
        m = _THINGS_REF.match(p.stem)
        if not m:
            bad.append(p.name)
            continue
        rows.append({"stimulus_id": ext_id("things", slug(m["concept"])), "split": "reference",
                     "source": str(p), "wh": None})
    if bad:
        sys.exit(f"ERROR: things: {len(bad)} file(s) not named <concept>_01<letter>, e.g. {bad[0]}")
    if len(rows) != THINGS_N_CONCEPTS:
        sys.exit(f"ERROR: things: {len(rows)} reference images in {root}, expected {THINGS_N_CONCEPTS}")
    return rows


def _write_still(row: dict, dest: Path, force: bool) -> None:
    from PIL import Image

    if dest.exists() and not force:
        return
    with Image.open(row["source"]) as im:
        if row["wh"] and im.size != row["wh"]:
            sys.exit(f"ERROR: {row['source']} is {im.size}, the draw table says {row['wh']}")
        img = np.asarray(im.convert("RGB"))
    tmp = dest.with_name(dest.name + ".part")
    Image.fromarray(square_still(img)).save(tmp, format="PNG")
    os.replace(tmp, dest)


def stage_stills(corpus: str, args) -> None:
    from concurrent.futures import ThreadPoolExecutor

    rows = still_rows(corpus, args)
    ids = [r["stimulus_id"] for r in rows]
    if len(set(ids)) != len(ids):
        sys.exit(f"ERROR: {corpus}: two stills share an id")
    missing = [r["source"] for r in rows if not Path(r["source"]).is_file()]
    if missing:
        sys.exit(f"ERROR: {corpus}: {len(missing)} of {len(rows)} images missing, e.g. {missing[0]} (fetch.py {corpus})")
    print(f"{corpus}: {len(rows)} stills in {-(-len(rows) // STILL_UNIT)} units at {STILL_PX} px")
    if args.dry_run:
        return
    out = args.scratch_root / corpus / f"stills{STILL_PX}"
    out.mkdir(parents=True, exist_ok=True)
    dests = [out / f"{i}.png" for i in ids]
    with ThreadPoolExecutor(max_workers=PROBE_WORKERS) as ex:
        list(ex.map(lambda rd: _write_still(rd[0], rd[1], args.force), zip(rows, dests)))
    inputs = args.durable_root / corpus / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    _write_csv(inputs / "images.csv",
               [{"unit": f"u{k // STILL_UNIT:03d}", "stimulus_id": r["stimulus_id"], "split": r["split"],
                 "path": str(d), "source": r["source"]} for k, (r, d) in enumerate(zip(rows, dests))],
               ["unit", "stimulus_id", "split", "path", "source"])
    print(f"wrote {inputs / 'images.csv'} ({len(rows)} stills)")


def write_captions(corpus: str, args) -> None:
    rows = caption_rows(corpus, args)
    if not rows:
        return
    keep = [r for r in rows if not caption_drop_reason(r["caption"])]
    drop = [{**r, "reason": caption_drop_reason(r["caption"])} for r in rows if caption_drop_reason(r["caption"])]
    inputs = args.durable_root / corpus / "inputs"
    if args.dry_run:
        print(f"{corpus}: {len(keep)} captions kept, {len(drop)} dropped (dry run; nothing written)")
        return
    inputs.mkdir(parents=True, exist_ok=True)
    for name, data, cols in (("captions.csv", keep, list(rows[0])),  # keep may be empty
                             ("captions_dropped.csv", drop, [*rows[0], "reason"])):
        with _atomic_open(inputs / name, encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(data)
    print(f"wrote {inputs / 'captions.csv'} ({len(keep)} captions; {len(drop)} dropped -> captions_dropped.csv)")


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def write_unit(corpus: str, unit: Unit, sr: int, decode, args) -> dict:
    import soundfile as sf

    sid = ext_id(corpus, unit.unit)
    media_dir = "items" if getattr(args, "per_item", False) else "recordings"  # never mix layouts' wavs
    wav = args.scratch_root / corpus / media_dir / f"{unit.unit}.wav"
    inputs = args.durable_root / corpus / "inputs"
    seg_csv = inputs / f"{unit.unit}_segments.csv"
    tr_csv = inputs / f"{unit.unit}_transcript.csv"
    has_text = any(s.text for s in unit.segments)
    row = {"unit": unit.unit, "stimulus_id": sid, "path": str(wav), "sr": sr,
           "duration_sec": round(unit.duration, 3), "n_segments": len(unit.segments),
           "audio_sec": round(sum(s.duration for s in unit.segments), 3)}
    if wav.exists() and seg_csv.exists() and (tr_csv.exists() or not has_text) and not args.force:
        return row
    wav.parent.mkdir(parents=True, exist_ok=True)
    inputs.mkdir(parents=True, exist_ok=True)
    buf = np.zeros(int(round(unit.duration * sr)), dtype=np.float32)
    for seg, onset in zip(unit.segments, unit.onsets):
        y = decode(seg, sr)
        i = int(round(onset * sr))
        n = min(len(y), len(buf) - i)
        buf[i:i + n] = y[:n]
    tmp = wav.with_suffix(".wav.part")
    sf.write(str(tmp), buf, sr, format="WAV", subtype="PCM_16")
    tmp.rename(wav)
    extra_keys = sorted({k for s in unit.segments for k in s.extra if k not in ("path", "bytes")})
    with _atomic_open(seg_csv) as f:
        w = csv.writer(f)
        w.writerow(["stimulus_id", "segment", "group", "onset", "offset", "duration", "text", *extra_keys])
        for seg, onset in zip(unit.segments, unit.onsets):
            w.writerow([sid, seg.segment, seg.group, f"{onset:.3f}", f"{onset + seg.duration:.3f}",
                        f"{seg.duration:.3f}", seg.text, *[seg.extra.get(k, "") for k in extra_keys]])
    if has_text:
        with _atomic_open(tr_csv) as f:
            w = csv.writer(f)
            w.writerow(["stimulus_id", "text", "onset", "offset"])
            for seg, onset in zip(unit.segments, unit.onsets):
                if seg.text:
                    w.writerow([sid, seg.text, f"{onset:.3f}", f"{onset + seg.duration:.3f}"])
    return row


def stage_recordings(corpus: str, args) -> list[dict]:
    layout = check_layout(corpus, args)
    sr, plans, decode = ADAPTERS[corpus](args)
    units: list[Unit] = []
    max_groups = getattr(args, "max_groups", None)
    for prefix, groups in plans:
        if max_groups:  # a pilot: the first N groups of each plan (per voice / genre / ...)
            groups = pilot_groups(groups, max_groups)
        if layout == "per-item":
            units.extend(item_units(groups, hop=HOP, gap=GAPS.get(corpus, GAP), unit_prefix=prefix))
        else:
            units.extend(item_units(groups, hop=HOP, gap=GAPS.get(corpus, GAP),
                                    unit_id=lambda g, p=prefix: recording_id(corpus, p, g)))
    audio_h = sum(s.duration for u in units for s in u.segments) / 3600
    print(f"{corpus}: {len(units)} units ({layout}), {sum(len(u.segments) for u in units)} segments, "
          f"{audio_h:.2f} h of audio, {sr} Hz")
    if args.dry_run:
        for u in units[:5]:
            print(f"  {u.unit}: {len(u.segments)} segments, {u.duration / 60:.1f} min")
        return []
    inputs = args.durable_root / corpus / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    (inputs / LAYOUT_FILE).write_text(json.dumps({
        "layout": layout, "hop": HOP, "gap_within_item": GAPS.get(corpus, GAP),
        "trailing_gap": 0.0, "media_dir": str(args.scratch_root / corpus / ("items" if layout == "per-item"
                                                                             else "recordings")),
        "max_groups": max_groups,
        "decided": "E5 re-extract per item, psytwill-space-next 2026-11-13" if layout == "per-item" else DECIDED},
        indent=1) + "\n")
    rows = []
    for k, u in enumerate(units, 1):
        rows.append(write_unit(corpus, u, sr, decode, args))
        if k % 25 == 0 or k == len(units):
            print(f"  {k}/{len(units)} units staged", flush=True)
    return rows


def stage_narratives(args) -> list[dict]:
    """Each story is already one unit; the wav is read in place (no copy)."""
    root = args.scratch_root / "narratives"
    stories = sorted(p for p in (root / "ds002345" / "stimuli").glob("*_audio.wav") if p.resolve().is_file())
    direct = root / "direct"  # files the annex could not verify, pulled by URL
    if direct.is_dir():
        have = {p.name for p in stories}
        stories += sorted(p for p in direct.glob("*_audio.wav") if p.name not in have)
    if not stories:
        sys.exit(f"ERROR: no story audio under {root} — fetch.py narratives first")
    inputs = args.durable_root / "narratives" / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    rows = []
    for wav in sorted(stories, key=lambda p: p.name):
        uid = slug(wav.name[:-len("_audio.wav")])
        sid = ext_id("narratives", uid)
        dur = media_duration(wav)
        import soundfile as sf

        sr = sf.info(str(wav)).samplerate
        seg_csv = inputs / f"{uid}_segments.csv"
        if not seg_csv.exists() or args.force:
            with _atomic_open(seg_csv) as f:
                w = csv.writer(f)
                w.writerow(["stimulus_id", "segment", "group", "onset", "offset", "duration", "text", "story"])
                w.writerow([sid, uid, uid, "0.000", f"{dur:.3f}", f"{dur:.3f}", "", uid])
        rows.append({"unit": uid, "stimulus_id": sid, "path": str(wav), "sr": sr,
                     "duration_sec": round(dur, 3), "n_segments": 1, "audio_sec": round(dur, 3)})
    print(f"narratives: {len(rows)} stories, {sum(r['audio_sec'] for r in rows) / 3600:.2f} h "
          "(transcript = the unit's Whisper output, as for CNeuroMod)")
    return rows


def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.rename(path)


def restage(corpus: str, args) -> list[dict]:
    """Re-stage the packed staging under ``--restage-from`` per recording (see the module doc)."""
    import soundfile as sf

    old = args.restage_from
    have = staged_layout(corpus, old)
    if have != "packed":
        sys.exit(f"ERROR: {old / corpus / 'inputs'} is staged {have or 'nothing'}; --restage-from reads a packed root")
    if old.resolve() == args.durable_root.resolve():
        sys.exit("ERROR: --restage-from and --durable-root are the same root")
    if staged_layout(corpus, args.durable_root) is not None:
        sys.exit(f"ERROR: {args.durable_root / corpus / 'inputs'} is already staged; re-stage into a fresh root")
    if (old / HELDOUT_MARKER).is_file() != (args.durable_root / HELDOUT_MARKER).is_file():
        sys.exit(f"ERROR: {old} and {args.durable_root} disagree on the {HELDOUT_MARKER} marker; a held-out "
                 "staging re-stages only into a held-out root, and a fit staging never into one")
    old_in, new_in = old / corpus / "inputs", args.durable_root / corpus / "inputs"
    gap = GAPS.get(corpus, GAP)
    units = _read_csv(old_in / "units.csv")
    plan = []
    for u in units:
        segs = _read_csv(old_in / f"{u['unit']}_segments.csv")
        pre = packed_prefix(u["unit"])
        try:
            pieces = split_recordings(u["unit"], segs, unit_id=lambda g, p=pre: recording_id(corpus, p, g),
                                      old_duration=float(u["duration_sec"]), hop=HOP, gap=gap,
                                      keep_single=corpus not in CLIP_ID_CORPORA)
        except ValueError as exc:
            sys.exit(f"ERROR: {corpus}: {exc}")
        plan.append((u, segs, pieces))
    n_new = sum(len(p) for _, _, p in plan)
    n_split = sum(1 for _, _, p in plan if not p[0].unchanged)
    ids = [pc.new_unit for _, _, p in plan for pc in p]
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        sys.exit(f"ERROR: {corpus}: {len(dup)} recording(s) occur in more than one packed unit (e.g. {dup[0]})")
    print(f"{corpus}: {len(units)} packed units -> {n_new} per-recording units "
          f"({n_split} split, {len(units) - n_split} unchanged)")
    if args.dry_run:
        for u, _, p in plan[:5]:
            print(f"  {u['unit']} -> " + ", ".join(f"{pc.new_unit}@{pc.shift:g}" for pc in p[:4])
                  + (" ..." if len(p) > 4 else ""))
        return []
    new_in.mkdir(parents=True, exist_ok=True)
    rows, mrows = [], []
    for u, segs, pieces in plan:
        old_sid = u["stimulus_id"]
        tr_old = old_in / f"{u['unit']}_transcript.csv"
        tr_rows = _read_csv(tr_old) if tr_old.exists() else []
        for pc in pieces:
            sid = ext_id(corpus, pc.new_unit)
            mrows.append({"new_unit": pc.new_unit, "new_stimulus_id": sid, "old_unit": u["unit"],
                          "old_stimulus_id": old_sid, "group": pc.group, "shift_sec": f"{pc.shift:.3f}",
                          "duration_sec": f"{pc.duration:.3f}", "n_segments": len(pc.segments),
                          "unchanged": str(pc.unchanged).lower()})
            seg_new, tr_new = new_in / f"{pc.new_unit}_segments.csv", new_in / f"{pc.new_unit}_transcript.csv"
            if pc.unchanged:
                if not seg_new.exists() or args.force:
                    _write_csv(seg_new, segs, list(segs[0]))
                if tr_rows and (not tr_new.exists() or args.force):
                    _write_csv(tr_new, tr_rows, list(tr_rows[0]))
                rows.append({**u, "sr": int(u["sr"]), "duration_sec": float(u["duration_sec"]),
                             "n_segments": int(u["n_segments"]), "audio_sec": float(u["audio_sec"])})
                continue
            wav_old = Path(u["path"])
            sr = int(u["sr"])
            wav_new = args.scratch_root / corpus / "recordings" / f"{pc.new_unit}.wav"
            if not wav_new.exists() or args.force:
                if not wav_old.exists():
                    sys.exit(f"ERROR: packed wav {wav_old} is missing (scratch purge?); re-stage the packed "
                             "root from its sources first, or stage this corpus per recording from scratch")
                a, n = int(round(pc.shift * sr)), int(round(pc.duration * sr))
                y, file_sr = sf.read(str(wav_old), start=a, stop=a + n, dtype="int16", always_2d=False)
                if file_sr != sr:
                    sys.exit(f"ERROR: {wav_old} is {file_sr} Hz, its manifest says {sr}")
                if len(y) < n:  # the packed unit's last recording can end at the file's end
                    y = np.concatenate([y, np.zeros(n - len(y), dtype=y.dtype)])
                wav_new.parent.mkdir(parents=True, exist_ok=True)
                tmp = wav_new.with_suffix(".wav.part")
                sf.write(str(tmp), y, sr, format="WAV", subtype="PCM_16")
                tmp.rename(wav_new)
            mine = set(pc.segments)
            seg_rows = []
            for r in segs:
                if str(r["group"]) == pc.group and r["segment"] in mine:  # names may repeat across groups
                    on, off = float(r["onset"]) - pc.shift, float(r["offset"]) - pc.shift
                    seg_rows.append({**r, "stimulus_id": sid, "onset": f"{on:.3f}", "offset": f"{off:.3f}"})
            _write_csv(seg_new, seg_rows, list(segs[0]))
            lo, hi = pc.shift, pc.shift + pc.duration
            mine_tr = [{**r, "stimulus_id": sid, "onset": f"{float(r['onset']) - lo:.3f}",
                        "offset": f"{float(r['offset']) - lo:.3f}"}
                       for r in tr_rows if lo - 1e-6 <= float(r["onset"]) < hi - 1e-6]
            if mine_tr:
                _write_csv(tr_new, mine_tr, list(tr_rows[0]))
            rows.append({"unit": pc.new_unit, "stimulus_id": sid, "path": str(wav_new), "sr": sr,
                         "duration_sec": round(pc.duration, 3), "n_segments": len(pc.segments),
                         "audio_sec": round(sum(float(r["duration"]) for r in seg_rows), 3)})
    _write_csv(new_in / RECORDING_MAP, mrows, list(mrows[0]))
    # keyed by clip id, unchanged by the re-stage. Copied through a .part file and before the
    # layout record, which makes a rerun refuse: a copy cut short is redone, never kept.
    for name in ("captions.csv", "captions_dropped.csv"):
        if (old_in / name).exists() and not (new_in / name).exists():
            tmp = new_in / (name + ".part")
            tmp.write_bytes((old_in / name).read_bytes())
            tmp.replace(new_in / name)
    (new_in / LAYOUT_FILE).write_text(json.dumps({
        "layout": "per-recording", "hop": HOP, "gap_within_item": gap, "trailing_gap": 0.0,
        "media_dir": str(args.scratch_root / corpus / "recordings"),
        "restaged_from": str((old / corpus).resolve()), "recording_map": RECORDING_MAP,
        "note": "units holding one recording are kept as they are (same id, wav, tables, trailing gap)",
        "decided": DECIDED}, indent=1) + "\n")
    print(f"wrote {new_in / RECORDING_MAP} ({len(mrows)} rows)")
    return rows


def write_manifest(corpus: str, rows: list[dict], args) -> None:
    out = args.durable_root / corpus / "inputs" / "units.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with _atomic_open(out) as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} units, {sum(r['audio_sec'] for r in rows) / 3600:.2f} h audio)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus", choices=sorted([*ADAPTERS, "narratives", *IMAGE_CORPORA, *TEXT_CORPORA]))
    ap.add_argument("--durable-root", default=os.environ.get("PSYTWILL_FITCORPUS_DURABLE"))
    ap.add_argument("--scratch-root", default=os.environ.get("PSYTWILL_FITCORPUS_SCRATCH"))
    ap.add_argument("--twp-root", default=None, help="<bids>/stimuli (twp-unpresented only)")
    ap.add_argument("--split", choices=[*LIBRISPEECH_SPLITS, *CLOTHO_HELDOUT_SPLITS, *COCO_DRAWS, *SEMEVAL_2026_SPLITS],
                    default=None,
                    help=f"librispeech: the subset (default {LIBRISPEECH_FIT_SPLIT}); clotho: one held-out "
                         f"split (default {' + '.join(CLOTHO_SPLITS)}). A held-out split needs a durable "
                         f"root holding a {HELDOUT_MARKER} file")
    ap.add_argument("--draw-table", type=Path, default=None, help="the pinned draw: coco (draw.py coco), vidor (draw.py match)")
    ap.add_argument("--media-root", type=Path, default=None,
                    help="vidor: also copy the drawn videos to <media root>/vidor")
    ap.add_argument("--coco-captions", type=Path, default=None,
                    help="coco: directory of captions_{train,val}2017.json (fetch.py coco-captions)")
    ap.add_argument("--friends-fit-episodes", type=Path, default=None,
                    help="tvc: the friends fit corpus's episodes (s01e02, one per line); captions of its other "
                         "season 1-6 episodes are held out")
    ap.add_argument("--restage-from", default=None, metavar="OLD_DURABLE",
                    help="re-stage the packed staging of this corpus under OLD_DURABLE one unit per recording, "
                         "into --durable-root / --scratch-root (fresh roots); writes recording_map.csv")
    ap.add_argument("--budget-hours", type=float, default=40.0, help="gigaspeech / musopen: hours of audio to take (whole episodes / works)")
    ap.add_argument("--per-genre", type=int, default=250, help="fma: clips per top genre (seeded draw)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="rewrite units that already exist")
    ap.add_argument("--max-groups", type=int, default=None, metavar="N",
                    help="pilot: stage only the first N groups of each plan (per voice, genre, ...)")
    ap.add_argument("--per-item", action="store_true",
                    help=f"one unit per item, no packing ({', '.join(PER_ITEM_CORPORA)}; E5 're-extract per "
                         "item'); into a durable root not already staged packed")
    ap.add_argument("--dry-run", action="store_true", help="plan and report; write nothing")
    ap.add_argument("--frames", action="store_true",
                    help="avcaps: write V frames (PNG) + frame tables instead of audio units")
    ap.add_argument("--frame-units", default=None, metavar="START:END",
                    help="avcaps --frames: stage only these unit indices (array tasks); no manifest")
    ap.add_argument("--captions-only", action="store_true",
                    help="clotho / avcaps: write captions.csv and stop (no audio units)")
    args = ap.parse_args()
    for name in ("durable_root", "scratch_root"):
        v = getattr(args, name)
        if not v:
            sys.exit(f"ERROR: --{name.replace('_', '-')} not given and its env var is unset")
        setattr(args, name, Path(v))
    if args.twp_root:
        args.twp_root = Path(args.twp_root)
    if args.split is not None:
        allowed = {"librispeech": LIBRISPEECH_SPLITS, "clotho": tuple(CLOTHO_HELDOUT_SPLITS),
                   "coco": COCO_DRAWS, "semeval-2026": SEMEVAL_2026_SPLITS}.get(args.corpus, ())
        if args.split not in allowed:
            sys.exit(f"ERROR: --split {args.split} does not apply to {args.corpus}")
    needs = {"coco": ("split", "draw_table", "coco_captions"), "tvc": ("friends_fit_episodes",),
             "vidor": ("draw_table",), "semeval-2026": ("split",)}
    for name in needs.get(args.corpus, ()):
        if getattr(args, name) is None:
            sys.exit(f"ERROR: {args.corpus} needs --{name.replace('_', '-')}")
    if args.corpus == "librispeech" and args.split is None:
        args.split = LIBRISPEECH_FIT_SPLIT
    if not args.restage_from:  # restage checks both roots' markers agree, whatever the split
        check_heldout_root(args.corpus, args.split, args.durable_root)
    if args.frames:
        if args.corpus != "avcaps":
            sys.exit("ERROR: --frames is implemented for avcaps only")
        stage_avcaps_frames(args)
        return 0
    if args.restage_from:
        if args.corpus not in ADAPTERS:
            sys.exit(f"ERROR: --restage-from re-stages a packed audio corpus; {args.corpus} never was one")
        args.restage_from = Path(args.restage_from)
        rows = restage(args.corpus, args)
        if rows:
            write_manifest(args.corpus, rows, args)
        return 0
    if args.corpus in ("clotho", "avcaps", "song-describer", "paraspeechcaps", "coco", *TEXT_CORPORA):
        write_captions(args.corpus, args)
        if args.corpus == "semeval-2026":
            write_semeval_2026_triples(args)
        if args.corpus == "semeval-2022" and not args.dry_run:
            _write_csv(args.durable_root / "semeval-2022" / "inputs" / "pairs.csv", semeval_2022_pairs(args),
                       ["pair", "split", "a", "b"])
        if args.captions_only or args.corpus in TEXT_CORPORA:
            return 0
    if args.corpus in IMAGE_CORPORA:
        stage_stills(args.corpus, args)
        return 0
    if args.corpus == "vidor" and args.media_root and not args.dry_run:
        copy_vidor_media(args)
    rows = stage_narratives(args) if args.corpus == "narratives" else stage_recordings(args.corpus, args)
    if rows and not args.dry_run:
        write_manifest(args.corpus, rows, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
