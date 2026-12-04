#!/usr/bin/env python3
"""Idempotent fetchers for psytwill-space fit corpora.

One verb per corpus registered in ``psytwill.fitcorpus.CORPORA``. Scripted
downloads exist for the tier-(a) corpora that need no auth or external
tooling; the rest print their documented acquisition procedure and exit
non-zero (auth-gated and tier-(b) acquisitions are deliberate manual steps).

Destinations are explicit — nothing site-specific is hard-coded:

- durable root (small, redistributable artifacts, e.g. COCO captions):
  ``--durable-root`` or ``$PSYTWILL_FITCORPUS_DURABLE``
- scratch root (bulk raw media, re-downloadable by construction):
  ``--scratch-root`` or ``$PSYTWILL_FITCORPUS_SCRATCH``

Every fetched corpus directory gets a ``MANIFEST.sha256``; a rerun verifies
it and skips the download, so fetches are safe to re-issue. Scratch is never
the sole copy of anything not re-downloadable.

Usage:
    fetch.py --list
    fetch.py coco-captions --durable-root /path/to/fit-corpora
    fetch.py librispeech --subset train-clean-100 --scratch-root /path/...
    fetch.py fma | musopen | gigaspeech | narratives --scratch-root /path/...
    fetch.py clotho [--clotho-splits development,evaluation] --scratch-root /path/...
    fetch.py avcaps --scratch-root /path/...
    fetch.py blender --media-root /path/to/fit-corpus-media

After fetching, short-file corpora are packed into units by stage.py.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import shutil
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

MANIFEST = "MANIFEST.sha256"
TIMEOUT = 120  # seconds a stalled connection may sit silent before it is dropped and retried
# What a dropped or garbled transfer raises (an HTTP error is a URLError).
TRANSFER_ERRORS = (urllib.error.URLError, ConnectionError, TimeoutError, ssl.SSLError,
                   http.client.HTTPException)

COCO_ANNOTATIONS_URL = (
    "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
)
COCO_CAPTION_MEMBERS = (
    "annotations/captions_train2017.json",
    "annotations/captions_val2017.json",
)

LIBRISPEECH_URL = "https://www.openslr.org/resources/12/{subset}.tar.gz"
FMA_URLS = {
    "fma_small.zip": "https://os.unil.cloud.switch.ch/fma/fma_small.zip",
    "fma_metadata.zip": "https://os.unil.cloud.switch.ch/fma/fma_metadata.zip",
}
FMA_METADATA_MEMBERS = ("fma_metadata/tracks.csv", "fma_metadata/genres.csv", "fma_metadata/README.txt")
MUSOPEN_URL = "https://archive.org/download/musopen-dvd/Musopen-DVD.zip"  # PD compilation, 2012
GIGASPEECH_REPO = "speechcolab/gigaspeech"  # HF-gated; parquet-data/s/ = the S subset with audio
NARRATIVES_GIT = "https://github.com/OpenNeuroDatasets/ds002345.git"
# Zenodo-hosted corpora: files are listed (with md5) from the record API, so
# a changed or truncated file fails loudly instead of being staged.
ZENODO_API = "https://zenodo.org/api/records/{record}"
CLOTHO_RECORD = 4783391  # Clotho v2.1 (Drossos et al.); captions are non-commercial, audio per-clip Freesound CC
CLOTHO_SPLITS = ("development", "validation", "evaluation")
CLOTHO_DEFAULT_SPLITS = ("development", "evaluation")  # l-hub: fit on dev, gate on eval (DECIDED 2026-10-09)
AVCAPS_RECORD = 14536325  # AVCaps (Sudarsanam et al. 2025, OJSP); VidOR-derived MP4 + modality-specific captions
AVCAPS_SPLITS = ("train", "val", "test")
# Same bytes on the authors' Hugging Face copy, served from a CDN (~14 MB/s
# vs Zenodo's ~0.1-1 MB/s per connection). Downloaded from here, verified
# against the Zenodo record's md5 and size, so Zenodo stays the reference.
AVCAPS_MIRROR = "https://huggingface.co/datasets/TUT-ARG/AVCaps/resolve/main/{key}"
# Blender open movies (CC-BY; Elephants Dream CC-BY 2.5, the rest CC-BY 3.0).
# Only films Blender serves as free official single files: every later open
# movie's master needs a Blender Studio login (checked 2026-11-09), and
# Cosmos Laundromat's "free" link redirects to a 403. native id ->
# (url, expected bytes, how the file arrives). Sizes are the server's
# Content-Length on 2026-11-09: a changed file is a loud error, not a new
# corpus. Files land in <media root>/blender/<native><ext>, the paths the
# framing table keys on, so they live on durable storage, not scratch.
BLENDER_FILMS = {
    "big-buck-bunny": ("https://download.blender.org/peach/bigbuckbunny_movies/"
                       "big_buck_bunny_1080p_h264.mov.zip", 725_106_348, "zip"),
    "sintel": ("https://download.blender.org/durian/movies/Sintel.2010.1080p.mkv",
               1_180_090_590, "file"),
    "caminandes-2": ("https://download.blender.org/demo/movies/caminandes_gran_dillama.mp4.zip",
                     125_632_282, "zip"),
    "elephants-dream": ("https://download.blender.org/ED/elephantsdream-1024-h264-st-aac.mov",
                        326_632_467, "file"),
}
BLENDER_VIDEO_SUFFIXES = (".mov", ".mkv", ".mp4")
LIBRISPEECH_SUBSETS = (
    "dev-clean",
    "dev-other",
    "test-clean",
    "test-other",
    "train-clean-100",
    "train-clean-360",
)

# Corpora whose acquisition is documented, not scripted. Keep reasons loud:
# a silent stub would read as "not yet implemented" instead of "on purpose".
MANUAL = {
    "peoples-speech": (
        "HuggingFace (MLCommons/peoples_speech, CC-BY subset only). Same "
        "HF_TOKEN route as gigaspeech; same open corpus decision."
    ),
    "jamendo": (
        "MTG-Jamendo ships per-split tarballs via its own downloader "
        "(mtg/mtg-jamendo-dataset). Music-arm inclusion is an open "
        "decision — do not fetch before it is made."
    ),
    "friends": (
        "Tier (b): commercial media via the CNeuroMod data agreement plus "
        "lawfully obtained copies; their repos regenerate the stimulus "
        "derivatives. Manual procedure, never redistributed, scratch only."
    ),
    "movie10": (
        "Tier (b): same procedure as friends (CNeuroMod movie10)."
    ),
    "nsd": "Already local: read the NSD stimuli hdf5 in place; nothing to fetch.",
    "twp-unpresented": "Already local beside the mmmdata stimuli; nothing to fetch.",
    "things": (
        "CNeuroMod-THINGS release (images + CC0 betas); fetched by the "
        "validation leg, not as a fit corpus."
    ),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_manifest(corpus_dir: Path, files: list[Path], carried: dict[str, str] | None = None) -> None:
    """Hash ``files`` into the manifest; ``carried`` ({relative path: sha256}) are earlier
    entries copied through with the digest they were recorded with, never re-hashed."""
    entries = {p.relative_to(corpus_dir).as_posix(): sha256(p) for p in files}
    for rel, digest in (carried or {}).items():
        entries.setdefault(rel, digest)
    lines = [f"{digest}  {rel}" for rel, digest in sorted(entries.items(), key=lambda e: Path(e[0]))]
    (corpus_dir / MANIFEST).write_text("\n".join(lines) + "\n")


def _manifest_entries(corpus_dir: Path) -> list[tuple[str, str]]:
    """(sha256, relative path) per non-blank manifest line; [] when there is no manifest."""
    manifest = corpus_dir / MANIFEST
    if not manifest.exists():
        return []
    out = []
    for line in manifest.read_text().splitlines():
        digest, _, rel = line.strip().partition("  ")
        if digest:
            out.append((digest, rel))
    return out


def manifest_ok(corpus_dir: Path) -> bool:
    entries = _manifest_entries(corpus_dir)
    if not entries:  # no manifest, or one that lists nothing, vouches for nothing
        return False
    for digest, rel in entries:
        path = corpus_dir / rel
        if not rel or not path.is_file() or sha256(path) != digest:
            return False
    return True


def download(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"present {dest}")
        return
    print(f"fetching {url} -> {dest}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=TIMEOUT) as r, tmp.open("wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
        expected = r.headers.get("Content-Length")
    got = tmp.stat().st_size
    if expected is not None and got != int(expected):
        tmp.unlink()  # a connection closed early reads as a clean end of file
        raise SystemExit(f"{url}: got {got} of {expected} bytes (connection closed early); rerun to fetch again")
    tmp.rename(dest)


def fetch_coco_captions(durable_root: Path) -> Path:
    corpus_dir = durable_root / "coco-captions"
    if manifest_ok(corpus_dir):
        print(f"coco-captions already present and verified at {corpus_dir}")
        return corpus_dir
    corpus_dir.mkdir(parents=True, exist_ok=True)
    zip_path = corpus_dir / "annotations_trainval2017.zip"
    if not zip_path.exists():
        download(COCO_ANNOTATIONS_URL, zip_path)
    kept = []
    with zipfile.ZipFile(zip_path) as z:
        for member in COCO_CAPTION_MEMBERS:
            out = corpus_dir / Path(member).name
            with z.open(member) as src, out.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            kept.append(out)
    zip_path.unlink()  # instances/keypoints not needed; the zip re-downloads
    write_manifest(corpus_dir, kept)
    print(f"coco-captions ready: {[p.name for p in kept]} in {corpus_dir}")
    return corpus_dir


def fetch_librispeech(scratch_root: Path, subset: str) -> Path:
    if subset not in LIBRISPEECH_SUBSETS:
        raise SystemExit(
            f"unknown librispeech subset {subset!r}; "
            f"choose from {LIBRISPEECH_SUBSETS}"
        )
    corpus_dir = scratch_root / "librispeech" / subset
    if manifest_ok(corpus_dir):
        print(f"librispeech/{subset} already present and verified")
        return corpus_dir
    corpus_dir.mkdir(parents=True, exist_ok=True)
    tar_path = corpus_dir / f"{subset}.tar.gz"
    download(LIBRISPEECH_URL.format(subset=subset), tar_path)
    write_manifest(corpus_dir, [tar_path])
    print(
        f"librispeech/{subset} tarball staged at {tar_path}; "
        "extraction happens at adapt time"
    )
    return corpus_dir


def _unzip(zip_path: Path, dest: Path, members=None, skip_prefixes=("__MACOSX/",)) -> int:
    """Extract (idempotently: existing files are kept) and count members written."""
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for member in (members or z.namelist()):
            if member.endswith("/") or any(member.startswith(p) for p in skip_prefixes) \
                    or Path(member).name == ".DS_Store":
                continue
            out = dest / member
            if not out.resolve().is_relative_to(dest.resolve()):
                raise SystemExit(f"{zip_path.name}: member {member!r} would extract outside {dest}")
            if out.exists():
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.name + ".part")  # an interrupted member is not taken as extracted
            with z.open(member) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            tmp.replace(out)
            n += 1
    return n


def fetch_fma(scratch_root: Path) -> Path:
    corpus_dir = scratch_root / "fma"
    if manifest_ok(corpus_dir) and (corpus_dir / "fma_small").is_dir():
        print(f"fma already present and verified at {corpus_dir}")
        return corpus_dir
    corpus_dir.mkdir(parents=True, exist_ok=True)
    zips = []
    for name, url in FMA_URLS.items():
        download(url, corpus_dir / name)
        zips.append(corpus_dir / name)
    n = _unzip(corpus_dir / "fma_small.zip", corpus_dir)
    n += _unzip(corpus_dir / "fma_metadata.zip", corpus_dir, members=FMA_METADATA_MEMBERS)
    write_manifest(corpus_dir, zips)
    print(f"fma ready: {n} files extracted under {corpus_dir} (fma_small + tracks.csv)")
    return corpus_dir


def fetch_musopen(scratch_root: Path) -> Path:
    corpus_dir = scratch_root / "musopen"
    if manifest_ok(corpus_dir) and (corpus_dir / "Musopen DVD").is_dir():
        print(f"musopen already present and verified at {corpus_dir}")
        return corpus_dir
    corpus_dir.mkdir(parents=True, exist_ok=True)
    zip_path = corpus_dir / "Musopen-DVD.zip"
    download(MUSOPEN_URL, zip_path)
    n = _unzip(zip_path, corpus_dir)
    write_manifest(corpus_dir, [zip_path])
    print(f"musopen ready: {n} files extracted under {corpus_dir}")
    return corpus_dir


def fetch_gigaspeech(scratch_root: Path) -> Path:
    """The S subset as HF parquet shards (audio bytes + metadata in one table).

    Needs the gated license accepted on the Hub and a token the hub client
    can find ($HF_TOKEN or the cached login). Podcast selection and packing
    happen in stage.py; this pulls the whole subset so the draw is
    reproducible from the shards.
    """
    from huggingface_hub import HfApi, hf_hub_download

    corpus_dir = scratch_root / "gigaspeech"
    if manifest_ok(corpus_dir):
        print(f"gigaspeech already present and verified at {corpus_dir}")
        return corpus_dir
    corpus_dir.mkdir(parents=True, exist_ok=True)
    info = HfApi().dataset_info(GIGASPEECH_REPO)
    shards = sorted(s.rfilename for s in info.siblings if s.rfilename.startswith("parquet-data/s/train-"))
    if not shards:
        raise SystemExit("gigaspeech: no parquet-data/s/train-* shards listed — dataset layout changed?")
    files = []
    for rel in shards:
        p = hf_hub_download(GIGASPEECH_REPO, rel, repo_type="dataset", local_dir=corpus_dir)
        files.append(Path(p))
        print(f"  {rel}")
    write_manifest(corpus_dir, files)
    print(f"gigaspeech ready: {len(files)} S-subset shards under {corpus_dir}")
    return corpus_dir


def fetch_narratives(scratch_root: Path) -> Path:
    """OpenNeuro ds002345 stimuli via datalad, with a direct-URL fallback.

    Some annexed stimuli fail datalad's content verification from the
    public S3 copy; those are pulled by their recorded URL into
    ``narratives/direct/`` and stage.py reads them from there.
    """
    import json
    import subprocess

    if shutil.which("datalad") is None or shutil.which("git-annex") is None:
        raise SystemExit("narratives: datalad and git-annex must be on PATH (a shared env carries them)")
    corpus_dir = scratch_root / "narratives"
    ds = corpus_dir / "ds002345"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    if not ds.is_dir():
        subprocess.run(["datalad", "clone", NARRATIVES_GIT, str(ds)], check=True)
    subprocess.run(["datalad", "get", "-J", "1", "stimuli"], cwd=ds, check=False)
    stories = sorted((ds / "stimuli").glob("*_audio.wav"))
    missing = [p for p in stories if not p.resolve().exists()]
    direct = corpus_dir / "direct"
    for p in missing:
        out = direct / p.name
        if out.exists():
            continue
        r = subprocess.run(["git", "annex", "whereis", "--json", str(p.relative_to(ds))],
                           cwd=ds, capture_output=True, text=True, check=True)
        lines = r.stdout.splitlines()
        urls = [u for w in (json.loads(lines[0]).get("whereis", []) if lines else [])
                for u in w.get("urls", [])]
        if not urls:
            print(f"  {p.name}: no URL recorded — left missing")
            continue
        direct.mkdir(parents=True, exist_ok=True)
        download(urls[0], out)
    n_ok = len(stories) - len(missing) + sum((direct / p.name).exists() for p in missing)
    print(f"narratives: {n_ok}/{len(stories)} stories ({len(missing)} via direct URL)")
    if n_ok < len(stories):
        raise SystemExit(f"narratives: {len(stories) - n_ok} of {len(stories)} stories missing (listed above)")
    return corpus_dir


def zenodo_files(record: int) -> dict[str, tuple[str, str, int]]:
    """``{key: (download_url, md5, size)}`` for every file in a Zenodo record."""
    with urllib.request.urlopen(urllib.request.Request(
            ZENODO_API.format(record=record), headers={"Accept": "application/json"})) as r:
        meta = json.load(r)
    out = {}
    for f in meta["files"]:
        algo, _, digest = f["checksum"].partition(":")
        if algo != "md5":
            raise SystemExit(f"zenodo {record}: unexpected checksum {f['checksum']!r} for {f['key']}")
        out[f["key"]] = (f["links"]["self"], digest, int(f["size"]))
    return out


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download_zenodo(files: dict[str, tuple[str, str, int]], key: str, dest_dir: Path,
                    attempts: int = 5) -> Path:
    """Download one record file, retrying Zenodo's intermittent 5xx, and verify md5.

    A partial ``.part`` is resumed with an HTTP Range request (Zenodo throttles
    each connection, so multi-GB files can outlive a job); a server that
    ignores the Range header restarts the file from zero.
    """
    url, digest, size = files[key]
    dest = dest_dir / key
    if dest.exists() and dest.stat().st_size == size and md5(dest) == digest:
        print(f"present {dest}", flush=True)
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    for i in range(1, attempts + 1):
        have = tmp.stat().st_size if tmp.exists() else 0
        if have > size:
            tmp.unlink()
            have = 0
        print(f"fetching {key} ({size / 1e9:.2f} GB, have {have / 1e9:.2f}) -> {dest} [attempt {i}]",
              flush=True)
        try:
            if have < size:
                req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
                with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                    mode = "ab" if have and r.status == 206 else "wb"
                    with tmp.open(mode) as f:
                        shutil.copyfileobj(r, f, length=1 << 20)
        except TRANSFER_ERRORS as exc:
            print(f"  {key}: {exc!r}", flush=True)
            time.sleep(min(60, 5 * 2 ** i))
            continue
        got = tmp.stat().st_size if tmp.exists() else 0
        if got < size:  # the server closed the connection early: resume from here
            print(f"  {key}: connection closed at {got / 1e9:.2f} GB, resuming", flush=True)
            time.sleep(min(60, 5 * 2 ** i))
            continue
        if got == size and md5(tmp) == digest:
            tmp.rename(dest)
            return dest
        print(f"  {key}: size/md5 mismatch, restarting from zero", flush=True)
        tmp.unlink()
    raise SystemExit(f"{key}: failed after {attempts} attempts (Zenodo throttling or a changed record)")


def _un7z(archive: Path, dest: Path) -> None:
    exe = shutil.which("7za") or shutil.which("7z")
    if exe is None:
        raise SystemExit(f"{archive.name}: needs 7za/7z on PATH (p7zip) to extract")
    dest.mkdir(parents=True, exist_ok=True)
    # -aos: skip files already extracted, so a rerun after a partial extract is safe
    subprocess.run([exe, "x", str(archive), f"-o{dest}", "-aos", "-bd"], check=True,
                   stdout=subprocess.DEVNULL)


def fetch_clotho(scratch_root: Path, splits: tuple[str, ...] = CLOTHO_DEFAULT_SPLITS) -> Path:
    """Clotho v2.1 audio (7z) + captions + metadata for the named splits.

    Audio extracts to ``clotho/<split>/``. Ids and the dev/eval duplicate
    (one clip ships in both splits) are handled at adapt time, not here.
    """
    bad = set(splits) - set(CLOTHO_SPLITS)
    if bad:
        raise SystemExit(f"unknown clotho split(s) {sorted(bad)}; choose from {CLOTHO_SPLITS}")
    corpus_dir = scratch_root / "clotho"
    listed = (corpus_dir / MANIFEST).read_text() if (corpus_dir / MANIFEST).exists() else ""
    # a manifest written by a one-split run must not vouch for the other split
    if (manifest_ok(corpus_dir) and all((corpus_dir / s).is_dir() for s in splits)
            and all(f"clotho_audio_{s}.7z" in listed for s in splits)):
        print(f"clotho already present and verified at {corpus_dir}")
        return corpus_dir
    corpus_dir.mkdir(parents=True, exist_ok=True)
    files = zenodo_files(CLOTHO_RECORD)
    kept = [download_zenodo(files, "LICENSE", corpus_dir)]
    for split in splits:
        for key in (f"clotho_captions_{split}.csv", f"clotho_metadata_{split}.csv"):
            kept.append(download_zenodo(files, key, corpus_dir))
        archive = download_zenodo(files, f"clotho_audio_{split}.7z", corpus_dir)
        kept.append(archive)
        _un7z(archive, corpus_dir)
    # keep the entries of splits an earlier run fetched (a one-split run must not drop them),
    # with their recorded digests: a file damaged since then must not be vouched for anew
    mine = {p.relative_to(corpus_dir).as_posix() for p in kept}
    carried = {rel: digest for digest, rel in _manifest_entries(corpus_dir)
               if rel not in mine and (corpus_dir / rel).is_file()}
    write_manifest(corpus_dir, kept, carried)
    print(f"clotho ready: {', '.join(splits)} under {corpus_dir}")
    return corpus_dir


def fetch_avcaps(scratch_root: Path) -> Path:
    """AVCaps MP4 clips + caption JSONs, all three splits (~10.6 GB of video)."""
    corpus_dir = scratch_root / "avcaps"
    if manifest_ok(corpus_dir) and all((corpus_dir / f"{s}_videos").is_dir() for s in AVCAPS_SPLITS):
        print(f"avcaps already present and verified at {corpus_dir}")
        return corpus_dir
    corpus_dir.mkdir(parents=True, exist_ok=True)
    files = {key: (AVCAPS_MIRROR.format(key=key), digest, size)
             for key, (_, digest, size) in zenodo_files(AVCAPS_RECORD).items()}
    kept = []
    for split in AVCAPS_SPLITS:
        kept.append(download_zenodo(files, f"{split}_captions.json", corpus_dir))
        archive = download_zenodo(files, f"{split}_videos.zip", corpus_dir)
        kept.append(archive)
        n = _unzip(archive, corpus_dir / f"{split}_videos")
        print(f"  {split}: {n} files extracted")
    write_manifest(corpus_dir, kept)
    print(f"avcaps ready under {corpus_dir}")
    return corpus_dir


def _blender_film(corpus_dir: Path, native: str, url: str, size: int, how: str) -> Path:
    """One film as ``<native><ext>``; the download is checked against ``size``."""
    present = [p for p in corpus_dir.glob(f"{native}.*") if p.suffix in BLENDER_VIDEO_SUFFIXES]
    if present:
        return present[0]
    raw = corpus_dir / ("." + native + "-" + url.rsplit("/", 1)[-1])
    download(url, raw)
    if raw.stat().st_size != size:
        raise SystemExit(f"{native}: {raw.name} is {raw.stat().st_size:,} bytes, expected {size:,} "
                         f"(the file at {url} changed); delete it and decide before re-fetching")
    if how == "file":
        dest = corpus_dir / (native + Path(url).suffix.lower())
        raw.rename(dest)
        return dest
    with zipfile.ZipFile(raw) as z:
        videos = [m for m in z.namelist()
                  if Path(m).suffix.lower() in BLENDER_VIDEO_SUFFIXES and not m.startswith("__MACOSX/")]
        if len(videos) != 1:
            raise SystemExit(f"{native}: expected one video in {raw.name}, found {videos}")
        dest = corpus_dir / (native + Path(videos[0]).suffix.lower())
        tmp = dest.with_suffix(dest.suffix + ".part")
        with z.open(videos[0]) as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
        tmp.rename(dest)
    raw.unlink()  # the zip re-downloads; only the film is kept
    return dest


def fetch_blender(media_root: Path) -> Path:
    """The free Blender open movies, one file per film, under ``<media root>/blender``."""
    corpus_dir = media_root / "blender"
    if manifest_ok(corpus_dir) and all(any(corpus_dir.glob(f"{n}.*")) for n in BLENDER_FILMS):
        print(f"blender already present and verified at {corpus_dir}")
        return corpus_dir
    corpus_dir.mkdir(parents=True, exist_ok=True)
    kept = [_blender_film(corpus_dir, n, *spec) for n, spec in BLENDER_FILMS.items()]
    write_manifest(corpus_dir, kept)
    print(f"blender ready: {', '.join(p.name for p in kept)} under {corpus_dir}")
    return corpus_dir


def resolve_root(flag: str | None, env: str, kind: str) -> Path:
    value = flag or os.environ.get(env)
    if not value:
        raise SystemExit(
            f"no {kind} root: pass --{kind}-root or set ${env}"
        )
    return Path(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("corpus", nargs="?", help="registered corpus key")
    parser.add_argument("--list", action="store_true", help="list corpora")
    parser.add_argument("--durable-root", default=None)
    parser.add_argument("--scratch-root", default=None)
    parser.add_argument("--media-root", default=None,
                        help="durable raw video for framed corpora (blender); $PSYTWILL_FITCORPUS_MEDIA")
    parser.add_argument(
        "--subset", default="train-clean-100",
        help="librispeech subset (default: train-clean-100)",
    )
    parser.add_argument(
        "--clotho-splits", default=",".join(CLOTHO_DEFAULT_SPLITS),
        help=f"comma-separated clotho splits (default: {','.join(CLOTHO_DEFAULT_SPLITS)})",
    )
    args = parser.parse_args(argv)

    # Import late so --list/--help work without the package installed.
    sys.path.insert(0, str(Path(__file__).parents[2] / "src"))
    from psytwill.fitcorpus import CORPORA

    scripted = {"librispeech": None, "fma": fetch_fma, "musopen": fetch_musopen,
                "gigaspeech": fetch_gigaspeech, "narratives": fetch_narratives,
                "clotho": None, "avcaps": fetch_avcaps, "blender": None}
    if args.list or not args.corpus:
        for key, spec in sorted(CORPORA.items()):
            mode = "scripted" if key in scripted else "manual"
            print(f"{key:18} tier={spec.tier:10} [{mode}]  {spec.serves}")
        print(
            "\ncoco-captions     tier=a          [scripted]  V<->L language "
            "side (rides nsd ids, so not a registry key)"
        )
        return 0

    if args.corpus == "coco-captions":
        fetch_coco_captions(resolve_root(
            args.durable_root, "PSYTWILL_FITCORPUS_DURABLE", "durable"))
        return 0
    if args.corpus == "librispeech":
        fetch_librispeech(resolve_root(
            args.scratch_root, "PSYTWILL_FITCORPUS_SCRATCH", "scratch"),
            args.subset)
        return 0
    if args.corpus == "blender":
        fetch_blender(resolve_root(
            args.media_root, "PSYTWILL_FITCORPUS_MEDIA", "media"))
        return 0
    if args.corpus == "clotho":
        fetch_clotho(resolve_root(
            args.scratch_root, "PSYTWILL_FITCORPUS_SCRATCH", "scratch"),
            tuple(x for x in args.clotho_splits.split(",") if x))
        return 0
    if scripted.get(args.corpus):
        scripted[args.corpus](resolve_root(
            args.scratch_root, "PSYTWILL_FITCORPUS_SCRATCH", "scratch"))
        return 0
    if args.corpus in MANUAL:
        print(f"{args.corpus}: no scripted fetch —\n{MANUAL[args.corpus]}")
        return 1
    raise SystemExit(
        f"unknown corpus {args.corpus!r}; run with --list"
    )


if __name__ == "__main__":
    sys.exit(main())
