"""Write the movies timeline viewer bundle.

Layout (all static, works over ``file://``):

    <out>/index.html      the viewer page (film index embedded)
    <out>/data/<slug>.js  one lazy-loaded payload per film
    <out>/viewer.meta.json  build provenance

The page resolves media (frames, audio) relative to itself, so the bundle
must stay on the same filesystem as the films directory it was built
against; the default output location, ``<films-dir>/viz/timeline/``, keeps
that true by construction and follows the viewers-land-in-viz/ convention.
"""

from __future__ import annotations

import html
import json
import os
import re
import shutil
import warnings
from collections.abc import Callable
from datetime import datetime, timezone
from importlib import resources
from pathlib import Path, PurePosixPath

from psytwill import __version__
from psytwill.exceptions import InputError
from psytwill.viz import movies as movies_mod

TEMPLATE = "template_movies.html"


def _relative_media_root(out_dir: Path, films_dir: Path) -> str:
    """POSIX relative path from the bundle to the films directory."""
    rel = os.path.relpath(films_dir.resolve(), out_dir.resolve())
    return str(PurePosixPath(*Path(rel).parts))


def _replace_text(path: Path, text: str) -> None:
    """Write *text* to a temporary file and rename it over *path*. A bundle
    file can be hard-linked into another tree (a shared copy of the dataset),
    and writing in place would change that copy too. An existing file's
    permissions are kept."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        if path.exists():
            shutil.copymode(path, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _script_json(value) -> str:
    """JSON for a literal inside an inline <script>: ``<``, ``>`` and ``&``
    become ``\\u`` escapes, so no string value can close the element."""
    return (json.dumps(value, separators=(",", ":"))
            .replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"))


def render_page(template: str, index: list[dict], media_root: str,
                version: str) -> str:
    """Fill the page template's placeholders in one pass, so a value that
    itself contains a placeholder token (a film title, say) stays as is."""
    subs = {"__PSYTWILL_INDEX__": _script_json(index),
            "__MEDIA_ROOT__": _script_json(media_root),
            "__PSYTWILL_VERSION__": html.escape(version)}
    return re.sub("|".join(map(re.escape, subs)), lambda m: subs[m.group(0)],
                  template)


def _film_tables(tables: dict) -> Callable[[str], dict]:
    """``slug -> {stem: that film's rows}`` over the viewer tables, from one
    grouping pass per table: :func:`movies.film_payload`'s own per-film
    filter then scans one film's rows, not every film's, per film."""
    rows = {stem: movies_mod._film_rows(df)
            for stem, df in tables.items() if not df.empty}

    def film(slug: str) -> dict:
        return {stem: tables[stem].iloc[pos[slug]]
                for stem, pos in rows.items() if slug in pos}
    return film


def build_movies_bundle(features_dir: Path, films_dir: Path,
                        out_dir: Path | None = None,
                        registry: Path | None = None,
                        slugs: list[str] | None = None,
                        projections: dict[str, str] | None = None,
                        families: bool = True,
                        n_jobs: int = 1) -> Path:
    """Build the bundle; returns the path of the written page.

    ``projections`` maps modality -> embedding model for the per-film 2D
    trajectories (default ``movies.PROJECTION_DEFAULTS``; ``{}`` disables).
    ``families`` adds a trajectory for every model of every projection-family
    table found beside the battery tables (``movies.discover_families``).
    ``n_jobs > 1`` runs the per-(film, model) MDS projections in that many
    worker processes (spawned, so a calling script needs the usual
    ``if __name__ == "__main__":`` guard); the bundle is the same as a
    single-threaded serial build's.
    """
    n_jobs = movies_mod._check_jobs(n_jobs)
    features_dir = Path(features_dir)
    films_dir = Path(films_dir)
    if not films_dir.is_dir():
        raise InputError(f"{films_dir} does not exist — pass the directory "
                         "holding the per-film feature folders (movies/<slug>/)")
    out_dir = Path(out_dir) if out_dir else films_dir / "viz" / "timeline"
    if projections is None:
        projections = dict(movies_mod.PROJECTION_DEFAULTS)

    tables = movies_mod.load_tables(features_dir)
    available = movies_mod.film_slugs(tables)
    if slugs:
        unknown = sorted(set(slugs) - set(available))
        if unknown:
            raise InputError(f"stimulus_id(s) {unknown} not in the features "
                             f"tables under {features_dir}")
        available = [s for s in available if s in set(slugs)]

    registry_rows = movies_mod.load_registry(registry) if registry else {}

    slug_media: dict[str, dict] = {}
    for slug in available:
        if not (films_dir / slug).is_dir():
            warnings.warn(f"{films_dir / slug} missing — {slug} is in the "
                          "features tables but has no film directory; skipped")
            continue
        slug_media[slug] = movies_mod.film_media(films_dir / slug)

    proj_by_slug = (movies_mod.compute_projections(features_dir, projections,
                                                   slug_media, n_jobs=n_jobs)
                    if projections else {})
    family_tables = movies_mod.discover_families(features_dir) if families else []
    if family_tables:
        fam_by_slug = movies_mod.compute_family_projections(features_dir, slug_media,
                                                            n_jobs=n_jobs)
        for slug, entries in fam_by_slug.items():
            proj_by_slug.setdefault(slug, []).extend(entries)

    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    index: list[dict] = []
    film_tables = _film_tables(tables)
    for slug, media in slug_media.items():
        payload = movies_mod.film_payload(slug, film_tables(slug), films_dir,
                                          registry_rows.get(slug),
                                          media=media,
                                          projections=proj_by_slug.get(slug))
        _replace_text(data_dir / f"{slug}.js", movies_mod.payload_js(payload))
        index.append({"slug": slug, "title": payload["title"],
                      "style": payload["style"],
                      "duration": payload["duration"],
                      "n_series": len(payload["series"]),
                      "audio": payload["media"]["audio"] is not None})
    if not index:
        raise InputError(f"no film in {features_dir} has a directory under "
                         f"{films_dir} — nothing to build")

    template = (resources.files("psytwill.viz") / TEMPLATE).read_text("utf-8")
    page = render_page(template, index, _relative_media_root(out_dir, films_dir),
                       __version__)
    page_path = out_dir / "index.html"
    _replace_text(page_path, page)

    meta = {
        "generator": f"psytwill viz movies {__version__}",
        "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features_dir": str(features_dir),
        "films_dir": str(films_dir),
        "n_films": len(index),
        "tables": sorted(tables),
        "family_tables": sorted(p.name.removesuffix("_features.parquet")
                                for _, _, p in family_tables),
    }
    _replace_text(out_dir / "viewer.meta.json", json.dumps(meta, indent=2) + "\n")
    return page_path
