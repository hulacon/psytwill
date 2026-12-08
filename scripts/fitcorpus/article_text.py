#!/usr/bin/env python
"""Article text of SemEval-2022 Task 8's archived pages (``fetch.py semeval-2022 --articles``).

    article_text.py <scratch root>/semeval-2022 [--min-chars 200] [--repeats 3]

Reads ``articles.jsonl`` + ``articles/<id>.html``; writes ``article_text.csv``, one row per article asked for:
``id, outcome, n_chars, title, text``; ``n_chars`` is the body left. ``outcome`` is the fetch's (missing, unanswered) or

- ``home``: the capture is a site's front page, where the link named an article;
- ``redirect``: the capture is an aggregator's "Redirect Notice", not the article;
- ``short``: fewer than ``--min-chars`` characters of body once the site's boilerplate is out: any sentence that
  ``--repeats`` or more of its pages carry under different headlines (subscription and copyright notices, menus).
  A length floor alone cannot tell a paywall stub from a two-sentence news brief;
- ``ok``: ``text`` is the headline and the body on one line. A headline or paragraph without closing
  punctuation gets a full stop, so a sentence splitter does not run it into the next one.

No rating is read. Needs trafilatura (not a psytwill dependency): run it in an environment of its own, with
``python -I``, since the pages are untrusted.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import urllib.parse
from collections import Counter, defaultdict
from pathlib import Path

_CLOSED = re.compile(r"[.!?:;,…][\"'”’)\]]*$")


def one_line(title: str, body: str) -> str:
    """Headline then body paragraphs on one line, each closed; a body that repeats the headline keeps one."""
    lines = [" ".join(s.split()) for s in [title, *body.splitlines()]]
    lines = [s for s in lines if re.search(r"\w", s)]
    if len(lines) > 1 and lines[0].casefold() == lines[1].casefold():
        lines = lines[1:]
    return " ".join(s if _CLOSED.search(s) else s + "." for s in lines)


_ARCHIVED = re.compile(r"^https?://web\.archive\.org/web/\d+(?:id_)?/")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def site(capture: str) -> str:
    """Host of the archived page, without ``www.``."""
    url = _ARCHIVED.sub("", capture)
    return (urllib.parse.urlsplit(url if "://" in url else "http://" + url).hostname or "").removeprefix("www.")


def drop_boilerplate(pages: dict[str, tuple[str, str, str]], repeats: int) -> dict[str, str]:
    """``{id: body}`` of ``{id: (site, title, body)}`` without the sentences that ``repeats`` or more differently
    titled pages of one site carry. Copies of one story on a site share a title, so they keep their text."""
    split = {i: [[s for s in _SENTENCE.split(line.strip()) if s] for line in body.splitlines()]
             for i, (_, _, body) in pages.items()}
    titles = defaultdict(set)
    for i, (host, title, _) in pages.items():
        for s in {s for line in split[i] for s in line}:
            titles[host, s].add(title.casefold())
    return {i: "\n".join(filter(None, (" ".join(s for s in line if len(titles[pages[i][0], s]) < repeats)
                                       for line in split[i]))) for i in pages}


def is_home(link: str, capture: str) -> bool:
    """True if ``capture`` (``.../web/<when>id_/<url>``) is a front page and ``link`` is not."""
    landed = _ARCHIVED.sub("", capture)

    def page(url: str) -> str:
        u = urllib.parse.urlsplit(url if "://" in url else "http://" + url)
        return u.path.strip("/") + u.query

    return bool(page(link)) and not page(landed)


def extract(html: bytes) -> tuple[str, str]:
    """(headline, body) of a page: main text only, no comments or tables."""
    import trafilatura

    doc = trafilatura.bare_extraction(html, include_comments=False, include_tables=False, favor_precision=True,
                                      with_metadata=True)
    return ((doc.title or "").strip(), (doc.text or "").strip()) if doc else ("", "")


def article_rows(corpus_dir: Path, min_chars: int, repeats: int) -> list[dict]:
    asked = {}
    for line in (corpus_dir / "articles.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        asked[r["id"]] = r  # a later answer replaces an earlier one
    outcomes, pages = {}, {}
    for i, r in sorted(asked.items()):
        outcomes[i] = "home" if r["outcome"] == "ok" and is_home(r["link"], r["capture"]) else r["outcome"]
        if outcomes[i] == "ok":
            title, body = extract((corpus_dir / "articles" / f"{i}.html").read_bytes())
            if title == "Redirect Notice":
                outcomes[i] = "redirect"
            else:
                pages[i] = (site(r["capture"]), title, body)
    bodies = drop_boilerplate(pages, repeats)
    rows = []
    for i, outcome in outcomes.items():
        title, body = pages[i][1] if i in pages else "", bodies.get(i, "")
        if outcome == "ok" and len(body) < min_chars:
            outcome = "short"
        rows.append({"id": i, "outcome": outcome, "n_chars": len(body), "title": " ".join(title.split()),
                     "text": one_line(title, body) if outcome == "ok" else ""})
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("corpus_dir", type=Path)
    ap.add_argument("--min-chars", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args(argv)
    rows = article_rows(args.corpus_dir, args.min_chars, args.repeats)
    out = args.corpus_dir / "article_text.csv"
    tmp = out.with_suffix(".part")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "outcome", "n_chars", "title", "text"])
        w.writeheader()
        w.writerows(rows)
    tmp.rename(out)
    print(f"wrote {out}: " + ", ".join(f"{n} {o}" for o, n in Counter(r["outcome"] for r in rows).most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
