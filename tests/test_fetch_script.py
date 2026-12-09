"""Offline checks on scripts/fitcorpus/fetch.py helpers (no network)."""

import gzip
import hashlib
import http.client
import importlib.util
import io
import json
import ssl
import zipfile
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "fitcorpus_fetch", Path(__file__).parents[1] / "scripts" / "fitcorpus" / "fetch.py")
fetch = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fetch)


def _record(path: Path, digest: str | None = None) -> dict:
    data = path.read_bytes()
    return {path.name: (path.as_uri(), digest or hashlib.md5(data).hexdigest(), len(data))}


class TestDownloadZenodo:
    def test_verified_download_lands(self, tmp_path):
        src = tmp_path / "src" / "captions.json"
        src.parent.mkdir()
        src.write_text('{"a": 1}')
        out = tmp_path / "out"
        out.mkdir()
        got = fetch.download_zenodo(_record(src), "captions.json", out)
        assert got.read_text() == '{"a": 1}'
        assert not (out / "captions.json.part").exists()

    def test_present_and_verified_is_not_refetched(self, tmp_path, capsys):
        src = tmp_path / "captions.json"
        src.write_text("x")
        fetch.download_zenodo(_record(src), "captions.json", tmp_path)
        assert "present" in capsys.readouterr().out

    def test_stale_part_is_completed_or_restarted(self, tmp_path):
        # file:// ignores Range, so this exercises the "server ignored Range" path:
        # the partial must be overwritten from zero, never appended to.
        src = tmp_path / "src" / "audio.7z"
        src.parent.mkdir()
        src.write_bytes(b"0123456789")
        out = tmp_path / "out"
        out.mkdir()
        (out / "audio.7z.part").write_bytes(b"0123")
        got = fetch.download_zenodo(_record(src), "audio.7z", out)
        assert got.read_bytes() == b"0123456789"

    def test_md5_mismatch_refused(self, tmp_path):
        src = tmp_path / "src" / "captions.json"
        src.parent.mkdir()
        src.write_text("x")
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(SystemExit, match="failed after 1 attempts"):
            fetch.download_zenodo(_record(src, digest="0" * 32), "captions.json", out, attempts=1)
        assert not (out / "captions.json").exists()


class TestUnzip:
    def test_member_escaping_dest_refused(self, tmp_path):
        z = tmp_path / "evil.zip"
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("../outside.txt", "x")
        dest = tmp_path / "dest"
        dest.mkdir()
        with pytest.raises(SystemExit, match="outside"):
            fetch._unzip(z, dest)
        assert not (tmp_path / "outside.txt").exists()

    def test_rerun_keeps_existing(self, tmp_path):
        z = tmp_path / "ok.zip"
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("clips/a.mp4", "v")
        dest = tmp_path / "dest"
        assert fetch._unzip(z, dest) == 1
        assert fetch._unzip(z, dest) == 0


def test_cli_lists_new_corpora_as_scripted(capsys):
    assert fetch.main(["--list"]) == 0
    out = capsys.readouterr().out
    for key in ("clotho", "avcaps"):
        line = next(l for l in out.splitlines() if l.startswith(key))
        assert "[scripted]" in line


class TestBlender:
    def _films(self, tmp_path):
        src = tmp_path / "src"
        src.mkdir()
        (src / "Sintel.2010.1080p.mkv").write_bytes(b"sintel")
        with zipfile.ZipFile(src / "bbb.mov.zip", "w") as z:
            z.writestr("bbb/big_buck_bunny_1080p_h264.mov", b"bunny")
            z.writestr("__MACOSX/bbb/._big_buck_bunny_1080p_h264.mov", b"junk")
        return {
            "sintel": ((src / "Sintel.2010.1080p.mkv").as_uri(), 6, "file"),
            "big-buck-bunny": ((src / "bbb.mov.zip").as_uri(), (src / "bbb.mov.zip").stat().st_size, "zip"),
        }

    def test_one_file_per_film_with_a_manifest(self, tmp_path, monkeypatch):
        monkeypatch.setattr(fetch, "BLENDER_FILMS", self._films(tmp_path))
        d = fetch.fetch_blender(tmp_path / "media")
        names = sorted(p.name for p in d.iterdir())
        assert names == ["MANIFEST.sha256", "big-buck-bunny.mov", "sintel.mkv"]
        assert (d / "big-buck-bunny.mov").read_bytes() == b"bunny"
        assert fetch.manifest_ok(d)
        fetch.fetch_blender(tmp_path / "media")  # rerun: verified, nothing fetched
        assert sorted(p.name for p in d.iterdir()) == names

    def test_a_changed_file_is_a_loud_error(self, tmp_path, monkeypatch):
        films = self._films(tmp_path)
        url, _, how = films["sintel"]
        monkeypatch.setattr(fetch, "BLENDER_FILMS", {"sintel": (url, 999, how)})
        with pytest.raises(SystemExit, match="expected 999"):
            fetch.fetch_blender(tmp_path / "media")


# ---- interrupted and truncated transfers --------------------------------------------------------

class _Resp(io.BytesIO):
    """A urlopen response: ``data`` served, ``length`` announced, ``status`` returned."""

    def __init__(self, data: bytes, status: int = 200, length: int | None = None):
        super().__init__(data)
        self.status = status
        self.headers = {} if length is None else {"Content-Length": str(length)}


def _zenodo_server(monkeypatch, body: bytes, cut: int | None = None, fail_first: Exception | None = None):
    """Fake urlopen for one record file. ``cut``: a request without Range closes cleanly after that
    many bytes; ``fail_first``: the first request raises it. Records (Range header, timeout) per call."""
    calls = []

    def urlopen(req, timeout=None):
        rng = req.get_header("Range") if hasattr(req, "get_header") else None
        calls.append((rng, timeout))
        if fail_first is not None and len(calls) == 1:
            raise fail_first
        if rng:
            start = int(rng.split("=")[1].rstrip("-"))
            return _Resp(body[start:], status=206)
        return _Resp(body[:cut] if cut else body)

    monkeypatch.setattr(fetch.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    return calls


def _files(body: bytes, key: str = "audio.7z") -> dict:
    return {key: ("https://example.invalid/" + key, hashlib.md5(body).hexdigest(), len(body))}


class TestTransfers:
    body = b"0123456789" * 10

    def test_a_clean_short_read_resumes_with_a_range_request(self, tmp_path, monkeypatch):
        calls = _zenodo_server(monkeypatch, self.body, cut=40)
        got = fetch.download_zenodo(_files(self.body), "audio.7z", tmp_path, attempts=2)
        assert got.read_bytes() == self.body
        assert [rng for rng, _ in calls] == [None, "bytes=40-"]

    @pytest.mark.parametrize("exc", [http.client.IncompleteRead(b"012"), ssl.SSLError("record layer failure")])
    def test_transport_errors_are_retried(self, tmp_path, monkeypatch, exc):
        _zenodo_server(monkeypatch, self.body, fail_first=exc)
        got = fetch.download_zenodo(_files(self.body), "audio.7z", tmp_path, attempts=2)
        assert got.read_bytes() == self.body

    def test_requests_carry_a_timeout(self, tmp_path, monkeypatch):
        calls = _zenodo_server(monkeypatch, self.body)
        fetch.download_zenodo(_files(self.body), "audio.7z", tmp_path, attempts=1)
        fetch.download("https://example.invalid/x.zip", tmp_path / "x.zip")
        assert all(t for _, t in calls)

    def test_download_refuses_a_body_shorter_than_its_content_length(self, tmp_path, monkeypatch):
        monkeypatch.setattr(fetch.urllib.request, "urlopen",
                            lambda url, timeout=None: _Resp(self.body[:40], length=len(self.body)))
        with pytest.raises(SystemExit, match="40 of 100 bytes"):
            fetch.download("https://example.invalid/x.zip", tmp_path / "x.zip")
        assert not (tmp_path / "x.zip").exists()

    def test_an_interrupted_unzip_is_completed_on_rerun(self, tmp_path, monkeypatch):
        z = tmp_path / "ok.zip"
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("clips/a.mp4", self.body)
        dest = tmp_path / "dest"
        real = fetch.shutil.copyfileobj

        def dies(src, dst, *a, **k):
            dst.write(src.read(10))
            raise KeyboardInterrupt

        monkeypatch.setattr(fetch.shutil, "copyfileobj", dies)
        with pytest.raises(KeyboardInterrupt):
            fetch._unzip(z, dest)
        monkeypatch.setattr(fetch.shutil, "copyfileobj", real)
        fetch._unzip(z, dest)
        assert (dest / "clips" / "a.mp4").read_bytes() == self.body


# ---- manifests -------------------------------------------------------------------------------

def _clotho_record(tmp_path, monkeypatch):
    """A fake Zenodo record holding both Clotho splits; returns the scratch root to fetch into."""
    src = tmp_path / "src"
    src.mkdir()
    files = {}
    for key in ["LICENSE", *(f"clotho_{kind}_{s}.{ext}" for s in ("development", "evaluation")
                             for kind, ext in (("captions", "csv"), ("metadata", "csv"), ("audio", "7z")))]:
        (src / key).write_bytes(key.encode())
        files.update(_record(src / key))
    monkeypatch.setattr(fetch, "zenodo_files", lambda record: files)
    monkeypatch.setattr(fetch, "_un7z", lambda archive, dest: (dest / archive.stem.split("_")[-1]).mkdir())
    return tmp_path / "scratch"


class TestManifest:
    def test_an_empty_manifest_vouches_for_nothing(self, tmp_path):
        (tmp_path / fetch.MANIFEST).write_text("")
        assert not fetch.manifest_ok(tmp_path)

    def test_blank_lines_are_ignored(self, tmp_path):
        (tmp_path / "a.txt").write_text("a")
        fetch.write_manifest(tmp_path, [tmp_path / "a.txt"])
        with open(tmp_path / fetch.MANIFEST, "a") as f:
            f.write("\n\n")
        assert fetch.manifest_ok(tmp_path)

    def test_a_one_split_clotho_run_keeps_the_other_splits_entries(self, tmp_path, monkeypatch):
        scratch = _clotho_record(tmp_path, monkeypatch)
        fetch.fetch_clotho(scratch, ("development",))
        fetch.fetch_clotho(scratch, ("evaluation",))
        listed = (scratch / "clotho" / fetch.MANIFEST).read_text()
        assert "clotho_audio_development.7z" in listed and "clotho_audio_evaluation.7z" in listed
        assert fetch.manifest_ok(scratch / "clotho")

    def test_an_earlier_splits_entry_keeps_the_digest_it_was_fetched_with(self, tmp_path, monkeypatch):
        scratch = _clotho_record(tmp_path, monkeypatch)
        fetch.fetch_clotho(scratch, ("development",))
        (scratch / "clotho" / "clotho_audio_development.7z").write_bytes(b"corrupted after the fetch")
        fetch.fetch_clotho(scratch, ("evaluation",))
        assert not fetch.manifest_ok(scratch / "clotho")  # the new run must not re-vouch for it


# ---- narratives: stories the annex cannot serve ---------------------------------------------

def test_narratives_reports_stories_it_could_not_fetch(tmp_path, monkeypatch, capsys):
    stim = tmp_path / "narratives" / "ds002345" / "stimuli"
    stim.mkdir(parents=True)
    (stim / "story_audio.wav").symlink_to(tmp_path / "annex" / "missing-object")  # content not present
    monkeypatch.setattr(fetch.shutil, "which", lambda name: "/bin/" + name)
    monkeypatch.setattr(fetch.subprocess, "run",
                        lambda cmd, **k: __import__("types").SimpleNamespace(returncode=0, stdout=""))
    with pytest.raises(SystemExit, match="1 of 1 stories missing"):
        fetch.fetch_narratives(tmp_path)
    assert "story_audio.wav: no URL recorded" in capsys.readouterr().out


def _git_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class TestGithubCorpus:
    def _tree(self, tmp_path, monkeypatch, bad=()):
        src = tmp_path / "src"
        (src / "images").mkdir(parents=True)
        with zipfile.ZipFile(src / "images" / "fruits.zip", "w") as z:
            z.writestr("fruits/a.png", "pixels")
        (src / "README.md").write_text("hello")
        (src / "other.txt").write_text("not wanted")
        tree = [{"path": p.relative_to(src).as_posix(), "type": "blob", "size": p.stat().st_size,
                 "sha": "0" * 40 if p.name in bad else _git_id(p.read_bytes())}
                for p in src.rglob("*") if p.is_file()]
        monkeypatch.setattr(fetch, "_get_json", lambda url: {"tree": tree, "truncated": False})
        monkeypatch.setattr(fetch, "GITHUB_RAW", src.as_uri() + "/{path}")
        monkeypatch.setattr(fetch, "GITHUB_CORPORA", {"peterson": ("o/r", "c" * 40, ("images/", "README.md"))})
        monkeypatch.setattr(fetch.time, "sleep", lambda s: None)

    def test_wanted_files_are_verified_and_zips_unpacked(self, tmp_path, monkeypatch, capsys):
        self._tree(tmp_path, monkeypatch)
        out = fetch.fetch_github_corpus("peterson", tmp_path / "scratch")
        assert (out / "images" / "fruits" / "a.png").read_text() == "pixels"
        assert not (out / "other.txt").exists()
        fetch.fetch_github_corpus("peterson", tmp_path / "scratch")
        assert "already present" in capsys.readouterr().out

    def test_a_file_that_is_not_the_commits_is_refused(self, tmp_path, monkeypatch):
        self._tree(tmp_path, monkeypatch, bad=("README.md",))
        with pytest.raises(SystemExit, match="README.md: failed"):
            fetch.fetch_github_corpus("peterson", tmp_path / "scratch")

    def test_a_path_the_commit_lacks_is_refused(self, tmp_path, monkeypatch):
        self._tree(tmp_path, monkeypatch)
        with pytest.raises(SystemExit, match="no such path"):
            fetch.github_files("o/r", "c" * 40, ("data/",))


class TestParaSpeechCapsMedia:
    def test_a_segment_path_names_its_stereo_recording(self):
        rel = ("audio_48khz/conversational_vad_segmented/ex04-ex03/fast/"
               "ex04-ex03_fast_001_channel1_segment_132.52_138.81.wav")
        assert fetch.psc_media("expresso", rel) == "audio_48khz/conversational/ex04-ex03/fast/ex04-ex03_fast_001.wav"

    def test_shipped_files_keep_their_path(self):
        assert fetch.psc_media("ears", "p001/emo_awe_freeform.wav") == "p001/emo_awe_freeform.wav"
        assert fetch.psc_media("expresso", "audio_48khz/read/ex01/happy/base/x.wav").endswith("base/x.wav")

    def test_zip_members_are_read_by_range(self, tmp_path, monkeypatch):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("p001/a.wav", b"a" * 5000)
            z.writestr("p001/b.wav", b"b" * 5000)
        blob, asked = buf.getvalue(), []

        def get(self, a, b):
            asked.append((a, b))
            return blob[a:b + 1], len(blob)
        monkeypatch.setattr(fetch.RangeFile, "_get", get)
        fetch._fetch_ears(tmp_path, {"p001/b.wav"})
        assert (tmp_path / "p001" / "b.wav").read_bytes() == b"b" * 5000
        assert not (tmp_path / "p001" / "a.wav").exists()
        asked.clear()
        fetch._fetch_ears(tmp_path, {"p001/b.wav"})  # present: nothing asked
        assert asked == []
        with pytest.raises(SystemExit, match="1 missing"):
            fetch._fetch_ears(tmp_path, {"p001/c.wav"})

    def _tar(self, tmp_path, monkeypatch):
        import tarfile
        t = tmp_path / "expresso.tar"
        with tarfile.open(t, "w") as tar:
            for name in ("a", "b"):
                info = tarfile.TarInfo(f"expresso/audio_48khz/read/{name}.wav")
                info.size = 10
                tar.addfile(info, io.BytesIO(name.encode() * 10))
        monkeypatch.setattr(fetch, "EXPRESSO_URL", t.as_uri())
        monkeypatch.setattr(fetch, "EXPRESSO_BYTES", t.stat().st_size)

    def test_the_tar_is_streamed_for_the_cited_files(self, tmp_path, monkeypatch):
        self._tar(tmp_path, monkeypatch)
        fetch._fetch_expresso(tmp_path / "x", {"audio_48khz/read/b.wav"})
        assert [p.name for p in (tmp_path / "x").rglob("*.wav")] == ["b.wav"]
        with pytest.raises(SystemExit, match="1 cited files missing"):
            fetch._fetch_expresso(tmp_path / "x", {"audio_48khz/read/c.wav"})

    def test_a_changed_tar_is_refused(self, tmp_path, monkeypatch):
        self._tar(tmp_path, monkeypatch)
        monkeypatch.setattr(fetch, "EXPRESSO_BYTES", 1)
        with pytest.raises(SystemExit, match="the file changed"):
            fetch._fetch_expresso(tmp_path / "x", {"audio_48khz/read/b.wav"})


class TestSemeval2022Articles:
    """The rated articles come from the Internet Archive only; every article asked for leaves a line."""

    PAIRS = "url1_lang,url2_lang,pair_id,link1,link2\n"

    @pytest.fixture
    def corpus(self, tmp_path, monkeypatch):
        d = tmp_path / "semeval-2022"
        d.mkdir()
        a, b = fetch.SEMEVAL_2022_KEYS
        (d / a).write_text(self.PAIRS + "en,en,11_22,http://x.org/a?p=1,http://x.org/b\nde,en,33_44,c,d\n")
        (d / b).write_text(self.PAIRS + "en,en,11_55,http://x.org/a?p=1,http://x.org/e#top\n")
        monkeypatch.setattr(fetch, "fetch_semeval_2022", lambda root: d)
        monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
        return d

    def test_only_english_pairs_and_one_id_per_link(self, corpus):
        assert sorted(fetch.semeval_2022_articles(corpus).values()) == [
            "http://x.org/a?p=1", "http://x.org/b", "http://x.org/e#top"]
        # the source reuses an article id for an unrelated link: still two articles
        (corpus / fetch.SEMEVAL_2022_KEYS[1]).write_text(self.PAIRS + "en,en,11_55,http://other.org,http://x.org/b\n")
        assert len(fetch.semeval_2022_articles(corpus)) == 3

    def test_an_archived_error_page_falls_back_to_the_nearest_good_capture(self, corpus, tmp_path, monkeypatch):
        asked = []

        def get(url, attempts=8):
            asked.append(url)
            if url.startswith(fetch.WAYBACK_CDX):
                # /a is archived only without its query; /b never as a page
                return 200, url, b"20200102030405 http://x.org/a\n" if "url=http%3A%2F%2Fx.org%2Fa&" in url else b""
            if "/20200102030405id_/" in url:
                return 200, url, gzip.compress(b"<p>a</p>")
            return (200, url, b"<p>e</p>") if url.endswith("/e") else (404, url, b"")

        monkeypatch.setattr(fetch, "_archive_get", get)
        pages = fetch.fetch_semeval_2022_articles(tmp_path)
        log = {r["link"][13]: r for r in map(json.loads, (corpus / "articles.jsonl").read_text().splitlines())}
        assert {k: r["outcome"] for k, r in log.items()} == {"a": "ok", "b": "missing", "e": "ok"}
        assert {p.name: p.read_bytes() for p in pages.iterdir()} == {
            f"{log['a']['id']}.html": b"<p>a</p>", f"{log['e']['id']}.html": b"<p>e</p>"}
        assert all(u.startswith("https://web.archive.org/") for u in asked)
        n = len(asked)
        fetch.fetch_semeval_2022_articles(tmp_path)
        assert len(asked) == n  # a page and a miss are both final

    def test_no_answer_is_asked_again(self, corpus, tmp_path, monkeypatch):
        monkeypatch.setattr(fetch, "_archive_get", lambda url, attempts=8: (0, url, b""))
        fetch.fetch_semeval_2022_articles(tmp_path, 1)
        monkeypatch.setattr(fetch, "_archive_get", lambda url, attempts=8: (200, url, b"<p>x</p>"))
        assert len(list(fetch.fetch_semeval_2022_articles(tmp_path).iterdir())) == 3

    def test_a_rerun_asks_new_links_before_unanswered_ones(self, corpus, tmp_path, monkeypatch):
        ids = sorted(fetch.semeval_2022_articles(corpus))
        monkeypatch.setattr(fetch, "_archive_get", lambda url, attempts=8: (0, url, b""))
        fetch.fetch_semeval_2022_articles(tmp_path, 1)  # the first id, unanswered
        asked = []
        monkeypatch.setattr(fetch, "wayback_page", lambda link: (asked.append(link), ("missing", "", b""))[1])
        fetch.fetch_semeval_2022_articles(tmp_path)
        links = fetch.semeval_2022_articles(corpus)
        assert asked == [links[i] for i in ids[1:] + ids[:1]]

    def test_a_redirect_out_of_the_archive_is_refused(self):
        h, req = fetch._StayInArchive(), fetch.urllib.request.Request("https://web.archive.org/web/1id_/http://x.org")
        assert h.redirect_request(req, None, 302, "", {}, "https://web.archive.org/web/2id_/http://x.org")
        with pytest.raises(fetch.urllib.error.HTTPError, match="out of the archive"):
            h.redirect_request(req, None, 302, "", {}, "http://x.org/")
