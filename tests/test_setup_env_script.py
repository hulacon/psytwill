"""Offline checks on the conda hooks scripts/setup_env.sh writes (nothing is built)."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "setup_env.sh"


def _hook(kind: str) -> str:
    """The body of the ``<kind>.d/stimfeat-env.sh`` heredoc."""
    text = SCRIPT.read_text()
    m = re.search(rf'cat > "\$PREFIX/etc/conda/{kind}\.d/stimfeat-env\.sh" <<\'?HOOK\'?\n(.*?)\nHOOK\n', text, re.S)
    assert m, f"no {kind} hook in {SCRIPT}"
    return m.group(1)


@pytest.mark.parametrize("shell", ["bash", "zsh", "ksh"])
def test_deactivate_hook_restores_and_unsets_in_every_shell(shell, tmp_path):
    """conda sources .sh hooks in the user's own shell, which need not be bash."""
    exe = shutil.which(shell)
    if exe is None:
        pytest.skip(f"{shell} not installed")
    hook = tmp_path / "stimfeat-env.sh"
    hook.write_text(_hook("deactivate"))
    script = (f'export _STIMFEAT_SAVED_HF_HOME=/was/here; export HF_HOME=/env/cache; '
              f'export _STIMFEAT_SAVED_TORCH_HOME=; export TORCH_HOME=/env/torch; '
              f'. "{hook}"; echo "HF_HOME=$HF_HOME"; echo "TORCH_HOME=${{TORCH_HOME-unset}}"; '
              f'echo "saved=${{_STIMFEAT_SAVED_HF_HOME-unset}}"')
    r = subprocess.run([exe, "-c", script], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["HF_HOME=/was/here", "TORCH_HOME=unset", "saved=unset"]


# ---- a personal --prefix build leaves the shared dirs alone ------------------------------------

def _stubbed_build(tmp_path):
    """setup_env.sh pointed at temp CODE/ENVS roots, with conda, the module system and the env's
    python stubbed: the script's own file-system steps run, nothing is installed."""
    code, envs = tmp_path / "code", tmp_path / "envs"
    text = SCRIPT.read_text()
    subs = [("CODE=/gpfs/projects/hulacon/shared/mmmdata/code\n", f"CODE={code}\n"),
            ("ENVS=/projects/hulacon/shared/envs\n", f"ENVS={envs}\n")]
    for old, new in subs:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    text, n = re.subn(r"^source /etc/profile\.d/.*$", "module() { :; }", text, count=1, flags=re.M)
    assert n == 1
    script = tmp_path / "setup_env.sh"
    script.write_text(text)
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    (stubs / "conda").write_text('#!/bin/sh\ncase "$*" in\n  *--explicit*) echo "@EXPLICIT" ;;\n'
                                 '  list*) echo "# packages"; echo "python 3.12.0 h0 conda-forge" ;;\n'
                                 '  *) echo "unexpected: conda $*" >&2; exit 1 ;;\nesac\n')
    (stubs / "conda").chmod(0o755)
    for r in ("viz2psy", "aud2psy", "word2psy", "psytwill"):
        (code / r).mkdir(parents=True)
    cache = envs / "cache"
    cache.mkdir(parents=True)
    (cache / "private-file").write_text("x")
    (cache / "private-file").chmod(0o600)
    return script, stubs, code, envs


def _fake_prefix(prefix: Path) -> None:
    (prefix / "bin").mkdir(parents=True)
    py = prefix / "bin" / "python"
    py.write_text('#!/bin/sh\n[ "$1 $2 $3" = "-m pip list" ] && echo "numpy==2.0.0"\nexit 0\n')
    py.chmod(0o755)
    (prefix / "restrictive").write_text("x")
    (prefix / "restrictive").chmod(0o600)


def _run_build(script, stubs, *args):
    import os

    env = {**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}"}
    r = subprocess.run(["bash", str(script), *args], capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_a_personal_prefix_build_neither_creates_nor_sweeps_the_shared_dirs(tmp_path):
    script, stubs, code, envs = _stubbed_build(tmp_path)
    personal = tmp_path / "personal"
    _fake_prefix(personal)
    out = _run_build(script, stubs, "--prefix", str(personal))
    assert not (envs / "bin").exists()
    assert sorted(p.name for p in (envs / "cache").iterdir()) == ["private-file"]  # no cache dirs made
    assert ((envs / "cache" / "private-file").stat().st_mode & 0o777) == 0o600  # not swept
    assert (personal / "restrictive").stat().st_mode & 0o060 == 0o060  # its own prefix is swept
    assert not (code / "psytwill" / "conda").exists() and not (code / "psytwill" / ".conda-prefix").exists()
    hook = (personal / "etc" / "conda" / "activate.d" / "stimfeat-env.sh").read_text()
    assert f'export HF_HOME="{envs}/cache/huggingface"' in hook  # it still uses the shared caches
    assert "shared dirs are left to the shared build" in out


def test_the_shared_build_still_creates_and_sweeps_the_shared_dirs(tmp_path):
    script, stubs, code, envs = _stubbed_build(tmp_path)
    _fake_prefix(envs / "stimfeat")
    _run_build(script, stubs)
    assert (envs / "bin").is_dir()
    assert {"pip", "huggingface", "torch", "word2psy", "nltk_data", "ultralytics"} <= {
        p.name for p in (envs / "cache").iterdir()}
    assert (envs / "cache" / "private-file").stat().st_mode & 0o060 == 0o060
    assert (envs / "stimfeat" / "restrictive").stat().st_mode & 0o060 == 0o060
    assert (code / "psytwill" / "conda" / "pip-lock-linux-64.txt").read_text().rstrip().endswith("numpy==2.0.0")
    assert (code / "aud2psy" / ".conda-prefix").read_text().strip() == str(envs / "stimfeat")


def test_record_on_a_personal_prefix_writes_the_records_but_leaves_the_shared_dirs(tmp_path):
    script, stubs, code, envs = _stubbed_build(tmp_path)
    personal = tmp_path / "personal"
    _fake_prefix(personal)
    _run_build(script, stubs, "--prefix", str(personal), "--record")
    assert (code / "word2psy" / ".conda-prefix").read_text().strip() == str(personal)
    assert not (envs / "bin").exists()
    assert ((envs / "cache" / "private-file").stat().st_mode & 0o777) == 0o600
