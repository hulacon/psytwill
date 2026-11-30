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
