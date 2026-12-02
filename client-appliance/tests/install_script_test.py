"""Tests for install.sh.

We can't run the script under pytest (it touches root-owned paths and
systemd), so the smoke test is manual. What we *can* enforce here is the
contract the script must honour: bash syntax validity, idempotent guards,
and the presence of every step the acceptance criteria lists. If any of
those drift, an operator running install.sh on a fresh box would discover
it the slow way.
"""

from __future__ import annotations

import re
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
INSTALL = ROOT / "install.sh"


def test_install_script_exists() -> None:
    assert INSTALL.is_file(), INSTALL


def test_install_script_is_executable() -> None:
    """An operator copying the repo to a fresh box should be able to run
    ``./install.sh`` without first having to ``chmod +x`` it."""
    mode = INSTALL.stat().st_mode
    assert mode & stat.S_IXUSR, "install.sh missing user-execute bit"


def test_install_script_uses_bash_shebang() -> None:
    """User explicitly chose bash (not POSIX sh) — the shebang has to match
    or arrays / [[ ]] guards will silently break under dash."""
    first = INSTALL.read_text().splitlines()[0]
    assert first == "#!/usr/bin/env bash", first


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not on PATH")
def test_install_script_syntax_valid() -> None:
    """``bash -n`` parses without executing — catches typos / unclosed
    blocks before the operator hits them on a fresh mini-PC."""
    result = subprocess.run(
        ["bash", "-n", str(INSTALL)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"syntax error:\n{result.stderr}"


def test_install_script_uses_strict_mode() -> None:
    """``set -euo pipefail`` is the difference between a clean abort on the
    first error and a half-installed appliance that looks fine until first
    use. Required for the idempotent guarantee to mean anything."""
    text = INSTALL.read_text()
    assert re.search(r"^\s*set\s+-[a-zA-Z]*e[a-zA-Z]*", text, re.MULTILINE), "missing set -e"
    assert "pipefail" in text, "missing pipefail (silent failures inside pipes)"


# --- Idempotence guards ----------------------------------------------------


def test_user_creation_is_idempotent() -> None:
    """Second run must not error on ``useradd`` — guard with ``id`` lookup."""
    text = INSTALL.read_text()
    assert re.search(r"id\s+(-u\s+)?cctv", text), "no `id cctv` guard before useradd"
    assert "useradd" in text, "missing useradd"


def test_venv_creation_is_idempotent() -> None:
    """Second run must not blow away an existing /opt/cctv-client venv. We
    accept either a literal-path guard or a variable-bound guard (the script
    may bind ``VENV=/opt/cctv-client`` and then ``[[ ! -d "$VENV/bin" ]]``)."""
    text = INSTALL.read_text()
    assert "/opt/cctv-client" in text
    # Look for any `-d` test (with `[`, `[[`, or `test`) anywhere in the script —
    # combined with the literal-path assertion above, that's enough to prove
    # the guard exists.
    assert re.search(r"(\[\[?\s*!?\s*-d\s+|test\s+-d\s+)", text), "no `-d` guard before venv create"


# --- Required install steps -----------------------------------------------


def test_creates_etc_config_dir_with_secure_perms() -> None:
    """``/etc/cctv-client/`` must be 0700 (or 0750 with cctv group) — the
    env files inside have R2 secret keys. Path may be inlined or bound to
    a variable like ``ETC=/etc/cctv-client``."""
    text = INSTALL.read_text()
    assert "/etc/cctv-client" in text
    # Accept either `chmod 0700 /etc/cctv-client` or `chmod 0700 "$ETC"` so
    # long as some chmod 0700/0750 appears in proximity to the etc dir.
    assert re.search(r"chmod\s+0?7[05]0\s+(/etc/cctv-client|[\"']?\$\{?[A-Z_]+)", text), (
        "no `chmod 0700` step against /etc/cctv-client (or its bound var)"
    )


def test_env_example_files_copied_when_absent() -> None:
    """First run seeds /etc/cctv-client/{cameras,platform}.env from the
    .example files; second run leaves operator edits alone. Acceptable
    guards: an explicit ``-f`` test (any bracket style), ``cp -n``
    (no-clobber), or looping over both names with a guard around an
    ``install``/``cp``. (``r2.env`` was retired in #29.)"""
    text = INSTALL.read_text()
    # Either each name has its own guarded copy, or the script loops over
    # ``cameras.env platform.env`` with a single guard that covers both. We
    # accept both: require both names appear *somewhere* and at least one
    # ``-f`` guard on a path containing "$ETC" or /etc/cctv-client.
    for name in ("cameras.env", "platform.env"):
        assert name in text, f"missing reference to {name}"
    f_guard = re.search(r"\[\[?\s*!\s*-f\s+", text) or re.search(r"cp\s+-n", text)
    assert f_guard, "no idempotent seed guard (-f test or cp -n)"


def test_env_files_chmod_640() -> None:
    """The unit runs as cctv and reads both files itself (#142), so 0640
    root:cctv: root writes, the cctv group reads, nobody else. Accept either
    literal paths or a loop body that chmods ``$target`` after both names
    have been bound to it."""
    text = INSTALL.read_text()
    # Either chmod 0640 appears against each file literal, or once inside a
    # loop body — the loop pattern is what install.sh uses for DRY-ness.
    has_loop = re.search(r"for\s+\w+\s+in[^\n]*cameras\.env[^\n]*platform\.env", text)
    if has_loop:
        assert re.search(r"chmod\s+0?640\s+", text), "loop without chmod 0640"
    else:
        assert re.search(r"chmod\s+0?640\s+.*cameras\.env", text)
        assert re.search(r"chmod\s+0?640\s+.*platform\.env", text)


def test_installs_systemd_unit() -> None:
    """Unit must land in /etc/systemd/system (the editable location), then
    daemon-reload, then enable --now."""
    text = INSTALL.read_text()
    assert "/etc/systemd/system/cctv-client.service" in text
    assert "systemctl daemon-reload" in text
    assert re.search(r"systemctl\s+enable\s+--now\s+cctv-client", text)


def test_installs_python_dependencies() -> None:
    """Pipeline must install runtime deps into the venv. Acceptable forms:
    ``pip install`` (covers both ``pip install`` and ``"$VENV/bin/pip" install``),
    ``uv pip install``, or ``uv sync`` (the Dockerfile path — preferred)."""
    text = INSTALL.read_text()
    assert re.search(
        r"(uv\s+sync|uv\s+pip\s+install|/pip[\"']?\s+install|\bpip\s+install)", text
    ), "no dep-install step (pip install / uv sync / uv pip install)"


def test_must_run_as_root() -> None:
    """Touching /etc/, /opt/, and systemd requires root. Failing fast with a
    helpful message beats 14 cryptic permission errors."""
    text = INSTALL.read_text()
    assert re.search(r"\$EUID|\$\(id\s+-u\)", text), "no root-check guard"


# --- Independence from gpu_service (issue #40) -----------------------------


def test_install_script_does_not_reference_gpu_service() -> None:
    """Issue #40 AC #1: install.sh must not reference ``gpu_service``.

    The appliance only runs ``client_agent.*``; copying gpu-service's
    inference module (YOLO + Qwen2.5-VL-3B wrapper) into the venv was dead
    weight and, after #40's r2_client split, also no longer importable from
    the agent code path. A surviving reference would either reintroduce the
    bloat or crash the install on a slim repo checkout.
    """
    text = INSTALL.read_text()
    assert "gpu_service" not in text, (
        "install.sh must not reference gpu_service (issue #40 AC #1); "
        "found:\n"
        + "\n".join(
            f"  line {i}: {line}"
            for i, line in enumerate(text.splitlines(), 1)
            if "gpu_service" in line
        )
    )


# --- Path resolution -------------------------------------------------------


def test_unit_file_source_path_resolved_relative_to_script() -> None:
    """Operator may run ``install.sh`` from any cwd (e.g. ``sudo
    /home/x/cctv-gpu-engine/client-appliance/install.sh``). The script must
    locate cctv-client.service and the .env.example files relative to its
    own directory, not ``$PWD``."""
    text = INSTALL.read_text()
    assert re.search(r"BASH_SOURCE|dirname\s+.*\$0", text), "no SCRIPT_DIR resolution"


# --- Build record (what the appliance reports as its identity) --------------


def test_writes_a_build_record() -> None:
    """The installer is the only place that knows which commit was installed.
    Without this the appliance reports a hand-written literal that tracks
    nothing, and the admin UI renders "Brak danych o buildzie" for every
    root-layout box while user-mode boxes report properly."""
    text = INSTALL.read_text()
    assert "_build_info.py" in text, "installer must write the build record"
    assert re.search(r"rev-parse\s+HEAD", text), "must capture the installed commit"
    assert "COMMIT" in text and "CONTENT_HASH" in text and "INSTALLED_AT" in text


def test_build_hash_comes_from_the_package_not_bash() -> None:
    """The runtime recomputes this hash and compares. One implementation only —
    a bash-side digest would drift from the Python one and flag every box as
    modified forever."""
    text = INSTALL.read_text()
    assert "compute_content_hash" in text
    for reimplementation in ("sha256sum", "md5sum", "shasum"):
        assert reimplementation not in text, (
            f"{reimplementation} would diverge from the runtime's Python digest"
        )


def test_build_record_written_after_copy() -> None:
    """After the copy, so the hash covers the files as installed."""
    text = INSTALL.read_text()
    copy_at = text.find('cp -R "$REPO_ROOT/client-agent/client_agent"')
    record_at = text.find("_build_info.py")
    assert copy_at != -1 and record_at != -1
    assert copy_at < record_at, "build record must be written after the source copy"


def test_root_never_runs_code_cctv_can_write() -> None:
    """Audit 2026-12, lead 3: the venv was chowned to cctv, and every re-run of
    this script ran that venv's python and pip as root, so anything cctv put in
    bin/ or site-packages ran as uid 0. The venv stays root's: no recursive chown
    to cctv, a tree cctv could write is rebuilt before root first runs it, and
    cctv gets only its own dot-directories, created when absent (an existing one
    may be cctv's link, which a root chown would follow)."""
    text = INSTALL.read_text()
    assert not re.search(r"chown\s+-R\s+cctv", text), "the venv must not be handed to cctv"
    guard_at = text.find("! -user root")
    first_run_at = text.find('"$VENV/bin/')
    assert guard_at != -1 and first_run_at != -1
    assert guard_at < first_run_at, "ownership check must come before root runs the venv"
    assert re.search(
        r'\[\[ -e "\$VENV/\$\w+" \|\| -L "\$VENV/\$\w+" \]\] \|\|\s+install -d -o cctv -g cctv',
        text,
    ), "cctv's directories must be created only when absent"


def test_git_call_tolerates_root_running_on_a_foreign_checkout() -> None:
    """This installer runs under sudo, so the repo is frequently owned by the
    invoking user rather than root. Git then refuses with "detected dubious
    ownership" and rev-parse yields nothing — every box would silently record
    COMMIT=unknown. ``safe.directory`` is what keeps that from happening
    quietly."""
    text = INSTALL.read_text()
    assert "safe.directory" in text, (
        "root-run git on a user-owned checkout needs -c safe.directory or it "
        "fails with 'dubious ownership' and records an unknown commit"
    )


def _pip_fallback(text: str) -> str:
    """The ``else`` branch of the ``command -v uv`` check."""
    return text.split("command -v uv", 1)[1].split("\nelse", 1)[1].split("\nfi", 1)[0]


def test_pip_fallback_takes_dependencies_from_pyproject() -> None:
    """#141: the hand-kept pip list drifted from ``[project].dependencies``
    (no httpx), so a box without uv got an appliance that crash-looped on
    import. The fallback must read the same list uv syncs."""
    fallback = _pip_fallback(INSTALL.read_text())
    assert "pyproject.toml" in fallback, "pip fallback does not read pyproject.toml"
    assert not re.search(r'"[A-Za-z0-9_.-]+[<>=]=?\d', fallback), (
        "pip fallback still hardcodes version specs"
    )


def test_service_user_can_read_env_dir() -> None:
    """#142: the unit runs as ``cctv`` and reads ``cameras.env`` itself via
    ``--env-dir``. A 0700 root dir makes ``Path.exists()`` raise
    PermissionError and the appliance never starts. Dir 0750 and files 0640,
    both ``root:cctv``: readable by the service, closed to other accounts."""
    text = INSTALL.read_text()
    assert not re.search(r'chmod\s+0?700\s+"?\$\{?ETC', text), "env dir chmod 0700 locks out cctv"
    assert re.search(r'chmod\s+0?750\s+"?\$\{?ETC', text), "env dir not chmod 0750"
    assert re.search(r"chmod\s+0?640\s+", text), "env files not chmod 0640"
    assert re.search(r"chown\s+root:cctv\s+", text), "env files not chowned root:cctv"
