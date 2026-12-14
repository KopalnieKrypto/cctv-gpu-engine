"""Tests for audit-appliance.sh — the double-run / restart-loop detector.

Unlike ``install_script_test.py`` (which cannot execute its subject, since the
installer talks to systemd and writes into $HOME), this script is *fully
executable* under pytest: every remote call goes through ``$SSH``, so a fake
ssh emitting a canned probe blob exercises the real parsing and exit-code
paths. Contract-only assertions would be too weak here — the whole value of
this script is the verdict it returns, and a verdict is testable.

Source incident (2026-07-20, cameraboy): a stray hand-launched process held
:8080 while the systemd unit crash-looped 4484 times behind it. The box served
production from three-day-old code. Nothing detected it because a unit in
``Restart=on-failure`` backoff reports ActiveState=activating /
SubState=auto-restart — never ``failed`` — so `systemctl is-active` prints
"activating" and reads as healthy at a glance.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "audit-appliance.sh"

# Exit codes the script promises in its usage block.
EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_WARN = 2


def _text() -> str:
    return AUDIT.read_text()


def _fake_ssh(tmp_path: Path, blob: str) -> Path:
    """A stand-in for ssh that ignores its args and prints a canned probe blob."""
    fake = tmp_path / "fake-ssh"
    fake.write_text(f"#!/usr/bin/env bash\ncat <<'BLOB'\n{blob}\nBLOB\n")
    fake.chmod(0o755)
    return fake


def _run(tmp_path: Path, blob: str, *args: str) -> subprocess.CompletedProcess[str]:
    fake = _fake_ssh(tmp_path, blob)
    return subprocess.run(
        [str(AUDIT), *(args or ("cameraboy",))],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin:/usr/local/bin", "SSH": str(fake)},
        check=False,
    )


def _blob(
    *,
    procs: int = 1,
    active: str = "active",
    sub: str = "running",
    restarts: int = 0,
    enabled: str = "enabled",
    linger: str = "yes",
    install_commit: str = "5b43d72f69b2bb607a1d86eb31070b39c3e11c34",
    checkout_commit: str = "5b43d72f69b2bb607a1d86eb31070b39c3e11c34",
    modified: str = "False",
    ufw: str = "yes",
    sshd: str = "present",
    ssh_password: str = "no",
    ssh_unreadable: str = "",
    panel_listen: str = "127.0.0.1:8080",
    layout: str = "user",
) -> str:
    return (
        f"PROC_COUNT={procs}\nACTIVE_STATE={active}\nSUB_STATE={sub}\n"
        f"N_RESTARTS={restarts}\nUNIT_ENABLED={enabled}\nLINGER={linger}\n"
        f"INSTALL_COMMIT={install_commit}\nCHECKOUT_COMMIT={checkout_commit}\n"
        f"BUILD_MODIFIED={modified}\nUFW_ENABLED={ufw}\nSSHD_STATE={sshd}\n"
        f"SSH_PASSWORD_AUTH={ssh_password}\nSSH_UNREADABLE={ssh_unreadable}\n"
        f"LAYOUT={layout}\nPANEL_LISTEN={panel_listen}"
    )


def test_audit_script_exists() -> None:
    assert AUDIT.is_file(), AUDIT


def test_audit_script_is_executable() -> None:
    """Operators run this straight from a clone; a missing +x bit is exactly
    the undocumented prerequisite that gets skipped at 2am."""
    assert AUDIT.stat().st_mode & stat.S_IXUSR, "audit-appliance.sh missing user-execute bit"


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_audit_script_is_valid_bash() -> None:
    result = subprocess.run(["bash", "-n", str(AUDIT)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_healthy_box_passes(tmp_path: Path) -> None:
    result = _run(tmp_path, _blob())
    assert result.returncode == EXIT_PASS, result.stdout + result.stderr
    assert "PASS" in result.stdout
    assert "FAIL" not in result.stdout


def test_double_run_fails(tmp_path: Path) -> None:
    """Two processes = the cameraboy incident. Must FAIL, not warn: one of the
    two is serving production from code nobody chose."""
    result = _run(tmp_path, _blob(procs=2))
    assert result.returncode == EXIT_FAIL
    assert "FAIL" in result.stdout
    assert "2 client_agent processes" in result.stdout


def test_double_run_warns_against_pkill(tmp_path: Path) -> None:
    """The obvious cleanup — `pkill -f client_agent` over ssh — matches the
    operator's own ssh command line and kills the session mid-write. The
    remediation hint must say so at the moment of failure, not in a doc."""
    result = _run(tmp_path, _blob(procs=3))
    assert "pkill" in result.stdout, "double-run message must warn against pkill -f"
    assert "exact PID" in result.stdout


def test_no_process_fails(tmp_path: Path) -> None:
    """Zero processes is its own failure: the unit may be `inactive` and no
    other check here would notice the appliance is simply gone."""
    result = _run(tmp_path, _blob(procs=0, active="inactive", sub="dead"))
    assert result.returncode == EXIT_FAIL
    assert "no client_agent process running" in result.stdout


def test_restart_loop_detected_via_auto_restart(tmp_path: Path) -> None:
    """The exact shape `is-active` hides. ActiveState=activating +
    SubState=auto-restart must FAIL even when NRestarts is still low, because
    a probe can land on the very first loop iteration."""
    result = _run(tmp_path, _blob(procs=0, active="activating", sub="auto-restart", restarts=1))
    assert result.returncode == EXIT_FAIL
    assert "restart loop" in result.stdout


def test_restart_loop_message_notes_is_active_blind_spot(tmp_path: Path) -> None:
    """Whoever reads this FAIL will have just seen `is-active` say something
    reassuring. Say why the two disagree, or the finding gets dismissed."""
    result = _run(tmp_path, _blob(active="activating", sub="auto-restart", restarts=4484))
    assert "never 'failed'" in result.stdout
    assert "journalctl" in result.stdout, "must tell the operator where to look next"


def test_high_restart_count_fails_even_when_momentarily_active(tmp_path: Path) -> None:
    """A loop probed during an up-swing looks `active`/`running`. The restart
    counter is what gives it away."""
    result = _run(tmp_path, _blob(active="active", sub="running", restarts=4484))
    assert result.returncode == EXIT_FAIL
    assert "4484 times" in result.stdout


def test_single_restart_warns_but_does_not_fail(tmp_path: Path) -> None:
    """One restart after an OOM or a transient platform 502 is normal
    operation. Failing on it would train operators to ignore this script."""
    result = _run(tmp_path, _blob(active="active", sub="running", restarts=1))
    assert result.returncode == EXIT_WARN
    assert "WARN" in result.stdout
    assert "FAIL" not in result.stdout


def test_unreachable_host_warns_rather_than_false_passing(tmp_path: Path) -> None:
    """An empty probe means the ssh failed. That must never read as PASS —
    a silent green on an unreachable box is the failure this script exists
    to prevent, one level up."""
    result = _run(tmp_path, "")
    assert result.returncode == EXIT_WARN
    assert "WARN" in result.stdout
    assert "PASS" not in result.stdout


def test_reboot_survival_passes_when_enabled_and_lingering(tmp_path: Path) -> None:
    result = _run(tmp_path, _blob())
    assert result.returncode == EXIT_PASS
    assert "survives reboot" in result.stdout


def test_enabled_without_linger_fails(tmp_path: Path) -> None:
    """The trap this check exists for. `is-enabled` says "enabled" and the unit
    is running right now, so the box looks entirely healthy — but without
    lingering systemd tears the user manager down at logout and never rebuilds
    it on a headless box. The unit simply never starts after a reboot."""
    result = _run(tmp_path, _blob(linger="no"))
    assert result.returncode == EXIT_FAIL
    assert "will NOT survive reboot" in result.stdout
    assert "Linger=no" in result.stdout
    assert "enable-linger" in result.stdout, "must give the fix, not just the diagnosis"


def test_lingering_but_unit_disabled_fails(tmp_path: Path) -> None:
    """The other half. Linger alone starts the user manager but nothing pulls
    a disabled unit into default.target."""
    result = _run(tmp_path, _blob(enabled="disabled"))
    assert result.returncode == EXIT_FAIL
    assert "not enabled" in result.stdout


def test_both_missing_reports_both_causes(tmp_path: Path) -> None:
    """Fixing one and rebooting only to find it still dead is the worst
    possible feedback loop — report both causes in one pass."""
    result = _run(tmp_path, _blob(enabled="disabled", linger="no"))
    assert result.returncode == EXIT_FAIL
    assert "not enabled" in result.stdout
    assert "Linger=no" in result.stdout


def test_root_layout_survives_reboot_enabled_without_linger(tmp_path: Path) -> None:
    """install.sh makes a system unit, which boots with no linger at all. cameraboy3-5 failed
    this check falsely from 2026-11-09: the probe asked only the user manager."""
    result = _run(tmp_path, _blob(layout="root", linger="no"))
    assert result.returncode == EXIT_PASS, result.stdout
    assert "system unit enabled" in result.stdout


def test_root_layout_disabled_unit_fails_and_names_the_system_fix(tmp_path: Path) -> None:
    result = _run(tmp_path, _blob(layout="root", enabled="disabled", linger="no"))
    assert result.returncode == EXIT_FAIL
    line = next(ln for ln in result.stdout.splitlines() if "check 3:" in ln)
    assert "sudo systemctl enable cctv-client" in line
    assert "--user" not in line and "linger" not in line.lower()


def test_root_layout_restart_loop_points_at_the_system_journal(tmp_path: Path) -> None:
    result = _run(tmp_path, _blob(layout="root", active="activating", sub="auto-restart"))
    line = next(ln for ln in result.stdout.splitlines() if "check 2:" in ln)
    assert "journalctl -u cctv-client" in line


def test_reboot_survival_failure_is_independent_of_running_state(tmp_path: Path) -> None:
    """A box can be perfectly healthy *now* and still be one unattended-upgrades
    reboot away from a silent outage. checks 1 and 2 must pass while 3 fails."""
    result = _run(tmp_path, _blob(procs=1, active="active", sub="running", linger="no"))
    assert result.returncode == EXIT_FAIL
    assert "PASS" in result.stdout, "checks 1 and 2 should still pass"
    assert "check 3" in result.stdout


def test_build_matching_checkout_passes(tmp_path: Path) -> None:
    result = _run(tmp_path, _blob())
    assert result.returncode == EXIT_PASS
    assert "check 4" in result.stdout


def test_checkout_ahead_of_install_fails(tmp_path: Path) -> None:
    """`git pull` without re-running the installer. The checkout then reports
    one commit while site-packages holds another, so `git rev-parse HEAD` on
    that box — the documented way to ask what is deployed — lies.

    Exactly what a tar-deploy left behind on cameraboy on 2026-07-20: checkout
    at 4488cf8, running code from 349845e.
    """
    result = _run(
        tmp_path,
        _blob(install_commit="4488cf8aaa", checkout_commit="1295403bbb"),
    )
    assert result.returncode == EXIT_FAIL
    assert "4488cf8" in result.stdout and "1295403" in result.stdout
    assert "install-user.sh" in result.stdout, "must name the remedy"


def test_modified_build_fails_even_when_commits_agree(tmp_path: Path) -> None:
    """The nastiest shape: install SHA and checkout SHA match perfectly, so
    every commit-based check is green — but the contents were hand-patched
    after install. Only the content hash sees it."""
    result = _run(tmp_path, _blob(modified="True"))
    assert result.returncode == EXIT_FAIL
    assert "zmodyfikowany" in result.stdout.lower() or "modified" in result.stdout.lower()


def test_missing_build_record_warns(tmp_path: Path) -> None:
    """A box installed before build recording existed. Unknown, not broken —
    WARN so it shows up as something to re-install without failing a fleet
    sweep that is otherwise healthy."""
    result = _run(tmp_path, _blob(install_commit="", modified=""))
    assert result.returncode == EXIT_WARN
    assert "WARN" in result.stdout


def test_missing_checkout_warns_rather_than_failing(tmp_path: Path) -> None:
    """An offline-tarball box legitimately has no git checkout. There is
    nothing to compare against, which is not the same as a mismatch."""
    result = _run(tmp_path, _blob(checkout_commit=""))
    assert result.returncode == EXIT_WARN
    assert "FAIL" not in result.stdout


def test_check_flag_runs_only_that_check(tmp_path: Path) -> None:
    result = _run(tmp_path, _blob(procs=2, restarts=4484), "--check", "1", "cameraboy")
    assert "check 1" in result.stdout
    assert "check 2" not in result.stdout


def test_missing_host_exits_usage(tmp_path: Path) -> None:
    fake = _fake_ssh(tmp_path, _blob())
    result = subprocess.run(
        [str(AUDIT)],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin:/usr/local/bin", "SSH": str(fake), "HOSTS": ""},
        check=False,
    )
    assert result.returncode == 64
    assert "usage" in result.stderr


def test_multiple_hosts_are_all_audited(tmp_path: Path) -> None:
    """One unreachable or broken box must not abort the fan-out — that is why
    `set -e` is deliberately off."""
    result = _run(tmp_path, _blob(procs=2), "boxa", "boxb")
    assert "boxa" in result.stdout
    assert "boxb" in result.stdout


def _stubbed_probe_ssh(tmp_path: Path, panel: str = "127.0.0.1:8080") -> Path:
    """A fake ssh that *executes* the received remote script against stubbed
    pgrep/systemctl/loginctl/id/git/ss and a fake $HOME laid out like a healthy box."""
    stub = tmp_path / "bin"
    stub.mkdir()
    # The test host's own listeners must not decide check 15.
    (stub / "ss").write_text(
        f'#!/usr/bin/env bash\n[[ "$*" == *":8080"* ]] && echo "LISTEN 0 2048 {panel} 0.0.0.0:*"\n'
        "exit 0\n"
    )

    # A fake $HOME so the probe's layout detection (venv + checkout) has
    # something to find, without touching the real one. This also makes the
    # check-4 probe lines execute — they contain a heredoc nested inside the
    # outer remote heredoc, the single riskiest quoting construct in the file.
    fake_home = tmp_path / "home"
    venv_bin = fake_home / ".local/share/cctv-client/bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "python").write_text(
        "#!/usr/bin/env bash\necho 'cd87eb8aaa False'\n"  # commit + modified
    )
    (venv_bin / "python").chmod(0o755)
    (fake_home / "cctv-gpu-engine" / ".git").mkdir(parents=True)

    (stub / "git").write_text("#!/usr/bin/env bash\necho cd87eb8aaa\n")
    (stub / "pgrep").write_text("#!/usr/bin/env bash\necho 1\n")
    (stub / "id").write_text("#!/usr/bin/env bash\necho cameraboy\n")
    # Echoes the user it was given, so a mangled $(id -un) yields an empty or
    # wrong value rather than silently still saying "yes".
    (stub / "loginctl").write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$2" == "cameraboy" ]]; then echo yes; else echo "BAD_USER:$2"; fi\n'
    )
    (stub / "systemctl").write_text(
        "#!/usr/bin/env bash\n"
        'case "$*" in\n'
        "  *is-enabled*) echo enabled ;;\n"
        "  *ActiveState*) echo active ;;\n"
        "  *SubState*) echo running ;;\n"
        "  *NRestarts*) echo 0 ;;\n"
        "esac\n"
    )
    for f in stub.iterdir():
        f.chmod(0o755)

    fake = tmp_path / "fake-ssh"
    fake.write_text(
        f'#!/usr/bin/env bash\ncmd="${{@: -1}}"\nexport PATH="{stub}:$PATH"\n'
        f'export HOME="{fake_home}"\neval "$cmd"\n'
    )
    fake.chmod(0o755)
    return fake


def _run_probe(
    tmp_path: Path,
    *,
    ufw: str | None = "ENABLED=yes\n",
    sshd_main: str = "Include sshd_config.d/*.conf\nKbdInteractiveAuthentication no\n",
    dropins: dict[str, str] | None = None,
    unreadable: tuple[str, ...] = (),
    panel: str = "127.0.0.1:8080",
) -> subprocess.CompletedProcess[str]:
    """Run the real probe against a fake /etc (ufw.conf + sshd_config and its
    drop-ins). Default is a hardened box: ufw on, key-only drop-in."""
    etc = tmp_path / "etc"
    dropin_dir = etc / "ssh" / "sshd_config.d"
    dropin_dir.mkdir(parents=True)
    (etc / "ufw").mkdir()
    if ufw is not None:
        (etc / "ufw" / "ufw.conf").write_text(ufw)
    (etc / "ssh" / "sshd_config").write_text(sshd_main)
    if dropins is None:
        dropins = {"10-key-only.conf": "PasswordAuthentication no\n"}
    for name, body in dropins.items():
        (dropin_dir / name).write_text(body)
    for name in unreadable:
        (dropin_dir / name).chmod(0)
    return subprocess.run(
        [str(AUDIT), "cameraboy"],
        capture_output=True,
        text=True,
        env={
            "PATH": "/usr/bin:/bin:/usr/local/bin",
            "SSH": str(_stubbed_probe_ssh(tmp_path, panel)),
            "UFW_CONF": str(etc / "ufw" / "ufw.conf"),
            "SSHD_CONFIG": str(etc / "ssh" / "sshd_config"),
        },
        check=False,
    )


def _line(stdout: str, check: int) -> str:
    return next((ln for ln in stdout.splitlines() if f"check {check}:" in ln), "")


def test_probe_script_actually_executes_against_stubbed_remote(tmp_path: Path) -> None:
    """Regression: the probe used to be a double-quoted ssh argument, and the
    escaping mangled the nested ``$(id -un)`` inside the linger lookup. Every
    box then reported ``Linger=`` empty → a FAIL on correctly-configured hosts.

    A canned-blob fake ssh cannot catch that class of bug — it never runs the
    script. So this fake *executes* the received remote script against stubbed
    pgrep/systemctl/loginctl/id, which is what a real box would do. Any future
    quoting regression in the probe fails here instead of on a live host.
    """
    result = _run_probe(tmp_path)

    assert result.returncode == EXIT_PASS, result.stdout + result.stderr
    assert "survives reboot" in result.stdout, (
        f"nested $(id -un) must survive transport to the remote shell; got: {result.stdout}"
    )
    assert "BAD_USER" not in result.stdout
    # check 4's heredoc-inside-a-heredoc survived, and its two values parsed
    # apart into commit + modified rather than collapsing into one string.
    assert "cd87eb8" in result.stdout, (
        f"check 4 probe must round-trip the install commit; got: {result.stdout}"
    )
    assert "unmodified" in result.stdout


def test_probe_uses_bracket_trick_against_self_match() -> None:
    """Without the bracket, the pattern matches the probe's own remote command
    line and every box reports a phantom extra process — turning check 1 into
    a permanent false FAIL."""
    assert "client_agent[.]appliance" in _text()


def test_script_is_read_only(tmp_path: Path) -> None:
    """Remediation is deliberately manual: stopping the wrong process
    mid-recording is worse than the drift it fixes, and choosing correctly
    needs a human to read the two start times.

    Asserted against what the script actually *sends to the box*, not against
    its source text — the source legitimately says "pkill" in a comment and in
    the remediation hint (see the double-run test), so a substring scan would
    fail on correct code while still missing a mutation built up at runtime.
    """
    capture = tmp_path / "sent"
    fake = tmp_path / "fake-ssh"
    # Capture BOTH argv and stdin: the remote script body travels on stdin, so
    # an argv-only capture would inspect almost nothing and pass vacuously.
    fake.write_text(
        "#!/usr/bin/env bash\n"
        f'printf "%s\\n" "$@" >> {capture}\n'
        f"cat >> {capture}\n"
        "printf 'PROC_COUNT=1\\nACTIVE_STATE=active\\nSUB_STATE=running\\n"
        "N_RESTARTS=0\\nUNIT_ENABLED=enabled\\nLINGER=yes\\n'\n"
    )
    fake.chmod(0o755)

    subprocess.run(
        [str(AUDIT), "cameraboy"],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin:/usr/local/bin", "SSH": str(fake)},
        check=False,
    )

    sent = capture.read_text()
    assert "pgrep" in sent, "probe should have run"
    for mutating in ("pkill", "kill ", "rm ", "systemctl --user restart", "systemctl --user stop"):
        assert mutating not in sent, f"audit must stay read-only; remote command had {mutating!r}"


# checks 5 and 6 - the box is closed to the client LAN.
#
# Source incident (2026-11-09, cameraboy): ufw inactive and sshd taking
# passwords, so the unauthenticated panel on 0.0.0.0:8080 (live camera
# snapshots) and a password SSH login were open to everyone on the client's
# LAN. checks 1-4 were green the whole time.


def test_healthy_box_reports_firewall_and_ssh(tmp_path: Path) -> None:
    result = _run(tmp_path, _blob())
    assert result.returncode == EXIT_PASS, result.stdout
    assert _line(result.stdout, 5).startswith("PASS")
    assert _line(result.stdout, 6).startswith("PASS")


def test_ufw_disabled_fails_and_names_the_fix(tmp_path: Path) -> None:
    result = _run(tmp_path, _blob(ufw="no"))
    assert result.returncode == EXIT_FAIL
    assert _line(result.stdout, 5).startswith("FAIL")
    assert "harden-appliance.sh" in _line(result.stdout, 5)


def test_ufw_not_installed_fails(tmp_path: Path) -> None:
    result = _run(tmp_path, _blob(ufw="missing"))
    assert result.returncode == EXIT_FAIL
    assert _line(result.stdout, 5).startswith("FAIL")


def test_ufw_conf_unreadable_warns(tmp_path: Path) -> None:
    result = _run(tmp_path, _blob(ufw="unreadable"))
    assert result.returncode == EXIT_WARN
    assert _line(result.stdout, 5).startswith("WARN")


def test_ssh_password_login_fails_and_names_the_fix(tmp_path: Path) -> None:
    result = _run(tmp_path, _blob(ssh_password="yes"))
    assert result.returncode == EXIT_FAIL
    assert _line(result.stdout, 6).startswith("FAIL")
    assert "harden-appliance.sh" in _line(result.stdout, 6)


def test_ssh_without_any_setting_fails_because_sshd_defaults_to_yes(tmp_path: Path) -> None:
    """cameraboy's real state: no PasswordAuthentication line anywhere."""
    result = _run(tmp_path, _blob(ssh_password=""))
    assert result.returncode == EXIT_FAIL
    assert _line(result.stdout, 6).startswith("FAIL")


def test_ssh_unreadable_dropin_warns_instead_of_guessing(tmp_path: Path) -> None:
    result = _run(
        tmp_path,
        _blob(ssh_password="", ssh_unreadable="/etc/ssh/sshd_config.d/50-cloud-init.conf"),
    )
    assert result.returncode == EXIT_WARN
    assert _line(result.stdout, 6).startswith("WARN")
    assert "50-cloud-init.conf" in _line(result.stdout, 6)


def test_box_without_sshd_passes_check_6(tmp_path: Path) -> None:
    result = _run(tmp_path, _blob(sshd="missing", ssh_password=""))
    assert _line(result.stdout, 6).startswith("PASS")


def test_probe_finds_key_only_dropin_before_cloud_init(tmp_path: Path) -> None:
    """sshd keeps the FIRST value it reads; Ubuntu's sshd_config includes the
    drop-ins at the top, in lexical order, so 10-key-only beats 50-cloud-init."""
    result = _run_probe(
        tmp_path,
        dropins={
            "10-key-only.conf": "PasswordAuthentication no\n",
            "50-cloud-init.conf": "PasswordAuthentication yes\n",
        },
    )
    assert _line(result.stdout, 6).startswith("PASS"), result.stdout


def test_probe_earlier_dropin_wins_over_key_only(tmp_path: Path) -> None:
    result = _run_probe(
        tmp_path,
        dropins={
            "05-legacy.conf": "PasswordAuthentication yes\n",
            "10-key-only.conf": "PasswordAuthentication no\n",
        },
    )
    assert _line(result.stdout, 6).startswith("FAIL"), result.stdout


def test_probe_setting_before_include_wins(tmp_path: Path) -> None:
    result = _run_probe(
        tmp_path, sshd_main="PasswordAuthentication yes\nInclude sshd_config.d/*.conf\n"
    )
    assert _line(result.stdout, 6).startswith("FAIL"), result.stdout


def test_probe_ignores_settings_inside_match_blocks(tmp_path: Path) -> None:
    """A Match block applies only to matching connections; the global value is
    whatever was set before the first Match (here: nothing, so yes)."""
    result = _run_probe(
        tmp_path,
        sshd_main=(
            "Include sshd_config.d/*.conf\nMatch User backup\n    PasswordAuthentication no\n"
        ),
        dropins={},
    )
    assert _line(result.stdout, 6).startswith("FAIL"), result.stdout


def test_probe_accepts_equals_mixed_case_and_no_trailing_newline(tmp_path: Path) -> None:
    result = _run_probe(tmp_path, dropins={"10-key-only.conf": "passwordauthentication=No"})
    assert _line(result.stdout, 6).startswith("PASS"), result.stdout


def test_probe_reports_cameraboy_before_hardening(tmp_path: Path) -> None:
    result = _run_probe(tmp_path, ufw="ENABLED=no\n", dropins={})
    assert result.returncode == EXIT_FAIL
    assert _line(result.stdout, 5).startswith("FAIL"), result.stdout
    assert _line(result.stdout, 6).startswith("FAIL"), result.stdout


def test_probe_reports_missing_ufw(tmp_path: Path) -> None:
    result = _run_probe(tmp_path, ufw=None)
    assert _line(result.stdout, 5).startswith("FAIL"), result.stdout


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-000 file")
def test_probe_unreadable_dropin_warns(tmp_path: Path) -> None:
    result = _run_probe(
        tmp_path,
        dropins={"05-secret.conf": "PasswordAuthentication no\n"},
        unreadable=("05-secret.conf",),
    )
    assert _line(result.stdout, 6).startswith("WARN"), result.stdout
    assert "05-secret.conf" in _line(result.stdout, 6)


# check 15 - the panel listens on localhost only.
#
# Audit 2026-12 (leads 6-8): the panel has no login and listened on 0.0.0.0:8080,
# kept off the client LAN only by ufw. It now binds 127.0.0.1 and operators use
# an SSH tunnel; this catches a box still running the old code or a hand edit.


def test_panel_on_localhost_passes_check_15(tmp_path: Path) -> None:
    result = _run(tmp_path, _blob())
    assert result.returncode == EXIT_PASS, result.stdout
    assert _line(result.stdout, 15).startswith("PASS")


@pytest.mark.parametrize(
    "listen", ["0.0.0.0:8080", "*:8080", "[::]:8080", "127.0.0.1:8080 192.168.88.96:8080"]
)
def test_panel_beyond_localhost_fails_and_names_the_address(tmp_path: Path, listen: str) -> None:
    result = _run(tmp_path, _blob(panel_listen=listen))
    assert result.returncode == EXIT_FAIL
    line = _line(result.stdout, 15)
    assert line.startswith("FAIL"), result.stdout
    assert listen.split()[-1] in line


def test_probe_reads_the_panel_listener(tmp_path: Path) -> None:
    assert _line(_run_probe(tmp_path / "local").stdout, 15).startswith("PASS")
    wide = _run_probe(tmp_path / "wide", panel="0.0.0.0:8080")
    assert _line(wide.stdout, 15).startswith("FAIL"), wide.stdout
