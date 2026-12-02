"""Tests for the standalone appliance entrypoint (issue #23).

The appliance is the non-Docker entrypoint: a CLI that reads env from disk
(``/etc/cctv-client/{cameras,r2}.env`` by default), defaults
``RECORDINGS_DIR`` to the XDG state dir, and serves the same Flask app the
Docker entrypoint serves — but through waitress (multithreaded WSGI),
not Werkzeug's dev server.

Mocks live only at boundaries: filesystem (via ``tmp_path``), ``waitress.serve``,
the R2 client. The Flask app and ``build_app`` are real — refactoring
should not break these tests.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

# ----- 1. load_env_files: KEY=VALUE pairs are written into environ -----


def test_load_env_files_reads_key_value_pairs_from_cameras_env(tmp_path: Path) -> None:
    """``cameras.env`` is the operator's camera credentials file. Format
    matches ``EnvironmentFile=`` in systemd: ``KEY=VALUE`` per line.

    The function writes parsed pairs into the supplied ``environ`` mapping
    (kept injectable so tests don't mutate ``os.environ``).
    """
    from client_agent.appliance import load_env_files

    (tmp_path / "cameras.env").write_text("RTSP_DEFAULT_USER=admin\nRTSP_DEFAULT_PASS=secret\n")
    environ: dict[str, str] = {}

    load_env_files(tmp_path, environ)

    assert environ["RTSP_DEFAULT_USER"] == "admin"
    assert environ["RTSP_DEFAULT_PASS"] == "secret"


def test_load_env_files_is_noop_when_env_dir_missing(tmp_path: Path) -> None:
    """Operator may not have run install.sh yet, or the directory may be
    empty on first boot. The loader must not crash — the appliance still
    starts and reads env from ``os.environ`` (e.g. systemd EnvironmentFile=
    or shell ``export``)."""
    from client_agent.appliance import load_env_files

    environ: dict[str, str] = {}
    load_env_files(tmp_path / "does-not-exist", environ)

    assert environ == {}


def test_load_env_files_does_not_overwrite_existing_environ(tmp_path: Path) -> None:
    """Mirrors systemd's ``EnvironmentFile=`` semantics: variables already
    set in the process env take precedence over values in the file, so a
    systemd ``EnvironmentFile=`` (or a shell ``export``) is never silently
    overridden by ``cameras.env`` on disk."""
    from client_agent.appliance import load_env_files

    (tmp_path / "cameras.env").write_text("RTSP_DEFAULT_USER=from-file\n")
    environ = {"RTSP_DEFAULT_USER": "from-process-env"}

    load_env_files(tmp_path, environ)

    assert environ["RTSP_DEFAULT_USER"] == "from-process-env"


def test_load_env_files_skips_blank_lines_and_comments(tmp_path: Path) -> None:
    """Operators copy-paste env files from documentation; comments (``#``)
    and blank lines must be tolerated, not parsed as ``KEY=VALUE``."""
    from client_agent.appliance import load_env_files

    (tmp_path / "cameras.env").write_text(
        "# Camera credentials\n\nRTSP_DEFAULT_USER=admin\n  \n# trailing comment\n"
    )
    environ: dict[str, str] = {}

    load_env_files(tmp_path, environ)

    assert environ == {"RTSP_DEFAULT_USER": "admin"}


# ----- authenticated_rtsp_url: re-attach cameras.env creds for the buffer recorder -----


def test_authenticated_rtsp_url_injects_creds_from_environ() -> None:
    """The platform hands back credential-free URLs (#22); the buffer recorder
    must re-attach the operator's ``cameras.env`` creds or ffmpeg 401s on every
    ONVIF-discovered camera and the recorder respawns forever, buffering nothing.
    Password specials are percent-encoded."""
    from client_agent.appliance import authenticated_rtsp_url

    environ = {"RTSP_DEFAULT_USER": "admin", "RTSP_DEFAULT_PASS": "Dummy#Pass12"}
    url = "rtsp://192.168.88.89:554/unicast/c1/s0/live"

    assert (
        authenticated_rtsp_url(url, environ, {"192.168.88.89"})
        == "rtsp://admin:Dummy%23Pass12@192.168.88.89:554/unicast/c1/s0/live"
    )


def test_authenticated_rtsp_url_noop_when_no_creds_configured() -> None:
    """No creds in the environ for the host → URL returned untouched (ffmpeg's
    401 is a clearer signal than a silent rewrite)."""
    from client_agent.appliance import authenticated_rtsp_url

    url = "rtsp://192.168.88.89:554/unicast/c1/s0/live"

    assert authenticated_rtsp_url(url, {}, {"192.168.88.89"}) == url


def test_authenticated_rtsp_url_noop_when_already_credentialed() -> None:
    """A URL that already carries userinfo (e.g. a hardcoded per-camera URL) is
    left alone, so the env default creds never clobber an explicit one."""
    from client_agent.appliance import authenticated_rtsp_url

    environ = {"RTSP_DEFAULT_USER": "admin", "RTSP_DEFAULT_PASS": "envpass"}
    url = "rtsp://cam:hardcoded@192.168.1.198:554/V_ENC_000"

    assert authenticated_rtsp_url(url, environ, {"192.168.1.198"}) == url


def test_authenticated_rtsp_url_keeps_the_default_pair_from_hosts_discovery_did_not_find() -> None:
    """Audit 2026-12, lead 10: a tenant can set any rtsp:// URL on its camera, and
    the recorder sent the site's default camera password to whatever host it
    named. The default pair goes only to hosts discovery found on the box's LAN;
    the operator's per-IP pair still goes to its own IP."""
    from client_agent.appliance import authenticated_rtsp_url

    environ = {
        "RTSP_DEFAULT_USER": "admin",
        "RTSP_DEFAULT_PASS": "dummy-default",
        "RTSP_CAM_192_168_50_2_USER": "cam2",
        "RTSP_CAM_192_168_50_2_PASS": "dummy-cam2",
    }
    found = {"192.168.88.85"}

    for url in ("rtsp://203.0.113.9:554/x", "rtsp://192.168.88.200:554/x", "rtsp://cam.example/x"):
        assert authenticated_rtsp_url(url, environ, found) == url
    assert (
        authenticated_rtsp_url("rtsp://192.168.50.2:554/x", environ, found)
        == "rtsp://cam2:dummy-cam2@192.168.50.2:554/x"
    )


# ----- 2. default_recordings_dir: XDG state dir -----


def test_default_recordings_dir_uses_xdg_state_home_when_set() -> None:
    """``$XDG_STATE_HOME/cctv-client/recordings`` per the XDG Base Directory
    spec — recordings are persistent state, not cache, so they belong in
    state-dir not cache-dir. Operator can override with ``RECORDINGS_DIR``
    in env (handled later, not here)."""
    from client_agent.appliance import default_recordings_dir

    environ = {"XDG_STATE_HOME": "/var/lib/xdg-state", "HOME": "/home/operator"}

    result = default_recordings_dir(environ)

    assert result == Path("/var/lib/xdg-state/cctv-client/recordings")


def test_default_recordings_dir_falls_back_to_home_local_state() -> None:
    """When ``XDG_STATE_HOME`` is unset (the typical case on a vanilla
    distro), the spec mandates ``$HOME/.local/state``."""
    from client_agent.appliance import default_recordings_dir

    environ = {"HOME": "/home/operator"}

    result = default_recordings_dir(environ)

    assert result == Path("/home/operator/.local/state/cctv-client/recordings")


# ----- 2b. BUFFER_HOURS boot validation (issue #30) -----


def test_parse_buffer_hours_defaults_to_1_when_unset() -> None:
    """1 hour is the dev/MVP default. Production overrides to 8+ in
    platform.env. Default lives in the parser so missing env doesn't crash
    appliance boot — the operator gets a working rolling buffer either way."""
    from client_agent.appliance import parse_buffer_hours

    assert parse_buffer_hours({}) == 1


def test_parse_buffer_hours_accepts_positive_integer() -> None:
    """Numeric env values parse cleanly. Operator on production hardware
    sets ``BUFFER_HOURS=8`` (or higher) to keep more history available
    for forensic task requests."""
    from client_agent.appliance import parse_buffer_hours

    assert parse_buffer_hours({"BUFFER_HOURS": "8"}) == 8


def test_parse_buffer_hours_rejects_non_numeric() -> None:
    """Operator typo (e.g. ``BUFFER_HOURS=eight``) must fail fast at boot,
    not 30 minutes later when the first trim cycle hits an int(...) cast.
    The error message has to name the var and the bad value so
    ``journalctl -u cctv-client`` points at the fix."""
    import pytest

    from client_agent.appliance import parse_buffer_hours

    with pytest.raises(ValueError, match="BUFFER_HOURS"):
        parse_buffer_hours({"BUFFER_HOURS": "eight"})


def test_parse_buffer_hours_rejects_zero_and_negative() -> None:
    """``BUFFER_HOURS=0`` would mean "delete every chunk immediately",
    which is logically a misconfig (no task could ever find footage).
    Negative is also a typo. Both fail at boot rather than producing an
    appliance that silently drops every chunk."""
    import pytest

    from client_agent.appliance import parse_buffer_hours

    with pytest.raises(ValueError, match="BUFFER_HOURS"):
        parse_buffer_hours({"BUFFER_HOURS": "0"})
    with pytest.raises(ValueError, match="BUFFER_HOURS"):
        parse_buffer_hours({"BUFFER_HOURS": "-3"})


# ----- 2b. parse_positive_int_env: cold-start fallback for #85 settings -----


def test_parse_positive_int_env_returns_default_when_unset() -> None:
    """The three new runtime settings (poll/heartbeat interval, upload chunk
    bytes) get env cold-start fallbacks so the box has sane values before the
    first register/heartbeat lands (#85). Unset → the caller's default."""
    from client_agent.appliance import parse_positive_int_env

    assert parse_positive_int_env({}, "POLLING_INTERVAL_SECONDS", default=5) == 5
    assert parse_positive_int_env({"X": ""}, "X", default=30) == 30


def test_parse_positive_int_env_parses_a_set_value() -> None:
    """An operator override in ``platform.env`` wins over the default until the
    platform delivers its own value."""
    from client_agent.appliance import parse_positive_int_env

    assert (
        parse_positive_int_env(
            {"POLLING_INTERVAL_SECONDS": "9"}, "POLLING_INTERVAL_SECONDS", default=5
        )
        == 9
    )


def test_parse_positive_int_env_rejects_bad_values() -> None:
    """A typo fails fast at boot (systemd surfaces the unit failure) rather
    than casting to int inside a daemon thread 30 min later — same contract
    as ``parse_buffer_hours``."""
    import pytest

    from client_agent.appliance import parse_positive_int_env

    with pytest.raises(ValueError, match="POLL"):
        parse_positive_int_env({"POLL": "five"}, "POLL", default=5)
    with pytest.raises(ValueError, match="POLL"):
        parse_positive_int_env({"POLL": "0"}, "POLL", default=5)


# ----- 3. CLI parser -----


def test_parse_args_defaults_match_systemd_install_layout() -> None:
    """No CLI args → defaults align with the install layout described in
    the plan: ``/etc/cctv-client`` for env files (matches the systemd
    ``EnvironmentFile=`` path) and foreground mode (matches
    ``Type=simple``)."""
    from client_agent.appliance import parse_args

    args = parse_args([])

    assert args.env_dir == Path("/etc/cctv-client")
    assert args.foreground is True


def test_parse_args_accepts_env_dir_override() -> None:
    """Operator running on dev box without root needs to point at a local
    env-dir."""
    from client_agent.appliance import parse_args

    args = parse_args(["--env-dir", "/home/dev/cctv-config"])

    assert args.env_dir == Path("/home/dev/cctv-config")


# ----- 4. main(): full wire-up serves on :8080 via waitress -----


def test_main_serves_built_app_on_8080_via_waitress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end wire-up of the appliance entrypoint:

    1. Reads env files from ``--env-dir``.
    2. Resolves a recordings dir (defaulting to XDG state dir; here we
       point HOME at a tmp_path so the test never writes to the user's
       real ``~/.local/state``).
    3. Builds the Flask app via the shared ``build_app`` helper — the
       same one Docker uses, so a regression that broke it would fail
       both entrypoints.
    4. Hands the app to ``waitress.serve(host=127.0.0.1, port=8080)``: the panel
       has no login, so operators reach it only through an SSH tunnel, and it
       answers only to the Host names that tunnel produces (DNS rebinding).

    We mock ``waitress.serve`` (boundary — would otherwise bind a real
    socket). ``build_app`` no longer touches R2 (#29), so nothing else needs
    mocking here even though the env-dir carries a leftover ``r2.env``.
    """
    env_dir = tmp_path / "etc-cctv-client"
    env_dir.mkdir()
    (env_dir / "r2.env").write_text(
        "R2_ENDPOINT=https://acct.r2.cloudflarestorage.com\n"
        "R2_ACCESS_KEY_ID=AK-test\n"
        "R2_SECRET_ACCESS_KEY=SK-test\n"
        "R2_BUCKET=surveillance-data\n"
    )
    (env_dir / "cameras.env").write_text("RTSP_DEFAULT_USER=admin\nRTSP_DEFAULT_PASS=secret\n")

    # Point HOME at tmp_path so the XDG fallback writes the recordings
    # dir under the test sandbox, not the user's real home.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    monkeypatch.delenv("RECORDINGS_DIR", raising=False)
    # Strip pre-existing R2_* from the test env so the test asserts the
    # appliance loaded creds *from the file*, not from inherited env.
    for k in ("R2_ENDPOINT", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET"):
        monkeypatch.delenv(k, raising=False)

    with (
        patch("client_agent.appliance.serve") as serve,
    ):
        from client_agent.appliance import main

        main(["--env-dir", str(env_dir)])

    # waitress.serve called once with host/port the Dockerfile exposes.
    serve.assert_called_once()
    args, kwargs = serve.call_args
    served_app = args[0] if args else kwargs.get("app")
    # Sanity: it's a Flask app (real, not a Mock — build_app wasn't faked)
    from flask import Flask

    assert isinstance(served_app, Flask)
    assert kwargs.get("host") == "127.0.0.1"
    assert kwargs.get("port") == 8080
    client = served_app.test_client()
    assert client.get("/", headers={"Host": "localhost:8080"}).status_code == 200
    assert client.get("/", headers={"Host": "rebind.example.invalid:8080"}).status_code == 400

    # Recordings root was created idempotently under XDG state dir.
    assert (tmp_path / ".local" / "state" / "cctv-client" / "recordings").is_dir()


# ----- 5. platform integration adapter (issue #26) -----


def _make_camera(ip: str = "192.168.50.2") -> object:
    """Build a real DiscoveredCamera so the test exercises the adapter's
    real serialization path (not a MagicMock that always returns truthy)."""
    from client_agent.discovery import DiscoveredCamera

    return DiscoveredCamera(
        ip=ip,
        port=554,
        vendor="Hikvision",
        model="DS-2CD2143G2-IS",
        rtsp_url=f"rtsp://{ip}:554/Streaming/Channels/101",
    )


def test_camera_to_push_dict_emits_needs_manual_url_flag() -> None:
    """A URL-less camera (Tuya #38 / Unknown-vendor #37) must reach the
    platform carrying ``needs_manual_url=True`` so the operator can paste the
    per-device URI on the /cameras page — not be silently dropped (#70). A
    normal URL-ful camera carries the flag as ``False`` so the platform has an
    explicit signal either way."""
    from client_agent.appliance import _camera_to_push_dict
    from client_agent.discovery import DiscoveredCamera

    manual = DiscoveredCamera(
        ip="192.168.88.83",
        port=554,
        vendor="Unknown (nginx-RTSP / per-device URI)",
        model="",
        rtsp_url="",
        discovery_method="rtsp-scan",
        needs_manual_url=True,
    )
    manual_dict = _camera_to_push_dict(manual)
    assert manual_dict["needs_manual_url"] is True
    assert manual_dict["rtsp_url"] == ""

    normal_dict = _camera_to_push_dict(_make_camera())
    assert normal_dict["needs_manual_url"] is False


def test_run_platform_session_registers_pushes_and_heartbeats() -> None:
    """Single iteration of the platform loop hits all three endpoints in
    the right order. ``run_platform_session`` is the testable unit; the
    production heartbeat loop wraps this in ``while True: sleep(30); ...``
    (covered separately, not in this unit test)."""
    import httpx
    import respx

    from client_agent.appliance import run_platform_session
    from client_agent.platform import PlatformClient

    discover_fn = lambda: [_make_camera()]  # noqa: E731
    recorder_factory = lambda: MagicMock()  # noqa: E731

    with respx.mock(base_url="https://platform.example") as mock:
        register_route = mock.post("/appliance/register").mock(
            return_value=httpx.Response(
                200, json={"appliance_id": "app-1", "tenant_id": "tenant-1"}
            )
        )
        push_route = mock.post("/appliance/cameras").mock(return_value=httpx.Response(204))
        heartbeat_route = mock.post("/appliance/heartbeat").mock(
            return_value=httpx.Response(200, json={"config": {"cameras": []}})
        )
        client = PlatformClient(base_url="https://platform.example", token="tok")

        run_platform_session(
            platform_client=client,
            discover_fn=discover_fn,
            recorder_factory=recorder_factory,
            environ={"HOSTNAME": "cctv-mini-01"},
        )

    assert register_route.called
    assert push_route.called
    assert heartbeat_route.called


def test_run_platform_session_applies_settings_from_register_and_heartbeat() -> None:
    """The platform ships a ``settings`` block in both the register and the
    heartbeat response (#85). A session must feed both to the runtime-config
    applier — register so the box is correct from beat zero, heartbeat so
    every subsequent admin edit lands. On-change dedup is the applier's job;
    the session just hands each block over in order."""
    import httpx
    import respx

    from client_agent.appliance import run_platform_session
    from client_agent.platform import PlatformClient

    applied: list[dict | None] = []

    class RecordingRuntimeConfig:
        heartbeat_interval_seconds = 30

        def apply(self, settings: dict | None) -> dict:
            applied.append(settings)
            return {}

    register_settings = {"buffer_hours": 8, "polling_interval_seconds": 7}
    heartbeat_settings = {"buffer_hours": 12, "upload_chunk_bytes": 10_485_760}

    with respx.mock(base_url="https://platform.example") as mock:
        mock.post("/appliance/register").mock(
            return_value=httpx.Response(
                200,
                json={
                    "appliance_id": "a",
                    "tenant_id": "t",
                    "settings": register_settings,
                },
            )
        )
        mock.post("/appliance/cameras").mock(return_value=httpx.Response(204))
        mock.post("/appliance/heartbeat").mock(
            return_value=httpx.Response(
                200, json={"config": {"cameras": [], "settings": heartbeat_settings}}
            )
        )
        client = PlatformClient(base_url="https://platform.example", token="tok")

        run_platform_session(
            platform_client=client,
            discover_fn=lambda: [_make_camera()],
            recorder_factory=lambda: MagicMock(),
            environ={},
            runtime_config=RecordingRuntimeConfig(),
        )

    # Register block applied first, then the heartbeat block.
    assert applied == [register_settings, heartbeat_settings]


def test_run_platform_session_logs_applied_settings_deltas(caplog) -> None:
    """A config change that reaches the box must leave a trace in the journal.

    ``RuntimeConfig.apply`` returns exactly the keys that changed so the caller
    can log the delta, but both call sites used to discard the return value.
    That made platform→box config propagation unobservable: proving a value had
    landed meant timing heartbeat sleep gaps in journald by hand. An empty
    delta (the steady-state case, every beat) must stay silent — otherwise the
    log fills with no-ops and the signal is worth nothing."""
    import httpx
    import respx

    from client_agent.appliance import run_platform_session
    from client_agent.platform import PlatformClient

    register_delta = {"buffer_hours": 5}
    heartbeat_delta = {"heartbeat_interval_seconds": 25}
    deltas = [register_delta, heartbeat_delta]

    class DeltaReturningRuntimeConfig:
        heartbeat_interval_seconds = 30

        def apply(self, settings: dict | None) -> dict:
            return deltas.pop(0) if deltas else {}

    with respx.mock(base_url="https://platform.example") as mock:
        mock.post("/appliance/register").mock(
            return_value=httpx.Response(
                200, json={"appliance_id": "a", "tenant_id": "t", "settings": {"buffer_hours": 5}}
            )
        )
        mock.post("/appliance/cameras").mock(return_value=httpx.Response(204))
        mock.post("/appliance/heartbeat").mock(
            return_value=httpx.Response(
                200,
                json={"config": {"cameras": [], "settings": {"heartbeat_interval_seconds": 25}}},
            )
        )
        client = PlatformClient(base_url="https://platform.example", token="tok")

        with caplog.at_level(logging.INFO, logger="client_agent.appliance"):
            run_platform_session(
                platform_client=client,
                discover_fn=lambda: [_make_camera()],
                recorder_factory=lambda: MagicMock(),
                environ={},
                runtime_config=DeltaReturningRuntimeConfig(),
            )

    messages = [r.getMessage() for r in caplog.records]
    register_logs = [m for m in messages if "buffer_hours" in m and "5" in m]
    heartbeat_logs = [m for m in messages if "heartbeat_interval_seconds" in m and "25" in m]
    assert register_logs, f"register-delivered delta not logged; got {messages}"
    assert heartbeat_logs, f"heartbeat-delivered delta not logged; got {messages}"


def test_run_platform_session_does_not_log_when_settings_unchanged(caplog) -> None:
    """Steady state is the common case: the same settings arrive on every beat
    and ``apply`` returns an empty delta. Logging that would bury the real
    changes, so an empty delta must produce no config line at all."""
    import httpx
    import respx

    from client_agent.appliance import run_platform_session
    from client_agent.platform import PlatformClient

    class NoDeltaRuntimeConfig:
        heartbeat_interval_seconds = 30

        def apply(self, settings: dict | None) -> dict:
            return {}

    with respx.mock(base_url="https://platform.example") as mock:
        mock.post("/appliance/register").mock(
            return_value=httpx.Response(
                200, json={"appliance_id": "a", "tenant_id": "t", "settings": {"buffer_hours": 5}}
            )
        )
        mock.post("/appliance/cameras").mock(return_value=httpx.Response(204))
        mock.post("/appliance/heartbeat").mock(
            return_value=httpx.Response(
                200, json={"config": {"cameras": [], "settings": {"buffer_hours": 5}}}
            )
        )
        client = PlatformClient(base_url="https://platform.example", token="tok")

        with caplog.at_level(logging.INFO, logger="client_agent.appliance"):
            run_platform_session(
                platform_client=client,
                discover_fn=lambda: [_make_camera()],
                recorder_factory=lambda: MagicMock(),
                environ={},
                runtime_config=NoDeltaRuntimeConfig(),
            )

    config_logs = [r.getMessage() for r in caplog.records if "runtime config" in r.getMessage()]
    assert config_logs == [], f"empty delta must not log; got {config_logs}"


def test_run_platform_session_without_runtime_config_skips_apply() -> None:
    """``runtime_config`` is optional — legacy / single-iteration callers and
    the pre-#85 tests pass none. The session must still register/push/beat
    without touching settings (no crash on a missing applier)."""
    import httpx
    import respx

    from client_agent.appliance import run_platform_session
    from client_agent.platform import PlatformClient

    with respx.mock(base_url="https://platform.example") as mock:
        mock.post("/appliance/register").mock(
            return_value=httpx.Response(
                200, json={"appliance_id": "a", "tenant_id": "t", "settings": {"buffer_hours": 8}}
            )
        )
        mock.post("/appliance/cameras").mock(return_value=httpx.Response(204))
        heartbeat_route = mock.post("/appliance/heartbeat").mock(
            return_value=httpx.Response(200, json={"config": {"cameras": []}})
        )
        client = PlatformClient(base_url="https://platform.example", token="tok")

        response = run_platform_session(
            platform_client=client,
            discover_fn=lambda: [_make_camera()],
            recorder_factory=lambda: MagicMock(),
            environ={},
        )

    assert heartbeat_route.called
    assert response.config == {"cameras": []}


def test_run_platform_session_falls_back_to_rtsp_default_url_when_discovery_empty() -> None:
    """ONVIF multicast can fail for many reasons (managed switch dropping
    multicast, camera firmware non-compliant, appliance on a subnet that
    doesn't share L2 with the cameras). The operator can still configure
    a single fallback camera by hand: ``RTSP_DEFAULT_URL`` in the env. The
    appliance must not crash on empty discovery — it must push that single
    synthetic entry so the operator can at least record from one camera."""
    import json as _json

    import httpx
    import respx

    from client_agent.appliance import run_platform_session
    from client_agent.platform import PlatformClient

    discover_fn = lambda: []  # noqa: E731
    recorder_factory = lambda: MagicMock()  # noqa: E731
    fallback_url = "rtsp://operator-supplied-camera.local:554/stream"

    with respx.mock(base_url="https://platform.example") as mock:
        mock.post("/appliance/register").mock(
            return_value=httpx.Response(
                200, json={"appliance_id": "app-1", "tenant_id": "tenant-1"}
            )
        )
        push_route = mock.post("/appliance/cameras").mock(return_value=httpx.Response(204))
        mock.post("/appliance/heartbeat").mock(
            return_value=httpx.Response(200, json={"config": {"cameras": []}})
        )
        client = PlatformClient(base_url="https://platform.example", token="tok")

        run_platform_session(
            platform_client=client,
            discover_fn=discover_fn,
            recorder_factory=recorder_factory,
            environ={"RTSP_DEFAULT_URL": fallback_url},
        )

    body = _json.loads(push_route.calls.last.request.read())
    cameras = body["cameras"]
    assert len(cameras) == 1
    assert cameras[0]["rtsp_url"] == fallback_url


def test_run_platform_session_pushes_needs_manual_url_cameras_with_flag() -> None:
    """Stage 2 Unknown-vendor (#37) and Stage 3 Tuya (#38) discovery emit
    ``DiscoveredCamera(rtsp_url="", needs_manual_url=True)`` when the device
    exists on the LAN but its streaming URI is per-device. Once the platform
    companion (#122) accepts URL-less rows, the appliance must push ALL
    discovered cameras — the URL-less ones carrying ``needs_manual_url=True``
    + ``rtsp_url=""`` — so they surface on the operator's /cameras page instead
    of being silently dropped (#70). The mixed batch must still push cleanly."""
    import json as _json

    import httpx
    import respx

    from client_agent.appliance import run_platform_session
    from client_agent.discovery import DiscoveredCamera
    from client_agent.platform import PlatformClient

    real_cam = _make_camera()
    tuya_cam = DiscoveredCamera(
        ip="192.168.50.99",
        port=6668,
        vendor="Tuya (Setti+/Tapo/Vstarcam/…)",
        model="abcd1234",
        rtsp_url="",
        discovery_method="tuya-local",
        needs_manual_url=True,
    )
    unknown_cam = DiscoveredCamera(
        ip="192.168.50.42",
        port=554,
        vendor="Unknown (nginx-RTSP / per-device URI)",
        model="",
        rtsp_url="",
        discovery_method="rtsp-scan",
        needs_manual_url=True,
    )
    discover_fn = lambda: [real_cam, tuya_cam, unknown_cam]  # noqa: E731
    recorder_factory = lambda: MagicMock()  # noqa: E731

    with respx.mock(base_url="https://platform.example") as mock:
        mock.post("/appliance/register").mock(
            return_value=httpx.Response(
                200, json={"appliance_id": "app-1", "tenant_id": "tenant-1"}
            )
        )
        push_route = mock.post("/appliance/cameras").mock(return_value=httpx.Response(204))
        mock.post("/appliance/heartbeat").mock(
            return_value=httpx.Response(200, json={"config": {"cameras": []}})
        )
        client = PlatformClient(base_url="https://platform.example", token="tok")

        run_platform_session(
            platform_client=client,
            discover_fn=discover_fn,
            recorder_factory=recorder_factory,
            environ={"HOSTNAME": "cctv-mini-01"},
        )

    body = _json.loads(push_route.calls.last.request.read())
    cameras = body["cameras"]
    # All three rows reach the platform — nothing is filtered out.
    assert len(cameras) == 3
    by_url = {c["rtsp_url"]: c for c in cameras}
    assert by_url[real_cam.rtsp_url]["needs_manual_url"] is False
    # Both URL-less devices survive, flagged for the operator to fill in.
    url_less = [c for c in cameras if not c["rtsp_url"]]
    assert len(url_less) == 2
    assert all(c["needs_manual_url"] is True for c in url_less)


def test_run_platform_session_starts_recorder_for_each_enabled_camera() -> None:
    """The platform's heartbeat response is the source of truth for which
    cameras should be recording. The appliance reconciles by spawning a
    fresh recorder (via ``recorder_factory``) per ``enabled=True`` camera
    with the RTSP URL the platform provides (which may differ from what
    was discovered if the operator overrode it in the platform UI).
    ``enabled=False`` cameras must not spawn — they are present in the
    config so the appliance knows they exist (e.g. for surfacing a
    per-camera "disabled" state in logs)."""
    import httpx
    import respx

    from client_agent.appliance import run_platform_session
    from client_agent.platform import PlatformClient

    discover_fn = lambda: [_make_camera()]  # noqa: E731
    recorders_made: list[MagicMock] = []

    def factory():
        rec = MagicMock()
        recorders_made.append(rec)
        return rec

    config = {
        "cameras": [
            {
                "id": "cam-1",
                "enabled": True,
                "rtsp_url": "rtsp://192.168.50.2:554/live",
                "duration_s": 1800,
            },
            {
                "id": "cam-2",
                "enabled": False,
                "rtsp_url": "rtsp://192.168.50.3:554/live",
            },
        ]
    }

    with respx.mock(base_url="https://platform.example") as mock:
        mock.post("/appliance/register").mock(
            return_value=httpx.Response(
                200, json={"appliance_id": "app-1", "tenant_id": "tenant-1"}
            )
        )
        mock.post("/appliance/cameras").mock(return_value=httpx.Response(204))
        mock.post("/appliance/heartbeat").mock(
            return_value=httpx.Response(200, json={"config": config})
        )
        client = PlatformClient(base_url="https://platform.example", token="tok")

        run_platform_session(
            platform_client=client,
            discover_fn=discover_fn,
            recorder_factory=factory,
            environ={},
        )

    # Exactly one factory call — for the enabled camera, with the URL,
    # duration, and camera_id from the platform (camera_id puts the
    # recorder into buffer mode per issue #27).
    assert len(recorders_made) == 1
    recorders_made[0].start.assert_called_once_with(
        url="rtsp://192.168.50.2:554/live",
        duration_s=1800,
        camera_id="cam-1",
    )


# ----- 5b. reconcile-integrated wiring (#27): factory per camera + camera_id -----


def test_run_platform_session_factory_spawns_buffer_mode_recorder_per_camera() -> None:
    """The reconcile-integrated wiring (issue #27) builds a fresh recorder
    per ``enabled=True`` camera via ``recorder_factory`` and starts it in
    **buffer mode** (passing ``camera_id`` so chunks land in the per-camera
    rolling buffer, not in R2). The handle goes into ``active_recorders``
    so the next heartbeat can spot the camera as already running and skip
    the spawn (idempotency) or stop it if the operator flipped enabled to
    false."""
    import httpx
    import respx

    from client_agent.appliance import run_platform_session
    from client_agent.platform import PlatformClient

    discover_fn = lambda: [_make_camera()]  # noqa: E731
    recorders_made: list[MagicMock] = []

    def factory():
        rec = MagicMock()
        recorders_made.append(rec)
        return rec

    config = {
        "cameras": [
            {
                "id": "cam-1",
                "enabled": True,
                "rtsp_url": "rtsp://192.168.50.2:554/live",
                "duration_s": 86400,
            },
            {
                "id": "cam-2",
                "enabled": False,
                "rtsp_url": "rtsp://192.168.50.3:554/live",
            },
        ]
    }
    active_recorders: dict[str, MagicMock] = {}

    with respx.mock(base_url="https://platform.example") as mock:
        mock.post("/appliance/register").mock(
            return_value=httpx.Response(
                200, json={"appliance_id": "app-1", "tenant_id": "tenant-1"}
            )
        )
        mock.post("/appliance/cameras").mock(return_value=httpx.Response(204))
        mock.post("/appliance/heartbeat").mock(
            return_value=httpx.Response(200, json={"config": config})
        )
        client = PlatformClient(base_url="https://platform.example", token="tok")

        run_platform_session(
            platform_client=client,
            discover_fn=discover_fn,
            recorder_factory=factory,
            active_recorders=active_recorders,
            environ={},
        )

    # Exactly one factory call (for the one enabled camera).
    assert len(recorders_made) == 1
    # Start uses the URL/duration from the platform AND passes camera_id
    # so the recorder writes into the rolling buffer instead of uploading
    # to R2 (issue #27 buffer mode).
    recorders_made[0].start.assert_called_once_with(
        url="rtsp://192.168.50.2:554/live",
        duration_s=86400,
        camera_id="cam-1",
    )
    # Handle is captured so the next iteration sees the active recorder.
    assert active_recorders == {"cam-1": recorders_made[0]}


def test_run_platform_session_threads_supervision_dict_into_reconcile() -> None:
    """Respawn backoff must survive across heartbeats, so
    ``run_platform_session`` threads a caller-owned ``supervision`` dict into
    ``reconcile_recorders`` (mirroring ``active_recorders``, both owned by
    ``main`` for the appliance's lifetime). Proof: a camera whose recorder is
    dead gets respawned AND leaves a backoff entry in the caller's dict — the
    state the next heartbeat consults to throttle a crash loop (issue #71).
    Without the wiring reconcile would allocate a throwaway dict each tick and
    the loop could never back off."""
    import httpx
    import respx

    from client_agent.appliance import run_platform_session
    from client_agent.platform import PlatformClient

    dead_handle = MagicMock()
    dead_handle.is_running.return_value = False

    config = {"cameras": [{"id": "cam-1", "enabled": True, "rtsp_url": "rtsp://x/1"}]}
    active_recorders: dict[str, MagicMock] = {"cam-1": dead_handle}
    supervision: dict[str, object] = {}

    with respx.mock(base_url="https://platform.example") as mock:
        mock.post("/appliance/register").mock(
            return_value=httpx.Response(200, json={"appliance_id": "app-1", "tenant_id": "t-1"})
        )
        mock.post("/appliance/cameras").mock(return_value=httpx.Response(204))
        mock.post("/appliance/heartbeat").mock(
            return_value=httpx.Response(200, json={"config": config})
        )
        client = PlatformClient(base_url="https://platform.example", token="tok")

        run_platform_session(
            platform_client=client,
            discover_fn=lambda: [_make_camera()],
            recorder_factory=MagicMock,
            active_recorders=active_recorders,
            supervision=supervision,
            environ={},
        )

    assert "cam-1" in supervision


def test_run_platform_session_stops_recorder_when_camera_flips_to_disabled() -> None:
    """Second heartbeat after the operator revokes approval for cam-1:
    the recorder handle in ``active_recorders`` from the previous iteration
    gets ``.stop()`` called on it and is dropped from the active map. No
    new factory call (the camera is being torn down, not respawned)."""
    import httpx
    import respx

    from client_agent.appliance import run_platform_session
    from client_agent.platform import PlatformClient

    discover_fn = lambda: [_make_camera()]  # noqa: E731
    factory_calls = 0

    def factory():
        nonlocal factory_calls
        factory_calls += 1
        return MagicMock()

    existing_handle = MagicMock()
    active_recorders: dict[str, MagicMock] = {"cam-1": existing_handle}

    # Platform now says cam-1 is disabled.
    config = {
        "cameras": [
            {"id": "cam-1", "enabled": False, "rtsp_url": "rtsp://192.168.50.2:554/live"},
        ]
    }

    with respx.mock(base_url="https://platform.example") as mock:
        mock.post("/appliance/register").mock(
            return_value=httpx.Response(
                200, json={"appliance_id": "app-1", "tenant_id": "tenant-1"}
            )
        )
        mock.post("/appliance/cameras").mock(return_value=httpx.Response(204))
        mock.post("/appliance/heartbeat").mock(
            return_value=httpx.Response(200, json={"config": config})
        )
        client = PlatformClient(base_url="https://platform.example", token="tok")

        run_platform_session(
            platform_client=client,
            discover_fn=discover_fn,
            recorder_factory=factory,
            active_recorders=active_recorders,
            environ={},
        )

    existing_handle.stop.assert_called_once_with()
    assert active_recorders == {}
    # No new spawn — disabled means tear-down only.
    assert factory_calls == 0


class _InFlightFakePopen:
    """``subprocess.Popen``-shaped fake whose ``communicate`` blocks until the
    recorder terminates it — models an ffmpeg that keeps capturing until it is
    signalled. Records ``terminated`` so a test can prove reconcile actually
    SIGTERMed the child (issue #52) rather than merely dropping the handle.

    Deliberately kept self-contained (not imported from ``recorder_test``) so
    each test module owns its fakes, matching this file's ``_make_camera``
    style."""

    def __init__(self, cmd) -> None:  # noqa: ANN001
        self.args = cmd
        self.cmd = cmd
        self.terminated = False
        self.killed = False
        self.returncode: int | None = None
        self._exited = threading.Event()
        self.entered_wait = threading.Event()

    def poll(self):  # noqa: ANN201
        return self.returncode

    def wait(self, timeout=None):  # noqa: ANN001, ANN201
        self.entered_wait.set()
        if not self._exited.wait(timeout):
            import subprocess

            raise subprocess.TimeoutExpired(self.cmd, timeout)
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def communicate(self, timeout=None):  # noqa: ANN001, ANN201
        self.wait(timeout)
        return ("", "")

    def terminate(self) -> None:
        self.terminated = True
        self._exited.set()

    def kill(self) -> None:
        self.killed = True
        self._exited.set()


def test_run_platform_session_disable_terminates_underlying_ffmpeg(tmp_path: Path) -> None:
    """Issue #52 acceptance: revoking a camera must terminate its ffmpeg child,
    not just drop the handle from the active map. Before the fix, reconcile's
    ``stop`` only flipped in-memory state — ffmpeg kept writing chunks for up
    to ``duration_s`` (default 1h) after the operator disabled the camera.

    Unlike the MagicMock disable test above, this wires a *real*
    ``BackgroundRecorder(Recorder(...))`` to a fake ffmpeg, so it proves the
    whole disable path (heartbeat → reconcile → ``_stop`` → ``BackgroundRecorder.stop``
    → ``Recorder.stop`` → ``terminate``) reaches the process, not just the map."""
    import httpx
    import respx

    from client_agent.appliance import run_platform_session
    from client_agent.platform import PlatformClient
    from client_agent.recorder import BackgroundRecorder, Recorder

    created: list[_InFlightFakePopen] = []

    def _popen_factory(cmd, **kwargs):  # noqa: ANN001, ANN202
        proc = _InFlightFakePopen(cmd)
        created.append(proc)
        return proc

    def recorder_factory():  # noqa: ANN202
        return BackgroundRecorder(
            Recorder(
                popen_factory=_popen_factory,
                output_dir_factory=lambda cam_id: str(tmp_path / "buffer" / cam_id),
            )
        )

    active: dict[str, object] = {}
    discover_fn = lambda: [_make_camera()]  # noqa: E731

    enabled = {
        "cameras": [
            {
                "id": "cam-1",
                "enabled": True,
                "rtsp_url": "rtsp://192.168.50.2:554/live",
                "duration_s": 86400,
            }
        ]
    }
    disabled = {
        "cameras": [{"id": "cam-1", "enabled": False, "rtsp_url": "rtsp://192.168.50.2:554/live"}]
    }
    heartbeat_calls = {"n": 0}

    def _heartbeat(request):  # noqa: ANN001, ANN202
        cfg = enabled if heartbeat_calls["n"] == 0 else disabled
        heartbeat_calls["n"] += 1
        return httpx.Response(200, json={"config": cfg})

    with respx.mock(base_url="https://platform.example") as mock:
        mock.post("/appliance/register").mock(
            return_value=httpx.Response(200, json={"appliance_id": "a", "tenant_id": "t"})
        )
        mock.post("/appliance/cameras").mock(return_value=httpx.Response(204))
        mock.post("/appliance/heartbeat").mock(side_effect=_heartbeat)
        client = PlatformClient(base_url="https://platform.example", token="tok")

        # Heartbeat 1: cam-1 enabled → spawn a buffer-mode recorder.
        run_platform_session(
            platform_client=client,
            discover_fn=discover_fn,
            recorder_factory=recorder_factory,
            active_recorders=active,
            environ={},
        )

        # Wait until ffmpeg is spawned and actually capturing.
        deadline = time.time() + 2.0
        while not (created and created[0].entered_wait.is_set()) and time.time() < deadline:
            time.sleep(0.01)
        assert created and created[0].entered_wait.is_set(), "recorder never started ffmpeg"
        assert "cam-1" in active

        # Heartbeat 2: operator revoked approval → reconcile must stop it.
        run_platform_session(
            platform_client=client,
            discover_fn=discover_fn,
            recorder_factory=recorder_factory,
            active_recorders=active,
            environ={},
        )

    assert created[0].terminated is True, "reconcile disable must terminate the ffmpeg child"
    assert active == {}, "the disabled camera's handle must be dropped from the active map"


# ----- 6. reconcile_recorders: camera approval lock (issue #27, Slice 1c.2) -----


def test_reconcile_recorders_spawns_new_enabled_camera() -> None:
    """Camera that is newly ``enabled=True`` in the heartbeat config and
    has no active recorder → ``spawn`` is invoked with the camera dict and
    the returned handle goes into the active map. This is the "operator
    approved a camera in the platform UI" transition."""
    from client_agent.appliance import reconcile_recorders

    active: dict[str, object] = {}
    spawn_calls: list[dict] = []
    stop_calls: list[object] = []

    def _spawn(cam: dict) -> object:
        spawn_calls.append(cam)
        return f"handle-{cam['id']}"

    reconcile_recorders(
        [
            {"id": "cam-1", "enabled": True, "rtsp_url": "rtsp://x/1"},
            {"id": "cam-2", "enabled": False, "rtsp_url": "rtsp://x/2"},
        ],
        active=active,
        spawn=_spawn,
        stop=stop_calls.append,
    )

    assert spawn_calls == [{"id": "cam-1", "enabled": True, "rtsp_url": "rtsp://x/1"}]
    assert stop_calls == []
    assert active == {"cam-1": "handle-cam-1"}


def test_reconcile_recorders_stops_previously_enabled_now_disabled() -> None:
    """Camera that was recording but is now ``enabled=False`` in the
    heartbeat config → ``stop`` is invoked with the handle and the active
    map loses the entry. This is the "operator revoked approval" path —
    the recorder thread must terminate (no zombie recording continues
    against operator intent)."""
    from client_agent.appliance import reconcile_recorders

    active: dict[str, object] = {"cam-1": "handle-cam-1"}
    spawn_calls: list[dict] = []
    stop_calls: list[object] = []

    reconcile_recorders(
        [{"id": "cam-1", "enabled": False, "rtsp_url": "rtsp://x/1"}],
        active=active,
        spawn=spawn_calls.append,  # type: ignore[arg-type]
        stop=stop_calls.append,
    )

    assert stop_calls == ["handle-cam-1"]
    assert spawn_calls == []
    assert active == {}


def test_reconcile_recorders_stops_camera_dropped_from_config() -> None:
    """Camera that vanished entirely from the config (operator deleted it)
    → also stop. The platform UI may signal revocation via either
    ``enabled=False`` *or* removing the camera; the appliance treats both
    the same way."""
    from client_agent.appliance import reconcile_recorders

    active: dict[str, object] = {"cam-1": "handle-cam-1", "cam-2": "handle-cam-2"}
    stop_calls: list[object] = []

    reconcile_recorders(
        [{"id": "cam-1", "enabled": True, "rtsp_url": "rtsp://x/1"}],
        active=active,
        spawn=lambda cam: f"handle-{cam['id']}",
        stop=stop_calls.append,
    )

    # cam-2 is gone from the config → stopped.
    assert stop_calls == ["handle-cam-2"]
    assert active == {"cam-1": "handle-cam-1"}


def test_reconcile_recorders_does_not_respawn_already_active() -> None:
    """Idempotency: a camera that is ``enabled=True`` and already has an
    active recorder must not be respawned. Without this guard every
    heartbeat would spawn a duplicate thread; with it the steady-state
    case is a no-op."""
    from client_agent.appliance import reconcile_recorders

    class AliveHandle:
        def is_running(self) -> bool:
            return True

    active: dict[str, object] = {"cam-1": AliveHandle()}
    spawn_calls: list[dict] = []
    stop_calls: list[object] = []

    reconcile_recorders(
        [{"id": "cam-1", "enabled": True, "rtsp_url": "rtsp://x/1"}],
        active=active,
        spawn=spawn_calls.append,  # type: ignore[arg-type]
        stop=stop_calls.append,
    )

    assert spawn_calls == []
    assert stop_calls == []


def test_reconcile_recorders_respawns_dead_recorder() -> None:
    """If a recorder thread silently exited (ffmpeg crash, RTSP drop on a
    Wi-Fi blip), the dead handle stays in ``active``. Without this branch
    every subsequent heartbeat would see ``cam_id in active`` and skip
    respawn — the camera would be silently offline until appliance
    restart. ``is_running()`` is the contract: ``False`` means respawn,
    ``True`` means leave alone.

    Mirrors the same self-healing pattern as the heartbeat loop's
    try/except in ``appliance.py`` and the task poller's exception guard
    in ``poller.run``. Three threads, three independent guards — none
    can take the appliance offline silently."""
    from client_agent.appliance import reconcile_recorders

    class DeadHandle:
        def is_running(self) -> bool:
            return False

    active: dict[str, object] = {"cam-1": DeadHandle()}
    spawn_calls: list[dict] = []
    stop_calls: list[object] = []

    fresh_handle = object()
    reconcile_recorders(
        [{"id": "cam-1", "enabled": True, "rtsp_url": "rtsp://x/1"}],
        active=active,
        spawn=lambda cam: spawn_calls.append(cam) or fresh_handle,  # type: ignore[arg-type,return-value]
        stop=stop_calls.append,
    )

    # The dead handle was replaced by the freshly-spawned one. We do NOT
    # call stop() on the dead handle — the thread is already gone, and
    # stop()/spawn() racing the new ffmpeg against the dead one's
    # status.json would corrupt the state machine.
    assert len(spawn_calls) == 1
    assert spawn_calls[0]["id"] == "cam-1"
    assert stop_calls == []
    assert active["cam-1"] is fresh_handle


def test_reconcile_recorders_treats_handle_without_is_running_as_alive() -> None:
    """Backwards compat: handles that don't expose ``is_running`` (test
    fakes, future variants) must be treated as alive — silent respawn
    would double-spawn ffmpeg per heartbeat against fakes."""
    from client_agent.appliance import reconcile_recorders

    active: dict[str, object] = {"cam-1": "opaque-handle"}
    spawn_calls: list[dict] = []
    stop_calls: list[object] = []

    reconcile_recorders(
        [{"id": "cam-1", "enabled": True, "rtsp_url": "rtsp://x/1"}],
        active=active,
        spawn=spawn_calls.append,  # type: ignore[arg-type]
        stop=stop_calls.append,
    )

    assert spawn_calls == []
    assert stop_calls == []
    assert active == {"cam-1": "opaque-handle"}


# ----- 6b. reconcile_recorders: root-cause logging + respawn backoff (issue #71) -----


def test_reconcile_recorders_logs_root_cause_on_respawn(caplog) -> None:
    """When a recorder is found dead, the respawn warning must carry the
    *root cause* — the ffmpeg/RTSP failure ``Recorder._run`` stashed in
    ``status().message`` — not just a generic "exited; respawning". The prod
    appliance whose camera crash-looped (issue #71) was unactionable
    precisely because the log never said *why*: the DESCRIBE error sat
    unread in the dead handle's status."""
    import logging

    from client_agent.appliance import reconcile_recorders
    from client_agent.recorder import RecorderStatus

    class DeadHandle:
        def is_running(self) -> bool:
            return False

        def status(self) -> RecorderStatus:
            return RecorderStatus(
                state="failed",
                job_id="job-1",
                message="ffmpeg exited 1: RTSP DESCRIBE 404 Stream Not Found",
            )

    active: dict[str, object] = {"cam-1": DeadHandle()}

    with caplog.at_level(logging.WARNING, logger="client_agent.appliance"):
        reconcile_recorders(
            [{"id": "cam-1", "enabled": True, "rtsp_url": "rtsp://x/1"}],
            active=active,
            spawn=lambda cam: object(),
            stop=lambda h: None,
        )

    assert "RTSP DESCRIBE 404 Stream Not Found" in caplog.text


def test_reconcile_recorders_backs_off_on_repeated_death() -> None:
    """A camera that crash-loops must not respawn on every 30s heartbeat.
    After each respawn the supervisor opens a growing window
    (30/60/120s ... cap 300s) during which a still-dead recorder is left
    alone — no tight respawn loop (issue #71). The very first death still
    respawns immediately so a transient blip self-heals fast; only a
    persistently-broken camera backs off.

    The caller-owned ``supervision`` dict carries the per-camera backoff
    state across heartbeats and the injected ``now`` clock makes the
    windows deterministic without real sleeps."""
    from client_agent.appliance import reconcile_recorders

    class DeadHandle:
        def is_running(self) -> bool:
            return False

    config = [{"id": "cam-1", "enabled": True, "rtsp_url": "rtsp://x/1"}]
    supervision: dict[str, object] = {}
    clock = {"t": 1000.0}
    spawn_ticks: list[float] = []
    active: dict[str, object] = {"cam-1": DeadHandle()}

    def _spawn(cam: dict) -> object:
        spawn_ticks.append(clock["t"])
        return DeadHandle()  # respawned recorder dies again → crash loop

    def _reconcile() -> None:
        reconcile_recorders(
            config,
            active=active,
            spawn=_spawn,
            stop=lambda h: None,
            supervision=supervision,
            now=lambda: clock["t"],
        )

    # t=1000: first death → immediate respawn; opens a 30s window.
    _reconcile()
    clock["t"] = 1010.0  # inside the 30s window → skip
    _reconcile()
    clock["t"] = 1030.0  # 30s window elapsed → respawn #2, opens 60s window
    _reconcile()
    clock["t"] = 1050.0  # inside the 60s window → skip
    _reconcile()
    clock["t"] = 1090.0  # 60s window elapsed → respawn #3, opens 120s window
    _reconcile()
    clock["t"] = 1150.0  # inside the 120s window → skip
    _reconcile()

    assert spawn_ticks == [1000.0, 1030.0, 1090.0]


def test_reconcile_recorders_resets_backoff_when_recorder_recovers() -> None:
    """A recorder that recovers — observed alive on a heartbeat — clears its
    backoff, so a later death respawns immediately instead of being throttled
    by a stale window left over from an earlier crash streak (issue #71). A
    camera that flaps back to health must not inherit the penalty of its
    previous outage."""
    from client_agent.appliance import reconcile_recorders

    class Handle:
        def __init__(self, alive: bool) -> None:
            self._alive = alive

        def is_running(self) -> bool:
            return self._alive

    config = [{"id": "cam-1", "enabled": True, "rtsp_url": "rtsp://x/1"}]
    supervision: dict[str, object] = {}
    clock = {"t": 1000.0}
    spawn_ticks: list[float] = []
    active: dict[str, object] = {"cam-1": Handle(alive=False)}

    def _spawn(cam: dict) -> object:
        spawn_ticks.append(clock["t"])
        return Handle(alive=False)

    def _reconcile() -> None:
        reconcile_recorders(
            config,
            active=active,
            spawn=_spawn,
            stop=lambda h: None,
            supervision=supervision,
            now=lambda: clock["t"],
        )

    # crash #1 at t=1000 → immediate respawn, opens a 30s window.
    _reconcile()
    assert spawn_ticks == [1000.0]
    assert supervision  # backoff state recorded

    # recorder recovers: observed alive at t=1005 → backoff cleared.
    active["cam-1"] = Handle(alive=True)
    clock["t"] = 1005.0
    _reconcile()
    assert supervision == {}

    # it dies again at t=1006 — well inside the OLD 30s window. Because the
    # backoff was reset on recovery, this respawns immediately rather than
    # being skipped.
    active["cam-1"] = Handle(alive=False)
    clock["t"] = 1006.0
    _reconcile()
    assert spawn_ticks == [1000.0, 1006.0]


# ----- 5c. TaskPoller wired into appliance boot (issue #30) -----


def test_start_poller_thread_returns_started_daemon_thread(tmp_path: Path) -> None:
    """The poller runs in the background so waitress can still serve the
    Flask UI on the main thread. ``daemon=True`` is non-negotiable —
    without it the appliance can't exit on SIGTERM (systemd would have to
    SIGKILL it after the stop timeout), and an ``--update`` flow would
    leak a poller thread per redeploy.

    :class:`TaskPoller` is patched so the daemon thread returns
    immediately — we want to assert the *threading* contract, not drive
    the loop here (the loop is covered in :file:`poller_test.py`).
    """
    from unittest.mock import MagicMock

    from client_agent.appliance import start_poller_thread

    fake_poller = MagicMock()
    fake_poller.run = MagicMock(return_value=None)
    with patch("client_agent.appliance.TaskPoller", return_value=fake_poller):
        thread = start_poller_thread(
            platform_client=MagicMock(),
            buffer_dir=tmp_path / "buf",
            trim_output_dir=tmp_path / "trim",
            environ={"BUFFER_HOURS": "1"},
        )

    thread.join(timeout=2)
    assert thread.daemon is True
    fake_poller.run.assert_called_once_with()


def test_start_poller_thread_uses_buffer_hours_from_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``BUFFER_HOURS`` from env flows into the :class:`RollingBuffer`
    the poller queries. A wrong wiring (e.g. hardcoded 1) would silently
    lose every hour past the first on a production 8-hour appliance —
    silent because the trim-failure path looks the same to the operator
    as a not-yet-recorded camera."""
    from unittest.mock import MagicMock, patch

    from client_agent.appliance import start_poller_thread

    captured: dict[str, object] = {}

    def fake_rolling_buffer(*, base_dir, buffer_hours, **kw):
        captured["buffer_hours"] = buffer_hours
        captured["base_dir"] = base_dir
        return MagicMock()

    fake_poller = MagicMock()
    fake_poller.run = MagicMock(return_value=None)
    with (
        patch("client_agent.appliance.RollingBuffer", side_effect=fake_rolling_buffer),
        patch("client_agent.appliance.TaskPoller", return_value=fake_poller),
    ):
        thread = start_poller_thread(
            platform_client=MagicMock(),
            buffer_dir=tmp_path / "buf",
            trim_output_dir=tmp_path / "trim",
            environ={"BUFFER_HOURS": "8"},
        )

    thread.join(timeout=2)
    assert captured["buffer_hours"] == 8
    assert captured["base_dir"] == tmp_path / "buf"
    assert thread.daemon is True


def test_start_poller_thread_seeds_and_wires_from_runtime_config(tmp_path: Path) -> None:
    """In platform mode the poller's poll interval and the uploader's chunk
    size come from the runtime-config object (post-boot-apply values), and a
    later platform edit pushes through the wired setters onto the same live
    objects — no restart (#85)."""
    from unittest.mock import MagicMock, patch

    from client_agent.appliance import start_poller_thread
    from client_agent.runtime_config import RuntimeConfig

    captured: dict[str, object] = {}

    def fake_task_poller(*, poll_interval_s, **kw):
        poller = MagicMock()
        poller.run = MagicMock(return_value=None)
        captured["poll_interval_s"] = poll_interval_s
        captured["poller"] = poller
        return poller

    def fake_uploader(*, platform, upload_chunk_bytes, **kw):
        uploader = MagicMock()
        captured["upload_chunk_bytes"] = upload_chunk_bytes
        captured["uploader"] = uploader
        return uploader

    rc = RuntimeConfig(
        buffer_hours=1,
        polling_interval_seconds=7,  # as if boot apply overrode env=5
        heartbeat_interval_seconds=30,
        upload_chunk_bytes=10_485_760,
    )

    with (
        patch("client_agent.appliance.TaskPoller", side_effect=fake_task_poller),
        patch("client_agent.appliance.PresignedUploader", side_effect=fake_uploader),
    ):
        thread = start_poller_thread(
            platform_client=MagicMock(),
            buffer_dir=tmp_path / "buf",
            trim_output_dir=tmp_path / "trim",
            environ={"BUFFER_HOURS": "1"},
            runtime_config=rc,
        )

    thread.join(timeout=2)
    # Seeded from the runtime-config current values, not the poller/uploader
    # constructor defaults (5 / 50 MiB).
    assert captured["poll_interval_s"] == 7
    assert captured["upload_chunk_bytes"] == 10_485_760
    # A later platform edit pushes through the wired setters.
    rc.apply({"polling_interval_seconds": 9, "upload_chunk_bytes": 20_971_520})
    captured["poller"].set_poll_interval_s.assert_called_with(9)
    captured["uploader"].set_upload_chunk_bytes.assert_called_with(20_971_520)


def test_main_starts_poller_thread_in_platform_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end wiring guard: when platform.env is present, ``main()``
    calls ``start_poller_thread`` (or an equivalent helper) after the
    first ``run_platform_session``. Without this, the appliance would
    register + heartbeat once but never actually consume any task from
    the platform queue — Phase 4 demo blocker."""
    import httpx
    import respx

    from client_agent.appliance import main

    env_dir = tmp_path / "etc-cctv-client"
    env_dir.mkdir()
    (env_dir / "r2.env").write_text(
        "R2_ENDPOINT=https://acct.r2.cloudflarestorage.com\n"
        "R2_ACCESS_KEY_ID=AK-test\n"
        "R2_SECRET_ACCESS_KEY=SK-test\n"
        "R2_BUCKET=surveillance-data\n"
    )
    (env_dir / "platform.env").write_text(
        "PLATFORM_URL=https://platform.example\nAPPLIANCE_TOKEN=tok\nBUFFER_HOURS=1\n"
    )

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    for k in (
        "R2_ENDPOINT",
        "R2_ACCESS_KEY_ID",
        "R2_SECRET_ACCESS_KEY",
        "R2_BUCKET",
        "PLATFORM_URL",
        "APPLIANCE_TOKEN",
        "BUFFER_HOURS",
    ):
        monkeypatch.delenv(k, raising=False)

    with respx.mock(base_url="https://platform.example") as mock:
        mock.post("/appliance/register").mock(
            return_value=httpx.Response(
                200, json={"appliance_id": "app-1", "tenant_id": "tenant-1"}
            )
        )
        mock.post("/appliance/cameras").mock(return_value=httpx.Response(204))
        mock.post("/appliance/heartbeat").mock(
            return_value=httpx.Response(200, json={"config": {"cameras": []}})
        )

        with (
            patch("client_agent.appliance.serve"),
            patch("client_agent.appliance.start_poller_thread") as fake_start,
            patch("client_agent.appliance.start_maintenance_thread"),
        ):
            main(["--env-dir", str(env_dir)])

    fake_start.assert_called_once()
    call_kwargs = fake_start.call_args.kwargs
    # buffer_dir defaults to <recordings_parent>/cctv-buffer; trim_output_dir
    # lives under the same parent so the poller can write trimmed mp4s
    # adjacent to the buffer without crossing fs boundaries (would slow
    # the rename + slow the upload).
    assert "platform_client" in call_kwargs
    assert "buffer_dir" in call_kwargs
    assert "trim_output_dir" in call_kwargs


def test_main_applies_boot_settings_and_wires_runtime_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end wiring guard (#85): env seeds ``BUFFER_HOURS=1`` but the boot
    register/heartbeat delivers ``buffer_hours=8``. By the time ``main`` builds
    the poller + maintenance threads, the shared runtime-config they receive
    must already reflect the platform value (8) — proving the precedence
    contract (platform wins over env) holds through the real boot path, not
    just in the applier unit test."""
    import httpx
    import respx

    from client_agent.appliance import main

    env_dir = tmp_path / "etc-cctv-client"
    env_dir.mkdir()
    (env_dir / "platform.env").write_text(
        "PLATFORM_URL=https://platform.example\nAPPLIANCE_TOKEN=tok\nBUFFER_HOURS=1\n"
    )

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    for k in ("PLATFORM_URL", "APPLIANCE_TOKEN", "BUFFER_HOURS"):
        monkeypatch.delenv(k, raising=False)

    settings = {
        "buffer_hours": 8,
        "polling_interval_seconds": 7,
        "heartbeat_interval_seconds": 45,
        "upload_chunk_bytes": 10_485_760,
    }

    with respx.mock(base_url="https://platform.example") as mock:
        mock.post("/appliance/register").mock(
            return_value=httpx.Response(
                200, json={"appliance_id": "a", "tenant_id": "t", "settings": settings}
            )
        )
        mock.post("/appliance/cameras").mock(return_value=httpx.Response(204))
        mock.post("/appliance/heartbeat").mock(
            return_value=httpx.Response(200, json={"config": {"cameras": [], "settings": settings}})
        )

        with (
            patch("client_agent.appliance.serve"),
            patch("client_agent.appliance.start_poller_thread") as fake_poller,
            patch("client_agent.appliance.start_maintenance_thread") as fake_maint,
        ):
            main(["--env-dir", str(env_dir)])

    poller_rc = fake_poller.call_args.kwargs["runtime_config"]
    maint_rc = fake_maint.call_args.kwargs["runtime_config"]
    # Same object handed to both threads, already carrying the platform values.
    assert poller_rc is maint_rc
    assert poller_rc.buffer_hours == 8
    assert poller_rc.polling_interval_seconds == 7
    assert poller_rc.heartbeat_interval_seconds == 45
    assert poller_rc.upload_chunk_bytes == 10_485_760


def test_main_does_not_start_poller_thread_in_legacy_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Auto-fallback: without platform.env the appliance runs the legacy
    Phase 1-3 flow and the poller stays asleep. A regression that started
    the poller anyway would crash on first ``fetch_next_task`` (no
    PlatformClient configured)."""
    env_dir = tmp_path / "etc-cctv-client"
    env_dir.mkdir()
    (env_dir / "r2.env").write_text(
        "R2_ENDPOINT=https://acct.r2.cloudflarestorage.com\n"
        "R2_ACCESS_KEY_ID=AK-test\n"
        "R2_SECRET_ACCESS_KEY=SK-test\n"
        "R2_BUCKET=surveillance-data\n"
    )
    # No platform.env — legacy mode.

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    for k in (
        "R2_ENDPOINT",
        "R2_ACCESS_KEY_ID",
        "R2_SECRET_ACCESS_KEY",
        "R2_BUCKET",
        "PLATFORM_URL",
        "APPLIANCE_TOKEN",
    ):
        monkeypatch.delenv(k, raising=False)

    with (
        patch("client_agent.appliance.serve"),
        patch("client_agent.appliance.start_poller_thread") as fake_start,
    ):
        from client_agent.appliance import main

        main(["--env-dir", str(env_dir)])

    fake_start.assert_not_called()


def test_main_exits_nonzero_on_buffer_hours_misconfig(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``BUFFER_HOURS=eight`` in platform.env must abort boot with a
    non-zero exit — systemd's ``Restart=on-failure`` then surfaces the
    crash to the operator via ``systemctl status``. Booting with a bad
    value and silently defaulting to 1 would mask the typo until the
    operator wonders why their 8-hour retention vanished."""
    env_dir = tmp_path / "etc-cctv-client"
    env_dir.mkdir()
    (env_dir / "r2.env").write_text(
        "R2_ENDPOINT=https://acct.r2.cloudflarestorage.com\n"
        "R2_ACCESS_KEY_ID=AK-test\n"
        "R2_SECRET_ACCESS_KEY=SK-test\n"
        "R2_BUCKET=surveillance-data\n"
    )
    (env_dir / "platform.env").write_text(
        "PLATFORM_URL=https://platform.example\nAPPLIANCE_TOKEN=tok\nBUFFER_HOURS=eight\n"
    )

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    for k in (
        "R2_ENDPOINT",
        "R2_ACCESS_KEY_ID",
        "R2_SECRET_ACCESS_KEY",
        "R2_BUCKET",
        "PLATFORM_URL",
        "APPLIANCE_TOKEN",
        "BUFFER_HOURS",
    ):
        monkeypatch.delenv(k, raising=False)

    with (
        patch("client_agent.appliance.serve"),
        pytest.raises((SystemExit, ValueError)) as exc_info,
    ):
        from client_agent.appliance import main

        main(["--env-dir", str(env_dir)])

    if isinstance(exc_info.value, SystemExit):
        assert exc_info.value.code != 0
    else:
        assert "BUFFER_HOURS" in str(exc_info.value)


def test_main_exits_nonzero_on_platform_auth_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bad APPLIANCE_TOKEN must surface as a non-zero exit so systemd
    flags the unit as failed (and the operator gets paged via
    ``OnFailure=`` if configured). Letting the process die silently or
    re-loop on a known-bad token would mask a configuration problem the
    operator must fix manually."""
    import httpx
    import respx

    from client_agent.appliance import main
    from client_agent.platform import PlatformAuthError

    env_dir = tmp_path / "etc-cctv-client"
    env_dir.mkdir()
    (env_dir / "r2.env").write_text(
        "R2_ENDPOINT=https://acct.r2.cloudflarestorage.com\n"
        "R2_ACCESS_KEY_ID=AK-test\n"
        "R2_SECRET_ACCESS_KEY=SK-test\n"
        "R2_BUCKET=surveillance-data\n"
    )
    (env_dir / "platform.env").write_text(
        "PLATFORM_URL=https://platform.example\nAPPLIANCE_TOKEN=bad-token\n"
    )

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    for k in (
        "R2_ENDPOINT",
        "R2_ACCESS_KEY_ID",
        "R2_SECRET_ACCESS_KEY",
        "R2_BUCKET",
        "PLATFORM_URL",
        "APPLIANCE_TOKEN",
    ):
        monkeypatch.delenv(k, raising=False)

    with respx.mock(base_url="https://platform.example") as mock:
        mock.post("/appliance/register").mock(return_value=httpx.Response(401))

        with (
            patch("client_agent.appliance.serve"),
            pytest.raises((SystemExit, PlatformAuthError)) as exc_info,
        ):
            main(["--env-dir", str(env_dir)])

    # Either SystemExit with non-zero code OR PlatformAuthError propagated
    # to the caller — both end the process with a non-zero exit. We accept
    # either to give the implementation a small amount of latitude (catch
    # and sys.exit(1), or let the exception propagate).
    if isinstance(exc_info.value, SystemExit):
        assert exc_info.value.code != 0


def test_main_exits_nonzero_on_platform_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Persistent platform 5xx (after retries) must also surface as a
    non-zero exit so systemd's ``Restart=on-failure`` policy backs off and
    retries with delay rather than busy-looping."""
    import httpx
    import respx

    from client_agent.appliance import main
    from client_agent.platform import PlatformUnavailableError

    env_dir = tmp_path / "etc-cctv-client"
    env_dir.mkdir()
    (env_dir / "r2.env").write_text(
        "R2_ENDPOINT=https://acct.r2.cloudflarestorage.com\n"
        "R2_ACCESS_KEY_ID=AK-test\n"
        "R2_SECRET_ACCESS_KEY=SK-test\n"
        "R2_BUCKET=surveillance-data\n"
    )
    (env_dir / "platform.env").write_text(
        "PLATFORM_URL=https://platform.example\nAPPLIANCE_TOKEN=tok\n"
    )

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    for k in (
        "R2_ENDPOINT",
        "R2_ACCESS_KEY_ID",
        "R2_SECRET_ACCESS_KEY",
        "R2_BUCKET",
        "PLATFORM_URL",
        "APPLIANCE_TOKEN",
    ):
        monkeypatch.delenv(k, raising=False)

    with respx.mock(base_url="https://platform.example") as mock:
        mock.post("/appliance/register").mock(return_value=httpx.Response(503))

        with (
            patch("client_agent.appliance.serve"),
            patch("client_agent.platform.time.sleep"),
            pytest.raises((SystemExit, PlatformUnavailableError)) as exc_info,
        ):
            main(["--env-dir", str(env_dir)])

    if isinstance(exc_info.value, SystemExit):
        assert exc_info.value.code != 0


def test_main_skips_platform_mode_when_env_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Auto-fallback: without PLATFORM_URL+APPLIANCE_TOKEN the appliance
    runs the legacy standalone flow (Phase 1-3). This test guards against
    a regression where introducing platform mode silently breaks
    operators who haven't onboarded onto the platform yet."""
    env_dir = tmp_path / "etc-cctv-client"
    env_dir.mkdir()
    (env_dir / "r2.env").write_text(
        "R2_ENDPOINT=https://acct.r2.cloudflarestorage.com\n"
        "R2_ACCESS_KEY_ID=AK-test\n"
        "R2_SECRET_ACCESS_KEY=SK-test\n"
        "R2_BUCKET=surveillance-data\n"
    )
    # Note: no platform.env at all — the legacy standalone path.

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    for k in (
        "R2_ENDPOINT",
        "R2_ACCESS_KEY_ID",
        "R2_SECRET_ACCESS_KEY",
        "R2_BUCKET",
        "PLATFORM_URL",
        "APPLIANCE_TOKEN",
    ):
        monkeypatch.delenv(k, raising=False)

    with (
        patch("client_agent.appliance.serve") as fake_serve,
        patch("client_agent.appliance.run_platform_session") as fake_session,
    ):
        from client_agent.appliance import main

        main(["--env-dir", str(env_dir)])

    fake_serve.assert_called_once()
    fake_session.assert_not_called()


# ----- Issue #44: managed cameras lister (registry × active_recorders) -----


def test_list_managed_cameras_joins_registry_with_active_recorders() -> None:
    """Issue #44: the appliance owns the join between
    ``platform_camera_registry`` (heartbeat-supplied id/name/vendor/model)
    and ``active_recorders`` (live recording state). The pure function is
    a module-level helper so the wiring is testable without spinning up
    waitress or the heartbeat loop.

    Order of the returned list mirrors registry insertion order — the
    operator sees the same row order across heartbeats unless the
    platform reshuffles the config."""
    from client_agent.appliance import list_managed_cameras
    from client_agent.recorder import RecorderStatus
    from client_agent.web import CameraSnapshotSource

    registry = {
        "cam-uuid-1": CameraSnapshotSource(
            rtsp_url="rtsp://192.168.1.10/stream",
            name="Front door",
            vendor="Hikvision",
            model="DS-2CD2042",
        ),
        "cam-uuid-2": CameraSnapshotSource(
            rtsp_url="rtsp://192.168.1.11/stream",
            name="Backyard",
            vendor="Dahua",
            model="IPC-HFW",
        ),
        "cam-uuid-3": CameraSnapshotSource(
            rtsp_url="rtsp://192.168.1.12/stream",
            name="Garage",
            vendor="",
            model="",
        ),
    }

    class _FakeRec:
        def __init__(self, state: str) -> None:
            self._s = RecorderStatus(state=state)

        def status(self) -> RecorderStatus:
            return self._s

    active = {
        "cam-uuid-1": _FakeRec("recording"),
        "cam-uuid-2": _FakeRec("failed"),
        # cam-uuid-3: not in active_recorders → recording_state == "idle"
    }

    rows = list_managed_cameras(registry, active)

    assert rows == [
        {
            "id": "cam-uuid-1",
            "name": "Front door",
            "vendor": "Hikvision",
            "model": "DS-2CD2042",
            "recording_state": "recording",
        },
        {
            "id": "cam-uuid-2",
            "name": "Backyard",
            "vendor": "Dahua",
            "model": "IPC-HFW",
            "recording_state": "failed",
        },
        {
            "id": "cam-uuid-3",
            "name": "Garage",
            "vendor": "",
            "model": "",
            "recording_state": "idle",
        },
    ]


def test_build_camera_registry_extracts_name_vendor_model_from_heartbeat() -> None:
    """Issue #44: ``_refresh_camera_registry`` now also pulls the
    operator-facing metadata (name, vendor, model) from the heartbeat
    config so the Managed cameras panel can label each row without a
    second platform round-trip.

    The platform stores ``name`` at the top level (from
    ``_camera_to_push_dict`` — ``"{vendor} {model}".strip()``) and the
    vendor/model under ``model_info.{manufacturer,model}``; the registry
    builder must accept both shapes (top-level vendor/model too, so a
    schema-bump on the platform side doesn't silently empty the panel)."""
    from client_agent.appliance import build_camera_registry
    from client_agent.platform import HeartbeatResponse

    response = HeartbeatResponse(
        config={
            "cameras": [
                {
                    "id": "cam-uuid-1",
                    "rtsp_url": "rtsp://192.168.1.10/stream",
                    "snapshot_url": "http://192.168.1.10/snap.jpg",
                    "name": "Front door",
                    "model_info": {
                        "manufacturer": "Hikvision",
                        "model": "DS-2CD2042",
                    },
                },
                {
                    "id": "cam-uuid-2",
                    "rtsp_url": "rtsp://192.168.1.11/stream",
                    # Top-level vendor/model (defensive against schema drift).
                    "vendor": "Dahua",
                    "model": "IPC-HFW",
                },
                # Rejected: missing rtsp_url (matches existing skip logic).
                {"id": "cam-uuid-3"},
                # Rejected: missing id.
                {"rtsp_url": "rtsp://x/y"},
            ]
        }
    )

    registry = build_camera_registry(response)

    assert set(registry.keys()) == {"cam-uuid-1", "cam-uuid-2"}
    assert registry["cam-uuid-1"].rtsp_url == "rtsp://192.168.1.10/stream"
    assert registry["cam-uuid-1"].snapshot_url == "http://192.168.1.10/snap.jpg"
    assert registry["cam-uuid-1"].name == "Front door"
    assert registry["cam-uuid-1"].vendor == "Hikvision"
    assert registry["cam-uuid-1"].model == "DS-2CD2042"
    assert registry["cam-uuid-2"].vendor == "Dahua"
    assert registry["cam-uuid-2"].model == "IPC-HFW"


def test_build_camera_registry_injects_rtsp_credentials_from_environ() -> None:
    """When ``environ`` is passed, the credential-free RTSP url the platform
    stores (#22) is re-credentialed from ``cameras.env`` so the snapshot
    poller's cv2/ffmpeg can authenticate — otherwise the /cameras preview stays
    a placeholder. Already-credentialed urls are left untouched."""
    from client_agent.appliance import build_camera_registry
    from client_agent.platform import HeartbeatResponse

    response = HeartbeatResponse(
        config={
            "cameras": [
                {"id": "cam-1", "rtsp_url": "rtsp://192.168.88.89:554/live"},
                {"id": "cam-2", "rtsp_url": "rtsp://u:p@192.168.88.90:554/live"},
                {"id": "cam-3", "rtsp_url": "rtsp://203.0.113.9:554/live"},
            ]
        }
    )
    environ = {"RTSP_DEFAULT_USER": "admin", "RTSP_DEFAULT_PASS": "Dummy#Pass12"}

    registry = build_camera_registry(response, environ, {"192.168.88.89", "192.168.88.90"})

    # Bare url → creds injected; the '#'-leading password is percent-encoded.
    assert registry["cam-1"].rtsp_url == "rtsp://admin:Dummy%23Pass12@192.168.88.89:554/live"
    # Already-credentialed url is left as-is.
    assert registry["cam-2"].rtsp_url == "rtsp://u:p@192.168.88.90:554/live"
    # A host discovery never found gets no default pair (snapshot poller, lead 10).
    assert registry["cam-3"].rtsp_url == "rtsp://203.0.113.9:554/live"


def test_build_camera_registry_without_environ_leaves_urls_bare() -> None:
    """Backward-compat: no ``environ`` → urls stored verbatim."""
    from client_agent.appliance import build_camera_registry
    from client_agent.platform import HeartbeatResponse

    response = HeartbeatResponse(
        config={"cameras": [{"id": "cam-1", "rtsp_url": "rtsp://192.168.88.89:554/live"}]}
    )

    registry = build_camera_registry(response)

    assert registry["cam-1"].rtsp_url == "rtsp://192.168.88.89:554/live"


# ----- 5d. Buffer maintenance loop enforces BUFFER_HOURS (issue #51) -----


def test_maintenance_loop_trims_each_tick_and_survives_errors() -> None:
    """The maintenance loop is the production caller that finally makes
    ``BUFFER_HOURS`` mean something: each tick it trims every camera dir,
    then sleeps ``interval_s``. A transient filesystem error on one tick
    (recorder racing a delete, momentary EACCES) must NOT kill the daemon
    thread — otherwise trimming silently stops and the disk fills, the
    exact regression #51 is about. Drives the loop directly with an
    injected sleep that trips a sentinel, mirroring the poller's
    run()-loop resilience test."""
    from datetime import UTC, datetime

    from client_agent.appliance import _maintenance_loop

    now = datetime(2026, 5, 15, 12, 0, 0, tzinfo=UTC)
    trims: list[object] = []

    class Stop(Exception):
        pass

    class FlakyBuffer:
        def trim_all_cameras(self, *, now: object) -> int:
            trims.append(now)
            if len(trims) == 1:
                raise OSError("transient FS error")
            return 0

    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) >= 3:
            raise Stop()

    try:
        _maintenance_loop(
            FlakyBuffer(),
            interval_s=60,
            now_fn=lambda: now,
            sleep=fake_sleep,
        )
    except Stop:
        pass

    # First tick raised inside trim, but the loop kept going — three ticks
    # happened before the sentinel, each trimming with the injected clock
    # and sleeping the configured interval.
    assert len(trims) >= 3
    assert all(t == now for t in trims)
    assert sleeps[:3] == [60, 60, 60]


def test_start_maintenance_thread_returns_started_daemon_thread(
    tmp_path: Path,
) -> None:
    """The maintenance sweep runs on its own daemon thread so waitress and
    the poller keep running. ``daemon=True`` is non-negotiable (same reason
    as the poller thread — clean SIGTERM exit under systemd). The loop is
    patched so the thread returns immediately; we assert the *threading*
    contract here, the loop body is covered above."""
    from client_agent.appliance import start_maintenance_thread

    with patch("client_agent.appliance._maintenance_loop") as fake_loop:
        thread = start_maintenance_thread(
            buffer_dir=tmp_path / "buf",
            environ={"BUFFER_HOURS": "1"},
        )

    thread.join(timeout=2)
    assert thread.daemon is True
    fake_loop.assert_called_once()


def test_start_maintenance_thread_builds_buffer_with_env_hours(
    tmp_path: Path,
) -> None:
    """``BUFFER_HOURS`` from env flows into the :class:`RollingBuffer` the
    maintenance loop trims against — a hardcoded default would enforce the
    wrong retention window (e.g. trim an 8-hour appliance down to 1h)."""
    from client_agent.appliance import start_maintenance_thread

    captured: dict[str, object] = {}

    def fake_rolling_buffer(*, base_dir, buffer_hours, **kw):
        captured["buffer_hours"] = buffer_hours
        captured["base_dir"] = base_dir
        return MagicMock()

    with (
        patch("client_agent.appliance.RollingBuffer", side_effect=fake_rolling_buffer),
        patch("client_agent.appliance._maintenance_loop"),
    ):
        thread = start_maintenance_thread(
            buffer_dir=tmp_path / "buf",
            environ={"BUFFER_HOURS": "8"},
        )

    thread.join(timeout=2)
    assert captured["buffer_hours"] == 8
    assert captured["base_dir"] == tmp_path / "buf"
    assert thread.daemon is True


def test_start_maintenance_thread_seeds_and_wires_buffer_hours_from_runtime_config(
    tmp_path: Path,
) -> None:
    """In platform mode the maintenance buffer's retention comes from the
    runtime-config object (post-boot-apply value), not raw env — and a later
    platform edit must push through to the same live buffer (#85). Seeds the
    buffer to the current value and wires ``set_buffer_hours`` so a subsequent
    ``apply`` re-times the trim window without a restart."""
    from client_agent.appliance import start_maintenance_thread
    from client_agent.runtime_config import RuntimeConfig

    built: dict[str, object] = {}

    def fake_rolling_buffer(*, base_dir, buffer_hours, **kw):
        buf = MagicMock()
        built["buffer"] = buf
        return buf

    rc = RuntimeConfig(
        buffer_hours=8,  # as if a boot-time apply already overrode env=1
        polling_interval_seconds=5,
        heartbeat_interval_seconds=30,
        upload_chunk_bytes=52_428_800,
    )

    with (
        patch("client_agent.appliance.RollingBuffer", side_effect=fake_rolling_buffer),
        patch("client_agent.appliance._maintenance_loop"),
    ):
        thread = start_maintenance_thread(
            buffer_dir=tmp_path / "buf",
            environ={"BUFFER_HOURS": "1"},
            runtime_config=rc,
        )

    thread.join(timeout=2)
    buf = built["buffer"]
    # Seeded to the runtime-config value (8), not the env value (1).
    assert buf.set_buffer_hours.call_args_list[0].args == (8,)
    # A later platform edit pushes through the wired setter.
    rc.apply({"buffer_hours": 12})
    assert buf.set_buffer_hours.call_args_list[-1].args == (12,)


def test_main_starts_maintenance_thread_in_platform_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wiring guard: platform-mode ``main()`` must start the maintenance
    thread, else ``BUFFER_HOURS`` stays dead code and the box fills up
    (issue #51). The poller thread is patched too so the test doesn't
    spawn real background loops."""
    import httpx
    import respx

    from client_agent.appliance import main

    env_dir = tmp_path / "etc-cctv-client"
    env_dir.mkdir()
    (env_dir / "r2.env").write_text(
        "R2_ENDPOINT=https://acct.r2.cloudflarestorage.com\n"
        "R2_ACCESS_KEY_ID=AK-test\n"
        "R2_SECRET_ACCESS_KEY=SK-test\n"
        "R2_BUCKET=surveillance-data\n"
    )
    (env_dir / "platform.env").write_text(
        "PLATFORM_URL=https://platform.example\nAPPLIANCE_TOKEN=tok\nBUFFER_HOURS=1\n"
    )

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    for k in (
        "R2_ENDPOINT",
        "R2_ACCESS_KEY_ID",
        "R2_SECRET_ACCESS_KEY",
        "R2_BUCKET",
        "PLATFORM_URL",
        "APPLIANCE_TOKEN",
        "BUFFER_HOURS",
    ):
        monkeypatch.delenv(k, raising=False)

    with respx.mock(base_url="https://platform.example") as mock:
        mock.post("/appliance/register").mock(
            return_value=httpx.Response(
                200, json={"appliance_id": "app-1", "tenant_id": "tenant-1"}
            )
        )
        mock.post("/appliance/cameras").mock(return_value=httpx.Response(204))
        mock.post("/appliance/heartbeat").mock(
            return_value=httpx.Response(200, json={"config": {"cameras": []}})
        )

        with (
            patch("client_agent.appliance.serve"),
            patch("client_agent.appliance.start_poller_thread"),
            patch("client_agent.appliance.start_maintenance_thread") as fake_maint,
        ):
            main(["--env-dir", str(env_dir)])

    fake_maint.assert_called_once()
    call_kwargs = fake_maint.call_args.kwargs
    assert "buffer_dir" in call_kwargs
    assert "environ" in call_kwargs


def test_main_does_not_start_maintenance_thread_in_legacy_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without platform.env the appliance runs the legacy flow — no rolling
    buffer, so no maintenance thread. Starting it anyway would trim a
    directory that legacy mode never populates (harmless) but signals a
    mode-detection regression."""
    env_dir = tmp_path / "etc-cctv-client"
    env_dir.mkdir()
    (env_dir / "r2.env").write_text(
        "R2_ENDPOINT=https://acct.r2.cloudflarestorage.com\n"
        "R2_ACCESS_KEY_ID=AK-test\n"
        "R2_SECRET_ACCESS_KEY=SK-test\n"
        "R2_BUCKET=surveillance-data\n"
    )

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    for k in (
        "R2_ENDPOINT",
        "R2_ACCESS_KEY_ID",
        "R2_SECRET_ACCESS_KEY",
        "R2_BUCKET",
        "PLATFORM_URL",
        "APPLIANCE_TOKEN",
    ):
        monkeypatch.delenv(k, raising=False)

    with (
        patch("client_agent.appliance.serve"),
        patch("client_agent.appliance.start_maintenance_thread") as fake_maint,
    ):
        from client_agent.appliance import main

        main(["--env-dir", str(env_dir)])

    fake_maint.assert_not_called()


# ----- health telemetry rides the heartbeat (#92) -----


def test_run_platform_session_reports_disk_buffer_depth_and_version(tmp_path) -> None:
    """The session samples the box's own health each beat.

    Before this the platform had no way to see a filling disk (a production
    appliance burned 1.2 GB/day for a week behind healthy heartbeats) or how
    far a buffer actually reached (#90's ~1 h cap hid for weeks). All three
    signals are sampled per-iteration, not at boot, so a disk that fills at
    03:00 shows up on the next beat rather than the next restart.

    Disk is read from the *buffer* volume — that is the thing that grows, and
    on an appliance it need not be the same filesystem as ``/``."""
    import os
    from datetime import UTC, datetime

    import httpx
    import respx

    from client_agent.appliance import run_platform_session
    from client_agent.buffer import RollingBuffer
    from client_agent.platform import PlatformClient

    base = tmp_path / "cctv-buffer"
    oldest = datetime(2026, 7, 21, 4, 52, 22, tzinfo=UTC)
    chunk = base / "cam-1" / "chunk_1.mp4"
    chunk.parent.mkdir(parents=True)
    chunk.write_bytes(b"fake-mp4")
    os.utime(chunk, (oldest.timestamp(), oldest.timestamp()))

    buffer = RollingBuffer(base_dir=base, buffer_hours=6, segment_seconds=3600)

    with respx.mock(base_url="https://platform.example") as mock:
        mock.post("/appliance/register").mock(
            return_value=httpx.Response(
                200, json={"appliance_id": "app-1", "tenant_id": "tenant-1"}
            )
        )
        mock.post("/appliance/cameras").mock(return_value=httpx.Response(204))
        heartbeat_route = mock.post("/appliance/heartbeat").mock(
            return_value=httpx.Response(200, json={"config": {"cameras": []}})
        )
        client = PlatformClient(base_url="https://platform.example", token="tok")

        run_platform_session(
            platform_client=client,
            discover_fn=lambda: [],
            recorder_factory=lambda: MagicMock(),
            environ={"HOSTNAME": "cctv-mini-01"},
            version="ce95aad",
            buffer=buffer,
        )

    import json as _json

    body = _json.loads(heartbeat_route.calls.last.request.read())
    assert body["agent_version"] == "ce95aad"
    assert body["buffer_depth"] == {"cam-1": "2026-07-21T04:52:22+00:00"}
    # Real syscall against tmp_path's volume — assert the shape and that the
    # reading is plausible, not an exact figure the CI disk cannot guarantee.
    assert isinstance(body["disk_free_bytes"], int)
    assert isinstance(body["disk_total_bytes"], int)
    assert 0 < body["disk_free_bytes"] <= body["disk_total_bytes"]


def test_run_platform_session_without_buffer_omits_health_fields() -> None:
    """A legacy / single-iteration caller passes no buffer. It must still
    heartbeat — telemetry is an addition to the beat, never a precondition
    for it — and must omit the fields rather than send zeros, which the
    platform would band as a full disk and flag CRITICAL."""
    import httpx
    import respx

    from client_agent.appliance import run_platform_session
    from client_agent.platform import PlatformClient

    with respx.mock(base_url="https://platform.example") as mock:
        mock.post("/appliance/register").mock(
            return_value=httpx.Response(
                200, json={"appliance_id": "app-1", "tenant_id": "tenant-1"}
            )
        )
        mock.post("/appliance/cameras").mock(return_value=httpx.Response(204))
        heartbeat_route = mock.post("/appliance/heartbeat").mock(
            return_value=httpx.Response(200, json={"config": {"cameras": []}})
        )
        client = PlatformClient(base_url="https://platform.example", token="tok")

        run_platform_session(
            platform_client=client,
            discover_fn=lambda: [],
            recorder_factory=lambda: MagicMock(),
            environ={},
        )

    import json as _json

    body = _json.loads(heartbeat_route.calls.last.request.read())
    for key in ("disk_free_bytes", "disk_total_bytes", "buffer_depth", "buffer_newest"):
        assert key not in body


# ----- buffer liveness rides the heartbeat (#94) -----


def test_run_platform_session_reports_buffer_newest_per_camera(tmp_path) -> None:
    """Every beat carries the newest chunk mtime beside the oldest, so the
    platform can distinguish a recording camera from a stopped one.

    Without it every camera card read ``Nagrywanie: brak danych``, and the
    depth metric it did have inverted under the exact fault it existed to
    catch — a stopped recorder's depth climbed on its own until the warning
    self-cleared (gpu-exchange#158).

    Both cameras here hold history, so both appear in ``buffer_depth``; only
    ``buffer_newest`` separates the live one from the one that stopped hours
    ago."""
    import os
    from datetime import UTC, datetime, timedelta

    import httpx
    import respx

    from client_agent.appliance import run_platform_session
    from client_agent.buffer import RollingBuffer
    from client_agent.platform import PlatformClient

    base = tmp_path / "cctv-buffer"
    now = datetime(2026, 7, 21, 10, 0, 0, tzinfo=UTC)

    def _chunk(cam: str, name: str, at: datetime) -> None:
        path = base / cam / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fake-mp4")
        os.utime(path, (at.timestamp(), at.timestamp()))

    # cam-live: still writing. cam-dead: same depth, last write 3 h ago.
    _chunk("cam-live", "chunk_1.mp4", now - timedelta(hours=5))
    _chunk("cam-live", "chunk_2.mp4", now - timedelta(seconds=12))
    _chunk("cam-dead", "chunk_1.mp4", now - timedelta(hours=5))
    _chunk("cam-dead", "chunk_2.mp4", now - timedelta(hours=3))

    buffer = RollingBuffer(base_dir=base, buffer_hours=6, segment_seconds=3600)

    with respx.mock(base_url="https://platform.example") as mock:
        mock.post("/appliance/register").mock(
            return_value=httpx.Response(
                200, json={"appliance_id": "app-1", "tenant_id": "tenant-1"}
            )
        )
        mock.post("/appliance/cameras").mock(return_value=httpx.Response(204))
        heartbeat_route = mock.post("/appliance/heartbeat").mock(
            return_value=httpx.Response(200, json={"config": {"cameras": []}})
        )
        client = PlatformClient(base_url="https://platform.example", token="tok")

        run_platform_session(
            platform_client=client,
            discover_fn=lambda: [],
            recorder_factory=lambda: MagicMock(),
            environ={},
            buffer=buffer,
        )

    import json as _json

    body = _json.loads(heartbeat_route.calls.last.request.read())
    assert body["buffer_newest"] == {
        "cam-live": (now - timedelta(seconds=12)).isoformat(),
        "cam-dead": (now - timedelta(hours=3)).isoformat(),
    }
    # Depth is identical for both — proof the new field is what carries the
    # distinction, not a re-derivation of the old one.
    assert body["buffer_depth"] == {
        "cam-live": (now - timedelta(hours=5)).isoformat(),
        "cam-dead": (now - timedelta(hours=5)).isoformat(),
    }


# ----- buffer continuity rides the heartbeat (#95) -----


def test_run_platform_session_reports_buffer_gaps_per_camera(tmp_path) -> None:
    """Every beat carries the holes beside the two ends of the buffer.

    The camera here is the one neither existing signal can catch: it flapped
    for 30 min and recovered, so its depth spans the full window and its
    newest mtime is seconds old. Depth and staleness both read green, and the
    hole is real. Until this ships the platform renders ``Ciągłość: brak
    danych`` for the whole fleet and its submit gate is inert
    (gpu-exchange#159 landed and deployed, waiting on this half).

    The intact camera asserting ``[]`` is the load-bearing half of the
    assertion: the platform types unknown coverage separately from continuous
    coverage, so omitting it here would leave it permanently unknown rather
    than verified — the gate would never engage for a camera that has never
    had a problem."""
    import os
    from datetime import UTC, datetime, timedelta

    import httpx
    import respx

    from client_agent.appliance import run_platform_session
    from client_agent.buffer import RollingBuffer
    from client_agent.platform import PlatformClient

    base = tmp_path / "cctv-buffer"
    now = datetime(2026, 7, 21, 16, 28, 0, tzinfo=UTC)

    def _chunk(cam: str, name: str, at: datetime) -> None:
        path = base / cam / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fake-mp4")
        os.utime(path, (at.timestamp(), at.timestamp()))

    # test1: unbroken, back-to-back minutes.
    for i in range(3):
        _chunk("test1", f"chunk_{i}.mp4", now - timedelta(seconds=60 * (2 - i)))
    # test2: the production canary — recorded to 15:56, unreachable ~30 min,
    # recovered at 16:27 and back to back-to-back minutes since. Only the one
    # outage is a hole; the post-recovery chunks must not add a second.
    _chunk("test2", "chunk_0.mp4", datetime(2026, 7, 21, 15, 56, 0, tzinfo=UTC))
    _chunk("test2", "chunk_1.mp4", now - timedelta(seconds=60))
    _chunk("test2", "chunk_2.mp4", now)

    buffer = RollingBuffer(base_dir=base, buffer_hours=6, segment_seconds=60)

    with respx.mock(base_url="https://platform.example") as mock:
        mock.post("/appliance/register").mock(
            return_value=httpx.Response(
                200, json={"appliance_id": "app-1", "tenant_id": "tenant-1"}
            )
        )
        mock.post("/appliance/cameras").mock(return_value=httpx.Response(204))
        heartbeat_route = mock.post("/appliance/heartbeat").mock(
            return_value=httpx.Response(200, json={"config": {"cameras": []}})
        )
        client = PlatformClient(base_url="https://platform.example", token="tok")

        run_platform_session(
            platform_client=client,
            discover_fn=lambda: [],
            recorder_factory=lambda: MagicMock(),
            environ={},
            buffer=buffer,
        )

    import json as _json

    body = _json.loads(heartbeat_route.calls.last.request.read())
    assert body["buffer_gaps"] == {
        "test1": [],
        "test2": [
            {
                "from": "2026-07-21T15:56:00+00:00",
                "to": "2026-07-21T16:26:00+00:00",
            }
        ],
    }
    # Both cameras still report a healthy span and a fresh write — which is
    # precisely why the span alone was not enough.
    assert body["buffer_newest"]["test2"] == now.isoformat()


# ----- recording health rides the heartbeat (#93) -----


def _run_session_capturing_status(active_recorders):
    """Drive one ``run_platform_session`` and return the heartbeat's ``status``."""
    import json as _json

    import httpx
    import respx

    from client_agent.appliance import run_platform_session
    from client_agent.platform import PlatformClient

    with respx.mock(base_url="https://platform.example") as mock:
        mock.post("/appliance/register").mock(
            return_value=httpx.Response(
                200, json={"appliance_id": "app-1", "tenant_id": "tenant-1"}
            )
        )
        mock.post("/appliance/cameras").mock(return_value=httpx.Response(204))
        heartbeat_route = mock.post("/appliance/heartbeat").mock(
            return_value=httpx.Response(200, json={"config": {"cameras": []}})
        )
        run_platform_session(
            platform_client=PlatformClient(base_url="https://platform.example", token="tok"),
            discover_fn=lambda: [],
            recorder_factory=lambda: MagicMock(),
            environ={},
            active_recorders=active_recorders,
        )

    return _json.loads(heartbeat_route.calls.last.request.read())["status"]


def test_heartbeat_status_carries_recording_health_when_broken() -> None:
    """The failure the box already knew about now reaches the wire.

    ``status`` was a hardcoded ``{}`` on every beat, so the platform's
    ``appliances.last_error`` was permanently NULL and the fault banner it
    ships had never rendered once."""
    dead = MagicMock()
    dead.status.return_value = SimpleNamespace(
        state="failed", message="method DESCRIBE failed: 401 Unauthorized"
    )
    dead.is_running.return_value = False

    assert _run_session_capturing_status({"cam-1": dead}) == {
        "recordingStatus": "recording_failed",
        "reason": "rtsp_auth",
    }


def test_heartbeat_status_carries_recording_health_when_healthy() -> None:
    """Healthy beats carry ``status`` too — that is what clears a fault.

    ``deriveApplianceLastError`` reads a missing ``recordingStatus`` as "no
    evidence" and leaves the stored value untouched, precisely so a beat never
    erases a real error. The consequence is that only a healthy beat can clear
    one: emitting ``status`` only when broken would pin an appliance's
    first-ever failure to its admin page forever."""
    live = MagicMock()
    live.status.return_value = SimpleNamespace(state="recording", message="")
    live.is_running.return_value = True

    assert _run_session_capturing_status({"cam-1": live}) == {
        "recordingStatus": "recording",
        "reason": None,
    }


# ----- annotation poller wiring (gpu-exchange#302) -----


def test_the_annotation_poller_runs_only_where_the_installer_set_both_directories(tmp_path) -> None:
    """The windows and projects directories come from the appliance installer
    (gpu-exchange#298); a box without zone-annotator never claims a window."""
    from client_agent.annotation_poller import AnnotationPoller
    from client_agent.appliance import build_annotation_poller

    dirs = {
        "ANNOTATION_WINDOWS_DIR": str(tmp_path / "windows"),
        "ANNOTATION_PROJECTS_DIR": str(tmp_path / "projects"),
    }
    one = {"ANNOTATION_WINDOWS_DIR": str(tmp_path / "windows")}

    def build(environ):
        return build_annotation_poller(
            platform_client=object(), buffer_dir=tmp_path / "buffer", environ=environ
        )

    assert build({}) is None
    assert build(one) is None
    assert isinstance(build(dirs), AnnotationPoller)


# ----- Camera passwords stay on the box's camera LAN (audit 2026-12, leads 10, 13, 14) -----


class _SessionPlatform:
    """Duck-typed platform client for one session; records what was pushed."""

    def __init__(self, cameras: list[dict]) -> None:
        self.cameras = cameras
        self.pushed: list[dict] = []

    def register(self, **_kwargs: object) -> object:
        return SimpleNamespace(settings=None)

    def push_cameras(self, payload: list[dict]) -> None:
        self.pushed.extend(payload)

    def heartbeat(self, **_kwargs: object) -> object:
        from client_agent.platform import HeartbeatResponse

        return HeartbeatResponse(config={"cameras": self.cameras})


def test_platform_session_gives_the_default_pair_only_to_cameras_discovery_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The production set-up keeps recording: the white-label cameras the path
    probe found at 192.168.88.x get the default pair. A camera whose URL the
    tenant pointed at another host gets none (lead 10)."""
    from client_agent import discovery
    from client_agent.appliance import run_platform_session
    from client_agent.discovery import DiscoveredCamera

    monkeypatch.setattr(discovery, "_local_ipv4_subnet", lambda: "192.168.88.0/24")
    probed = DiscoveredCamera(
        ip="192.168.88.85",
        port=554,
        vendor="Generic IP camera (RTSP-probed)",
        model="",
        rtsp_url="rtsp://192.168.88.85:554/unicast/c1/s0/live",
        discovery_method="rtsp-probe",
    )
    platform = _SessionPlatform(
        [
            {"id": "parking", "enabled": True, "rtsp_url": probed.rtsp_url},
            {"id": "moved", "enabled": True, "rtsp_url": "rtsp://203.0.113.9:554/live"},
        ]
    )
    started: dict[str, str] = {}

    def recorder_factory() -> object:
        rec = MagicMock()
        rec.start.side_effect = lambda url, duration_s, camera_id: started.update({camera_id: url})
        return rec

    camera_hosts: set[str] = set()
    run_platform_session(
        platform_client=platform,  # type: ignore[arg-type]
        discover_fn=lambda: [probed],
        recorder_factory=recorder_factory,
        environ={"RTSP_DEFAULT_USER": "admin", "RTSP_DEFAULT_PASS": "dummy-default"},
        camera_hosts=camera_hosts,
    )

    assert started["parking"] == "rtsp://admin:dummy-default@192.168.88.85:554/unicast/c1/s0/live"
    assert started["moved"] == "rtsp://203.0.113.9:554/live"
    assert camera_hosts == {"192.168.88.85"}


def test_cameras_reach_the_platform_without_passwords() -> None:
    """Lead 13: a Stage-2 vendor template embeds the camera password in rtsp_url,
    and some ONVIF firmwares return userinfo in the snapshot URI. The platform
    stored and rendered both. The box re-attaches passwords itself when it opens
    a stream, so nothing pushed carries them."""
    from client_agent.appliance import _camera_to_push_dict
    from client_agent.discovery import DiscoveredCamera

    body = _camera_to_push_dict(
        DiscoveredCamera(
            ip="192.168.88.30",
            port=554,
            vendor="Hikvision",
            model="",
            rtsp_url="rtsp://admin:dummy-default@192.168.88.30:554/Streaming/Channels/101",
            snapshot_url="http://admin:dummy-default@192.168.88.30/ISAPI/Streaming/channels/101/picture",
            discovery_method="rtsp-scan",
        )
    )

    assert body["rtsp_url"] == "rtsp://192.168.88.30:554/Streaming/Channels/101"
    assert body["model_info"]["snapshot_url"] == (
        "http://192.168.88.30/ISAPI/Streaming/channels/101/picture"
    )


def test_recorder_death_log_carries_no_camera_password(caplog) -> None:
    """Lead 14: ffmpeg's stderr echoes the input URL, which carries the password
    the box injected, and the respawn warning logged it to the journal."""
    import logging

    from client_agent.appliance import reconcile_recorders
    from client_agent.recorder import RecorderStatus

    class DeadHandle:
        def is_running(self) -> bool:
            return False

        def status(self) -> RecorderStatus:
            return RecorderStatus(
                state="failed",
                job_id="job-1",
                message="rtsp://admin:dummy-default@192.168.88.85:554/live: 401 Unauthorized",
            )

    with caplog.at_level(logging.WARNING, logger="client_agent.appliance"):
        reconcile_recorders(
            [{"id": "cam-1", "enabled": True, "rtsp_url": "rtsp://192.168.88.85:554/live"}],
            active={"cam-1": DeadHandle()},
            spawn=lambda cam: object(),
            stop=lambda h: None,
        )

    assert "401 Unauthorized" in caplog.text
    assert "dummy-default" not in caplog.text
