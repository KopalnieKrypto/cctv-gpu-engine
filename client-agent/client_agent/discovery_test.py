"""Tests for ONVIF camera discovery (issue #21).

The discovery module's job: run WS-Discovery probe, enrich every match with
vendor/model/RTSP/snapshot info, return a list. The two network surfaces
(WS-Discovery multicast, ONVIF SOAP per device) are injected as ``probe_fn``
and ``enrich_fn`` so these unit tests never touch the network — mocks live
only at the system boundary.

The real implementations of ``probe_fn``/``enrich_fn`` use ``wsdiscovery``
and ``onvif-zeep`` and are exercised only by the manual test on a physical
camera in the operator's LAN (issue #21 acceptance criterion 7).
"""

from __future__ import annotations

from client_agent.discovery import (
    DiscoveredCamera,
    ProbeMatch,
    discover_cameras,
    identify_vendor_from_rtsp_options,
)


def test_discover_cameras_returns_list_from_probe_and_enrich() -> None:
    """End-to-end shape: every ProbeMatch coming out of the probe gets
    handed to ``enrich_fn``; whatever DiscoveredCamera the enricher returns
    ends up in the list, in the same order.

    This is the tracer bullet — proves the probe→enrich→list path is wired
    before we add any of the real ONVIF behavior."""
    probe_matches = [
        ProbeMatch(ip="192.168.1.10", port=80, xaddr="http://192.168.1.10/onvif/device_service"),
        ProbeMatch(ip="192.168.1.11", port=80, xaddr="http://192.168.1.11/onvif/device_service"),
    ]
    enriched = {
        "http://192.168.1.10/onvif/device_service": DiscoveredCamera(
            ip="192.168.1.10",
            port=80,
            vendor="Hikvision",
            model="DS-2CD2042",
            rtsp_url="rtsp://192.168.1.10:554/Streaming/Channels/101",
            snapshot_url="http://192.168.1.10/Streaming/Channels/101/picture",
        ),
        "http://192.168.1.11/onvif/device_service": DiscoveredCamera(
            ip="192.168.1.11",
            port=80,
            vendor="Dahua",
            model="IPC-HFW1230S",
            rtsp_url="rtsp://192.168.1.11:554/cam/realmonitor?channel=1&subtype=0",
            snapshot_url=None,
        ),
    }

    def fake_probe(timeout: float) -> list[ProbeMatch]:
        return list(probe_matches)

    def fake_enrich(match: ProbeMatch, _creds=None) -> DiscoveredCamera | None:
        return enriched[match.xaddr]

    cameras = discover_cameras(probe_fn=fake_probe, enrich_fn=fake_enrich)

    assert cameras == [enriched[m.xaddr] for m in probe_matches]


def test_discover_cameras_skips_matches_that_fail_to_enrich() -> None:
    """One unresponsive / non-conforming camera must not sink the whole list.

    ``enrich_fn`` returning ``None`` is the signal: the device replied to
    WS-Discovery but its ONVIF service didn't answer GetStreamUri (auth
    required, vendor quirk, network blip). The operator still sees every
    camera that *did* respond — the rest can be retried on a re-scan."""
    matches = [
        ProbeMatch(ip="10.0.0.1", port=80, xaddr="http://a/onvif"),
        ProbeMatch(ip="10.0.0.2", port=80, xaddr="http://b/onvif"),
        ProbeMatch(ip="10.0.0.3", port=80, xaddr="http://c/onvif"),
    ]
    good_a = DiscoveredCamera(
        ip="10.0.0.1", port=80, vendor="V", model="M", rtsp_url="rtsp://10.0.0.1/s"
    )
    good_c = DiscoveredCamera(
        ip="10.0.0.3", port=80, vendor="V", model="M", rtsp_url="rtsp://10.0.0.3/s"
    )

    def fake_probe(_: float) -> list[ProbeMatch]:
        return list(matches)

    def fake_enrich(match: ProbeMatch, _creds=None) -> DiscoveredCamera | None:
        return {"http://a/onvif": good_a, "http://b/onvif": None, "http://c/onvif": good_c}[
            match.xaddr
        ]

    cameras = discover_cameras(probe_fn=fake_probe, enrich_fn=fake_enrich)

    assert cameras == [good_a, good_c]


def test_discover_cameras_default_timeout_is_at_most_5_seconds() -> None:
    """Issue #21: ``WS-Discovery działa z timeoutem ≤ 5 s i nie blokuje
    request thread Flask poza ten limit``. The default goes straight into
    ``probe_fn(timeout)`` so the Flask handler is bounded without the route
    needing to know how WS-Discovery works."""
    captured: list[float] = []

    def spy_probe(timeout: float) -> list[ProbeMatch]:
        captured.append(timeout)
        return []

    discover_cameras(probe_fn=spy_probe, enrich_fn=lambda m, c: None)

    assert captured == [5.0]
    assert captured[0] <= 5.0


def test_discover_cameras_forwards_explicit_timeout_to_probe() -> None:
    """Caller-supplied timeout overrides the default — useful for tests and
    for the Flask handler if we ever want to lower the bound under load."""
    captured: list[float] = []

    def spy_probe(timeout: float) -> list[ProbeMatch]:
        captured.append(timeout)
        return []

    discover_cameras(timeout=2.5, probe_fn=spy_probe, enrich_fn=lambda m: None)

    assert captured == [2.5]


def test_discovered_camera_default_discovery_method_is_onvif() -> None:
    """``discovery_method`` distinguishes Stage 1 (ONVIF) from Stage 2
    (RTSP-scan) hits in the UI. Existing call sites construct cameras
    without specifying it — they're all ONVIF, so the default keeps them
    correct without code changes."""
    cam = DiscoveredCamera(
        ip="10.0.0.1", port=80, vendor="V", model="M", rtsp_url="rtsp://10.0.0.1/"
    )
    assert cam.discovery_method == "onvif"


def test_discover_cameras_appends_rtsp_scan_results_to_onvif() -> None:
    """Two-stage discovery: ONVIF Stage 1 plus RTSP-scan Stage 2. Stage 2
    catches cameras that don't expose ONVIF (disabled, locked-down vendor
    quirks) — issue #21 follow-up: cover all cases.

    The merge is order-preserving: ONVIF cameras render first (higher-trust
    signal — vendor/model came from the device itself), RTSP-scan after."""
    onvif_match = ProbeMatch(ip="10.0.0.1", port=80, xaddr="http://10.0.0.1/onvif")
    onvif_cam = DiscoveredCamera(
        ip="10.0.0.1", port=80, vendor="Hik", model="X", rtsp_url="rtsp://10.0.0.1/s"
    )
    rtsp_cam = DiscoveredCamera(
        ip="10.0.0.2",
        port=554,
        vendor="Dahua",
        model="",
        rtsp_url="rtsp://10.0.0.2:554/cam/realmonitor",
        discovery_method="rtsp-scan",
    )

    cams = discover_cameras(
        probe_fn=lambda _: [onvif_match],
        enrich_fn=lambda _m, _c: onvif_cam,
        rtsp_scan_fn=lambda timeout: [rtsp_cam],
    )

    assert cams == [onvif_cam, rtsp_cam]


def test_discover_cameras_dedupes_rtsp_scan_against_onvif_by_ip() -> None:
    """If a camera answered both Stage 1 (ONVIF) and Stage 2 (RTSP scan),
    the ONVIF result wins — it carries vendor/model/snapshot. Without this
    dedupe the operator sees the same physical camera twice with different
    metadata, which is confusing and breaks the click-to-paste flow."""
    onvif_match = ProbeMatch(ip="10.0.0.1", port=80, xaddr="http://10.0.0.1/onvif")
    onvif_cam = DiscoveredCamera(
        ip="10.0.0.1", port=80, vendor="Hik", model="X", rtsp_url="rtsp://10.0.0.1/s"
    )
    rtsp_dup = DiscoveredCamera(
        ip="10.0.0.1",  # SAME IP as the ONVIF hit
        port=554,
        vendor="Hikvision",
        model="",
        rtsp_url="rtsp://10.0.0.1:554/Streaming/Channels/101",
        discovery_method="rtsp-scan",
    )
    rtsp_unique = DiscoveredCamera(
        ip="10.0.0.2",
        port=554,
        vendor="Dahua",
        model="",
        rtsp_url="rtsp://10.0.0.2:554/cam/realmonitor",
        discovery_method="rtsp-scan",
    )

    cams = discover_cameras(
        probe_fn=lambda _: [onvif_match],
        enrich_fn=lambda _m, _c: onvif_cam,
        rtsp_scan_fn=lambda timeout: [rtsp_dup, rtsp_unique],
    )

    # ONVIF kept, dup dropped, unique RTSP kept.
    assert cams == [onvif_cam, rtsp_unique]


def test_discover_cameras_without_rtsp_scan_fn_runs_only_stage_1() -> None:
    """No ``rtsp_scan_fn`` → behavior matches pre-extension: only ONVIF.
    Lets existing call sites stay unchanged and lets tests of Stage 1
    behavior keep passing fakes only for ``probe_fn``/``enrich_fn``."""
    onvif_cam = DiscoveredCamera(
        ip="10.0.0.1", port=80, vendor="V", model="M", rtsp_url="rtsp://10.0.0.1/"
    )
    cams = discover_cameras(
        probe_fn=lambda _: [ProbeMatch(ip="10.0.0.1", port=80, xaddr="http://10.0.0.1/")],
        enrich_fn=lambda _m, _c: onvif_cam,
        # rtsp_scan_fn not supplied
    )
    assert cams == [onvif_cam]


def test_discovered_camera_accepts_rtsp_scan_method() -> None:
    """RTSP-scan results need an explicit method tag so the UI can show a
    different badge and the merge logic can pick ONVIF over RTSP-scan when
    both find the same IP."""
    cam = DiscoveredCamera(
        ip="10.0.0.2",
        port=554,
        vendor="Hikvision",
        model="",
        rtsp_url="rtsp://10.0.0.2:554/Streaming/Channels/101",
        discovery_method="rtsp-scan",
    )
    assert cam.discovery_method == "rtsp-scan"


# ===== RTSP-scan vendor identification (Stage 2) =====


def test_identify_vendor_hikvision_from_server_header() -> None:
    """Hikvision RTSP servers identify themselves with a ``Hikvision`` or
    ``Webs/Vx.x.xx`` token in the Server header. Manual test on the
    operator's LAN (192.168.50.2-9) confirmed this — that's how the code
    knows to use ``/Streaming/Channels/101`` as the URL template."""
    assert identify_vendor_from_rtsp_options("Hikvision-Webs/V3.4.96 build 18") == "Hikvision"
    assert identify_vendor_from_rtsp_options("HIKVISION") == "Hikvision"


def test_identify_vendor_dahua_from_server_header() -> None:
    """Dahua's stock firmware reports ``Dahua Rtsp Server`` or just ``Dahua``."""
    assert identify_vendor_from_rtsp_options("Dahua Rtsp Server") == "Dahua"


def test_identify_vendor_axis_from_server_header() -> None:
    assert identify_vendor_from_rtsp_options("AXIS Q1755") == "Axis"


def test_identify_vendor_reolink_from_server_header() -> None:
    """Reolink uses a stock ``Rtsp Server`` token but the camera HTTP server
    is ``Reolink``. We accept both because operators sometimes look at the
    HTTP page first and the same string flows through."""
    assert identify_vendor_from_rtsp_options("Reolink") == "Reolink"


def test_identify_vendor_foscam_from_server_header() -> None:
    """Foscam-style RTSP servers (also Wansview rebrands) report
    ``Netwave IP Camera`` — the chipset vendor."""
    assert identify_vendor_from_rtsp_options("Foscam") == "Foscam"
    assert identify_vendor_from_rtsp_options("Netwave IP Camera") == "Foscam"


def test_identify_vendor_unknown_returns_unknown() -> None:
    """Anything we can't match (white-label IPC, custom firmware, missing
    header) collapses to ``Unknown`` — the UI still shows the IP/RTSP URL,
    just without a vendor-specific path. Operator can copy/paste manually."""
    assert identify_vendor_from_rtsp_options("Random Server String") == "Unknown"
    assert identify_vendor_from_rtsp_options("") == "Unknown"
    assert identify_vendor_from_rtsp_options(None) == "Unknown"


# ===== Credentials resolver =====


def test_resolve_credentials_returns_none_when_env_empty() -> None:
    """No defaults, no per-IP override → None. The discovery code treats
    ``None`` as the signal to fall back to auth-less ONVIF or to render the
    RTSP URL without ``user:pass@``."""
    from client_agent.discovery import resolve_camera_credentials

    assert resolve_camera_credentials("192.168.50.2", {}, default_ok=True) is None


def test_resolve_credentials_uses_default_when_no_per_ip_override() -> None:
    """``RTSP_DEFAULT_USER`` + ``RTSP_DEFAULT_PASS`` apply to every camera
    that doesn't have a specific override. This is the common case — one
    set of creds for a whole NVR."""
    from client_agent.discovery import resolve_camera_credentials

    env = {"RTSP_DEFAULT_USER": "admin", "RTSP_DEFAULT_PASS": "Secret1!"}
    assert resolve_camera_credentials("192.168.50.2", env, default_ok=True) == ("admin", "Secret1!")


def test_resolve_credentials_per_ip_overrides_default() -> None:
    """Per-IP override wins. Important when one camera in a set has a
    different password (e.g. previously deployed with stock creds and
    never rotated)."""
    from client_agent.discovery import resolve_camera_credentials

    env = {
        "RTSP_DEFAULT_USER": "admin",
        "RTSP_DEFAULT_PASS": "Default1!",
        "RTSP_CAM_192_168_50_2_USER": "operator",
        "RTSP_CAM_192_168_50_2_PASS": "Special2#",
    }
    assert resolve_camera_credentials("192.168.50.2", env, default_ok=True) == (
        "operator",
        "Special2#",
    )
    # Other IPs still get the default.
    assert resolve_camera_credentials("192.168.50.3", env, default_ok=True) == (
        "admin",
        "Default1!",
    )


def test_resolve_credentials_sanitizes_dots_to_underscores() -> None:
    """IPs contain ``.`` which are invalid in env-var names. We document the
    mapping (``192.168.50.2`` → ``RTSP_CAM_192_168_50_2_*``) and pin it
    here so the convention can't drift silently."""
    from client_agent.discovery import resolve_camera_credentials

    env = {
        "RTSP_CAM_10_0_0_5_USER": "u",
        "RTSP_CAM_10_0_0_5_PASS": "p",
    }
    assert resolve_camera_credentials("10.0.0.5", env, default_ok=True) == ("u", "p")


def test_resolve_credentials_returns_none_when_only_user_or_only_pass() -> None:
    """Half-configured envs are a misconfiguration, not a partial credential.
    Returning ``("admin", "")`` would make ONVIFCamera attempt blank-password
    auth which is worse than auth-less; return ``None`` and let the caller
    decide whether to attempt auth-less or skip."""
    from client_agent.discovery import resolve_camera_credentials

    assert (
        resolve_camera_credentials("10.0.0.1", {"RTSP_DEFAULT_USER": "admin"}, default_ok=True)
        is None
    )
    assert (
        resolve_camera_credentials("10.0.0.1", {"RTSP_DEFAULT_PASS": "x"}, default_ok=True) is None
    )


# ===== RTSP URL templates per vendor =====


def test_rtsp_template_hikvision_main_stream() -> None:
    """Hikvision main stream lives on ``/Streaming/Channels/101``. Sub
    stream is ``/102`` but Phase 1 picks main — it's what operators
    actually want to record from. URL ends up like
    ``rtsp://admin:Pass@192.168.50.2:554/Streaming/Channels/101``."""
    from client_agent.discovery import rtsp_template_for_vendor

    url = rtsp_template_for_vendor("Hikvision", "192.168.50.2", 554, ("admin", "Pass"))
    assert url == "rtsp://admin:Pass@192.168.50.2:554/Streaming/Channels/101"


def test_rtsp_template_dahua_main_stream() -> None:
    from client_agent.discovery import rtsp_template_for_vendor

    url = rtsp_template_for_vendor("Dahua", "10.0.0.5", 554, ("u", "p"))
    assert url == "rtsp://u:p@10.0.0.5:554/cam/realmonitor?channel=1&subtype=0"


def test_rtsp_template_axis() -> None:
    from client_agent.discovery import rtsp_template_for_vendor

    url = rtsp_template_for_vendor("Axis", "10.0.0.6", 554, ("u", "p"))
    assert url == "rtsp://u:p@10.0.0.6:554/axis-media/media.amp"


def test_rtsp_template_reolink() -> None:
    from client_agent.discovery import rtsp_template_for_vendor

    url = rtsp_template_for_vendor("Reolink", "10.0.0.7", 554, ("u", "p"))
    assert url == "rtsp://u:p@10.0.0.7:554/h264Preview_01_main"


def test_rtsp_template_foscam_uses_port_88() -> None:
    """Foscam IP cameras serve RTSP on :88 by default, not :554. The
    template includes the path ``/videoMain``. We honor the caller's
    ``port`` argument because the operator may have remapped it; default
    is 88 from the scanner side."""
    from client_agent.discovery import rtsp_template_for_vendor

    url = rtsp_template_for_vendor("Foscam", "10.0.0.8", 88, ("u", "p"))
    assert url == "rtsp://u:p@10.0.0.8:88/videoMain"


def test_rtsp_template_unknown_vendor_returns_bare_root() -> None:
    """Without a vendor we can't pick a path — return ``/`` so the operator
    sees the IP/port and can edit the path manually. Better than guessing
    wrong and giving them a confidently broken URL."""
    from client_agent.discovery import rtsp_template_for_vendor

    url = rtsp_template_for_vendor("Unknown", "10.0.0.9", 554, ("u", "p"))
    assert url == "rtsp://u:p@10.0.0.9:554/"


def test_rtsp_template_without_credentials_omits_user_pass() -> None:
    """No env creds yet → URL is still emitted but without ``user:pass@``.
    The UI surfaces this as "needs credentials" so the operator knows to
    populate ``cameras.env``. Once they do, a re-scan paints the same row
    with creds inline."""
    from client_agent.discovery import rtsp_template_for_vendor

    url = rtsp_template_for_vendor("Hikvision", "10.0.0.10", 554, None)
    assert url == "rtsp://10.0.0.10:554/Streaming/Channels/101"


def test_rtsp_template_url_encodes_password_special_chars() -> None:
    """Passwords with ``@``, ``:``, ``/`` would corrupt URL parsing.
    ``urllib.parse.quote`` with ``safe=""`` encodes them. Test pins this
    so a future "let's keep it readable" refactor doesn't reintroduce a
    bug where ``Pa$$:word`` becomes a URL parser exception."""
    from client_agent.discovery import rtsp_template_for_vendor

    url = rtsp_template_for_vendor("Hikvision", "10.0.0.11", 554, ("admin", "Pa$$:w@rd"))
    # ":" → "%3A", "@" → "%40", "$" → "%24"
    assert url == "rtsp://admin:Pa%24%24%3Aw%40rd@10.0.0.11:554/Streaming/Channels/101"


# ===== Strip credentials from URL (issue #22) =====


def test_strip_credentials_removes_user_pass_userinfo() -> None:
    """Issue #22: passwords must never reach the DOM. The discovery JSON
    response runs every ``rtsp_url`` through this helper so even when
    ONVIF GetStreamUri or the RTSP-scan template produced a URL with creds
    embedded, the UI receives a credential-free version."""
    from client_agent.discovery import strip_credentials_from_url

    url = "rtsp://admin:Secret1!@192.168.50.2:554/Streaming/Channels/101"
    assert strip_credentials_from_url(url) == "rtsp://192.168.50.2:554/Streaming/Channels/101"


def test_strip_credentials_passthrough_when_no_userinfo() -> None:
    """A URL that already lacks ``user:pass@`` survives unchanged — no
    accidental rewrite of host/port/path."""
    from client_agent.discovery import strip_credentials_from_url

    url = "rtsp://192.168.50.2:554/Streaming/Channels/101"
    assert strip_credentials_from_url(url) == url


def test_strip_credentials_handles_url_encoded_password() -> None:
    """Passwords with special chars are URL-encoded by
    :func:`rtsp_template_for_vendor`. Stripping must still work — the
    helper splits on ``@`` between userinfo and host, and ``%XX`` cannot
    contain a literal ``@`` because we encode it."""
    from client_agent.discovery import strip_credentials_from_url

    url = "rtsp://admin:Pa%24%24%3Aw%40rd@10.0.0.11:554/Streaming/Channels/101"
    assert strip_credentials_from_url(url) == "rtsp://10.0.0.11:554/Streaming/Channels/101"


def test_strip_credentials_preserves_path_with_at_sign() -> None:
    """``@`` is legal in a URL path (RFC 3986 §3.3). The helper must split
    only on the userinfo separator, not on the first ``@`` it sees, so a
    path like ``/foo@bar`` stays intact when there's no userinfo."""
    from client_agent.discovery import strip_credentials_from_url

    url = "rtsp://192.168.50.2:554/path@with@ats"
    assert strip_credentials_from_url(url) == url


def test_inject_credentials_adds_userinfo_to_bare_url() -> None:
    """Inverse of strip: the platform stores credential-free URLs (#22), so a
    consumer that must open the stream (the buffer recorder → ffmpeg) has to
    re-attach ``cameras.env`` creds first. An ONVIF ``GetStreamUri`` result is
    bare — without this it 401s and the recorder respawns forever."""
    from client_agent.discovery import inject_credentials

    url = "rtsp://192.168.88.89:554/unicast/c1/s0/live"
    assert (
        inject_credentials(url, ("admin", "secret"))
        == "rtsp://admin:secret@192.168.88.89:554/unicast/c1/s0/live"
    )


def test_inject_credentials_url_encodes_special_password() -> None:
    """Specials in the password (``#``/``@``/``:``) are percent-encoded so the
    resulting URL parses correctly downstream (ffmpeg, the recorder)."""
    from client_agent.discovery import inject_credentials

    url = "rtsp://192.168.88.89:554/unicast/c1/s0/live"
    assert (
        inject_credentials(url, ("admin", "Dummy#Pass12"))
        == "rtsp://admin:Dummy%23Pass12@192.168.88.89:554/unicast/c1/s0/live"
    )


def test_inject_credentials_noop_when_credentials_none() -> None:
    """No creds configured for the host → return the URL untouched."""
    from client_agent.discovery import inject_credentials

    url = "rtsp://192.168.88.89:554/unicast/c1/s0/live"
    assert inject_credentials(url, None) == url


def test_inject_credentials_noop_when_url_already_credentialed() -> None:
    """Idempotent: a URL already carrying userinfo is left alone, so applying
    inject unconditionally can't double-stamp creds."""
    from client_agent.discovery import inject_credentials

    url = "rtsp://admin:secret@192.168.88.89:554/unicast/c1/s0/live"
    assert inject_credentials(url, ("other", "creds")) == url


def test_inject_credentials_round_trips_with_strip() -> None:
    """``strip(inject(url, creds)) == url`` — the two helpers are exact inverses,
    which is the whole #22 store-stripped / use-injected contract."""
    from client_agent.discovery import inject_credentials, strip_credentials_from_url

    url = "rtsp://192.168.88.89:554/unicast/c1/s0/live"
    assert strip_credentials_from_url(inject_credentials(url, ("admin", "Dummy#Pass12"))) == url


# ===== Credentials resolver wired into discover_cameras =====


def test_discover_cameras_passes_resolved_credentials_to_enrich() -> None:
    """The resolver runs *per match* and its return value is handed to
    ``enrich_fn`` as a second argument. This is what lets ``_real_enrich``
    call ``ONVIFCamera(ip, port, user, pass)`` instead of auth-less — the
    tracer-bullet test on the operator's LAN showed every Hikvision-clone
    requires auth even for ``GetDeviceInformation``."""
    captured: list[tuple[ProbeMatch, tuple[str, str] | None]] = []

    def spy_enrich(match, creds):
        captured.append((match, creds))
        return DiscoveredCamera(
            ip=match.ip, port=match.port, vendor="V", model="M", rtsp_url=f"rtsp://{match.ip}/"
        )

    matches = [
        ProbeMatch(ip="192.168.50.2", port=80, xaddr="http://192.168.50.2/onvif"),
        ProbeMatch(ip="192.168.50.99", port=80, xaddr="http://192.168.50.99/onvif"),
    ]
    creds_per_ip = {
        "192.168.50.2": ("admin", "SecretPass"),
        "192.168.50.99": None,  # no override, no default
    }
    cams = discover_cameras(
        probe_fn=lambda _: list(matches),
        enrich_fn=spy_enrich,
        credentials_resolver=lambda ip: creds_per_ip[ip],
    )
    assert len(cams) == 2
    assert captured == [
        (matches[0], ("admin", "SecretPass")),
        (matches[1], None),
    ]


def test_discover_cameras_default_resolver_returns_none() -> None:
    """Without a configured resolver, every camera is treated as no-creds —
    auth-less ONVIF and credential-free RTSP templates. Same flow as before
    the resolver was wired in, so existing tests and call sites stay valid
    without touching them."""
    captured = []

    def spy_enrich(match, creds):
        captured.append(creds)
        return DiscoveredCamera(ip=match.ip, port=80, vendor="V", model="M", rtsp_url="rtsp://x/")

    discover_cameras(
        probe_fn=lambda _: [ProbeMatch(ip="1.2.3.4", port=80, xaddr="http://1.2.3.4/")],
        enrich_fn=spy_enrich,
    )
    assert captured == [None]


# ===== Vendor fallback by open-port fingerprint =====


def test_guess_vendor_hikvision_from_port_8000() -> None:
    """Manual test on the operator's LAN (192.168.50.2-9) showed: Hikvision
    (and many rebrands) strip the ``Server:`` header from RTSP OPTIONS
    responses for security-through-obscurity. The cameras still ship a
    proprietary management port at 8000 which is the practical fingerprint.
    Combined with port 554, that's a Hikvision."""
    from client_agent.discovery import guess_vendor_from_open_ports

    assert guess_vendor_from_open_ports({80, 554, 8000}) == "Hikvision"
    assert guess_vendor_from_open_ports({554, 8000}) == "Hikvision"


def test_guess_vendor_dahua_from_port_37777() -> None:
    """Dahua's proprietary management port is 37777 (their CMS/DMSS protocol).
    Like Hikvision, Dahua firmware sometimes drops the RTSP Server header on
    purpose; 37777 + 554 is the reliable shape."""
    from client_agent.discovery import guess_vendor_from_open_ports

    assert guess_vendor_from_open_ports({554, 37777}) == "Dahua"


def test_guess_vendor_unknown_when_no_signature_port() -> None:
    """Just RTSP open isn't enough to guess — could be any number of camera
    or NVR vendors that aren't Hikvision/Dahua. Return ``Unknown`` so the
    UI shows a generic ``rtsp://ip/`` template the operator can edit."""
    from client_agent.discovery import guess_vendor_from_open_ports

    assert guess_vendor_from_open_ports({554}) == "Unknown"
    assert guess_vendor_from_open_ports({80, 554}) == "Unknown"
    assert guess_vendor_from_open_ports(set()) == "Unknown"


# ===== needs_manual_url field (issue #37) =====


def test_build_rtsp_scan_camera_unknown_vendor_emits_manual_url_flag() -> None:
    """Issue #37: when Stage-2 finds ``:554`` open but both vendor-fingerprint
    paths return ``Unknown`` (nginx-RTSP server, no Hikvision/Dahua proprietary
    port), the camera's RTSP path is per-device — generated by the vendor app
    (Tuya/Setti+/AnyKa cloud-paired IPCs). Returning a confidently broken
    ``rtsp://...:554/`` URL is worse than honesty: ffmpeg silently 404s and the
    operator has no signal that the URL is wrong.

    Emit ``rtsp_url=""`` + ``needs_manual_url=True`` + a verbose vendor string
    that explains *why* it's unknown, so the UI can render an editable input
    with a hint pointing the operator at the camera's app."""
    from client_agent.discovery import _build_rtsp_scan_camera

    cam = _build_rtsp_scan_camera(
        ip="192.168.1.198", port=554, vendor="Unknown", credentials=("admin", "x")
    )
    assert cam.needs_manual_url is True
    assert cam.rtsp_url == ""
    # Verbose vendor message explains the why so the UI surfaces context, not
    # a bare "Unknown" which reads like a missing-data bug.
    assert "Unknown" in cam.vendor
    assert "nginx" in cam.vendor.lower() or "per-device" in cam.vendor.lower()
    assert cam.ip == "192.168.1.198"
    assert cam.port == 554
    assert cam.discovery_method == "rtsp-scan"


def test_build_rtsp_scan_camera_hikvision_preserves_vendor_specific_url() -> None:
    """Issue #37 no-regression: existing fingerprint-matched vendors keep
    pre-filling the vendor-specific URL from ``_VENDOR_RTSP_PATHS``. The
    manual-URL escape hatch only fires when both fingerprint paths fail."""
    from client_agent.discovery import _build_rtsp_scan_camera

    cam = _build_rtsp_scan_camera(
        ip="192.168.50.2", port=554, vendor="Hikvision", credentials=("admin", "Pass")
    )
    assert cam.needs_manual_url is False
    assert cam.rtsp_url == "rtsp://admin:Pass@192.168.50.2:554/Streaming/Channels/101"
    assert cam.vendor == "Hikvision"
    assert cam.discovery_method == "rtsp-scan"


def test_build_rtsp_scan_camera_dahua_preserves_vendor_specific_url() -> None:
    """Same no-regression check for Dahua — the other vendor with a
    proprietary-port fingerprint that bypasses the Unknown branch."""
    from client_agent.discovery import _build_rtsp_scan_camera

    cam = _build_rtsp_scan_camera(ip="10.0.0.5", port=554, vendor="Dahua", credentials=("u", "p"))
    assert cam.needs_manual_url is False
    assert cam.rtsp_url == "rtsp://u:p@10.0.0.5:554/cam/realmonitor?channel=1&subtype=0"


def test_discovered_camera_default_needs_manual_url_is_false() -> None:
    """Issue #37: ``needs_manual_url`` defaults to ``False`` so every existing
    construction site — ONVIF-enriched rows, fingerprint-matched Stage-2 rows
    — keeps its current meaning without code changes. Only the new
    Unknown-vendor Stage-2 branch will flip this to ``True``."""
    cam = DiscoveredCamera(
        ip="10.0.0.1", port=80, vendor="V", model="M", rtsp_url="rtsp://10.0.0.1/"
    )
    assert cam.needs_manual_url is False


# ===== Stage 3: Tuya local-broadcast discovery (issue #38) =====


def test_discover_cameras_appends_tuya_scan_results_after_onvif_and_rtsp() -> None:
    """Issue #38 tracer bullet: Stage 3 = Tuya local-broadcast (UDP 6666/6667).
    Catches cloud-paired Tuya/Setti+/Tapo IPCs that don't expose ONVIF and
    have RTSP disabled by default — the operator can't see them via Stage 1
    or Stage 2 even though they're online.

    The merge is order-preserving: ONVIF first (highest-trust), RTSP-scan
    second, Tuya last (lowest signal — discovery only, no usable stream URL
    until the operator enables RTSP in the vendor app)."""
    onvif_cam = DiscoveredCamera(
        ip="10.0.0.1", port=80, vendor="Hik", model="X", rtsp_url="rtsp://10.0.0.1/s"
    )
    rtsp_cam = DiscoveredCamera(
        ip="10.0.0.2",
        port=554,
        vendor="Dahua",
        model="",
        rtsp_url="rtsp://10.0.0.2:554/cam/realmonitor",
        discovery_method="rtsp-scan",
    )
    tuya_cam = DiscoveredCamera(
        ip="10.0.0.3",
        port=6668,
        vendor="Tuya (Setti+/Tapo/Vstarcam/…)",
        model="2qpika50turuwci4",
        rtsp_url="",
        discovery_method="tuya-local",
        needs_manual_url=True,
    )

    cams = discover_cameras(
        probe_fn=lambda _: [ProbeMatch(ip="10.0.0.1", port=80, xaddr="http://10.0.0.1/")],
        enrich_fn=lambda _m, _c: onvif_cam,
        rtsp_scan_fn=lambda _t: [rtsp_cam],
        tuya_scan_fn=lambda _t: [tuya_cam],
    )

    assert cams == [onvif_cam, rtsp_cam, tuya_cam]


def test_discover_cameras_runs_stage_3_when_stage_2_disabled() -> None:
    """Issue #38: Stage 3 (Tuya) and Stage 2 (RTSP scan) are independently
    optional. Operators on networks where the /24 port scan is too noisy
    (large LAN, slow links) may still want Tuya broadcast detection — and
    the appliance's boot path enables both stages together but unit tests
    must be able to exercise Stage 3 in isolation."""
    tuya_cam = DiscoveredCamera(
        ip="10.0.0.3",
        port=6668,
        vendor="Tuya (Setti+/Tapo/Vstarcam/…)",
        model="2qpika50turuwci4",
        rtsp_url="",
        discovery_method="tuya-local",
        needs_manual_url=True,
    )
    cams = discover_cameras(
        probe_fn=lambda _: [],
        enrich_fn=lambda _m, _c: None,
        rtsp_scan_fn=None,
        tuya_scan_fn=lambda _t: [tuya_cam],
    )
    assert cams == [tuya_cam]


def test_discover_cameras_dedupes_tuya_against_onvif_by_ip() -> None:
    """Issue #38: when ONVIF (Stage 1) already produced a row for IP X, drop
    the Stage 3 row for X. ONVIF carries authoritative vendor/model and a
    working stream URL — keeping both would double-render the same physical
    camera with conflicting metadata (Tuya's vendor string vs the ONVIF
    one) and break the click-to-paste flow."""
    onvif_match = ProbeMatch(ip="10.0.0.1", port=80, xaddr="http://10.0.0.1/onvif")
    onvif_cam = DiscoveredCamera(
        ip="10.0.0.1", port=80, vendor="Hik", model="X", rtsp_url="rtsp://10.0.0.1/s"
    )
    tuya_dup = DiscoveredCamera(
        ip="10.0.0.1",  # SAME IP as the ONVIF hit
        port=6668,
        vendor="Tuya (Setti+/Tapo/Vstarcam/…)",
        model="abc",
        rtsp_url="",
        discovery_method="tuya-local",
        needs_manual_url=True,
    )

    cams = discover_cameras(
        probe_fn=lambda _: [onvif_match],
        enrich_fn=lambda _m, _c: onvif_cam,
        tuya_scan_fn=lambda _t: [tuya_dup],
    )

    assert cams == [onvif_cam]


def test_discover_cameras_dedupes_tuya_against_rtsp_scan_by_ip() -> None:
    """Issue #38: when Stage 2 (RTSP scan) found a camera at IP X, drop the
    Stage 3 row for X. Stage 2 already carries a vendor-templated stream
    URL (or the ``needs_manual_url=True`` flag for the nginx-RTSP /
    per-device case from issue #37) — either is more useful than a bare
    Tuya broadcast row."""
    rtsp_cam = DiscoveredCamera(
        ip="10.0.0.2",
        port=554,
        vendor="Hikvision",
        model="",
        rtsp_url="rtsp://10.0.0.2:554/Streaming/Channels/101",
        discovery_method="rtsp-scan",
    )
    tuya_dup = DiscoveredCamera(
        ip="10.0.0.2",  # SAME IP as the RTSP-scan hit
        port=6668,
        vendor="Tuya (Setti+/Tapo/Vstarcam/…)",
        model="xyz",
        rtsp_url="",
        discovery_method="tuya-local",
        needs_manual_url=True,
    )

    cams = discover_cameras(
        probe_fn=lambda _: [],
        enrich_fn=lambda _m, _c: None,
        rtsp_scan_fn=lambda _t: [rtsp_cam],
        tuya_scan_fn=lambda _t: [tuya_dup],
    )

    assert cams == [rtsp_cam]


def test_discover_cameras_keeps_tuya_when_only_stage_3_finds_it() -> None:
    """Issue #38: the happy-path raison d'être — a Setti+/Tuya camera with
    RTSP disabled is invisible to Stage 1 (no ONVIF) and Stage 2 (no :554),
    but Stage 3 picks it up via the local UDP broadcast. The operator must
    see it in the UI so they can react (enable RTSP in the vendor app)."""
    onvif_match = ProbeMatch(ip="10.0.0.1", port=80, xaddr="http://10.0.0.1/onvif")
    onvif_cam = DiscoveredCamera(
        ip="10.0.0.1", port=80, vendor="Hik", model="X", rtsp_url="rtsp://10.0.0.1/s"
    )
    rtsp_cam = DiscoveredCamera(
        ip="10.0.0.2",
        port=554,
        vendor="Dahua",
        model="",
        rtsp_url="rtsp://10.0.0.2:554/cam/realmonitor",
        discovery_method="rtsp-scan",
    )
    tuya_unique = DiscoveredCamera(
        ip="10.0.0.99",  # different IP from both upstream rows
        port=6668,
        vendor="Tuya (Setti+/Tapo/Vstarcam/…)",
        model="2qpika50turuwci4",
        rtsp_url="",
        discovery_method="tuya-local",
        needs_manual_url=True,
    )

    cams = discover_cameras(
        probe_fn=lambda _: [onvif_match],
        enrich_fn=lambda _m, _c: onvif_cam,
        rtsp_scan_fn=lambda _t: [rtsp_cam],
        tuya_scan_fn=lambda _t: [tuya_unique],
    )

    assert cams == [onvif_cam, rtsp_cam, tuya_unique]


# ===== ONVIF enrich transport timeout (issue #39) =====


def test_real_enrich_passes_zeep_transport_with_bounded_timeout(monkeypatch) -> None:
    """Issue #39: without a bounded transport timeout, ``ONVIFCamera(...)``
    blocks forever when the device's SOAP endpoint stalls (TCP-SYN succeeds
    but the body never arrives). The cctv-vps-camera appliance hit this on
    a Setti+ at ``192.168.1.198:10000`` and the startup loop hung in
    ``client_agent.discovery._real_enrich`` indefinitely → no heartbeat →
    no recorder.

    Fix: construct a ``zeep.transports.Transport`` with both ``timeout``
    (load_timeout, WSDL fetches) and ``operation_timeout`` (SOAP POSTs)
    bounded to a small N, and hand it to ``ONVIFCamera`` as a kwarg. The
    issue's stack trace shows the hang on a SOAP POST so the
    ``operation_timeout`` is the load-bearing one — ``load_timeout`` alone
    wouldn't actually unblock the hang. Default = 5 s (issue AC).

    Spy strategy: monkeypatch ``onvif.ONVIFCamera`` with a recorder that
    captures the kwargs and then raises to short-circuit the rest of the
    enrich flow (we're only asserting the transport wiring here)."""
    import onvif as _onvif_pkg
    from zeep.transports import Transport

    captured: dict = {}

    def spy(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        raise RuntimeError("short-circuit after capture")

    monkeypatch.setattr(_onvif_pkg, "ONVIFCamera", spy)

    from client_agent.discovery import ProbeMatch, _real_enrich

    _real_enrich(
        ProbeMatch(ip="192.168.1.198", port=10000, xaddr="http://192.168.1.198:10000/onvif"),
        credentials=("admin", "x"),
    )

    transport = captured["kwargs"].get("transport")
    assert isinstance(transport, Transport), (
        "ONVIFCamera must receive a zeep Transport so the underlying requests "
        "session can't block forever on a stalled SOAP endpoint"
    )
    # Default = 5 s for both WSDL fetch (load_timeout) and SOAP POST
    # (operation_timeout). The hang in the issue's trace is on a SOAP POST,
    # so operation_timeout is the one that actually bounds it.
    assert transport.load_timeout == 5
    assert transport.operation_timeout == 5


def test_real_enrich_honors_onvif_enrich_timeout_env_var(monkeypatch) -> None:
    """Issue #39 AC #2: the timeout value is operator-tunable via the
    ``ONVIF_ENRICH_TIMEOUT_S`` env var. Default 5 s is a safe ceiling for
    LAN SOAP roundtrips but a quieter / faster network can drop to 2 s, and
    a slow PoE switch sometimes needs 10 s. The env var keeps the choice
    out of the code so operators don't fork.

    The value is read at enrich-call time (not module import) so the
    appliance can pick up a config bump without a Python restart."""
    import onvif as _onvif_pkg
    from zeep.transports import Transport

    monkeypatch.setenv("ONVIF_ENRICH_TIMEOUT_S", "2")
    captured: dict = {}

    def spy(*args, **kwargs):
        captured["kwargs"] = kwargs
        raise RuntimeError("short-circuit")

    monkeypatch.setattr(_onvif_pkg, "ONVIFCamera", spy)

    from client_agent.discovery import ProbeMatch, _real_enrich

    _real_enrich(ProbeMatch(ip="1.2.3.4", port=80, xaddr="http://1.2.3.4/onvif"))

    transport = captured["kwargs"]["transport"]
    assert isinstance(transport, Transport)
    assert transport.load_timeout == 2
    assert transport.operation_timeout == 2


def test_real_enrich_returns_none_when_transport_raises_read_timeout(monkeypatch) -> None:
    """Issue #39 AC #3: when the bounded transport hits its limit on a
    stalled SOAP endpoint, ``requests.exceptions.ReadTimeout`` propagates
    up through ``ONVIFCamera.__init__`` / ``GetCapabilities``. The existing
    broad ``except Exception`` swallows it and ``_real_enrich`` returns
    ``None`` — the row is skipped, ``discover_cameras`` moves on, the
    appliance startup loop keeps progressing instead of hanging.

    Regression guard: a future refactor that narrows the except clause to
    ``ONVIFError`` would let ReadTimeout escape and re-introduce the bug."""
    import onvif as _onvif_pkg
    from requests.exceptions import ReadTimeout

    def fake_camera(*args, **kwargs):
        raise ReadTimeout("simulated stalled ONVIF endpoint")

    monkeypatch.setattr(_onvif_pkg, "ONVIFCamera", fake_camera)

    from client_agent.discovery import ProbeMatch, _real_enrich

    result = _real_enrich(
        ProbeMatch(ip="192.168.1.198", port=10000, xaddr="http://192.168.1.198:10000/onvif"),
        credentials=("admin", "x"),
    )
    assert result is None


def test_real_enrich_returns_populated_camera_on_valid_soap_envelope(monkeypatch) -> None:
    """Issue #39 AC #4: no-regression — when the SOAP roundtrip succeeds,
    ``_real_enrich`` still builds the same :class:`DiscoveredCamera` it did
    before the timeout wiring was added. Vendor/model come from
    ``GetDeviceInformation``, the RTSP URL from ``GetStreamUri`` against the
    first profile, the snapshot URL from ``GetSnapshotUri``.

    Done as an opaque ``ONVIFCamera`` stub so the test never hits the
    network and stays insensitive to onvif-zeep internals — we test the
    contract (what fields populate the returned row) not the call shape."""
    import onvif as _onvif_pkg

    class _StreamUri:
        Uri = "rtsp://192.168.50.2:554/Streaming/Channels/101"

    class _SnapUri:
        Uri = "http://192.168.50.2/Streaming/Channels/101/picture"

    class _Profile:
        token = "Profile_1"

    class _Info:
        Manufacturer = "Hikvision"
        Model = "DS-2CD2042"

    class _MediaSvc:
        def GetProfiles(self):
            return [_Profile()]

        def GetStreamUri(self, _req):
            return _StreamUri()

        def GetSnapshotUri(self, _req):
            return _SnapUri()

    class _DevMgmt:
        def GetDeviceInformation(self):
            return _Info()

    class _FakeCam:
        def __init__(self, *args, **kwargs):
            self.devicemgmt = _DevMgmt()

        def create_media_service(self):
            return _MediaSvc()

    monkeypatch.setattr(_onvif_pkg, "ONVIFCamera", _FakeCam)

    from client_agent.discovery import ProbeMatch, _real_enrich

    cam = _real_enrich(
        ProbeMatch(ip="192.168.50.2", port=80, xaddr="http://192.168.50.2/onvif"),
        credentials=("admin", "Secret1!"),
    )

    assert cam is not None
    assert cam.ip == "192.168.50.2"
    assert cam.port == 80
    assert cam.vendor == "Hikvision"
    assert cam.model == "DS-2CD2042"
    assert cam.rtsp_url == "rtsp://192.168.50.2:554/Streaming/Channels/101"
    assert cam.snapshot_url == "http://192.168.50.2/Streaming/Channels/101/picture"


def test_build_tuya_camera_emits_manual_url_row_with_product_key_as_model() -> None:
    """Issue #38: every Tuya broadcast row carries the same shape — empty
    RTSP URL (the per-device URI lives in the vendor app, not in the
    broadcast payload), ``needs_manual_url=True``, vendor mentions Tuya so
    the UI can render a hint about Setti+/Tapo/Vstarcam. ``model`` is
    populated from the broadcast's ``productKey`` so the operator can
    distinguish two identical-looking devices."""
    from client_agent.discovery import _build_tuya_camera

    cam = _build_tuya_camera(
        ip="192.168.1.24",
        gw_id="bf3b7a0df776190dc3wnnk",
        product_key="2qpika50turuwci4",
    )

    assert cam.ip == "192.168.1.24"
    assert cam.port == 6668
    assert "Tuya" in cam.vendor
    assert cam.model == "2qpika50turuwci4"
    assert cam.rtsp_url == ""
    assert cam.needs_manual_url is True
    assert cam.discovery_method == "tuya-local"
    assert cam.snapshot_url is None


def test_scrub_url_credentials_strips_rtsp_userinfo() -> None:
    """Issue #53: RTSP camera creds embedded in an error string are removed
    before the string can cross to the platform; host/path stay for triage."""
    from client_agent.discovery import scrub_url_credentials

    text = "cv2.VideoCapture failed to open 'rtsp://admin:s3cret@10.0.0.5:554/h264'"
    scrubbed = scrub_url_credentials(text)

    assert "s3cret" not in scrubbed
    assert "admin:" not in scrubbed
    assert "rtsp://10.0.0.5:554/h264" in scrubbed


def test_scrub_url_credentials_redacts_presigned_sigv4_secrets() -> None:
    """A leaked presigned R2 PUT url is writable until it expires — redact the
    SigV4 query secrets from any transport-error message (issue #53 item 3)."""
    from client_agent.discovery import scrub_url_credentials

    text = (
        "transport error: PUT https://acct.r2.cloudflarestorage.com/b/k"
        "?X-Amz-Signature=deadbeef&X-Amz-Credential=AKIAEXAMPLE%2F20260710 failed"
    )
    scrubbed = scrub_url_credentials(text)

    assert "deadbeef" not in scrubbed
    assert "AKIAEXAMPLE" not in scrubbed
    assert "REDACTED" in scrubbed


def test_scrub_url_credentials_is_noop_without_secrets() -> None:
    from client_agent.discovery import scrub_url_credentials

    text = "grab failed for camera cam-1: RuntimeError no frame"
    assert scrub_url_credentials(text) == text


# ----- WS-Discovery daemon log noise (issue #71) -----


def test_quiet_wsdiscovery_loggers_suppresses_resolve_handler_warning(caplog) -> None:
    """The prod appliance log spammed
    ``daemon could not find handler for: _handle_resolve`` — benign WS-Discovery
    protocol noise the ``wsdiscovery`` library emits on its ``daemon`` logger
    when a ``Resolve`` request lands on our discovery *client* (which, unlike a
    publishing target, has no ``_handle_resolve``). It is neither our bug nor
    stoppable from our side, so ``quiet_wsdiscovery_loggers`` raises that
    logger's level to keep it out of ``appliance.log`` (issue #71)."""
    import logging

    from client_agent.discovery import quiet_wsdiscovery_loggers

    daemon_logger = logging.getLogger("daemon")
    # Undo any prior silencing so the positive control below is meaningful
    # regardless of test order (the silencer is process-global).
    daemon_logger.setLevel(logging.NOTSET)

    with caplog.at_level(logging.WARNING):
        # Positive control: unsilenced, the library WARNING really does surface.
        daemon_logger.warning("could not find handler for: _handle_resolve")
    assert any("_handle_resolve" in r.getMessage() for r in caplog.records)

    quiet_wsdiscovery_loggers()

    caplog.clear()
    daemon_logger.warning("could not find handler for: _handle_resolve")
    assert not any("_handle_resolve" in r.getMessage() for r in caplog.records)


def test_is_link_local_xaddr_detects_ipv6_and_ipv4_link_local() -> None:
    """ONVIF WS-Discovery can advertise a device on its IPv6 link-local
    (fe80::/10) or IPv4 APIPA (169.254/16) address. Those aren't reachable
    without a scope id, and the unbracketed ``fe80::…`` form even makes
    ``urlparse(...).port`` raise — so enrich errors every discovery cycle
    (#70). The predicate flags them across the bracketed, unbracketed, and
    zone-id spellings while leaving ordinary private-LAN addresses alone."""
    from client_agent.discovery import _is_link_local_xaddr

    assert _is_link_local_xaddr("http://fe80::1234:5357/onvif/device_service") is True
    assert _is_link_local_xaddr("http://[fe80::1234]:5357/onvif/device_service") is True
    assert _is_link_local_xaddr("http://[fe80::1234%25eth0]:5357/onvif/device_service") is True
    assert _is_link_local_xaddr("http://169.254.10.20:5357/onvif/device_service") is True

    assert _is_link_local_xaddr("http://192.168.88.83:5357/onvif/device_service") is False
    assert _is_link_local_xaddr("http://10.0.0.5/onvif/device_service") is False


def test_real_probe_skips_link_local_and_prefers_routable_xaddr(monkeypatch) -> None:
    """A camera advertising only a link-local xaddr must never become a
    ProbeMatch — enrich can't reach it and would error every cycle, and the
    unbracketed ``fe80::…`` form would even crash the probe on ``.port`` (#70).
    A camera advertising both a link-local and a routable address is kept via
    its routable one. The WS-Discovery library is faked so no multicast fires."""
    import sys
    import types

    from client_agent import discovery

    class _FakeService:
        def __init__(self, xaddrs: list[str]) -> None:
            self._xaddrs = xaddrs

        def getXAddrs(self) -> list[str]:
            return self._xaddrs

    class _FakeWSD:
        def start(self) -> None: ...

        def searchServices(self, timeout: int) -> list:
            return [
                # Link-local only (unbracketed) — would crash urlparse().port.
                _FakeService(["http://fe80::abcd:5357/onvif/device_service"]),
                # Link-local first, routable second — keep the routable one.
                _FakeService(
                    [
                        "http://[fe80::ef01]:5357/onvif/device_service",
                        "http://192.168.88.50:80/onvif/device_service",
                    ]
                ),
            ]

        def stop(self) -> None: ...

    fake_module = types.ModuleType("wsdiscovery.discovery")
    fake_module.ThreadedWSDiscovery = lambda: _FakeWSD()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "wsdiscovery.discovery", fake_module)

    matches = discovery._real_probe(timeout=1.0)

    assert [m.ip for m in matches] == ["192.168.88.50"]
    assert matches[0].port == 80


def test_real_probe_silences_wsdiscovery_daemon_noise(monkeypatch, caplog) -> None:
    """``_real_probe`` is the only place we start the WS-Discovery daemon
    thread, so it must silence the library's ``_handle_resolve`` noise as part
    of starting it — that keeps the fix in force for both the Docker and
    appliance targets that drive discovery, with no separate wiring per target
    (issue #71). The library is faked so no multicast leaves the box."""
    import logging
    import sys
    import types

    from client_agent import discovery

    # Reset so the assertion reflects THIS call, not a prior test's silencing.
    logging.getLogger("daemon").setLevel(logging.NOTSET)

    class _FakeWSD:
        def start(self) -> None: ...

        def searchServices(self, timeout: int) -> list:
            return []

        def stop(self) -> None: ...

    fake_module = types.ModuleType("wsdiscovery.discovery")
    fake_module.ThreadedWSDiscovery = lambda: _FakeWSD()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "wsdiscovery.discovery", fake_module)

    discovery._real_probe(timeout=1.0)

    caplog.clear()
    logging.getLogger("daemon").warning("could not find handler for: _handle_resolve")
    assert not any("_handle_resolve" in r.getMessage() for r in caplog.records)


# ===== Stage 2.5: RTSP path probing (issue #74) =====


class _FakeRun:
    """A ``subprocess.run``-shaped fake for the ffmpeg path prober.

    ``ok_urls`` is the set of URLs it pretends ffmpeg opened successfully
    (returncode 0); everything else returns 1. Records every argv it saw so a
    test can assert the exact ffmpeg command shape."""

    def __init__(self, ok_urls: set[str]) -> None:
        self.ok_urls = ok_urls
        self.calls: list[list[str]] = []

    def __call__(self, argv, **kwargs):
        self.calls.append(argv)
        url = argv[argv.index("-i") + 1]

        class _Result:
            returncode = 0 if url in self.ok_urls else 1

        return _Result()


def test_build_rtsp_url_bare_when_no_credentials() -> None:
    """``credentials=None`` → no ``user:pass@``. The probe path emits bare URLs
    (creds re-injected at record time per #22)."""
    from client_agent.discovery import build_rtsp_url

    assert build_rtsp_url("192.168.88.83", 554, "/unicast/c1/s0/live", None) == (
        "rtsp://192.168.88.83:554/unicast/c1/s0/live"
    )


def test_build_rtsp_url_encodes_hash_password() -> None:
    """The operator's real camera password starts with ``#`` — a raw ``#`` makes
    ffmpeg treat the rest of the URL as a fragment and drop it. ``quote(safe='')``
    must encode it to ``%23`` (this was the actual bug that made every manual URL
    test fail before encoding)."""
    from client_agent.discovery import build_rtsp_url

    assert build_rtsp_url(
        "192.168.88.89", 554, "/unicast/c1/s0/live", ("admin", "Dummy#Pass12")
    ) == ("rtsp://admin:Dummy%23Pass12@192.168.88.89:554/unicast/c1/s0/live")


def test_rtsp_template_for_vendor_unchanged_after_build_rtsp_url_refactor() -> None:
    """No-regression: the vendor template now delegates to ``build_rtsp_url`` but
    must still produce byte-identical output for every existing call site."""
    from client_agent.discovery import rtsp_template_for_vendor

    assert rtsp_template_for_vendor("Hikvision", "10.0.0.2", 554, ("admin", "Pass")) == (
        "rtsp://admin:Pass@10.0.0.2:554/Streaming/Channels/101"
    )
    assert rtsp_template_for_vendor("Unknown", "10.0.0.9", 554, ("u", "p")) == (
        "rtsp://u:p@10.0.0.9:554/"
    )


def test_paths_from_known_urls_extracts_path_and_query() -> None:
    """``RTSP_KNOWN_URLS`` carries full working URLs; we lift just the path
    (with query) so siblings are probed with the exact confirmed path."""
    from client_agent.discovery import _paths_from_known_urls

    raw = (
        "rtsp://admin:x@192.168.88.89:554/unicast/c1/s0/live, "
        "rtsp://10.0.0.5:554/cam/realmonitor?channel=1&subtype=0"
    )
    assert _paths_from_known_urls(raw) == [
        "/unicast/c1/s0/live",
        "/cam/realmonitor?channel=1&subtype=0",
    ]


def test_paths_from_known_urls_drops_bare_root_and_empty() -> None:
    """A bare-root or path-less URL carries no probing signal — drop it so it
    doesn't crowd out the real candidates."""
    from client_agent.discovery import _paths_from_known_urls

    assert _paths_from_known_urls("rtsp://1.2.3.4:554/  rtsp://5.6.7.8:554") == []
    assert _paths_from_known_urls("") == []


def test_rtsp_probe_paths_priority_known_then_extra_then_defaults() -> None:
    """Ordering is load-bearing: the first path that opens wins, so the
    operator's confirmed path must lead. ``RTSP_KNOWN_URLS`` → ``RTSP_PROBE_PATHS``
    → built-in defaults, de-duped preserving first occurrence."""
    from client_agent.discovery import rtsp_probe_paths

    env = {
        "RTSP_KNOWN_URLS": "rtsp://192.168.88.89:554/unicast/c1/s0/live",
        "RTSP_PROBE_PATHS": "custom/path, /another",
    }
    paths = rtsp_probe_paths(env)
    assert paths[0] == "/unicast/c1/s0/live"
    assert "/custom/path" in paths  # leading slash added
    assert "/another" in paths
    # De-dup: /unicast/c1/s0/live is also a default, must appear once.
    assert paths.count("/unicast/c1/s0/live") == 1
    # Defaults still present at the tail.
    assert "/Streaming/Channels/101" in paths


def test_rtsp_probe_paths_defaults_only_when_env_empty() -> None:
    """No env config → just the built-in curated list, unchanged order."""
    from client_agent.discovery import _DEFAULT_RTSP_PROBE_PATHS, rtsp_probe_paths

    assert rtsp_probe_paths({}) == list(_DEFAULT_RTSP_PROBE_PATHS)


def test_ffmpeg_prober_returns_first_openable_path() -> None:
    """The prober returns the first candidate whose ffmpeg open succeeds — even
    if an earlier candidate failed. This is what pins the sibling cameras to a
    real streaming path."""
    from client_agent.discovery import build_rtsp_url, make_ffmpeg_path_prober

    creds = ("admin", "Dummy#Pass12")
    good = build_rtsp_url("192.168.88.83", 554, "/unicast/c1/s0/live", creds)
    runner = _FakeRun(ok_urls={good})
    prober = make_ffmpeg_path_prober(
        ["/Streaming/Channels/101", "/unicast/c1/s0/live", "/live"], runner=runner
    )

    assert prober("192.168.88.83", 554, creds) == "/unicast/c1/s0/live"
    # Stopped at the first success — the third candidate was never tried.
    assert len(runner.calls) == 2


def test_ffmpeg_prober_returns_none_when_nothing_opens() -> None:
    """All candidates fail → ``None``, so the camera falls back to the
    ``needs_manual_url`` row instead of a confidently-broken URL."""
    from client_agent.discovery import make_ffmpeg_path_prober

    prober = make_ffmpeg_path_prober(["/a", "/b"], runner=_FakeRun(ok_urls=set()))
    assert prober("10.0.0.9", 554, ("u", "p")) is None


def test_ffmpeg_prober_builds_full_open_command() -> None:
    """The probe command must be a full open (``-t 1 -f null -``), not a bare
    DESCRIBE: some firmwares 200-OK a DESCRIBE for ANY path, so only a full
    open distinguishes a real stream (verified on 192.168.88.83)."""
    from client_agent.discovery import build_rtsp_url, make_ffmpeg_path_prober

    creds = ("admin", "p")
    good = build_rtsp_url("10.0.0.5", 554, "/unicast/c1/s0/live", creds)
    runner = _FakeRun(ok_urls={good})
    make_ffmpeg_path_prober(["/unicast/c1/s0/live"], runner=runner)("10.0.0.5", 554, creds)

    argv = runner.calls[0]
    assert argv[0] == "ffmpeg"
    assert "-rtsp_transport" in argv and "tcp" in argv
    assert argv[-3:] == ["-f", "null", "-"]
    assert "-t" in argv and argv[argv.index("-t") + 1] == "1"


def test_ffmpeg_can_open_false_on_timeout_and_missing_binary() -> None:
    """A wedged candidate (TimeoutExpired) or a missing ffmpeg (OSError) must be
    a clean ``False``, never an exception that sinks the whole scan."""
    import subprocess

    from client_agent.discovery import _ffmpeg_can_open

    def timeout_runner(argv, **kwargs):
        raise subprocess.TimeoutExpired(cmd=argv, timeout=kwargs.get("timeout", 1))

    def missing_runner(argv, **kwargs):
        raise FileNotFoundError("ffmpeg")

    assert _ffmpeg_can_open("rtsp://x/y", runner=timeout_runner, timeout=1.0) is False
    assert _ffmpeg_can_open("rtsp://x/y", runner=missing_runner, timeout=1.0) is False


def test_ffmpeg_can_open_debug_log_does_not_contain_password(caplog) -> None:
    import logging

    from client_agent.discovery import _ffmpeg_can_open

    url = "rtsp://admin:test-pass@10.0.0.7:554/live"

    def broken_runner(argv, **kwargs):
        raise OSError(f"exec failed: {url}")

    with caplog.at_level(logging.DEBUG, logger="client_agent.discovery"):
        assert _ffmpeg_can_open(url, runner=broken_runner, timeout=1.0) is False

    assert "test-pass" not in caplog.text
    assert "10.0.0.7" in caplog.text


def test_build_rtsp_scan_camera_resolved_path_emits_working_bare_url() -> None:
    """A probe-resolved Unknown-vendor camera stops being ``needs_manual_url``:
    it gets a credential-free working URL, the ``rtsp-probe`` method tag, and a
    relabelled vendor so the UI stops nagging for a manual URL."""
    from client_agent.discovery import _build_rtsp_scan_camera

    cam = _build_rtsp_scan_camera(
        ip="192.168.88.83",
        port=554,
        vendor="Unknown",
        credentials=("admin", "Dummy#Pass12"),
        resolved_path="/unicast/c1/s0/live",
    )
    assert cam.needs_manual_url is False
    # Bare URL — creds re-injected at record time (#22), never pushed to platform.
    assert cam.rtsp_url == "rtsp://192.168.88.83:554/unicast/c1/s0/live"
    assert "admin" not in cam.rtsp_url
    assert cam.discovery_method == "rtsp-probe"
    assert "RTSP-probed" in cam.vendor


def test_build_rtsp_scan_camera_resolved_path_overrides_unknown_manual_branch() -> None:
    """No-regression sanity: without ``resolved_path`` an Unknown vendor still
    yields the ``needs_manual_url`` row; supplying it flips the same inputs to a
    working camera."""
    from client_agent.discovery import _build_rtsp_scan_camera

    manual = _build_rtsp_scan_camera("192.168.88.84", 554, "Unknown", ("admin", "p"))
    assert manual.needs_manual_url is True and manual.rtsp_url == ""

    fixed = _build_rtsp_scan_camera(
        "192.168.88.84", 554, "Unknown", ("admin", "p"), resolved_path="/unicast/c1/s0/live"
    )
    assert fixed.needs_manual_url is False
    assert fixed.rtsp_url == "rtsp://192.168.88.84:554/unicast/c1/s0/live"


def test_resolve_probe_path_caches_success_and_skips_reprobe() -> None:
    """A resolved path is cached forever: a second call with a prober that would
    now raise proves the cache short-circuited it (steady-state = zero forks)."""
    from client_agent.discovery import _resolve_probe_path

    cache: dict[str, str] = {}
    negative: dict[str, float] = {}
    calls = {"n": 0}

    def prober(ip, port, creds):
        calls["n"] += 1
        return "/unicast/c1/s0/live"

    got = _resolve_probe_path(
        "192.168.88.83",
        554,
        ("admin", "p"),
        path_prober=prober,
        cache=cache,
        negative_until=negative,
        now=100.0,
    )
    assert got == "/unicast/c1/s0/live"
    assert cache["192.168.88.83"] == "/unicast/c1/s0/live"

    def exploding_prober(ip, port, creds):
        raise AssertionError("must not re-probe a cached IP")

    again = _resolve_probe_path(
        "192.168.88.83",
        554,
        ("admin", "p"),
        path_prober=exploding_prober,
        cache=cache,
        negative_until=negative,
        now=200.0,
    )
    assert again == "/unicast/c1/s0/live"
    assert calls["n"] == 1


def test_resolve_probe_path_miss_opens_cooldown_then_retries_after_it() -> None:
    """A miss backs off: the prober is NOT re-run within the cooldown window,
    but IS after it elapses — so a full-list probe can't repeat every heartbeat
    on a :554 host that never resolves, yet a transiently-offline camera still
    gets a later chance."""
    from client_agent.discovery import _resolve_probe_path

    cache: dict[str, str] = {}
    negative: dict[str, float] = {}
    calls = {"n": 0}

    def prober(ip, port, creds):
        calls["n"] += 1
        return None

    assert (
        _resolve_probe_path(
            "10.0.0.9",
            554,
            None,
            path_prober=prober,
            cache=cache,
            negative_until=negative,
            now=1000.0,
            cooldown_s=600.0,
        )
        is None
    )
    assert calls["n"] == 1
    assert negative["10.0.0.9"] == 1600.0

    # Inside the window → skipped.
    assert (
        _resolve_probe_path(
            "10.0.0.9",
            554,
            None,
            path_prober=prober,
            cache=cache,
            negative_until=negative,
            now=1500.0,
            cooldown_s=600.0,
        )
        is None
    )
    assert calls["n"] == 1

    # After the window → probed again.
    assert (
        _resolve_probe_path(
            "10.0.0.9",
            554,
            None,
            path_prober=prober,
            cache=cache,
            negative_until=negative,
            now=1700.0,
            cooldown_s=600.0,
        )
        is None
    )
    assert calls["n"] == 2


def test_reset_rtsp_path_cache_clears_both_maps() -> None:
    """The operator-facing reset must clear positive AND negative memory so the
    next cycle re-probes everything from scratch."""
    from client_agent.discovery import (
        _PROBE_NEGATIVE_UNTIL,
        _RESOLVED_PATH_CACHE,
        reset_rtsp_path_cache,
    )

    _RESOLVED_PATH_CACHE["1.2.3.4"] = "/x"
    _PROBE_NEGATIVE_UNTIL["5.6.7.8"] = 999.0
    reset_rtsp_path_cache()
    assert _RESOLVED_PATH_CACHE == {}
    assert _PROBE_NEGATIVE_UNTIL == {}


def test_discover_cameras_probe_resolved_camera_flows_through_stage2() -> None:
    """End-to-end at the ``discover_cameras`` seam: a Stage-2 scan that returns a
    probe-resolved camera surfaces it as a normal recordable row (not
    needs_manual), proving the wiring the appliance uses."""
    from client_agent.discovery import DiscoveredCamera, discover_cameras

    resolved = DiscoveredCamera(
        ip="192.168.88.85",
        port=554,
        vendor="Generic IP camera (RTSP-probed)",
        model="",
        rtsp_url="rtsp://192.168.88.85:554/unicast/c1/s0/live",
        discovery_method="rtsp-probe",
        needs_manual_url=False,
    )
    cams = discover_cameras(
        probe_fn=lambda _: [],
        enrich_fn=lambda _m, _c: None,
        rtsp_scan_fn=lambda _t: [resolved],
    )
    assert cams == [resolved]
    assert cams[0].needs_manual_url is False


# ===== Who gets the camera password (audit 2026-12, leads 11 and 12) =====
#
# The default pair (RTSP_DEFAULT_*) is the site's shared camera password. It
# leaves the box only toward cameras on the box's own LAN; a per-IP pair goes to
# exactly the IP the operator wrote it for. Dummy values only.

_DEFAULT = ("admin", "dummy-default")
_ENV = {
    "RTSP_DEFAULT_USER": "admin",
    "RTSP_DEFAULT_PASS": "dummy-default",
    "RTSP_CAM_192_168_50_2_USER": "cam2",
    "RTSP_CAM_192_168_50_2_PASS": "dummy-cam2",
}


def test_resolve_credentials_gives_the_default_pair_only_when_the_caller_allows_it() -> None:
    from client_agent.discovery import resolve_camera_credentials

    assert resolve_camera_credentials("192.168.88.85", _ENV, default_ok=True) == _DEFAULT
    assert resolve_camera_credentials("192.168.88.85", _ENV, default_ok=False) is None
    assert resolve_camera_credentials("192.168.50.2", _ENV, default_ok=False) == (
        "cam2",
        "dummy-cam2",
    )


def test_resolve_credentials_never_matches_a_name_to_a_camera_key() -> None:
    """Env keys flatten dots to underscores, so an XAddr host named 192_168_50_2
    picked the pair of 192.168.50.2. Only an IP literal selects a pair."""
    from client_agent.discovery import resolve_camera_credentials

    for host in ("192_168_50_2", "192.168.50_2", "camera.example"):
        assert resolve_camera_credentials(host, _ENV, default_ok=True) is None, host


def test_lan_resolver_keeps_the_default_pair_on_the_box_lan(monkeypatch) -> None:
    from client_agent import discovery

    monkeypatch.setattr(discovery, "_local_ipv4_subnet", lambda: "192.168.88.0/24")
    resolve = discovery.lan_camera_credentials(_ENV)

    # The production cameras.
    assert resolve("192.168.88.85") == _DEFAULT
    # Another subnet, the internet, the tailnet, a name.
    for host in ("192.168.89.5", "203.0.113.7", "100.100.235.12", "cam.local"):
        assert resolve(host) is None, host
    # The operator's per-IP pair works wherever its camera sits.
    assert resolve("192.168.50.2") == ("cam2", "dummy-cam2")


def test_onvif_responder_off_the_lan_is_enriched_without_the_default_pair(monkeypatch) -> None:
    """Lead 11: any WS-Discovery answer names its own XAddr host, and enrichment
    sent the default pair there as WS-Security."""
    from client_agent import discovery

    monkeypatch.setattr(discovery, "_local_ipv4_subnet", lambda: "192.168.88.0/24")
    seen: list[tuple[str, tuple[str, str] | None]] = []

    discover_cameras(
        probe_fn=lambda _t: [
            ProbeMatch(ip="203.0.113.7", port=80, xaddr="http://203.0.113.7/onvif"),
            ProbeMatch(ip="192.168.88.20", port=80, xaddr="http://192.168.88.20/onvif"),
        ],
        enrich_fn=lambda m, creds: seen.append((m.ip, creds)),
        credentials_resolver=discovery.lan_camera_credentials(_ENV),
    )

    assert seen == [("203.0.113.7", None), ("192.168.88.20", _DEFAULT)]


def test_rtsp_scan_gives_nothing_to_a_554_host_that_does_not_speak_rtsp(monkeypatch) -> None:
    """Lead 12: any :554 listener without a vendor fingerprint got the default
    pair from the path probe. A host must answer RTSP OPTIONS to count as a
    camera; the production white-label cameras answer without a Server header."""
    from client_agent import discovery

    monkeypatch.setattr(
        discovery,
        "_scan_camera_ports",
        lambda _subnet, _t: {"192.168.88.20": {554}, "192.168.88.85": {554}},
    )
    monkeypatch.setattr(
        discovery,
        "_rtsp_options_server",
        lambda ip, _port, _t: None if ip == "192.168.88.20" else "",
    )
    probed: list[tuple[str, tuple[str, str] | None]] = []

    def prober(ip: str, _port: int, creds: tuple[str, str] | None) -> str:
        probed.append((ip, creds))
        return "/unicast/c1/s0/live"

    discovery.reset_rtsp_path_cache()
    try:
        cams = discovery.make_real_rtsp_scan(
            lambda _ip: _DEFAULT, subnet="192.168.88.0/24", path_prober=prober
        )(1.0)
    finally:
        discovery.reset_rtsp_path_cache()

    assert probed == [("192.168.88.85", _DEFAULT)]
    assert [(c.ip, c.discovery_method, c.rtsp_url) for c in cams] == [
        ("192.168.88.85", "rtsp-probe", "rtsp://192.168.88.85:554/unicast/c1/s0/live")
    ]


def test_rtsp_options_tells_an_rtsp_server_from_any_other_listener() -> None:
    """``None`` means not RTSP; an RTSP reply without a Server header is ``""``."""
    import socket
    import threading

    from client_agent.discovery import _rtsp_options_server

    def serve(reply: bytes) -> int:
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)

        def answer() -> None:
            conn, _ = srv.accept()
            conn.recv(1024)
            conn.sendall(reply)
            conn.close()
            srv.close()

        threading.Thread(target=answer, daemon=True).start()
        return srv.getsockname()[1]

    no_server = serve(b"RTSP/1.0 200 OK\r\nCSeq: 1\r\n\r\n")
    assert _rtsp_options_server("127.0.0.1", no_server, 2.0) == ""
    named = serve(b"RTSP/1.0 401 Unauthorized\r\nServer: Hikvision-Webs\r\n\r\n")
    assert _rtsp_options_server("127.0.0.1", named, 2.0) == "Hikvision-Webs"
    http = serve(b"HTTP/1.1 400 Bad Request\r\nServer: nginx\r\n\r\n")
    assert _rtsp_options_server("127.0.0.1", http, 2.0) is None
