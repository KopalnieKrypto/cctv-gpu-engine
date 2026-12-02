"""Tests for the dispatcher factory that wires REST → task_runner.

``main()`` itself (Flask serve + model warmup + SIGTERM handler install)
is integration territory; here we cover the small glue function that
binds workdir/http/concat/pipeline into a single ``dispatch(payload)``
closure for ``create_app``.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from gpu_service.rest_api import Readiness, TaskRegistry, create_app
from gpu_service.rest_server import _warm_up_pipeline, make_dispatcher
from pipeline.zones import ZoneConfig

TOKEN = "t" * 64


class TestWarmPipeline:
    def test_forwards_server_loaded_zones_to_json_pipeline(self, mocker) -> None:
        run_full_video_to_json = mocker.patch(
            "pipeline.analyze.run_full_video_to_json", return_value=b'{"zones":[]}'
        )
        load_pose_model = mocker.patch("pipeline.pose_detector.load_pose_model")
        zones = ZoneConfig.from_dict(
            {
                "zones": [
                    {
                        "id": "bending-1",
                        "name": "Giętarka 1",
                        "polygon": [[0, 0], [100, 0], [100, 100], [0, 100]],
                    }
                ]
            }
        )

        pipeline = _warm_up_pipeline(
            "model.onnx",
            "mlp",
            "activity.onnx",
            "activity.json",
        )
        result = pipeline([Path("chunk.mp4")], lambda _pct: None, zones=zones)

        assert result == b'{"zones":[]}'
        load_pose_model.assert_called_once_with("model.onnx")
        assert run_full_video_to_json.call_args.kwargs["zones"] is zones
        assert run_full_video_to_json.call_args.kwargs["classifier"] == "mlp"
        assert run_full_video_to_json.call_args.kwargs["activity_model_path"] == "activity.onnx"
        assert (
            run_full_video_to_json.call_args.kwargs["activity_model_metadata_path"]
            == "activity.json"
        )


class TestMakeDispatcher:
    def test_returns_callable_that_runs_task_through_runner(self, tmp_path) -> None:
        registry = TaskRegistry()
        http = MagicMock()
        http.download.side_effect = lambda url, dest, **_: dest.write_bytes(b"x")
        concat = MagicMock()
        pipeline = MagicMock(return_value=b"<html></html>")
        # Inline executor — run on the calling thread so the assertion below
        # sees a completed state without sleeps.
        executor = MagicMock()
        executor.submit.side_effect = lambda fn, *a, **kw: fn(*a, **kw)

        dispatch = make_dispatcher(
            registry=registry,
            workdir_root=tmp_path,
            http=http,
            concat=concat,
            pipeline=pipeline,
            executor=executor,
        )

        payload = {
            "task_id": "task-xyz",
            "input_presigned_urls": ["https://r2.example.com/chunk_001.mp4"],
            "result_presigned_url": "https://r2.example.com/put/r.html",
            "params": {},
        }
        dispatch(payload)

        # Submitted to the executor (production = ThreadPoolExecutor).
        executor.submit.assert_called_once()
        # The whole pipeline ran end-to-end through run_task.
        assert registry.get("task-xyz") == {"state": "completed"}
        # Per-task workdir was created under workdir_root, named by task_id.
        assert (tmp_path / "task-xyz").exists()

    def test_per_task_workdir_isolates_two_tasks(self, tmp_path) -> None:
        registry = TaskRegistry()
        http = MagicMock()
        http.download.side_effect = lambda url, dest, **_: dest.write_bytes(b"x")

        executor = MagicMock()
        executor.submit.side_effect = lambda fn, *a, **kw: fn(*a, **kw)

        dispatch = make_dispatcher(
            registry=registry,
            workdir_root=tmp_path,
            http=http,
            concat=MagicMock(),
            pipeline=MagicMock(return_value=b"<html></html>"),
            executor=executor,
        )

        dispatch(
            {
                "task_id": "a",
                "input_presigned_urls": ["u1"],
                "result_presigned_url": "u_result",
                "params": {},
            }
        )
        dispatch(
            {
                "task_id": "b",
                "input_presigned_urls": ["u2"],
                "result_presigned_url": "u_result",
                "params": {},
            }
        )

        assert (tmp_path / "a").exists()
        assert (tmp_path / "b").exists()
        assert registry.get("a") == {"state": "completed"}
        assert registry.get("b") == {"state": "completed"}


class TestRestZonesIntegration:
    def test_post_analyze_uses_server_config_and_ignores_client_path(
        self, tmp_path, monkeypatch
    ) -> None:
        server_config = tmp_path / "server-zones.json"
        server_config.write_text(
            """{
              "zones": [{
                "id": "bending-1",
                "name": "Giętarka 1",
                "polygon": [[0,0], [100,0], [100,100], [0,100]]
              }]
            }"""
        )
        monkeypatch.setenv("ZONES_CONFIG_PATH", str(server_config))
        observed_zone_ids: list[list[str]] = []

        def pipeline(chunks, progress, *, zones=None):
            observed_zone_ids.append([zone.id for zone in zones.zones])
            return b'{"zones":[]}'

        registry = TaskRegistry()
        readiness = Readiness()
        readiness.mark_ready()
        http = MagicMock()
        http.download.side_effect = lambda url, dest, **_: dest.write_bytes(b"FAKE_MP4")
        executor = MagicMock()
        executor.submit.side_effect = lambda fn, *args, **kwargs: fn(*args, **kwargs)
        dispatch = make_dispatcher(
            registry=registry,
            workdir_root=tmp_path / "work",
            http=http,
            concat=MagicMock(),
            pipeline=pipeline,
            executor=executor,
        )
        app = create_app(readiness=readiness, registry=registry, dispatch=dispatch, token=TOKEN)
        task_id = "11111111-2222-3333-4444-555555555555"

        response = app.test_client().post(
            "/analyze",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json={
                "task_id": task_id,
                "input_presigned_urls": ["https://r2.example.com/chunk.mp4"],
                "result_presigned_url": (
                    f"https://r2.example.com/tenants/acme/results/{task_id}/result.json?sig=x"
                ),
                "params": {"zones_config_path": "/client/chosen.json"},
            },
        )

        assert response.status_code == 202
        assert registry.get(task_id) == {"state": "completed"}
        assert observed_zone_ids == [["bending-1"]]

    @pytest.mark.parametrize(
        ("task_id", "url_segment"),
        [("../escaped", "..%2Fescaped"), ("{abs}", "{abs}")],
    )
    def test_escaping_task_id_is_rejected_before_any_directory_is_made(
        self, tmp_path, task_id, url_segment
    ) -> None:
        # Audit lead 16: workdir_root / task_id used to mkdir outside WORKDIR.
        task_id = task_id.replace("{abs}", str(tmp_path / "abs-escape"))
        url_segment = url_segment.replace("{abs}", str(tmp_path / "abs-escape")).replace("/", "%2F")
        registry = TaskRegistry()
        readiness = Readiness()
        readiness.mark_ready()
        executor = MagicMock()
        dispatch = make_dispatcher(
            registry=registry,
            workdir_root=tmp_path / "root",
            http=MagicMock(),
            concat=MagicMock(),
            pipeline=MagicMock(),
            executor=executor,
        )
        app = create_app(readiness=readiness, registry=registry, dispatch=dispatch, token=TOKEN)

        response = app.test_client().post(
            "/analyze",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json={
                "task_id": task_id,
                "input_presigned_urls": ["https://example.invalid/a.mp4"],
                "result_presigned_url": (
                    f"https://example.invalid/b/tenants/t1/results/{url_segment}/result.json"
                ),
            },
        )

        assert response.status_code == 400
        assert not (tmp_path / "escaped").exists()
        assert not (tmp_path / "abs-escape").exists()
        assert not (tmp_path / "root").exists()
        executor.submit.assert_not_called()


class TestMainServing:
    """``main`` must serve the gpu-agent REST contract through waitress, not
    Flask's Werkzeug dev server (issue #63).

    Werkzeug's ``app.run`` is single-process, has weaker slow-client / timeout
    handling, and prints a "do not use in production" banner — yet it was the
    server on the one port a production gpu-agent depends on. waitress is
    already a dependency (``client_agent.appliance`` serves through it), so the
    fix is wiring, not a new import.
    """

    def _stub_heavy_deps(self, mocker, tmp_path, monkeypatch):
        monkeypatch.setenv("WORKDIR", str(tmp_path))
        monkeypatch.setenv("CLASSIFIER", "vlm")
        monkeypatch.setenv("VRAM_BUDGET_MB", "4096")
        monkeypatch.setenv("REST_TOKEN", TOKEN)
        mocker.patch("gpu_service.rest_server.preflight_or_exit")
        mocker.patch("gpu_service.rest_server._warm_up_pipeline")
        mocker.patch("gpu_service.rest_server.signal.signal")
        fake_app = MagicMock()
        mocker.patch("gpu_service.rest_server.create_app", return_value=fake_app)
        mocker.patch("gpu_service.rest_server.PresignedHttpClient")
        mocker.patch("gpu_service.rest_server.ThreadPoolExecutor")
        fake_serve = mocker.patch("gpu_service.rest_server.serve")
        return fake_app, fake_serve

    def test_main_hands_rest_token_to_the_app_and_drops_it_from_env(
        self, mocker, tmp_path, monkeypatch
    ):
        import os

        from gpu_service import rest_server

        self._stub_heavy_deps(mocker, tmp_path, monkeypatch)

        rest_server.main()

        assert rest_server.create_app.call_args.kwargs["token"] == TOKEN
        # ffmpeg and other children must not inherit it.
        assert "REST_TOKEN" not in os.environ

    @pytest.mark.parametrize("token", [None, "", "x" * 31])
    def test_main_refuses_to_start_without_a_long_enough_token(
        self, mocker, tmp_path, monkeypatch, token
    ):
        from gpu_service import rest_server

        _fake_app, fake_serve = self._stub_heavy_deps(mocker, tmp_path, monkeypatch)
        if token is None:
            monkeypatch.delenv("REST_TOKEN")
        else:
            monkeypatch.setenv("REST_TOKEN", token)

        assert rest_server.main() != 0
        rest_server._warm_up_pipeline.assert_not_called()
        fake_serve.assert_not_called()

    def test_main_serves_via_waitress(self, mocker, tmp_path, monkeypatch):
        from gpu_service.rest_server import main

        fake_app, fake_serve = self._stub_heavy_deps(mocker, tmp_path, monkeypatch)
        monkeypatch.setenv("REST_PORT", "5003")

        main()

        # Served through waitress with the built app on the contract port.
        fake_serve.assert_called_once()
        args, kwargs = fake_serve.call_args
        served_app = kwargs.get("app", args[0] if args else None)
        assert served_app is fake_app
        assert kwargs.get("host") == "0.0.0.0"
        assert kwargs.get("port") == 5003
        # And the Werkzeug dev server is never touched.
        fake_app.run.assert_not_called()

    def test_sigterm_still_flips_running_tasks(self, mocker, tmp_path, monkeypatch):
        """The SIGTERM contract must survive the switch to waitress: the
        handler main() installs still flips in-flight tasks to failed and
        exits 0 (the signal arrives on the main thread, so sys.exit unwinds
        waitress.serve exactly as it unwound app.run)."""
        import signal as _signal

        from gpu_service.rest_api import TaskRegistry
        from gpu_service.rest_server import main

        self._stub_heavy_deps(mocker, tmp_path, monkeypatch)

        # Capture the handlers main() installs instead of clobbering pytest's.
        handlers: dict[int, object] = {}
        mocker.patch(
            "gpu_service.rest_server.signal.signal",
            side_effect=lambda sig, h: handlers.__setitem__(sig, h),
        )
        # Real registry so we can assert the state transition, captured here.
        real_registry = TaskRegistry()
        mocker.patch("gpu_service.rest_server.TaskRegistry", return_value=real_registry)

        main()

        # An in-flight task exists when docker-stop delivers SIGTERM.
        real_registry.set_running("job-1", progress=0.5)
        sigterm_handler = handlers[_signal.SIGTERM]

        with pytest.raises(SystemExit) as exc_info:
            sigterm_handler(_signal.SIGTERM, None)

        assert exc_info.value.code == 0
        assert real_registry.get("job-1") == {"state": "failed", "error": "terminated"}


class TestMainPreflight:
    """``gpu_service.rest_server.main`` VRAM preflight (issue #43).

    ``main`` is otherwise integration territory (Flask + warmup + SIGTERM), so
    we stub everything heavy and only assert the ordering invariant:
    ``preflight_or_exit`` must be called *before* ``_warm_up_pipeline``, and
    a failing preflight must prevent any model load.
    """

    def _stub_heavy_deps(self, mocker, tmp_path, monkeypatch):
        monkeypatch.setenv("WORKDIR", str(tmp_path))
        monkeypatch.setenv("CLASSIFIER", "vlm")
        monkeypatch.setenv("REST_TOKEN", TOKEN)
        # Stub everything that would otherwise touch GPU / network / signals /
        # bind a port. waitress.serve is stubbed so main() returns instead of
        # blocking in the WSGI loop (issue #63).
        warmup = mocker.patch("gpu_service.rest_server._warm_up_pipeline")
        mocker.patch("gpu_service.rest_server.signal.signal")
        fake_app = MagicMock()
        mocker.patch("gpu_service.rest_server.create_app", return_value=fake_app)
        mocker.patch("gpu_service.rest_server.PresignedHttpClient")
        mocker.patch("gpu_service.rest_server.ThreadPoolExecutor")
        fake_serve = mocker.patch("gpu_service.rest_server.serve")
        return warmup, fake_app, fake_serve

    def test_main_runs_preflight_before_warm_up_pipeline(self, mocker, tmp_path, monkeypatch):
        from gpu_service.rest_server import main

        warmup, fake_app, fake_serve = self._stub_heavy_deps(mocker, tmp_path, monkeypatch)
        monkeypatch.setenv("VRAM_BUDGET_MB", "4096")

        call_order: list[str] = []
        mocker.patch(
            "gpu_service.rest_server.preflight_or_exit",
            side_effect=lambda **kw: call_order.append("preflight"),
        )
        warmup.side_effect = lambda *a, **kw: call_order.append("warmup") or MagicMock()

        main()

        # Preflight first, then warmup. Anything else is a regression.
        assert call_order == ["preflight", "warmup"]
        fake_serve.assert_called_once()
        fake_app.run.assert_not_called()

    def test_main_passes_classifier_and_env_override_to_preflight(
        self, mocker, tmp_path, monkeypatch
    ):
        from gpu_service.rest_server import main

        self._stub_heavy_deps(mocker, tmp_path, monkeypatch)
        monkeypatch.setenv("VRAM_BUDGET_MB", "4096")
        preflight = mocker.patch("gpu_service.rest_server.preflight_or_exit")

        main()

        preflight.assert_called_once()
        kwargs = preflight.call_args.kwargs
        assert kwargs["classifier"] == "vlm"
        assert kwargs["env_override"] == "4096"

    def test_main_forwards_activity_model_env_to_warmup(self, mocker, tmp_path, monkeypatch):
        from gpu_service.rest_server import main

        warmup, _fake_app, _fake_serve = self._stub_heavy_deps(mocker, tmp_path, monkeypatch)
        monkeypatch.setenv("CLASSIFIER", "mlp")
        monkeypatch.setenv("ACTIVITY_MODEL_PATH", "/models/activity.onnx")
        monkeypatch.setenv("ACTIVITY_MODEL_METADATA_PATH", "/models/activity.json")
        monkeypatch.setenv("VRAM_BUDGET_MB", "4096")
        mocker.patch("gpu_service.rest_server.preflight_or_exit")

        main()

        warmup.assert_called_once_with(
            "/app/models/yolo11s-pose.onnx",
            "mlp",
            "/models/activity.onnx",
            "/models/activity.json",
            "full_frame",  # resolved pose.mode (#111); absent config → full_frame
        )

    def test_main_aborts_before_warm_up_when_preflight_fails(self, mocker, tmp_path, monkeypatch):
        # Source incident reproduction: insufficient VRAM → exit(2) before
        # the VLM weights are even touched.
        import sys as _sys

        from gpu_service.rest_server import main

        warmup, fake_app, fake_serve = self._stub_heavy_deps(mocker, tmp_path, monkeypatch)

        def fake_preflight(**kwargs):
            print("VRAM_PREFLIGHT_FAIL test-injected", file=_sys.stderr, flush=True)
            _sys.exit(2)

        mocker.patch("gpu_service.rest_server.preflight_or_exit", side_effect=fake_preflight)

        with pytest.raises(SystemExit) as exc_info:
            main()

        assert exc_info.value.code == 2
        warmup.assert_not_called()
        fake_serve.assert_not_called()
        fake_app.run.assert_not_called()


class TestResolvePoseModelPath:
    """Per-camera detector selection from the mounted zones.json (#109).

    The engine picks its pose model at container startup from the task's
    ``zones.json`` ``pose.input_size``, resolved next to the configured
    ``MODEL_PATH`` so a MODEL_PATH override still finds its baked siblings.
    Any absent / malformed / unknown selector must fall back to the default —
    model selection never fails startup on a config issue the task runner will
    surface per task anyway.
    """

    DEFAULT = "/app/models/yolo11s-pose.onnx"

    def _write(self, tmp_path, payload: object) -> Path:
        import json

        cfg = tmp_path / "zones.json"
        cfg.write_text(json.dumps(payload), encoding="utf-8")
        return cfg

    def test_missing_config_returns_env_default(self, tmp_path):
        from gpu_service.rest_server import resolve_pose_model_path

        assert resolve_pose_model_path(self.DEFAULT, tmp_path / "nope.json") == self.DEFAULT

    def test_1280x736_selects_the_non_square_export_beside_the_default(self, tmp_path):
        from gpu_service.rest_server import resolve_pose_model_path

        cfg = self._write(tmp_path, {"zones": [], "pose": {"input_size": "1280x736"}})
        assert (
            resolve_pose_model_path(self.DEFAULT, cfg) == "/app/models/yolo11s-pose-1280x736.onnx"
        )

    def test_640x640_resolves_to_the_default_weights(self, tmp_path):
        from gpu_service.rest_server import resolve_pose_model_path

        cfg = self._write(tmp_path, {"zones": [], "pose": {"input_size": "640x640"}})
        assert resolve_pose_model_path(self.DEFAULT, cfg) == self.DEFAULT

    def test_config_without_pose_returns_env_default(self, tmp_path):
        from gpu_service.rest_server import resolve_pose_model_path

        cfg = self._write(tmp_path, {"zones": [], "shift": {"windows": [["07:00", "15:00"]]}})
        assert resolve_pose_model_path(self.DEFAULT, cfg) == self.DEFAULT

    def test_malformed_config_falls_back_to_default(self, tmp_path):
        from gpu_service.rest_server import resolve_pose_model_path

        cfg = tmp_path / "zones.json"
        cfg.write_text("{not valid json", encoding="utf-8")
        assert resolve_pose_model_path(self.DEFAULT, cfg) == self.DEFAULT

    def test_unknown_input_size_falls_back_to_default(self, tmp_path):
        from gpu_service.rest_server import resolve_pose_model_path

        cfg = self._write(tmp_path, {"pose": {"input_size": "1920x1088"}})
        assert resolve_pose_model_path(self.DEFAULT, cfg) == self.DEFAULT

    def test_override_dir_is_respected(self, tmp_path):
        from gpu_service.rest_server import resolve_pose_model_path

        cfg = self._write(tmp_path, {"pose": {"input_size": "1280x736"}})
        override = "/custom/models/yolo11s-pose.onnx"
        assert resolve_pose_model_path(override, cfg) == "/custom/models/yolo11s-pose-1280x736.onnx"


class TestResolvePoseMode:
    """Per-camera detector mode from the mounted zones.json (#111).

    Mirrors #109's model resolution: the engine reads ``pose.mode`` at container
    startup from the task's ``zones.json`` and selects full-frame vs hybrid
    tiling. Any absent / malformed / unknown selector falls back to the
    back-compatible ``full_frame`` — mode selection never fails startup on a
    config issue the task runner will surface per task anyway.
    """

    def _write(self, tmp_path, payload: object):
        import json

        cfg = tmp_path / "zones.json"
        cfg.write_text(json.dumps(payload), encoding="utf-8")
        return cfg

    def test_missing_config_returns_full_frame(self, tmp_path):
        from gpu_service.rest_server import resolve_pose_mode

        assert resolve_pose_mode(tmp_path / "nope.json") == "full_frame"

    def test_hybrid_is_selected(self, tmp_path):
        from gpu_service.rest_server import resolve_pose_mode

        cfg = self._write(tmp_path, {"zones": [], "pose": {"mode": "hybrid"}})
        assert resolve_pose_mode(cfg) == "hybrid"

    def test_explicit_full_frame_is_respected(self, tmp_path):
        from gpu_service.rest_server import resolve_pose_mode

        cfg = self._write(tmp_path, {"zones": [], "pose": {"mode": "full_frame"}})
        assert resolve_pose_mode(cfg) == "full_frame"

    def test_config_without_pose_returns_full_frame(self, tmp_path):
        from gpu_service.rest_server import resolve_pose_mode

        cfg = self._write(tmp_path, {"zones": [], "pose": {"input_size": "1280x736"}})
        assert resolve_pose_mode(cfg) == "full_frame"

    def test_malformed_config_falls_back_to_full_frame(self, tmp_path):
        from gpu_service.rest_server import resolve_pose_mode

        cfg = tmp_path / "zones.json"
        cfg.write_text("{not valid json", encoding="utf-8")
        assert resolve_pose_mode(cfg) == "full_frame"

    def test_unknown_mode_falls_back_to_full_frame(self, tmp_path):
        from gpu_service.rest_server import resolve_pose_mode

        cfg = self._write(tmp_path, {"pose": {"mode": "quadtree"}})
        assert resolve_pose_mode(cfg) == "full_frame"


class TestResolveClassifier:
    """Per-camera classifier from the mounted zones.json (#123).

    The third selector resolved at the one-container-per-task boundary, after
    #109's model and #111's mode. A camera opts into the station chronometraż
    with a top-level ``classifier: "station"``; everything else keeps the env
    default, so no existing camera changes behaviour by this landing.

    Tolerant like its siblings: an absent, malformed or unknown selector falls
    back rather than failing startup, because the task runner re-parses and
    validates the whole document per task and a shift or zones problem there must
    not decide the classifier here.
    """

    DEFAULT = "vlm"

    def _write(self, tmp_path, payload: object):
        import json

        cfg = tmp_path / "zones.json"
        cfg.write_text(json.dumps(payload), encoding="utf-8")
        return cfg

    def test_station_is_selected_from_the_config(self, tmp_path):
        from gpu_service.rest_server import resolve_classifier

        cfg = self._write(tmp_path, {"classifier": "station", "zones": []})
        assert resolve_classifier(self.DEFAULT, cfg) == "station"

    def test_missing_config_returns_env_default(self, tmp_path):
        from gpu_service.rest_server import resolve_classifier

        assert resolve_classifier(self.DEFAULT, tmp_path / "nope.json") == self.DEFAULT

    def test_config_without_a_classifier_returns_env_default(self, tmp_path):
        from gpu_service.rest_server import resolve_classifier

        cfg = self._write(tmp_path, {"zones": [], "pose": {"mode": "hybrid"}})
        assert resolve_classifier(self.DEFAULT, cfg) == self.DEFAULT

    def test_malformed_config_falls_back_to_default(self, tmp_path):
        from gpu_service.rest_server import resolve_classifier

        cfg = tmp_path / "zones.json"
        cfg.write_text("{not valid json", encoding="utf-8")
        assert resolve_classifier(self.DEFAULT, cfg) == self.DEFAULT

    def test_an_unknown_classifier_falls_back_rather_than_starting_one(self, tmp_path):
        # An allowlist even though the platform validates: a hand-written config
        # must not be able to name a mode the engine does not implement.
        from gpu_service.rest_server import resolve_classifier

        cfg = self._write(tmp_path, {"classifier": "telepathy"})
        assert resolve_classifier(self.DEFAULT, cfg) == self.DEFAULT

    def test_every_classifier_the_cli_offers_is_selectable(self, tmp_path):
        """The two allowlists have to agree, or a camera can ask for a mode the
        engine refuses at the argparse boundary instead of at config load."""
        from gpu_service.rest_server import CLASSIFIERS
        from pipeline.analyze import _build_parser

        cli_choices = next(
            action.choices for action in _build_parser()._actions if action.dest == "classifier"
        )
        assert set(CLASSIFIERS) == set(cli_choices)


class TestStationModeWarmsNoPoseModel:
    """#123 AC 2 holds inside the container too, not only in the CLI.

    `build_pipeline_fn` warms the detector on startup so a missing GPU fails fast
    rather than 502-ing the agent's first /analyze. In station mode there is no
    detector to warm, and warming one anyway would load ~700 MiB of weights the
    run never touches — the exact cost this arm exists to avoid.
    """

    def test_it_does_not_load_the_pose_model(self, mocker):
        from gpu_service.rest_server import _warm_up_pipeline

        pose = mocker.patch("pipeline.pose_detector.load_pose_model", side_effect=AssertionError)
        station = mocker.patch("pipeline.station_classifier.load_station_classifier")

        _warm_up_pipeline(
            model_path="/app/models/yolo11s-pose.onnx",
            classifier="station",
            activity_model_path="/app/models/activity-mlp-v1.0.0.onnx",
            activity_model_metadata_path="/app/models/activity-mlp-v1.0.0.json",
        )

        assert pose.call_count == 0
        assert station.call_count == 1, (
            "station mode warmed nothing, so a missing GPU or a bad card would "
            "surface as a 502 on the agent's first /analyze instead of at startup"
        )

    def test_it_warms_the_head_the_pipeline_would_actually_run(self, mocker, monkeypatch):
        """The warm-up must not spell the head's version out a second time.

        It did, and it went stale: the container's fallback still named `v1.0.0`
        for the whole of v2.0.0's life. Nothing broke, because the image sets
        `STATION_HEAD_PATH` — which is precisely what makes this worth a test.
        A default that is only reached off the happy path is a default nobody
        looks at, and the same duplication is what put a centre-crop in one
        preprocessing path and not the other.
        """
        from gpu_service.rest_server import _warm_up_pipeline
        from pipeline.station_classifier import (
            DEFAULT_STATION_CARD_PATH,
            DEFAULT_STATION_HEAD_PATH,
        )

        monkeypatch.delenv("STATION_HEAD_PATH", raising=False)
        monkeypatch.delenv("STATION_CARD_PATH", raising=False)
        station = mocker.patch("pipeline.station_classifier.load_station_classifier")

        _warm_up_pipeline(
            model_path="/app/models/yolo11s-pose.onnx",
            classifier="station",
            activity_model_path="/app/models/activity-mlp-v1.0.0.onnx",
            activity_model_metadata_path="/app/models/activity-mlp-v1.0.0.json",
        )

        head, card, _backbone = station.call_args.args
        assert head == DEFAULT_STATION_HEAD_PATH
        assert card == DEFAULT_STATION_CARD_PATH

    def test_the_other_classifiers_still_warm_the_detector(self, mocker):
        from gpu_service.rest_server import _warm_up_pipeline

        pose = mocker.patch("pipeline.pose_detector.load_pose_model")

        _warm_up_pipeline(
            model_path="/app/models/yolo11s-pose.onnx",
            classifier="vlm",
            activity_model_path="/app/models/activity-mlp-v1.0.0.onnx",
            activity_model_metadata_path="/app/models/activity-mlp-v1.0.0.json",
        )

        assert pose.call_count == 1


class TestStationHeadFromEnvReachesTheRun:
    """gpu-exchange#278: the gpu-agent mounts a client's own head and names it by env.

    The warm-up read `STATION_HEAD_PATH`, the run did not: `pipeline_fn` called the
    analysis with the pipeline's defaults, so a mounted head would have been loaded
    once and then never measured with, while the report named the image's head.
    """

    def test_the_run_measures_with_the_head_the_env_names(self, mocker, monkeypatch):
        monkeypatch.setenv("STATION_HEAD_PATH", "/config/station-head.onnx")
        monkeypatch.setenv("STATION_CARD_PATH", "/config/station-head.card.json")
        mocker.patch("pipeline.station_classifier.load_station_classifier")
        run = mocker.patch("pipeline.analyze.run_full_video_to_json", return_value=b"{}")

        pipeline = _warm_up_pipeline(
            model_path="/app/models/yolo11s-pose.onnx",
            classifier="station",
            activity_model_path="/app/models/activity-mlp-v1.0.0.onnx",
            activity_model_metadata_path="/app/models/activity-mlp-v1.0.0.json",
        )
        pipeline([Path("chunk.mp4")], lambda _pct: None)

        assert run.call_args.kwargs["station_head_path"] == "/config/station-head.onnx"
        assert run.call_args.kwargs["station_card_path"] == "/config/station-head.card.json"
