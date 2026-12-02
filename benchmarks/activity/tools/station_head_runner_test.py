"""Trening głowy zleconej z panelu na cctv-vps (gpu-exchange#309).

Co kodują te testy:

* **Wejście**: odpowiedź platformy na claim, env unitu, wstrzyknięte HTTP,
  ``docker ps`` i uruchamianie dockera. Paczki na hoście nie ma i nie trzeba:
  czyta ją tylko docker.
* **Wyjście**: argv ``docker run``, karta zgłoszona na ``trained``, publikacja
  tylko na ``publish: true``, ``train-failed`` przy każdym błędzie po claim.
* **Granice**: pola zlecenia od boxa klienta (walidowane przed dockerem), brak
  konfiguracji i żywy kontener poprzedniego treningu (bez claim), docker
  kończący się błędem.
* **Bez testu tutaj**: sam trening (``train_station_head.py``), prawdziwy docker
  i limit czasu, bramka trafności po stronie platformy.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import station_head_runner as runner  # noqa: E402

EXPORT = "573ad729-e7bc-4433-8c6c-8afeeea47b50"
APPLIANCE = "d292f488-1ff6-4b5d-8482-7e7579a4c262"
PLATFORM = "https://api-panel.example"
CLAIM = f"{PLATFORM}/agent/station-head-trainings/claim"
HEADS = f"{PLATFORM}/agent/station-heads/{EXPORT}"
JOB = {
    "export_id": EXPORT,
    "bound_to": "hala-prawe-skrzydlo/v1.0.4",
    "appliance_id": APPLIANCE,
    # As the platform hands it over: where the box rsynced the package (gpu-exchange#306).
    "destination": f"annotation-drop@cctv-vps:{EXPORT}/",
    "station": "hala-prawe-skrzydlo",
    "version": "1.0.4",
    "collapse": "przygotowanie=przygotownaie",
}


class FakeHttp:
    """Platforma i R2: odpowiedzi według URL-a, każde wywołanie zapisane."""

    def __init__(self, answers: dict[str, tuple[int, object]]) -> None:
        self.answers = answers
        self.calls: list[tuple[str, str, dict, bytes | None]] = []

    def __call__(self, method, url, headers, body):
        self.calls.append((method, url, headers, body))
        status, answer = self.answers.get(url, (200, {}))
        return status, b"" if answer is None else json.dumps(answer).encode()

    def urls(self) -> list[str]:
        return [url for _, url, _, _ in self.calls]

    def body(self, url: str) -> dict:
        return json.loads(next(b for _, u, _, b in self.calls if u == url))


class FakeDocker:
    """Zamiast ``docker run``: zapisuje argv i zostawia głowę z kartą tam, gdzie trening."""

    def __init__(self, engine: Path, code: int = 0, stderr: str = "") -> None:
        self.engine, self.code, self.stderr = engine, code, stderr
        self.argvs: list[list[str]] = []

    def __call__(self, argv, timeout):
        self.argvs.append(argv)
        if self.code == 0:
            out = self.engine / argv[argv.index("--out-dir") + 1]
            out.mkdir(parents=True)
            payload = b"onnx-bytes"
            (out / "station-head-hala-prawe-skrzydlo-v1.0.4.onnx").write_bytes(payload)
            card = {
                "artifact": {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()},
                "training_material": {
                    "package": {
                        "bound_to": JOB["bound_to"],
                        "dir": f"/srv/annotation-drop/{APPLIANCE}/{EXPORT}",
                    }
                },
            }
            (out / "station-head-hala-prawe-skrzydlo-v1.0.4.card.json").write_text(
                json.dumps(card), encoding="utf-8"
            )
        return self.code, self.stderr


def _upload_urls() -> dict:
    return {
        "head": {"url": "https://r2.example/head?sig", "content_type": "application/octet-stream"},
        "card": {"url": "https://r2.example/card?sig", "content_type": "application/json"},
        "bound_to": JOB["bound_to"],
        "appliance_id": APPLIANCE,
    }


@pytest.fixture
def box(tmp_path):
    """Stan cctv-vps: plik agenta i checkout silnika."""
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"agentToken": "agt_secret"}), encoding="utf-8")
    env = {"ENGINE_DIR": str(tmp_path / "engine"), "ZONE_ANNOTATOR_DIR": "/home/mvp/za"}
    return tmp_path, state, env


def _run(box, http, docker, ps: str = ""):
    _, state, env = box
    queries: list[list[str]] = []

    def query(argv):
        queries.append(argv)
        return ps

    code = runner.run_once(
        platform_url=PLATFORM, state_file=state, env=env, http=http, run=docker, query=query
    )
    assert queries in ([], [["docker", "ps", "-a", "--filter", "name=^station-head-train$", "-q"]])
    return code


def test_nothing_queued_is_a_quiet_success(box):
    http, docker = FakeHttp({CLAIM: (204, None)}), FakeDocker(box[0] / "engine")

    assert _run(box, http, docker) == 0

    [(method, url, headers, body)] = http.calls
    assert (method, url, json.loads(body)) == ("POST", CLAIM, {})
    assert headers["Authorization"] == "Bearer agt_secret"
    assert headers["User-Agent"].startswith("cctv-gpu-engine/")
    assert docker.argvs == []


def test_without_zone_annotator_dir_nothing_is_claimed(box):
    del box[2]["ZONE_ANNOTATOR_DIR"]
    http, docker = FakeHttp({CLAIM: (200, JOB)}), FakeDocker(box[0] / "engine")

    assert _run(box, http, docker) == 2
    assert http.calls == [] and docker.argvs == []


def test_a_previous_training_container_still_there_means_nothing_is_claimed(box):
    # Po SIGKILL runnera kontener liczy dalej albo czeka na --rm: drugi nie startuje.
    http, docker = FakeHttp({CLAIM: (200, JOB)}), FakeDocker(box[0] / "engine")

    assert _run(box, http, docker, ps="3f2a9c1b7d4e\n") == 0
    assert http.calls == [] and docker.argvs == []


def test_without_docker_nothing_is_claimed(box):
    _, state, env = box
    http = FakeHttp({CLAIM: (200, JOB)})

    def no_docker(argv):
        raise FileNotFoundError("docker")

    code = runner.run_once(
        platform_url=PLATFORM, state_file=state, env=env, http=http, query=no_docker
    )
    assert code == 2 and http.calls == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("destination", "../x"),
        ("destination", "annotation-drop@cctv-vps:../x/"),
        ("destination", "annotation-drop@cctv-vps:11111111-1111-4111-8111-111111111111/"),
        ("destination", "11111111-1111-4111-8111-111111111111"),  # nie ten eksport
        ("appliance_id", "../../etc"),
        ("station", "Hala prawe"),
        ("version", "1.0"),
        ("collapse", "=przygotownaie"),
        ("collapse", ""),
        ("collapse", ["przygotowanie=przygotownaie"]),
    ],
)
def test_a_bad_field_from_the_box_fails_the_job_before_docker(box, field, value):
    http = FakeHttp({CLAIM: (200, {**JOB, field: value})})
    docker = FakeDocker(box[0] / "engine")

    assert _run(box, http, docker) == 1

    assert docker.argvs == []
    assert http.urls() == [CLAIM, f"{HEADS}/train-failed"]
    assert field in http.body(f"{HEADS}/train-failed")["error"]


def test_a_package_missing_from_the_drop_is_reported_from_dockers_refusal(box):
    missing = (
        'docker: Error response from daemon: invalid mount config for type "bind": '
        f"bind source path does not exist: /srv/annotation-drop/{APPLIANCE}/{EXPORT}\n"
    )
    http = FakeHttp({CLAIM: (200, JOB)})
    docker = FakeDocker(box[0] / "engine", code=125, stderr=missing)

    assert _run(box, http, docker) == 1

    assert len(docker.argvs) == 1
    assert http.body(f"{HEADS}/train-failed")["error"].endswith(missing)


def test_below_the_gate_reports_the_card_and_publishes_nothing(box):
    below = {"publish": False, "below": [{"name": "przygotowanie", "recall": 0.4}]}
    http = FakeHttp({CLAIM: (200, JOB), f"{HEADS}/trained": (200, below)})
    docker = FakeDocker(box[0] / "engine")

    assert _run(box, http, docker) == 0

    assert http.urls() == [CLAIM, f"{HEADS}/trained"]
    card = http.body(f"{HEADS}/trained")["card"]
    assert card["training_material"]["package"]["bound_to"] == JOB["bound_to"]


def test_over_the_gate_publishes_the_trained_head_with_its_card(box):
    http = FakeHttp(
        {
            CLAIM: (200, JOB),
            f"{HEADS}/trained": (200, {"publish": True}),
            f"{HEADS}/upload-urls": (200, _upload_urls()),
        }
    )
    docker = FakeDocker(box[0] / "engine")

    assert _run(box, http, docker) == 0

    assert http.urls() == [
        CLAIM,
        f"{HEADS}/trained",
        f"{HEADS}/upload-urls",
        "https://r2.example/head?sig",
        "https://r2.example/card?sig",
        f"{HEADS}/complete",
    ]
    assert http.calls[3][3] == b"onnx-bytes"
    assert http.body(f"{HEADS}/complete") == http.body(f"{HEADS}/trained")

    [argv] = docker.argvs
    package = f"/srv/annotation-drop/{APPLIANCE}/{EXPORT}"
    assert argv[:6] == ["docker", "run", "--rm", "--init", "--name", "station-head-train"]
    assert argv[argv.index("--mount") + 1] == f"type=bind,src={package},dst={package},readonly"
    assert "/home/mvp/za:/za:ro" in argv
    assert argv[argv.index("--package") + 1] == package
    assert argv[argv.index("--station") + 1] == "hala-prawe-skrzydlo"
    assert argv[argv.index("--version") + 1] == "1.0.4"
    assert "--collapse=przygotowanie=przygotownaie" in argv
    assert argv[argv.index("--out-dir") + 1].startswith(f"runs/panel/{EXPORT}/")
    assert runner.DEFAULT_IMAGE in argv and "device=0" in argv


@pytest.mark.parametrize(
    "job",
    [{**JOB, "collapse": None}, {k: v for k, v in JOB.items() if k != "collapse"}],
    ids=["null", "missing"],
)
def test_a_job_without_a_group_trains_without_collapse(box, job):
    # Klient klika jedno „Trenuj” bez wyboru grupy (02.12.2026): platforma wysyła null.
    http = FakeHttp({CLAIM: (200, job), f"{HEADS}/trained": (200, {"publish": False})})
    docker = FakeDocker(box[0] / "engine")

    assert _run(box, http, docker) == 0

    [argv] = docker.argvs
    assert not any(a.startswith("--collapse") for a in argv)
    assert argv[argv.index("--station") + 1] == "hala-prawe-skrzydlo"


def test_docker_failing_reports_the_tail_of_its_stderr(box):
    http = FakeHttp({CLAIM: (200, JOB)})
    docker = FakeDocker(box[0] / "engine", code=1, stderr="x" * 5000 + "CUDA out of memory\n")

    assert _run(box, http, docker) == 1

    assert http.urls() == [CLAIM, f"{HEADS}/train-failed"]
    error = http.body(f"{HEADS}/train-failed")["error"]
    assert error.startswith("docker run zakończył się kodem 1")
    assert error.endswith("CUDA out of memory\n") and len(error) <= 2000


def test_a_failing_failure_report_still_exits_nonzero(box):
    http = FakeHttp({CLAIM: (200, JOB), f"{HEADS}/train-failed": (500, {"error": "boom"})})
    docker = FakeDocker(box[0] / "engine", code=1, stderr="błąd\n")

    assert _run(box, http, docker) == 1


def test_the_process_runner_keeps_the_stderr_tail_and_stops_at_the_limit():
    code, tail = runner._docker(
        [sys.executable, "-c", "import sys; sys.stderr.write('a\\nb\\n'); sys.exit(3)"], 30
    )
    assert (code, tail) == (3, "a\nb\n")

    code, tail = runner._docker([sys.executable, "-c", "import time; time.sleep(30)"], 0.5)
    assert code != 0 and tail.endswith("przerwane po 0 s\n")
