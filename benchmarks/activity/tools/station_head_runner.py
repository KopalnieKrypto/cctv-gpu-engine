"""Trening głowy stanowiska zleconej z panelu, na cctv-vps (gpu-exchange#309).

systemd uruchamia skrypt co minutę (Type=oneshot, User=mvp); jedno uruchomienie
to najwyżej jedno zlecenie. Platforma oddaje eksport do treningu, głowa trenuje
się w obrazie silnika przez ``docker run``, karta wraca na platformę, która
sprawdza bramkę trafności, i dopiero na jej zgodę głowa idzie do R2 przez
``publish_station_head.publish``. Każdy błąd po odebraniu zlecenia jest
zgłaszany jako train-failed, żeby panel go pokazał zamiast wiecznego treningu.

Konfiguracja z env unitu: ENGINE_DIR, ZONE_ANNOTATOR_DIR (wymagane), ENGINE_IMAGE,
GPU_DEVICE. Kody wyjścia: 0 brak zlecenia, poprzedni trening wciąż trwa albo
zlecenie zakończone (opublikowane lub poniżej progu), 1 nieudane zlecenie albo
odbiór, 2 zła konfiguracja lub docker niedostępny (nic nie odebrano). Tylko
biblioteka standardowa.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from publish_station_head import (  # noqa: E402
    DEFAULT_PLATFORM,
    DEFAULT_STATE,
    DROP_ROOT,
    Http,
    PublishError,
    _said,
    _urllib_http,
    publish,
    read_agent_token,
)

#: (argv, timeout s) -> (kod wyjścia, ogon stderr). Wstrzykiwane w testach.
Run = Callable[[list[str], float], "tuple[int, str]"]
#: argv -> stdout; dla ``docker ps``. Wstrzykiwane w testach.
Query = Callable[[list[str]], str]

CONTAINER = "station-head-train"
DEFAULT_ENGINE_DIR = "/home/mvp/cctv-gpu-engine"
DEFAULT_IMAGE = "ghcr.io/kopalniekrypto/cctv-gpu-engine/gpu-service:latest"
CONTAINER_PYTHON = "/app/.venv/bin/python"
TRAIN_TIMEOUT_S = 2 * 3600
ERROR_MAX = 2000

_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_DESTINATION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# Box raportuje cel rsync, `annotation-drop@cctv-vps:<katalog>/`; katalog to część po dwukropku.
_RSYNC_TARGET = re.compile(r"[A-Za-z0-9._-]+@[A-Za-z0-9._-]+:(?P<dir>[^/]+)/?")
_STATION = re.compile(r"[a-z0-9][a-z0-9-]*")
_VERSION = re.compile(r"\d+\.\d+\.\d+")


class JobFailed(Exception):
    """Zlecenie odpada; komunikat trafia do panelu przez train-failed."""


def _log(message: str) -> None:
    print(f"station_head_runner: {message}", file=sys.stderr, flush=True)


def _docker(argv: list[str], timeout: float) -> tuple[int, str]:
    """docker run z limitem czasu; stderr idzie do journala, ogon wraca do zgłoszenia."""
    proc = subprocess.Popen(argv, stderr=subprocess.PIPE, text=True, errors="replace")
    timed_out = threading.Event()

    def stop() -> None:
        timed_out.set()
        # Klient docker przekazuje SIGTERM kontenerowi; --init, bo python jako PID 1 go ignoruje.
        proc.terminate()

    timer = threading.Timer(timeout, stop)
    timer.start()
    tail: deque[str] = deque(maxlen=60)
    try:
        for line in proc.stderr:
            sys.stderr.write(line)
            tail.append(line)
        code = proc.wait()
    finally:
        timer.cancel()
    if timed_out.is_set():
        tail.append(f"przerwane po {timeout:.0f} s\n")
    return code, "".join(tail)


def _query(argv: list[str]) -> str:
    return subprocess.run(argv, capture_output=True, text=True, check=True, timeout=60).stdout


def _collapse_ok(spec: object) -> bool:
    """Reguła ``evaluate_arms.parse_collapse_flag`` bez sys.exit: ``bucket=a,b``."""
    if not isinstance(spec, str):
        return False
    bucket, _, members = spec.partition("=")
    return bool(bucket.strip()) and any(m.strip() for m in members.split(","))


def _package_dir(job: dict) -> str:
    """Katalog paczki pod DROP_ROOT; ``destination`` raportuje box klienta, więc nie ufamy mu.

    Na hoście go nie sprawdzamy: katalog boxa jest 0700 dla annotation-drop i czyta go
    tylko docker; brak paczki kończy ``docker run --mount`` błędem w ogonie stderr.
    """
    reported = job.get("destination")
    target = _RSYNC_TARGET.fullmatch(reported) if isinstance(reported, str) else None
    if target:
        job = {**job, "destination": target["dir"]}
    for field, rule in (
        ("appliance_id", _UUID),
        ("destination", _DESTINATION),
        ("station", _STATION),
        ("version", _VERSION),
    ):
        value = job.get(field)
        if not isinstance(value, str) or not rule.fullmatch(value) or ".." in value:
            raise JobFailed(f"niepoprawne pole {field} w zleceniu: {value!r}")
    # Brak klucza albo null: klient nie wybrał grupy, trening idzie na etykietach boxa.
    if job.get("collapse") is not None and not _collapse_ok(job["collapse"]):
        raise JobFailed(
            f"niepoprawne collapse w zleceniu, oczekiwane bucket=a,b albo null: {job['collapse']!r}"
        )
    if job["destination"] != job["export_id"]:
        # Publikacja przyjmuje tylko kartę z DROP_ROOT/<appliance>/<export>; inny katalog
        # odpadłby dopiero po godzinach treningu.
        raise JobFailed(
            f"destination {job['destination']} to nie katalog eksportu {job['export_id']}"
        )
    return f"{DROP_ROOT}/{job['appliance_id']}/{job['destination']}"


def _train_argv(job: dict, package: str, out_dir: str, config: Mapping[str, str]) -> list[str]:
    """Komenda z 27.11 jako argv; paczka montowana pod własną ścieżką, bo karta zapisuje ``dir``."""
    return [
        "docker", "run", "--rm", "--init", "--name", CONTAINER,
        "--gpus", f"device={config['GPU_DEVICE']}",
        "-v", f"{config['ENGINE_DIR']}:/work",
        "-v", f"{config['ZONE_ANNOTATOR_DIR']}:/za:ro",
        # --mount, nie -v: przy braku źródła błąd zamiast pustego katalogu założonego przez roota.
        "--mount", f"type=bind,src={package},dst={package},readonly",
        "-w", "/work",
        "-e", "PYTHONPATH=/work:/za",
        "-e", "HF_HOME=/work/.hf-cache",
        "-e", "HF_HUB_OFFLINE=1",
        "--entrypoint", CONTAINER_PYTHON,
        config["ENGINE_IMAGE"],
        "benchmarks/activity/tools/train_station_head.py",
        "--package", package,
        "--station", job["station"],
        # Postać z "=", bo wartość pochodzi z platformy i argparse nie może jej wziąć za opcję.
        *([f"--collapse={job['collapse']}"] if job.get("collapse") is not None else []),
        "--zone-annotator-python", CONTAINER_PYTHON,
        "--version", job["version"],
        "--out-dir", out_dir,
    ]  # fmt: skip


def _post(http: Http, url: str, token: str, payload: dict) -> tuple[int, bytes]:
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        # Cloudflare przed platformą odrzuca domyślny agent urllib (błąd 1010).
        "User-Agent": "cctv-gpu-engine/station_head_runner",
    }
    return http("POST", url, headers, json.dumps(payload).encode())


def _do_job(
    job: dict,
    *,
    platform: str,
    token: str,
    config: Mapping[str, str],
    http: Http,
    run: Run,
) -> None:
    export_id = job["export_id"]
    package = _package_dir(job)
    # Kontener pisze jako root, więc starych plików nie usuniemy: każda próba w świeżym katalogu.
    out_dir = f"runs/panel/{export_id}/{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    _log(f"trenuję {job['station']} v{job['version']} z eksportu {export_id} do {out_dir}")
    code, tail = run(_train_argv(job, package, out_dir, config), TRAIN_TIMEOUT_S)
    if code != 0:
        head = f"docker run zakończył się kodem {code}; ogon stderr:\n"
        raise JobFailed(head + tail[-(ERROR_MAX - len(head)) :])

    out = Path(config["ENGINE_DIR"]) / out_dir
    name = f"station-head-{job['station']}-v{job['version']}"
    head_path, card_path = out / f"{name}.onnx", out / f"{name}.card.json"
    try:
        card = json.loads(card_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise JobFailed(f"trening nie zostawił czytelnej karty {card_path}: {err}") from err

    trained = f"{platform}/agent/station-heads/{export_id}/trained"
    status, body = _post(http, trained, token, {"card": card})
    if status != 200:
        raise JobFailed(f"platforma odrzuciła kartę: {_said(status, body)}")
    verdict = json.loads(body)
    decision = verdict.get("publish") if isinstance(verdict, dict) else None
    if decision is False:
        _log(f"eksport {export_id} poniżej progu, bez publikacji: {verdict.get('below')}")
        return
    if decision is not True:
        raise JobFailed(f"platforma nie powiedziała, czy publikować: {verdict!r}")
    publish(export_id, head_path, card_path, platform_url=platform, token=token, http=http)
    _log(f"opublikowano {head_path.name} dla eksportu {export_id}")


def run_once(
    *,
    platform_url: str,
    state_file: Path,
    env: Mapping[str, str],
    http: Http = _urllib_http,
    run: Run = _docker,
    query: Query = _query,
) -> int:
    """Jeden przebieg: odbiór, walidacja, trening, karta, publikacja. Zwraca kod wyjścia."""
    if not env.get("ZONE_ANNOTATOR_DIR"):
        _log("brak ZONE_ANNOTATOR_DIR w środowisku unitu; nic nie odbieram")
        return 2
    # Kontener po SIGKILL runnera liczy dalej; drugi trening na tym samym GPU nie startuje.
    try:
        busy = query(["docker", "ps", "-a", "--filter", f"name=^{CONTAINER}$", "-q"]).strip()
    except (OSError, subprocess.SubprocessError) as err:
        _log(f"docker niedostępny, nic nie odbieram: {err}")
        return 2
    if busy:
        _log(f"kontener {CONTAINER} ({busy}) jeszcze istnieje; nic nie odbieram")
        return 0
    config = {
        "ENGINE_DIR": env.get("ENGINE_DIR") or DEFAULT_ENGINE_DIR,
        "ZONE_ANNOTATOR_DIR": env["ZONE_ANNOTATOR_DIR"],
        "ENGINE_IMAGE": env.get("ENGINE_IMAGE") or DEFAULT_IMAGE,
        "GPU_DEVICE": env.get("GPU_DEVICE") or "0",
    }
    try:
        token = read_agent_token(state_file)
    except PublishError as err:
        _log(str(err))
        return 2
    platform = platform_url.rstrip("/")

    try:
        status, body = _post(http, f"{platform}/agent/station-head-trainings/claim", token, {})
        if status == 204:
            return 0
        if status != 200:
            _log(f"odbiór zlecenia odrzucony: {_said(status, body)}")
            return 1
        job = json.loads(body)
    except (OSError, ValueError) as err:
        _log(f"odbiór zlecenia nieudany: {err}")
        return 1
    export_id = job.get("export_id") if isinstance(job, dict) else None
    if not isinstance(export_id, str) or not _UUID.fullmatch(export_id):
        # Bez poprawnego id nie ma pod jaki adres zgłosić błędu.
        _log(f"zlecenie bez poprawnego export_id: {export_id!r}")
        return 1

    try:
        _do_job(
            job,
            platform=platform,
            token=token,
            config=config,
            http=http,
            run=run,
        )
        return 0
    except Exception as err:
        # Także błąd niespodziewany: niezgłoszony zostawiłby eksport w "training",
        # a każdy kolejny przebieg wznawiałby go od nowa.
        error = str(err) if isinstance(err, JobFailed) else f"{type(err).__name__}: {err}"
        error = error[:ERROR_MAX]
    _log(f"eksport {export_id}: {error}")
    try:
        status, body = _post(
            http,
            f"{platform}/agent/station-heads/{export_id}/train-failed",
            token,
            {"error": error},
        )
        if not 200 <= status < 300:
            _log(f"zgłoszenie błędu odrzucone: {_said(status, body)}")
    except OSError as err:
        _log(f"zgłoszenie błędu nieudane: {err}")
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--platform-url", default=DEFAULT_PLATFORM)
    parser.add_argument("--state-file", type=Path, default=DEFAULT_STATE)
    args = parser.parse_args(argv)
    return run_once(platform_url=args.platform_url, state_file=args.state_file, env=os.environ)


if __name__ == "__main__":
    sys.exit(main())
