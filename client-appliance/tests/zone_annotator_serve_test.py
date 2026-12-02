"""zone-annotator-serve.py: serve under its own user, its new databases writable by the group.

sqlite creates a database 0644 whatever the umask, so a project that serve starts would refuse
the agent's ingest of the next window (another user, same group). The shim runs for real here,
in front of a stand-in ``zone_annotator.serve`` that opens a new database as Project.create does.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

SHIM = Path(__file__).resolve().parent.parent / "zone-annotator-serve.py"


def _serve(tmp_path: Path, db: Path) -> subprocess.CompletedProcess[str]:
    package = tmp_path / "site" / "zone_annotator"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "serve.py").write_text(
        "import sqlite3, sys\n\n"
        "def main(argv=None):\n"
        "    with sqlite3.connect(sys.argv[1]) as db:\n"
        "        db.execute('CREATE TABLE label (id INTEGER)')\n"
        "    return 0\n"
    )
    # The unit's UMask=0007; Windows has no umask to set.
    umask = {"umask": 0o007} if os.name == "posix" else {}
    return subprocess.run(
        [sys.executable, str(SHIM), str(db)],
        env={**os.environ, "PYTHONPATH": str(tmp_path / "site")},
        capture_output=True,
        text=True,
        check=False,
        **umask,
    )


def test_serve_gets_its_arguments_and_a_new_database_works(tmp_path: Path) -> None:
    db = tmp_path / "labels.sqlite"

    result = _serve(tmp_path, db)

    assert result.returncode == 0, result.stderr
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT count(*) FROM label").fetchone() == (0,)


@pytest.mark.skipif(os.name != "posix", reason="file modes: the box is Linux")
def test_a_database_serve_creates_is_writable_by_the_group(tmp_path: Path) -> None:
    db = tmp_path / "labels.sqlite"

    assert _serve(tmp_path, db).returncode == 0

    assert db.stat().st_mode & 0o777 == 0o660
