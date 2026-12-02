"""zone-annotator's serve under its own user, its new databases writable by the agent's group.

install-annotator.sh installs this as /opt/zone-annotator/serve-shared.py, which the unit runs.
sqlite creates a database 0644 whatever the umask, yet the agent's ingest, split and
remove_clip, another user in the group, write the labels of a project serve created. So the
file is made first, under the unit's UMask=0007, and sqlite opens it empty as a new database.

shortcut: belongs in zone-annotator's Project.create; drop this once the pinned commit does it.
"""

import os
import sqlite3

_connect = sqlite3.connect


def _connect_shared(database, *args, **kwargs):
    if isinstance(database, str | os.PathLike) and os.fspath(database) != ":memory:":
        try:
            os.close(os.open(database, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666))
        except OSError:
            pass  # there already, or sqlite will say why it cannot be opened
    return _connect(database, *args, **kwargs)


if __name__ == "__main__":
    sqlite3.connect = _connect_shared
    from zone_annotator.serve import main

    raise SystemExit(main())
