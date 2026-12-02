#!/usr/bin/env bash
# Idempotent installer for the cctv-client appliance (issue #24).
#
# Run as root from inside the cloned repo:
#
#     sudo ./client-appliance/install.sh
#
# Layout it sets up:
#
#     /opt/cctv-client/            venv (python + deps + client_agent code), root's
#     /opt/cctv-client/.{local,config,ssh,cache}  cctv's (recordings in .local/state)
#     /etc/cctv-client/cameras.env  RTSP creds (chmod 600, seeded from .example)
#     /etc/cctv-client/platform.env GPU Exchange platform creds, optional
#                                   (chmod 600, seeded from .example, #26)
#     /etc/systemd/system/cctv-client.service
#     user `cctv`                  unprivileged, home /opt/cctv-client
#
# Idempotent: every step guards on existing state, so a second run only
# fixes drift (re-syncing deps, re-installing the unit) and leaves operator
# edits in /etc/cctv-client/*.env untouched.
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
    echo "install.sh must run as root (sudo)." >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

if [[ ! -f "$REPO_ROOT/pyproject.toml" ]]; then
    echo "expected $REPO_ROOT/pyproject.toml — run install.sh from inside the cloned repo." >&2
    exit 1
fi

VENV=/opt/cctv-client
ETC=/etc/cctv-client
UNIT_SRC="$SCRIPT_DIR/cctv-client.service"
UNIT_DST=/etc/systemd/system/cctv-client.service

log() { printf '[install] %s\n' "$*"; }

# 1. System user — unprivileged, no shell login, home matches venv path.
if ! id -u cctv >/dev/null 2>&1; then
    log "creating system user cctv"
    useradd --system --home-dir "$VENV" --shell /usr/sbin/nologin cctv
else
    log "user cctv already exists, skipping"
fi

# 2. Venv — created once; later runs reuse it so operator edits to
#    site-packages or pinned deps survive a re-run. Root runs its python and
#    pip below, so a venv cctv could write (older installs chowned it all to
#    cctv) is rebuilt first. Its dot-directories are cctv's home and stay.
if [[ -d "$VENV" && -n "$(find "$VENV" -path "$VENV/.*" -prune -o ! -user root -print -quit)" ]]; then
    log "venv at $VENV is writable by cctv, rebuilding it as root's"
    # Taken back first, so cctv cannot add entries while the rest goes.
    chown root:root "$VENV"
    chmod 0755 "$VENV"
    find "$VENV" -mindepth 1 -maxdepth 1 ! -name '.*' -exec rm -rf {} +
fi
if [[ ! -d "$VENV/bin" ]]; then
    log "creating venv at $VENV"
    python3 -m venv "$VENV"
else
    log "venv at $VENV already present, skipping create"
fi

# 3. Dependencies — prefer uv (matches Dockerfile path) and fall back to pip
#    so the script works on a fresh box that has not opted into uv yet.
log "installing python dependencies"
if command -v uv >/dev/null 2>&1; then
    UV_PROJECT_ENVIRONMENT="$VENV" uv sync \
        --project "$REPO_ROOT" \
        --frozen \
        --no-dev
else
    # Same [project].dependencies uv would sync - a hand-kept copy drifted and
    # shipped without httpx (#141).
    mapfile -t DEPS < <("$VENV/bin/python" -c 'import sys, tomllib; print("\n".join(tomllib.load(open(sys.argv[1], "rb"))["project"]["dependencies"]))' "$REPO_ROOT/pyproject.toml")
    "$VENV/bin/pip" install --upgrade pip
    "$VENV/bin/pip" install "${DEPS[@]}"
fi

# 4. Source modules — drop client_agent into the venv site-packages so
#    plain `python -m client_agent.appliance` finds it without setting
#    PYTHONPATH in the unit. The appliance is fully self-contained in the
#    client_agent package (issue #40 made it independent of the gpu-side
#    inference module by giving client_agent its own R2 client copy).
SITE_PACKAGES="$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
log "installing client_agent into $SITE_PACKAGES"
rm -rf "$SITE_PACKAGES/client_agent"
cp -R "$REPO_ROOT/client-agent/client_agent" "$SITE_PACKAGES/client_agent"

# 4b. Build record — what the appliance reports as its identity.
#
#     `agent_version` was a literal in the source that tracked nothing, so the
#     admin UI could not answer "is this box running the newest code". This
#     records the commit installed, whether that worktree was clean, and a
#     content hash so a later `tar`/`scp` straight into site-packages
#     (bypassing this installer) shows up as a modified build rather than
#     silently keeping the stale SHA.
#
#     `safe.directory` matters here in a way it does not in install-user.sh:
#     this script runs under sudo, and the checkout is routinely owned by the
#     invoking user. Without it git refuses with "detected dubious ownership",
#     rev-parse yields nothing, and every box quietly records COMMIT=unknown.
#
#     The hash is computed by the package's own compute_content_hash() through
#     the venv python — never reimplemented in bash, because the runtime
#     compares against this value and any divergence would flag every box as
#     modified forever.
log "recording build info"
GIT_SAFE=(git -c "safe.directory=$REPO_ROOT" -C "$REPO_ROOT")
BUILD_COMMIT="$("${GIT_SAFE[@]}" rev-parse HEAD 2>/dev/null || echo unknown)"
if "${GIT_SAFE[@]}" diff --quiet HEAD 2>/dev/null; then
    BUILD_DIRTY=False
else
    # Either genuinely dirty, or not a git checkout at all (offline tarball).
    # Both mean "the commit does not fully describe what was installed".
    BUILD_DIRTY=True
fi
BUILD_HASH="$(
    "$VENV/bin/python" -c \
        'from client_agent.build_info import compute_content_hash; print(compute_content_hash())'
)"
cat >"$SITE_PACKAGES/client_agent/_build_info.py" <<EOF
# Generated by install.sh — do not edit.
# Hand-editing this file makes the appliance lie about what it runs.
COMMIT = "$BUILD_COMMIT"
DIRTY = $BUILD_DIRTY
INSTALLED_AT = "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
CONTENT_HASH = "$BUILD_HASH"
EOF
log "build: ${BUILD_COMMIT:0:7} (dirty=$BUILD_DIRTY)"

# 5. cctv's home is the venv root, but it writes only its own directories
#    there: recordings and the buffer in .local/state, the shipping key in
#    .ssh, library caches in .cache. Created only when absent: an existing one
#    is already cctv's, possibly a link, and root's chown would follow it.
for dir in .local .config .ssh .cache; do
    [[ -e "$VENV/$dir" || -L "$VENV/$dir" ]] ||
        install -d -o cctv -g cctv -m 0700 "$VENV/$dir"
done

# 6. /etc/cctv-client — directory 0750 root:cctv and env files 0640 root:cctv
#    keep the RTSP and platform secrets readable by root and the cctv service
#    only. The unit reads them itself via --env-dir as cctv, so a 0700 dir
#    made Path.exists() raise PermissionError and the appliance never started
#    (#142). chmod/chown also repair boxes installed with the old perms.
log "configuring $ETC"
install -d -o root -g cctv -m 0750 "$ETC"
chmod 0750 "$ETC"

for name in cameras.env platform.env; do
    target="$ETC/$name"
    if [[ ! -f "$target" ]]; then
        log "seeding $target from $name.example"
        install -m 0640 -o root -g cctv "$SCRIPT_DIR/$name.example" "$target"
    else
        log "$target exists, leaving operator edits untouched"
    fi
    chown root:cctv "$target"
    chmod 0640 "$target"
done

# 7. systemd unit — install, reload, enable. ``enable --now`` is idempotent
#    by itself but a daemon-reload after re-installing the unit is required
#    so systemd picks up directive changes.
log "installing systemd unit"
install -m 0644 "$UNIT_SRC" "$UNIT_DST"
systemctl daemon-reload
systemctl enable --now cctv-client.service

log "done — check status with: systemctl status cctv-client"
log "logs: journalctl -u cctv-client -f"
