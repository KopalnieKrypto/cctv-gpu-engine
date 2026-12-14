#!/usr/bin/env bash
# Installs zone-annotator behind the panel's proxy, and the box's tunnel (gpu-exchange#298).
#
# Run as root on the box, after copying the package next to this checkout:
#
#     sudo ./client-appliance/install-annotator.sh <agent-user> <zone-annotator.tar> <appliance uuid>
#
# The appliance uuid is the one the panel shows; the box itself keeps no record of it, and it
# names this box's key on cctv-vps (gpu-exchange#300).
#
# The package is `git archive` of the commit on the first line of zone-annotator.pin, made on
# the operator's machine because the zone-annotator repo is private. core.autocrlf=false
# because Git for Windows sets it to true, and CRLF files are not the pinned tree:
#
#     git -c core.autocrlf=false -C ../zone-annotator archive -o zone-annotator.tar "$(head -n1 client-appliance/zone-annotator.pin | tr -d '\r')"
#
# Layout:
#
#     /opt/zone-annotator/releases/<commit>/   the tool and its venv, root-owned
#     /opt/zone-annotator/current              symlink to the release the unit runs
#     /opt/zone-annotator/serve-shared.py      what the unit runs: serve, under the group's umask
#
# The service runs as its own system user, zone-annotator, never as the agent (audit run-2,
# leads 4 and 5). The agent joins its group, and the group is all the two share: the windows
# the agent cuts and serve reads, and the projects both write.
#
# DESTDIR prefixes every root-owned path and lifts the root check, so the tests run this script
# for real; SYSTEMCTL, RUNUSER, USERADD, GROUPADD and USERMOD stand in for those tools there,
# and ANNOTATOR_USER and ANNOTATOR_GROUP for accounts a test machine does not have.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DESTDIR="${DESTDIR:-}"
SYSTEMCTL="${SYSTEMCTL:-systemctl}"
RUNUSER="${RUNUSER:-runuser}"
USERADD="${USERADD:-useradd}"
GROUPADD="${GROUPADD:-groupadd}"
USERMOD="${USERMOD:-usermod}"
ANNOTATOR_USER="${ANNOTATOR_USER:-zone-annotator}"
ANNOTATOR_GROUP="${ANNOTATOR_GROUP:-$ANNOTATOR_USER}"

log() { printf '[install-annotator] %s\n' "$*"; }
die() { printf '[install-annotator] %s\n' "$*" >&2; exit 1; }

[[ $# -eq 3 ]] || die "usage: $0 <agent-user> <zone-annotator.tar> <appliance uuid>"
AGENT="$1"
PACKAGE="$2"
APPLIANCE="$3"
[[ $APPLIANCE =~ ^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$ ]] ||
    die "appliance id must be the appliance's lowercase UUID, as the panel shows it"

if [[ -z "$DESTDIR" && $EUID -ne 0 ]]; then
    die "must run as root (sudo)"
fi

# install.sh runs the agent as a system unit under an account of its own (cctv). `$(id -un)` is
# the operator there, and the windows and the shipping key would go to a home the agent never reads.
UNIT_USER="$(sed -n 's/^User=//p' "$DESTDIR/etc/systemd/system/cctv-client.service" 2>/dev/null | head -n1 || true)"
[[ -z "$UNIT_USER" || "$UNIT_USER" == "$AGENT" ]] ||
    die "the agent on this box runs as $UNIT_USER, not $AGENT: sudo $0 $UNIT_USER <zone-annotator.tar> <appliance uuid>"

# cloudflared reaches the edge on 7844 and nothing else will do, so check before touching the box.
# TCP only: a UDP probe cannot tell a drop from silence, and cloudflared falls back to TCP on its own.
EGRESS_HOST="${EGRESS_HOST:-region1.v2.argotunnel.com}"
EGRESS_PORT="${EGRESS_PORT:-7844}"
timeout 5 bash -c "exec 3<>/dev/tcp/$EGRESS_HOST/$EGRESS_PORT" 2>/dev/null ||
    die "no outbound TCP to $EGRESS_HOST:$EGRESS_PORT: the box's tunnel needs port 7844 open to Cloudflare"

# Packages leave for cctv-vps over rsync (gpu-exchange#300); without it nothing here can ship.
command -v "${RSYNC:-rsync}" >/dev/null || die "rsync not installed: sudo apt-get install rsync"
# sudo runs this with secure_path, which rarely holds the ~/.local/bin uv usually lives in; the
# release is replaced before uv runs, so a missing uv would leave the box with none.
UV="${UV:-uv}"
command -v "$UV" >/dev/null ||
    die "uv not on root's PATH under sudo (secure_path): install it where root finds it, e.g. /usr/local/bin"
GIT="${GIT:-git}"
command -v "$GIT" >/dev/null || die "git not installed: sudo apt-get install git"

# The agent owns its home and may leave links in it, so root changes nothing there itself: as
# root, ssh-keygen or chown would follow a link anywhere.
as_agent() { "$RUNUSER" -u "$AGENT" -- "$@"; }
# Whoever called sudo: the account the package was copied into and the tunnel script logged in
# as. The agent itself in a user-mode install; in the root layout the agent has no login, so
# both are in the operator's home (OPERATOR_HOME stands in for it in the tests).
OPERATOR="${SUDO_USER:-$AGENT}"
[[ "$OPERATOR" != root ]] || OPERATOR="$AGENT"
as_operator() { "$RUNUSER" -u "$OPERATOR" -- "$@"; }

# Line 1 the commit, line 2 its tree: `git rev-parse <commit> <commit>^{tree}`.
PIN="${ZONE_ANNOTATOR_PIN:-$(sed -n 1p "$SCRIPT_DIR/zone-annotator.pin" | tr -d '[:space:]')}"
PIN_TREE="${ZONE_ANNOTATOR_TREE:-$(sed -n 2p "$SCRIPT_DIR/zone-annotator.pin" | tr -d '[:space:]')}"
[[ $PIN_TREE =~ ^[0-9a-f]{40}$ ]] || die "zone-annotator.pin has no tree id on its second line"
PREFIX="$DESTDIR/opt/zone-annotator"
RELEASE="$PREFIX/releases/$PIN"

# The package sits in the home of whoever copied it over, who can swap it between a check and
# the unpacking. So it is read once, as that user, into a directory only root can write, and
# that copy is what is checked and unpacked.
WORK="$(mktemp -d)"
SMOKE=""
cleanup() { rm -rf "$WORK"; [[ -z "$SMOKE" ]] || as_agent rm -rf "$SMOKE"; }
trap cleanup EXIT
TAR="$WORK/zone-annotator.tar"
as_operator cat "$PACKAGE" >"$TAR" || die "$OPERATOR cannot read $PACKAGE: copy the package into its home"

# The commit git wrote into the archive itself; a file name can be renamed, this cannot.
PACKAGE_COMMIT="$("$GIT" get-tar-commit-id <"$TAR" || true)"
[[ "$PACKAGE_COMMIT" == "$PIN" ]] ||
    die "package is ${PACKAGE_COMMIT:0:7}, zone-annotator.pin wants ${PIN:0:7}; cut it again with git archive"

# That id is a header line anybody can write; the files have to be the pinned commit's tree,
# computed by git from the unpacked copy before anything in it runs (uv sync builds it).
# Byte for byte, so a package with CRLF lines is refused: cut it with core.autocrlf=false.
TREE="$WORK/tree"
mkdir "$TREE"
tar --no-same-owner -xf "$TAR" -C "$TREE"
# git archive writes none of these, and a tree cannot show them: .git and attribute files
# would steer git itself; a set-id or world-writable bit, a device node or a FIFO (git add
# skips both, root's tar makes them for real) would pass the comparison.
odd="$(find "$TREE" \( -name .git -o -name .gitattributes -o -name .gitmodules \
    -o \( ! -type f ! -type d ! -type l \) -o \( ! -type l -perm /7002 \) \) -print -quit)"
[[ -z "$odd" ]] || die "package holds ${odd#"$TREE"/}, which git archive never writes, so it is not the pinned tree"
# Only git's defaults: no filter or line-ending rule from root's config touches the comparison.
verify_git() { GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 "$GIT" --git-dir="$WORK/git" --work-tree="$TREE" "$@"; }
verify_git -c init.defaultBranch=main init -q
(cd "$TREE" && verify_git add -A -f .)
PACKAGE_TREE="$(verify_git write-tree)"
[[ "$PACKAGE_TREE" == "$PIN_TREE" ]] ||
    die "package files are tree ${PACKAGE_TREE:0:7}, zone-annotator.pin wants tree ${PIN_TREE:0:7}: not the pinned commit's content; cut it again with git -c core.autocrlf=false archive"

CHANGED=0
if [[ "$(readlink "$PREFIX/current" 2>/dev/null)" == "releases/$PIN" && -x "$RELEASE/.venv/bin/python" ]]; then
    log "zone-annotator ${PIN:0:7} already installed"
else
    log "installing zone-annotator ${PIN:0:7}"
    rm -rf "$RELEASE"
    mkdir -p "$(dirname "$RELEASE")"
    # The files just compared, not a second unpacking.
    mv "$TREE" "$RELEASE"
    # System python, never a uv-managed one: uv would download it into root's home, which the
    # service user cannot read.
    UV_PROJECT_ENVIRONMENT="$RELEASE/.venv" UV_PYTHON_DOWNLOADS=never \
        "$UV" sync --project "$RELEASE" --frozen --no-dev --python python3 -q
    # Code from the package runs as the agent, the user its command-line tools run as anyway.
    SMOKE="$(as_agent mktemp -d)"
    (cd "$RELEASE" && as_agent .venv/bin/python -m zone_annotator.smoke_phase1 --out "$SMOKE/out")
    ln -sfn "releases/$PIN" "$PREFIX/current"
    find "$PREFIX/releases" -mindepth 1 -maxdepth 1 ! -name "$PIN" -exec rm -rf {} +
    CHANGED=1
fi

# Not in the release: what check 7 of the audit compares stays the pinned tree.
SERVE="$PREFIX/serve-shared.py"
if ! cmp -s "$SCRIPT_DIR/zone-annotator-serve.py" "$SERVE"; then
    log "installing $SERVE"
    install -m 0644 "$SCRIPT_DIR/zone-annotator-serve.py" "$SERVE"
    CHANGED=1
fi

# The service's own account, and the agent in its group.
getent group "$ANNOTATOR_GROUP" >/dev/null || "$GROUPADD" --system "$ANNOTATOR_GROUP"
if ! getent passwd "$ANNOTATOR_USER" >/dev/null; then
    log "creating the system user $ANNOTATOR_USER"
    "$USERADD" --system --gid "$ANNOTATOR_GROUP" --no-create-home --home-dir /nonexistent \
        --shell /usr/sbin/nologin "$ANNOTATOR_USER"
fi
JOINED=0
if ! id -nG "$AGENT" | tr ' ' '\n' | grep -qxF "$ANNOTATOR_GROUP"; then
    log "adding $AGENT to the group $ANNOTATOR_GROUP"
    "$USERMOD" -aG "$ANNOTATOR_GROUP" "$AGENT"
    JOINED=1
fi

# Footage the agent cuts for the panel, and the projects the tool writes.
AGENT_HOME="${AGENT_HOME:-$(getent passwd "$AGENT" | cut -d: -f6)}"
STATE="$AGENT_HOME/.local/state/zone-annotator"
as_agent mkdir -p -m 0750 "$STATE/windows" "$STATE/projects"
# The group's, setgid so what is made later is the group's too. What an earlier install left is
# the agent's alone; it is handed over as the agent, never through a link (chmod skips links).
as_agent find -P "$STATE/windows" "$STATE/projects" -user "$AGENT" ! -group "$ANNOTATOR_GROUP" \
    -exec chgrp -h "$ANNOTATOR_GROUP" {} +
as_agent find -P "$STATE/projects" -mindepth 1 -user "$AGENT" \( \
    \( -type d ! -perm -2070 -exec chmod g+rwxs {} + \) -o \
    \( -type f ! -perm -0060 -exec chmod g+rw {} + \) \)
as_agent find -P "$STATE/windows" -mindepth 1 -user "$AGENT" \( \
    \( -type d ! -perm -2050 -exec chmod g+rxs {} + \) -o \
    \( -type f ! -perm -0040 -exec chmod g+r {} + \) \)
# serve writes projects and only reads windows (its unit binds them read-only, too).
as_agent chmod 2770 "$STATE/projects"
as_agent chmod 2750 "$STATE/windows"

# Writes a unit only when its text differs and says so in UNIT_CHANGED, not in its status: a
# caller testing that status would switch set -e off inside.
put_unit() {
    local path="$DESTDIR/etc/systemd/system/$1"
    UNIT_CHANGED=0
    [[ -f "$path" && "$(cat "$path")" == "$2" ]] && return
    log "installing $path"
    mkdir -p "$(dirname "$path")"
    printf '%s\n' "$2" >"$path"
    "$SYSTEMCTL" daemon-reload
    UNIT_CHANGED=1
}

# A re-run is also the repair after a failed audit, so it brings back a stopped or disabled unit.
run_unit() {
    if (($2)); then
        "$SYSTEMCTL" enable "$1"
        "$SYSTEMCTL" restart "$1"
    else
        "$SYSTEMCTL" is-enabled --quiet "$1" || "$SYSTEMCTL" enable "$1"
        "$SYSTEMCTL" is-active --quiet "$1" || "$SYSTEMCTL" start "$1"
    fi
}

put_unit zone-annotator.service "$(sed -e "s|@USER@|$ANNOTATOR_USER|g" -e "s|@GROUP@|$ANNOTATOR_GROUP|g" \
    -e "s|@HOME@|$AGENT_HOME|g" -e "s|@PROJECTS@|$STATE/projects|g" -e "s|@WINDOWS@|$STATE/windows|g" \
    "$SCRIPT_DIR/zone-annotator.service")"
CHANGED=$((CHANGED | UNIT_CHANGED))
run_unit zone-annotator.service "$CHANGED"

# A process keeps the groups it started with: without the new one the agent cannot write what
# serve writes into a project. A user-mode agent gets it from a fresh user manager.
if ((JOINED)); then
    if [[ -f "$AGENT_HOME/.config/systemd/user/cctv-client.service" ]]; then
        log "restarting $AGENT's user manager, so the agent runs in the group $ANNOTATOR_GROUP"
        "$SYSTEMCTL" restart "user@$(id -u "$AGENT").service"
    else
        log "restart the agent, so it runs in the group $ANNOTATOR_GROUP: sudo systemctl restart cctv-client"
    fi
fi

# cloudflared, pinned and checksummed as in gpu-exchange's install-cloudflared-sglang.sh: bump the
# version and both hashes together (github.com/cloudflare/cloudflared/releases).
CLOUDFLARED="${CLOUDFLARED:-/usr/bin/cloudflared}"
CLOUDFLARED_VERSION=2026.7.1
if [[ "$("$CLOUDFLARED" --version 2>/dev/null)" == *"version $CLOUDFLARED_VERSION "* ]]; then
    log "cloudflared $CLOUDFLARED_VERSION already installed"
else
    ARCH="$(dpkg --print-architecture)"
    case "$ARCH" in
        amd64) CLOUDFLARED_SHA256=79f790b45e6a9152c6cf63f60f4901e3d8a029f7f4be1345a24cd2373aba8e7d ;;
        arm64) CLOUDFLARED_SHA256=4cc3570b4f86ca8b90d7d86d327a2138ade04905d5177a98652f461292725043 ;;
        *) die "no pinned cloudflared checksum for $ARCH" ;;
    esac
    log "installing cloudflared $CLOUDFLARED_VERSION"
    DEB="$(mktemp --suffix=.deb)"
    curl -fsSL -o "$DEB" \
        "https://github.com/cloudflare/cloudflared/releases/download/$CLOUDFLARED_VERSION/cloudflared-linux-$ARCH.deb"
    echo "$CLOUDFLARED_SHA256  $DEB" | sha256sum -c - >/dev/null ||
        { rm -f "$DEB"; die "cloudflared $CLOUDFLARED_VERSION ($ARCH) checksum mismatch, refusing to install"; }
    dpkg -i "$DEB" >/dev/null
    rm -f "$DEB"
fi

# The tunnel script in gpu-exchange stages the connector token over ssh in the home of the
# account it logs in as, which zone-annotator cannot read; from here only root and the tunnel's
# credential can.
TOKEN="$DESTDIR/etc/zone-annotator/tunnel.token"
if [[ "$OPERATOR" == "$AGENT" ]]; then
    OPERATOR_HOME="$AGENT_HOME"
else
    OPERATOR_HOME="${OPERATOR_HOME:-$(getent passwd "$OPERATOR" | cut -d: -f6)}"
fi
STAGED="$OPERATOR_HOME/.config/cctv-client/zone-annotator-tunnel.token"
TUNNEL_CHANGED=0
if [[ -f "$STAGED" ]]; then
    log "installing the tunnel token"
    # 0755, not 0700: the audit stats the token as the unprivileged user; the file stays 0600.
    install -d -m 0755 "$(dirname "$TOKEN")"
    as_operator cat "$STAGED" | install -m 0600 /dev/stdin "$TOKEN"
    as_operator rm -f "$STAGED"
    TUNNEL_CHANGED=1
elif [[ -f "$TOKEN" ]]; then
    chmod 0755 "$(dirname "$TOKEN")"
    chmod 0600 "$TOKEN"
fi
put_unit zone-annotator-tunnel.service "$(cat "$SCRIPT_DIR/zone-annotator-tunnel.service")"
TUNNEL_CHANGED=$((TUNNEL_CHANGED | UNIT_CHANGED))
if [[ -f "$TOKEN" ]]; then
    run_unit zone-annotator-tunnel.service "$TUNNEL_CHANGED"
else
    log "no tunnel token yet: run gpu-exchange's appliance tunnel script for this box, then this installer again"
fi

# The key packages leave with, over rsync into cctv-vps's drop account. In ~/.ssh, which the
# zone-annotator unit cannot see (InaccessiblePaths); a re-run keeps the key and repairs its mode.
DROP_KEY="$AGENT_HOME/.ssh/annotation-drop"
[[ -d "$AGENT_HOME/.ssh" ]] || as_agent install -d -m 0700 "$AGENT_HOME/.ssh"
if [[ ! -f "$DROP_KEY" ]]; then
    log "creating the shipping key $DROP_KEY"
    as_agent ssh-keygen -q -t ed25519 -N "" -C "appliance-$APPLIANCE" -f "$DROP_KEY"
fi
as_agent chmod 0600 "$DROP_KEY"
# cctv-vps's host key as pinned in the repo: the poller trusts nothing else (StrictHostKeyChecking=yes),
# so a key learned on first use, possibly from the client's LAN, is replaced.
KNOWN="$DROP_KEY.known_hosts"
if ! as_agent cmp -s - "$KNOWN" <"$SCRIPT_DIR/annotation-drop.known_hosts"; then
    log "installing cctv-vps's pinned host key $KNOWN"
    as_agent install -m 0644 /dev/stdin "$KNOWN" <"$SCRIPT_DIR/annotation-drop.known_hosts"
fi
# "cctv-vps" is a name no client network knows: without this line the poller's rsync cannot
# resolve it. Pinned to the tailnet address the host key above is pinned with, so no resolver
# in the client's LAN is asked either.
DROP_ADDR="$(awk '!/^#/ && NF { split($1, names, ","); print names[2]; exit }' "$SCRIPT_DIR/annotation-drop.known_hosts" | tr -d '\r')"
[[ "$DROP_ADDR" =~ ^[0-9.]+$ ]] || die "annotation-drop.known_hosts names no address for cctv-vps"
HOSTS="$DESTDIR/etc/hosts"
if ! grep -qxF "$DROP_ADDR cctv-vps" "$HOSTS" 2>/dev/null; then
    log "pinning cctv-vps to $DROP_ADDR in $HOSTS"
    if [[ -f "$HOSTS" ]]; then sed -i '/[[:space:]]cctv-vps$/d' "$HOSTS"; fi
    printf '%s cctv-vps\n' "$DROP_ADDR" >>"$HOSTS"
fi
read -r _type DROP_PUB _comment < <(as_agent cat "$DROP_KEY.pub")
log "register this box's shipping key on cctv-vps (gpu-exchange scripts/provision):"
log "  sudo scripts/provision/annotation-drop.sh add $APPLIANCE \"ssh-ed25519 $DROP_PUB\""

log "done. The agent cuts windows only with both of these in its platform.env:"
log "  ANNOTATION_WINDOWS_DIR=$STATE/windows"
log "  ANNOTATION_PROJECTS_DIR=$STATE/projects"
