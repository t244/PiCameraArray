#!/usr/bin/env bash
# =============================================================================
# setup_thunder.sh - one-time setup so that nobody has to log in to Thunder
#                    to look at a capture SSD.
#
#   1  SSD auto-mount: an ext4 partition on a USB disk is mounted when it is
#      plugged in, on /mnt/picam_ssd_<dev> - the name ingest_ssd_all.sh uses -
#      and released when it is unplugged.
#      Always read-only. "noload" keeps ext4 from replaying the journal, which
#      a plain read-only mount would still write to the disk after a power cut.
#      Internal disks (SATA, NVMe) and anything in /etc/fstab are never touched.
#   2  Claude Code Remote Control, one service per project folder under
#      ~/projects, started at boot and shown in the app as thunder-<project>.
#      They are user services: they run as the normal user, never as root, and
#      another project is added without sudo.
#      Whoever can sign in to that user's Claude account can then work on this
#      machine with that user's rights. Skip it with --no-remote-control.
#
# Usage:
#   sudo ./setup_thunder.sh                      # install both, for PiCameraArray
#   sudo ./setup_thunder.sh --no-remote-control  # only the SSD auto-mount
#        ./setup_thunder.sh --add-project NAME   # also serve ~/projects/NAME
#        ./setup_thunder.sh --remove-project NAME
#        ./setup_thunder.sh --status             # what is installed and running
#   sudo ./setup_thunder.sh --uninstall          # remove everything again
#
# Running it again is safe. No sudo rule is added.
# =============================================================================
set -euo pipefail

HELPER=/usr/local/sbin/picam-ssd-mount
RULE=/etc/udev/rules.d/99-picam-ssd.rules
SSD_UNIT=/etc/systemd/system/picam-ssd@.service
OLD_RC_UNIT=/etc/systemd/system/picam-claude.service   # first version of this script
RC_NAME="claude-rc@.service"

die() { echo "setup_thunder: $*" >&2; exit 1; }

# ------------------------------------------------------------ file contents --
emit_helper() { cat <<'HELPER_EOF'
#!/bin/bash
# picam-ssd-mount mount|umount <sdXN> - installed by setup_thunder.sh, run by
# picam-ssd@.service. Mounts a USB ext4 partition read-only.
set -euo pipefail
PATH=/usr/sbin:/usr/bin:/sbin:/bin
action="${1:-}"; name="${2:-}"
[[ "$name" =~ ^sd[a-z]+[0-9]+$ ]] || { echo "refusing device name '$name'" >&2; exit 2; }
dev="/dev/$name"; mnt="/mnt/picam_ssd_$name"

case "$action" in
mount)
    [[ -b "$dev" ]] || { echo "$dev is not a block device" >&2; exit 1; }
    [[ "$(udevadm info -q path -n "$dev")" == */usb[0-9]*/* ]] ||
        { echo "$dev is not on USB - leaving it alone" >&2; exit 1; }
    [[ "$(blkid -p -s TYPE -o value "$dev")" == ext4 ]] ||
        { echo "$dev is not ext4 - leaving it alone" >&2; exit 1; }
    while read -r src; do       # fstab may name it by UUID or by a /dev/disk link
        if [[ "$(realpath -m "$src")" == "$dev" ]]; then
            echo "$dev is in /etc/fstab - leaving it alone"; exit 0
        fi
    done < <(findmnt --fstab -n --evaluate -o SOURCE || true)
    if at="$(findmnt -n -o TARGET --source "$dev")"; then
        echo "$dev is already mounted on $at - leaving it as it is"; exit 0
    fi
    mkdir -p "$mnt"
    if mountpoint -q "$mnt"; then echo "$mnt is in use by another disk" >&2; exit 1; fi
    if [[ "$(dumpe2fs -h "$dev" 2>/dev/null)" == *needs_recovery* ]]; then
        echo "WARNING: $dev was not unmounted cleanly; the newest files may be missing or damaged"
    fi
    mount -t ext4 -o ro,noload,nosuid,nodev,noexec "$dev" "$mnt"
    echo "mounted $dev read-only on $mnt"
    ;;
umount)
    if mountpoint -q "$mnt"; then
        # Read-only, so nothing can be lost; -l covers a disk already pulled out.
        umount "$mnt" || umount -l "$mnt"
        echo "released $mnt"
    fi
    if [[ -d "$mnt" ]]; then rmdir "$mnt" || true; fi
    ;;
*)  echo "usage: $0 mount|umount sdXN" >&2; exit 2 ;;
esac
HELPER_EOF
}

# SUBSYSTEMS walks up the parents: ID_BUS is "scsi" for UAS enclosures.
emit_rule() { cat <<'RULE_EOF'
# Installed by setup_thunder.sh: mount USB ext4 partitions read-only.
ACTION!="remove", SUBSYSTEM=="block", ENV{DEVTYPE}=="partition", KERNEL=="sd*[0-9]", SUBSYSTEMS=="usb", ENV{ID_FS_TYPE}=="ext4", TAG+="systemd", ENV{SYSTEMD_WANTS}+="picam-ssd@%k.service"
RULE_EOF
}

emit_ssd_unit() { cat <<UNIT_EOF
[Unit]
Description=PiCameraArray capture SSD %I (read-only)
BindsTo=dev-%i.device
After=dev-%i.device local-fs.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=$HELPER mount %I
ExecStop=$HELPER umount %I
UNIT_EOF
}

# %h and %i are filled in by systemd: home directory and project name.
emit_rc_unit() { cat <<UNIT_EOF
[Unit]
Description=Claude Code Remote Control (%i)
StartLimitIntervalSec=0

[Service]
WorkingDirectory=%h/projects/%i
Environment=PATH=%h/.local/bin:/usr/local/bin:/usr/bin:/bin
ExecStart=$1 remote-control --name thunder-%i
Restart=always
RestartSec=60

[Install]
WantedBy=default.target
UNIT_EOF
}

# ----------------------------------------- one user's Remote Control services --
# These run as the normal user, not as root.
user_systemctl() {
    XDG_RUNTIME_DIR="/run/user/$(id -u)" systemctl --user "$@"
}

check_project() {
    [[ "$1" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ ]] || die "project name '$1' has unsupported characters"
    [[ -d "$HOME/projects/$1" ]] || die "$HOME/projects/$1 does not exist"
}

add_project() {
    local claude unit="$HOME/.config/systemd/user/$RC_NAME"
    check_project "$1"
    claude="$(PATH="$HOME/.local/bin:$PATH" command -v claude)" || die "claude is not installed for $USER"
    [[ "$(loginctl show-user "$USER" -p Linger --value 2>/dev/null)" == yes ]] ||
        die "run 'sudo $0' once first (services would stop at logout)"
    mkdir -p "${unit%/*}"
    emit_rc_unit "$claude" > "$unit"
    user_systemctl daemon-reload
    user_systemctl enable "claude-rc@$1.service"
    user_systemctl start "claude-rc@$1.service"      # not restart: keeps open sessions
    sleep 5
    echo "claude-rc@$1: $(user_systemctl is-active "claude-rc@$1.service" || true)"
    if ! "$claude" auth status >/dev/null 2>&1; then
        echo "Claude Code is not signed in yet. Without sudo, run:  claude auth login"
    fi
    echo "If it does not stay active, open the folder once and accept the trust question:"
    echo "    cd ~/projects/$1 && claude"
    echo "The service retries every minute by itself."
}

usb_ext4_partitions() {
    local n
    for n in $(lsblk -rno NAME,FSTYPE | awk '$2 == "ext4" && $1 ~ /^sd[a-z]+[0-9]+$/ {print $1}'); do
        if [[ "$(udevadm info -q path -n "/dev/$n")" == */usb[0-9]*/* ]]; then echo "$n"; fi
    done
}

status() {
    local f n
    for f in "$HELPER" "$RULE" "$SSD_UNIT"; do
        if [[ -e "$f" ]]; then echo "installed  $f"; else echo "missing    $f"; fi
    done
    for n in $(usb_ext4_partitions); do
        echo "USB SSD    /dev/$n -> $(findmnt -n -o TARGET,OPTIONS --source "/dev/$n" || echo 'not mounted')"
    done
    echo "Remote Control:"
    user_systemctl list-units --all --plain --no-legend 'claude-rc@*' || true
    if [[ -e "$OLD_RC_UNIT" ]]; then echo "old service picam-claude is still installed; run this script with sudo"; fi
}

# ---------------------------------------------------------------- arguments --
ACTION=install; WITH_RC=1; PROJECT=PiCameraArray
while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-remote-control) WITH_RC=0; shift ;;
        --add-project)    ACTION=add;    PROJECT="${2:?--add-project needs a name}"; shift 2 ;;
        --remove-project) ACTION=remove; PROJECT="${2:?--remove-project needs a name}"; shift 2 ;;
        --status)    ACTION=status; shift ;;
        --uninstall) ACTION=uninstall; shift ;;
        -h|--help)   sed -n '2,30p' "$0"; exit 0 ;;
        *) die "unknown option: $1" ;;
    esac
done

if [[ $ACTION == add || $ACTION == remove ]]; then
    [[ $EUID -ne 0 ]] || die "run --$ACTION-project without sudo"
    if [[ $ACTION == add ]]; then add_project "$PROJECT"
    else user_systemctl disable --now "claude-rc@$PROJECT.service"; fi
    exit 0
fi
if [[ $ACTION == status ]]; then status; exit 0; fi
[[ $EUID -eq 0 ]] || die "run it with sudo"

# Run a command as the user who called sudo, with that user's own systemd.
as_user() { sudo -u "$RUN_USER" -H XDG_RUNTIME_DIR="/run/user/$(id -u "$RUN_USER")" "$@"; }
RUN_USER="${SUDO_USER:-}"
[[ -n "$RUN_USER" && "$RUN_USER" != root ]] || die "start it with sudo from the normal user"

if [[ $ACTION == uninstall ]]; then
    systemctl disable --now picam-claude.service 2>/dev/null || true
    for u in $(as_user systemctl --user list-units --all --plain --no-legend 'claude-rc@*' | awk '{print $1}'); do
        as_user systemctl --user disable --now "$u" || true
    done
    as_user bash -c 'rm -f "$HOME/.config/systemd/user/$1"; systemctl --user daemon-reload' _ "$RC_NAME" || true
    rm -f "$RULE"; udevadm control --reload
    systemctl stop 'picam-ssd@*.service' || true
    rm -f "$SSD_UNIT" "$OLD_RC_UNIT" "$HELPER"
    systemctl daemon-reload
    echo "removed. Lingering stays on for $RUN_USER; to undo: loginctl disable-linger $RUN_USER"; exit 0
fi

# ------------------------------------------------------------------ install --
if (( WITH_RC )); then      # check first, so a failure changes nothing
    as_user bash -lc 'command -v claude' >/dev/null || die "claude is not installed for $RUN_USER"
    as_user bash -c '[[ -d "$HOME/projects/$1" ]]' _ "$PROJECT" || die "no ~/projects/$PROJECT for $RUN_USER"
fi

T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
emit_helper > "$T/helper"; emit_rule > "$T/rule"; emit_ssd_unit > "$T/ssd"
install -m 755 -o root -g root "$T/helper" "$HELPER"
install -m 644 -o root -g root "$T/ssd" "$SSD_UNIT"
install -m 644 -o root -g root "$T/rule" "$RULE"
if [[ -e "$OLD_RC_UNIT" ]]; then
    systemctl disable --now picam-claude.service || true
    rm -f "$OLD_RC_UNIT"
fi
systemctl daemon-reload
udevadm control --reload

# The rule acts on the next plug-in; disks that are attached now start here.
# One that is mounted already is left alone, as it may be in use.
for n in $(usb_ext4_partitions); do
    if findmnt -n --source "/dev/$n" >/dev/null; then continue; fi
    systemctl restart "picam-ssd@$n.service" ||
        { echo "could not mount /dev/$n:"; journalctl -u "picam-ssd@$n.service" -n 5 --no-pager; }
done

if (( WITH_RC )); then
    loginctl enable-linger "$RUN_USER"
    for _ in {1..20}; do        # the user's systemd needs a moment to come up
        if [[ -S "/run/user/$(id -u "$RUN_USER")/bus" ]]; then break; fi
        sleep 0.5
    done
    as_user bash "$(realpath "$0")" --add-project "$PROJECT"
fi
echo; as_user bash "$(realpath "$0")" --status
