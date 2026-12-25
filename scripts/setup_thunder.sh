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
#   2  Claude Code Remote Control as a service, started at boot, in the
#      PiCameraArray folder and as the normal user, never as root.
#      Whoever can sign in to that user's Claude account can then work on this
#      machine with that user's rights. Skip it with --no-remote-control.
#
# Usage:
#   sudo ./setup_thunder.sh                      # install both
#   sudo ./setup_thunder.sh --no-remote-control  # only the SSD auto-mount
#   sudo ./setup_thunder.sh --repo DIR           # default ~/projects/PiCameraArray
#        ./setup_thunder.sh --status             # what is installed and mounted
#   sudo ./setup_thunder.sh --uninstall          # remove everything again
#
# Running it again is safe. No sudo rule is added.
# =============================================================================
set -euo pipefail

HELPER=/usr/local/sbin/picam-ssd-mount
RULE=/etc/udev/rules.d/99-picam-ssd.rules
SSD_UNIT=/etc/systemd/system/picam-ssd@.service
RC_UNIT=/etc/systemd/system/picam-claude.service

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

emit_rc_unit() { cat <<UNIT_EOF
[Unit]
Description=Claude Code Remote Control for PiCameraArray
Wants=network-online.target
After=network-online.target
RequiresMountsFor=$REPO
StartLimitIntervalSec=0

[Service]
User=$RUN_USER
WorkingDirectory=$REPO
Environment=PATH=$RUN_HOME/.local/bin:/usr/local/bin:/usr/bin:/bin
ExecStart=$CLAUDE remote-control --name thunder
Restart=always
RestartSec=60

[Install]
WantedBy=multi-user.target
UNIT_EOF
}

usb_ext4_partitions() {
    local n
    for n in $(lsblk -rno NAME,FSTYPE | awk '$2 == "ext4" && $1 ~ /^sd[a-z]+[0-9]+$/ {print $1}'); do
        if [[ "$(udevadm info -q path -n "/dev/$n")" == */usb[0-9]*/* ]]; then echo "$n"; fi
    done
}

status() {
    local f n
    for f in "$HELPER" "$RULE" "$SSD_UNIT" "$RC_UNIT"; do
        if [[ -e "$f" ]]; then echo "installed  $f"; else echo "missing    $f"; fi
    done
    for n in $(usb_ext4_partitions); do
        echo "USB SSD    /dev/$n -> $(findmnt -n -o TARGET,OPTIONS --source "/dev/$n" || echo 'not mounted')"
    done
    echo "Remote Control service: $(systemctl is-active picam-claude.service || true)"
}

# ---------------------------------------------------------------- arguments --
ACTION=install; WITH_RC=1; REPO=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-remote-control) WITH_RC=0; shift ;;
        --repo)      REPO="${2:?--repo needs a directory}"; shift 2 ;;
        --status)    ACTION=status; shift ;;
        --uninstall) ACTION=uninstall; shift ;;
        -h|--help)   sed -n '2,25p' "$0"; exit 0 ;;
        *) die "unknown option: $1" ;;
    esac
done

if [[ $ACTION == status ]]; then status; exit 0; fi
[[ $EUID -eq 0 ]] || die "run it with sudo"

if [[ $ACTION == uninstall ]]; then
    systemctl disable --now picam-claude.service 2>/dev/null || true
    rm -f "$RULE"; udevadm control --reload
    systemctl stop 'picam-ssd@*.service' || true
    rm -f "$SSD_UNIT" "$RC_UNIT" "$HELPER"
    systemctl daemon-reload
    echo "removed"; exit 0
fi

# ------------------------------------------------------------------ install --
if (( WITH_RC )); then      # check everything first, so a failure changes nothing
    RUN_USER="${SUDO_USER:-}"
    [[ -n "$RUN_USER" && "$RUN_USER" != root ]] || die "start it with sudo from the normal user"
    RUN_HOME="$(getent passwd "$RUN_USER" | cut -d: -f6)"
    REPO="$(realpath "${REPO:-$RUN_HOME/projects/PiCameraArray}")"
    [[ -d "$REPO/.git" ]] || die "$REPO is not a git checkout; pass --repo DIR"
    [[ "$REPO" != *[[:space:]%]* ]] || die "the path $REPO has a space or %"
    CLAUDE="$(sudo -u "$RUN_USER" -H bash -lc 'command -v claude')" || die "claude is not installed for $RUN_USER"
fi

T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
emit_helper > "$T/helper"; emit_rule > "$T/rule"; emit_ssd_unit > "$T/ssd"
install -m 755 -o root -g root "$T/helper" "$HELPER"
install -m 644 -o root -g root "$T/ssd" "$SSD_UNIT"
install -m 644 -o root -g root "$T/rule" "$RULE"
if (( WITH_RC )); then
    emit_rc_unit > "$T/rc"
    install -m 644 -o root -g root "$T/rc" "$RC_UNIT"
fi
systemctl daemon-reload
udevadm control --reload

# The rule acts on the next plug-in; disks that are attached now start here.
for n in $(usb_ext4_partitions); do
    systemctl restart "picam-ssd@$n.service" ||
        { echo "could not mount /dev/$n:"; journalctl -u "picam-ssd@$n.service" -n 5 --no-pager; }
done

if (( WITH_RC )); then
    systemctl enable picam-claude.service
    systemctl restart picam-claude.service
    if ! sudo -u "$RUN_USER" -H "$CLAUDE" auth status >/dev/null 2>&1; then
        echo
        echo "Claude Code is not signed in yet. As $RUN_USER (no sudo), run:"
        echo "    claude auth login"
        echo "The service retries every minute and connects by itself after that."
    fi
fi
echo; status
