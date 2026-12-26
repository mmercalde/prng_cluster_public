#!/bin/bash
# M1 item 8 part A, by the owner's hand on VM101: the 2-hourly state backup waits while a draw is unreleased.
#   bash item8a_backup.sh look      changes nothing: shows whether the change fits
#   bash item8a_backup.sh install   puts it in; the old file stays beside it
#   bash item8a_backup.sh undo      puts the old file back
set -euo pipefail
E=/home/michael/tfm_inbox/vm/lead_20261224/for_owner/item8a
F=/home/michael/bin/tfm_state_backup.sh
OLD=/home/michael/bin/tfm_state_backup.sh.before_item8a
NEW=/home/michael/bin/tfm_state_backup.sh.new_item8a
[ "$(hostname)" = zeus-ubuntu-vm ] || { echo "STOP: this is not VM101"; exit 1; }
[ -f "$F" ] && [ ! -L "$F" ] || { echo "STOP: $F is not a plain file"; exit 1; }
if systemctl is-active --quiet tfm-state-backup.service || systemctl --user is-active --quiet tfm-state-backup.service; then echo "STOP: a backup runs now; try again when it has ended"; exit 1; fi
case "${1:-}" in
look|install)
  (cd "$E" && sha256sum -c --quiet SUMS)
  python3 -I - "$E/installed_masked.sh" "$F" <<'P'
import sys
a, b = (open(p, "rb").read().splitlines() for p in sys.argv[1:])
bad = [i for i, (x, y) in enumerate(zip(a, b), 1) if x != y and i not in (23, 24, 80)]
if len(a) != len(b) or bad:
    sys.exit(f"STOP: the installed file is not the one this change was made for ({len(b)} lines, other lines: {bad[:5]})")
P
  T=$(mktemp -d /tmp/item8a.XXXXXX)
  cp -p "$F" "$T/tfm_state_backup.sh"
  patch --quiet --fuzz=0 "$T/tfm_state_backup.sh" < "$E/tfm_state_backup.diff"
  bash -n "$T/tfm_state_backup.sh"
  if [ "$1" = look ]; then rm -r "$T"; echo "LOOK OK: the change fits, nothing was changed"; exit 0; fi
  [ ! -e "$OLD" ] || { rm -r "$T"; echo "STOP: $OLD is there already"; exit 1; }
  cp -p "$F" "$OLD"
  cmp "$F" "$OLD"
  cp -p "$T/tfm_state_backup.sh" "$NEW"
  cmp "$T/tfm_state_backup.sh" "$NEW"
  mv "$NEW" "$F"
  rm -r "$T"
  echo "old file kept: $(sha256sum "$OLD")"
  echo "INSTALLED: $(sha256sum "$F")" ;;
undo)
  [ -f "$OLD" ] || { echo "STOP: no old file at $OLD"; exit 1; }
  cp -p "$OLD" "$NEW"
  cmp "$OLD" "$NEW"
  mv "$NEW" "$F"
  echo "UNDONE: $(sha256sum "$F")" ;;
*) echo "look, install or undo"; exit 1 ;;
esac
