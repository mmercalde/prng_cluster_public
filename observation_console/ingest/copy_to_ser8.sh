#!/usr/bin/env bash
# Observation Console O2, lane T, item T2 (s157c): copy the observation cache to SER8 and verify it there.
#
# Copies ONLY the extractor's output (records/**, cache_manifest.json, cache_manifest.json.sha256,
# SHA256SUMS) and the practice records (practice/**, import_practice.py) into <dest>.incoming, verifies every sha256 on the destination, then swaps it into place with
# copy_receipt.json (copied_at) beside it. The previous cache is kept as <dest>.prev.
# The console never sees a half-copied cache. Nothing is written into a record (its hash stays fixed).
# <dest>/live belongs to the metric receiver: it stays in the cache in use and is never deleted. The steps at the
# destination are in cache_swap.sh, which also says what happens after an interrupted copy.
# One copy at a time (s275a): one process at the destination holds a lock from before the first file arrives until the
# new cache is in place and verified. A second copy, undo or dry run is refused meanwhile. The lock ends with the copy,
# also when the copy is killed; there is no lock file.
#
# Usage:
#   copy_to_ser8.sh [--src DIR] [--host SSH_ALIAS] [--dest NAME] [--dry-run]
#   copy_to_ser8.sh --local-dest /abs/path/NAME [--src DIR]   # local test: same steps, no ssh
#
# The source is also read the way the console reads a cache (serve.py, same checks). A source in which the
# console would show no record is refused before anything is copied, with the command that rebuilds it.
# A dry run makes the same checks as a copy and changes nothing at the destination.
#
# Defaults: --src ~/tfm_observation_build (contract build area), --host rser8 (the SER8 alias in
# ~/.ssh/config), --dest tfm_observation_cache (relative to the remote home: ~/tfm_observation_cache).
# Needs on both ends: bash, sha256sum, find, rsync, flock; on this end also python3 (standard library only).
# Never run by an agent against SER8; the lead runs it.
set -euo pipefail

unset CDPATH                                             # a relative cd must not go anywhere else
SELF="$(readlink -f -- "${BASH_SOURCE[0]}")"             # the file itself, also when started through a link
CONSOLE="$(dirname -- "$(dirname -- "$SELF")")"
SWAP="$CONSOLE/ingest/cache_swap.sh"
SRC="${HOME}/tfm_observation_build"
HOST="rser8"
DEST="tfm_observation_cache"
LOCAL_DEST=""
DRY=0

while [ $# -gt 0 ]; do
  case "$1" in
    --src) SRC="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --dest) DEST="$2"; shift 2 ;;
    --local-dest) LOCAL_DEST="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    *) echo "copy_to_ser8: unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [ -n "$LOCAL_DEST" ]; then
  case "$LOCAL_DEST" in /*) ;; *) echo "copy_to_ser8: --local-dest must be absolute" >&2; exit 2 ;; esac
  BASE="$(dirname "$LOCAL_DEST")"
  DEST="$(basename "$LOCAL_DEST")"
fi
# cache_swap.sh removes "$DEST.prev": a plain name only.
if ! [[ "$DEST" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
  echo "copy_to_ser8: refused destination name: '$DEST'" >&2; exit 2
fi
if ! [[ "$HOST" =~ ^[A-Za-z0-9][A-Za-z0-9_.@-]*$ ]]; then
  echo "copy_to_ser8: refused host: '$HOST'" >&2; exit 2
fi

# Runs a command at the destination, in the destination base folder (remote: the home folder).
at_dest() {
  if [ -n "$LOCAL_DEST" ]; then
    (cd "$BASE" && bash -c "$1")
  else
    ssh -o BatchMode=yes "$HOST" "cd && $1"
  fi
}

# cache_swap.sh at the destination, sent as text so that nothing has to be installed there.
swap_at_dest() {
  at_dest "bash -c '$(sed "s/'/'\\\\''/g" "$SWAP")' cache_swap $*"
}

# 1. The source must verify before anything is copied.
rebuild_hint() {
  echo "copy_to_ser8: nothing was copied. Rebuild the source from the repository root on VM101 (this replaces the" >&2
  echo "records in $SRC), then copy again:" >&2
  echo "  python3 observation_console/ingest/extract_step5.py --manifest logs/o2_inputs/STEP5_EXPERIMENTS_SHA256SUMS.txt --out $(printf %q "$SRC") --replace" >&2
}
for f in SHA256SUMS cache_manifest.json cache_manifest.json.sha256; do
  [ -f "$SRC/$f" ] || { echo "copy_to_ser8: $SRC/$f missing" >&2; rebuild_hint; exit 1; }
done
echo "== source check: $SRC"
bash "$SWAP" verify "$SRC" source
# The hashes can agree on records the console no longer accepts (an older contract version, for example), so
# the console's own loader says how many it would show.
python3 -I -B - "$CONSOLE" "$SRC" <<'PY' || { rebuild_hint; exit 1; }
import collections
import os
import sys
sys.path.insert(0, sys.argv[1])
import serve
serve.O2_CACHE_DIR = os.path.abspath(sys.argv[2])
st = serve.o2_load_cache()
shown, left_out = len(st["listing"]), st["excluded"]
print("the console would show %d records and leave out %d" % (shown, len(left_out)), flush=True)
for reason, n in collections.Counter(e["reason"] for e in left_out).most_common(5):
    print("  left out, %d: %s" % (n, reason), file=sys.stderr)
if not shown:
    sys.exit("copy_to_ser8: refused: the console would show no record from %s%s"
             % (sys.argv[2], " (%s)" % st["error"] if st["error"] else ""))
PY

# What would be copied is put together here first and gets the destination's own checks, so a dry run and a copy
# give the same verdict. The copy is then made from these checked bytes.
RSYNC_FILTER=(--include='/records/' --include='/records/**' --include='/cache_manifest.json'
              --include='/cache_manifest.json.sha256' --include='/SHA256SUMS'
              --include='/practice/' --include='/practice/**' --exclude='*')
STAGE="$(mktemp -d)"
trap 'rm -rf -- "$STAGE"' EXIT
rsync -a "${RSYNC_FILTER[@]}" "$SRC/" "$STAGE/cache/"
bash "$SWAP" verify "$STAGE/cache" || { echo "copy_to_ser8: nothing was copied from $SRC" >&2; exit 1; }
MAN_SHA="$(sha256sum < "$STAGE/cache/cache_manifest.json" | cut -d' ' -f1)"

RSYNC=(rsync -a --checksum --timeout=300)               # a dead connection ends the copy, and with it the lock
if [ -n "$LOCAL_DEST" ]; then
  TARGET="$BASE/$DEST.incoming/"
else
  TARGET="$HOST:$DEST.incoming/"
  RSYNC+=(-e "ssh -o BatchMode=yes")
fi

if [ "$DRY" -eq 1 ]; then
  echo "== dry run: rsync -n to $TARGET"
  swap_at_dest check "$DEST"
  "${RSYNC[@]}" -n -i "$STAGE/cache/" "$TARGET"
  echo "== dry run: would verify $DEST.incoming at the destination, swap it to $DEST (old kept as $DEST.prev,"
  echo "   $DEST/live stays in $DEST) with a new copy_receipt.json, and verify $DEST again"
  exit 0
fi

# 2. One process at the destination holds the lock and does its steps in order (cache_swap.sh, "session"): it empties
# <dest>.incoming (nothing left there reaches the new cache, s161t finding 10), says "ready" and waits for the order
# to swap. When this script ends without giving it, also by kill -9, its input closes, and it stops without swapping.
# rsync gets descriptor 7 too: as long as an orphaned rsync runs, the input stays open and the lock is held.
echo "== copy to $TARGET"
mkfifo "$STAGE/to" "$STAGE/from"
exec 7<>"$STAGE/to"
swap_at_dest session "$DEST" <"$STAGE/to" >"$STAGE/from" 7>&- &
SESSION=$!
exec 8<"$STAGE/from"
end_session() { exec 7>&-; wait "$SESSION" || true; exit 1; }
READY=0
while IFS= read -r line <&8; do
  if [ "$line" = ready ]; then READY=1; break; fi
  printf '%s\n' "$line"
done
[ "$READY" -eq 1 ] || end_session
"${RSYNC[@]}" "$STAGE/cache/" "$TARGET" 8<&- || { echo "copy_to_ser8: the files could not be copied" >&2; end_session; }

# 3. The order to swap. The session verifies at the destination (the copied set must be the source's: same
# cache_manifest.json sha256), swaps, and verifies the new cache, all under the same lock.
echo "== verify at destination, swap, verify again: $DEST"
echo "swap $MAN_SHA $(hostname)" >&7
exec 7>&-
cat <&8
wait "$SESSION"
echo "== done"
