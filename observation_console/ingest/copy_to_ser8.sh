#!/usr/bin/env bash
# Observation Console O2, lane T, item T2 (s157c): copy the observation cache to SER8 and verify it there.
#
# Copies ONLY the extractor's output (records/**, cache_manifest.json, cache_manifest.json.sha256,
# SHA256SUMS) into <dest>.incoming, verifies every sha256 on the destination, then swaps it into place
# (the previous cache is kept as <dest>.prev) and writes copy_receipt.json (copied_at) next to it.
# The console never sees a half-copied cache. Nothing is written into a record (its hash stays fixed).
#
# Usage:
#   copy_to_ser8.sh [--src DIR] [--host SSH_ALIAS] [--dest NAME] [--dry-run]
#   copy_to_ser8.sh --local-dest /abs/path/NAME [--src DIR]   # local test: same steps, no ssh
#
# Defaults: --src ~/tfm_observation_build (contract build area), --host rser8 (the SER8 alias in
# ~/.ssh/config), --dest tfm_observation_cache (relative to the remote home: ~/tfm_observation_cache).
# Needs on both ends: bash, sha256sum, find, rsync. Never run by an agent against SER8; the lead runs it.
set -euo pipefail

SRC="${HOME}/tfm_observation_build"
HOST="rser8"
DEST="tfm_observation_cache"
LOCAL_DEST=""
DRY=0
MAX_BYTES=$((100 * 1024 * 1024))   # contract rule 7

while [ $# -gt 0 ]; do
  case "$1" in
    --src) SRC="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --dest) DEST="$2"; shift 2 ;;
    --local-dest) LOCAL_DEST="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
    *) echo "copy_to_ser8: unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [ -n "$LOCAL_DEST" ]; then
  case "$LOCAL_DEST" in /*) ;; *) echo "copy_to_ser8: --local-dest must be absolute" >&2; exit 2 ;; esac
  BASE="$(dirname "$LOCAL_DEST")"
  DEST="$(basename "$LOCAL_DEST")"
fi
# DEST is used in rm -rf "$DEST.prev": a plain name only.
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

VERIFY='set -e
cd "$1"
sha256sum -c --strict --quiet SHA256SUMS
sha256sum -c --strict --quiet cache_manifest.json.sha256
listed=$(grep -c "  records/" SHA256SUMS || true)
present=$(find records -type f | wc -l)
[ "$listed" -eq "$present" ] || { echo "records present $present, listed $listed" >&2; exit 1; }
[ -z "$(find . -type l)" ] || { echo "symlink in cache" >&2; exit 1; }
if [ "${2:-}" = destination ]; then
extra=$(find . -mindepth 1 ! -type d ! -path "./records/*/*.json" ! -name SHA256SUMS ! -name cache_manifest.json ! -name cache_manifest.json.sha256 ! -name copy_receipt.json | head -5)
[ -z "$extra" ] || { echo "unexpected files in cache: $extra" >&2; exit 1; }
nested=$(find records -mindepth 3 | head -5)
[ -z "$nested" ] || { echo "unexpected nesting under records: $nested" >&2; exit 1; }
fi
bytes=$(du -sb . | cut -f1)
[ "$bytes" -le '"$MAX_BYTES"' ] || { echo "cache $bytes bytes over limit" >&2; exit 1; }
echo "verified $present records, $bytes bytes in $1"'

# 1. The source must verify before anything is copied.
for f in SHA256SUMS cache_manifest.json cache_manifest.json.sha256; do
  [ -f "$SRC/$f" ] || { echo "copy_to_ser8: $SRC/$f missing (run extract_step5.py first)" >&2; exit 1; }
done
echo "== source check: $SRC"
bash -c "$VERIFY" verify "$SRC"
MAN_SHA="$(cut -d' ' -f1 "$SRC/cache_manifest.json.sha256")"

RSYNC_FILTER=(--include='/records/' --include='/records/**' --include='/cache_manifest.json'
              --include='/cache_manifest.json.sha256' --include='/SHA256SUMS' --exclude='*')
if [ -n "$LOCAL_DEST" ]; then
  TARGET="$BASE/$DEST.incoming/"
else
  TARGET="$HOST:$DEST.incoming/"
fi

if [ "$DRY" -eq 1 ]; then
  echo "== dry run: rsync -n to $TARGET"
  if [ -n "$LOCAL_DEST" ]; then
    rsync -a -n -i --delete --checksum "${RSYNC_FILTER[@]}" "$SRC/" "$TARGET"
  else
    rsync -a -n -i --delete --checksum -e "ssh -o BatchMode=yes" "${RSYNC_FILTER[@]}" "$SRC/" "$TARGET"
  fi
  echo "== dry run: would verify $DEST.incoming at the destination, swap it to $DEST (old kept as $DEST.prev),"
  echo "   write $DEST/copy_receipt.json and verify $DEST again"
  exit 0
fi

# 2. Copy into <dest>.incoming.
echo "== copy to $TARGET"
# s161t (attack finding 10): start from an empty .incoming so nothing left there reaches the live cache.
at_dest "rm -rf '$DEST.incoming' && mkdir -p '$DEST.incoming'"
if [ -n "$LOCAL_DEST" ]; then
  rsync -a --delete --delete-excluded --checksum "${RSYNC_FILTER[@]}" "$SRC/" "$TARGET"
else
  rsync -a --delete --delete-excluded --checksum -e "ssh -o BatchMode=yes" "${RSYNC_FILTER[@]}" "$SRC/" "$TARGET"
fi

# 3. Verify on the destination before the swap.
echo "== verify at destination: $DEST.incoming"
at_dest "bash -c '$(printf "%s" "$VERIFY" | sed "s/'/'\\\\''/g")' verify '$DEST.incoming' destination"
# The copied set must be the source's set, not only self-consistent: same cache_manifest.json sha256.
DEST_MAN_SHA="$(at_dest "sha256sum '$DEST.incoming/cache_manifest.json'" | cut -d' ' -f1)"
if [ "$DEST_MAN_SHA" != "$MAN_SHA" ]; then
  echo "copy_to_ser8: destination cache_manifest.json sha256 $DEST_MAN_SHA != source $MAN_SHA" >&2; exit 1
fi

# 4. Swap and write the copy receipt (copied_at lives here, never in a record).
COPIED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
SRC_HOST="$(hostname)"
at_dest "rm -rf '$DEST.prev' && { [ ! -e '$DEST' ] || mv '$DEST' '$DEST.prev'; } && mv '$DEST.incoming' '$DEST' && printf '{\"copied_at\": \"%s\", \"source_host\": \"%s\", \"cache_manifest_sha256\": \"%s\"}\n' '$COPIED_AT' '$SRC_HOST' '$MAN_SHA' > '$DEST/copy_receipt.json'"

# 5. Verify the swapped cache.
echo "== verify at destination: $DEST"
at_dest "bash -c '$(printf "%s" "$VERIFY" | sed "s/'/'\\\\''/g")' verify '$DEST' destination"
echo "== done: copied_at $COPIED_AT, cache_manifest sha256 $MAN_SHA"
