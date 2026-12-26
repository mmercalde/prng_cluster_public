#!/usr/bin/env bash
# Observation Console O2 (s266a, s275a): the steps that change the console cache at the destination. Used by
# copy_to_ser8.sh and by the pull block and the undo line of the SER8 runbook, so there is one set of rules.
#
# Run in the folder that holds the cache (on SER8: the home folder). NAME is the cache folder's plain name.
#   cache_swap.sh check NAME                         say whether a copy may start; changes nothing
#   cache_swap.sh begin NAME                         finish what an interrupted run left, then empty NAME.incoming
#   cache_swap.sh swap NAME MANIFEST_SHA256 HOST     verify NAME.incoming and put it in place (old: NAME.prev)
#   cache_swap.sh undo NAME                          put NAME.prev back in place of NAME
#   cache_swap.sh session NAME                       a whole copy in one process, for copy_to_ser8.sh: "begin", print
#                                                    "ready", wait for the line "swap MANIFEST_SHA256 HOST", swap, verify
#   cache_swap.sh verify FOLDER [source]             hashes, count, size; without "source" also: nothing else in it
#
# NAME/live belongs to the Proxmox metric receiver. No command here deletes or copies a live/ folder. It is carried
# from the old cache to the new one by renames on one file system; a running receiver holds its folder open and
# keeps writing. After a cut between two renames, live/ is in NAME or in NAME.next, never in NAME.prev, and the next
# "begin" or "undo" puts it back. Where that is not safe, the command stops and says what to do. A live/ that is a link
# or holds one is refused: a rename would move the link and not the data.
#
# One copy at a time (s275a). The lock is on the folder itself (flock), so there is no lock file. It is held by the
# open file descriptor 9 and ends when the last process that has it ends, also after kill -9. A caller that opens
# descriptor 9 on this folder around several commands ("( begin && rsync ... && swap ... ) 9<.") holds the lock from the
# first to the last of them, rsync included. "session" does the same in one process. Files that arrive are written to
# NAME.incoming only. "swap" makes its own copy of them, NAME.next, checks that and puts that in place, so a process
# that still writes to NAME.incoming cannot reach the cache in use.
# Needs: bash, sha256sum, find, flock, stat, /proc and GNU cp and mv.
set -euo pipefail
unset CDPATH

MAX_BYTES=$((100 * 1024 * 1024))   # contract rule 7
ORDER_WAIT=3600                    # seconds "session" waits for its files before it gives up and frees the lock

stop() { echo "cache_swap: $*" >&2; exit 1; }
AGAIN="Nothing was deleted. Run the same command again: it goes on from here, or says what to do."
has() { [ -e "$1" ] || [ -L "$1" ]; }

verify() {   # FOLDER [source]; runs in a subshell. live/ is the receiver's and is not looked at.
  (
    cd -- "$1" || exit 1
    sha256sum -c --strict --quiet SHA256SUMS || exit 1
    sha256sum -c --strict --quiet cache_manifest.json.sha256 || exit 1
    listed=$(grep -c "  records/" SHA256SUMS || true)
    present=$(find records -type f | wc -l)
    [ "$listed" -eq "$present" ] || stop "records present $present, listed $listed"
    [ -z "$(find . -path ./live -prune -o -type l -print)" ] || stop "symlink in cache"
    if has practice; then    # l191a: finished records of practice runs, on their own list (import_practice.py)
      (cd practice && sha256sum -c --strict --quiet SHA256SUMS) || exit 1
      [ "$(find practice -type f | wc -l)" -eq "$(($(wc -l < practice/SHA256SUMS) + 1))" ] ||
        stop "practice/ holds a file that is not on its list. Run the import again"
    fi
    if [ "${2:-}" != source ]; then
      extra=$(find . -path ./live -prune -o -mindepth 1 ! -type d ! -path "./records/*/*.json" ! -path ./SHA256SUMS \
        ! -path "./practice/*/*.json" ! -path ./practice/SHA256SUMS ! -path ./practice/SOURCES_SHA256SUMS.txt \
        ! -path ./cache_manifest.json ! -path ./cache_manifest.json.sha256 ! -path ./copy_receipt.json -print 2>/dev/null)
      [ -z "$extra" ] || stop "unexpected files in cache: ${extra:0:500}"
      nested=$(find records -mindepth 3)
      if has practice; then nested+="$(find practice -mindepth 3)"; fi
      [ -z "$nested" ] || stop "unexpected nesting under records or practice: ${nested:0:500}"
    fi
    bytes=$(find . \( -path ./live -o -path ./copy_receipt.json \) -prune -o -type f -printf '%s\n' | awk '{n += $1} END {printf "%d", n}')
    [ "$bytes" -le "$MAX_BYTES" ] || stop "cache $bytes bytes over limit"
    echo "verified $present records, $bytes bytes in $1"
  )
}

# Looks at the folders and stops where going on could lose live data. Changes nothing. Sets BACK (the cache is missing
# and NAME.prev is the one to put back) and LIVE_BACK (empty, or the folder in which live/ waits after a cut).
look() {
  local f live link
  BACK=0 LIVE_BACK=""
  for f in "$N" "$N.prev" "$N.incoming" "$N.next"; do
    if has "$f" && { [ -L "$f" ] || [ ! -d "$f" ]; }; then stop "$PWD/$f is not a plain folder. Nothing was changed."; fi
    has "$f/live" || continue
    link="$(find "$f/live" -type l -print -quit 2>/dev/null || true)"
    [ -z "$link" ] || stop "$PWD/$link is a link. The receiver's data must be in a real folder, $PWD/$N/live, or a copy" \
      "could lose it. Nothing was changed, and no folder may be deleted by hand. Stop the receiver, put the folder the" \
      "link points to in the place of the link, then run this again."
  done
  live="$N/live"
  if ! has "$N" && has "$N.prev"; then BACK=1; live="$N.prev/live"; fi
  for f in "$N.next" "$N.incoming"; do
    has "$f/live" || continue
    has "$N" || [ "$BACK" -eq 1 ] || stop "the receiver's data is in $PWD/$f/live and there is no cache to" \
      "put it back into. Nothing was deleted. Run: mkdir $PWD/$N && mv $PWD/$f/live $PWD/$N/live"
    if has "$live" || [ -n "$LIVE_BACK" ]; then
      has "$live" || live="$LIVE_BACK/live"
      stop "the receiver's data is in two places, $PWD/$live and $PWD/$f/live. Nothing was" \
        "deleted. Stop the receiver, move every file into $PWD/$live (for a day file that is in both, add one to the" \
        "other, do not overwrite), remove the empty $PWD/$f/live, then run this again."
    fi
    LIVE_BACK="$f"
  done
  if [ "$BACK" -eq 0 ] && has "$N.prev/live"; then
    if has "$N/live" || [ -n "$LIVE_BACK" ]; then
      stop "$PWD/$N.prev/live holds receiver data, and so does the cache. $N.prev is not removed while it does." \
        "Stop the receiver, move every file into the cache's live folder (for a day file that is in both, add one to" \
        "the other, do not overwrite), remove the empty $PWD/$N.prev/live, then run this again."
    fi
    stop "$PWD/$N.prev/live holds receiver data. $N.prev is not removed while it does." \
      "Run: mv $PWD/$N.prev/live $PWD/$N/live    and then run this again."
  fi
  # A rename is only a rename on one file system; anything else would copy and delete.
  if has "$live" && [ "$(stat -c %d -- "$live")" != "$(stat -c %d .)" ]; then
    stop "$PWD/$live is on another disk than $PWD, so it cannot be carried over by a rename. Nothing was changed."
  fi
}

# Back to a whole cache after an interrupted swap or undo.
put_back() {
  look
  if [ "$BACK" -eq 1 ]; then
    mv -T -- "$N.prev" "$N" || stop "$N.prev could not be put back as $N. $AGAIN"
    echo "put back: $N.prev is $N again"
  fi
  if [ -n "$LIVE_BACK" ]; then
    mv -T -- "$LIVE_BACK/live" "$N/live" || stop "$LIVE_BACK/live could not be put back into $N. $AGAIN"
    echo "put back: $N/live"
  fi
}

drop() {   # the only rm -rf in this file
  ! has "$1/live" || stop "$PWD/$1/live holds receiver data; $1 is not removed"
  rm -rf -- "$1"
}

swap_steps() {
  if has "$N"; then
    if has "$N/live"; then mv -T -- "$N/live" "$N.next/live" || return 1; fi
    mv -T -- "$N" "$N.prev" || return 1
  fi
  mv -T -- "$N.next" "$N" || return 1
}

# A receiver that starts between two renames makes a new live/ in the old cache. Say so; never delete it.
late_data() {
  ! has "$N.prev/live" || stop "the new cache is in place, but the receiver started during the swap and wrote to" \
    "$PWD/$N.prev/live. $AGAIN"
}

# Held until the last process that has descriptor 9 ends. A descriptor 9 the caller opened on this folder is used as it
# is: the lock then stays with the caller after this command ends.
lock() {
  [ /proc/self/fd/9 -ef . ] || exec 9<.
  flock -n 9 || stop "another copy or undo is working on $PWD/$N right now. Nothing was changed. Wait for it, then run" \
    "this again. The lock ends by itself with that run, also if it was killed; there is no lock file to delete. If none" \
    "should be running, look for what is left of one: pgrep -af 'cache_swap|rsync'"
}

begin_copy() {
  put_back
  drop "$N.next"
  drop "$N.incoming"
  mkdir -- "$N.incoming"
}

swap_in() {   # MANIFEST_SHA256 HOST
  local want="$1" from="$2" got
  [[ "$want" =~ ^[0-9a-f]{64}$ ]] || stop "refused manifest fingerprint: '$want'"
  [[ "$from" =~ ^[A-Za-z0-9_.-]+$ ]] || stop "refused source host name: '$from'"
  look
  [ "$BACK$LIVE_BACK" = 0 ] || stop "$PWD/$N changed during the copy. Nothing was swapped. Run the copy again."
  drop "$N.next"
  cp -r --no-preserve=mode -- "$N.incoming" "$N.next"
  verify "$N.next"
  got="$(sha256sum < "$N.next/cache_manifest.json" | cut -d' ' -f1)"
  [ "$got" = "$want" ] || stop "destination cache_manifest.json sha256 $got != source $want"
  # The receipt goes in before the swap (copied_at lives here, never in a record).
  printf '{"copied_at": "%s", "source_host": "%s", "cache_manifest_sha256": "%s"}\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$from" "$want" > "$N.next/copy_receipt.json"
  drop "$N.incoming"
  drop "$N.prev"
  if ! swap_steps; then
    echo "cache_swap: the swap failed; putting the old cache back" >&2
    put_back
    exit 1
  fi
  late_data
}

CMD="${1:-}"
if [ "$CMD" = verify ]; then verify "$2" "${3:-}"; exit; fi
N="${2:-}"
[[ "$N" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "cache_swap: refused cache name: '$N'" >&2; exit 2; }
lock
if [ "$CMD" = check ]; then
  look
  [ "$BACK" -eq 0 ] || echo "an interrupted swap was found: $N.prev would be put back as $N first"
  [ -z "$LIVE_BACK" ] || echo "an interrupted swap was found: $LIVE_BACK/live would be put back into $N first"
  exit 0
fi

case "$CMD" in
  begin) begin_copy ;;
  swap) swap_in "${3:-}" "${4:-unknown}" ;;
  session)
    begin_copy
    echo ready
    WORD="" WANT="" FROM=""
    read -r -t "$ORDER_WAIT" WORD WANT FROM || true
    [ "$WORD" = swap ] || stop "the copy ended before all its files were here. Nothing was swapped. Run the copy again."
    swap_in "$WANT" "$FROM"
    verify "$N"
    echo "receipt: $(cat "$N/copy_receipt.json")"
    ;;
  undo)
    look
    WAS_CUT=$BACK
    put_back
    if [ "$WAS_CUT" -eq 0 ]; then
      has "$N.prev" || stop "there is no $PWD/$N.prev to go back to"
      verify "$N.prev" || stop "$PWD/$N.prev is not a whole cache; $N was left as it is"
      drop "$N.next"
      mv -T -- "$N" "$N.next"
      put_back
    fi
    drop "$N.next"
    drop "$N.incoming"
    echo "undone: $N is the earlier cache"
    ;;
  *) echo "cache_swap: unknown command: '$CMD'" >&2; exit 2 ;;
esac
