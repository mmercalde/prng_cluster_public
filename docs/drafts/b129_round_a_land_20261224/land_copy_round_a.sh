set -euo pipefail
# Loop-back round A: copy the landing files from the landing tree into main's working tree (s760a, 2026-12-24).
# CLAUDE.md proof routine item 6: set -euo pipefail first; full typed paths; stop on an empty path, `/` or
# /home/michael itself; no cd before a copy; the list and its size are read first (--list); the size is checked after (--copy).
# Usage:  bash <this file> --list     prints every file to be copied and the total size; copies nothing
#         bash <this file> --copy     copies, then checks the total size
SRC=/home/michael/tfm_worktrees/b129-round-a-land-20261224
DST=/home/michael/distributed_prng_analysis
LIST=/home/michael/tfm_worktrees/b129-round-a-land-20261224/docs/drafts/b129_round_a_land_20261224/landing_paths.txt
for p in "$SRC" "$DST" "$LIST"; do
  if [ -z "$p" ] || [ "$p" = "/" ] || [ "$p" = "/home/michael" ] || [ "$p" = "/home/michael/" ]; then
    echo "STOP: refused path '$p'"; exit 1
  fi
done
[ "$SRC" != "$DST" ] || { echo "STOP: source and target are the same"; exit 1; }
[ -f "$LIST" ] || { echo "STOP: no list at $LIST"; exit 1; }
total=0; n=0
while IFS= read -r f; do
  [ -n "$f" ] || continue
  case "$f" in /*|*..*) echo "STOP: path in the list is not a plain relative path: $f"; exit 1;; esac
  [ -f "$SRC/$f" ] || { echo "STOP: missing in the landing tree: $SRC/$f"; exit 1; }
  s=$(stat -c %s "$SRC/$f"); total=$((total + s)); n=$((n + 1))
  [ "${1:-}" = "--list" ] && printf '%10d  %s\n' "$s" "$f"
done < "$LIST"
echo "files: $n  bytes: $total"
case "${1:-}" in
  --list) exit 0 ;;
  --copy) ;;
  *) echo "STOP: give --list or --copy"; exit 1 ;;
esac
while IFS= read -r f; do
  [ -n "$f" ] || continue
  mkdir -p "$(dirname "$DST/$f")"
  cp -p "$SRC/$f" "$DST/$f"
done < "$LIST"
after=0
while IFS= read -r f; do
  [ -n "$f" ] || continue
  after=$((after + $(stat -c %s "$DST/$f")))
done < "$LIST"
echo "copied bytes: $after"
[ "$after" = "$total" ] || { echo "STOP: size after the copy differs ($after, expected $total)"; exit 1; }
echo "size check: OK"
