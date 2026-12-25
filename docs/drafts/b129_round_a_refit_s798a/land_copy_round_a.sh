set -euo pipefail
# Loop-back round A: copy the landing files from the landing tree into main's working tree (s760a, 2026-12-24;
# brought up to date by s798a, 2026-12-24: the list is now this refit folder's landing_paths.txt, and every copied file
# is checked by sha256, source against target, after the copy).
# CLAUDE.md proof routine item 6: set -euo pipefail first; full typed paths; stop on an empty path, `/` or
# /home/michael itself; no cd before a copy; the list and its size are read first (--list); the size is checked after (--copy).
# Each source file is read once for its size and once for its sha256 before the copy; each target once for its size
# and once for its sha256 after the copy.
# Usage:  bash <this file> --list     prints every file to be copied, its size and sha256, and the total size; copies nothing
#         bash <this file> --copy     copies, then checks the total size and each file's sha256
SRC=/home/michael/tfm_worktrees/b129-round-a-land-20261224
DST=/home/michael/distributed_prng_analysis
LIST=/home/michael/tfm_worktrees/b129-round-a-land-20261224/docs/drafts/b129_round_a_refit_s798a/landing_paths.txt
for p in "$SRC" "$DST" "$LIST"; do
  if [ -z "$p" ] || [ "$p" = "/" ] || [ "$p" = "/home/michael" ] || [ "$p" = "/home/michael/" ]; then
    echo "STOP: refused path '$p'"; exit 1
  fi
done
[ "$SRC" != "$DST" ] || { echo "STOP: source and target are the same"; exit 1; }
[ -f "$LIST" ] || { echo "STOP: no list at $LIST"; exit 1; }
total=0; n=0
declare -A SUM
while IFS= read -r f; do
  [ -n "$f" ] || continue
  case "$f" in /*|*..*) echo "STOP: path in the list is not a plain relative path: $f"; exit 1;; esac
  [ -f "$SRC/$f" ] || { echo "STOP: missing in the landing tree: $SRC/$f"; exit 1; }
  s=$(stat -c %s "$SRC/$f"); total=$((total + s)); n=$((n + 1))
  SUM["$f"]=$(sha256sum "$SRC/$f" | cut -c1-64)
  [ "${1:-}" = "--list" ] && printf '%10d  %s  %s\n' "$s" "${SUM[$f]}" "$f"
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
after=0; bad=0
while IFS= read -r f; do
  [ -n "$f" ] || continue
  after=$((after + $(stat -c %s "$DST/$f")))
  t=$(sha256sum "$DST/$f" | cut -c1-64)
  [ "$t" = "${SUM[$f]}" ] || { echo "SUM DIFFERS: $f (target $t, source ${SUM[$f]})"; bad=$((bad + 1)); }
done < "$LIST"
echo "copied bytes: $after"
[ "$after" = "$total" ] || { echo "STOP: size after the copy differs ($after, expected $total)"; exit 1; }
echo "size check: OK"
[ "$bad" = 0 ] || { echo "STOP: $bad copied files differ from the landing tree by sha256"; exit 1; }
echo "sum check: OK ($n files)"
