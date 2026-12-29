#!/usr/bin/env python3
"""Documents set 5 (l236a): hold the open rows that name M1, M2 or a track against a commit. Reads only.
Usage: python3 -I check_rows_l236a.py [LIST] [--head SHA]
For each row that is not counted DONE or SUPERSEDED by count_rows_l236a.py and says OPEN, NOT BUILT, RUNNING or
"being built" and names M1, M2 or a track: every hash in backticks is asked of git (`git cat-file -t`, and whether it
is an ancestor of the head); every path in backticks is asked whether it is in the head's tree. It prints one line per
row with what it found; a person reads the flagged rows (a hash that is not a commit here, a commit not on the head, a
path not in the tree)."""
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import count_rows_l236a as C  # noqa: E402

args = [a for a in sys.argv[1:]]
head = "HEAD"
if "--head" in args:
    head = args[args.index("--head") + 1]
    del args[args.index("--head"):args.index("--head") + 2]
path = args[0] if args else "docs/TODO_CONSOLIDATED.md"
lines = open(path, encoding="utf-8").read().split("\n")
OPENSAY = re.compile(r"(?<![\w-])(OPEN|NOT BUILT|RUNNING|BEING BUILT)(?![\w-])|being built|\bnot built\b|\brunning\b")
TAG = re.compile(r"\bM1\b|\bM2\b|\[track [A-D]")
HASH = re.compile(r"`([0-9a-f]{7,40})`")
PATH = re.compile(r"`((?:[\w.-]+/)*[\w.-]+\.(?:py|json|sh|md|conf|txt|service|timer))(?::[\d, -]+)?`")
memo = {}


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True)


def hash_state(h):
    if h not in memo:
        t = git("cat-file", "-t", h).stdout.strip()
        if t != "commit":
            memo[h] = t or "none"
        else:
            memo[h] = "main" if git("merge-base", "--is-ancestor", h, head).returncode == 0 else "commit-not-on-head"
    return memo[h]


tree = set(git("ls-tree", "-r", "--name-only", head).stdout.split("\n"))
base = {p.rsplit("/", 1)[-1] for p in tree}
n_rows = 0
for lab, n, name, col, why, key in C.rows_of("\n".join(lines)):
    line = lines[n - 1]
    if col in ("DONE", "SUPERSEDED") or not (OPENSAY.search(line) and TAG.search(line)):
        continue
    n_rows += 1
    hs = sorted(set(HASH.findall(line)))
    bad_h = [f"{h}={hash_state(h)}" for h in hs if hash_state(h) != "main"]
    ps = sorted(set(PATH.findall(line)))
    missing = [p for p in ps if p not in tree and ("/" in p or p not in base)]
    tags = sorted(set(re.findall(r"\bM[12]\b|track [A-DX]", line)))
    print(f"{n}\t{name[:48]}\t{col}\t{','.join(tags)}\thashes {len(hs)} not-main [{' '.join(bad_h)}]\tpaths {len(ps)} "
          f"missing [{' '.join(missing[:6])}]")
print(f"rows held against {head}: {n_rows}")
