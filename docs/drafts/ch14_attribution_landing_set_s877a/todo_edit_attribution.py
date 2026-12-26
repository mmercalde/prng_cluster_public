#!/usr/bin/env python3
"""The to-do edit of the attribution report's landing (s870a, s875a, s877a): notes in the attribution row (P0-C) and in row B8, a new top line. No new row.

Usage: python3 -I todo_edit_attribution.py IN OUT [--date YYYY-MM-DD] [--prev HASH] [--console HASH] [--final]
It reads docs/TODO_CONSOLIDATED.md as IN and writes OUT. It finds its places by anchors, not by line
numbers, and stops without writing when an anchor is missing or stands twice. Without --date, --prev
and --console the marks @DATE@, @HASH_PREV@ and @HASH_CONSOLE@ stay in the text; --final refuses to write while a mark is left.
HASH_PREV is the landing before this one: every "this commit" that it left in the top line and in the
table rows gets that hash. It works behind item 27 and behind the whole row. Standard library only.
HASH_CONSOLE is the landing of the console's set l216a. That set lands first: while row B111 does not name its
record, or names another landing hash than --console, this script stops.
The frame is todo_edit_i4.py's (s854a) and todo_edit_console.py's (s868a).
"""
import argparse
import re
import sys

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("source")
ap.add_argument("out")
ap.add_argument("--date", default="@DATE@")
ap.add_argument("--prev", default="@HASH_PREV@")
ap.add_argument("--console", default="@HASH_CONSOLE@")
ap.add_argument("--final", action="store_true")
a = ap.parse_args()

SET = "docs/drafts/ch14_attribution_landing_set_s877a/"
CONSOLE = "docs/drafts/console_practice_view_l216a/console_practice_view_landing_set_l216a/READY_console_practice_view.md"


def stop(why):
    sys.exit(f"STOP, nothing written: {why}")


lines = open(a.source, encoding="utf-8").read().split("\n")
if any(SET in line for line in lines):
    stop("this edit is already in the list")
if a.prev != "@HASH_PREV@" and not re.fullmatch(r"[0-9a-f]{7,40}", a.prev):
    stop("--prev is not a commit hash")
if a.console != "@HASH_CONSOLE@" and not re.fullmatch(r"[0-9a-f]{7,40}", a.console):
    stop("--console is not a commit hash")
if a.date != "@DATE@" and not re.fullmatch(r"\d{4}-\d\d-\d\d", a.date):
    stop("--date is not YYYY-MM-DD")

# 1. The landing before this one: its hash in the top line and in the rows it left open.
top = next((i for i, line in enumerate(lines[:30]) if line.startswith("**Brought current ")), None)
if top is None:
    stop("no 'Brought current' line in the first 30 lines")
filled = []
if " at this commit**" in lines[top]:
    lines[top] = lines[top].replace(" at this commit**", f" at `{a.prev}`**", 1)
    filled.append("the line below")
for i, line in enumerate(lines):
    if line.startswith("|") and re.search(r"\bthis commit\b", line):
        lines[i] = re.sub(r"\bthis commit\b", f"`{a.prev}`", line)
        m = re.match(r"\| *([A-Z]?\d+) */", line)
        filled.append(m.group(1) if m else f"line {i + 1}")
hashes = f"Landing hash `{a.prev}` filled in for {', '.join(filled)}. " if filled else ""

# The console's set must be on main already: its note in row B111, with its landing hash.
shown = [line for line in lines if line.startswith("| B111 / ") and CONSOLE in line]
if len(shown) != 1:
    stop("row B111 does not name the console's set l216a: it lands before this one")
landed = re.search(r"LANDED `([0-9a-f]{7,40})` as one set", shown[0])
if landed and a.console != "@HASH_CONSOLE@" and not (
        landed.group(1).startswith(a.console) or a.console.startswith(landed.group(1))):
    stop(f"--console is {a.console}, but row B111 says the console's set landed as {landed.group(1)}")


def note_first(what, match, cell, text):
    """Put a dated note in front of the newest one in the given cell of the one row that matches."""
    found = [i for i, line in enumerate(lines) if match(line)]
    if len(found) != 1:
        stop(f"{what}: {len(found)} places, want 1")
    cells = lines[found[0]][2:].split(" | ", cell + 1)
    if len(cells) <= cell or not cells[cell].startswith("["):
        stop(f"{what}: cell {cell + 1} does not begin with a dated note")
    cells[cell] = text + " " + cells[cell]
    lines[found[0]] = "| " + " | ".join(cells)


# 2. The two rows.
note_first("the attribution row (P0-C)",
           lambda line: line.startswith("| [") and "] Attribution activation P0-C: " in line, 0, (
    f"[{a.date} (s870a): the attribution report in the learning loop, LANDED this commit, **on in practice workspaces**. Every finished "
    "practice cycle that sealed a pool starts `scripts/diagnostics/loop_attribution.py`, which calls the attribution cycle (LL-8) unchanged "
    "and leaves in `loop_runs/<cycle>/attribution/` each survivor's seed, rank and signed share of each feature, and the model's checkpoint "
    "sum. It only watches: pools, grades, decisions and steps were the same with it on, off, failing and too slow "
    "(`tests/test_loop_attribution.py`). It cannot start on real draws. Setting `loop_attribution` in `watcher_policies.json`. Built by "
    "l200a, read by l202a (BREAK 0, GAP 1, NIT 3), corrected by l204a. It does not go through Chapter 13, so the four gaps named in the next "
    "note stay as they are. The Observation Console shows these records on `/training` since "
    f"`{a.console}` (row B111), once a run's records are imported and copied by hand: for a chosen draw each survivor's rank, seed and largest signed shares, all inputs in "
    "order, and hits against misses. **Still OPEN:** the canonical loader as the default on real draws (row B8), a report on real draws. "
    f"Record `{SET}READY_attribution_land.md`]"))
note_first("row B8", lambda line: line.startswith("| B8 / "), 2, (
    f"[{a.date} (s870a): the attribution report of practice cycles, LANDED this commit, loads the model with the canonical loader "
    "(`models/inference_bundle.py`): its feature order and its normalization, checked against the sealed ranking in each cycle. This row "
    f"stays OPEN: the default of `--c13-model-loader` is still `legacy`, also on real draws. Record `{SET}READY_attribution_land.md`]"))

# 3. The top line.
top_text = (
    f"**Brought current {a.date} at this commit** by the lead: the attribution row (P0-C) and row B8 noted, the attribution report in the "
    "learning loop LANDED, on in practice workspaces (owner 2026-12-25, 6:20 PM). Every finished practice cycle that sealed a pool now "
    "explains its own model: each survivor's seed, rank and signed share of each feature, kept in the cycle's own folder. It only watches, "
    "and it cannot start on real draws. `agents/watcher_loop.py`, `scripts/diagnostics/loop_attribution.py`, `watcher_policies.json` and three "
    f"test files (LL-8's own gate now allows this one program to import it, l219a). Built by Claude (l200a, l204a), read by l202a (BREAK 0). Record `{SET}READY_attribution_land.md`. Still open: the canonical "
    "loader as the default on real draws (row B8). The Observation Console shows these records on `/training`, after an import by hand, since "
    f"`{a.console}` (row B111). "
    f"{hashes}No other row changes. Section 1 counts not recomputed."
)
lines[top:top] = [top_text, ""]
text = "\n".join(lines)
marks = sorted(set(re.findall(r"@(?:DATE|HASH_\w+)@", text)))
if a.final and marks:
    stop(f"open marks: {', '.join(marks)}")
with open(a.out, "x", encoding="utf-8") as fh:
    fh.write(text)
print(f"written: {a.out}; hash filled in for: {', '.join(filled) or 'nothing'}; open marks: {', '.join(marks) or 'none'}")
