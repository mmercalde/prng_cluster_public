#!/usr/bin/env python3
"""The to-do edit of the console's practice view (l216a): notes in the rows B111 and B112, a new top line. No new row.

Usage: python3 -I todo_edit_console_practice_view.py IN OUT [--date YYYY-MM-DD] [--prev HASH] [--final]
It reads docs/TODO_CONSOLIDATED.md as IN and writes OUT. It finds its places by anchors, not by line
numbers, and stops without writing when an anchor is missing or stands twice. Without --date and --prev
the marks @DATE@ and @HASH_PREV@ stay in the text; --final refuses to write while a mark is left.
HASH_PREV is the landing before this one: every "this commit" that it left in the top line and in the
table rows gets that hash. It needs no other package landed first. Standard library only.
The frame is that of todo_edit_attribution_view.py (l213a).
"""
import argparse
import re
import sys

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("source")
ap.add_argument("out")
ap.add_argument("--date", default="@DATE@")
ap.add_argument("--prev", default="@HASH_PREV@")
ap.add_argument("--final", action="store_true")
a = ap.parse_args()

SET = "docs/drafts/console_practice_view_l216a/console_practice_view_landing_set_l216a/"


def stop(why):
    sys.exit(f"STOP, nothing written: {why}")


lines = open(a.source, encoding="utf-8").read().split("\n")
if any(SET in line for line in lines):
    stop("this edit is already in the list")
if a.prev != "@HASH_PREV@" and not re.fullmatch(r"[0-9a-f]{7,40}", a.prev):
    stop("--prev is not a commit hash")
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
note_first("row B111", lambda line: line.startswith("| B111 / "), 2, (
    f"[{a.date} (l216a): the 000-999 map, the layer inspector and the attribution report for the finished records of a practice run, "
    "LANDED this commit as one set. On `/training` a person chooses a released draw and sees all numbers by rank with the sealed pool of "
    "20, 100 or 300 outlined; chooses a training and sees its neural net layer by layer; chooses a cycle and sees what its model leaned on. "
    "The ranking of all numbers is made only by `import_practice.py --rankings`, and is kept only if it begins with the sealed pools. An open "
    "draw is only named. It only reads. Built by l207a, l209a, l213a, joined by l216a; the attribution view was read by l212a (BREAK 0, "
    "GAP 4, all fixed). Attribution reads \"not recorded\" for a run whose settings do not hold `loop_attribution: practice`. "
    f"Still OPEN: comparison, then replay; the full curves (row B128 (c)). Record `{SET}READY_console_practice_view.md`]"))
note_first("row B112", lambda line: line.startswith("| B112 / "), 2, (
    f"[{a.date} (l216a): the released draws, the neural nets and the attribution records of a running practice experiment come in with the "
    "same import, LANDED this commit (row B111). By hand, one import and one copy each time; it does not watch the running program, so this "
    "phase stays OPEN]"))

# 3. The top line.
top_text = (
    f"**Brought current {a.date} at this commit** by the lead: rows B111 and B112 noted, the console's view of finished practice records "
    "LANDED (owner 2026-12-25, 6:20 PM, the attribution records, and 8:55 PM, the 000-999 map and the layer inspector). On `/training` a "
    "person chooses a draw or a training of a practice run and sees the numbers by rank, the inside of the neural net and what the model "
    f"leaned on. It only reads. Built by Claude (l207a, l209a, l213a, l216a). Record `{SET}READY_console_practice_view.md`. "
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
