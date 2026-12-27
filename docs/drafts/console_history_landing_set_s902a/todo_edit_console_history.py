#!/usr/bin/env python3
"""The to-do edit of the console's training history (s902a): dated notes in rows B111 and B128 (part c), a new top line. No new row.
The random control pools land first: while row B239 does not name their record, this script stops.

Usage: python3 -I todo_edit_console_history.py IN OUT [--date YYYY-MM-DD] [--prev HASH] [--final]
It reads docs/TODO_CONSOLIDATED.md as IN and writes OUT. It finds its places by anchors, not by line
numbers, and stops without writing when a row is missing, stands twice or does not read as expected. Without
--date and --prev the marks @DATE@ and @HASH_PREV@ stay in the text; --final refuses to write while a mark is left.
HASH_PREV is the landing before this one: every "this commit" that it left in the top line and in the table rows
gets that hash. Standard library only. The frame is todo_edit_history.py's (s889a).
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

SET = "docs/drafts/console_history_landing_set_s902a/"
CONTROL = "docs/drafts/random_control_landing_set_s902a/"
RECORDING = "docs/drafts/b128c_landing_set_s889a/READY_history_land.md"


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


def note_first(row, expected, text):
    """Put a dated note in front of the newest one in the third cell of the one row; the row must hold the expected words."""
    found = [i for i, line in enumerate(lines) if line.startswith(f"| {row} / ")]
    if len(found) != 1:
        stop(f"row {row}: {len(found)} places, want 1")
    for words in expected:
        if words not in lines[found[0]]:
            stop(f"row {row} does not read as expected: \"{words[:90]}\" is not in it")
    cells = lines[found[0]][2:].split(" | ", 3)
    if len(cells) < 3 or not cells[2].startswith("["):
        stop(f"row {row}: the third cell does not begin with a dated note")
    cells[2] = text + " " + cells[2]
    lines[found[0]] = "| " + " | ".join(cells)


# 2. The control pools are beneath; then the two rows.
if sum(line.startswith("| B239 / ") and CONTROL in line for line in lines) != 1:
    stop("row B239 does not stand there once with the record of the random control pools (they land first)")
note_first("B111", [RECORDING, "**Still OPEN:** the page does not draw them yet"], (
    f"[{a.date} (s902a): the page draws the full training history, LANDED this commit. On `/training`, in the fold of each family: every held "
    "round of all four families with the step the model kept; for the neural net each layer's figures and weight histograms, by choice. A gap is "
    "named and never drawn as zero; a training without the recording keeps its last ten rounds and says so. It only reads. Built by l232a, read by "
    "l233a (BREAK 0), its corrections taken in. SER8 needs the new page code. **Still OPEN:** the one reply of the server grows by about 1 MB with each "
    "training that has a neural net history; about 111 retrain records with full histories fill the cache; comparison, then replay. "
    f"Record `{SET}READY_console_history_land.md`]"))
note_first("B128", [RECORDING, "the page that draws the history"], (
    f"[{a.date} (s902a): **(c): the page that draws the history LANDED this commit** (row B111). **Still OPEN in (c):** the weights themselves for each "
    "epoch; the switch on real draws (the owner's separate yes); Beta's stricter checks on altered records (Q5, point 1; parked). "
    f"Record `{SET}READY_console_history_land.md`]"))

# 3. The top line.
top_text = (
    f"**Brought current {a.date} at this commit** by the lead: rows B111 and B128 (c) noted, the console's drawing of the full training history LANDED "
    "(owner 2026-12-26). On `/training` a person sees every held round of a practice training for all four families and, for the neural net, what each "
    f"layer did. Built by Claude (l232a), read by l233a (BREAK 0). Record `{SET}READY_console_history_land.md`. {hashes}No other row changes. "
    "Section 1 counts not recomputed."
)
lines[top:top] = [top_text, ""]
text = "\n".join(lines)
marks = sorted(set(re.findall(r"@(?:DATE|HASH_\w+)@", text)))
if a.final and marks:
    stop(f"open marks: {', '.join(marks)}")
with open(a.out, "x", encoding="utf-8") as fh:
    fh.write(text)
print(f"written: {a.out}; hash filled in for: {', '.join(filled) or 'nothing'}; open marks: {', '.join(marks) or 'none'}")
