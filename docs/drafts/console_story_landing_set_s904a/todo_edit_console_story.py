#!/usr/bin/env python3
"""The to-do edit of the run's story on the console (s904a): dated notes in rows B111 and B128, a new top line. No new row.

Usage: python3 -I todo_edit_console_story.py IN OUT [--date YYYY-MM-DD] [--prev HASH] [--final]
It reads docs/TODO_CONSOLIDATED.md as IN and writes OUT. It finds its places by anchors, not by line numbers, and stops
without writing when a row is missing, stands twice or does not read as expected. Without its options the marks @DATE@ and
@HASH_PREV@ stay in the text; --final refuses to write while a mark is left. HASH_PREV is the landing before this one:
every "this commit" that it left in the top line and in the table rows gets that hash. Standard library only.
The frame is todo_edit_console_history.py's (s902a).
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

SET = "docs/drafts/console_story_landing_set_s904a/"
HISTORY = "docs/drafts/console_history_landing_set_s902a/READY_console_history_land.md"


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


# 2. The two rows; the training history on the page must be beneath.
note_first("B111", [HISTORY], (
    f"[{a.date} (s904a): the run's story LANDED this commit. On `/training`, for a practice run: what Chapter 13 answered in each cycle and why, what WATCHER "
    "decided, what each retrain led to and with which winner, Chapter 14's later verdict with its own time, the finished searches of Steps 1, 2 and 5, "
    "CatBoost's whole curve, and Chapter 13's answers on the front page. A training's history is loaded when its fold is opened. What is missing is named. It only "
    "reads. Built by l234a, read by l235a (BREAK 3, all closed). It shows with the next ordinary import on VM101 and the copy to SER8, which needs the new code. "
    "**Still OPEN:** a look with all 300 cycles; the contract page's sentence on the searches, CatBoost's curve and the front page; comparison, then replay. "
    f"Record `{SET}READY_console_story_land.md`]"))
note_first("B128", [HISTORY], (
    f"[{a.date} (s904a): the page loads a training's history only when its fold is opened, and shows Chapter 14's later verdict beside the training's own, "
    f"LANDED this commit (row B111). What is open in (c) stays as the next note says. Record `{SET}READY_console_story_land.md`]"))

# 3. The top line.
top_text = (
    f"**Brought current {a.date} at this commit** by the lead: rows B111 and B128 noted, the run's story on the console LANDED (owner 2026-12-26). On `/training` a "
    "person reads what was decided in a practice run, when and why. It only reads. Built by Claude (l234a), read by l235a (BREAK 3, all closed). "
    f"Record `{SET}READY_console_story_land.md`. {hashes}No other row changes. Section 1 counts not recomputed."
)
lines[top:top] = [top_text, ""]
text = "\n".join(lines)
marks = sorted(set(re.findall(r"@(?:DATE|HASH_\w+)@", text)))
if a.final and marks:
    stop(f"open marks: {', '.join(marks)}")
with open(a.out, "x", encoding="utf-8") as fh:
    fh.write(text)
print(f"written: {a.out}; hash filled in for: {', '.join(filled) or 'nothing'}; open marks: {', '.join(marks) or 'none'}")
