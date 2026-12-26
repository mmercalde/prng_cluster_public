#!/usr/bin/env python3
"""The to-do edit of the console's landing (s868a): notes in rows B111, B112 and B118, a new top line. No new row.

Usage: python3 -I todo_edit_console.py IN OUT [--date YYYY-MM-DD] [--prev HASH] [--final]
It reads docs/TODO_CONSOLIDATED.md as IN and writes OUT. It finds its places by anchors, not by line
numbers, and stops without writing when an anchor is missing or stands twice. Without --date and --prev
the marks @DATE@ and @HASH_PREV@ stay in the text; --final refuses to write while a mark is left.
HASH_PREV is the landing before this one: every "this commit" that it left in the top line and in the
table rows gets that hash. It works on main 53f2404 alone and behind documents set 2 (s861a).
Standard library only. The frame is todo_edit_i4.py's (s854a).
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

SET = "docs/drafts/m1_console_landing_set_s868a/"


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


def note_first(number, text):
    """Put a dated note in front of the newest one in the third cell."""
    found = [i for i, line in enumerate(lines) if line.startswith(f"| {number} / ")]
    if len(found) != 1:
        stop(f"row {number}: {len(found)} places, want 1")
    cells = lines[found[0]].split(" | ", 2)
    if len(cells) != 3 or not cells[2].startswith("["):
        stop(f"row {number}: the third cell does not begin with a dated note")
    lines[found[0]] = " | ".join(cells[:2] + [text + " " + cells[2]])


# 2. The three rows.
note_first("B111", (
    f"[{a.date} (s868a): the console takes a practice experiment while it runs, LANDED this commit. New "
    "`observation_console/ingest/import_practice.py` reads finished records only and never writes to the run. On `/training`: the "
    "first training with its four families (scores, errors, the curves' saved last rounds, ten largest inputs, Chapter 14's verdict), "
    "WATCHER's finished retrains with new against live model, and the pools of 20, 100 and 300. What is missing is named, not shown "
    "as zero. The 44 older records stay. Built by l191a, attacked by l195a (BREAK 1, GAP 4), corrected by l198a; Beta reads it after "
    "the commit. It shows nothing before the first import on VM101 and the copy to SER8 "
    f"(`{SET}COPY_TO_SER8.md`). Still OPEN: comparison, then replay; the attribution report; the full curves (row B128 (c))]"))
note_first("B112", (
    f"[{a.date} (s868a): finished records of a running practice experiment can be imported after each training, LANDED this commit "
    "(row B111). By hand, one import and one copy each time; it does not watch the running program, so this phase stays OPEN]"))
note_first("B118", (
    f"[{a.date} (s868a): **(b)** LANDED this commit for practice draws (row B111): graded draws, hits, chance from the pool's "
    "different numbers, lift with its interval, and the odds, for each pool of 20, 100 and 300. Historical and live pools have their "
    "own places, \"no records imported\". The estimated chance reads \"Not yet calibrated\". **(c)**, the calibration, still OPEN]"))

top_text = (
    f"**Brought current {a.date} at this commit** by the lead: rows B111, B112 and B118 noted, the Observation Console's part for "
    "practice runs LANDED: it shows the finished trainings, WATCHER's retrains and the graded pools of a practice experiment while that "
    "experiment runs. It only reads, and it shows nothing before the first import. Built by Claude (l191a, l198a), attacked by l195a "
    f"(BREAK 1, fixed; GAP 4, three fixed, one a stated limit); Beta reads it after the commit. Record `{SET}READY_console_land.md`. "
    "Still open: the calibration (B118 (c)), the attribution report, the full curves (B128 (c)). "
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
