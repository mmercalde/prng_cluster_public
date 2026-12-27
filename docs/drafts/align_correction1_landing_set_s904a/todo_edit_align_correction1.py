#!/usr/bin/env python3
"""The to-do edit of correction 1 of the training alignment (s904a): a dated note at the end of the status of rows B203 and B235, a new top line. No new row.

Usage: python3 -I todo_edit_align_correction1.py IN OUT [--date YYYY-MM-DD] [--prev HASH] [--beta "BETA'S ANSWER, SHORT"] [--final]
It reads docs/TODO_CONSOLIDATED.md as IN and writes OUT. It finds its places by anchors, not by line numbers, and stops
without writing when a row is missing, stands twice or does not read as expected. Without its options the marks @DATE@,
@HASH_PREV@ and @BETA@ stay in the text; --final refuses to write while a mark is left. HASH_PREV is the landing before this one:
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
ap.add_argument("--beta", default="@BETA@")
ap.add_argument("--final", action="store_true")
a = ap.parse_args()

SET = "docs/drafts/align_correction1_landing_set_s904a/"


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


def note_last(row, inside, text):
    """Put a dated note at the end of the status cell of the one row: behind documents set 4's notes when they are there."""
    found = [i for i, line in enumerate(lines) if line.startswith(f"| {row} / ") and inside in line]
    if len(found) != 1:
        stop(f"row {row}: {len(found)} places, want 1")
    cells = lines[found[0]].split(" | ")
    if len(cells) != 4 or not cells[2].endswith("]"):
        stop(f"row {row} is not built as it was")
    cells[2] += " " + text
    lines[found[0]] = " | ".join(cells)


# 2. The two rows.
if not a.beta.strip() or "|" in a.beta or "\n" in a.beta or "this commit" in a.beta:
    stop("--beta is empty, or holds a bar, a line break or the words 'this commit'")
note_last("B203", "walk-forward gate's first case", (
    f"[{a.date} (s904a): correction 1 LANDED this commit: a walk-forward vote is counted against the draw it was made for, whatever order the file stores a "
    "date in (`scripts/diagnostics/e2e_vote_harness.py`, `scripts/diagnostics/e2e_grader.py`, `agents/retrain_check.py`); an edge inside a date that is stored "
    "evening first is refused. Made-up draws: 0 of 991 votes against another draw, before it 756 of 991. Built by s899a, attacked by s903a (BREAK 1, a test's old "
    f"naming, closed). Beta: {a.beta}. The gate's own switch stays off and its first real case has not run; Run H is not counted again. Limits: the order rule lies in "
    f"`pool_contract.py`, outside the grader's own sum; `utils/step1_screen.py` still joins by row and stays off. Record `{SET}READY_align_correction1_land.md`]"))
note_last("B235", "M1 item 26", (
    f"[{a.date} (s904a): correction 1 LANDED this commit (row B203): the vote program itself now names each vote by its draw's place in time, and this row's check "
    "expects that name; the same votes for the same draws as before. The figures of the second practice run's retrains and the 300-draw records stay as they are. "
    f"**Still OPEN:** the alignment of 53 of the 89 inputs (19 compare an output with a draw, 34 more are made from the same outputs) and of the training target, and Chapter 4's S1. Record `{SET}READY_align_correction1_land.md`]"))

# 3. The top line.
top_text = (
    f"**Brought current {a.date} at this commit** by the lead: rows B203 and B235 noted, correction 1 of the training alignment LANDED (owner 2026-12-26). The "
    "walk-forward check now counts each vote against the draw it was made for. Diagnostic programs only; the gate's switch stays off. Built by Claude (s899a), "
    f"attacked by s903a, Beta: {a.beta}. Record `{SET}READY_align_correction1_land.md`. {hashes}No other row changes. Section 1 counts not recomputed."
)
lines[top:top] = [top_text, ""]
text = "\n".join(lines)
marks = sorted(set(re.findall(r"@(?:DATE|HASH_\w+|BETA)@", text)))
if a.final and marks:
    stop(f"open marks: {', '.join(marks)}")
with open(a.out, "x", encoding="utf-8") as fh:
    fh.write(text)
print(f"written: {a.out}; hash filled in for: {', '.join(filled) or 'nothing'}; open marks: {', '.join(marks) or 'none'}")
