#!/usr/bin/env python3
"""The to-do edit of the training history's landing (s889a): notes in row B128 (part c) and in row B111, a new top line. No new row.

Usage: python3 -I todo_edit_history.py IN OUT [--date YYYY-MM-DD] [--prev HASH] [--final]
It reads docs/TODO_CONSOLIDATED.md as IN and writes OUT. It finds its places by anchors, not by line
numbers, and stops without writing when a row is missing, stands twice or does not read as expected. Without
--date and --prev the marks @DATE@ and @HASH_PREV@ stay in the text; --final refuses to write while a mark is left.
HASH_PREV is the landing before this one: every "this commit" that it left in the top line and in the
table rows gets that hash. The console's set l216a lands first: while row B111 does not name its record, this
script stops. Standard library only. The frame is todo_edit_attribution.py's (s877a).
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

SET = "docs/drafts/b128c_landing_set_s889a/"
CONSOLE = "docs/drafts/console_practice_view_l216a/console_practice_view_landing_set_l216a/READY_console_practice_view.md"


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


# 2. The two rows.
note_first("B128", ["**(c), the full training curves for each round, is taken up**", "Being built, not landed. The other recordings of (c) stay OPEN"], (
    f"[{a.date} (s889a): **(c), the full training history, LANDED this commit: on in practice, off for real draws** (owner 2026-12-09, 8:46 AM; "
    "2026-12-19, with all of Beta's conditions; 2026-12-25, 9:46 PM). Switch `training_curves` of Step 5; the manifest ships it off, and "
    "WATCHER adds it to the retrains of a practice workspace. Every round's training and validation loss for all four families; for the neural "
    "net each layer's output gradients, weight and bias gradients, activations, norms and 32-bin weight counts for each epoch, at most 2 MiB, "
    "output gradients kept longest. A failed copy of a report does not stop a retrain, and an earlier training's report is not read "
    "as the new model's. The console's import takes the history in (row B111). Built by Claude (l206a, l214a, l219a, s876a, s882a), attacked by "
    "l211a; Beta X-B128C-CURVES R1 (Q1 and Q3 LIVE), corrected by s884a, read by s885a (BREAK 0), its one gap closed by s889a. "
    "**Still OPEN in (c):** the weights themselves for each epoch; the switch on real draws (the owner's separate yes); the page that draws "
    "the history; Beta's stricter checks on altered records (Q5, point 1; parked). "
    f"Record `{SET}READY_history_land.md`]"))
note_first("B111", [CONSOLE, "the full curves (row B128 (c))"], (
    f"[{a.date} (s889a): the full curves of a practice run come in with the same import, LANDED this commit (row B128 (c)): the first "
    "training's record and each retrain's hold the whole history of all four families, for trainings made with the switch on. A history that "
    "is too large is left out with its reason. **Still OPEN:** the page does not draw them yet; about 111 retrain records with full histories "
    "fill the cache of 100 MiB, and the copy to SER8 then stops; comparison, then replay. "
    f"Record `{SET}READY_history_land.md`]"))

# 3. The top line.
top_text = (
    f"**Brought current {a.date} at this commit** by the lead: rows B128 (c) and B111 noted, the full training history LANDED, on in practice, "
    "off for real draws (owner 2026-12-25, 9:46 PM). Each practice retrain now records every round of all four families and, for the neural "
    "net, what each layer did in each epoch; the console's import takes it in. Built by Claude, Beta X-B128C-CURVES R1 (two LIVE objections, "
    f"closed by s884a and s889a), read by s885a (BREAK 0). Record `{SET}READY_history_land.md`. {hashes}No other row changes. "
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
