#!/usr/bin/env python3
"""The to-do edit of M1 item 19 (s853a): notes in rows B176 and B129, a new top line.

Usage: python3 todo_edit_i19.py IN OUT [--date YYYY-MM-DD] [--prev HASH] [--final]
It reads docs/TODO_CONSOLIDATED.md as IN and writes OUT. It finds its places by anchors, not by line
numbers, and stops without writing when an anchor is missing or stands twice. Without --date and --prev
the marks @DATE@ and @HASH_PREV@ stay in the text; --final refuses to write while a mark is left.
HASH_PREV is the landing before this one: every "this commit" that it left in the top line and in the
table rows gets that hash. Standard library only.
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


def stop(why):
    sys.exit(f"STOP, nothing written: {why}")


def one(rows, what):
    if len(rows) != 1:
        stop(f"{what}: {len(rows)} places, want 1")
    return rows[0]


lines = open(a.source, encoding="utf-8").read().split("\n")
if any("m1_item19_landing_set_s853a" in line for line in lines):
    stop("this edit is already in the list")
if a.prev != "@HASH_PREV@" and not re.fullmatch(r"[0-9a-f]{7,40}", a.prev):
    stop("--prev is not a commit hash")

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
        m = re.match(r"\| *(B\d+)\b", line)
        filled.append(m.group(1) if m else f"line {i + 1}")
hashes = f"Landing hash `{a.prev}` filled in for {', '.join(filled)}. " if filled else ""


def row(number):
    return one([i for i, line in enumerate(lines) if re.match(rf"\| *{number} / ", line)], f"row {number}")


def note_first(number, text):
    """Put a dated note in front of the newest one in the third cell."""
    i = row(number)
    cells = lines[i].split(" | ", 2)
    if len(cells) != 3 or not cells[2].startswith("["):
        stop(f"row {number}: the third cell does not begin with a dated note")
    lines[i] = " | ".join(cells[:2] + [text + " " + cells[2]])


# 2. Row B176: the status words, then a dated note at the end of the third cell.
i = row("B176")
old = "OPEN; part 2 Package A LANDED `f6f5ec3`, the rest of part 2 not built (note of 2026-12-24 below)."
new = (f"part 2 Package A LANDED `f6f5ec3`, part 2's set-up command LANDED this commit (note of {a.date} below); OPEN: the rest "
       "of part 2.")
if lines[i].count(old) != 1:
    stop("row B176: the status words of 2026-12-24 are not there once")
cells = lines[i].replace(old, new).rsplit(" | ", 1)
if len(cells) != 2 or not cells[1].startswith("owner 2026-12-19"):
    stop("row B176: the last cell is not the owner's reference")
lines[i] = cells[0] + (
    f" [{a.date}, M1 item 19, the set-up command LANDED this commit: `scripts/outcome_known_setup.py` with "
    "`utils/outcome_known_setup_state.py` writes the ledger, the receipts file, the floor log and the ledger lock of a stream once, "
    "each with its header line, and records who, when, the revision and the four hashes in `predictions/outcome_known_setup.json`; "
    "without `--write` it only looks; a stopped set-up is finished by the next one. It refuses, and names the file, on every trace it knows of "
    "a seal, a grade or a first stage, also an owner notice, a loop cycle or a scraper report. K4 refuses a half or damaged set-up "
    "and starts without numpy. No switch: the owner runs the look, then `--write`, once on VM101, before the first real stage "
    "(`docs/drafts/m1_item19_setup_20261224/ACTIVATION.md`); this is a condition of item 16. It closes, of the list above, the "
    "command, its tests, K4's check of the set-up and the condition on headers written by hand (the command writes them). Built by "
    "Codex (cx-la19, cx-lc19, cx-ma19), attacked by Claude (l132a, on lc19: BREAK 4, all fixed; GAP 6, NIT 5); Gemini X-M1-ITEM19B "
    "R1 in Beta's place (2026-12-25 2:00 PM): Q2 to Q5 NO OBJECTION, Q1 OBJECTION (LIVE), true, closed by Claude s849a with 20 test "
    "cases; read by the lead, s849a not attacked. **Left:** the loop's binding, the sealer and the stage do not ask whether the "
    "set-up is whole (l132a GAP 1, GAP 6: item 16); after the set-up the scraper takes the backlog for closed (GAP 2, "
    "`utils/scraper_guards.py`); few readers notice later damage (GAP 3); K4's three stubs. Record "
    "`docs/drafts/m1_item19_landing_set_s853a/READY_i19_land.md`.] | ") + cells[1]

# 3. Row B129: the owner put this step on the activation checklist (2026-12-19 4:25 PM).
note_first("B129", (
    f"[{a.date} (s853a): on the activation checklist, as the owner said on 2026-12-19 4:25 PM: the one-time set-up of the stream's "
    "seal files, M1 item 19 (row B176), command LANDED this commit. The owner runs it once on VM101, before the first real stage; "
    "not yet run. Nothing else is added: no gate, wait or authority]"))

top_text = (
    f"**Brought current {a.date} at this commit** by the lead: rows B176 and B129 noted, M1 item 19 LANDED, the set-up command "
    "(`scripts/outcome_known_setup.py` writes the first lines of a real stream's seal files once, and refuses a stream that was ever "
    "sealed as long as a trace it knows is left; K4 refuses a half or damaged set-up). No switch: the owner runs the look and then "
    "`--write` once on VM101, before the first real stage; not yet run. Built by Codex (cx-la19, cx-lc19, cx-ma19), attacked by "
    "Claude (l132a: BREAK 4, all fixed), Gemini X-M1-ITEM19B R1 in Beta's place: Q2 to Q5 no objection, Q1 an objection called LIVE, "
    "true, closed by Claude s849a. Record `docs/drafts/m1_item19_landing_set_s853a/READY_i19_land.md`. "
    f"{hashes}No other row changes. Section 1 counts not recomputed."
)
lines[top:top] = [top_text, ""]
text = "\n".join(lines)
marks = sorted(set(re.findall(r"@(?:DATE|HASH_\w+)@", text)))
if a.final and marks:
    stop(f"open marks: {', '.join(marks)}")
with open(a.out, "w", encoding="utf-8") as fh:
    fh.write(text)
print(f"written: {a.out}; hash filled in for: {', '.join(filled) or 'nothing'}; open marks: {', '.join(marks) or 'none'}")
