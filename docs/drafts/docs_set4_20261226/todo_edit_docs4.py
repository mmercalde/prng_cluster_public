#!/usr/bin/env python3
"""The to-do edit of documents set 4 (finisher): the lead's five notes, one Build order line, a new top line. No new row.
Usage: python3 -I todo_edit_docs4.py IN OUT --prev HASH --date YYYY-MM-DD [--final]
The notes stand in todo_notes.md beside this file. Every anchor must be there exactly once, or nothing is written."""
import argparse
import re
import sys
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("source")
ap.add_argument("out")
ap.add_argument("--prev", required=True)
ap.add_argument("--date", required=True)
ap.add_argument("--final", action="store_true")
a = ap.parse_args()
SET = "docs/drafts/docs_set4_20261226/"
CHAT = "docs/exchange/from_beta/CHAT_BETA_MESSAGES_20261224.md"
AT = " at this commit**"


def stop(why):
    sys.exit(f"STOP, nothing written: {why}")


if not re.fullmatch(r"[0-9a-f]{7,40}", a.prev) or not re.fullmatch(r"\d{4}-\d\d-\d\d", a.date):
    stop("--prev or --date has the wrong form")
lines = Path(a.source).read_text(encoding="utf-8").split("\n")
if any(SET in line for line in lines):
    stop("this edit is already in the list")
notes = re.findall(r"(?m)^## (\d)\. .*\n(\[.*\])$", Path(__file__).with_name("todo_notes.md").read_text(encoding="utf-8"))
if [n for n, _ in notes] != list("12345") or any(" | " in t or "this commit" in t for _, t in notes):
    stop("todo_notes.md does not hold five notes of one line each")
notes = {int(n): t for n, t in notes}


def one(start, inside=""):
    found = [i for i, line in enumerate(lines) if line.startswith(start) and inside in line]
    if len(found) != 1:
        stop(f"{len(found)} lines start with {start!r} and hold {inside!r}, want 1")
    return found[0]


# 1. The landing before this one: its hash in its top line and in the rows it left open.
filled = []
still = [i for i, line in enumerate(lines) if line.startswith("**Brought current ") and AT in line]
if len(still) > 1:
    stop("more than one top line says 'at this commit'")
for i in still:
    lines[i] = lines[i].replace(AT, f" at `{a.prev}`**", 1)
    filled.append("the line below")
for i, line in enumerate(lines):
    if line.startswith("|") and re.search(r"\bthis commit\b", line):
        lines[i] = re.sub(r"\bthis commit\b", f"`{a.prev}`", line)
        m = re.match(r"\| *([A-Z]?\d+) */", line)
        filled.append(m.group(1) if m else f"line {i + 1}")

# 2. Notes 1, 3, 4 and 5 at the end of the third of four cells; note 2 beside the parked notes on the same discovery.
for n, row, inside in ((1, "B203", "walk-forward gate's first case"), (3, "B235", "M1 item 26"), (4, "B236", "M1 item 27"),
                       (5, "B196", "Step 5 compare mode")):
    i = one(f"| {row} /", inside)
    cells = lines[i].split(" | ")
    if len(cells) != 4:
        stop(f"row {row} is not built as it was")
    cells[2] += " " + notes[n]
    lines[i] = " | ".join(cells)
i = one("| [", "Chapter 14 diagnostic-guided learning: Chapter 14 observations propose experiments")
lines[i] = "| " + notes[2] + " " + lines[i][2:]

# 2b. The new row.
i = one('| B239 /')
if any('B240' in line for line in lines):
    stop('B240 is there already')
lines.insert(i + 1, "| B240 / Step 3 writes a failed training target as a real zero (Team Beta 2026-12-26, posted by the owner 5:28 PM; first recorded in row A5) [track A; lane -; M1] | `full_scoring_worker.py:460-463`, and in the one-by-one way `:518-521`; the `else` parts `:464-466` and `:522-524`. **Now:** an error while the training target is made becomes `holdout_quality = 0.0` with one warning line; where there is no holdout the same 0.0 is written. Step 5 learns `holdout_quality` and takes it for a measurement. Practice and real draws alike. Found again by reading (attack s910a on correction 2, GAP 2); never seen to happen, and nobody has looked for it in older scored files. Built so by plan: `docs/S111_IMPLEMENTATION_PLAN_FINAL.md:124-129`, `:152-157`, `:201-206`. **What exists already:** Step 5 refuses a missing, null or not finite target and a damaged row, exit 1 (row B136). **The smallest action:** Step 3 stops, or writes no number, so that Step 5 refuses; no new mechanism, no retry. A real zero stays valid, with a test | OPEN, not built; behind correction 2 and the owner's authorization, and kept apart from correction 2 | `docs/exchange/from_beta/CHAT_BETA_MESSAGES_20261224.md`, number 57; rows A5, B136 |")

# 3. The Build order line, behind the owner's sentence of 2026-12-25, 9:46 PM.
i = one("**The owner, 2026-12-25, 9:46 PM**")
if not one("## 0. Build order (owner)") < i < one("## 0b.") or lines[i + 1] != "":
    stop("the owner's sentence of 2026-12-25, 9:46 PM is not where it was")
lines[i + 2:i + 2] = [
    f"**The owner and Team Beta, 2026-12-26, 11:12 AM** (whole text: `{CHAT}`, number 47), an order of priority and not a serial queue: "
    "(1) training-data alignment; (2) M1 integration, items 16 with 18 first; (3) the Scientific Observation Console; (4) the third "
    "practice run is prepared, and waits for the corrected alignment and the owner's separate yes; (5) independent Selfplay, whose first "
    "round waits for the alignment. Number 48, 12:15 PM, and number 49, 2:24 PM: how the alignment is corrected. Number 50, 2:52 PM, the owner's ruling: the four model families, the 89 inputs, the neural network, the search of settings, the acceptance thresholds and the mathematics of the sieve are not changed, and no conclusion on the design is drawn from training on misaligned data.", ""]

# 4. The top line.
top = next((i for i, line in enumerate(lines[:30]) if line.startswith("**Brought current ")), None)
if top is None:
    stop("no 'Brought current' line in the first 30 lines")
said = f" Landing hash `{a.prev}` filled in for {', '.join(filled)}." if filled else ""
lines[top:top] = [
    f"**Brought current {a.date} at this commit** by the finisher: documents set 4, documents only. Notes by the lead in B203 (the "
    "walk-forward check), B235 (what stays open after item 26), B236 (the full rerun after a regime day), B196 (training integrity) and the row Chapter 14 "
    "diagnostic-guided learning. Section 0 has the priorities of 2026-12-26, 11:12 AM. With it: the alignment pages "
    "(`docs/drafts/align_page_20261226/ALIGNMENT_PAGE_20261226.md`; its decision 4, that survivors with a variable skip abstain, does not "
    "stand, Team Beta's number 48), the map of the regime rerun, and Beta's and the owner's texts 43 to 57. "
    f"Record `{SET}READY_docs4.md`.{said} New row B240, Step 3's false zero, open. No other row changes. Section 1 counts not recomputed.", ""]
with open(a.out, "x", encoding="utf-8") as f:
    f.write("\n".join(lines))
print(f"written: {a.out}; new row B240; hash filled in for: {', '.join(filled) or 'nothing'}; open marks: none")
