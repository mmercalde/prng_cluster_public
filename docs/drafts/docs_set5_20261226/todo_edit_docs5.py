#!/usr/bin/env python3
"""The to-do edit of documents set 5 (l236a, corrected by l237a): section 0's four points on the tracks, the line on
correction 2 and the line of holds; section 1 counted anew; section 2 made anew; dated notes on rows B136, B130 and two rows
of section 3; a new top line. No row added; no old text removed.
Usage: python3 -I todo_edit_docs5.py IN OUT --prev HASH --date YYYY-MM-DD
       python3 -I todo_edit_docs5.py IN --check --prev HASH --date YYYY-MM-DD   (writes nothing; says whether it applies)
The texts stand in todo_text_docs5.md beside this file. Every place is found by its words and must be there exactly
once, or nothing is written. Every hex word of 7 to 40 characters in the texts must be a commit here (git cat-file -t).
A second run on its own output refuses ("this edit is already in the list")."""
import argparse
import re
import subprocess
import sys
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("source")
ap.add_argument("out", nargs="?")
ap.add_argument("--prev", required=True)
ap.add_argument("--date", required=True)
ap.add_argument("--check", action="store_true")
a = ap.parse_args()
SET = "docs/drafts/docs_set5_20261226/"
AT = " at this commit**"
NOTE_HEAD = "[2026-12-26 (documents set 5"
NOTE_HEADS = (NOTE_HEAD, "[2026-12-27 (documents set 5")
# Rows that get a note: text key -> (start of the row's line, words it must hold, cell, start the cell must have).
ROWS = {
    "B136": ("| B136 / Step 5, every model family fails", "", 2, "[2026-12-11 (s265a): NEW ROW for recorded work"),
    "B130": ("| B130 / how work is run (owner 2026-12-09 22:00-22:19)", "", 2, "[2026-12-11 (s265a): owner 08:20"),
    "TENSORBOARD": ("| Chapter 14 Phase 5: TensorBoard (optional)", "", 0, "| Chapter 14 Phase 5: TensorBoard"),
    "LAUNCHER": ("| [NEW 2026-12-07 (recount), not placed; not TFM code", "Launcher notes 2026-12-07", 0,
                 "| [NEW 2026-12-07 (recount), not placed; not TFM code"),
}
ROWS.update({
    "TREES": ("| 5 / after | Step 5 trees in parallel, as many as fit", "", 2, "[2026-12-08 todoJ: counted PARKED] NOT STARTED"),
    "FOLDS": ("| [not placed, placement pending (lead, 2026-12-04)] [NN now trains in selfplay (item 3)", "vmap batching for selfplay", 0,
              "| [not placed, placement pending"),
    "PHASE3B": ("| [2026-12-08 todoJ: counted PARKED] [2026-11-26: placed in the owner's build order as item 5", "Phase 3B: parallel tree trials", 0,
                "| [2026-12-08 todoJ: counted PARKED]"),
    "NJOBS": ("| Step-5 `n_jobs` investigation", "", 0, "| Step-5 `n_jobs` investigation"),
})
ONE_LINE = ["BUILD"] + list(ROWS)


def stop(why):
    sys.exit(f"STOP, nothing written: {why}")


if not re.fullmatch(r"[0-9a-f]{7,40}", a.prev) or not re.fullmatch(r"\d{4}-\d\d-\d\d", a.date):
    stop("--prev or --date has the wrong form")
if not a.check and not a.out:
    stop("name OUT, or say --check")
lines = Path(a.source).read_text(encoding="utf-8").split("\n")
if any(SET + "READY_docs5.md" in line for line in lines):
    stop("this edit is already in the list")
raw = Path(__file__).with_name("todo_text_docs5.md").read_text(encoding="utf-8")
texts = dict(re.findall(r"(?ms)^=== (\w+) ===\n(.*?)\n=== end \1 ===$", raw))
if sorted(texts) != sorted(["S0", "S1", "S2"] + ONE_LINE) or any("this commit" in t for t in texts.values()):
    stop(f"todo_text_docs5.md does not hold the texts {', '.join(['S0', 'S1', 'S2'] + ONE_LINE)}")
for k in ONE_LINE:
    if "\n" in texts[k]:
        stop(f"{k} must be one line")
for k in ROWS:
    t = texts[k]
    if " | " in t or not t.startswith(NOTE_HEADS) or not t.endswith("]") or t.count("[") != t.count("]"):
        stop(f"the note {k} holds a cell mark, or is not one bracketed note of documents set 5")
for word in sorted(set(re.findall(r"(?<![\w/.-])[0-9a-f]{7,40}(?![\w-])", raw))):
    if re.search(r"\d", word) and re.search(r"[a-f]", word):
        kind = subprocess.run(["git", "cat-file", "-t", word], capture_output=True, text=True).stdout.strip()
        if kind != "commit":
            stop(f"{word} in the texts is not a commit here ({kind or 'unknown'})")


def one(start, inside=""):
    found = [i for i, line in enumerate(lines) if line.startswith(start) and inside in line]
    if len(found) != 1:
        stop(f"{len(found)} lines start with {start!r} and hold {inside!r}, want 1")
    return found[0]


def heading(text):
    i = one(text)
    if lines[i] != text or lines[i + 1] != "":
        stop(f"the heading {text!r} is not followed by an empty line as it was")
    return i


# Places, all found before anything changes.
h0, h1, h2 = heading("## 0. Build order (owner)"), heading("## 1. Summary"), heading("## 2. Can start today")
p1112 = one("**The owner and Team Beta, 2026-12-26, 11:12 AM**")
old7 = one("**Recount 2026-12-07 at `f2da380`**")
old2 = one("Every OPEN entry tagged NONE: 27 rows, 28 entries at 2026-11-11")
h0b = one("## 0b.")
if not (h0 < p1112 < h0b) or lines[p1112 + 1] != "":
    stop("the line of 2026-12-26, 11:12 AM is not where it was")
if not (h1 < old7 < h2 < old2 == h2 + 2):
    stop("the count of 2026-12-07 or the list of 2026-12-01 is not where it was")
rows = {}
for k, (start, inside, cell, must) in ROWS.items():
    i = one(start, inside)
    cells = lines[i].split(" | ")
    if len(cells) < 4 or not cells[cell].startswith(must) or any(h in lines[i] for h in NOTE_HEADS):
        stop(f"row {k} is not built as it was")
    rows[k] = (i, cells, cell)
still = [i for i, line in enumerate(lines) if line.startswith("**Brought current ") and AT in line]
if len(still) > 1:
    stop("more than one top line says 'at this commit'")
top = next((i for i, line in enumerate(lines[:30]) if line.startswith("**Brought current ")), None)
if top is None:
    stop("no 'Brought current' line in the first 30 lines")
if a.check:
    print(f"check: every place is there exactly once; the edit applies to {a.source}")
    sys.exit(0)

# Edits. Row notes change no line count; the inserts go from the bottom up so that the places found stay right.
for k, (i, cells, cell) in rows.items():
    if cell == 0:
        cells[0] = "| " + texts[k] + " " + cells[0][2:]
    else:
        cells[cell] = texts[k] + " " + cells[cell]
    lines[i] = " | ".join(cells)
lines[h2 + 2:h2 + 2] = texts["S2"].split("\n") + [""]
lines[old7] = "**Count of 2026-12-07, history.** " + lines[old7]
lines[h1 + 2:h1 + 2] = texts["S1"].split("\n") + [""]
lines[p1112 + 2:p1112 + 2] = [texts["BUILD"], ""]
lines[h0 + 2:h0 + 2] = texts["S0"].split("\n") + [""]
filled = []
for i in still:
    lines[i] = lines[i].replace(AT, f" at `{a.prev}`**", 1)
    filled.append("the line below")
for i, line in enumerate(lines):
    if re.match(r"\| B\d+ /", line) and "LANDED this commit" in line:
        lines[i] = line.replace("LANDED this commit", f"LANDED `{a.prev}`")
        filled.append(line[2:line.index(" /")])
lines[top:top] = [
    f"**Brought current {a.date} at this commit** by the launcher's documents tasks l236a, l237a and l238a: documents set 5, documents "
    f"only. Section 0 opens with four short points, one for each track, on where TFM stands on {a.date}, a line on "
    "correction 2 of the training alignment (on main, off by default), a line on what v1.4a's execution board is, and a line of three "
    "holds that are in no row. Section 1 counted anew from the edited rows by a script that reads only; its first sentence "
    "says how many rows are open in all; the count of 2026-12-07 stays below it as history. Section 2 made anew (M1, M2, the "
    "rest, what waits on a named row, what is not decided by its words, and what is held); the list of 2026-12-01 stays "
    "below it as history. Rows noted: B136 (its package is on main; it stays open), B130 (SUPERSEDED), and in section 3 "
    "the TensorBoard row (SUPERSEDED) and the launcher notes of 2026-12-07 (RECORDED); and four rows on parallel training, now ACTIVE PRIORITY (owner 2026-12-27, 2:05 PM), its first two steps released for building (2:16 PM), nothing landed. Record "
    f"`{SET}READY_docs5.md`."
    + (f" Landing hash `{a.prev}` filled in for {', '.join(filled)}." if filled else "")
    + " No row added; no old text removed.", ""]
with open(a.out, "x", encoding="utf-8") as f:
    f.write("\n".join(lines))
print(f"written: {a.out}; rows noted: {', '.join(rows)}; sections 0, 1, 2 brought current; "
      f"hash filled in for: {', '.join(filled) or 'nothing'}")
