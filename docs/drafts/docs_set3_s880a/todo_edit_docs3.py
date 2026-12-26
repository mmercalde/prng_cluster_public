#!/usr/bin/env python3
"""The to-do edit of documents set 3 (s880a): notes in four rows, two parked notes, one Build order line, a new top line. No new row.

Usage: python3 -I todo_edit_docs3.py IN OUT --prev HASH [--date YYYY-MM-DD] [--console HASH|waiting] [--curves TEXT] [--final]
IN is docs/TODO_CONSOLIDATED.md, OUT a new file. --prev is the landing before this one: its hash goes where that landing left
"this commit" in its top line and in table rows. --console: the landing hash of the console's practice view (l216a), or
`waiting`; it must fit what IN says. --curves: where the full training curves stand, a few words ("at Beta").
The edit runs before or behind the console's practice view and M1 item 26. Item 26's note goes into its row B235; while that
row is not there, into B225, whose points item 26 takes over. Without an option its mark stays; --final refuses open marks.
Every anchor must be there exactly once, or it stops and writes nothing. Standard library only. Frame: todo_edit_docs2.py."""
import argparse
import re
import sys

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("source")
ap.add_argument("out")
ap.add_argument("--prev", required=True)
ap.add_argument("--date", default="@DATE@")
ap.add_argument("--console", default="@HASH_CONSOLE@")
ap.add_argument("--curves", default="@CURVES_STATE@")
ap.add_argument("--final", action="store_true")
a = ap.parse_args()

RULING = "`OWNER_RULING_four_track_lanes_20261209.txt`"
SET = "docs/drafts/docs_set3_s880a/"
PAGE = "docs/drafts/practice_run_20261225/SECOND_RUN_RECORD_20261225.md"
VIEW = "docs/drafts/console_practice_view_l216a/"
AT = " at this commit**"


def stop(why):
    sys.exit(f"STOP, nothing written: {why}")


if not re.fullmatch(r"[0-9a-f]{7,40}", a.prev):
    stop("--prev is not a commit hash")
if a.date != "@DATE@" and not re.fullmatch(r"\d{4}-\d\d-\d\d", a.date):
    stop("--date is not YYYY-MM-DD")
if a.console not in ("@HASH_CONSOLE@", "waiting") and not re.fullmatch(r"[0-9a-f]{7,40}", a.console):
    stop("--console is neither a commit hash nor 'waiting'")
if re.search(r"[|\n\[\]]|this commit", a.curves) or not a.curves.strip():
    stop("--curves holds a table sign, a bracket, a line break or 'this commit', or is empty")

with open(a.source, encoding="utf-8") as f:
    lines = f.read().split("\n")
if any(SET in line for line in lines):
    stop("this edit is already in the list")
view_landed = any(VIEW in line for line in lines)
if a.console == "waiting" and view_landed:
    stop("the list says the console's practice view has landed: give its hash with --console")
if a.console not in ("waiting", "@HASH_CONSOLE@") and not view_landed:
    stop("the list does not know the console's practice view yet: --console waiting")

I26 = (f" [{a.date} (s880a): retrains 1 to 4 of the second practice run were judged with the two sessions' pools exchanged on the dates "
       "stored evening first (about 250, 200, 150 and 96 of 300 draws), both models of a retrain alike; retrain 5 is on the "
       f"record's page (`{PAGE}`). The figures stay as they are. The correction is l223a's, in item 26's set (`agents/retrain_check.py`, `_orderings`): each vote "
       "counts for the draw at its place in time. Beta's text, posted by the owner on 2026-12-25, 10:58 PM, so with his consent by his "
       f"words of 9:46 PM ({RULING}): \"Finish tonight's experiment unchanged. Preserve the original results and document the identified "
       "alignment limitations. Prioritize correcting the acceptance test's draw-to-record correspondence, subject to Michael's "
       "authorization. Verify the correction using controlled synthetic fixtures.\"]")
B111 = (f"[{a.date} (s880a): the owner's yes of 2026-12-25, 8:55 PM ({RULING}): the existing 000-999 map and the existing layer "
        "inspector are connected to the finished practice records, under Beta's conditions. Built (l207a, l209a); "
        + ("its set waits for its landing" if a.console == "waiting" else f"its set landed as `{a.console}`") + "] ")
B128 = (f"[{a.date} (s880a): **(c), the full training curves:** built; on in practice, for the first training and every retrain, off for "
        f"real draws, by the owner's yes of 2026-12-25, 9:46 PM ({RULING}), to Beta's text: \"Keep the production default unchanged until "
        f"separately authorized.\" State: {a.curves}] ")
ITEM21 = (f" [{a.date} (s880a): stays closed; read, no gap: a record-only request does not reach the approval step by any other road than "
          "the practice hand-over. The read's words are in the note before this one (l189a): \"no reader turns a record into an approval or "
          "a start\". Its limit and Beta's position there stand]")
BUILD_ORDER = (f"**The owner, 2026-12-25, 9:46 PM** ({RULING}), word for word: \"Yes. When I post betas recommendations here it's with MY "
               "implied consent\"")
PARKED = (f"[{a.date} (s880a), parked, for a later investigation; nothing is built from it: the training target, and the 19 of the 89 inputs "
          "that compare with the draws, are worked out in the order of the file, not in the order of time (a date's evening can stand "
          "before its midday). To be looked at together with `docs/CHAPTER_4_AUDIT.md` S1 (a survivor's sequence advances one output for "
          "each draw)] "
          f"[{a.date} (s880a), parked, nothing is built from it: in the final fit XGBoost and LightGBM keep every tree "
          "(`meta_prediction_optimizer_anti_overfit.py:2012-2016`, `:2058-2061` on `c6ed5ce`: a validation set, no early stop), while "
          "CatBoost keeps its best step and the neural net stops early. And prediction minus truth is recorded for no survivor, only "
          "averages are] ")
TOP = (f"**Brought current {a.date} at this commit** by the lead: documents set 3 (s880a), documents only. The record of the second practice "
       f"run (300 made-up draws, 2026-12-25) is `{PAGE}`. Noted: @I26ROW@ (how its retrains were judged, and the correction), B111, "
       "B128 (c), the row of M1 item 21. Section 0 has the owner's sentence of 2026-12-25, 9:46 PM. Two parked notes stand in section 3(b), "
       f"row Chapter 14 diagnostic-guided learning. Record `{SET}REPORT_s880a.md`.@FILLED@ No other row changes. Section 1 counts not "
       "recomputed.")


def one(start, inside=""):
    found = [i for i, line in enumerate(lines) if line.startswith(start) and inside in line]
    if len(found) != 1:
        stop(f"{len(found)} lines start with {start!r} and hold {inside!r}, want 1")
    return found[0]


def note(i, name, text, first=False):
    """A dated note at the beginning of the third cell, or at the end of the third of four cells."""
    cells = lines[i].split(" | ", 2) if first else lines[i].split(" | ")
    if len(cells) != (3 if first else 4) or (first and not cells[2].startswith("[")):
        stop(f"row {name} is not built as it was")
    cells[2] = text + cells[2] if first else cells[2] + text
    lines[i] = " | ".join(cells)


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

# 2. The rows, the Build order line, the parked notes.
row26 = "B235" if any(line.startswith("| B235 /") for line in lines) else "B225"
if row26 == "B235" and "M1 item 26" not in lines[one("| B235 /")]:
    stop("row B235 is not M1 item 26's")
note(one(f"| {row26} /"), row26, I26)
note(one("| B111 /"), "B111", B111, first=True)
note(one("| B128 /"), "B128", B128, first=True)
note(one("| \u2014 / not placed [track A; lane WATCHER] | Audit-only triggers still reach the approval call"), "of item 21", ITEM21)
i = one("| [", "Chapter 14 diagnostic-guided learning: Chapter 14 observations propose experiments")
lines[i] = "| " + PARKED + lines[i][2:]
i = one("- **6:20 PM** (")
if not one("## 0. Build order (owner)") < i < one("## 0b.") or lines[i + 1] != "":
    stop("the owner's texts of 2026-12-25 are not where they were")
lines[i + 2:i + 2] = [BUILD_ORDER, ""]

# 3. The top line.
top = next((i for i, line in enumerate(lines[:30]) if line.startswith("**Brought current ")), None)
if top is None:
    stop("no 'Brought current' line in the first 30 lines")
said = f" Landing hash `{a.prev}` filled in for {', '.join(filled)}." if filled else ""
lines[top:top] = [TOP.replace("@I26ROW@", f"{row26} (M1 item 26)").replace("@FILLED@", said), ""]
text = "\n".join(lines)
marks = sorted(set(re.findall(r"@(?:DATE|HASH_\w+|CURVES_STATE)@", text)))
if a.final and marks:
    stop(f"open marks: {', '.join(marks)}")
with open(a.out, "x", encoding="utf-8") as f:
    f.write(text)
print(f"written: {a.out}; item 26's note in {row26}; hash filled in for: {', '.join(filled) or 'nothing'}; open marks: {', '.join(marks) or 'none'}")
