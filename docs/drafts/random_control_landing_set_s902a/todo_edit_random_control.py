#!/usr/bin/env python3
"""The to-do edit of the random control pools' landing (s902a, s906a): one new row, B239, behind row B238 of M1 items 16 and 18, and a new top line.

Usage: python3 -I todo_edit_random_control.py IN OUT [--date YYYY-MM-DD] [--prev HASH] [--final]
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

SET = "docs/drafts/random_control_landing_set_s902a/"
ITEM16 = "docs/drafts/m1_item16_landing_set_s871a/"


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


# 2. The new row B239, behind row B238, which must be item 16's.
have = {}
for i, line in enumerate(lines):
    if m := re.match(r"\| *B(\d+) / ", line):
        have.setdefault(int(m.group(1)), []).append(i)
if not have or max(have) != 238 or len(have[238]) != 1:
    stop(f"the highest row is B{max(have, default=0)}, want one row B238 (is item 16's edit beneath?)")
if ITEM16 not in lines[have[238][0]]:
    stop("row B238 does not name item 16's record")
lines.insert(have[238][0] + 1, (
    "| B239 / really random control pools beside TFM's own in practice runs (owner 2026-12-26) [track A; lane Console; M1] | "
    "`scripts/practice/random_control.py`, `scripts/practice/run_practice_loop.py`, the block `random_control` in `watcher_policies.json` "
    "(`mode` `practice`), the console's `import_practice.py`, `serve.py` and `app.js`, and six test files. **Now:** every draw of a practice run gets "
    "random pools with as many different numbers as TFM's own, sealed before the draw is revealed and graded by the same grader; `/training` shows "
    "TFM, the random control and mathematical chance over the same draws, with the coverage. It only watches: nothing that trains, decides, approves "
    "or releases reads it. **On in practice,** from the next practice run that is set up after the landing; a real draw cannot get it. A link in the "
    "place of its folder or in it, or a folder that cannot be entered, costs the control alone (\"not recorded\"), the run goes on; every other link "
    "still ends the run. **Limits:** a control that hangs costs up to 20 seconds a call, two calls a draw; one random control fluctuates by itself. **Still OPEN:** the first "
    "real practice run with it. Not taken: Beta's suggestion to stop after three hangs (Q5) | "
    f"LANDED this commit ({a.date}), on in practice. Built by Claude (l229a), read by l231a (BREAK 0, GAP 4); Beta X-RANDOM-CONTROL R1: Q1, Q2 and Q3 "
    "OBJECTION (LIVE), corrected by s897a, read by s901a (BREAK 0, GAP 1, NIT 3, can land); Q4 and Q6 no objection, Q5 a suggestion; the reader's words "
    f"put in by s902a, the link correction by s906a (Beta's text, posted by the owner 2:24 PM) | `{SET}READY_random_control_land.md`; `{SET}records/`; `docs/exchange/from_beta/X-RANDOM-CONTROL_R1_BETA_REVIEW.md`; rows B111, B112, B118 |"))

# 3. The top line.
top_text = (
    f"**Brought current {a.date} at this commit** by the lead: row B239 new, random control pools LANDED, on in practice, never for real draws (owner "
    "2026-12-26). Every practice draw now gets really random pools beside TFM's own, sealed before the reveal and graded the same way, and the console shows "
    "TFM, the random control and mathematical chance over the same draws. Built by Claude, Beta X-RANDOM-CONTROL R1 (three LIVE objections, closed by "
    f"s897a), read by s901a (BREAK 0), its link gap closed by s906a. Record `{SET}READY_random_control_land.md`. {hashes}No other row changes. Section 1 counts not recomputed."
)
lines[top:top] = [top_text, ""]
text = "\n".join(lines)
marks = sorted(set(re.findall(r"@(?:DATE|HASH_\w+)@", text)))
if a.final and marks:
    stop(f"open marks: {', '.join(marks)}")
with open(a.out, "x", encoding="utf-8") as fh:
    fh.write(text)
print(f"written: {a.out}; hash filled in for: {', '.join(filled) or 'nothing'}; open marks: {', '.join(marks) or 'none'}")
