#!/usr/bin/env python3
"""The to-do edit of M1 items 16 and 18 (s871a, its open points brought current by l215a): one new row for both, row B226 no longer calls them open, notes in rows B8 and B176, a new top line.

Usage: python3 -I todo_edit_i16.py IN OUT [--date YYYY-MM-DD] [--prev HASH] [--row B238] [--final]
It reads docs/TODO_CONSOLIDATED.md as IN and writes OUT. The list has no row for item 16 or 18 (row B226 only names
them as open), so the row is new: the next free number, behind the highest row. It finds its places by anchors, not
by line numbers, and stops without writing when an anchor is missing or the edit is already there. Without --date and
--prev the marks @DATE@ and @HASH_PREV@ stay in the text; --final refuses to write while a mark is left.
HASH_PREV is the landing before this one: every "this commit" that it left in the top line and in the table rows gets
that hash. It runs behind the whole row (26, the join, 27, 19, 4, 43 + 35, 8, M2, 24, the attribution). Standard
library only. The frame is todo_edit_i4.py's (s854a), todo_edit_i24.py's and todo_edit_attribution.py's.
"""
import argparse
import re
import sys

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("source")
ap.add_argument("out")
ap.add_argument("--date", default="@DATE@")
ap.add_argument("--prev", default="@HASH_PREV@")
ap.add_argument("--row", help="the new row's number, for example B238 (default: the next free one)")
ap.add_argument("--final", action="store_true")
a = ap.parse_args()

SET = "docs/drafts/m1_item16_landing_set_s871a/"


def stop(why):
    sys.exit(f"STOP, nothing written: {why}")


def one(rows, what):
    if len(rows) != 1:
        stop(f"{what}: {len(rows)} places, want 1")
    return rows[0]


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

# 2. The new row, behind the row with the highest B number.
have = {int(m.group(1)): i for i, line in enumerate(lines) if (m := re.match(r"\| *B(\d+) / ", line))}
if not have:
    stop("no B row found")
if any(re.match(r"\| *B\d+ / ", line) and "M1 item 16 with item 18" in line.split(" | ", 1)[0] for line in lines):
    stop("the list already has a row for items 16 and 18")
new = a.row or f"B{max(have) + 1}"
if not re.fullmatch(r"B[0-9]+", new) or int(new[1:]) in have:
    stop(f"{new} is taken or is no row number")
lines.insert(have[max(have)] + 1, (
    f"| {new} / the learning loop on real draws, M1 item 16 with item 18's question of the first seal [track A; lane WATCHER; M1] | "
    "`agents/watcher_loop.py`, `chapter_13_orchestrator.py`, `chapter_13_diagnostics.py`, `pool_contract.py`, "
    "`scripts/outcome_known_backfill.py`, `scripts/make_loop_workspace.py`, `agents/safety/kill_switch.py`, `utils/scraper_guards.py`, the "
    "switch `loop_real_mode` in `watcher_policies.json` and seven test files. **Now, once it is on:** the loop takes a staged draw "
    "by itself through check, grade, judgement, release and Step 6 to the sealed pool for the next draw; after a stop at any step it goes on "
    "from its own records; one failed look at a file costs one look and no second seal; the draw stays out of the grade's log until its release; "
    "after the first seal no backlog version is released by the loop (item 18). **OFF. What turns it on:** row B176's set-up run once on the "
    "real stream; `configs/real_stream.json` with its delay file (at most 48 hours, row B237); the scraper's addresses and readers (row "
    "B230); the backup rules (row B139); the owner's first release; a workspace made with `create --real` and its checkpoint; the checklist of "
    "row B129; one timed real Step 6 and the test files that only VM101 can run; then `loop_real_mode` `on` and the next `--loop`, with "
    "`--loop-poll-seconds` above 0. **Open, to be decided before that:** (1) when another version already holds the sealed draw's final grade, the grader makes "
    "none for the waiting version, so that version is not released, also after 48 hours (measured by l215a; it lies between the grader and the "
    "release program); (2) the read's G2 and G3 (the release program itself takes `--backlog` after the first seal; one failed read of the grader's result stops the cycle); "
    "(3) a grader that failed twice stops the loop before it asks for the release, so item 24's 48 hours do not help there. It does not "
    "start the full rerun that row B236 waits for | "
    f"LANDED this commit ({a.date}), OFF. Built by Claude (l167a, l171a, l172a, l174a; item 18 by Codex), attacked by l163a, l170a, l173a; "
    "Beta X-M1-ITEM16 R1: Q1, Q3, Q4, Q6 and Q9 OBJECTION (LIVE), closed in the one more round the owner gave (2026-12-25, 6:17 PM; l199a), Q2 "
    "THEORETICAL, Q5, Q7 and Q8 no objection; read by l205a (BREAK 0, GAP 3, NIT 5, \"It can land\"); put into landing form by s871a; two fixes by l215a "
    f"(2026-12-25: a whole seal wins when two records of its cycle are lost; item 24's words for a missing grade are known) | `{SET}READY_i16_land.md`; `{SET}records/`; "
    "`docs/exchange/from_beta/X-M1-ITEM16_R1_BETA_REVIEW.md`; rows B129, B176, B226, B236, B237 |"))

# 3. Row B226 (M1 item 6) calls items 16 and 18 open: closed there, with a pointer to the new row.
at = one([i for i, line in enumerate(lines) if line.startswith("| B226 / ")], "row B226")
old = "Open: items 16, 18, row B139,"
if lines[at].count(old) != 1:
    stop("row B226 does not call items 16 and 18 open in the known words (is item 24's edit beneath?)")
lines[at] = lines[at].replace(old, f"Items 16 and 18: landed, off, see row {new}. Open: row B139,")

# 4. Rows B8 and B176.
at = one([i for i, line in enumerate(lines) if line.startswith("| B8 / ")], "row B8")
cells = lines[at].split(" | ", 2)
if len(cells) != 3 or not cells[2].startswith("["):
    stop("row B8: the third cell does not begin with a dated note")
lines[at] = " | ".join(cells[:2] + [
    f"[{a.date} (s871a): the loop on real draws (M1 item 16, row {new}) LANDED this commit, off. The attribution report stays out of "
    f"it: a finished real cycle starts none (run by s871a). This row stays OPEN for real draws] " + cells[2]])
at = one([i for i, line in enumerate(lines) if line.startswith("| B176 / ")], "row B176")
cells = lines[at].rsplit(" | ", 1)
if len(cells) != 2 or not cells[0].endswith("]"):
    stop("row B176: the status cell does not end with a dated note")
lines[at] = (cells[0] + (
    f" [{a.date} (s871a): the first-seal function LANDED this commit, off, with M1 items 16 and 18 (row {new}): `pool_contract.classify_first_seal`, asked by the "
    "loop before every backlog release, and `_first_seal_decision` in `scripts/outcome_known_backfill.py`, which has no caller yet. The loop "
    "refuses to start on a real stream whose ledger, receipts file or floor log does not begin with the set-up header "
    "(`STREAM_FILES_NOT_SET_UP`); it does not compare them with the set-up's own record, as K4 does. Still open here: the closing line, the "
    "floor-log mark, and the one-time run of the set-up command on the real stream]") + " | " + cells[1])

# 5. The top line.
top_text = (
    f"**Brought current {a.date} at this commit** by the lead: row {new} new, M1 item 16 with item 18 LANDED, OFF (`loop_real_mode`): the learning "
    "loop can take a real draw by itself from the check to the next sealed pool. What turns it on, and what is still open, "
    f"stand in row {new}. Built by Claude and Codex, Beta X-M1-ITEM16 R1 (five LIVE objections, closed by l199a), read by "
    f"l205a (BREAK 0). Record `{SET}READY_i16_land.md`. {hashes}Row B226 no longer calls items 16 and 18 open; rows B8 and B176 noted; no other row "
    "changes. Section 1 counts not recomputed."
)
lines[top:top] = [top_text, ""]
text = "\n".join(lines)
marks = sorted(set(re.findall(r"@(?:DATE|HASH_\w+)@", text)))
if a.final and marks:
    stop(f"open marks: {', '.join(marks)}")
with open(a.out, "x", encoding="utf-8") as fh:
    fh.write(text)
print(f"written: {a.out}; new row {new}; hash filled in for: {', '.join(filled) or 'nothing'}; open marks: {', '.join(marks) or 'none'}")
