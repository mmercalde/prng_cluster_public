#!/usr/bin/env python3
"""The to-do edit of M1 item 24 (s867a, s869a): one new row, row B226 no longer calls item 24 open, a new top line. The frame is todo_edit_i27.py's (s858a).

Usage: python3 -I todo_edit_i24.py IN OUT [--date YYYY-MM-DD] [--prev HASH] [--row B237] [--final]
It reads docs/TODO_CONSOLIDATED.md as IN and writes OUT. The list has no row for item 24 (row B226 only names it
as open), so the row is new: the next free number, behind the highest row. It finds its places by anchors, not by
line numbers, and stops without writing when an anchor is missing or the edit is already there. Without --date and
--prev the marks @DATE@ and @HASH_PREV@ stay in the text; --final refuses to write while a mark is left.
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
ap.add_argument("--row", help="the new row's number, for example B237 (default: the next free one)")
ap.add_argument("--final", action="store_true")
a = ap.parse_args()


def stop(why):
    sys.exit(f"STOP, nothing written: {why}")


def one(rows, what):
    if len(rows) != 1:
        stop(f"{what}: {len(rows)} places, want 1")
    return rows[0]


lines = open(a.source, encoding="utf-8").read().split("\n")
if any("m1_item24_landing_set_s867a" in line for line in lines):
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


# 2. The new row, behind the row with the highest B number.
have = {int(m.group(1)): i for i, line in enumerate(lines) if (m := re.match(r"\| *B(\d+) / ", line))}
if not have:
    stop("no B row found")
if any(re.match(r"\| *B\d+ / ", line) and "M1 item 24 (" in line.split(" | ", 1)[0] for line in lines):
    stop("the list already has a row for item 24")
new = a.row or f"B{max(have) + 1}"
if not re.fullmatch(r"B[0-9]+", new) or int(new[1:]) in have:
    stop(f"{new} is taken or is no row number")
lines.insert(have[max(have)] + 1, (
    f"| {new} / a draw that waits for its grade is told after 24 hours and leaves as not counted after 48, M1 item 24 "
    "(owner 2026-12-19 12:06 and 12:14 PM) [track A; lane Scraper; M1] | `scripts/stage_release.py`, `pool_contract.py`, "
    "`utils/release_publication.py`, the switch `configs/release_wait.json` (`enabled` true; git ignores the name, added by force) "
    "and their test files. **Now, when `--release` is called:** a staged draw without a settled grade is told in the owner notices "
    "24 hours after its first publication and is released as not counted (`WAIT_TIMEOUT`) after 48 hours, so that the next draw can be "
    "staged; a draw graded in time is counted; a stage or release that was killed is finished by the next call, once. It acts on "
    "practice streams from this landing on, and on the real stream once `configs/real_stream.json` is there; the first real release "
    "and `--backlog` are not timed. **Still to come:** no program asks for the real release again while a draw waits: item 16's loop, "
    "with `--loop-poll-seconds` above 0. **Open findings, all limits of the record:** a clock set back between a kill and the next "
    "stage holds the draw until a person acts, and he is told once (l196a GAP 1; one word in one line would close it); five kinds of damage "
    "by hand are not told by this tool (l190a GAP 1); a grader that failed stops item 16's loop before it asks for the release "
    "(l190a GAP 5); four planted faults are caught by no test (l196a GAP 2) | "
    f"LANDED this commit ({a.date}), the switch on (advisor 2026-12-25 6:03 PM). Refitted by l188a, attacked by l190a (BREAK 1, GAP 5, "
    "NIT 2), corrected by l193a (the BREAK, GAP 2 and GAP 3 for the release, and two faults of GAP 4), read by l196a (BREAK 0, GAP 2, NIT 2, \"it can "
    "land with the switch on\"); put into landing form by s867a, no program line changed; two test set-ups of item 19 follow the switch | "
    "`docs/drafts/m1_item24_landing_set_s867a/READY_i24_land.md`; `docs/drafts/m1_item24_landing_set_s867a/records/`; "
    "`docs/exchange/from_beta/X-DESIGN-1219_R1_BETA_REVIEW.md` (the design); rows B179, B193, B226 |"))

# 3. Row B226 (M1 item 6) calls item 24 open: closed there, with a pointer to the new row.
at = one([i for i, line in enumerate(lines) if line.startswith("| B226 / ")], "row B226")
if lines[at].count("Open: items 16, 18, 24, row B139,") != 1:
    stop("row B226 does not call item 24 open in the known words")
lines[at] = lines[at].replace("Open: items 16, 18, 24, row B139,", f"Item 24: closed, see row {new}. Open: items 16, 18, row B139,")

# 4. The top line.
top_text = (
    f"**Brought current {a.date} at this commit** by the lead: row {new} new, M1 item 24 LANDED with its switch on "
    "(`scripts/stage_release.py`, `pool_contract.py`, `utils/release_publication.py`, `configs/release_wait.json` and their test files). When the "
    "release is asked for, a draw without a settled grade is told after 24 hours and leaves as not counted after 48, so that it no longer "
    "holds the next draw without end. The real stream is off until `configs/real_stream.json` is there, and a program that asks "
    "again by itself is item 16's loop. Attacked by l190a (BREAK 1, closed by l193a), read by l196a (BREAK 0). Record "
    f"`docs/drafts/m1_item24_landing_set_s867a/READY_i24_land.md`. {hashes}Row B226 no longer calls item 24 open and points to row {new}; no other row changes. Section 1 counts not recomputed."
)
lines[top:top] = [top_text, ""]
text = "\n".join(lines)
marks = sorted(set(re.findall(r"@(?:DATE|HASH_\w+)@", text)))
if a.final and marks:
    stop(f"open marks: {', '.join(marks)}")
with open(a.out, "w", encoding="utf-8") as fh:
    fh.write(text)
print(f"written: {a.out}; hash filled in for: {', '.join(filled) or 'nothing'}; open marks: {', '.join(marks) or 'none'}")
