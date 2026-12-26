#!/usr/bin/env python3
"""The to-do edit of M1 item 4 (s854a): notes in rows B230, C25 and B78, a new top line. No new row.

Usage: python3 todo_edit_i4.py IN OUT [--date YYYY-MM-DD] [--prev HASH] [--final]
It reads docs/TODO_CONSOLIDATED.md as IN and writes OUT. It finds its places by anchors, not by line
numbers, and stops without writing when an anchor is missing or stands twice. Without --date and --prev
the marks @DATE@ and @HASH_PREV@ stay in the text; --final refuses to write while a mark is left.
HASH_PREV is the landing before this one: every "this commit" that it left in the top line and in the
table rows gets that hash. Standard library only. The frame is todo_edit_i19.py's (s853a).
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
if any("m1_item4_landing_set_s854a" in line for line in lines):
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


# 2. Row B230 (the run program): the status words, then a dated note at the end of the third cell.
i = row("B230")
old = "the fetch transport is on main but U4 is not wired to it, "
new = f"the fetch transport is joined to it since this commit (M1 item 4, note of {a.date} below), "
if lines[i].count(old) != 1:
    stop("row B230: the status words about the transport are not there once")
cells = lines[i].replace(old, new).split(" | ", 3)
if len(cells) != 4 or not cells[2].startswith("DONE `4128f4f`"):
    stop("row B230: the third cell does not begin with DONE `4128f4f`")
cells[2] += (
    f" [{a.date}, M1 item 4, the scraper joined with the fetch transport, LANDED this commit: new "
    "`utils/scraper_transport_adapter.py`; `daily3_scraper.py` opens each run with the pages of that run only, so that no redirect "
    "reaches a source that is not due or withheld; the wait a site asked for holds for the next run too "
    "(`data/dataset_staging/marks/host_waits.json`, one file for dry runs and stages, saved before each request as well); the preview "
    "shows every limit. New `scripts/scraper_mask_saved_pages.py` replaces every number in a saved page, so that the page readers can "
    "be fitted without anybody seeing a draw. No address and no `user_agent` is set in `configs/scraper_6p2.json`: nothing is fetched. "
    "Built by Claude (l133a, l152a, s850a, s854a), attacked by l150a (BREAK 2, both fixed), read by s852a (BREAK 0, GAP 3, all closed by "
    "s854a, which nobody has attacked); Beta X-M1-ITEM4 R1: Q1, Q2 and Q5 NO OBJECTION, Q3 and Q4 OBJECTION (LIVE), true, closed in "
    "s850a; Beta has not seen the fix. **Left, before the first dry run:** the four page readers, fitted to the masked November pages; the "
    "addresses and limits; the owner's own yes for the first real read (pages, sources, repeated reads). Record "
    "`docs/drafts/m1_item4_landing_set_s854a/READY_i4_land.md`, the owner's page `DRY_RUN_PAGE.md` beside it]")
lines[i] = " | ".join(cells)

# 3. Rows C25 (the scraper track, "The transport has no caller yet") and B78 ("U4 is not wired to it").
note_first("C25", (
    f"[{a.date} (s854a; lands with M1 item 4): the transport has its caller: `daily3_scraper.py` reaches it through "
    "`utils/scraper_transport_adapter.py`, LANDED this commit (row B230). The transport's own file is not changed. No address is set; "
    "nothing is fetched. The rest of this row is still OPEN]"))
note_first("B78", (
    f"[{a.date} (s854a; lands with M1 item 4): the run program and the fetch transport are joined this commit, and the real stage is on "
    "main, off (rows B230, B226). Still missing for new draws: the four page readers, the addresses and limits, and the owner's yes "
    "for the first real read. The dataset still ends where this row says. Still OPEN]"))

top_text = (
    f"**Brought current {a.date} at this commit** by the lead: rows B230, C25 and B78 noted, M1 item 4 LANDED, with no address set: the "
    "scraper is joined with the fetch transport (`utils/scraper_transport_adapter.py`) and can ask the draws' pages politely and "
    "decide on them, once the owner has filled in the addresses and the page readers are fitted; until then it fetches nothing. New "
    "`scripts/scraper_mask_saved_pages.py` for the saved November pages. Built by Claude (l133a, l152a, s850a, s854a), attacked by l150a "
    "(BREAK 2, both fixed), read by s852a (BREAK 0); Beta X-M1-ITEM4 R1: Q1, Q2 and Q5 no objection, Q3 and Q4 objections called LIVE, "
    "true, closed in s850a. Record `docs/drafts/m1_item4_landing_set_s854a/READY_i4_land.md`. "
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
