#!/usr/bin/env python3
"""The to-do edit of M1 item 8 part A behind the sets before it (s862a): a note in row B139, a new top line. No new row.

Usage: python3 -I todo_edit_i8a.py IN OUT [--date YYYY-MM-DD] [--prev HASH] [--final]
The texts are those of the set's own todo_edit.diff, which was made on e08f9ba and no longer applies: only the top
line's sentence on the landing hash is made here from what the script fills in. It finds its places by anchors and
stops without writing when an anchor is missing or stands twice. --prev is the landing before this one: every
"this commit" that it left in the top line and in the table rows gets that hash. --final refuses to write while a
mark is left. Standard library only. The frame is todo_edit_i4.py's (s854a).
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
if any("m1_item8a_landing_set_s837a" in line for line in lines):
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


def note(number, text):
    """Put a dated note at the end of the third cell; the row has four cells."""
    i = row(number)
    cells = lines[i].split(" | ")
    if len(cells) != 4:
        stop(f"row {number} has {len(cells)} cells, want 4")
    cells[2] = cells[2].rstrip() + " " + text
    lines[i] = " | ".join(cells)


# 2. The notes, word for word those of the old diff.
note("B139", (
    "[@DATE@ (lead): **the state backup's part is ON, installed by the owner's hand on VM101, 2026-12-25 8:44 AM** "
    '(M1 item 8 part A). Part (1), what is unreleased stays on VM101, is met another way than this row describes: '
    'the whole backup waits, it does not skip files. It waits while a draw is staged and not released, while a stage '
    'has broken off, and while it cannot tell; the last good copies stay as they are; notice after 6 hours, then '
    "every 24. The installed file's sha256 begins `2e4d00ed44a5`; the old file is kept beside it "
    '(`~/bin/tfm_state_backup.sh.before_item8a`). For parts (2) and (3) the same wait stands in, from the moment a '
    'stage writes its first version file; pages that are only fetched do not start it, and the backup copies only '
    'their count and total size. **G1, open, not live:** a version that the release record calls `withdrawn` or '
    '`pending_root`, with an older name than the released one and its file still in the top folder, would be copied. '
    'No program on main writes such lines. Its four lines '
    '(`docs/drafts/m1_item8a_landing_set_s837a/records/smallest_change_G1.diff`) go in with the first program that '
    'writes them, before it runs. Still OPEN in this row: G1; (4) the Drive copy; (5) the whole-machine image asks '
    'VM101 first, and the wider image rule; (6) the notice for a waiting image; (7) the stage waits for a running '
    'image. Record `docs/drafts/m1_item8a_landing_set_s837a/READY_i8a_land.md`]').replace("@DATE@", a.date))

top_text = (
    '**Brought current @DATE@ at this commit** by the lead: row B139 noted, M1 item 8 part A is ON since 2026-12-25 '
    "8:44 AM, installed on VM101 by the owner's hand: the 2-hourly state backup waits while a draw is unreleased, or "
    'while it cannot tell, and goes on after the release; he gets a notice after 6 hours of waiting and then every '
    "24. No draw waits today, so today's backups run as before. The script stays outside the repository; this commit "
    'brings the change as a diff, its test file, the install program as a record, the attack and the last read, and '
    'the review (built by Codex; Claude attack l153a, last read s830a: BREAK 0, GAP 1, NIT 4; Gemini X-M1-ITEM8A R1 '
    "in Beta's place: Q1 and Q3 no objection, Q2 and Q4 objections called LIVE, closed by the lead before the "
    'installation). One gap is written down, G1 (row B139). Record '
    '`docs/drafts/m1_item8a_landing_set_s837a/READY_i8a_land.md`. @FILLED@No other row changes. Section 1 counts not '
    'recomputed.').replace("@DATE@", a.date).replace("@FILLED@", hashes)
lines[top:top] = [top_text, ""]
text = "\n".join(lines)
marks = sorted(set(re.findall(r"@(?:DATE|HASH_\w+)@", text)))
if a.final and marks:
    stop(f"open marks: {', '.join(marks)}")
with open(a.out, "w", encoding="utf-8") as fh:
    fh.write(text)
print(f"written: {a.out}; hash filled in for: {', '.join(filled) or 'nothing'}; open marks: {', '.join(marks) or 'none'}")
