#!/usr/bin/env python3
"""The to-do edit of M2, one play by itself behind the sets before it (s862a): notes in rows B40 and B41, a new top line. No new row.

Usage: python3 -I todo_edit_m2.py IN OUT [--date YYYY-MM-DD] [--prev HASH] [--final]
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
if any("m2_play_landing_set_s836a" in line for line in lines):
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
note("B40", (
    '[@DATE@ (lead): for a selfplay play this is settled. `scripts/practice/play_once.py` (LANDED this commit, row '
    'B41) makes `optuna_studies/` in its own checkout and copies `schemas/field_mappings.json` there when the '
    'repository it starts from has that file (`:356-359`, `:374`). Other fresh checkouts still need both by hand, so '
    'this row stays OPEN]').replace("@DATE@", a.date))
note("B41", (
    "[@DATE@ (lead): M2's first piece LANDED this commit: `scripts/practice/play_once.py`, one selfplay play by one "
    "command. In a folder of its own it makes made-up draws, runs Step 1 with RANGE-MINER on this machine's card, "
    'Step 2, Step 3 and one selfplay episode, and writes what it did with file hashes to `report.jsonl`. Codex '
    'cx-lw41 on cx-lt41, Claude attack l154a, Gemini X-M2-PLAYONCE R1 (Q1, Q3 and Q4 objections called LIVE, closed '
    'in s833a and s835a; Q2 no objection), last read s835a BREAK 0, GAP 1. It has not run for real: the first play '
    "needs the owner's yes. Still OPEN: (1) that first real play; (2) WATCHER starts a play while TFM is idle and "
    'takes it back before the next draw (Beta Q3, the idle-time objection); (3) a later play uses what an earlier '
    'one found (today every play has the same draws and the same window). Record '
    '`docs/drafts/m2_play_landing_set_s836a/READY_m2play_land.md`]').replace("@DATE@", a.date))

top_text = (
    "**Brought current @DATE@ at this commit** by the lead: rows B41 and B40 noted, M2's first piece LANDED "
    '(`scripts/practice/play_once.py`: one selfplay play by one command, on made-up draws, in a folder of its own, '
    'Steps 1 to 3 and one episode; Codex cx-lw41, Claude attack l154a, passes s833a and s835a, Gemini X-M2-PLAYONCE '
    "R1 in Beta's place: Q1, Q3 and Q4 objections called LIVE, closed since, Q2 no objection). Nothing starts it by "
    "itself, and no real play has run: the first one, with the owner's yes, is its first use. B41 stays OPEN: "
    'WATCHER does not start or take back a play yet. Record '
    '`docs/drafts/m2_play_landing_set_s836a/READY_m2play_land.md`. @FILLED@No other row changes. Section 1 counts '
    'not recomputed.').replace("@DATE@", a.date).replace("@FILLED@", hashes)
lines[top:top] = [top_text, ""]
text = "\n".join(lines)
marks = sorted(set(re.findall(r"@(?:DATE|HASH_\w+)@", text)))
if a.final and marks:
    stop(f"open marks: {', '.join(marks)}")
with open(a.out, "w", encoding="utf-8") as fh:
    fh.write(text)
print(f"written: {a.out}; hash filled in for: {', '.join(filled) or 'nothing'}; open marks: {', '.join(marks) or 'none'}")
