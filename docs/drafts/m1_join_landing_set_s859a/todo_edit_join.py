#!/usr/bin/env python3
"""The to-do edit of the join of loop and approver, M1 items 25 and 31 (s859a; brought up to date by s886a and s890a).
Usage: python3 todo_edit_join.py IN OUT --prev HASH [--between HASH] [--date YYYY-MM-DD] [--final]
IN is docs/TODO_CONSOLIDATED.md with item 26's edit on it, OUT a new file. --prev is item 26's landing; its
hash goes where item 26's edit still says "this commit". --between is the hash of another landing, before or after
item 26, that left "this commit" in a top line or in a row; without it the script stops and names the rows. Those
may be the console's rows B111 and B112 (and B118, of c6ed5ce, when the console's next edit is not in the list).
Without --date the mark @DATE@ stays; --final refuses to write while one is left.
Every anchor must be there exactly once, or the script stops and writes nothing. No new row. Standard library only."""
import argparse
import re
import sys

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("source")
ap.add_argument("out")
ap.add_argument("--prev", required=True)
ap.add_argument("--between")
ap.add_argument("--date", default="@DATE@")
ap.add_argument("--final", action="store_true")
a = ap.parse_args()

SET = "docs/drafts/m1_join_landing_set_s859a/"
R = SET + "READY_join_land.md"
RULING = "logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt"
AMENDED = ('"The November 30 record-only restriction is amended to allow the learning loop to pass retraining requests '
           'to the existing approval system."')
AT = " at this commit**"
TRACKED = "docs/drafts/practice_run_20261225/CONVERSATIONS_20261225.md"
BETA = ("Beta X-M1-JOIN R1 (2026-12-26): Q1, Q2 and Q5 no objection, Q3, Q4 and Q6 objections called LIVE, corrected by s881a and "
        "read by s883a (BREAK 0, GAP 1, can land), Q7 worded as asked")


def stop(why):
    sys.exit(f"STOP, nothing written: {why}")


for value in (a.prev, a.between):
    if value is not None and not re.fullmatch(r"[0-9a-f]{7,40}", value):
        stop(f"{value!r} is not a commit hash")
if a.date != "@DATE@" and not re.fullmatch(r"\d{4}-\d\d-\d\d", a.date):
    stop("--date is not YYYY-MM-DD")

TOP = (f"**Brought current {a.date} at this commit** by the lead: rows B129, B225, B234, B235 and the item 6 row (loop wiring) "
       "noted, one line added in section 0, the join of the learning loop with WATCHER's approver LANDED, switched off (M1 items 25 "
       "and 31). In a practice run on made-up draws, with `trigger_approver.retrain` at `watcher` in that run's own workspace, "
       "Chapter 13 asks, WATCHER's approver decides, item 26 trains once and compares with the live model, and the same cycle seals "
       "with whichever model is live. Shipped at `person`: nothing of this acts, and real draws are unchanged but for the wording of "
       "Chapter 13's audit-only record. `agents/watcher_dispatch.py`, `agents/watcher_loop.py`, `agents/watcher_trigger_approval.py`, "
       "`chapter_13_triggers.py`, `docs/WATCHER_POLICIES_REFERENCE.md`, `scripts/practice/run_practice_loop.py` and three test files. "
       "The owner amended the record-only rule of 2026-11-30 (2026-12-25 1:21 PM). Built by Claude agents (route s848a, l178a, fitted "
       "to item 26 by l181a, tests again by s857a); Claude attack l185a: BREAK 0, GAP 2, NIT 7, one closed and the others stated as limits; "
       f"{BETA}. Record `{R}`.@FILLED@ No other row changes. Section 1 counts not recomputed.")

BUILD_ORDER = (f"**Rule amended 2026-12-25** (`{RULING}`, 1:21 PM and 1:44 PM; tracked: `{TRACKED}`, sections 8 and 9). The owner, 1:21 PM: {AMENDED} It lands with approval "
               "set to \"person\"; autonomous approval for the 300-draw practice run is authorized separately; \"Real-draw autonomous "
               "approval requires separate owner authorization.\" 1:44 PM: WATCHER may act on Chapter 13 retraining requests without "
               f"LLM approval \"in synthetic practice runs only\". Record `{R}`.")

RULE = ("No manual approvals: loop requests are record-only (two default-off Chapter 13 settings); the approve command is a test "
        "hook only.")
ROW6 = (f" [Amended by the owner 2026-12-25, 1:21 PM: {AMENDED} Built and LANDED this commit ({a.date}) for practice workspaces, off "
        "until `trigger_approver.retrain` is `watcher` there; Chapter 13 still writes a record, and `_watcher_retrain` in "
        f"`agents/watcher_loop.py` hands it over; on real draws the rule stands as it was; `{R}`]")

B129 = (f"[{a.date}: the join of the learning loop with WATCHER's approver LANDED this commit, switched off (M1 items 25 and 31; row "
        "B234): a practice cycle hands Chapter 13's retrain request to the approver of row B225, and row B235's check decides which "
        "model seals. The second practice run turns it on in its own workspace, with the owner's separate yes (2026-12-25 1:21 PM); "
        "nothing changes for real draws, whose autonomous approval needs his separate word. This note adds no gate, wait or "
        f"authority. Record `{R}`] ")

B225 = (f" [{a.date}: the join LANDED this commit (row B234). New here: a request with the word `loop_trigger`, which no language "
        "model has checked, is eligible in a synthetic practice workspace and for its own stream only (owner 2026-12-25 1:44 PM; "
        "`agents/watcher_trigger_approval.py:707-710`); everywhere else it is refused as `UNVERIFIED_PROPOSAL`. The switch stays at "
        "`person`. In a practice run the approver asks the main stop and the run's own STOP, also right before a model goes live, and "
        "refuses each retrain when the model that seals does not stand in the live folder. The pause and the cap are unchanged; the practice run sets the pause to 50 draws in its own workspace. Limits of "
        "the approver seen by attack l185a: every old request is read again at each draw (NIT 6, `:1155-1163`), and after a cut an "
        "approval can stand as \"interrupted\" although its model is live (NIT 7, `:671-673`)]")

B234 = (f" [{a.date}: the join with WATCHER's approver LANDED this commit, switched off (M1 items 25 and 31; rows B225, B235). In a "
        "practice run with `trigger_approver.retrain` at `watcher`, TFM retrains itself without a person: `_watcher_retrain` "
        "(`agents/watcher_loop.py:2121`) writes one bound request per cycle, the approver decides, item 26 compares, and the same "
        "cycle seals with whichever model is live; after a refusal, a failure or a cut the old model seals and the run goes on. "
        "If a new model went live and the loop cannot copy it, the draw stays unsealed until the same command has copied it. New "
        "in the runner: the first model is put where item 26 looks for the live one, a missing input is named before the first draw, "
        "and `--seal-k` seals pools of several sizes. **To turn it on (second practice run, the owner's separate yes):** set the "
        "switch before the first draw (set later, every retrain is refused with the reason and the present model goes "
        "on), make the first model with `--binding-run-id`, and set `retrain_histories.mode` `on`. **Stated limits (record):** "
        "l185a GAP 1 (some wrong settings pass the check before the first draw and every retrain is refused, loudly), GAP 2 (after a "
        "cut `retrain.json` can say \"the old model seals\" when the new one does), NIT 1, 2 and 4 to 7; s883a GAP 1 (one draw can still be "
        "sealed with the old model if the promotion's own line in the journal could not be written), NIT 1 to 4. Shown with stand-ins for Steps 3, 5, "
        f"6, the votes and the clone maker; no real step has run with it. {BETA}. Nothing here measures hit rate; "
        f"`{R}`, `{SET}records/ATTACK_l185a.md`, `{SET}records/READ_s883a.md`]")

B235 = (f" [{a.date}: the join LANDED this commit (row B234): the practice loop now sends its requests to this approver when the "
        "switch is at `watcher`; \"today it sends it no request\" in this row is out of date. Still needed before it goes on: the "
        "first model made after item 26's landing without the last 300 draws and with `--binding-run-id`, and the owner's separate "
        "yes. What the owner has to decide for real draws stays open as this row says]")


def one(lines, start, inside=""):
    found = [i for i, line in enumerate(lines) if line.startswith(start) and inside in line]
    if len(found) != 1:
        stop(f"{len(found)} lines start with {start!r} and hold {inside!r}, want 1")
    return found[0]


def fill(lines, i, old, new):
    """Item 26's hash into line i. True if it was still open there."""
    if lines[i].count(old) == 1 and new not in lines[i]:
        lines[i] = lines[i].replace(old, new)
        return True
    if lines[i].count(old) == 0 and lines[i].count(new) == 1:
        return False
    stop(f"{lines[i].count(old)} times {old!r} and {lines[i].count(new)} times {new!r} in {lines[i][:40]!r}")


def note(lines, number, text, cell=2, first=False):
    i = one(lines, f"| {number} /")
    cells = lines[i].split(" | ")
    if len(cells) != 4:
        stop(f"row {number} has {len(cells)} cells, want 4")
    if first and not cells[cell].startswith("["):
        stop(f"row {number}: the note cell does not begin with a dated note")
    cells[cell] = text + cells[cell] if first else cells[cell] + text
    lines[i] = " | ".join(cells)


with open(a.source, encoding="utf-8") as f:
    lines = f.read().split("\n")
if any(SET in line for line in lines):
    stop("this edit is already in the list")

# 1. Item 26's hash, where its edit left it open.
filled = []
for number, old in (("B129", "M1 item 26 LANDED {}"), ("B225", "M1 item 26 LANDED {}"), ("B233", "M1 item 26 LANDED {}"),
                    ("B235", "DONE {} (")):
    if fill(lines, one(lines, f"| {number} /"), old.format("this commit"), old.format(f"`{a.prev}`")):
        filled.append(number)
top26 = one(lines, "**Brought current ", "M1 item 26 LANDED, switched off")
if fill(lines, top26, AT, f" at `{a.prev}`**"):
    filled.append("the top line")
said = f" Landing hash `{a.prev}` filled in for M1 item 26 ({', '.join(filled)})." if filled else ""

# 2. Another landing that left "this commit" open.
still = [i for i, line in enumerate(lines) if line.startswith("**Brought current ") and AT in line]
rows = [i for i, line in enumerate(lines) if line.startswith("|") and re.search(r"\bthis commit\b", line)]
if (still or rows) and not a.between:
    stop(f"'this commit' is still open in {len(still)} other top line(s) and in row(s) "
         f"{[lines[i][2:14] for i in rows]}; give that landing's hash with --between")
if len(still) > 1:
    stop("more than one other top line says 'at this commit'")
for i in still:
    lines[i] = lines[i].replace(AT, f" at `{a.between}`**", 1)
for i in rows:
    lines[i] = re.sub(r"\bthis commit\b", f"`{a.between}`", lines[i])
if still or rows:
    said += (f" Landing hash `{a.between}` filled in for "
             f"{', '.join(['the other top line'] * len(still) + [lines[i].split(' /')[0][2:] for i in rows])}.")

# 3. The notes, the amended rule and the line in section 0.
note(lines, "B129", B129, first=True)
note(lines, "B225", B225)
note(lines, "B234", B234)
note(lines, "B235", B235)
i = one(lines, "| 6 / 5 ", "Loop wiring: Steps 1-6 as one loop under WATCHER")
if lines[i].count(RULE) != 1 or sum(line.count(RULE) for line in lines) != 1:
    stop("the record-only rule is not there exactly once")
lines[i] = lines[i].replace(RULE, RULE + ROW6)
head = one(lines, "## 0. Build order (owner)")
i = one(lines, "**Order agreed 2026-12-04**")
if i < head or lines[i + 1] != "":
    stop("the line 'Order agreed 2026-12-04' is not where it was")
lines[i + 1:i + 1] = ["", BUILD_ORDER]
top = next((i for i, line in enumerate(lines[:30]) if line.startswith("**Brought current ")), None)
if top is None:
    stop("no 'Brought current' line in the first 30 lines")
lines[top:top] = [TOP.replace("@FILLED@", said), ""]

text = "\n".join(lines)
marks = sorted(set(re.findall(r"@DATE@|<LEAD[^>]*>", text)))
if a.final and marks:
    stop(f"open marks: {', '.join(marks)}")
with open(a.out, "x", encoding="utf-8") as f:
    f.write(text)
print(f"written: {a.out}; item 26's hash filled in: {', '.join(filled) or 'nowhere'}; open marks: {', '.join(marks) or 'none'}")
