#!/usr/bin/env python3
"""The to-do edit of M1 item 27 (s858a, from s853a): one new row, a note in row B129, a new top line.

Usage: python3 todo_edit_i27.py IN OUT [--date YYYY-MM-DD] [--prev HASH] [--row B236] [--final]
It reads docs/TODO_CONSOLIDATED.md as IN and writes OUT. It finds its places by anchors, not by line
numbers, and stops without writing when an anchor is missing or stands twice. Without --date and --prev
the marks @DATE@ and @HASH_PREV@ stay in the text; --final refuses to write while a mark is left.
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
ap.add_argument("--row", help="the new row's number, for example B236 (default: the next free one)")
ap.add_argument("--final", action="store_true")
a = ap.parse_args()


def stop(why):
    sys.exit(f"STOP, nothing written: {why}")


def one(rows, what):
    if len(rows) != 1:
        stop(f"{what}: {len(rows)} places, want 1")
    return rows[0]


lines = open(a.source, encoding="utf-8").read().split("\n")
if any("m1_item27_landing_set_s85" in line for line in lines):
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


# 2. The new row, behind the row with the highest B number.
have = {int(m.group(1)): i for i, line in enumerate(lines) if (m := re.match(r"\| *B(\d+) / ", line))}
if not have:
    stop("no B row found")
new = a.row or f"B{max(have) + 1}"
if int(new[1:]) in have:
    stop(f"{new} is taken")
lines.insert(have[max(have)] + 1, (
    f"| {new} / a regime day recorded and asked for, and no draw sealed a second time after a broken-off day, M1 item 27 "
    "(row B129; owner 2026-12-24 12:14 PM and 4:17 PM) [track A; lane WATCHER; M1] | `agents/watcher_loop.py` (+511/−49), "
    "`watcher_policies.json` (the block `loop_regime_search`, `mode` `off`), `tests/test_watcher_loop_lane_a.py` (G48 to G57; "
    "planted faults MA63 to MA91), `tests/test_b140_loop_staged_name.py` (item 17's count map), `tests/test_loop_entry_replay.py`, "
    "`tests/test_practice_loop_item54.py` and `tests/test_practice_streams.py` (its list of who may name the practice programs). **Acts at once, with the switch off:** a read error of `decision.json`, "
    "`pre_seal.json` or `c13_result.json` refuses that start with `CYCLE_RECORD_UNREADABLE` and the next start goes on; a lost or "
    "damaged `decision.json` or `pre_seal.json` no longer leads to Step 6 a second time for a sealed draw (`seal_class` looks for "
    "the draw in the whole ledger, `_seal_without_decision`); in l146a's runs no read error, damaged file or kill gave a draw a "
    "second line (main: 34 of 117 damaged-file cases). **In a practice run (item 54, row B234)** the advice after a broken-off "
    "grade, a half-written seal or an unreadable record names `scripts/practice/run_practice_loop.py`, because a practice "
    "workspace refuses `--loop` (l180a). **With `replay`:** a Chapter 13 regime proposal in a replay workspace with pinned "
    "histories is recorded in `decision.json` and `pending.json`, printed with the reject and approve lines, and held; an approval "
    "answers `REGIME_DISPATCH_UNAVAILABLE`. **ON waits for** item 16's second round to start the full rerun (READY_i27_s819a limit "
    "1: B175 and the open hash items, B35); the first loop run after it, with the owner's yes, turns it on. **Goes to M1 item 16, "
    "third round:** a read error of `context.json` or `pending.json` (limit 39) or of G3's files (`c13_request_audit_only.json`, "
    "`grade_call.json`, `train_history.json`, `holdout_history.json`, and the receipts write at `pool_contract.py:482`) still "
    "stops the loop for good, the one-line stop `readback_mismatch` after a kill before `pre_seal.json` gives no advice outside "
    "practice (G2), and four changed lines are held by no test (G4: L01, L03, L14, L18). Every other limit: READY_i27_land, "
    "\"Limits\" | "
    f"LANDED this commit ({a.date}), the switch off. Built by s812a, then s819a on `7569cf9` (owner's yes, 4:17 PM); attacked by "
    "l146a on `7fae296` (BREAK 0, GAP 5, NIT 5); Beta X-M1-ITEM27 R1: Q5 and Q6 OBJECTION (LIVE), both closed by s819a; Q1, Q2, Q3 "
    "SUGGESTION (Q1 built in part); Q4, Q7 NO OBJECTION; joined with item 54 by s828a; four red cases of item 54's test file closed "
    "by l180a (three were the test's own; beside the fourth the practice advice was wrong and is corrected), read by the lead, not "
    "attacked; refitted by s858a behind the join of the loop with WATCHER's approver (items 25 and 31), text and one test list only | `docs/drafts/m1_item27_landing_set_s858a/READY_i27_land.md`; `docs/drafts/m1_item27_landing_set_s858a/records/`; "
    "`docs/exchange/to_beta/X-M1-ITEM27_R1_ALPHA_REVIEW_REQUEST_regime_day.md`; "
    "`docs/exchange/from_beta/X-M1-ITEM27_R1_BETA_REVIEW.md`; rows B129, B175, B35, B232, B234 |"))

# 3. Row B129.
note_first("B129", (
    f"[{a.date} (s858a): M1 item 27 is row {new}, LANDED this commit with `loop_regime_search.mode` off. On the activation "
    "checklist: the switch goes to `replay` only after item 16's second round can start the full rerun; until then the first regime "
    "day waits for a person and even an approval in time answers `REGIME_DISPATCH_UNAVAILABLE`. What the attack l146a left open "
    f"goes to item 16's third round (row {new}). Nothing else is added: no gate, wait or authority. Record "
    "`docs/drafts/m1_item27_landing_set_s858a/READY_i27_land.md`]"))

top_text = (
    f"**Brought current {a.date} at this commit** by the lead: row {new} new, row B129 noted, M1 item 27 LANDED "
    "(`agents/watcher_loop.py`, `watcher_policies.json` and five test files). With the switch off, a cycle of WATCHER's loop that "
    "broke off goes on after a read error, a lost or damaged `decision.json` or `pre_seal.json`, or a kill, and in "
    "the attack's runs none of these gave a draw a second ledger line (owner 2026-12-24 12:14 PM; a draw sealed by hand beforehand "
    "is still sealed again, limit 40 of the record); in a practice run the advice names the practice commands. "
    "The switch `loop_regime_search.mode` ships `off`; `replay` records a regime day in a replay workspace with pinned histories and "
    "asks a person, and an approval answers `REGIME_DISPATCH_UNAVAILABLE` until item 16's second round can start the full rerun. "
    "Built by s812a and s819a, joined with item 54 by s828a and l180a, refitted behind the join by s858a; attacked by l146a, BREAK 0, GAP 5, NIT 5 (before l180a); Beta "
    "X-M1-ITEM27 R1: Q5 and Q6 OBJECTION (LIVE), both closed, Q1 to Q3 SUGGESTION, Q4 and Q7 NO OBJECTION. Record "
    f"`docs/drafts/m1_item27_landing_set_s858a/READY_i27_land.md`. {hashes}No other row changes. Section 1 counts not recomputed."
)
lines[top:top] = [top_text, ""]
text = "\n".join(lines)
marks = sorted(set(re.findall(r"@(?:DATE|HASH_\w+)@", text)))
if a.final and marks:
    stop(f"open marks: {', '.join(marks)}")
with open(a.out, "w", encoding="utf-8") as fh:
    fh.write(text)
print(f"written: {a.out}; hash filled in for: {', '.join(filled) or 'nothing'}; open marks: {', '.join(marks) or 'none'}")
