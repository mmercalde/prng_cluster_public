#!/usr/bin/env python3
"""The to-do edit of M1 items 43 and 35 (s855a): rows B109, B129, B175 and B210, a new top line. No new row.

Usage: python3 todo_edit_i43_35.py IN OUT [--date YYYY-MM-DD] [--prev HASH] [--b175-words FILE] [--final]
It reads docs/TODO_CONSOLIDATED.md as IN and writes OUT. It finds its places by anchors, not by line
numbers, and stops without writing when an anchor is missing or stands twice. Without --date, --prev and
--b175-words the marks @DATE@, @HASH_PREV@ and @OWNER_WORDS_B175@ stay in the text; --final refuses to
write while a mark is left. HASH_PREV is the landing before this one: every "this commit" that it left in
the top line and in the table rows gets that hash. --b175-words names a text file with the owner's words of
2026-12-25 that change his ruling of 2026-12-19 on row B175, with their time and place. Standard library only.
"""
import argparse
import re
import sys

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("source")
ap.add_argument("out")
ap.add_argument("--date", default="@DATE@")
ap.add_argument("--prev", default="@HASH_PREV@")
ap.add_argument("--b175-words", metavar="FILE")
ap.add_argument("--final", action="store_true")
a = ap.parse_args()
RECORD = "docs/drafts/m1_item43_35_landing_set_s855a/READY_i43_35_land.md"


def stop(why):
    sys.exit(f"STOP, nothing written: {why}")


def one(rows, what):
    if len(rows) != 1:
        stop(f"{what}: {len(rows)} places, want 1")
    return rows[0]


lines = open(a.source, encoding="utf-8").read().split("\n")
if any("m1_item43_35_landing_set_s855a" in line for line in lines):
    stop("this edit is already in the list")
if a.prev != "@HASH_PREV@" and not re.fullmatch(r"[0-9a-f]{7,40}", a.prev):
    stop("--prev is not a commit hash")
words = "@OWNER_WORDS_B175@"
if a.b175_words:
    words = " ".join(open(a.b175_words, encoding="utf-8").read().split())
    if not words or " | " in words:
        stop("--b175-words: the file is empty or holds a table bar")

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


def status(number, new):
    """Replace the status cell 'OPEN, not built'."""
    i = row(number)
    if lines[i].count(" | OPEN, not built | ") != 1:
        stop(f"row {number}: the status cell 'OPEN, not built' is not there once")
    lines[i] = lines[i].replace(" | OPEN, not built | ", f" | {new} | ")


# 2. Row B109: the loop-back switch is on.
note_first("B109", (
    f"[{a.date} (s855a), M1 items 43 and 35: **LANDED this commit, switched ON** (`watcher_policies.json`, `step1_loopback.mode` "
    "`on`, `step1_manifest_pin` `true`; off with `mode` `off`). A window that failed or a range that is used up is followed by "
    "the next search by itself, at most 3 in a chain, then a halt with a text. This replaces \"The switch stays off\" "
    "(2026-12-11). An ordinary stop in the middle of a window still halts the next start and needs a person (owner 2026-12-10, "
    f"kept). No real run has used it yet. Record `{RECORD}`]"))

# 3. Row B129: the BEFORE SWITCH-ON list, point by point.
note_first("B129", (
    f"[{a.date} (s855a): **the loop-back switch is ON with this commit** (row B109; M1 items 43 and 35). State of the BEFORE "
    "SWITCH-ON list: closed besides round A's points: (1), (2), (12), (13), (14) (l179a, by its tests and by reading). Still open, "
    "stated as limits for the owner: (11) in part: (a) a Step 1 in which every trial is pruned halts WATCHER. By reading this "
    "is so only on the older sieve route (`use_range_miner` false and no persistent workers, `window_optimizer_integration_final.py:2930`). "
    "The shipped route, RANGE-MINER, prunes nothing: there a window without survivors is a completed one and gets its next search. "
    "Two starts within milliseconds on a failed window can still halt each other; the other recorded red tests were not "
    "matched one by one. (4) in part: no test drives the Step 3 trigger with the real Step 3 script, and a program that rewrites "
    "`survivors_with_scores.json` between Step 3 and the count can close a good search. (15) a step that ran can count as nothing "
    "done, if a result file says so; no program is known that writes one. (16) three faults without a test; the code has none "
    "of them. (17) an approved request can be used up though no step ran. Nothing else is added: no gate, wait or authority. "
    "Read l184a, section 5]"))

# 4. Row B175: item 43 landed; one point of the ruling of 2026-12-19 is changed.
status("B175", (
    f"LANDED this commit, switched on (M1 item 43). [{a.date}: WATCHER hands the Step 1 child the record of the dataset version it "
    "froze, with the manifest's digest (`--require-parent-manifest`, `window_optimizer.py` `_locked_step1_dataset`). The child refuses "
    "a record, a name, a folder or a file that does not match, and then uses that version. **Changed against 2026-12-19:** the "
    "child does not read the published pointer afresh any more and does not refuse because the pointer moved on; a search finishes on "
    "the version it was opened on. A corrected draw history (another lineage) stops it with a halt and a text "
    "(`STEP1_SEARCH_VERSION_CORRECTED`, s866a), also when the pointer could not be read at the start (l208a); an ordinary new draw "
    "does not. "
    f"The owner's words for this change: {words}. A Step 1 started by hand without the option "
    f"reads the pointer as before. Record `{RECORD}`]"))

# 5. Row B210: closed.
status("B210", (
    f"CLOSED, LANDED this commit [{a.date}, with M1 items 43 and 35: if the old pin is there and its hash cannot be taken, Step 2 is "
    "refused before it starts (`STEP2_OLD_PIN_UNREADABLE`); only a pin that is truly absent counts as no old pin. It holds with the "
    "loop-back switch on or off. Test `tests/test_watcher_b109_round_b.py`, three cases. Limit: no test has a pin that is a link to itself "
    "(l184a NIT 2)]"))

top_text = (
    f"**Brought current {a.date} at this commit** by the lead: rows B109, B129, B175 and B210 noted, M1 items 43 and 35 LANDED, "
    "switched ON, by the owner's hand (`agents/watcher_agent.py` is hand-landed): a Step 1 search whose window failed or whose range "
    "is used up is followed by the next one by itself, at most 3 in a chain, then a halt with a text; the Step 1 child uses exactly the "
    "dataset version WATCHER froze. Rows B175 and B210 are closed. Built by Codex (up to lu43), corrected by Claude agents (l161a, "
    "l168a, l179a, s866a, l208a, l210a), attacked by Claude (l157a, l165a: each BREAK 1, fixed), Gemini X-M1-ITEM43 R1 in Beta's place: Q5 no objection, "
    "Q1 to Q4 and Q6 objections called LIVE, their defects closed by l179a; read by l184a: BREAK 0, GAP 2, NIT 2, stated as limits; by l201a: BREAK 0, GAP 1, closed by l208a; by l218a: BREAK 0, GAP 1, NIT 2, stated as a limit. "
    f"No real run has used it yet. Record `{RECORD}`. {hashes}No other row changes. Section 1 counts not recomputed."
)
lines[top:top] = [top_text, ""]
text = "\n".join(lines)
marks = sorted(set(re.findall(r"@(?:DATE|HASH_\w+|OWNER_WORDS_\w+)@", text)))
if a.final and marks:
    stop(f"open marks: {', '.join(marks)}")
with open(a.out, "w", encoding="utf-8") as fh:
    fh.write(text)
print(f"written: {a.out}; hash filled in for: {', '.join(filled) or 'nothing'}; open marks: {', '.join(marks) or 'none'}")
