#!/usr/bin/env python3
"""todo_edit.py (s717a, 2026-12-23): the to-do edit of the fetch transport's landing.

    python3 -I todo_edit.py TREE LAST_TODO_SHA

Edits TREE/docs/TODO_CONSOLIDATED.md in place. LAST_TODO_SHA is the short hash of the last commit on
main that changed that file (`git log -1 --format=%h -- docs/TODO_CONSOLIDATED.md`). It is a script and
not only a diff, because item 10 lands first and should change the top line and possibly the last row of the
same table; a diff made on 665e8b4 would then not apply. It does four things and refuses (exit 1,
nothing written) when an anchor is not found exactly once or a row number is taken:
  1. the top "Brought current ... at this commit" line gets LAST_TODO_SHA, and a new line goes above it;
  2. every table row that still says "this commit" gets LAST_TODO_SHA (check C2 asks for it);
  3. row C25 (the scraper) gets a dated note: the transport is DONE at this commit; the row stays OPEN;
  4. rows B216, B217 and B218 go after the last row of the table that holds row B200.
Standard library only.
"""
import re
import sys
from pathlib import Path

ROWS = (216, 217, 218)
REPLY = "docs/exchange/from_beta/X-FETCH-TRANSPORT_R3_BETA_REVIEW.md"
READY = "docs/drafts/transport_landing_set_20261223/READY_transport_land.md"


def die(msg):
    sys.exit(f"REFUSED: {msg}")


def main():
    if len(sys.argv) != 3 or not re.fullmatch(r"[0-9a-f]{7,40}", sys.argv[2]):
        die("usage: todo_edit.py TREE LAST_TODO_SHA")
    tree, last = Path(sys.argv[1]), sys.argv[2]
    todo = tree / "docs/TODO_CONSOLIDATED.md"
    lines = todo.read_text(encoding="utf-8").split("\n")

    # row numbers free everywhere under docs/, this landing set left out
    pat = re.compile(r"\bB(%s)\b" % "|".join(map(str, ROWS)))
    for p in sorted((tree / "docs").rglob("*")):
        if not p.is_file() or "transport_landing_set_20261223" in p.parts:
            continue
        m = pat.search(p.read_text(encoding="utf-8", errors="replace"))
        if m:
            die(f"row number {m.group(0)} is already used in {p.relative_to(tree)}; pick new numbers")

    top = [i for i, s in enumerate(lines[:30]) if re.match(r"\*\*Brought current \S+ at this commit\*\*", s)]
    if len(top) != 1:
        die(f"{len(top)} 'Brought current ... at this commit' lines near the top, want 1")
    filled = []
    for i, s in enumerate(lines):
        if s.startswith("|") and re.search(r"\bthis\s+commit\b", s, re.I):
            lines[i] = re.sub(r"\bthis\s+commit\b", f"`{last}`", s, flags=re.I)
            filled.append(s.split("|")[1].strip().split(" ")[0])

    c25 = [i for i, s in enumerate(lines) if s.startswith("| C25 / separate track (scraper;")]
    if len(c25) != 1:
        die(f"{len(c25)} C25 rows, want 1")
    cells = lines[c25[0]].split(" | ")
    if len(cells) != 4:
        die(f"row C25 has {len(cells)} cells, want 4")
    note = (
        "[2026-12-23 (s717a; lands with the transport), M1 item 1, the fetch transport: **DONE this commit.** "
        "`utils/scraper_fetch_transport.py` and six test files `tests/test_scraper_fetch_transport*.py`. Built by Gemini (round 0 and "
        "fix rounds 1 to 5); attacked by Claude agents each round; Team Beta X-FETCH-TRANSPORT R1, R2, R3, the last with no LIVE objection "
        f"(`{REPLY}`). Record and stated limits: `{READY}`. Follow-on rows: B{ROWS[0]}, B{ROWS[1]}, B{ROWS[2]}. "
        "To do when the module is next opened (advisor 2026-12-23 10:56 AM, point b; not a new row): correct the module's sentence "
        "at `utils/scraper_fetch_transport.py:69-74`, which says in effect that no outside text ever reaches an error. It is too wide: "
        "a sleep callback that raises its own chained transport error passes through with its context (Beta R2 Q4, "
        "`docs/exchange/DEFERRED.md`), and a fetch called inside a caller's own active exception carries that outer context. "
        "The transport has no caller yet; nothing is fetched. The rest of this row (the scraper) is still OPEN] "
    )
    cells[2] = note + cells[2]
    lines[c25[0]] = " | ".join(cells)

    b200 = [i for i, s in enumerate(lines) if s.startswith("| B200 / ")]
    if len(b200) != 1:
        die(f"{len(b200)} B200 rows, want 1")
    end = b200[0]
    while end + 1 < len(lines) and lines[end + 1].startswith("|"):
        end += 1
    src = f"`{REPLY}`"
    tail = f"`{READY}`; advisor 2026-12-23, evening (recorded, nothing built); row C25"
    lines[end + 1:end + 1] = [
        f"| B{ROWS[0]} / fetch transport, tests: a short successful lookup is no longer tested (Beta X-FETCH-TRANSPORT R3 Q2, "
        "OBJECTION, THEORETICAL) [track A; lane Scraper] | Round 2's lookup tests had a success case with a one-second deadline; both "
        "now use 30 seconds, so a deadline check that fires too early when less than a second is left passes the runner. Beta, "
        f"{src} line 48: \"Losing the short successful lookup hides a premature deadline check that the submitted transport does not "
        "contain.\" Beta's way to close it, line 79: \"A deterministic check could hold the monotonic clock fixed, complete the in-memory "
        "wrap with a fraction of a second left and require the response. This preserves the short success case without a wall-clock "
        "cutoff.\" Test-only; the module does not have the fault | OPEN, not placed. Nothing built (advisor 2026-12-23) | "
        f"{src} lines 48, 64-79; `docs/exchange/DEFERRED.md`; {tail} |",
        f"| B{ROWS[1]} / fetch transport, tests: a time limit raised only if the socket has `gettimeout` is not caught (Beta "
        "X-FETCH-TRANSPORT R3 Q6, OBJECTION, THEORETICAL) [track A; lane Scraper] | The two fake sockets in the tests have no "
        "`gettimeout`, so a change that first asks for it skips them. Beta, "
        f"{src} line 52: \"A timeout adjustment conditional on a socket getter escapes the new checks in simulation and is absent from the "
        "submitted transport.\" Beta's trial, line 108: \"Giving Main's fake a getter returning its last recorded setting kept clean green "
        "and made Main:3187 reject 4.0.\" Line 110 keeps it apart from the 13 measured lost cases: \"The simulation did not exercise "
        "native TLS or prove a full-runner survivor.\" Test-only; the module does not have the fault | OPEN, not placed. Nothing built "
        f"(advisor 2026-12-23) | {src} lines 52, 97-110; `docs/exchange/DEFERRED.md`; {tail} |",
        f"| B{ROWS[2]} / fetch transport, tests: the wait check clears a thread profiler set before it (Beta X-FETCH-TRANSPORT R3, "
        "additional finding 1; test-only note) [track A; lane Scraper] | "
        f"Beta, {src} line 114: \"The hook clears a pre-existing thread profiler.\" and \"Save and restore the prior threading hook too "
        "(`threading.py:58–70`). I saw no effect on the isolated runner results.\" The place is `_WaitsAfterStop` in "
        "`tests/test_scraper_fetch_transport_attack_s553a.py:264-272`. It matters only if these tests run inside a process that already "
        "profiles its threads | OPEN, not placed. Nothing built (advisor 2026-12-23) | "
        f"{src} line 114; {tail} |",
    ]

    t = top[0]
    lines[t] = lines[t].replace("at this commit", f"at `{last}`", 1)
    got = f" Row{'s' if len(filled) > 1 else ''} {', '.join(filled)} got the landing hash `{last}`." if filled else ""
    lines[t:t] = [
        "**Brought current 2026-12-24 at this commit** by the lead: the fetch transport landed (M1 item 1; "
        "`utils/scraper_fetch_transport.py` and its six test files; Beta X-FETCH-TRANSPORT R3, no LIVE objection), noted in row C25, "
        f"which stays OPEN for the rest of the scraper; new rows B{ROWS[0]} and B{ROWS[1]} (Beta's two THEORETICAL objections) and "
        f"B{ROWS[2]} (the profiler note); record `{READY}`.{got} No other row changes. Section 1 counts not recomputed.",
        "",
    ]
    todo.write_text("\n".join(lines), encoding="utf-8")
    print(f"to-do edit: rows {', '.join('B%d' % r for r in ROWS)} added; hash {last} put in: top line, {', '.join(filled) or 'no row'}")


if __name__ == "__main__":
    main()
