## Prior record

- **Searches** (worktree, `53f2404`): `grep -rnlE 'release_wait|item24|item 24|24 hours|48 hours'` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (takes in the requests), `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, `TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md`, `docs/exchange`; `grep -nE` for item 24's subject in the to-do. The four papers in `records/`.
- **Decides or records the subject:** `docs/exchange/from_beta/X-DESIGN-1219_R1_BETA_REVIEW.md` (the clock starts at the first publication; read by its lines on 24 and 48 hours); row B226 names item 24 as open, and the to-do edit closes that; there was no row of its own. The other hits (chapters 12 and 14, the declared test, the scraper's 24 hours) were seen as file names or by single lines.
- **Labels:** the package, its findings and limits: ALREADY RECORDED (`records/`). On: ALREADY RECORDED (advisor, 2026-12-25, 6:03 PM, from the job; I did not see the ruling itself). NEW: the clash with item 19's tests. CHANGES A RULING: none.
- **Not searched:** the ruling files, hosts, SER8, the private repository.

# READY: M1 item 24, landing with its switch ON

Base: 53f2404354a358b7b78569401072b2d4d0920838, with 26, the join, 27, 19, 4, 43 + 35, 8 and M2 beneath.
Proof and scratch folders: none.

**What TFM can do with it:** a draw that waits for its grade no longer holds the next draw without end. The owner is told 24 hours after its first publication; after 48 hours it leaves as "not counted". A draw graded in time is counted. A stage or release that was killed is finished by the next call, once.

**From when it acts:** practice streams from this landing on; a practice stage called by hand now needs `--primary-arm` and `--delay-config`. The real stream from its first stage, once the owner's `configs/real_stream.json` is there. The first real release and `--backlog` are never timed.

**Still to come for real draws:** a program that asks for the real release again while a draw waits, which is item 16's loop, with `--loop-poll-seconds` above 0.

**What stands on main today stays as it is:** item 6's checks, the owner's first release, the card setting and B179. With `"enabled": false` in `configs/release_wait.json`, 0 of 2,928 steps differ from main (l193a, l196a).

## Open findings, as limits (S = `scripts/stage_release.py`)

| From | Limit | Line |
|---|---|---|
| l196a GAP 1 | A clock set back between a kill and the next stage holds the draw, graded or not, until a person acts; told once | S:1131, S:1358-1360 |
| l196a GAP 2 | Four planted faults are caught by no test (A1, A3, A4, A5); A3 could lose a result | S:1131, S:1631, S:2175, S:1549 |
| l196a NIT 1 | `TIMEOUT_POLICY_DISABLED` is printed too when the settings file is damaged or gone | S:1929-1932 |
| l196a NIT 2 | On `--backlog` he reads the word, no longer which draws or which file | S:2174-2175 |
| l190a GAP 1 | Five kinds of damage by hand are not told by this tool | S:1744, S:1993 |
| l190a GAP 4 | Two more planted faults are caught by no test (F1, F6) | `records/ATTACK_l190a.md`, GAP 4 |
| l190a GAP 5 | A grader that failed stops item 16's loop before it asks for the release | item 16's package |
| l190a NIT 1, 2 | If nobody asks between 24 and 48 hours, notice and release come together; item 16 adds a second kind of notice | the same |
| l188a A to D, GAP 15 | A lost pointer, first version file or intake log, or a file that cannot be opened, can hold a draw until a person acts; he is told on the real stream | `records/READY_l188a.md`, section 6 |
| l188a GAP 13 | Switched on while a draw waits, that one draw is not timed. On before the first real stage, this cannot happen there | the same |

**Corrected by s869a (text only):** S:55 now says "shipped on", and the to-do edit closes item 24 in row B226 with a pointer to the new row. `REPORT_s867a.md` stands as written and still names both as open. `test_stage_release_u3` and item 19's two files ran again on the last tree (335, 90 and 91 passed); the other results in the proof list are from before this one word of the description changed.

## Landing

The package is two files, in this order: `package_i24_land.diff`, then `beside_item19_tests.diff`. The second is in force only behind item 19.

1. `git apply --check -v --whitespace=error-all package_i24_land.diff`, then `git apply`. Ten files, no shift.
2. The same with `beside_item19_tests.diff`, the second package file, in force only behind item 19 (without item 19 it does not apply: leave it out). **It must land with the switch as soon as item 19 is beneath:** without it five of item 19's tests are red, because their stage call lacks the arm and the delay file. With it 181 of 181. Nobody else has read these two test lines.
3. `python3 -I todo_edit_i24.py docs/TODO_CONSOLIDATED.md <new file> --prev <hash of the landing before> --date <day> --final`; the new file goes in the list's place. It also closes item 24 in row B226. The new row is B237 behind 26 and 27; put that number in `commit_message.txt` at `<ROW>`.
4. **`git add -f configs/release_wait.json`.** Git ignores it (`.gitignore:41`). Without it the switch is off.

**Ordinary way.** No path is on the hand list (`scripts/owner_land.py:86-87`) or in `GOVERNED_FILES` (`scripts/gate12_parity_gate.py:174-185`).

**Earlier, on `53f2404` alone:** the package applies; one hunk of `tests/test_practice_loop_item54.py` moves by 3 lines. Leave out step 2; that file then belongs in item 19's landing. Use `--row B237`. The to-do edit of item 26 (`todo_edit.diff`) no longer applies then and must be made anew. In the join and item 27, five hunks move by 1 line; the end result is the same, byte for byte.

**Review:** attacked by l190a (BREAK 1, closed), read by l196a (BREAK 0). I found no Beta review of the code, only of the design.

Nothing here measures hit rate.
