# Changes from DESIGN_NOTE_U34B_s195a.md (v1) to DESIGN_NOTE_U34B_v2.md (s257a, 2026-12-11)

v1 sha256 `89a06ca30005cb0199e750251fc36d44fa458aea4f2c4f56b99276f3dbbc9967`, base `9d17f3a`. v2 base `6ccc4f3`. Documents only.
Owner entry = `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:302-318` (2026-12-11 07:28); lead note `:319`.

## 1. The owner's decisions

| Place in v2 | v1 said | v2 says |
|---|---|---|
| Header | - | his four items, word for word, and where each is entered |
| Prior record 2 and 3 | budget restart "Needs the owner. The fallback changes nothing" | DECIDED; new rows for the owner entry and for decisions 2, 3 and 4 |
| 3.4 | option A recommended | option A DECIDED for the first build; it names the cause |
| 4.2 step 5 | close report: result and log hashes | also the cause |
| 4.5 (new) | - | what is named for a failed commit and for a dead worker, and where it is read |
| 5 Q1 | the rig starter is "a later part of the build" | part of the build order, DECIDED |
| 5 Q7 | option B recommended; "If B is not accepted, build A" | option B DECIDED; that fallback sentence is removed. Records the certified rule, his words, why (lead note, marked as such), what stays, and which texts follow the code |
| 5 Q8 | option A recommended | option A DECIDED; it names the cause |
| 5 Q12, 6, 7 | "only with Q7 option B"; "restart rule per Q7" | decided wording |
| 6.1 | "Recommended ... `per_trial` on the rigs until a rig test says otherwise" | DECIDED; reason L-7; `keep` on a rig needs the owner's word |
| 8.1 | A17 names the worker; no gate for a failed commit | A17 also names the cause, with a second mutant; new gate A22 (failed commit, three arms, three mutants) |
| 8.2 | step 8 proposed, stopgap offered "with the owner's yes"; step 1 "after telling the owner" | step 8 DECIDED, stopgap "Not chosen"; step 1 after the current relay queue; step 9 says `keep` on the rigs departs from decision 2 |

## 2. Found while doing this (by reading, not run)
- The error text of a failed commit delivery is in no record today: `commit_trial` returns it on its event (COORD:8725-8738) and
  `serve_trial` drops that value (COORD:10670). "Name the cause" therefore needs a small coordinator change. Entered in 4.5,
  Prior record 3 and section 9.
- The Step 1 error cannot serve as the cause: after an ordinary abort it speaks of missing threshold provenance (STEP1:1385-1393).
- No gate drives the Q7 restart itself. v1 had the same gap. It is stated in 8.1 and asked in the Beta request (Q1). Not filled,
  because the brief allows no other change of substance.

## 3. Anchors corrected

| Anchor | v1 | v2 | Why |
|---|---|---|---|
| WATCHER's SIGTERM, 1 s, SIGKILL | `agents/watcher_agent.py:3434-3443` | `:3771-3780` | B109 moved it; the text is the same |
| Row B37 | `docs/TODO_CONSOLIDATED.md:236` | `:246` | list edited since |
| Row B104 | `docs/TODO_CONSOLIDATED.md:304` | `:314` | list edited since |
| Part B section 7 | `:174-191` | `:175-191` | `:174` is blank |
| Part B, owner constraint | `:176-178` | `:177-179` | off by one in v1 |
| S156 ownership | `:134-136` | `:132-134` | off by two in v1 |
| PWC launch token | PWC:256-273 | PWC:258-273 | two blank lines in v1's range |

Added: FF `:1883-1884` (section 14), WORKER:1918-1921, COORD:1930-1945, 1968-1975, 8725-8741, 10670, STEP1:1385-1393.
All other anchors were read on `6ccc4f3` and stand. `git diff --quiet 9d17f3a 6ccc4f3` is clean for `miner/`, `tests/test_s172*`,
STEP1, PWC, `scripts/`, the fact file, LEADS and the operating design.

## 4. Form
Searches repeated on `6ccc4f3` and recorded. Two non-ASCII characters replaced (`...`, and "none" for a dash).

## 5. Not changed
Every UNVERIFIED item of v1 section 9 (one added). M1 to M5. The wire format, worker states, token check, cancel and reap, the
other 12 answers, and all other gates. Q3 stays parked (B104).
