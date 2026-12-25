## Prior record

**Searches run** (s803a, 2026-12-24, worktree HEAD `ebb6f68`, checked first: `git rev-parse --short=7 HEAD` printed `ebb6f68`):

- `/bin/grep -rlE --exclude=LEDGER.md 'B181|B182|ITEM9[^0-9]|M1 item 9[^0-9]|lx09|lb09|l099a|l013a|test_b181' docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`: 7 files (the to-do, the five F2 exchange files, one U5A review that names B182 as context). Read: rows B181, B182, B184 in full; the U5A hit at its line.
- `ls docs/drafts | /bin/grep -iE 'item9|i09|lx09|lb09'`: nothing. `ls docs/exchange/to_gemini docs/exchange/from_gemini`: no item 9 thread.
- `/bin/grep -n` for item 9 in `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md`: `:65`, `:121`.
- Line reads of `scripts/owner_land.py`, `scripts/gate12_parity_gate.py`, `gate12_launch.sh`, `docs/PHASE6_PREREQS.md`, `docs/REMOTE_NODE_SETUP_CHECKLIST.md`, `deploy_to_rigs.sh`, `docs/PROOF_CORE_LIST.md`; file-name greps for the proof list (`PROOF_LIST_i09.md`, "How the list was made").
- Inputs: `cd ~/s803a_inputs && sha256sum -c --quiet SHA256SUMS_lead`: **exit 0, no output** (all 59 files match).

Documents found that decide or record the subject: rows B181 (`docs/TODO_CONSOLIDATED.md:486`), B182 (`:487`), B184 (`:489`); F2 limits L6-L8 (`docs/exchange/to_beta/X-F2-POINTER-READ_R1_ALPHA_REVIEW_REQUEST_pointer_read_once.md:64-66`); the strategy `:65`, `:121`; `scripts/owner_land.py:87`; `scripts/gate12_parity_gate.py:179`; `docs/PHASE6_PREREQS.md:121-132`. Table with contents: `READY_i09_land.md`, "Prior record".

| Item | Label |
|---|---|
| The landing set for item 9 | NEW (no record of item 9 on main) |
| The one read (B181) | ALREADY RECORDED (`docs/TODO_CONSOLIDATED.md:486`) |
| The damaged case, both halves (GAP-1) | ALREADY RECORDED (B182 for case 1's raising, `:487`; l013a, Gemini Q3, l099a GAP-1) |
| A directly named FIFO | ALREADY RECORDED (F2 L6) |
| NIT-1 to NIT-4, whole file in memory with the count off | ALREADY RECORDED in `ATTACK_l099a.md` and the Gemini review; NEW to the master list |
| The rig copy | ALREADY RECORDED (row B184; `docs/PHASE6_PREREQS.md:121-132`) |
| `docs/PHASE6_PREREQS.md:122-123` cites `REMOTE_NODE_SETUP_CHECKLIST.md:127,133,139` for `scp`, and those lines now hold an `rsync` | NEW, records only |
| Anything that changes a ruling | none |

**Not searched:** the host beyond this worktree, the Kamrui, SER8, the rigs, the private repository, `logs/` (the owner's ruling file), project files outside the repository, READY_lb09 (not given), `tests/test_gemini_relay.py` (named, not opened).

## What was done

Documents only; no line of the package changes. No test, no python file of the repository and no program of the repository was run. Run: `git apply --check` and `git apply` on `git archive HEAD` trees in `/var/tmp/s803a_t` (outside every repository), `sha256sum`, `/bin/grep`, `sed`, and two small text scripts of my own (one builds the proof-list rows from grep facts, one edits a copy of the to-do). Nothing was refused or blocked. No memory stop.

| Brief point | Where | Result |
|---|---|---|
| 1. The package on HEAD | `package_i09_land.diff`; `READY_i09_land.md` "What lands" | applies on `ebb6f68`; the four files hash exactly as READY_lx09 says |
| 2. READY | `READY_i09_land.md` | built, attacked, reviewed, read; 13 limits, one sentence each; GAP-1 whole (limits 1-3) |
| 2. GAP-1 at both places | `READY_i09_land.md` "GAP-1 opened at both places" | **true at both**: the package opens before the size check, so the unreadable file raises `PermissionError`; case 2 catches it as `check_error` (`miner/dataset_authority.py:831-832`), and `scripts/provision_dataset_fleet.py:75` catches only `DatasetAuthorityError`, so the error leaves as a traceback, exit code 1 |
| 3. Exchange | `exchange/`; READY "How the review was closed" and "Landing order" 4 | the ledger line applies on `ebb6f68`; it fails on context if item 7's, 45's or 41's ledger line lands first, and is then added by hand as the new last line |
| 4. To-do | `todo_edit.diff` | applies on `ebb6f68`; B181 to "DONE this commit (2026-12-24)", by hand; B182 keeps the owner's words and gains the limit and its two halves; new top line; the item 49 top line and B204 get `ebb6f68`; no new row |
| 5. Proof list | `PROOF_LIST_i09.md` | 70 lines; 22 of l099a section 6 marked; three files nobody runs plainly named with their reason; NIT-1's rerun rule on line 11 |
| 6. Hand landing | `HAND_LANDING_i09.md` | `miner/dataset_authority.py`, `3c2d853c…e0fa` before, `28f63220…fc80` after; rig copy per `docs/PHASE6_PREREQS.md:121-127` |
| 7. Paths | `landing_paths.txt` | 22 paths, one commit; `owner_land.py` refuses 1 and therefore the whole plan, so the whole commit is made by hand |

## Earlier landings: has a line moved, and do they touch the same files?

Landings named to come first: items 25, 7, 45, 17, round A, 24, 19, 41, B196. On the main of that moment (`M`):

- `git diff --stat ebb6f68 M -- miner/dataset_authority.py tests/attack_s440a/test_s440a_f2_attack2.py tests/test_f2_r3_lookup.py tests/test_b181_dataset_single_read.py window_optimizer.py agents/watcher_agent.py scripts/provision_dataset_fleet.py`: empty means no line the package changes or the limits cite has moved. `git log --oneline ebb6f68..M -- <path>` names the landing that moved one.
- Then `git apply --check -v package_i09_land.diff` on a fresh `git archive M` tree after `git init`, and the four hashes.
- **Same files:** item 41's set (the only one given) touches `docs/TODO_CONSOLIDATED.md` and `docs/exchange/GEMINI_LEDGER.md`, none of the package's four paths. The other packages were not given here, so whether one touches `miner/dataset_authority.py` or a limit's line is not known; the command above settles it. Every landing rewrites the to-do's top lines, and any with a Gemini review adds a ledger line: those two hunks are redone by hand (READY "Landing order" 3 and 4).

## Open for the lead

- `tests/test_gemini_relay.py` (proof line 70): it names `GEMINI_LEDGER`; whether it runs in this proof is the lead's call (item 41's list left it open too).
- The other landings' packages were not given; the overlap check is the command above, run on the main of the day.

Nothing here measures hit rate.
