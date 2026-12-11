# ATTACK 2 s187c on B109 fix round 1 (s184b) (2026-12-10, base 2ca1340)

## Prior record

**Searches run**
- `READY_s184b.md`, `ATTACK_s182a.md`, `attack_s182a.py` (this folder), read in full
- `grep -nE '^\| (B109|B129|B130|B94) ' docs/TODO_CONSOLIDATED.md` (`:290`, `:305`, `:325`, `:326`)
- `/bin/grep -rlE "B109|loopback|loop-back" docs --include=*.md`: file names only. The hits outside this folder and the to-do list (`LEADS.md`, `PROJECT_FILE_CATALOG.md`, Beta reviews, changelogs and others) were not read
- `/bin/grep -rlE "watcher_loopback|step1_loopback|loopback_run_passed" docs --include=*.md`: the to-do list and the two READY files
- `/bin/grep -nE "autonom|baseline" docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md` (`:54`)
- `/bin/grep -rnE "OPEN_REASONS|opened_reason"` over `*.py`, `*.sh`, `*.html`, `*.js`
- Main tree, read only: `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:18`

| Item | Label | Record |
|---|---|---|
| WATCHER may open a search with nobody present | ALREADY RECORDED | Ruling above, `:18`; `CLAUDE.md` section 1 rule 3; B129 |
| Stop between the close and the open | ALREADY RECORDED | `READY_s184b.md`, Fix 1 "Remaining gap" |
| WATCHER dies there and no search is left open | ALREADY RECORDED, now run | Same file, Open 6 |
| A pinned restart, or one without the policy's `window_trials`, is refused | ALREADY RECORDED (by reading), now run | Same file, Open 7 |
| A normal end resets N | ALREADY RECORDED as an owner question | Same file, Question 1 |
| BREAKs 1, 3, 4, 5, 6 and 7 below | NEW | |

**Not searched:** the host, ser8, the private repository, `docs/TB_RULING_*` (including the S176/S179 texts), `docs/BACKLOG.md`, chapters, audits.

## Verdict

- **Both round 1 fixes hold in the cases they were built for.**
- **Switch off still equals main.**
- **Switch on is not ready.** BREAKs 1 and 2 matter most once nobody is watching: in one a failing run ends as if it had passed, in the other WATCHER sits idle without a word.

My attack file has 90 tests: 77 passed, 13 failed. The 13 failures are the 8 BREAKs below.

## BREAKs

Tests are in `attack2_s187c.py`. Line numbers are `agents/watcher_agent.py`.

| # | Break | Severity | Test |
|---|---|---|---|
| 1 | **After a halt that is cleared in time, WATCHER stops escalating for the rest of the run** | High | `test_cleared_stop_does_not_disarm_escalation` |
| 2 | **WATCHER killed between the close and the open: the next start does nothing and says nothing** | High | `test_process_dies_in_gap_next_start_recovers` (2) |
| 3 | The open can still refuse after the close | Medium | `test_open_refusal_is_found_before_close` |
| 4 | N can be exceeded: a Step-1-only run resets it | Medium | `test_partial_run_does_not_reset_n` |
| 5 | A valid loop-back is refused if the decision log is lost, or an old line is repeated, after a passed run | Medium | `test_log_lost_after_a_passed_run`, `test_old_record_duplicated_after_a_pass` |
| 6 | Two WATCHERs: the loser halts the winner, or both run the same search | Medium | `test_two_watchers_loser_does_not_halt_winner`, `test_two_processes_one_winner` |
| 7 | A stop in the gap still sends "Next: new window search at Step 1" | Low | `test_stop_in_gap_text_says_stopped` |
| 8 | Restarts that do not match the new search halt | Medium, disclosed | `test_next_start_after_gap_same_command`, `..._daemon_route`, `test_restart_with_policy_window_trials` |

**1. The stopped flag is never cleared** (`:3781`, read at `:3789`).
- The halt file appears during a failing Step 1 and is removed before the loop top, so the run goes on, as it does on main.
- From then on every refusal is treated as a stop. With N = 1, one loop-back used and 0 own survivors, WATCHER ran Steps 1, 2, 3, 1, 2, 3 and ended with no halt.
- It logged `loopback_skipped_stop` where the reason was "1 of 1 loop-backs used".
- Control: without the cleared halt the same case stops at `[1, 1]` and halts.

**2. Death in the gap.** `--run-pipeline` installs no signal handler; only the daemon does (`:4325`). So Ctrl-C or a kill can land between `:1168` and `:1170`.
- State left: the old search closed, none open, no record.
- The next start is the "no open search" clean stop: no child, no halt file, no text.
- Nothing retries until a person opens a search.

**3. Refusal after the close.** The docstring says everything that can refuse is checked first (`:1146`). The ledger's own checks run inside the open.
- A dataset identity with an empty lineage id closed the search, then refused the open. WATCHER did escalate and the text says so.
- UNVERIFIED: whether the real freeze can return an empty field. By reading, a locked database at that moment has the same effect.

BREAKs 2 and 3 and the admitted gap share one cause: the close and the open are two transactions.

**4. N exceeded.** Every Step 5 failed and both loop-backs were used. A run of Step 1 alone then passed, and the next run got two more: 4 in total with N = 2, and no Step 5 ever passed. This follows from the reset rule in READY Question 1.

**5. Valid loop-back refused.**
- Run 1 used 2 and passed. With the log moved away, the ledger fallback counts run 1's two searches against run 2, which halts at its first failing window.
- A repeated old `loopback_to_step1` line after the pass does the same.
- The ledger has no record that a run passed. The error is on the safe side, but it stops an unattended WATCHER.

**6. Two WATCHERs.** N was not exceeded and only one new search was opened.
- If A replaces the search first, B finds it gone, escalates and writes the halt file. That stops A too.
- If both pass the "still open" check together, both are told they opened the new search (10 of 10 forced races), so both would launch Step 1 on the same seeds. I held the two processes at the close to force this; the natural rate is unknown.
- The daemon has a PID file against a second daemon (`:4305`). I saw no such guard for `--run-pipeline`.

## Results by question

### Step 2: the first attack's reproducers

Both PASS: the stop tests (2) and `test_c_restart_does_not_reset`. The whole first attack file gives 61 passed and 6 failed, the same six as READY lists.

### 3a. Stop

I used the real kill-switch class on a test halt file, and real SIGTERM and SIGINT through WATCHER's own handler.

| Where the stop lands | Result |
|---|---|
| End of child, after evaluation, after the count is read, dataset freeze, git call (5 points × 4 stops) | HOLDS: old search open, nothing opened, one `loopback_skipped_stop` line |
| Just before the close, after the close, after the open, at the record, at the text, at the sleep (6 × 4) | The admitted gap, reproduced: old search closed, new one open, one `loopback_to_step1` record, count 1 |
| A child launched after any of the 44 stops | Never |

**What the next start does with that open search**

| Next start | Result |
|---|---|
| Unpinned, same settings | Runs it. Count stays 1. HOLDS |
| The same pinned command | `STEP1_SEARCH_MISMATCH`, halts (BREAK 8) |
| The daemon's call, which passes no settings, after a run that had custom ones | Same refusal, halts (BREAK 8) |

The same three outcomes apply after any restart during a loop-back's search, not only after a stop in the gap. With `window_trials` set in the policy, even the same unpinned start is refused (presented 1, recorded 7).

### 3b. Durable N

| Case | N exceeded? |
|---|---|
| Log deleted, emptied, cut mid-line, cut in half | No |
| Log doubled, each line twice, reversed, junk lines added | No |
| First or last loop-back record missing | No |
| Timestamps backwards in the log, or in the ledger | No: order comes from file position and sequence number |
| Records of another run with other search ids | No: ignored |
| Database restored to before loop-back 2 | No |
| Two WATCHERs | No |
| A Step-1-only run in between | **Yes** (BREAK 4) |
| Log and ledger disagree, and the log line has a correctly recomputed hash | **Yes, by design**: the log wins. The hash catches accidents, not a deliberate edit |

The log cases in the first four rows were run after 1 and after 2 loop-backs, the ledger clock after 2 only. Valid loop-backs refused: BREAKs 1 to 3 do not cause this; BREAKs 5, 6 and 8 do.

### 3c. New open reason: HOLDS

- `OPEN_REASONS` is used only by the ledger's own check and the loop-back. The operator command still writes `"operator"` (`:973`).
- The table has no constraint on the reason, so existing databases accept it. Main's ledger code reads, selects and closes a WATCHER-opened search.
- An operator repeat of a WATCHER search starts a new count at 0.
- Left over: the text at `:2736` still says only the operator opens a search.

### 3d. Switch off: HOLDS

All 40 comparison cases equal main, and both controls behave. The script compares against dcbd478; `git diff dcbd478 2ca1340` touches only `AGENTS.md`, `CLAUDE.md` and the to-do list. The one known exception remains: an extra ERROR line when the policy file is not valid JSON.

## Suites and mutation check

**Suites:** 20 files, side by side, each in its own clone with the work applied.
- 17 pass, including the build's 57 tests and the 8 older `test_watcher_*.py`.
- 3 are red: `test_pwc_backup_stage3`, `test_seed_domain_cursor_amendment`, `test_s172_miner_seed_start`. Clean clones of 2ca1340 fail at the same gates.

**Round 1's gates.** Four checked: `g_stop_before_close`, `g_restart_keeps_count`, `g_edited_record_not_trusted`, `g_stopped_window_is_not_a_pass`. Each passes unmutated, and each goes red on its own mutant, on the intended assertion.

**Nine mutants of mine:** 7 red, 2 survive all gates.
- The first stop check removed (`:3761`). The second check catches the same cases, so it is a spare.
- `count_file` left out of the loop-back record. No gate checks this rule 9 field there.

## What round 2 must still do

**Carried over**
1. The Step 3 trigger cannot fire with the real Step 3 script, and its count charges earlier runs' rows.
2. Hashes on passing counts and on the Step 5 loop-back's evidence.
3. A Step 1 where no trial completes halts instead of looping.

**New or now confirmed**

4. Make the close and the open one ledger transaction, with one winner. This covers BREAKs 2 and 3, the gap, and the double launch in BREAK 6.
5. Clear the stopped flag for each decision (BREAK 1).
6. When another WATCHER has already replaced the search, do not write the halt file (BREAK 6).
7. Let a restart continue the WATCHER-opened search without a person matching the settings (BREAK 8). Carrying stored settings over must respect the rule that pins come only from the operator (`:2698-2700`).
8. Keep "this run passed" in the ledger as well as the log (BREAK 5).
9. Correct the text after a stop (BREAK 7) and the wording at `:2736`.
10. Add gates for the BREAKs above and for `count_file`.

## Questions for the owner

1. Should a run that covers only Step 1 reset the count? I suggest resetting only when a run reaches at least the step that failed. That closes BREAK 4 and keeps the rest of READY Question 1.
2. If the log and the ledger disagree, which wins? Today the log does. Taking the higher number is safer, but it needs round 2 item 8 first, or BREAK 5 gets worse.

## Limits

- Child processes, fleet checks and dataset checks were stubbed, as in the build's tests. No pipeline, rig or GPU job was started by me, and the real halt file was not touched.
- Death in the gap was an exception and a real SIGINT, not a real SIGKILL.
- I changed no build code. Nothing here measures hit rate.

## Files (sha256)

- `attack2_s187c.py` `206a5ec37abc3d6ac4a00bc456614d6aac7353a42a6ef196e52dddfb87f2a776`
- `mutcheck2_s187c.py` `24459c9171f3a1014bb08e878288943b615b47a3a04d21a44c2fdaa5b7991745`
- Attacked: `agents/watcher_agent.py` `e49bfb4cc4c9541cbf5166de6320f2fd6ed3ed6a5ef5d8076923999b2ebf22b9`, `utils/step1_search_ledger.py` `61ad226109f4b6d1f104980620a782ce751be55200d609958d540bdbb4199e93`, `watcher_policies.json` `08dfc12bfa52fc2ecbe589926b955d8062f2ec16eaaa8098a8d7e397a28aac6c` (all equal to READY)
- `logs/s187c/` (git-ignored): `attack1.log` `259c67bee52b93dc2f8d5fc8fd9d58c3ac460657b47432deab7c710c52e06ed5`, `attack2.log` `5ec35402bf1d51fc458726271d38f0f219b0dafab28d9748ca9e3c5a6d015ee7`, `mut2.log` `96f17848c7abd70117d81ecc913065f1bc4d5d55ff4ac49b58ec9cba3804fc28`, `suites.txt` `1abcb499c6e785f8215c1484691a21de9a295b9bddba5b0d40bcb08d77f43111`

Run: `python3 -m pytest -q -p no:cacheprovider docs/drafts/watcher_b109_20261210/attack2_s187c.py` (13 red expected on this build).
