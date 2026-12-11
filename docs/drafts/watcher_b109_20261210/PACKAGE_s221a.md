# PACKAGE s221a: B109, WATCHER's loop-back with its limits (2026-12-10, base 3f1d274)

## Prior record

**Searches run** (clone of main at `3f1d274`)
- All `READY_*.md` and `ATTACK*.md` in this folder: the sections on breaks, limits, open items and tests
- `/bin/grep -rlE "B109|step1_loopback|watcher_loopback|take-over-window" docs --include=*.md`, outside `docs/drafts/`: `docs/TODO_CONSOLIDATED.md`, `docs/SESSION_CHANGELOG_20261206.md` and three exchange files (two on B94, one on R22). No proposal, TB ruling, chapter, audit, backlog, leads or catalog file names this subject
- `docs/TODO_CONSOLIDATED.md`, rows B94 `:302`, B109 `:317`, B129 `:337`
- Owner rulings (main tree, git-ignored): `OWNER_RULING_four_track_lanes_20261209.txt` in full, and the B109 and B94 lines of the three rulings of 2026-12-07 and 2026-12-08

| Item | Label |
|---|---|
| The code, its tests and every open item below | ALREADY RECORDED, sources in the tables |
| Section 5 C: closed-terminal errors still write the halt file after round 5 | NEW as a listed open item, by reading |
| Section 6: what the staged package does not contain | NEW |

No CHANGES A RULING item. **Not searched:** the host, ser8, the private repository, other agents' work folders (except s216a's, and one keyword search in s214a's B94 report).

I ran no test. The counts come from `READY_s216a.md`. I checked the main ones against s216a's logs. Nothing here measures hit rate.

## 1. What the package does

1. Today, when a window leaves too few survivors, WATCHER halts and waits for a person.
2. With this package and its switch **on**, WATCHER goes back to Step 1 and opens a new window search by itself.
3. It does so when Step 1 or Step 3 leaves fewer than 50 of the run's **own** survivors, or when Step 5 exits with code 3 (every model family failed).
4. The failed search is closed and the new one opened in one ledger transaction: both happen or neither does.
5. The new search carries no pins and starts at the failing run's first seed.
6. At most 3 loop-backs are allowed in a chain. Then WATCHER halts and sends a text. A restart does not reset the count.
7. Only a search opened by the operator, or a window that passed Step 5 with a newly written model, starts a new count.
8. WATCHER notes each window in its decision log before Step 1. If it dies, the next start deals with that window.
9. A start from Step 1 beside another living WATCHER that has the window is refused, with a text. The approved request stays pending.
10. A person's stop is respected: no search is opened after it, except in the short gap of open item "stop during the ledger wait" (section 5 B).

## 2. It lands with the switch off

`watcher_policies.json` ships `step1_loopback.mode: "off"`. Turning it on is a separate step, after section 5.

**Switch off equals main, as measured:**

| Comparison | Result | Source |
|---|---|---|
| 10 scenarios under 4 policy files | **40 of 40** equal, both controls behave | `READY_s216a.md`, Tests |
| The fifth attack's 17 situations under 3 policy files | **51 of 51** equal | Same |

- Compared: child commands, decision log, texts, halt text, retry counts, search state, log lines, console output and files.
- The 40 cases were compared with `agents/watcher_agent.py` of `da96766`, the 51 with that of `3f1d274`. `git diff da96766 3f1d274` shows no change in `agents/`, `utils/` or the policy file.

**Known differences with the switch off:**
1. If the policy file cannot be used, there is one extra ERROR line (`ATTACK5_s211a.md` section 5).
2. The ledger's refusal text for an unknown open reason lists one more reason (same section).
3. `--help` shows one more option, `--take-over-window`. With the switch off it does nothing and says nothing (by reading).

**Not compared:** the exit code of the `watcher_agent.py` command itself. Round 5 changed those lines (`agents/watcher_agent.py:5465-5468`, `:5521-5526`). By reading, the new exit code 3 needs an answer that only the switched-on path gives.

## 3. The new option and the idle-daemon block (switch on only)

- **The block:** a daemon whose run was stopped in the middle of a window, and which then sits idle, makes WATCHER refuse every other start from Step 1 on that search. There is no time limit.
- **When it can happen today:** only with `test_mode` and `auto_approve_in_test_mode` both on. Both ship as false.
- **How it ends:** the daemon ends, runs from Step 1 itself, or a person uses the new option:
  - `watcher_agent.py --run-pipeline --take-over-window`: the window is judged now
  - the same with `--start-step 2` to `5`: the run goes on with the window
- **Only a person at the command line can use it.** The approval route and WATCHER itself cannot.
- **It must not be used while the named process is working.** The text says so. WATCHER does not check it.

Source: `READY_s216a.md`, "Idle daemon"; `ATTACK5_s211a.md` section 4.

## 4. Tests, as reported by s216a

| Suite | Result |
|---|---|
| `tests/test_watcher_b109_loopback.py` | 219 of 219 |
| Fifth attack's file | 92 of 92 (12 were red on round 4) |
| Fifth attack's 15 mutants | 15 red |
| 19 other suites | 16 pass. The 3 red ones are red on clean main with the same failure lines |
| All attack files together | 41 red, plus 1 unstable. 29 matter only with the switch on (section 5), **0 with the switch off**, 12 are out of date |

Two replaced tests still need the lead's yes (`READY_s216a.md`, "For the lead").

**Not run:** a real pipeline, a GPU, a rig, real training, the live search ledger, real texts. Child processes, fleet, dataset checks and Telegram were stubbed. The killed, hung and idle WATCHERs were real processes. The full fresh-copy proof has not been run.

## 5. Open before the switch can go on

### A. The record says these are needed first

| # | Item | Red tests | Source |
|---|---|---|---|
| 1 | **Step 5 has no exit code 3.** When every family fails it exits 0 (`meta_prediction_optimizer_anti_overfit.py:464`), so that loop-back never fires. Owner ruled it 2026-12-07; not in the B94 package under review | - | `READY_s216a.md`, "Still needed"; `ATTACK4_s197a.md` section 8 item 6 |
| 2 | **`chapter_13_triggers.py:717-725` treats a refused start as a success:** it starts its cooldown and logs success. Its default Steps 3, 5, 6 are never refused; a list with Step 1 could be. Needed before WATCHER starts runs by itself (B129) | - | `READY_s216a.md`, Limit 2; `ATTACK5_s211a.md` section 2, BREAK 4 |
| 3 | **Earlier break 4:** an old failure note replaces a search that has since passed | 2 | `ATTACK3_s192a.md` section 2; `ATTACK4_s197a.md` section 8 |
| 4 | **Earlier break 5:** health retries lift the limit of 3. Not reachable with 0 retries as shipped. Refusing the switch while retries are above 0 is enough | 1 | Same |
| 5 | **Earlier break 6:** a pass after a restart at a later step is not recorded, so the count is not reset | 1 | Same |
| 6 | **The sixth attack (s220a), on round 5.** It ran while this was written. Its result goes in the request, section "Sixth attack" | - | `READY_s216a.md`, "Still needed" |
| 7 | Decide whether an idle daemon should settle its own window when its run stops | - | `ATTACK5_s211a.md` section 10 item 5 |
| 8 | Set `window_trials`. A run pinned to 1 trial would otherwise search again with 1 unpinned trial | - | `READY_s180c.md`, question 3 (a suggestion) |

### B. Recorded open, not marked as needed first

The 29 switch-on tests are the 4 in table A and these 25.

| Item | Red tests | Source |
|---|---|---|
| The Step 3 trigger cannot fire with the real Step 3 script, and its count can charge earlier runs' rows or accept an old file | 2 | `ATTACK_s182a.md`, BREAK 2 and section b |
| No file hashes on a passing count or on a Step 5 loop-back (rule 9) | 2 | Same, BREAK 4 |
| A Step 1 where no trial completes halts instead of looping | 1 | Same, BREAK 5 |
| After a stop in the gap, the text still says "Next: new window search" | 1 | `ATTACK2_s187c.md`, BREAK 7 |
| A restart whose settings do not match the new search halts | 3 | Same, BREAK 8 |
| Two WATCHERs: the loser's halt file can stop the winner. Now only if both start within milliseconds | 1 | Same, BREAK 6; `READY_s216a.md`, Limit 1 |
| The pass record has no step or run number and can be written twice | 2 | `ATTACK3_s192a.md`, BREAK 8 |
| One failed log write turns a passing Step 5 into a halt | 1 | Same, BREAK 9 |
| The text "nothing was closed or opened" can be false | 1 | Same, BREAK 10 |
| The ledger can replace a search that is no longer current | 1 | Same, BREAK 11 |
| Stop during the ledger wait (up to 30 s): the new search still opens, nothing is launched | 1 | `ATTACK4_s197a.md`, BREAK 7 |
| Another entry named `best_model*` hides a real pass | 3 | Same, BREAK 8 |
| The pass check trusts only the model's file name, and a Step 5 still writing can mislead it | 6 | Same, BREAK 9 and the text below it |

### C. Recorded open, with no valid red test

| Item | Source |
|---|---|
| If the decision log is lost after a passed run, a valid loop-back is refused. The ledger does not record that a run passed. Its old tests are out of date, so none of the 29 covers it | `ATTACK2_s187c.md`, BREAK 5; `ATTACK3_s192a.md` section 6 item 8 |
| A WATCHER with the switch off leaves no note, so others cannot see it | `READY_s204a.md`, Limit 2 |
| A run by hand at Step 2 or later beside a living WATCHER is not refused | Same, Limit 3 |
| If the text fails and the halt file cannot be written, only the traceback is left | Same, Limit 5 |
| Low disk between two steps or at start is silent, as on main | Same, Limit 7 |
| Any system error, such as a closed terminal, still writes the halt file and so stops other WATCHERs. Round 5 corrected only the text (`agents/watcher_agent.py:3992-4012`, `:4529-4532`, by reading) | `ATTACK5_s211a.md`, BREAK 6 |
| A refused request waits for `--approve` while that WATCHER lives. After a restart the daemon tries it once more | `READY_s216a.md`, Limit 3 |
| A WATCHER that was taken over and wakes up still runs steps on the same files | Same, Limit 4 |
| For a window finished with the switch off, WATCHER cannot see who ran the steps | Same, Limit 5 |
| If WATCHER dies right after Step 3 or 5 fails, the next start halts instead of looping | `READY_s193a.md`, "Also open" 6 |
| A retrain that writes a byte-identical model is not counted as a pass | Same, 9 |
| Two mutants of the fourth attack still survive. The third attack's survivors were not re-checked by me | `READY_s204a.md`, Tests; `ATTACK3_s192a.md` section 5 |
| Each loop-back is a full GPU Step 1 without the manual checks between runs, and one approved Steps 1-6 request covers up to 1 + 3 searches | `READY_s180c.md`, question 6; `ATTACK_s182a.md` section e |
| Old wording: `agents/watcher_agent.py:2869` still says only the operator opens a search | `READY_s184b.md`, open item 8 |

## 6. Files (sha256)

All 33 files are byte-equal to s216a's work folder (`cmp`), and the values in `READY_s216a.md` match.

**The change itself (4 files).** Michael applies `agents/watcher_agent.py` by hand.

| File | sha256 |
|---|---|
| `agents/watcher_agent.py` (+794, 10 replaced) | `ae56091b46639a60d59ed7ae10d93280202f30cdb1bf04d09ebce08124d01eb6` |
| `utils/step1_search_ledger.py` | `ccf50bd56aeacc4652ffc52407b1913b946158a892d397f5b089b37115f2d4b7` |
| `watcher_policies.json` | `55925c6d3f38cd0ea9b3f9ba65da22bfd176f74983685ce3d37ddadeb803cc72` |
| `tests/test_watcher_b109_loopback.py` (new) | `d9cf81af1ac2a6c60c7862ca97f4e8b646b66992cdf9a28460f46c45cf33360e` |

**Records, in `docs/drafts/watcher_b109_20261210/`**

| File | sha256 |
|---|---|
| `watcher_agent_s216a.diff` (**the one to apply**) | `4474c9b080b0178659714434636602d252bf909c4107f7aaf5bae21e21ca1427` |
| `READY_s216a.md` | `e1eed30b74b0efd177e98a518ad422c6d4089f317952128fdd57f3e91a65f3e8` |
| `READY_s204a.md` | `543161c0fb72f5c489a0644e9f78e4a33adadd86c874f9f3ad43b33383e9b26d` |
| `READY_s201a.md` | `fe8620206bde0838b6e43dfbda30aa6b517bc59c8877a4990d120945235aa0bb` |
| `READY_s193a.md` | `cef7ab15b7ea705d626f554d70b80ffb66295780d8cd1dbbb5ab700457cbd21d` |
| `READY_s189a.md` | `eb6684a5ba2fe68228047b0c6da02eb66203dcacf43921b96637c812742396fe` |
| `READY_s184b.md` | `27f614232978cf760e2bc26d5d7b8631953c7ce2c628fa5360af61c530bc0c18` |
| `READY_s180c.md` | `0bf612c7142863173225cd83434f9ec7a6e17b569dccaabe0d24a3a789e488b0` |
| `ATTACK_s182a.md` | `b03ec04b90d81b8b678f27358beddadb5b52857727d7fb04b036cb08d3b5edc7` |
| `ATTACK2_s187c.md` | `a91ed18b88d9d9bc13644a21d424e830e17bc6f368c9a6dc743b17f06c3519ea` |
| `ATTACK3_s192a.md` | `e1c5a8d40c2acee3791a1ce806319417f4333619b09e4bd489f302c6f40008eb` |
| `ATTACK4_s197a.md` | `e161da065da90d22ac753cf66fb780163d8e6455f3d41287a4a65d960e6d8e84` |
| `ATTACK5_s211a.md` | `27caa50acd0214e2541d80efd7b1d008ec9b9cb5d503360fbef94fb40f3403eb` |
| `attack_s182a.py` | `1a781348ac56f13040cdf47ce433150c596c6cc6472243eee83fe1bce8e519d3` |
| `attack2_s187c.py` | `206a5ec37abc3d6ac4a00bc456614d6aac7353a42a6ef196e52dddfb87f2a776` |
| `attack3_s192a.py` | `8c9a6a2e8fc26099bc016cbb9e13dbc3a546bfdfd6931f430449a9d0fa304307` |
| `attack3_replacement_s216a.py` | `e261b7d23dfa8c6fc3e5beb70bc323ef290f7f1b88a9d5ffe3ad9b8b6303c8ce` |
| `attack4_s197a.py` | `cf3cb119f72a8b64d88dd4b1bc31e02fee2c02a0bb15bc2958450edd7e81f410` |
| `attack4_replacements_s204a.py` | `6f4af9e7e3f0b47aa1186c06f2f6d3c1a92942e3bb46ae04308b346b9ac0096d` |
| `attack5_s211a.py` | `0101571104fe5c5ac5ec2cad5bc79eb9a3663c981f14ea6fe0c7122615a0fd7b` |
| `mutcheck2_s187c.py` | `24459c9171f3a1014bb08e878288943b615b47a3a04d21a44c2fdaa5b7991745` |
| `mutcheck3_s192a.py` | `8beda7588d63f480c953ffa2f5aaa44705ec7923fa93b19049b2922d100e94e2` |
| `mutcheck4_s197a.py` | `e2d3245a10f751bee9e0643e01eef582ab60d5ee5d25eace884f049ace9e2087` |
| `mutcheck5_s211a.py` | `ad74e1cf18e95c6d8f5ff0928d43d59ac1c094a79c759d38c238b41fead97f40` |

**Superseded, kept as history. Do not apply.**

| File | sha256 |
|---|---|
| `COMPANION_open_reasons.diff` (now part of the ledger change) | `ff6b256a5c7621962862891e88a66515ee2a2cf941ddcdd806f45b7f250d83fd` |
| `watcher_agent_s184b.diff` | `2306c28696f8432d2552fdc1f072fcf5a3e6e3c5b50f7434627bb7fb59e53b2d` |
| `watcher_agent_s189a.diff` | `c4cff39ac4d53c65d15b7b8cd7bb589fefb4b1370a3ddda002189fc3fa2410ca` |
| `watcher_agent_s193a.diff` | `555b14a9cf858f85792bb10ac82fdf6db1fded99d1466498e4c40a98e01dace0` |
| `watcher_agent_s204a.diff` | `27f947d57ae39b15570b4fd8fe7bddb9982119499f2bb1aba0717ed7da567e2a` |

s221a adds this file, the request `docs/exchange/to_beta/X-B109-LIMITS_R1_ALPHA_REVIEW_REQUEST_watcher_loopback_limits.md`, and `READY_s221a.md`, which lists their hashes.

**Not in the package, because `logs/` is git-ignored:**
- The test logs, in `/home/michael/.local/state/api-agents/worktrees/20261210-182942-s216a/logs/s216a/`.
- `logs/s204a/off_vs_main.py` (sha256 `0fd68fdcdb48ab569d51d5c9d9e337cb6e97201961b7c1cdc5b1a6e986500328`), the script behind the 40 of 40. The same 40 cases are in `attack_s182a.py`, compared there with commit `dcbd478`, whose `agents/watcher_agent.py` is identical to that of `3f1d274`.
- `mutcheck_s182a.py`, which `ATTACK_s182a.md` names.
