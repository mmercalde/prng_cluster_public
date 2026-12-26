BUILT: yes

Base: `63c72d7dc130d791a54974583f5d7ef58e6820c1` (first command: `git rev-parse --short=7 HEAD` printed `63c72d7`).
Proof and scratch folder: `/tmp/l161a_work` on kamrui, removed at the end of the job. The numbers below are what remains of it.

**One repair is needed on kamrui before anything else. I caused it.** The shared repository's `.git/config` now says `core.bare = true`.
`git status` in `/home/michael/distributed_prng_analysis` therefore fails with "this operation must be run in a work tree". Linked worktrees, `main` and all other refs still work.

- Cause: my script handed this worktree's git folder to the main-side test runs. `tests/test_switch_check.py` makes its own small repository, and wrote into ours instead (2026-12-24 21:00:48).
- It also made a stray commit `e83bfc2c35` "fixture" on this worktree's detached HEAD. I set HEAD and index back to `63c72d7`; the working files were unchanged by sha256. No branch or ref holds that commit; the loose object remains.
- Not repaired by me, because this job forbids `git config`. After a look at the file: `git -C /home/michael/distributed_prng_analysis config core.bare false`. The value was very probably `false` before; I have no copy of the old file.

## Prior record

Searches, run in this worktree with `S='B109|B129|B175|loop-back|loopback|search range|next search'`:

| Command and scope | Hits |
|---|---|
| `grep -lE "$S" docs/PROJECT_FILE_CATALOG.md` | 1 line, about `BACKLOG.md`, not this subject |
| `grep -lE "$S" docs/TB_RULING_*` (holds `TB_RULING_REQUEST_*`) | 1 file, S150, not this subject |
| `grep -lE "$S" docs/PROPOSAL_*` | `PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md` |
| `grep -lE "$S" docs/CHAPTER_* docs/*_AUDIT.md` | none |
| `grep -nE "$S" docs/TODO_CONSOLIDATED.md` | 45 lines; rows B109 (`:440`), B129 (`:460`), B175 (`:506`) |
| `grep -nE "$S" docs/BACKLOG.md docs/LEADS.md` | 3 and 1 lines, about a network loopback, not this subject |
| `grep -rlE "$S" docs/exchange` | 71 files; the ones on this subject are X-B109-LIMITS R1 and X-B129-ROUND-A R1. I listed the 71 and did not read each |

| Item | Label |
|---|---|
| Step 1 finishes a search on the version it was opened on | ALREADY RECORDED: the PROPOSAL above, `:210` |
| Steps 2 to 6 use the run's own version (BREAK 1) | NEW; as on main |
| A failed window gets a next search, limit 3 for each chain | ALREADY RECORDED: rows B109 and B129 |
| The switch ships ON | CHANGES A RULING: row B109, 2026-12-11, "The switch stays off". Changed by the owner on 2026-12-24, in this brief |
| A used-up range gets a next search (GAP 4) | CHANGES A RULING: the PROPOSAL `:217-219` makes "search complete" a clean stop, and D3 (`:94`) ties a rerun to a regime change. Asked for by the owner's brief of 2026-12-24 |
| A single run stays single; the reason for a busy database; the three planted faults | NEW |
| GAP 7, a halt after an ordinary stop | ALREADY RECORDED: row B109, owner 2026-12-10 10:50. Kept |
| GAP 8, a text can come twice | ALREADY RECORDED: `READY_lu43.md`, Limits. Kept |

Not searched: the host, the ser8 archives, the private repository, project files outside the repository, and the owner ruling files under `logs/`, which are not in this worktree.

## The points

W is `agents/watcher_agent.py`. RB is `tests/test_watcher_b109_round_b.py`.

| Point | Result |
|---|---|
| 1. Old draws up to Step 6 | **Fixed.** Only Steps 0 and 1 use the search's version; from Step 2 on the run uses the newest one at its start (W:1679, called at W:2985 and W:4754; W:5191 for a new run). When the search's version is older, the log says so once: "Step 1 search ... keeps its own dataset version ..., older than this run's ...; Steps 2 to 6 use this run's". Test RB:846. What the later steps do with it: next section |
| 2. GAP 1, red suites | **Fixed; the two suites are unchanged.** `test_watcher_safety_repairs.py` and `test_watcher_followup_repairs.py`: 23 PASS, 0 FAIL each. Without an open search WATCHER no longer looks up the pointer early. `test_discovery_boundary.py`: corrected by reading, NOT run here |
| 3. GAP 2, runs by itself | **Fixed.** `tests/test_b175_step1_child_manifest.py` with no path set outside: 88 passed |
| 4. GAP 3, a single run stays single | **Fixed.** The one place that decides it is `_run_meant_as_single` (W:1277), used at W:5155. A start from Step 0 or 1 that ends before Step 5, and the poll's test mode, open no next search. A run to Step 5 or 6 and an approved request keep the loop. Test RB:860, six cases |
| 5. GAP 4, used-up range | **Built.** It needed one more trigger for the function that exists, `_try_loopback` (W:4786, W:4905). The next start from Step 1 opens the next search on the newest draws and sends the usual text, which reads "loop-back 0 of 3". The failed count stays 0. Test RB:875 |
| 6. GAP 5, busy database | **Fixed.** Both places send the existing START REFUSED text with the reason (W:4679). The run ends and the window is kept. An approved request that has done no work stays pending, by the existing retry. One that has done work is filed as failed, with the reason, because that retry takes only a start that did nothing. Test RB:898, both places |
| 7. GAP 6, three faults | **Tests added; the code was already right.** His pins stay on after a restart: RB:923. The next search starts at the range's beginning: RB:935. Only the newest missed text is made up for: RB:943 |

**Red before, green after.** With lu43's WATCHER under the new tests, 10 fail and 14 pass. The 10 cover points 1, 4, 5 and 6. The GAP 6 tests pass on lu43 and turn red when the fault is planted. Planted faults P04, P15, P17 and X1 to X5: all caught.

### Survivors searched on the older version, in the later steps

**No check refuses, and none was loosened.** Which checks compare what:

| Step | What it compares | With an older search |
|---|---|---|
| 2 | Hashes of the survivor file and the two histories (`utils/step2_config.py`). All come from Step 1 | The same generation; passes. By reading |
| 3 | The given histories against the run folder's own, by hash (`run_step3_full_scoring.sh:162-187`). No dataset version is read | Passes. The real guard functions were run on made-up files |
| 4, 5 | The same histories from Step 1; Step 5 records where the labels end | By reading |
| Staged label | Only names output for grading | No comparison. By reading |
| 6 | The label history must end at or before the draws Step 6 has (`_w2_input_identity`, `prediction_generator.py:1652`) | The real check was run: labels to draw 4000, history 4003: accepted. The other way round (4003 against 4000): refused |

So the model learns from the draws the search saw, and Step 6 predicts from the newest ones. Main has the same mix when a later step starts after a new draw.
The WATCHER route was run with stand-in child programs. The real Step 6 program was not run from end to end.

## Suites, main and package side by side

Two threads, one test process at a time. Highest peak 0.55 GB; no memory kill.

| Suite | Main | Package |
|---|---|---|
| `test_watcher_safety_repairs.py` (script) | 23 PASS | 23 PASS |
| `test_watcher_followup_repairs.py` (script) | 23 PASS | 23 PASS |
| `test_b175_step1_child_manifest.py` | not on main | 88 passed |
| `test_watcher_b109_round_b.py` | not on main | 163 passed |
| `test_watcher_b109_loopback.py` | 219 passed | 219 passed |
| `test_watcher_b109_round_a.py` | 139 passed | 139 passed |
| `test_watcher_b143_b144.py` | 61 passed | 61 passed |
| `test_attack_s467a_b143_b144.py` | 26 passed | 26 passed |
| `test_why_report_flags.py` | 32 passed | 32 passed |
| `test_item50a_step6_same_bytes.py` | 55 passed | 55 passed |
| `test_b160_step1_run_identity.py` | 20 passed | 20 passed |
| trigger_approval 232, halt_persistence 59, b35_step2_pin 87, applied_record 45, dispatch_nollm_notify 35, retries_zero_r18 32, b107 26, b106 20, s451a 15, item41 14, registry_repair 5, b39 4, b143_b144_proposal 3 | passed | the same |
| s478a 27 and s488a 4 (one expected failure each); step0_switches 17 PASS | passed | the same |
| `test_registry_ll_register.py` | 1 failed, 8 passed | the same (manifest at HEAD) |
| `test_seed_domain_cursor_amendment.py` | FAIL | the same (it wants the host name `zeus-ubuntu-vm`) |
| `test_switch_check.py` | 1 failed, 14 passed | the same; this is the run that damaged the git config, not repeated |

All results in this table except `test_switch_check.py` come from runs after the git repair.

**Fixed paths.** No file I ran contains `/home/michael/distributed_prng_analysis`. Dataset, pointer and ledger names in them sit in pytest's or `tempfile`'s folders, for example `tests/test_b175_step1_child_manifest.py:26-52`. In `tests/test_watcher_applied_record.py:79` the name is only a text value.

**Changed tests that need a look from the reader:**

- `test_b175_step1_child_manifest.py`: five tests asserted that later steps use the search's version. That was BREAK 1; they now assert the run's own version.
- `test_watcher_b109_loopback.py`: its rig turns the single-run rule off, because its cases drive the loop with short runs. The rule has its own tests with nothing replaced (RB:860).
- `test_watcher_b143_b144.py`: one run now ends at Step 5 instead of Step 1, for the same reason.
- `test_why_report_flags.py`: the recorded WATCHER lines were made again from the new file.

## For the finisher

1. **On VM101:** run `tests/test_discovery_boundary.py` on main and with the package. It needs more than 4 GB. I declared five exact pieces of `window_optimizer.py` text (`:1882`), took them out before the comparison (`:1236`, `:2345`), and added planted fault L4 (`:2571`). Run here: only its text functions. The text is then equal, and L4 and one extra line are both caught.
2. **On top of item 54** (`first/package_i54_land.diff`): ten of the twelve files apply as they are, `agents/watcher_agent.py` among them. Two test files collide on one line each, and two more need item 54's lines taken out first. Four lines by hand, tests only:

   | File | Line after the refit |
   |---|---|
   | `tests/test_why_report_flags.py`, `test_argv_builders_unchanged` | `watcher_source = _b175_undo(_b109_round_b_undo(_lp54_undo(watcher_source)))`, then `watcher_source = _b109_round_a_undo(watcher_source)` |
   | `tests/test_attack_s467a_b143_b144.py`, near `:238` | `live = T._b109_round_a_undo(T._b175_undo(T._b109_round_b_undo(T._lp54_undo(live))))` |
   | `tests/test_watcher_b109_round_a.py:1343` | `WATCHER.read_text()` becomes `F._lp54_undo(WATCHER.read_text())` |
   | `tests/test_watcher_b109_round_b.py:1025` | the same |

   With these, in a tree holding both: round B 163, loopback 219, round A 139, b175 88, b143_b144 61, s467a 26, why_report_flags 32, applied_record 45, all passed. `test_item54_inputs.py`: 64 passed, 3 failed (`test_practice_approval_checks_real_inputs`). The same 3 fail with item 54 alone: its setup step ends with code 2 in my copied tree. I did not find out why.
3. Not run, though they touch these files or this route: `test_preflight_cleanup_r1_fixes.py`, `test_watcher_loop_lane_a.py`, `test_b140_loop_staged_name.py`, `test_practice_loop_item54.py`, `test_practice_streams.py`, and the why-report auto, Step 1 record stage 1, b136 and Step 2-3 proof suites.

Then: one short Claude read of `delta_since_lu43.diff`, Gemini, the owner's landing.

## Limits

- **GAP 7, his choice, kept:** after an ordinary stop or kill in the middle of a window, the next start from Step 1 halts and needs a person. With the switch ON this is live on every full run.
- **GAP 8, kept:** a text can come more than once if WATCHER is killed right after sending it.
- The limits in `READY_lu43.md` stay, except those corrected above.
- A used-up range gets its next search at the next start from Step 1. Nothing here makes that start.
- "loop-back 0 of 3" is correct but odd to read. The same start also logs an ERROR line about an unfinished loop-back.
- After a busy database, a direct run is not tried again by itself.
- A run to Step 3 or 4 also counts as a single run, so a window that fails there gets no next search from that run.
- If the newest version cannot be resolved while Step 1 starts on an older search, Step 1 runs with a warning, and the next step refuses as on main.
- The close-only branch and a few refusals can be reached only from tests.
- All children, datasets, texts and databases in these tests are made up. No pipeline step, training, GPU job or real Telegram text ran.
- **Nothing here measures hit rate.** TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

TFM can now follow a failed or used-up search with the next one by itself at the next step or start, up to three failed windows in a row, and still predict from the newest draws.
