# READY s923a: items 52 and 53, the draw time in the grader, off

**SIZE: 62 program lines, over the limit of 60.** Counted with `ast` on the four changed Python files: added lines that are not blank, not a comment and not a docstring. By file: `pool_contract.py` 13, `chapter_13_diagnostics.py` 24, `chapter_13_orchestrator.py` 9, `agents/watcher_loop.py` 16. Of the 62, 13 rewrite an existing line (a signature or a call that now passes `draw_times`), so about 49 are new. `watcher_policies.json` adds 4 lines of configuration on top. Tests are not counted.

Why it is over: three things that the brief names or that a rule requires.
- The plain refusal for an unreadable config and for a session with no time: 9 lines in `_draw_times_from`.
- The config's sha256 in Chapter 13's sealed block, because of CLAUDE.md §1 rule 9 (hash policy): 3 lines.
- The orchestrator refuses the option without `--pool-source sealed`, so it is never accepted and then ignored: 2 lines.

Dropping the orchestrator refusal would bring it to 60. That choice is the lead's; I did not make it.

Base: 9691f25ce190afaf4a60a8361cef4758ec5ded0d (read with `git rev-parse HEAD`; the first command printed `9691f25`; the worktree HEAD is unchanged).
Proof and scratch folders: none left. Tests ran in `git archive` trees under `/tmp/s923a_trees.vMYiHc/`; that folder is removed at the end of this job (see the last section). Two scratch output folders of `test_grading_code_gates` (`docs/drafts/m1_seal_draw_time_s923a/gcg_scratch_new`, `.../gcg_scratch_base`) were removed after the run.

## Prior record

Searches run (worktree at 9691f25, repository files only):
- `grep -n -i "seal-before-draw\|seal before draw\|draw.time.*seal\|item 52\|item 53\|items 52" docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/PROJECT_FILE_CATALOG.md`
- `grep -rln -i "seal.before.draw.time\|draw.time.*grader\|items\? 5[23]\b" docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`
- `grep -rn "item 52\|item 53\|items 52" docs/*.md docs/drafts/*/*.md`
- `grep -n "\b52\b\|\b53\b" docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md`
- Code: `grep -n` in `pool_contract.py` (`_grade_one`, `grade_ledger`, `grade_sealed_ledger`, `grade_shows_checked_seal`, `missing_disproved`, `classify_first_seal`), `agents/watcher_loop.py` (`grade_argv`, `_too_late`, `_seconds_left`, `_limit_step6`, `_sealed_late`, `_unsealed`, `_scraper_config`, `real_seal_grade`, `check_grade`, `find_durable_grade`), `chapter_13_diagnostics.py`, `chapter_13_orchestrator.py`, `scripts/stage_release.py` (`RELEASE_STATES`), `scripts/practice/random_control.py`, `utils/draw_source_decide.py` (`scheduled_epoch`, `settings_problems`), `utils/scraper_config.py` (`load_config`, `parse_config`).

Documents that decide or record the subject:
- `docs/TODO_CONSOLIDATED.md:299`, row "— / 4b": owner 2026-12-09 08:46 (`OWNER_RULING_open_questions_20261209.txt`), "Q2 seal-before-draw-time as a switch, off by default, after the first practice runs".
- `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:66` and `:94`: "Preserve 52/53 as the minimal existing live-only cutoff extension subject to owner ruling"; "it is not required before the first practice runs".
- `docs/TFM_SCORE.md:48`: "Left: the seal and its proof (items 52, 53), because sealing is part of M1 itself".
- The owner's words of 2026-12-27 2:16 PM, as quoted in the brief: "Seal-time verification - YES. Implement the smallest necessary extension to the existing seal and grading mechanisms. Activation remains subject to my authorization."
- The hits in `docs/exchange/` (X-DECLARED-TEST R1, R2, R3) concern item 51, not 52 or 53.

Each item this package raises:
- A seal at or after the draw time is `ERROR_NOT_FROZEN` in the live grader, given the draw times: ALREADY RECORDED (`TODO_CONSOLIDATED.md:299`; strategy `:94`). This package builds it.
- The switch `grade_draw_time`, mode `off`: ALREADY RECORDED ("as a switch, off by default", `:299`).
- Chapter 13 `--draw-times-config`: NEW (the way the recorded switch reaches the grader).
- The config's sha256 in the sealed block: NEW, by CLAUDE.md §1 rule 9.
- The orchestrator refusing the option without `--pool-source sealed`: NEW.
- A grade made before the switch went on stays final: ALREADY RECORDED (`grade_sealed_ledger`: "Final grades are never regraded").
- No item CHANGES A RULING.

Not searched: the host, ser8 archives, the private repository, project files that are not in the repository, `logs/e2e_session/` (git-ignored; the owner's ruling file is cited only through `TODO_CONSOLIDATED.md:299`).

## What TFM can do with this that it cannot do now

Today the live grader refuses a pool only when its durable seal is not older than the publication and than the time the outcome became known to TFM. A pool sealed after the draw but before TFM learned the outcome still counts.

With this package, Chapter 13 can be given the stream's scraper config. Every live grade then also compares the durable seal time with the scheduled draw time of its target, read from that config. A seal at or after the draw time is `ERROR_NOT_FROZEN`: final and never counted, and the reason names the draw time. A counted grade carries `draw_time_utc` beside `seal_durable_utc` and `outcome_known_utc`.

**What turns it on:** the owner sets `"grade_draw_time": {"mode": "on"}` in the real workspace's `watcher_policies.json`. Then, in real mode only, the loop's grade call passes `--draw-times-config <stream root>/configs/scraper_6p2.json`. This is the same file `_scraper_config` reads for the end of Step 6. Shipped: `off`. Practice and replay never pass it, whatever the setting says.

## The half page of the brief, line by line (confirmed on 9691f25)

- Met, a pool counts only with its receipt; the grader refuses a seal not older than the publication and the known time: confirmed. `pool_contract.py:1702-1712` (receipt, `seal_t >= pub`) and `:1736-1740` (`seal_t >= known_t`) on base.
- Met, the loop's real mode ends Step 6 at the draw time and reports a late seal: confirmed. `agents/watcher_loop.py` `_too_late`, `_seconds_left` (uses `scheduled_epoch` with `_scraper_settings().schedule`), `_limit_step6`, `_sealed_late`, `_unsealed`.
- Met, the draw times stand in the stream's scraper config, and `scheduled_epoch` turns a draw into its time: confirmed (`utils/draw_source_decide.py:332`). `parse_config` refuses a config without a valid timezone and valid midday and evening times (`settings_problems`, `:378-394`).
- Not met, the grader never asks for the draw time: confirmed on base. Test KE10 "off" and the loop test `[off]` show a pool sealed exactly at the draw time and known later graded and counted (`GRADED_HIT`, `GRADED_MISS`).
- Gap: as the lead described it. The build needed 62 lines, not 30 (see the top).

## The points, one by one

**1. The comparison in `_grade_one`: done.**
- `pool_contract.py:1635`: new keyword `draw_times=None`. `:1713-1719`: only in the live part, after the publication check, `draw_t = draw_times(tkey)`. If `seal_t >= draw_t`, the grade is `ERROR_NOT_FROZEN` with the reason "the durable seal time is not before the draw time 2026-01-04T21:00:00Z (sealed at or after the draw)". `seal_t` is the time the existing rule uses: `_effective_seal_time(receipt, generated_at_utc)`.
- `:1754-1755`: a counted grade gets `draw_time_utc`.
- Passed on by `grade_ledger` (`:1833`, `:1977`) and `grade_sealed_ledger` (`:2193`, `:2406`).
- No new state, file, ledger or witness. `draw_times` is a function from a target key to an aware UTC datetime, and it raises when it has no time. A raise inside `grade_sealed_ledger` comes before the append, so nothing is written.
- Without the draw times, every byte is as on base: test KE11 compares 9691f25 and the new tree on the same fixture, grade lines (`graded_at_utc` aside) and Chapter 13's sealed block.
- `grade_record` (the single-record helper) was not given the keyword. It is not on the brief's list, and no live caller of the loop uses it.

**2. Chapter 13 option, off by default: done.**
- `chapter_13_orchestrator.py:198` (keyword), `:207-208` (refused without `pool_source='sealed'`), `:221` (passed to `generate_diagnostics` only when given), `:1594` (`--draw-times-config`), `:1689`.
- `chapter_13_diagnostics.py:273-291`: `_draw_times_from(path)` reads the file with `utils.scraper_config.load_config` and maps keys with `utils.draw_source_decide.scheduled_epoch`.
  - An unreadable or refused config raises `ValueError("the draw times cannot be read from <path> (CONFIG_REFUSED: ...); nothing is graded")`.
  - A session with no time raises `ValueError("<path> has no draw time for (...); nothing is graded")`.
- `:305`, `:361`, `:368`: `load_sealed_grading` reads the config before it calls the grader. `:516-517`: the sealed block records `{"path", "sha256"}` of the config read. `:1394`, `:1432`: `generate_diagnostics` passes it on.
- It never falls back: there is no code path that catches the error and grades without the check. The orchestrator turns it into `outcome: "error"` with that text, as it does for any error of `generate_diagnostics`. The loop then stops with `c13_error`.

**3. The loop's setting: done.**
- `watcher_policies.json`, new block `grade_draw_time`, `"mode": "off"`.
- `agents/watcher_loop.py:100-101`: constants `C13_FLAG_DRAW_TIMES`, `DRAW_TIME_SWITCH`.
- `:1521`, `:1534-1535`: `grade_argv(..., draw_times=None)` adds the option only when given. Two lines, at the end, apart from the audit-only lines.
- `:2830-2842`: `_scraper_config_path()` is now the one source of the path. `_scraper_config` reads it, and the new `_draw_times()` returns it only when `real_of(ws)` is not None and the setting's mode is `"on"`. A missing, unreadable or malformed policy means not passed.
- `:3137`: `grade()` passes `draw_times=self._draw_times()`.
- Practice and replay workspaces have `ws.real = None`, so they never pass it. `regime_audit` (replay only) calls `grade_argv(ctx, cdir, [])` and stays as it is.

**4. The text `by_rule` in `_unsealed`: stays true, unchanged** (`agents/watcher_loop.py:2547`): "the grader decides by its own rule whether it counts."
- With the switch off, the grader's rules are as before.
- With it on, they include the draw time. The loop's "entry close" is the same scheduled time, from the same config (`_seconds_left`).
- "Decides by its own rule" stays exact, not "does not count", for two reasons. `_sealed_late` says late when any arm's receipt is late, while the grader judges each line by `max(receipt, generated_at_utc)` and counts the primary arm only. And a late notice with the switch off may still be counted.
- Test: the loop test, both settings, asserts one `LOOP_NO_SEAL` notice. The words are those of `test_a_seal_at_or_after_the_draw_time`.

**5. Every other place that judges a grade or grades again: done (read; none contradicts the new answer or waits on it).**
- `grade_shows_checked_seal` (`pool_contract.py:2735`): true only for a counted grade with a readable `seal_durable_utc`. An `ERROR_NOT_FROZEN` grade is not counted, so it is false. A counted grade made with the check carries one extra field, `draw_time_utc`, which the function does not read. A counted grade made before the switch still shows a checked seal by its own fields.
- `missing_disproved` (`:2880`): only a grade for which `grade_shows_checked_seal` is true disproves a "missing". `ERROR_NOT_FROZEN` never disproves one.
- `classify_first_seal` (`:1452`): reads the ledger, receipts, floor log and attempt journal, no grade line. Not touched.
- `find_durable_grade` (`agents/watcher_loop.py`): matches a grade line by version, line and record sha. An `ERROR_NOT_FROZEN` line is found like any other. It is used on the replay route only; real mode reads `real_seal_grade`, which accepts any governing state and only checks identity.
- `scripts/stage_release.py:1505`: `RELEASE_STATES` holds `ERROR_NOT_FROZEN`, so such a draw is released as not counted and the release does not wait. Test: the loop test `[on]`, where the candidate is released and its grade is `ERROR_NOT_FROZEN`, `in_hit_rate` false.
- `scripts/practice/random_control.py:123`: practice only; calls `grade_sealed_ledger` without `draw_times`. The control and TFM's own practice grades are both made without the check, so they stay comparable. Not touched.
- Chapter 13 `--pre-release` preview (`_pre_release_preview`, called by the loop at `agents/watcher_loop.py:3006`): not given the option. It writes nothing. For a late pool it can show a healthy due grade where the real grade is `ERROR_NOT_FROZEN`. That state is released as not counted, so nothing hangs on it. This is a limit, below.
- A grade that was final before the switch went on stays as it is. `grade_sealed_ledger` skips every ledger line with a final grade on any version (`final_lines`).
  - **What then stands in the totals:** every grade counted before the switch went on stays counted (summary, miss streak, release). Some of those pools may have been sealed between the draw time and the time TFM learned the outcome.
  - Grades made after the switch went on are under the new rule. They show it by `draw_time_utc` on the counted line.
  - Non-final grades (`PENDING`, `ERROR_SEAL_UNPROVEN`, `ERROR_STALE`) are graded again on the next call, then with the check.

## New stops and refusals, and who meets them

| Stop | Where | Who meets it |
|---|---|---|
| `ERROR_NOT_FROZEN` "…not before the draw time …" | `pool_contract._grade_one`, live, only with draw times | the grade of a pool sealed at or after its draw time; released as not counted |
| `ValueError` "the draw times cannot be read from …; nothing is graded" | `chapter_13_diagnostics._draw_times_from` | Chapter 13 given `--draw-times-config` that is missing, unreadable or refused; the run is `outcome: error`; the real loop stops that cycle with `c13_error` and tries again at the next look |
| `ValueError` "… has no draw time for …; nothing is graded" | the same | a target whose session the config has no time for (not reachable with a config that `parse_config` accepts and a record that `_check_shape` accepts; kept so the stop is plain) |
| `ValueError` "draw_times_config needs pool_source='sealed'" | `Chapter13Orchestrator.__init__` | a person who passes the option on the legacy route |

## Tests (made-up files only; nothing measures hit rate)

Changed test files (full paths in the worktree):
- `/home/michael/.local/state/api-agents/worktrees/20261227-151804-s923a/tests/test_stage_release_k3.py`: KE10 at `:1165`, KE11 at `:1239`, helpers `_draw_cfg` `:1147` and `_late_stream` `:1156`; `grade_due` takes `c13=` and extra keywords.
- `/home/michael/.local/state/api-agents/worktrees/20261227-151804-s923a/tests/test_watcher_loop_lane_a.py`: G58 at `:3203`.
- `/home/michael/.local/state/api-agents/worktrees/20261227-151804-s923a/tests/test_loop_real_cycle.py`: `test_items_52_53_…` at `:674`, `[off]` and `[on]`.
- No new test file.

| Case of the brief | Test | Red before (9691f25 + these tests) | Green after |
|---|---|---|---|
| sealed a second before, exactly at, a second after | KE10 `before`/`at`/`after` (Chapter 13 `load_sealed_grading`, real grader) | MISSING (`_draw_times_from` absent) | PASS |
| midday and evening | KE10 zone part: midday and evening keys mapped (America/Los_Angeles) | MISSING | PASS |
| the day the clocks change | KE10 zone part: 2026-03-07/08 midday 21:00Z/20:00Z, 2026-03-08 evening 01:30Z next day, 2026-10-31 evening 01:30Z, 2026-11-01 midday 21:00Z, evening 02:30Z next day | MISSING | PASS |
| outcome known only later | KE10 (known 20:00, published 21:00, sealed 09:00:01): off counts, at/after refuse; loop test (sealed 13:00 LA, known at the next stage) | MISSING; loop test FAILED | PASS |
| switch off gives the same bytes as 9691f25 | KE11 (base modules from `K3_BASE_TREE`, else `git show 9691f25`) | PASS by design: it compares base with base there | PASS |
| an unreadable config | KE10 `missing`, `broken` (schedule `{}`), no-session (patched `scheduled_epoch`): `ValueError`, no grade line | MISSING | PASS |
| the loop's command in real mode, practice and replay | G58 (shipped `off`; replay cycle with the setting on passes nothing; `_draw_times` matrix real/replay/practice × on/off/missing; `grade_argv`); loop test (real, `[on]` passes the stream's config, `[off]` does not) | G58 CRASH (no `DRAW_TIME_SWITCH`); loop test FAILED | PASS |
| a draw whose pool came too late is released and not counted | loop test `[on]`: candidate released, grade `ERROR_NOT_FROZEN`, `in_hit_rate` false, reason names 2026-01-04T21:00:00Z; the in-time draw carries `draw_time_utc` | FAILED | PASS |

Planted faults (each applied in a copy of the new tree, the file then copied back and compared; log `logs/fault/`):

| Fault | What it weakens | Caught by |
|---|---|---|
| F1 `seal_t >= draw_t` → `>` | a seal exactly at the draw time counts | KE10 "at: GRADED_HIT" |
| F2 unreadable config → `return None` | falls back to grading without the check | KE10 "missing: graded with an unreadable config" |
| F3 `_draw_times` without the real-mode check | replay and practice pass the option | G58 "a replay grade call passed the draw times" |
| F4 orchestrator drops `draw_times_config` before the grader | the option is accepted and not used | loop test `[on]`: `GRADED_MISS` != `ERROR_NOT_FROZEN` |
| F5 `grade_ledger` does not pass `draw_times` | the check never runs | KE10 "before: times …" (no `draw_time_utc`) |
| F6 shipped setting `"on"` | on by default | G58 "the shipped setting is not off" |

The first F2 revert put its text back in the wrong place in `chapter_13_diagnostics.py` (a string replacement). I found this by comparing the trees, restored the file from the new tree and ran all six again. The table holds the second runs only; logs `logs/fault/F*.log`.

## Test runs (short form `PYTHONPATH=.:tests`, one file at a time, foreground; logs in `logs/new/`, `logs/base/`)

Every command started with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES=`. Each file was first grepped for absolute paths into `/home/michael/distributed_prng_analysis` and for real dataset, pointer, ledger and seal paths. No file had such a hit. The two `/home/michael` hits in `test_watcher_loop_lane_a.py` (`:1578`, `:1793`) are comments naming another folder. Every dataset, pointer and ledger name the files use sits inside their own temporary folders, so every file listed ran. The highest peak was 774 MB (`test_b161_sealed_write_back`). No file passed 3 GB, and none was killed for memory.

| File | NEW (with package) | Red also on BASE, same text |
|---|---|---|
| test_seal_damaged_b133 | 54 pass, 2 fail | yes: `git show f7546c4` (no `.git` in an archive tree) |
| test_first_seal_u8 | 344 pass | — |
| test_loop_real_cycle | 170 pass (4 parts of 45/45/45/35 ids; the whole file at once hit my 530 s cap) | — |
| test_watcher_loop_lane_a (script form) | 40 pass, 1 fail (g21) | yes: `git show 2eb65de` |
| test_b161_sealed_write_back | 49 pass, 3 fail | yes: `git show` |
| test_practice_random_control | 20 pass, 14 fail | yes: practice setup "REFUSED source … is not a git checkout" |
| test_stage_release_k3 | 17 pass | — |
| test_outcome_known_setup_command | 44 pass, 47 fail | yes: `git rev-parse HEAD` (only a temp folder name differs in one message) |
| test_b183_reader_survey | 16 pass | — |
| test_attack_s490a | 4 pass, 4 xfailed | — |
| test_attack_s514a | 14 pass, 1 skipped | — |
| test_b160_step1_run_identity | 20 pass | — |
| test_b179_no_final_before_target | 13 pass | — |
| test_b183_ledger_header | 16 pass, 2 fail | yes: `git show e0b341c` |
| test_c13_audit_result_g | 9 pass, 1 fail | yes: `G_BASE_ROOT` not set |
| test_chapter13_previous_result | 89 pass | — |
| test_chapter13_storage_errors | 180 pass | — |
| test_console_map_practice | 12 pass, 2 skipped | — |
| test_grading_code_gates (script form, `--skip-step6`) | ALL PASS, ALL MUTANTS KILLED | base the same |
| test_item24_release_wait | 65 pass | — |
| test_lost_receipt_b193 | 14 pass | — |
| test_outcome_known_k125 | 10 pass, 1 fail | yes: `git show d1dfa3f` |
| test_outcome_known_setup | 90 pass | — |
| test_practice_loop_item54 | 12 pass, 62 fail | yes: practice setup, not a git checkout |
| test_retrain_histories | 257 pass | — |
| test_stage_release_u3 | 335 pass | — |
| test_u5_grading_output | 42 pass | — |
| test_watcher_trigger_approval | 248 pass | — |

The base runs were made for each file that was red on NEW. Failing sets compared by test id, causes by their `E` lines. No red is new.

## Limits, plainly

- **The reds that need git did not run their cases in either tree.** Neither tree is a git checkout, and this job may not clone or commit. In `test_practice_random_control` (14) and `test_practice_loop_item54` (62), the practice paths were therefore not run at all. They are untouched by this package except through `_draw_times`, which returns None outside real mode (G58). Before landing, the lead should run these two files, and the git-based parity gates (g21, KX0, the `git show` cases), in a real clone.
- `test_grading_code_gates` ran with `--skip-step6`: its S1/S5 gates start the real Step 6 program (`prediction_generator.py`), and this job starts no pipeline step.
- The day the clocks change is tested where the draw time is made (`_draw_times_from`, the function the grader is given). It is not tested in a whole grade on such a day; KE10's fixture day is fixed at 2000-01-11.
- The draw times are read from the config as it is at grading time. The config's sha256 is recorded in Chapter 13's sealed block (and so in the loop's `c13_result.json`), not in the grade line. The grade line records the draw time itself (`draw_time_utc`), or names it in the reason.
- Grades made final before the switch went on stay counted (point 5).
- The Chapter 13 pre-release preview does not take the option (point 5).
- The switch is read by the loop at each grade call. A cycle whose grade call is retried after the owner changed the setting grades with the setting of the retry. Final grades are never regraded, so nothing already final changes.
- s922a changes `grade_argv` and `chapter_13_orchestrator.py` at the same time. My lines in `grade_argv` are two, at its end (`:1534-1535`), plus the signature. In the orchestrator they are the keyword, the refusal, one tuple entry, the parser line and the pass-through. Whichever lands second may need a small hand merge at those places.
- **Gate 22** (to-do landing check) and `scripts/todo_landing_check.py` were not run. They read git and docs, and the trees have none. No new test file was added, so no gate 22 red is expected from this package.

## Not run

- Forbidden by the brief: `test_grading_link`, `test_ll6_inference_bundle`, `test_ll7_signed_attribution`, `test_e2e_vote_ll5`, `test_watcher_halt_persistence`. All five name a changed function; none was run. Nor any other file on the forbidden list.
- `test_loop_real_mode`, `test_loop_entry_real`: they name no changed function. They are imported as helpers by `test_loop_real_cycle`, which ran green.
- No mutant mode (`--mutants`) of any file; the planted faults above stand in for that.

## Process notes

- The second batch of tests ran over the tool's 10-minute limit, and the harness moved that one command to the background. It went on one file at a time, and I started no other test until it had finished and no test process remained. After that I split every batch to stay inside the limit.
- A smoke test of `_draw_times_from`, run with the worktree on the import path, wrote two bytecode caches outside this folder (`__pycache__/`, `utils/__pycache__/` in the worktree; git-ignored). That broke the "write only here" rule. I removed both by literal path; `git status --ignored` now shows none.
- The temporary trees (`/tmp/s923a_trees.vMYiHc`: base, new, red-before, fault and check trees, work folders) were checked for use and then removed by their literal path. Their logs are copied under `logs/`.
- One removal (`rm -rf "$W" "$T/$tree/gcg_out"`) was refused by the safety check because of an unguarded variable. It was not retried in another form. The run was repeated without a removal, and the two scratch folders were removed afterwards by their literal paths.

## Files here

`package_s923a.diff` (on 9691f25; `git apply --check` passed in a fresh `git archive HEAD` tree; the applied tree is byte-identical to the tested one), `READY_s923a.md`, `logs/new/`, `logs/base/`, `logs/redb/` (base code + new tests), `logs/fault/`, `logs/run1.sh`, `logs/runchunk.sh`, `logs/faults.py`, `SHA256SUMS`.

## Each point

1. The comparison in `_grade_one`, handed through `grade_ledger` and `grade_sealed_ledger`: **done**.
2. Chapter 13 option, off by default, plain failure, no fallback: **done**.
3. The loop's setting, real mode only, the stream's own config: **done**.
4. `by_rule` stays true: **done** (unchanged, reason above).
5. Every other place that judges or regrades, and what stands in the totals: **done** (read and stated; the preview is a stated limit).
- Tests, red before and green after: **done**. KE11 is green before by design.
- Four planted faults, each caught: **done** (six).
- The run list: **done**, except the forbidden files and the parts that need git, listed above.
- Size ≤ 60: **not met**: 62, reason on top.
