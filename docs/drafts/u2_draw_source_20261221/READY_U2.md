# READY s515a — scraper U2 round 3d (Claude build)

Base: 34caccf5f44b980b4e59a5b2e695005a85db8f00 (worktree HEAD checked equal before any other step).
base 34caccf, main 34caccf (the brief's BASE_SHA; main not re-read on the box).

Proof and scratch folder: `/home/michael/s515a_scratch/` (about 210 MB). It holds `base_files/` (the U2 files after
s509a and s510a_tests, before this round), `logs/` (base, new1-3, final, c1), `run_suites.sh`, `mut/` (`mutants.py`,
`run.py`, `r1/res.json`, `r1.log`), `hunt/` (`hunt.py`, `trace.py`, results `r/res_1..8.json`, `r/sum_*.txt`),
`redcheck/` (the s509a module with only the new setting declared, `red_declared_only.txt`), `n4check/` (the old and new
N4 test against the N4 mutant), `d1/`, `d2/` (the trees the diffs were made from), `verify/c1`, `verify/c2` (clean BASE
copies with the diffs applied) and the two diffs. Remove at landing. No other folder was written. The worktree's
`__pycache__` folders were removed after each run.

## Prior record

1. Searches run (worktree, after the inputs were applied):
   `grep -rlnI -e <pattern> docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`
   for `draw_source_decide`, `SLOT_NEVER_DRAWN`, `never_drawn_wait`, `never drawn`, `skip wait`,
   `official_late_notice_seconds`, `round 3d`, `X-U2-DRAW-SOURCE`, `G3`.
   Registration search, whole tree: `grep -rIln "late_notice\|stall_notice" . --exclude-dir=.git`; `ls configs/`.
2. Documents found that decide or record the subject:
   - `~/u2_r3d_inputs/RULES_u2_r3d.txt`: the owner's 2026-12-21 3:37 PM block (approved 3:35 PM). Rulings 1-3 on the
     skip and the scope of this round. It governs.
   - `RULES_u2_r3c.txt` (2:28 PM block: the skip rule as first written), `RULES_u2_r3b.txt`, `RULES_u2_r3.txt`
     (rules 1-8, U1-U6, the table): still govern where 3:37 PM does not change them.
   - `READY_s509a.md` (the two guards, the hunt, limit 1) and `ATTACK_s510a.md` (G3, N3, N4, limit 1 measured).
   - `docs/exchange/from_beta/X-U2-DRAW-SOURCE_R1_BETA_REVIEW.md`,
     `docs/exchange/to_beta/X-U2-DRAW-SOURCE_R1_ALPHA_REVIEW_REQUEST_draw_source_decide.md`, `docs/exchange/LEDGER.md`:
     the R1 exchange. They predate the skip rule; nothing there on a skip wait.
   - The `G3` hits (`docs/TODO_CONSOLIDATED.md` B30, B153, B163; `docs/CHAPTER_14_AUDIT.md`; proposals) are other
     items named G3. Read; not this subject.
   - No hit for `SLOT_NEVER_DRAWN`, `never drawn`, `never_drawn_wait`, `skip wait`, `official_late_notice_seconds`
     or `round 3d` in the searched docs.
3. Labels:
   - **The 3:37 PM block, rulings 1-3: CHANGES A RULING** (owner, 2026-12-21 3:37 PM; it changes the 2:28 PM skip
     rule: the skip no longer uses rule 3's wait, and one source's silence no longer passes a slot).
   - Rule 6 as changed at 2:28 PM and the two guards: CHANGES A RULING (owner, 2:28 PM and 3:37 PM ruling 1), as the
     block says the Beta request must label them. This round does not change them.
   - The setting name `never_drawn_wait_seconds`: `NEW` name for what ruling 3 orders.
   - N3 and limit 1: `ALREADY RECORDED` (ATTACK_s510a §4, §5). N4: `ALREADY RECORDED` (ATTACK_s510a §4), fixed here.
4. Not searched: the ruling file and the handoff addenda (`logs/e2e_session/` is not in this worktree), the host, ser8,
   the private repository, project files outside the repository.

## Inputs

- `SHA256SUMS_lead`: all eight files OK.
- `package_s509a.diff` applied clean to BASE (`git apply --check`, then `git apply`).
- `package_s510a_tests.diff` applied clean after it.
- "BASE" below means BASE_SHA + package_s509a + package_s510a_tests.

## The three items

Line numbers are in `utils/draw_source_decide.py` after this round (823 lines; it was 810). Module diff: 20 lines in,
7 out.

### Ruling 2 (G3): the sources that could have added the slot were read for its date

- `slot_state` (`:687-703`). The new clause is `:699-700`:
  `and (read_for(SRC_O, k) or (read_for(SRC_NET, k) and any(read_for(s, k) for s in U_MEMBERS)))`.
- `read_for` (`:605-611`, unchanged) is the meaning guard 2 uses: a page of that source covering the date, fetched and
  passing the page checks in this run (`u.unit_id in live`), no bad value on its row, and lotteryextreme only past its
  own wait or older than O's reach (U4, `ext_usable`).
- The other conditions stay as they were: its wait (now the skip wait, ruling 3), no row from any source (`k in dec`),
  a read source shows a later slot (`last_shown`), guard 1 (`:697`) and guard 2 (`:698`).
- Otherwise the slot waits: the walk stops with `SLOT_NOT_SHOWN`, and NOTHING_ADDED tells the owner at 48 h, repeated
  every 24 h (unchanged code, `:738-745`).
- Module text: rule 7 in the docstring (`:31-39`) and the comment at `:693-696`.
- Tests (`tests/test_u2_round3d_s515a.py`):
  - `test_r2_backups_short_of_net_plus_one_u_read_for_the_date_wait` (`:65`): lottery.net alone, corner alone,
    lotteryextreme alone, corner + lotteryextreme: each waits, past the skip wait and 30 days on.
  - `test_r2_official_alone_read_and_silent_others_not_listed` (`:74`): O read and silent, the backups not listed for
    the date: waits at 2 days and at 7 days less 1 s; passed past the skip wait. See "For the owner" item 1.
  - `test_r2_official_or_net_plus_one_u_read_and_silent_may_pass` (`:87`): N + C, N + X, N + C + X, O + N, all four:
    waits before the skip wait, passed after it.
  - `test_r2_net_plus_extreme_inside_extreme_s_wait_waits` (`:94`): rule 3's wait set to 8 days, skip wait 7, no O
    page: N + X waits while X is inside its own wait, and is passed once X's wait ends.
  - `test_r2_held_slot_tells_the_owner_at_48h` (`:114`): no notice at 47 h; NOTHING_ADDED at 48 h, 72 h, 30 days.
  - `test_r2_a_failed_page_does_not_count_as_read` (`:125`).
  - s510a's `test_skip_on_one_source_absence_only` (`tests/test_u2_attack_s510a.py:329`) is now the ruling 2 test there:
    G3's world waits at the old time (2 days); lottery.net alone read for the date waits at 2 days, 7 days and
    37 days.
- Red before, green after. "Before" = the s509a module with only the new setting declared (so the tests can build their
  settings; `~/s515a_scratch/redcheck/`). Red there: every `test_r2_*` above except the lotteryextreme-wait and
  failed-page ones (those two are pinned by mutants `R2_extreme_inside_wait_counts` and guard 2), and s510a's
  `test_skip_on_one_source_absence_only`. On the s509a module as shipped every new test is red (`TypeError`: the
  setting does not exist).

### Ruling 3: the skip's own wait, `never_drawn_wait_seconds`, start value 7 days

- **Name:** `never_drawn_wait_seconds`. **Start value:** 604800 s (7 days). **Bounds:** a plain `int` > 0 (no bool, no
  float, no str, no None), the same check as the three other seconds settings. **Declared:** `Settings` (`:192`), a
  required field with no code default, as the module's rule is ("Every config value is a required argument with no code
  default", `:58`); the start value is in the field comment, as `stall_notice_seconds`'s 48 h is (`:191`).
  **Validated:** `_SECONDS_SETTINGS` (`:374-375`) → `settings_problems`; a bad value refuses the run before any request
  with `RUN_STOPPED`, `PLAN_REFUSED` and refusal reason `NEVER_DRAWN_WAIT_SECONDS_MISSING`, echoed in `to_report()`'s
  `refusal_reasons`. **Documented:** rule 7 in the module docstring (`:31-39`).
- **Used:** `past_skip_wait` (`:565-567`), counted from the slot's scheduled draw time, through the same `late_period`
  as rule 3's wait; `slot_state` uses it in place of `past_wait` (`:697`).
- **Rule 3's 24 h wait is unchanged:** `past_wait` (`:561-563`) and everything that uses it (rule 3, U4's
  `ext_usable`, `last_shown`, `read_for`) are untouched.
- **Registered elsewhere:** nowhere. The existing waits (`official_late_notice_seconds`, `official_late_repeat_seconds`,
  `stall_notice_seconds`) are named only in this module and the U2 tests. No registry, manifest or config file holds
  them (`configs/` has four files, none about the scraper). Nothing for the lead to add. U4 (not built) must pass the
  new value as it will pass the other three. See "For the owner" item 2.
- Tests (`tests/test_u2_round3d_s515a.py`):
  - `test_r3_one_second_before_seven_days_waits_at_seven_days_passes` (`:143`): M4 at 7 d less 1 s waits, at 7 d passed;
    E4 the same; at 24 h, 2 days and 6 days it waits.
  - `test_r3_a_changed_setting_is_honoured` (`:160`): 3 days, 10 days, 2 hours. At 10 days a run 7 days on waits.
  - `test_r3_backup_wait_unchanged_at_24h_whatever_the_skip_setting` (`:179`): O lacks M5; N + C show it. 24 h less
    1 s: `OFFICIAL_NOT_YET`; at 24 h: taken, `BACKUPS_AFTER_WAIT` line. The same for skip settings 1 h, 3 d, 7 d, 30 d.
  - `test_r3_lotteryextreme_still_read_from_rule_3_s_24h` (`:195`).
  - `test_r3_setting_validated_like_the_other_waits` (`:208`, 8 bad values) and
    `test_r3_setting_required_no_code_default` (`:221`).
- Red before (declared-only module): `test_r3_one_second_before...`, `test_r3_a_changed_setting_is_honoured[3 d]`,
  `[10 d]`, s510a's `test_skip_needs_the_wait_one_second_short_holds`. Green after.

### N4: the test with the false name

- `tests/test_u2_attack_s505a.py:77`: `test_rule6_official_out_of_sequence_number_makes_o_unread` is renamed
  `test_rule6_official_out_of_sequence_number_changes_nothing_o_stays_read`. Its past-the-wait run stays. Added: an
  inside-wait run (`make(s)`, now = E5 + 10 min, M5 inside rule 3's wait). It passes only if O stays read: M5 goes in at
  once on O's row (`ACCEPTED`, O's word `AGREES`), with no `BACKUPS_AFTER_WAIT` line and no `SOURCE_UNREAD` line.
- Red before / green after, measured against mutant `N4_o_number_unreads` (O made unread for M5 by its number): the old
  test passes on the mutant (`1 passed`), the new test fails on it (`1 failed`) (`~/s515a_scratch/n4check/`).

## Changed shipped tests, each with its reason

The helpers file `tests/u2_draw_source_helpers.py` gives `settings()` the new field (7 days) and adds `SKIP` (7 days) and
`after_skip(k)` (k's draw time + 7 days + 10 min). Every change below is in a test that assumed a skip at rule 3's 24 h
wait (or that would now hold only because of the 7-day wait and so stop pinning what it pins). The asserts are unchanged
except where said. Each changed spot has a "round 3d" comment.

| File::test | Change | Reason |
|---|---|---|
| `test_u2_attack_s510a.py` `settings()`, `run()` | new `skip` argument, default `SKIP` | the new required setting |
| `test_u2_attack_s510a.py` constant `RNOW` (was `t(R28E) + 3 days` in 7 tests: the `test_b3_b4_real_anchor_shape...` 20 forms, the four `test_limit1_*` tests, `test_paired_limit1_and_phantom_reports_identical`) | run clock past the 02-26 evening's 7-day skip wait; one `last_added` written as `now - 2 days` (same value as before) | these pass the evening; at 3 days it now waits |
| `test_u2_attack_s510a.py` constant `SNOW` (was `t(E5) + 2 days` in 10 tests: `test_skip_row_with_bad_value...`, `test_skip_row_on_second_page...`, `test_guard2_*` (3), `test_guard1_no_page_covers_date_holds`, `test_two_slots_passed_each_one_notice`, `test_skip_not_asked_when_append_does_not_pass`, `test_notice_only_for_slots_the_cut_prefix_passes`, `test_slot_never_drawn_asked_once_across_runs`) | run clock past M4's and E4's skip wait | the passing ones need the skip; the holding ones (guards, bad value, second page) would otherwise hold only because of the 7-day wait and stop pinning the guards |
| `test_u2_attack_s510a.py::test_skip_needs_the_wait_one_second_short_holds` | `DAY - 1` / `DAY` → `SKIP - 1` / `SKIP` | the skip's own wait |
| `test_u2_attack_s510a.py::test_skip_on_one_source_absence_only` | body replaced (docstring says so) | brief: it becomes the ruling 2 test. It now waits at the old time; see "For the owner" item 1 for O alone past 7 days |
| `test_u2_attack_s510a.py::test_numbers_and_labels_change_no_output_except_carried_number`, `::test_paired_runs_shifted_values_give_identical_reports_and_text` | run-clock choices gain `8 * DAY` | keeps skipped slots in the random worlds these compare |
| `test_u2_round3c_s509a.py` constant `LATE` (was `E5 + 3 days`) | `after_skip(E(5))` | "every new draw past the wait" now includes the skip wait, so the guard tests that use it (`test_item4_no_source_read_for_the_date_no_skip`, `..._a_failed_page_covering_the_date_blocks_the_skip`, `..._no_page_covers_the_date_no_skip`) still pin the guards |
| `test_u2_round3c_s509a.py::test_item4_inside_the_wait_the_slot_waits` | wait = `SKIP` (was rule 3's wait set to 30 h); the inside run now asserts `NOTHING_ADDED` instead of no notice | the skip's own wait; by then the stall clock is past 48 h, which is ruling 3's "told at 48 hours" |
| `test_u2_round3c_s509a.py::test_item4_no_later_slot_shown_no_skip` | now = M4 + 8 days (was 5) | would hold only because of the wait |
| `test_u2_round3c_s509a.py::test_item4_lotteryextreme_inside_its_wait_is_no_later_slot` | skip wait set to 24 h in this test | M4 must be past its skip wait while E4 is inside rule 3's wait (5.5 h apart) |
| `test_u2_round3c_s509a.py::test_item4_notice_key_and_code_only_once_per_key_per_run` | now = `after_skip(M5)` (was E6 + 3 days) | two skips |
| `test_u2_round3c_s509a.py::test_item4_notice_only_in_the_run_whose_append_passes_it` | now = `after_skip(E4)`; M5 now held as lottery.net alone (was O lacking it inside the 24 h wait); stall clock given | past 7 days the old hold (O late) would have been taken from the backups |
| `test_u2_round3c_s509a.py::test_item5_evening_unshown_past_wait_is_never_drawn` | now = `after_skip(REV)` | the skip's own wait |
| `test_u2_round3c_s509a.py::test_hunt_slot_nobody_shows_then_shown_slots_inside_and_past_the_wait`, `::test_hunt_no_site_shows_the_slot_after_the_anchor_stall_is_told` | wait = `SKIP` (was rule 3's wait set to 30 h) | the skip's own wait |
| `test_u2_round3c_s509a.py::test_hunt_a_draw_shown_after_its_wait_and_after_a_later_draw_was_added_is_lost` | comment only (through `LATE`) | it still pins limit 1, now at 7 days |
| `test_u2_walk.py::test_g_absent_everywhere`, `::test_g_terminal_sessions` (4 runs), `::test_g_single_session_proved`, `::test_g_single_session_held` (2 runs), `::test_g_transition_case1_append`, `::test_g_transition_case3_nothing`, `::test_g_transition_case4_five_forms` (3 runs), `::test_anchor_unlabelled_one_row_boundary` (2 runs) | `now=after_skip(...)` of the slot passed (in `test_g_terminal_sessions` the "M5 inside its wait" run uses `after_skip(M4)`, so M5 is still inside its skip wait) | each passes a slot shown by nobody |
| `test_u2_attack_s491a.py::_cancelled` (used by `test_point9_unplayed_slot_is_passed_with_one_notice` and `test_report_json_without_default`) | now = `after_skip(E4)` (was E5 + 5 days) | E4 is passed |
| `test_u2_attack_s505a.py::test_u1_no_evening_is_a_plain_append` | `after_skip(E3)` (was `LATE`) | E3 is passed |
| `test_u2_attack_s505a.py:77` | N4 (above) | N4 |
| `test_u2_attack_s507a.py` constant `RLATE` (6 tests) | past the 02-26 evening's skip wait | these pass the evening |
| `test_u2_round3b_s506a.py::_real_shape` (7 forms of `test_f3_real_anchor_shape_no_site_is_asked_nothing_stalls`), `::test_f4_difference_behind_a_missing_draw_is_asked_for` | run clock past the skip wait | each passes a slot |
| `test_u2_rules_r3.py::test_u1_anchor_date_evening_is_a_new_lineage` (case 1 run) | `now=after_skip(E3)` | E3 is passed |
| `test_u2_sources.py::test_g_unshown_slot_waits_then_is_passed` | `SKIP - 1` waits, `SKIP` passes (was `DAY`) | the skip's own wait |

No shipped test was removed. New file: `tests/test_u2_round3d_s515a.py` (28 tests).

## Suites, BASE and NEW per file

Each file in its own process, side by side, `CUDA_VISIBLE_DEVICES=''`, `PYTHONDONTWRITEBYTECODE=1`,
`-p no:cacheprovider`, `~/venvs/torch/bin/python3`.

| File | BASE | NEW |
|---|---|---|
| test_u2_attack_s491a.py | 18 passed | 18 passed |
| test_u2_attack_s497a.py | 31 passed | 31 passed |
| test_u2_attack_s501a.py | 32 passed | 32 passed |
| test_u2_attack_s505a.py | 36 passed | 36 passed |
| test_u2_attack_s507a.py | 26 passed | 26 passed |
| test_u2_attack_s510a.py | 53 passed | 53 passed |
| test_u2_coverage.py | 18 passed | 18 passed |
| test_u2_round1_s494a.py | 72 passed | 72 passed |
| test_u2_round2_s500a.py | 44 passed | 44 passed |
| test_u2_round3b_s506a.py | 25 passed | 25 passed |
| test_u2_round3c_s509a.py | 32 passed | 32 passed |
| test_u2_round3d_s515a.py | — | 28 passed |
| test_u2_rules_r3.py | 19 passed | 19 passed |
| test_u2_sources.py | 8 passed | 8 passed |
| test_u2_walk.py | 17 passed | 17 passed |

With the module change and the helper's new field alone (before the test edits), 86 tests failed in 9 files
(`logs/new1`): 53 of them were s510a's whole file, which builds its own `Settings` without the new field; the
rest assumed the 24 h skip. Those are the changes listed above. The NEW counts are the same on a clean `git archive` of BASE_SHA with
`package_s515a.diff` applied (`verify/c1`). `r3d_only_s515a.diff` applied on BASE_SHA + s509a + s510a_tests gives files
byte-equal to the worktree (`verify/c2`, all 17 files). `pyflakes`: clean on the module and every U2 file, except the
unused `make_input` import in `test_u2_attack_s505a.py` that READY_s509a already noted.

## Loop simulation

Script: `~/s515a_scratch/hunt/hunt.py`, written for this round from READY_s509a's description. 150 worlds per setting.
Each world: 20 slots after the anchor, 93% drawn. Each site shows a drawn slot with a per-world chance of 0.90-0.95,
after a delay of 0 to dmax hours. 3% of shown values are wrong. Numbers are random or off by one. Each page fails in 5%
of runs. Phantom rows (one site shows a slot that was not drawn) at the given chance. A run every 4 h for 26 days, so
the 7-day wait of the last slot ends with 9 days to spare. Each run's append goes into the stored record and moves
`last_added_at`. Every page covers every date up to the run's day. Sites never drop a row once shown and coverage
only grows, so the simulation cannot show limit 7 (a draw accepted, then skipped; Beta R2 Q9). Checks every run: (a) the walk passes a slot that a
read page shows in that run; (b) a stall of 48 h or more with no NOTHING_ADDED. At the end, each drawn slot that is not
stored is either lost for good (behind the anchor) or still held (after it).

| Setting (dmax h, phantom, rule 3 wait h, skip wait) | drawn slots | stored | lost for good | (a) passed while shown | (b) stall ≥ 48 h untold | slots passed | passed at (h after draw) |
|---|---|---|---|---|---|---|---|
| 6, 0, 24, 7 d | 2809 | 2588 | 1 (shown by no site ever) | 0 | 0 | 168 | 170-218 |
| 20, 0, 24, 7 d | 2790 | 2578 | 0 | 0 | 0 | 192 | 170-222 |
| 40, 0, 24, 7 d | 2797 | 2488 | 0 | 0 | 0 | 178 | 170-218 |
| 6, 0.05, 24, 7 d | 2769 | 2407 | 0 | 0 | 0 | 183 | 170-214 |
| 40, 0.05, 24, 7 d | 2788 | 2391 | 0 | 0 | 0 | 163 | 170-222 |
| 40, 0, 48, 7 d | 2795 | 2455 | 0 | 0 | 0 | 171 | 170-218 |
| comparison: 40, 0, 24, skip 24 h | 2789 | 2591 | 19 | 0 | 0 | 201 | 26-82 |
| comparison: 40, 0.05, 24, skip 24 h | 2780 | 2522 | 14 | 0 | 0 | 200 | 26-74 |

What it shows:
1. **Draws lost for good, 7-day wait: 1 in 16,748 drawn slots.** It is world 119 of the first setting: slot
   2030-04-11 midday was drawn, but in that world no site ever showed it (each site misses a slot on its own with 5-10%
   chance; all four missed). No rule can add a draw no source shows. It was passed 175.5 h after its draw time. Every
   other drawn slot that some site showed, at any delay up to 40 h, was stored or is still held.
2. **The comparison rows are the old behaviour (skip at 24 h):** 19 and 14 draws lost, every one shown first 28-38 h
   after its draw and passed at 26-35.5 h (the earliest, 26 h: `hunt/r/res_7.json[35].lost[0]`, the April 9 evening;
   Beta R2 finding 3). That is READY_s509a's limit 1. The 7-day wait removes it in these worlds.
3. (a) and (b) are 0 in every setting.
4. Drawn slots neither stored nor lost (about 210-400 per setting) are held at the end of the world, behind rule 3-5
   holds (`SINGLE_SOURCE` 14-27 worlds, `SOURCE_DISAGREE` 4-9 worlds) or phantom rows; each such stall had its
   NOTHING_ADDED. These are READY_s509a's finding 3 and limit 2, unchanged. A few worlds end with `SLOT_NOT_SHOWN` at a
   slot that was passed in earlier runs: the final run had a failed page covering that date (guard 2). Traced in one
   world (`trace.py 6 110 40 0 48 168`): the real stop in the other runs was a `NOT_ACCEPTED` rule 3 hold.
5. "Phantom stored" 3 and 1 in the 5% phantom settings: a phantom on O's page goes in under rule 2 (ATTACK_s510a,
   "Phantom on O: stored"). Unchanged by this round.

## Mutants

Runner: `~/s515a_scratch/mut/run.py`. Each mutant gets a fresh tree (the worktree's `utils/` and root `*.py`, the 15 U2
test files and the helpers), one or more text changes in the module, every `__pycache__` removed and checked absent,
`PYTHONDONTWRITEBYTECODE=1`, each test file in its own process. The unmutated tree fails 0 tests. Full lists:
`mut/r1/res.json`.

| Mutant | Item | Change | Failing tests | Killed by (named) |
|---|---|---|---|---|
| R2_dropped | ruling 2 | the ruling 2 clause removed | 7 | `test_r2_backups_short_of_net_plus_one_u_read_for_the_date_wait` (4 forms), s510a `test_skip_on_one_source_absence_only` |
| R2_any_one_source | ruling 2 | O-or-(N and one U) weakened to any one source | 7 | the same |
| R2_net_alone | ruling 2 | lottery.net alone is enough | 4 | `..._wait[net_alone]`, `test_r2_held_slot_tells_the_owner_at_48h`, `test_skip_on_one_source_absence_only` |
| R2_u_pair_without_net | ruling 2 | corner + lotteryextreme without lottery.net is enough | 1 | `..._wait[corner_extreme]` |
| R2_extreme_inside_wait_counts | ruling 2 | lotteryextreme counts inside its own wait | 1 | `test_r2_net_plus_extreme_inside_extreme_s_wait_waits` |
| R3_tied_to_24h | ruling 3 | skip wait tied back to rule 3's 24 h setting | 17 | `test_r3_one_second_before_seven_days_waits_at_seven_days_passes`, `test_skip_needs_the_wait_one_second_short_holds`, `test_item4_inside_the_wait_the_slot_waits` |
| R3_ignored | ruling 3 | skip wait ignored | 22 | `test_r3_one_second_before...`, `test_limit1_closed_anchor_unnumbered_evening_unshown` |
| R3_and_rule3_wait | ruling 3 | passed when either wait is over | 17 | `test_r3_one_second_before...` |
| R3_not_validated | ruling 3 | the new setting not validated | 9 | `test_r3_setting_validated_like_the_other_waits` (8 forms), `test_r3_setting_required_no_code_default` |
| R3_backup_wait_uses_skip | ruling 3 | rule 3's backup wait reads the skip setting | 54 | `test_r3_backup_wait_unchanged_at_24h_whatever_the_skip_setting` and more |
| N4_o_number_unreads | N4 | O unread when its number is not one more than O's previous number | 26 | `test_rule6_official_out_of_sequence_number_changes_nothing_o_stays_read` and more |
| G2_removed | guard 2 (s509a) | guard 2 removed | 3 | `test_guard2_page_covering_date_not_read_blocks_pass` (2), `test_item4_a_failed_page_covering_the_date_blocks_the_skip` |
| G1_and_R2_removed | guard 1 + ruling 2 | both removed | 10 | `test_guard1_no_page_covers_date_holds`, `test_item4_no_page_covers_the_date_no_skip` |
| I4_no_later_needed | item 4 (s509a) | passed with no later slot shown | 1 | `test_item4_no_later_slot_shown_no_skip` |
| I4_extreme_inside_wait_later | item 4 (s509a) | lotteryextreme inside its wait counts as a later slot | 1 | `test_item4_lotteryextreme_inside_its_wait_is_no_later_slot` |
| I4_notice_every_walk | item 4 (s509a) | notice for every slot the walk passes | 3 | `test_item4_notice_only_in_the_run_whose_append_passes_it` |
| **G1_removed** | guard 1 (s509a) | guard 1 alone removed | **0 (survives)** | none, and none can: see below |

`G1_removed` is an equivalent mutant now. Ruling 2 needs O, or lottery.net plus one U member, read for the date. That
implies guard 1 (at least one source read for the date). Guard 1 stays as ruled (3:37 PM ruling 1) and does nothing
that ruling 2 does not already do. `G1_and_R2_removed` shows the guard 1 tests still pin the pair.

## Limits

1. **N3 (stated limit, not built).** A row filed on a page whose dates do not include the row's date fails that page
   (`ROW_OUTSIDE_DATES`) but does not hold the slot under guard 2, which looks only at pages whose dates include the
   slot's date. s510a's `test_guard2_page_failed_by_row_outside_dates_does_not_cover_that_row` pins it (now at the 7-day
   clock). A loss needs only the sources that qualify under ruling 2 to be read and silent for the date, with no
   visible row on any other live page; not every other source (Beta R2, remaining limits).
2. **What the 7-day wait costs.** A slot that was truly never drawn holds every draw after it for at least 7 days after
   its own draw time. The 7 days is a minimum, not a fixed time: "plus up to one run" holds only when every other test
   and the cut let the walk move at the next run; a failed page covering the date or missing ruling 2 sources can hold
   it with no end (Beta R2 finding 2). Measured: of 1,055 skips crossed by simulated appends (`res_1` to `res_6`), 285
   took longer than 172 h, the longest 222 h (Beta R2 finding 2); with runs every 4 h. While it holds,
   NOTHING_ADDED is asked once the stall clock passes 48 h and then every 24 h: about five or six notices for one
   never-drawn slot. That count is an estimate from the code; the simulation counts requests on each poll, repeats
   within one period included, not distinct notices per gap (Beta R2 finding 2). If ruling 2's sources are not read for that
   date (for example U4 fetches no page of O, and none of lottery.net with a U member, for it), it holds until they are,
   told the same way.
3. **Limit 1 is not gone, only moved.** A drawn slot that every site shows only after 7 days, once a later draw is in,
   is still lost for good (`test_hunt_a_draw_shown_after_its_wait_and_after_a_later_draw_was_added_is_lost`, now at
   7 days). With site delays up to 40 h the simulation lost none.
4. **A drawn slot that no site ever shows is passed** after the skip wait (simulation finding 1). No source can supply
   it.
5. **O alone read and silent passes a slot** after the skip wait, as ruling 2's words allow. See "For the owner"
   item 1.
6. READY_s509a limits 2 (phantom row holds), 4-7 (G1, G2, N1, notice timing) are unchanged.
7. **A draw accepted in one run can be skipped as never drawn in a later run** when the official page's history no
   longer reaches its date (Beta R2 Q2, Q4). Owner 2026-12-21 5:08 PM: a stated limit, measured in the dry runs. U2
   keeps no memory of keys it accepted but could not yet append.

## For the owner

1. **Ruling 2 and O alone.** The ruling reads: "a slot is skipped only when the official site was read for its date, or
   lottery.net plus one of lotterycorner and lotteryextreme were. One site's silence is not enough." Built as written: O
   read for the date is enough. So G3's own world (O read and silent; lottery.net and corner not listed for the date)
   still passes the slot, once the 7-day wait is over (`test_r2_official_alone_read_and_silent_others_not_listed`). The
   brief's test list asks for that world to wait. I read "one site's silence" as a backup's silence, because the ruling
   names O alone as enough and calls it "the same two-sites rule ... for adding a draw", where O alone adds a draw. If
   the owner means O's silence alone must not pass a slot, the change is one line (`:699`: drop the `read_for(SRC_O, k)
   or`), and that test flips. Owner's call.
2. **Registration.** No registry, manifest or config file names U2's waits today. That is not "nothing to add"
   (Beta R2 finding 1): REV9 section 12 requires each source setting in the committed scraper configuration, required
   before any request, with the config's sha256 in the local step record and the stage report. Registering
   `never_drawn_wait_seconds = 604800` there, with the other three, goes on U4's checklist (owner 5:08 PM item 3).

## For Beta

- Ruling 2: check `slot_state` (`:687-703`) against the 3:37 PM block. Is `read_for` (`:605-611`) the right meaning of
  "read for the date"? It is the same test guard 2 and guard 1 use.
- Ruling 3: `past_skip_wait` (`:565-567`) replaces `past_wait` only in `slot_state`. `last_shown` and `ext_usable` still
  use rule 3's 24 h wait (U4). Is that right for "a read source shows a later slot"?
- Guard 1 is implied by ruling 2 (mutant `G1_removed` survives as equivalent). It stays as ruled.
- The simulation's assumptions (`hunt/hunt.py`), and its comparison rows at the old 24 h skip.
- For the owner item 1 (O alone).

## Stopped on

Nothing was left unbuilt in the scope. One reading choice is open for the owner: "For the owner" item 1 (ruling 2's
words against the brief's first ruling 2 test case). I built to the ruling's words.

## Files

In `docs/drafts/u2_r3d_20261221/`:
- `package_s515a.diff`: cumulative against BASE_SHA: `utils/draw_source_decide.py`, all 15 `tests/test_u2_*.py`
  (s510a's and this round's included) and `tests/u2_draw_source_helpers.py` (17 new files).
- `r3d_only_s515a.diff`: this round only, against BASE_SHA + package_s509a + package_s510a_tests (12 files, one new).
- `READY_s515a.md`: this file.
- `SHA256SUMS`: the three files above, paths relative to this folder.

Only U2's own files were touched. No commit, push, branch, pipeline, GPU, rig, network or ssh. No real dataset,
pointer, draw file, ledger or receipt was opened.
