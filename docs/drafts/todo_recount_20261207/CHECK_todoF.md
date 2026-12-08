# CHECK todoF: attack on the todoE recount of `docs/TODO_CONSOLIDATED.md`

Read-only check, 2026-12-07. Base: main `f2da380`, `docs/TODO_CONSOLIDATED.md` sha256 `28acb244…bbf` (this worktree, equal to `f2da380`).
Target: `worktrees/20261207-180827-todoE/docs/TODO_CONSOLIDATED.md`, sha256 `d703207e38955ae4f4dc1c2a8242b4e1abe01cb0c49040d34717a68ccac20b1a`.
Notes read: `APPLY_REPORT.md` §Counts and §Landing check only. Nothing committed or pushed. No GPU, no rigs.

## Prior record

- Searches: this check's subject is one diff. No new item is raised. All findings below are about the todoE edit. Label: NEW (a check of an unlanded edit).
- Not searched: the host, ser8, the private repository, and project files that are not in the repository. The Beta and Gemini review files the target says are "not on main" were not opened.

## Method

Rows were parsed per section heading as markdown table rows. Each main row was matched to a target row in the same section when every old cell appears verbatim inside the matching new cell. Cited commits were checked with `git merge-base --is-ancestor` and `git show --stat`. Cited `file:line` locations were read on `f2da380`.

## Status moves (DONE / LANDED / PARTLY / SUPERSEDED)

Line numbers are in the target file.

| Row | Change | Verdict | Evidence |
|---|---|---|---|
| §0 item 7 (:104) | PARTLY, Lane 1 gate v1 LANDED | HOLDS | `c265d3c` adds `agents/walk_forward_gate{,_apply,_io,_stats}.py`, `configs/walk_forward_gate.json`, `scripts/walk_forward_gate.py`; `configs/walk_forward_gate.json:6` `"apply": "off"`; `agents/watcher_loop.py:1163-1172` loads it; `d97d26a` = watcher_agent.py only |
| §0 H2 (:111) | DONE, LANDED `f2da380` | HOLDS | `prediction_generator.py:536-540` `except UnicodeEncodeError`; `:1311` `_retire_canonical_prediction`; `tests/test_step6_open_items_h2_s5_a6.py` (added in `f2da380`) |
| §0 FIFO config (:112) | DONE, LANDED `f2da380` | HOLDS | `prediction_generator.py:118` `_open_config_checked`, O_NONBLOCK open + `os.fstat(fd)` |
| §0 config refusal (:113) | DONE, LANDED `f2da380` | HOLDS | `:1338` `_config_refusal`, `:1348` `_log_absent_config_reason`; `OWNER_RULING_step6_absent_config_log_20261207.txt` exists in `logs/e2e_session/` |
| §0 non-path checkpoint (:114) | DONE, LANDED `f2da380` | HOLDS | `prediction_generator.py:529-550` `isinstance(checkpoint_path, str)` refusal |
| A1 (:149) | LANDED `c265d3c` + `d97d26a` | HOLDS | gate files, `tests/test_walk_forward_gate_*.py`, `docs/drafts/item7_v1/READY_ITEM7_*` in `c265d3c --stat` |
| A13 (:161) | DONE `5fe26c7` | HOLDS | `5fe26c7` touches CLAUDE.md and AGENTS.md; `git log -S'File hashes are policy' -- CLAUDE.md` → `5fe26c7`; `AGENTS.md:99-102` |
| B21 (:199) | DONE, LANDED `ccb1d75` | HOLDS | `watcher_policies.json:120-121` `grading_rules: "fixed"`, `early_stop_round_base: 1`; file in `ccb1d75` |
| B39 (:217) | DONE, LANDED `75b4e8c` | HOLDS | `75b4e8c --stat`: window_optimizer_bayesian.py, `tests/test_b39_s149_no_alias_write.py`, `docs/exchange/from_gemini/X-B39-S149_R1_GEMINI_REVIEW.md` |
| B43 (:221) | PARTLY, `af03612` | HOLDS | `af03612 --stat`: the three named test files |
| B57 (:236) | DONE, LANDED `ccb1d75` | HOLDS | `docs/REMOTE_NODE_SETUP_CHECKLIST.md:51` §1.4 linger; `preflight_check.py` linger check; `tests/test_step2_recheck_inputs_s109f.py` in `ccb1d75` |
| B64 (:243) | DONE, `c265d3c` | HOLDS | `tests/test_walk_forward_gate_owner_s104a.py`, `READY_ITEM7_OWNER_ANSWERS_20261205.md` in `c265d3c` |
| B65 (:244) | DONE, `c265d3c` | HOLDS | `tests/test_walk_forward_gate_final3_s105a.py`, `READY_ITEM7_FINAL3_20261205.md` in `c265d3c` |
| B66 (:245) | DONE, `c265d3c` | HOLDS | `tests/test_walk_forward_gate_crosscheck_s106a.py` in `c265d3c`; `configs/walk_forward_gate.json:35-36` (16 blocks, 1e-12) |
| B67 (:246) | PARTLY | HOLDS | `docs/SESSION_CHANGELOG_20261206.md:112` run 2c "Steps 0-6 all PROCEED" (on main, `e5f380e`) |
| B68 (:247) | DONE, `ccb1d75` | HOLDS | `RUNBOOK_STEP0_6_THREE_RUNS_20261203.md:1733` §13b, `:1748` §13c; file in `ccb1d75` |
| B70 (:249) | DONE, `c265d3c` | HOLDS | `tests/test_walk_forward_gate_fixpass_s109e.py`, `READY_ITEM7_FIXPASS_20261205.md` in `c265d3c` |
| B71 (:250) | DONE, LANDED `c265d3c` | HOLDS | `test_walk_forward_gate_fixpass_s109e.py:3` A3-1, `:55` A3-1 block |
| B72 (:251) | DONE, LANDED `c265d3c` | HOLDS | same file `:5` A3-2, `:166` |
| B73 (:252) | DONE in the repo | HOLDS | same file `:7` A3-3, `:283`; host side correctly marked not checked |
| B74 (:253) | DONE, LANDED `c265d3c` | HOLDS | same file `:9` A3-4, `:390` |
| B76 (:255) | DONE, LANDED `ccb1d75` | HOLDS | `scripts/make_run_cut.py`, `tests/test_make_run_cut.py` in `ccb1d75` |
| B79 (:258) | PARTLY | HOLDS | `watcher_policies.json:136` `"max_retries": 0` |
| B81 (:260) | DONE, `ccb1d75` + `1af34ab` | HOLDS | both on main; subjects "Land 1: run-1 fix rows R1-1..R1-9…" / "Land 1: WATCHER owner files" |
| B83 (:262) | DONE, `ccb1d75` | HOLDS | `READY_STEP2_RECHECK_INPUTS_20261205.md`, the s109f test and preflight linger check all in `ccb1d75` |
| B88 (:267) | DONE, s109v in `ccb1d75` | HOLDS | the `ccb1d75` message names "s109v docs" |
| B90 (:269) | DONE | HOLDS | `ccb1d75`, `1af34ab` on main |
| B92 (:271) | DONE, LANDED `c265d3c` + `d97d26a` | HOLDS | `X-ITEM7-LANE1_R1..R4_BETA_REVIEW.md` and `LEDGER.md` in `c265d3c`; G01/s111a in the commit subject |
| B99 (:278) | PARTLY | HOLDS | `agents/watcher_agent.py:3760` "nothing (retries are off)" |
| B108 (:287) | DONE, LANDED `c265d3c` | HOLDS | `tests/test_why_report_auto.py:51` W2.no_real_sender, `:255` `[B108 2026-12-06]`, `:275` `_g_stub` |
| §3(b) :556 | still PARTLY, lines moved | HOLDS | `watcher_agent.py:3512` `def run_pipeline`; `:4748-4756` CLI dispatch; `watcher_dispatch.py:545`/`:583` selfplay_retrain |
| §3(b) :562 | PARTLY (transforms done) | HOLDS | `chapter_13_acceptance.py:242` `class SelfplayCandidate`, `:258` `transforms`, `:80-83` lineage record-only, default `drop`; `406c889` on main and touches the file |
| §3(d) :601 | PARTLY | HOLDS | `RESULT_STEP0_6_RUN1_20261205.md:153` "100 of 100 tri[als]", added in `ccb1d75`; changelog `:112` |
| §3(d) :612 | SUPERSEDED (Step 5 side) | HOLDS | `fcd2aeb` "Step 5: the old persistent-worker/vmap path refuses"; §0 row :81 and §3(b) vmap row :564 exist |
| §3(e) :620 | SUPERSEDED by C18 | HOLDS | C18 row (:307) names `.s172_accumulator`; `AUDIT_PASS2_FILES_20261204.md:134` F2 |
| §3(e) :624 | PARTLY | HOLDS | `7b10d2d` removes `!bidirectional_survivors_all.npz`; `.gitignore:75-78` records it; `.gitignore:42` `!config_*.json` still present |
| §3(f) :648 | still PARTLY | HOLDS | `utils/step1_sampler.py:126` `check_sampler_label`; `window_optimizer_bayesian.py:487` calls it; no `optuna_version` check in step1_sampler.py |
| §3(f) :657 | still PARTLY | HOLDS | `agents/watcher_loop.py:291-306` raises `LoopRefusal` |
| §3(f) :669 | DONE, LANDED `c265d3c` | HOLDS | as item 7 above |

**39 HOLDS, 0 WRONG.** Every cited commit is an ancestor of `f2da380`: f2da380, c265d3c, d97d26a, af03612, ccb1d75, 75b4e8c, 5fe26c7, 1af34ab, 7b10d2d, fcd2aeb, 4135951, d1dfa3f, 406c889.
R-22 (:99, "IN REVIEW, NOT LANDED") and B106/B107 ("BUILT, NOT LANDED") do not move to a closed status and were not checked further.

## 1. Rows lost

**None.** Every main row in sections 0, 0b (A, B, C), 1, 3 (a)-(f), duplicates, 4, 5, 6 and 7 is in the target with each old cell verbatim inside its new cell. There is one exception, B109, at the cell level:

- **B109 (main :275 → target :288), first cell altered.** `B109 / WATCHER, autonomy (owner 2026-12-06 17:36)` becomes `B109 / **HIGH**, WATCHER autonomy (owner 2026-12-06 17:36; HIGH 2026-12-07 12:42)`. The comma after "WATCHER" is gone, so the old text is no longer verbatim. The status and evidence cells keep the old text, and the dated note is added. Cosmetic.

Table rows per section, main → target:

| Section | Main | Target |
|---|---:|---:|
| 0 | 49 | 57 (+8) |
| 0b (A) | 25 | 25 |
| 0b (B) | 116 | 118 (+2: Gemini F1 row :222, B117 :296) |
| 0b (C) | 79 | 79 |
| 3 (a)/(b)/(c) | 18/23/12 | 18/23/12 |
| 3 (d)/(e) | 14/17 | 14/19 (+2 :637, :638) |
| 3 (f) | 29 | 29 |
| 4 | 11 | 11 |
| 5 / 6 | 38 / 53 | 38 / 53 |

Before = 393 and after = 405 match the counts in section 1 and in the APPLY_REPORT. The 12 rows added match "12 new rows".

## 2. History kept

Every changed cell keeps the main text verbatim (B109's first cell is the one exception above). Every added fragment carries `2026-12-07`: none of the prefixes or suffixes found lacks the date. The only undated additions are the closing `)` of the "(2026-12-07 recount; was: …)" anchor wrappers.

## 3. Section 1 recount table

- **Row totals: all match.** Recounted per section: 57, 25, 118, 79, 53, 33, 29, 11 = 405. Each row of the table sums to its Rows value. Each column sums to its Total: 24/46/14/69/65/90/84/2/11. Open = 308.
- **HAND and CLEANUP lists match.** The id lists in APPLY_REPORT §Counts give HAND 1/1/4/0/3/1/4 and CLEANUP 0/3/5/60/1/0/0, which equals the table.
- **§3 (a)-(c) and (f) reproduce from the rows' own Waits-on cells.** Rows the recount closed are taken out.
- **§3 (d)-(e) does NOT reproduce from the rows' own cells. It reproduces only from the APPLY_REPORT's classification.**
  - Read from the Waits-on column, with the two SUPERSEDED rows removed, the counts are FLEET 0, OWNER 5, REVIEW 18, NONE 8, SUPERSEDED 2.
  - The table says FLEET 1, QUESTION+HAND 6, REVIEW 16.
  - Cause 1: row :601 is classed FLEET (APPLY_REPORT line 81), but its Waits-on cell still says `REVIEW`.
  - Cause 2: row :611 (Phase 3B) is listed as a QUESTION, but its cell says `REVIEW (list requires TB review)`.
- **Stale Waits-on cells on rows the recount closed.** These cells were not updated to the new status:
  - :612 SUPERSEDED, cell still `FLEET (Zeus + real survivors)`.
  - :620 SUPERSEDED, cell still `OWNER`.
  - :669 DONE, cell still `OWNER`.

  A reader who counts the column gets numbers that differ from section 1. This is a consistency defect in the edit, not a wrong count.
- The classification of §0 and §0b rows depends on the STATUS_A file and was not recounted row by row. Only the totals, the HAND/CLEANUP id lists and the QUESTION list were checked.

## 4. "Owner questions open" list (target :386-433)

- 46 lines: 1 §0, 7 A, 27 B, 1 C, 1 §3(b), 1 §3(d), 4 §3(e), 4 §3(f). This equals the QUESTION column.
- Every named A/B/C id exists, and every status reads OPEN, PARTLY, UNLANDED, HELD, PARKED or "waits on the owner". The §0 row "Root `test_prediction_generator.py` red" exists (:88). B44 is correctly removed (answered 17:30, ruling file exists).
- **Possible omission (judgment, not a count error): A5 (:153).** Its status still names "Stage 2 owner questions Q1 … Q2 … Q3 … Q4" to "decide with this port or retire". It is not on the list, not in HAND, and not in CLEANUP. Either list it, or record why it is NONE.
- §3(d) Phase 3B is on the list, but its own Waits-on cell says REVIEW (see section 3 above).

## 5. Landing check

`python3 scripts/todo_landing_check.py` in the todoE folder: **rc 0**, `todo landing check: pass against base HEAD`. `git status --porcelain` was the same before and after: ` M docs/TODO_CONSOLIDATED.md`, `?? docs/drafts/todo_recount_20261207/`.

## Other

All four owner ruling files the target cites for 2026-12-07 exist in `~/distributed_prng_analysis/logs/e2e_session/`: step6_absent_config_log, run3_decisions_b109_high, b44_selfplay_questions, gemini_r22_and_builds.
