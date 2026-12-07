# READY: item 7 Lane 1, second fix pass after attack 2 (s99f4, 2026-12-05)

Team Alpha, task s99f4-item7-fix2. Folder `/home/michael/tfm_worktrees/s99f` (= `/mnt/scratch/tfm_worktrees/s99f`).
Nothing was committed or pushed. No GPU, no LLM, no pipeline run, no relay. Nothing was written in
`/home/michael/distributed_prng_analysis`. No real draw value was printed or written.

## Prior record

**Searches run:**
- `grep -rliE "s99f4|fix2|attack2|X3-1|X1-1"` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`.
  Result: 10 hits. Each hit was read in context (`grep -noE ".{30}(...).{30}"`). All are other tasks' folder names
  (`s11f_gradeattack2`, `s12s_4cfix2`, `fix2-ll8-anorm`, `s49x_hashattack2`). None records this pass.
- `grep -rliE "journal head|head mark|child.token|per-try secret|calibration_basis"` over the same set plus
  `docs/drafts/item7_v1/`. Result: 3 hits. All are the existing config key `forbidden_child_tokens`, in
  `READY_ITEM7_PORT_20261204.md:320` and `BRIEF_AMENDMENTS_ITEM7_LANE1_20261204.md:39`. Nothing on the new mechanisms.
- `grep -nE 'item 7|Item 7' docs/TODO_CONSOLIDATED.md`: the item 7 row (Lane 1 built, unlanded) and the build order of
  2026-12-04 (`:50`).

**Documents that record the subject:**
- Attack 2: `/home/michael/tfm_worktrees/s101x/ATTACK2_ITEM7_LANE1_20261205.md`, §2 (the findings) and §3 (the
  suite list).
- First fix pass: `docs/drafts/item7_v1/READY_ITEM7_FIX_20261204.md`. §5 and §6 give the earlier suites and files.
  §8 holds owner questions 7 (calibration: "the first full calibration run for a layout counts") and 11 (practice
  data).
- Brief amendments A15 and A21: `BRIEF_AMENDMENTS_ITEM7_LANE1_20261204.md:58,64`.

**Labels:**
- Every finding repaired here is ALREADY RECORDED in attack 2 §2; this report gives its status.
- The new mechanisms are NEW: the per-try child token, the journal head mark, `calibration_basis` in the
  declaration, the `full` flag on calibration runs and `FORBIDDEN_CHILD_FLOOR`.
- CHANGES A RULING: none. X2-2 now follows the rule stated in owner question 7.

**Not searched:** the host outside this box's folders, ser8 archives, the private repository, and project files
outside the repository.

## 0. Summary

- **Both HIGH findings are repaired** (X1-1, X3-1), and so are **all 12 MEDIUM**. Of the 21 LOW, 20 are repaired
  and 1 is partly repaired (X2-7: an absent `ok` flag is still accepted; see §2).
- **All 30 attack 2 defect tests:**
  - Before: all 30 fail on the tree as it stood (`.proof/a2_before/*.log`: 10 + 12 + 8 failed).
  - After: 29 pass and one skips by its own design (X2_3b, see §2).
  - The 48 controls still pass.
- **Every suite in the attack 2 §3 list** is green on the new tree. So is every other suite that names a touched
  module (§3). Two suites fail, and they fail the same way on the base tree.
- **Method:**
  - Three repair agents worked side by side, one per area, each in its own copy (`.proof/fix2_x1`, `_x2`,
    `_x3`).
  - Their edits were 3-way merged by the lead (`git merge-file`, base `.proof/fixed`). All 27 file merges were clean.
  - The lead then made two test fixes after the merge (§2, "Lead's own edits").
- **Base for the suites:** the tree before these edits is sha256-identical to the tree that attack 2 ran
  (`sha256sum -c /home/michael/tfm_worktrees/s101x/manifest.sha256` in this folder: rc 0, 0 mismatches). Its §3
  results are therefore the base for the gate suites. For the other suites, the base is READY §5 (same tree) or a
  base run made here.
- **Landing set:** `.proof/fixed` now equals the new tree. The diff over the tree excluding `.proof`, `.git`,
  `__pycache__` and the ignored `logs/` is empty. 92 files land, plus this report (§4).
- **Owner-by-hand files:** neither `agents/watcher_agent.py` nor `agent_manifests/` was touched in this pass.
  - `agents/watcher_agent.py` is still in the landing set, from the port.
  - Its sha256 is unchanged against the attack 2 manifest.

## 1. Before and after, the attack 2 files

| File | Before (tree as it stood) | After (new tree) |
|---|---|---|
| `tests/attack2_item7/test_res_leak.py` | 10 failed, 11 passed | 21 passed |
| `tests/attack2_item7/test_gate_core.py` | 12 failed, 28 passed | 39 passed, 1 skipped (X2_3b) |
| `tests/attack2_item7/test_io_apply.py` | 8 failed, 9 passed | 17 passed |
| all three files in one pytest process | not run before; after merge, before the lead's H-1 edit: 14 failed, 16 errors | 77 passed, 1 skipped |

- Before logs: `.proof/a2_before/{res_leak,gate_core,io_apply}.log`.
- After logs: `.proof/fix2_proof/res/fixed__test_{res_leak,gate_core,io_apply}.log` and
  `fixed__attack2_all_one_process.log`.

## 2. Each finding: what changed, and its test

Line numbers are in the new tree. "F→P" means the named attack 2 test failed before and passes now.

### HIGH

**X1-1. A gate try on a date-disjoint foreign dataset was not refused.** F→P, `test_X1_1_gate_try_declared_on_foreign_dataset_is_not_refused`.
- `agents/walk_forward_gate.py:643-650`: `declare_try` refuses `DATASET_MISMATCH` unless the dataset binding has
  `offset_valid True`. The refusal comes before any journal line, so no try is charged.
- `utils/gate_reservation.py:606-612`: `check_range` refuses `DATASET_MISMATCH` when `offset_valid` is not True and
  the call is a gate call (purpose `gate_try`, or any gate_try given). It no longer returns early for a gate call.
- The committed `admit_disjoint_dates` setting still works for ordinary use. A `wf_arms` or `step3_label_block`
  check without a gate_try is still admitted on a foreign dataset. The wf self-test R0 uses this on its 2001
  fixture, and W passes.
- New unit test: `test_s101x_gate_try_needs_reserved_dataset_and_its_child_token` (`tests/test_gate_reservation.py`).

**X3-1. A crash inside `rollback()` left the rollback at STAGED, and `reconcile` crashed.** F→P, `test_X3_1_reconcile_after_crash_inside_rollback_between_staged_and_committed`.
- The rollback's commit step is now one helper, `_rollback_commit` (`agents/walk_forward_gate_apply.py:1585`),
  used by both `rollback()` and `reconcile()`.
- `reconcile` (`:642-665`) finds a restore rollback at STAGED with no claim and finishes it forward. It writes
  the same ROLLBACK_COMMITTED line `rollback()` would have written, so the rolled-back change leaves force.
  - This is safe because `rollback()` writes INTENT, STAGED and COMMITTED inside one journal-lock section.
  - If the kept checkpoint copy no longer verifies, it writes ABORTED (`rollback_restore_unavailable`), and the
    owner's next rollback takes the rebuild route.
- `claim is None` is guarded at every use (`owner_alive` `:543`, `_restore_live` `:575`, `:668`).
- Loop side: any non-GateError inside the hook's `reconcile` is now raised as `GateError RECONCILE_FAILED`
  (`:953-960`), so the loop's `_gate_hook` refuses cleanly. `agents/watcher_loop.py` is unchanged.
- New tests in `tests/test_walk_forward_gate_attack_apply.py`:
  - `test_s99f4_X3_1_rollback_crash_with_kept_copy_broken_aborts_then_rebuilds`;
  - `test_s99f4_X3_1_non_gate_error_in_reconcile_fails_closed_named`.

### MEDIUM

| ID | What changed | Test |
|---|---|---|
| X1-2 (bearer gate_try) | `declare_try` makes a per-try secret (`secrets.token_hex`) at `walk_forward_gate.py:691`; TRY_DECLARED records only its sha256; the secret is held in memory (`:752`) and handed only to the gate's own `check_range` and wf child via the hook-context env (`:1619`, `:1633`). `gate_reservation.py:547-556` refuses a gate_try whose token does not match the recorded hash. The hook (`walk_forward_gate.py:898`) and the builder (`e2e_build_run_copy.py:327-342`) refuse a gate_try with no token or a token on argv. | X1_2a F→P, X1_2b F→P |
| X1-3 (caller-chosen config) | New `require_committed_reservation` (`gate_reservation.py:297-317`): a config named by a caller must equal the committed config in slices, reservation, settings, state root and stop file, else `RESERVATION_INVALID`. Called by the builder's `--gate-config` (`e2e_build_run_copy.py:321`) and the wf hook's `config_path` (`walk_forward_gate.py:895`). | X1_3a F→P, X1_3b F→P |
| X1-4 (NULL row drops trial table) | `utils/search_horizon.py:351-363`: a row with a NULL offset or window size, or one no session option maps, counts as reading the whole range (worst case); the other rows are kept. The `except HorizonError: tt = None` is gone (`:399`). | X1_4 F→P |
| X1-7 (generation dir not tied) | `selfplay_orchestrator.py:904-926`: a named generation must be the one the survivors' NPZ resolves to, and that NPZ must hash to the generation's `artifact_sha256`. | X1_7 F→P |
| X1-8 (cache by path only) | `selfplay_orchestrator.py:894-901, 940-946`: the cache key is the path plus the sha256 of the survivors file, the resolved generation, the NPZ sha256, and the dataset path and sha256. | X1_8 F→P |
| X2-1 (calibration from apply-time config) | `planned_geometry` writes a `calibration_basis` block into the declared geometry: primary_k, draw_space, node_alpha, n_min, lambda (`walk_forward_gate.py:816`; key list `walk_forward_gate_stats.py:55-59`). `calibration_status` (`stats.py:524-532`) builds the geometry from that declared basis. A geometry with no basis or a different `pass_test` is "not passed". The signature is unchanged. | X2_1 F→P; new `tests/test_walk_forward_gate_stats.py` test |
| X2-2 (reroll by raising replicates) | Each calibration run line records `full`, judged when the run is made (`walk_forward_gate.py:1454`). `_governing_run` (`:1386`) uses that flag, so raising `calibration_replicates` later does not free the layout. Older lines without the flag use the old comparison. | X2_2 F→P; control `low_replicate_run_does_not_govern` still passes |
| X2-3 (empty required scenarios) | The loader (`walk_forward_gate.py:323`) refuses a required list that is not a list or lacks N0. `calibrate` (`stats.py:489`) refuses an empty list. | X2_3a F→P. X2_3b: FAIL→SKIP. The attack test skips itself once the loader refuses (`pytest.skip("loader refuses (X2-3a repaired)")`). Its consequence, `calibrate` with `[]`, is pinned by the new stats test. |
| X2-4 (config replaces safety lists) | `FORBIDDEN_CHILD_FLOOR` (`walk_forward_gate.py:977`, from PLAN_ITEM7_v2 `:440` G31 and CLAUDE.md rule 3) is always checked by `_audit_argv`. `child_env` always strips the code-default prefixes plus any the config adds (`:1026`). | X2_4a F→P, X2_4b F→P |
| X3-2 (hand-written gate_result PASS) | New `_reverify_sealed_pass` (`walk_forward_gate.py:1692`), called from `reconcile_open_tries` (`:1765`). Before a PASS counts, it checks the declaration sha, the ARMS_RESULT sha and `validate_arms_result`, the grade index and per-draw sha256s, and an `aggregate()` recompute equal to the sealed numbers (PASS, `n_common >= n_min`, the declared block lengths). If the result claims a passing calibration, `calibration_for` must agree. Any failure ends the try ERROR. A genuine crashed PASS is still accepted (attack_bar B-3 passes). | X3_2 F→P |
| X3-3 (journal cut back) | A head mark `<root>/journal.head.json` (seq and line sha256) is written after each line's fsync (`walk_forward_gate_io.py:653`). `journal_read` checks it (`:594`) and refuses `JOURNAL_HEAD_MISMATCH` when the journal is shorter or differs at the mark. A missing mark refuses. The owner's way out is `journal_head_adopt(paths, reason=, who="owner")` (`:658`): it sets the old mark aside and journals JOURNAL_HEAD_ADOPTED. | X3_3 F→P; new `test_s99f4_X3_3_head_mark_refusals_and_owner_adopt` |
| X3-4 (forged COMMITTED settings) | `read_active` calls `_commit_unproven` (`walk_forward_gate_io.py:1008`). Settings must hash to the INTENT's `target_settings_blob`. A settings change needs `try_ref` to resolve to a TRY_ENDED PASS whose gate_result.json still hashes to it. A retrain needs a standing ENTITLEMENT and unchanged settings. A rollback must restore the undone change's previous settings. Otherwise `ACTIVE_UNPROVEN`, which `restore_active` does not "repair". | X3_4 F→P |

### LOW

| ID | What changed | Test |
|---|---|---|
| X1-5 | `search_horizon.py:346-354`: the row session is matched against the configured session options, in the writer's `",".join(option)` form. Unmatched (NULL, `"unknown"`) counts as the worst case. No new literal. | X1_5 F→P |
| X1-6 | `search_horizon.py:179, 189-201`: run_finalizer's lineage rule. No `parent_generation_id` while another parent field is set gives `PARENT_CHAIN_BROKEN`; a set `parent_artifact_sha256` must equal the parent's artifact sha. | X1_6 F→P |
| X2-5 | `stats.py:491` refuses `real_arm_regenerated` with no pools before any run. `run_calibration` refuses a MISSING required scenario before journaling (`walk_forward_gate.py:1419, 1434`). `test_G19b`'s last part now asserts that refusal and an empty `runs.jsonl`. | X2_5 F→P |
| X2-6 | `_refuse_impossible_pass` (`walk_forward_gate.py:835`) also refuses `primary_k >= draw_space`. It refuses a supermartingale whose best case (computed with the real `supermartingale_paired`) cannot reach 1/node_alpha. | X2_6a, X2_6b F→P |
| X2-7 | **Partly repaired.** `walk_forward_gate.py:1076`: `step2.ok` and `device_readback.ok` are refused when present and not True. An **absent** flag is still accepted, because the attack and blind fake drivers write none. The real driver always writes both (`e2e_walk_forward.py:1601-1603`). Owner question 2. | X2_7 F→P |
| X2-8 | `stats.py:106`: `block_signflip_p` refuses values that are not finite. | X2_8 F→P |
| X2-9 | `stats.py:451`: `beta_block_case` runs at the geometry under calibration (the literal `[500]*10` is gone). | X2_9 F→P |
| X3-5 | `lock_timeout(cfg)` (`walk_forward_gate_apply.py:558`) reads `lock_timeout_s`. It refuses `CONFIG_VALUE` when the key is absent or bad, or when the retired `journal_lock_timeout_s` is present; the built-in 10.0 is gone. The U3 test fixtures switched key. | X3_5 F→P |
| X3-6 | `walk_forward_gate_io.py:936`: a CLEAR closes every open SET of its epoch. | X3_6 F→P |
| X3-7 | `walk_forward_gate_io.py:796`: `set_utc` counts only when it parses as ISO-8601 with a zone; otherwise the file's mtime is used. | X3_7 F→P |
| X3-8 | `walk_forward_gate_apply.py:1484`: `applied_status` returns `rolled_back` when a ROLLBACK_COMMITTED names the decision. | X3_8 F→P |
| T-1 | New `test_ATTACK_B1b_role_guard_alone_with_identical_step2` (`tests/test_walk_forward_gate_attack_bar.py:94`). | Role guard mutant (`if False:`): new test FAILS, old B1b passes; restored, sha256 equal |
| T-2 | `attack_res.py` and `attack_leak.py` add a well-formed declaration with no TRY_DECLARED line. | Journal-check mutant killed by both |
| T-3 | New `test_R2b_range_outside_a_narrower_declared_span` (`attack_res.py`). | Span-check mutant killed |
| T-4 | New `test_s99f4_T4_each_selftest_marker_alone_refused` (`tests/test_walk_forward_gate_attack_failopen.py:292`): 3 markers × 2 places. | Each single-marker mutant killed (2 of 6 cases fail each time) |
| T-5 | New `test_s99f4_T5_apply_off_at_claim_aborts_before_staging` (`attack_apply.py`), from the attacker's probe. | Claim-time apply-check mutant killed |
| T-6 | New `test_s99f4_T6_P4_…` asserts ROLLED_BACK, and that reconcile finishes nothing, before `read_active` is called. | Attack 2's `P4_kill_prefix` mutant killed by its own assertion |
| T-7 | New `test_s99f4_T7_P2_…`: a valid case R entitlement with a failing calibration record, plus a passing control. | `{"required": False}` mutant killed |
| T-8 | New `test_s101x_iso_date_prefilter_pinned` (`tests/test_gate_reservation.py`): a permissive parser stands in for 3.11's. | Fails on Python 3.10.12 with the prefilter removed |
| H-1 | New `tests/fixtures/wf_gate/u2/unit_isolation.py`: `real(name)` plus an autouse fixture putting the real units in `sys.modules` per test (monkeypatch restores them). Used in the import blocks of attack_apply, attack_leak and attack_res, and, by the lead, of `attack2_item7/test_res_leak.py` and `test_io_apply.py`. | All six attack files in one process: 169 passed, 1 xfailed (was 25 errors). All three attack 2 files in one process, both orders: 77 passed, 1 skipped |
| H-2 | `u4_fixtures.state_root_for` (`tests/fixtures/wf_gate/u4/u4_fixtures.py:106-122`): under a `/tmp` basetemp, the state root moves to a fresh folder under `$U3_TEST_TMP`. The `/tmp` refusal in the gate is unchanged. | Helper checked with a `/tmp` path. Not run under `/tmp` |

Mutant runs were made by the lane agents in their own copies. Each file was restored, and its sha256 was checked
equal before and after. The logs are under `.proof/fix2_x2/.scratch/` and `.proof/fix2_x3/.logs/`.

### Test edits outside the attack 2 defect tests (each keeps its assertion of correct behaviour)

1. `tests/attack2_item7/test_io_apply.py:66` (X3 agent): one line in `_rechain`, `GIO._write_head(...)`.
   - The attacker's journal editor now also rewrites the X3-3 head mark.
   - Without it, X3_4's setup is refused by X3-3 first and would stop testing X3-4.
2. `tests/attack2_item7/test_res_leak.py` and `test_io_apply.py`, import block only (lead): bind GR/SH/GIO/GA through
   `unit_isolation.real()`. Without it, the three files in one process gave 14 failed and 16 errors, because the U2
   doubles were installed by `test_gate_core.py`'s harness.
3. `tests/test_walk_forward_gate_core.py::test_s99f_wf_hook_aliases` (lead, 4 lines): the sandbox config stands in
   for the committed one (`default_config_path` monkeypatched).
   - Under X1-3 the REAL-units run refused it `RESERVATION_INVALID`: 1 failed, in
     `.proof/a2_merged/core_REAL.log`.
   - Now 28 passed in both modes.
4. `tests/test_walk_forward_gate_s99f3.py:156-165` (X1 agent):
   - `test_builder_reads_reservation_of_gate_config` pinned the old design. A different `--gate-config` is now
     refused `RESERVATION_INVALID`.
   - A control was added: a copy that differs only in `description` gives rc 0.
5. `tests/test_walk_forward_gate_attack_bar.py:241-246` (X3 agent): the torn-tail control moves the head mark back
   one line, as a real crash would leave it.
6. `tests/test_walk_forward_gate_blind.py` (X3 agent): new `_plant_pass_ref`. Planted committed generations now have
   a PASS behind them, which X3-4 requires; this is the same approach s99f3 took for P-3b.
7. `tests/test_walk_forward_gate_apply.py:1216-1219`: G24a's mutant anchor moved into `_rollback_commit`.
8. `tests/test_walk_forward_gate_stats.py`, `test_G19b`: see X2-5.
9. U2 double `tests/fixtures/wf_gate/u2/doubles/gate_reservation.py`: binding gains `offset_valid True`, and a
   pass-through `require_committed_reservation` is added.
10. The U3 fixtures switched `journal_lock_timeout_s` to `lock_timeout_s`: `attack_apply.py:57`, `apply.py:65`,
    `loop_hook.py:168`.

### Not repaired, or narrower than the hint
- **X2-3:** the loader requires N0, not the brief's full set of 8 required scenarios. A full-set rule breaks attack
  test X2_5 and `test_G19b`, which load shorter lists. Brief §4.1 (`:319`) lists the setting with a default. Owner
  question 1.
- **X2-7:** an absent `ok` flag is still accepted (above). Owner question 2.
- **Not changed (X1 agent's note):** `search_input_horizon` (`walk_forward_gate.py` ~`:905-930`) still takes
  consumer and `horizon_source` from a hook-named config. That config's reservation is now checked (X1-3), but its
  generation dir is not tied to the NPZ sha. This is a cousin of X1-7 and not an attack 2 finding. Owner
  question 5.

## 3. Suites (all cores; 9 lanes run side by side, each a reused lane folder)

- **Base.** The tree before these edits is sha256-identical to attack 2's tree.
  - Gate suites: attack 2 §3 (`/mnt/scratch/tfm_worktrees/s101x/work/suites/`).
  - Non-gate suites: READY §5 ("fixed" column, same tree), or a base run here (marked †).
- **New tree.** `.proof/fix2_proof/run_lane2.sh`, logs in `.proof/fix2_proof/res/fixed__*.log`, rc in
  `res/summary.tsv`.

| Suite | Base | New tree rc | New tree result |
|---|---|---|---|
| test_walk_forward_gate_e2e | 0, 10 passed | 0 | 10 passed (1326 s) |
| e2e_walk_forward_selftest `--sections W` | 0, 108/108 | 0 | 108 of 108 gates pass (2114 s) |
| e2e_walk_forward_selftest `--sections G --g-hooks real` | 0, 83/83 | 0 | 83 of 83 gates pass (1303 s) |
| test_walk_forward_gate_blind | 0, 215 | 0 | 215 passed |
| test_walk_forward_gate_core | 0, 28 | 0 | 28 passed |
| test_walk_forward_gate_core (`WF_GATE_U2_REAL_UNITS=1`) | 0, 28 | 0 | 28 passed |
| test_walk_forward_gate_stats | 0, 9 | 0 | 10 passed (1 new) |
| test_walk_forward_gate_apply | 0, 77 + 1 skip | 0 | 77 passed, 1 skipped |
| test_walk_forward_gate_loop_hook | 0, 17 | 0 | 17 passed |
| test_walk_forward_gate_attack_apply | 0, 40 + 1 xfail | 0 | 47 passed, 1 xfailed (P-9, recorded) |
| test_walk_forward_gate_attack_bar | 0, 12 | 0 | 13 passed |
| test_walk_forward_gate_attack_failopen | 0, 10 | 0 | 16 passed |
| test_walk_forward_gate_attack_leak | 0, 11 | 0 | 11 passed |
| test_walk_forward_gate_attack_res | 0, 23 | 0 | 24 passed |
| test_walk_forward_gate_attack_stats | 0, 58 | 0 | 58 passed |
| all six attack files, one process (H-1) | false failures (attack 2 H-1) | 0 | 169 passed, 1 xfailed |
| test_walk_forward_gate_s99f3 | 0, 5 | 0 | 5 passed |
| test_gate_reservation | 0, 23 | 0 | 25 passed |
| test_search_horizon | 0, 11 | 0 | 11 passed |
| test_step2_provenance | 0, 13 | 0 | 13 passed |
| attack2_item7/test_res_leak | 1, 10 failed | 0 | 21 passed |
| attack2_item7/test_gate_core | 1, 12 failed | 0 | 39 passed, 1 skipped |
| attack2_item7/test_io_apply | 1, 8 failed | 0 | 17 passed |
| attack2_item7, one process | (not run) | 0 | 77 passed, 1 skipped |
| e2e_step3_selftest (names the gate) | 0, 18/18 | 0 | 18/18 gates passed |
| test_selfplay_nn (`all --parallel 3`; selfplay_orchestrator) | 0, 46 gates, 59 mutants | 0 | 46 of 46 gates, 59 of 59 mutants killed |
| test_selfplay_trend_record | 0, 5 | 0 | 5 passed |
| test_discovery_boundary | 0, PASS | 0 | COMPLETION SENTINEL: PASS |
| test_c13_lineage_ll13 | 0, 5 | 0 | 5 passed |
| test_why_report_flags | 0, 32 | 0 | 32 passed |
| test_hash_fields_b7_b9_b10_b11 (`--out`) † | 1: B9, B9_PATHS, B9_SOURCE_KINDS FAIL | 1 | the same three FAIL, the same four PASS |
| test_loop_entry_replay † | 1, 12 failed | 1 | 12 failed, the same tests |

- **test_loop_entry_replay.** The 12 failures are setup refusals.
  - Inside a lane, `make_loop_workspace` refuses a workspace inside its source.
  - Run with `LOOP_TEST_DIR` outside the lane, the workspace copy fails (`shutil.copyfile`, `cmd_create :230`).
  - Both happen identically on base and new (`res/{base,fixed}__test_loop_entry_replay_outside.log`). Nothing here
    touches it.
- **test_hash_fields B9.** The X1 agent found the same three B9 failures with the original `selfplay_orchestrator.py`
  swapped in: the fixture's survivors are refused, "its generation is not known". The base run here (†) confirms
  it. This is not caused by this pass. Its cause is UNVERIFIED beyond that, and it is not opened as a finding here.
- **Process note:** the first launch of the long lanes was stopped by the 10-minute shell limit after 16 suites had
  finished. The unfinished suites were rerun from the start in a tracked job. Every row above is a complete run.

## 4. Files for landing, with sha256

- **Count:** 92 files, plus this report. The full list is below and in `.proof/fix2_proof/landing_sha256.txt`.
  - 26 are new or changed in this pass, marked in the table.
  - The other 66 are unchanged from READY §6 / the attack 2 manifest.
- **Owner-by-hand:**
  - `agents/watcher_agent.py` is in the set from the port (READY §6). Its patch is
    `docs/drafts/item7_v1/port_s97a/watcher_agent_owner_by_hand.patch`. It was not touched in this pass; its sha256
    equals the attack 2 manifest.
  - `agent_manifests/` was not touched.
- **Not for landing:** `logs/c13_lineage_ll13_selftest/` in the tree root. A test run here created it. It is
  git-ignored and was left in place.

| Path | sha256 | |
|---|---|---|
| `agents/walk_forward_gate_apply.py` | `5d1ab29839045093b63246c957b5e9320dda648a9fe8bc5e0c070579257e6433` | changed in s99f4 |
| `agents/walk_forward_gate_io.py` | `e08c61020655d72b463c3a6c6918b209d924dcf3d7c63fb1f035190f6272ff86` | changed in s99f4 |
| `agents/walk_forward_gate.py` | `2235a05b64919f7538b994026b2ec4d0efb935734ecdb85c423592897d914124` | changed in s99f4 |
| `agents/walk_forward_gate_stats.py` | `128c7f0c3bf44cf378eeef97b58a9297e29c219493c4463c3a5cc991ea9babd5` | changed in s99f4 |
| `agents/watcher_agent.py` | `53afd367566b20cd455a0d7d478b9433b9493d49c99b11bb7e81102a98a83501` | |
| `agents/watcher_applied_record.py` | `468ab04b3c0ad9130821570207089022fad0f9cd25a785b15233970e0e09f899` | |
| `agents/watcher_loop.py` | `c82e281e658ebdf07759b601255b3ba296386f26fffac4e4e7ddfc89880b33bc` | |
| `configs/walk_forward_gate.json` | `7a2a6f974aafc4b54eea104221d187d96e41662c1285aa50ccc6c58d57e8d1bc` | |
| `docs/drafts/item7_v1/BRIEF_AMENDMENTS_ITEM7_LANE1_20261204.md` | `970a006c4477c4c5f023944d406a0a9b37ad14a8e95e2128d3d294cf172caecc` | |
| `docs/drafts/item7_v1/BUILD_BRIEF_ITEM7_LANE1_20261201.md` | `3897b100afd2d43aa838858fe7ec237700d392ba3200054a3fde246f84659fb7` | |
| `docs/drafts/item7_v1/port_s97a/FIX1_test_gate_reservation.patch` | `e40d1f8b154779e692ba2309c1988e93191e717e3187a03e93afc38ee9b38cb4` | |
| `docs/drafts/item7_v1/port_s97a/TODO_PATCH_A1_ITEM7_20261204.patch` | `3f69b1f648046e7d38a73df12132fba29862742553b9bfec536f3dfe75a73e01` | |
| `docs/drafts/item7_v1/port_s97a/watcher_agent_owner_by_hand.patch` | `5af1a40a19ea5bc2d8ad2f584581fee413bca9f35e8db4fabdb7e788bea9d301` | |
| `docs/drafts/item7_v1/READY_ITEM7_FIX_20261204.md` | `eeef12467a3827273849a5984ebe430e218c440c212c789acd162a3e0a7a8198` | |
| `docs/drafts/item7_v1/READY_ITEM7_PORT_20261204.md` | `bceed88e7f7b321ec68508739c1666c3f50287bdd6aa50f856c6b4449fff2031` | |
| `docs/drafts/item7_v1/READY_ITEM7_T_20261201.md` | `7cb0a3a1d2217c590dc09dbe8a1efe549cd5c196b039d6ccff47c694e1a13982` | |
| `docs/drafts/item7_v1/READY_ITEM7_U1_DRIVER_20261201.md` | `9d30e1585dd6a22a18d3c2c41bddec941f33c029966f4eea532fc0c98bec1d63` | |
| `docs/drafts/item7_v1/READY_ITEM7_U2_20261201.md` | `20887e21e5aa942173211e254ffdaf51ed3c4bfd912b4e2c574a6a4949d6a9e4` | |
| `docs/drafts/item7_v1/READY_ITEM7_U3_20261201.md` | `aca8199ed092356418cee69100394afbe147a0185e44bdce5139ce340da45ceb` | |
| `docs/drafts/item7_v1/READY_ITEM7_U4_20261201.md` | `199ceb8304c06d035e4b028a3cfb5223bceadeeef87151c1e0a86bf4617f8b15` | |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane1.txt` | `75a4affe1ca3604c2df1d79d49f071cb9d5725360ad357e20e25ba463f2b1c88` | |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane2.txt` | `4009a4b5ae1d60cc666056e61dec03baa7c0bdd656b6dc9ea22f79beedaf3d68` | |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane3.txt` | `5feb87bcbf92a7aa3c279475524d01911be138286ca5602be1d1ceaf57d54829` | |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane4.txt` | `068fbeaa43ebdde3d2f18437a2c36bfdd8cf86f829a2edc15f15057c0df9a3a1` | |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_hz_after_accepted.txt` | `61d972fc119f4fb9c39313cba75c639f8eab9438d3671f344a36354f016a08b5` | |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_hz_closed.txt` | `213d9f4a5b662f756a0df8ec6b9a1909e31f648e431c797b707e34c75468e30a` | |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_blob_no_rehash.txt` | `00e79654c60c06b933505793cd6c6a8d52e91274a83357ac2b3129cf4dc1290e` | |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_blob_overwrite.txt` | `c3f32876c63a23872cb59df1b9c2086e15c78ddc56177906a07285b9b60561e2` | |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_no_chain_check.txt` | `2bddff84cf76c172c62fc706d5b0d217046bf93ffc68ecea1ed3b8ac6348cb5e` | |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_no_root_check.txt` | `ff4713d1c9d405eec230e9d1437eb24888882f1ba4a7b91081340d1e6f3ba520` | |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_pretty_json.txt` | `f0c81ac9178a04985e81e14f2bd4296152f1e90d51321984e725a7f945161f0d` | |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_stop_takes_journal_lock.txt` | `5b4c9c92058038a428bae8f11df72a7a1885d810fac1494d6fab7413eac1b538` | |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_NONE.txt` | `65f18dc05c41273c5207184b940362d1a7db9489aab84fa65fc34bb993810f43` | |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_res_active_unchecked.txt` | `3335cd1968a26ae8786236b6d755e85ec2750b69e727b9db95c6afee47575771` | |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_res_closed_interval.txt` | `97e2b8bbec80deb969a139aa0210b7a5489a39d1c5d5a82e3da76b5290b55eea` | |
| `docs/drafts/item7_v1/t_blind_evidence/SHA256SUMS_prefix.txt` | `cbcd07af7827d6de58c626cd8ac8911bb1194722aa957f1ff793207b301ac364` | |
| `.gitignore` | `d8b54118ea1dd8254e81f8f8ba0c72dc3598e4d4029a5ddeb5d157edf0bbfa5b` | |
| `scripts/diagnostics/e2e_build_run_copy.py` | `e4254070a7845035b4fa8f4fceb140eb2790a7e3adfff815750575d6c604a55b` | changed in s99f4 |
| `scripts/diagnostics/e2e_step2_local.py` | `79f74d8355c4055427412fac394a37b46bb4e7c0017dddf5f37daebcf5e4d2ee` | |
| `scripts/diagnostics/e2e_step3_harness.py` | `d887457d0b0b749883d309f20bf1a8700ac4c95c1ce02cf3e9a99b69e663936e` | |
| `scripts/diagnostics/e2e_step5_shim.py` | `78a96a5142d15f1b715c7e7d43e76a0093361cb82da30b5d22616a4e287a282e` | |
| `scripts/diagnostics/e2e_walk_forward.py` | `62f94892dadfe6f094618a301e9f80d1eeb313b63f82cc46e68afe66294ea237` | |
| `scripts/diagnostics/e2e_walk_forward_selftest.py` | `d61d4766ad74d048fc0523fee33e466848dd92e36d189a73f4dec2e79a2fed89` | |
| `scripts/walk_forward_gate.py` | `33fd11853510ea7ef3de9a0718df462476de3dcf0ed12f6be12acd1b354dd9ad` | |
| `selfplay_orchestrator.py` | `f8e8057d19bf2520fe782d4dceb699c40c1e5c381e5d628953c833594ec8003d` | changed in s99f4 |
| `tests/attack2_item7/test_gate_core.py` | `bdd9e35728aff1b4add1357eddc62e50cfb27013c5ee431f4d08c0b9e1f369ea` | NEW in s99f4 |
| `tests/attack2_item7/test_io_apply.py` | `70ad5198576d1c4e81d5b761c3b251ed8d54f47f706dfd59faf0d637f95df446` | NEW in s99f4 |
| `tests/attack2_item7/test_res_leak.py` | `a3bb738bfaf7a55ae6635be705bae4404ce7062b110dae4d6a189cebc509dab9` | NEW in s99f4 |
| `tests/fixtures/wf_gate/attack/attack_wf.py` | `05345ce9c3a2c9a917f5864edff3ce7355f000bfe3078d45bb928e108e435a4b` | |
| `tests/fixtures/wf_gate/blind/fake_grader.py` | `2f44c0d950ba2bb600faeb0cf136266e0f1821f32920ad981bed011320a0b2d0` | |
| `tests/fixtures/wf_gate/blind/fake_wf.py` | `3b571c6a25e769e74c1a384e4b2c5960543f9781f7e14425397fe9761792e25b` | |
| `tests/fixtures/wf_gate/blind/selfcheck/ref_io.py` | `0dc31c1f240e33742ed869f04430f1f182337151d4077beefdfc8b2967e363f7` | |
| `tests/fixtures/wf_gate/blind/selfcheck/ref_reservation.py` | `15de498b42f8f6e5ed0d95e2406a245e024ae4076d23b910f28811e56cdda6eb` | |
| `tests/fixtures/wf_gate/blind/selfcheck/selfcheck_plugin.py` | `b12659b16859e037c1c43c319e28f953ee01c3e43a838b426577756c2f082545` | |
| `tests/fixtures/wf_gate/blind/wfgb_common.py` | `eb24cf1282bf3cc23c9c55352301c0f18fd879f07e0db0b3c177c62bf04a9999` | |
| `tests/fixtures/wf_gate/u1/gate_hooks_stub.py.txt` | `43c0ae6e266dbf1ea0db6e4c5a16329d1532fae16c1dd2219414ef24579be2be` | |
| `tests/fixtures/wf_gate/u2/cli_with_doubles.py` | `1fbd82a34bd0aece079dc7575c683832fe62f65dd5d365da537c6c501a698dbf` | |
| `tests/fixtures/wf_gate/u2/doubles/gate_reservation.py` | `2962ce77b5e5267b920aec3bd1fdb646fa1b086b2b0c0fcb76075095a43cd38c` | changed in s99f4 |
| `tests/fixtures/wf_gate/u2/doubles/search_horizon.py` | `56df61e39c9adc136a2cffc098efa60649ed5035aa5438243352b28863607db1` | |
| `tests/fixtures/wf_gate/u2/doubles/step2_provenance.py` | `58c247cacd78ef77a6957878dc4b290cdc2c25221a6142c98d94823f4e0777df` | |
| `tests/fixtures/wf_gate/u2/doubles/walk_forward_gate_apply.py` | `149e5e387e789d5cb5eb0f62707ffc4155c13d98f62f1954d31395c62db1a8a2` | |
| `tests/fixtures/wf_gate/u2/doubles/walk_forward_gate_io.py` | `2cc2427b5236811d8b5cdee79b149404d80c8bc088352857d3dd7250b96d08ce` | |
| `tests/fixtures/wf_gate/u2/fake_wf.py` | `56fd2adb7953e8f93404822b6b094add894a383da7c73247ac3b8a12df903d0e` | |
| `tests/fixtures/wf_gate/u2/harness.py` | `b38d51615aa9d3fdd62201ab1cce1545af14d9ad461487a1b87cc38df5da8ff2` | |
| `tests/fixtures/wf_gate/u2/run_mutants.py` | `05424cd2d1103a8ccdead2ddff9e91349d2e4f4a8cab2e9a98ad888465bd5187` | |
| `tests/fixtures/wf_gate/u2/unit_isolation.py` | `c54108b464985569597d6f5df9a617228eff0843044e727e4e72fc80d836bd74` | NEW in s99f4 |
| `tests/fixtures/wf_gate/u3/u3_doubles.py` | `cd6b073dc73841285c706b9c2794499b539fc1b0cee106f44a3d9860d6459281` | |
| `tests/fixtures/wf_gate/u4/u4_fixtures.py` | `d32fc3625156c6d556d8bdb39c6201c7110b5be270724067845131968c0298f2` | changed in s99f4 |
| `tests/test_discovery_boundary.py` | `89d6a3325cb5010076970ddb961bffebd0145c46245990c431fee0d2539c43f9` | |
| `tests/test_gate_reservation.py` | `ef9dde8057a0325eedee556de39ee048b4a2fa5c53a1be1825da6a6d905d9ca1` | changed in s99f4 |
| `tests/test_search_horizon.py` | `23911f5748de613779537e5724c5d82519cf83d117c1b894dd46901bc647b68a` | |
| `tests/test_selfplay_nn.py` | `3e0a1d89545dbeb27c1c91d901a8a70d8e5c4bb38ff43caf1a541e9e5237436a` | |
| `tests/test_step2_provenance.py` | `9666d33beccf442fd00e6ae4fe66cfb28c5e5a6f72d6dec6e3e677fd5515a008` | |
| `tests/test_walk_forward_gate_apply.py` | `a98f53cad7d9c3e36a18650509a71e6477b31a7e1adb071909bc126e902d3b4a` | changed in s99f4 |
| `tests/test_walk_forward_gate_attack_apply.py` | `7c4866bb82ba5c985ce023428641bfae24ea28cc719b87df2ba5941f03d744dc` | changed in s99f4 |
| `tests/test_walk_forward_gate_attack_bar.py` | `c436c840ced62ff02af06c450fb4717fe34d1109887e87bb296dc8ad09ac1630` | changed in s99f4 |
| `tests/test_walk_forward_gate_attack_failopen.py` | `e36858a824ad0fe1163e4105b46b5b709b2fbc0fd6e1b458dded446b7bfb7805` | changed in s99f4 |
| `tests/test_walk_forward_gate_attack_leak.py` | `affcd94a7f1ce11f17f6f4073a60ff94a8cd66e212919658643d40cde89d4b2a` | changed in s99f4 |
| `tests/test_walk_forward_gate_attack_res.py` | `3c5e9ee1f61ce90a4ac0902db45e2fd1c4071691a0ee8e07ba4a9f5b9574909b` | changed in s99f4 |
| `tests/test_walk_forward_gate_attack_stats.py` | `66f9b36d16704dd0603d131816731df7a41037d5c31dce213a55a1b45bd6adde` | |
| `tests/test_walk_forward_gate_blind.py` | `e0f923294fb6d89f42c23055c04558e8c24ab365dd48206f8b2b41dc6a2da7a0` | changed in s99f4 |
| `tests/test_walk_forward_gate_core.py` | `f23c7a14775ebb127c32e46f6d2169a4db90735e838f4b41a03675ff20bf362a` | changed in s99f4 |
| `tests/test_walk_forward_gate_e2e.py` | `2070488290a2a7c3cfa865e947db082e4d5b201f856f8e1bcae0ddc7f4ff6833` | |
| `tests/test_walk_forward_gate_loop_hook.py` | `fcbbafee9656f7df043d97c677b1b751b870d112c02a7718389ce024b973c32b` | changed in s99f4 |
| `tests/test_walk_forward_gate_s99f3.py` | `a554168de46bb0f93d4295848cbf8687e23062947317b02496e5815f5cbf4559` | changed in s99f4 |
| `tests/test_walk_forward_gate_stats.py` | `db68ae1dc035a293c33d69efc36b4ae356fc522858acc5d0549bc44ea1453aac` | changed in s99f4 |
| `tests/test_why_report_flags.py` | `8e9513e9ef9dbe62db22511be617bd93bda62832874af2142d18c1210529195e` | |
| `utils/gate_reservation.py` | `125d7b23b755fa7188f7adaa2f6e72e8440d16321535048e15320f932e812b4d` | changed in s99f4 |
| `utils/search_horizon.py` | `89ca1243dd2493bea355e446cc844872697d04c7a9af303510e7c54950da46ef` | changed in s99f4 |
| `utils/step1_screen.py` | `9116a1edf494607c5019e0a8ccc9d7e4c1d0454fa8c853f449dd853300ad911d` | |
| `utils/step2_provenance.py` | `0be333441edbc695e328932d35c0fffa0ce4f6a7baa710474812d076df268e91` | |
| `window_optimizer.py` | `83d1a325c61be4a5f71edbe02d94648b540bee74a248956b507171fb34946e2d` | |

## 5. Owner questions (new only; the 12 in READY §8 stand)

1. **Calibration scenario list.** The loader now refuses a calibration list without the plain null scenario N0. Should
   it refuse any list shorter than the brief's full 8? If yes, two tests that use short lists must change to the full
   list.
2. **The `ok` flags from a wf run.** A run that reports `ok: false` is now refused. A run that reports no `ok` at all
   is still accepted, because the test fake drivers do not write it; the real driver always writes it. Should a
   missing flag be refused too? The fake drivers would then be changed to write it.
3. **Journal head mark.** The gate now keeps a small "head" file beside its journal, so a journal cut back by hand
   is caught. If that file is missing (for example, a state folder made before this change), the gate refuses to
   run until you adopt the journal as it stands, after checking it. Is refusing right, rather than starting a new
   mark silently? And should adopting get a command-line switch in `scripts/walk_forward_gate.py`?
4. **A PASS found after a crash with no calibration.** If the gate restarts and finds a PASS saved before a crash,
   but no calibration exists, the try is kept as PASS, the same as without a crash. Applying it is still refused
   without calibration. Keep PASS, or make it ERROR?
5. **Gate run under a non-committed config, and the horizon check.**
   - The gate's own `--config` is trusted. If it differs from the committed reservation, the gate declares the try,
     then its wf child refuses, and the try is spent as ERROR. Should the gate refuse before declaring?
   - Should the horizon check also refuse a hook config with a different `horizon_source`, and check the NPZ against
     its generation's sha256?
6. **Tries recorded before the per-try token.** A try whose TRY_DECLARED line has no token hash (written before this
   change) is still admitted by a direct `check_range` call. The builder and the wf hook refuse it, and the gate now
   always records a token. Refuse it everywhere? One attack 2 control would change by one line.
7. **Older declarations and calibration.** A try's declaration now also carries the settings its calibration is
   built from. A try declared before this change, with no such record, counts as "no calibration" when it is
   applied. Is that acceptable?

## 6. Proposed TODO row text (for the agent editing `docs/TODO_CONSOLIDATED.md`; not edited here)

> Item 7 Lane 1, second fix pass (s99f4, 2026-12-05) after attack 2 (s101x).
> - Repaired: both HIGH (X1-1 gate try on a foreign dataset; X3-1 crash inside rollback) and all 12 MEDIUM. Of 21
>   LOW, 20 are repaired and X2-7 partly (an absent `ok` flag is still accepted), including the 8 weak tests and 2
>   test-hygiene items.
> - Tests: the 30 attack 2 defect tests failed before; now 29 pass and 1 skips by design.
> - Suites: every gate suite is green, including e2e (10), self-test W (108/108) and G (83/83). Two non-gate suites
>   fail the same on base: hash_fields B9 and loop_entry_replay setup.
> - Landing set: 92 files plus the report, sha256 in `docs/drafts/item7_v1/READY_ITEM7_FIX2_20261205.md` §4.
> - 7 new owner questions (§5).
> - Next: owner review, then a Beta round.

## 7. Files written and side effects

- **Inside this folder:**
  - the source and test edits of §2–§4 and this report;
  - `.proof/fix2_x1`, `.proof/fix2_x2`, `.proof/fix2_x3` (the three new copies, one per repair agent);
  - `.proof/merge2`, `.proof/a2_before`, `.proof/a2_merged`, `.proof/a2_merged2`;
  - `.proof/fix2_proof` (runner, logs, landing list);
  - `.proof/fixed`, synced to the new tree;
  - `logs/c13_lineage_ll13_selftest/` (git-ignored).
- **Reused lane folders:** `.proof/lanes/{apply,gate,res,driver,blind}` and
  `.proof/lanes2/{blind,driver,res,unfixed_ro}` were overwritten with the new tree (or the base tree, for
  `unfixed_ro`) by `rsync` without delete. Their test output was written there.
- **New full copies:** three, within the limit of four.
- **Outside this folder:**
  - The harness writes background-job output under `/tmp/claude-1000/`.
  - I briefly wrote a scratch list to `/tmp/x` by mistake and removed it in the same step. Nothing else was
    removed.
  - Test runs may have sent Telegram reminders (allowed by the owner).
