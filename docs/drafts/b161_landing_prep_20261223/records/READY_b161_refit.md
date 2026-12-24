READY TO RELAY: no, because the refitted `tests/test_discovery_boundary.py` has not been run (VM101 only); its result goes into the request's one `[LEAD: ...]` mark.

# READY s633a: B161 (sealed write-back, round 2) refitted onto B166

Base: aafa0c09e7b9eacc56762ff55225ef9f1540bbb7 (`git rev-parse --short HEAD` first: `aafa0c0`, equal)
Builder: Claude build agent, Kamrui, CPU only, 2026-12-23. It wrote none of B161 or B166. Nothing is committed. Nothing here measures hit rate.
Proof and scratch folder: `~/s633a_scratch/` (can be deleted after landing).
STOPPED-MEMORY: none.

## Prior record

**Searches run** (worktree at BASE). Scope: `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (covers `TB_RULING_REQUEST_*`), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`, `docs/drafts`. Command: `/bin/grep -rl -- "<term>" <scope>`, this job's folder left out.

| Term | Files |
|---|---|
| `B161` | 4 (the to-do list, three B160 READYs) |
| `downstream_score`, `get_best_step1_params`, `write_downstream_score` | 12, 10, 4 |
| `step1_generation`, `sealed_write_back`, `sealed-write-back`, `step1_sealed_grade`, `write_sealed_grade`, `study_name_mismatch`, `B203`, `B204`, `_strip_b161` | 0 each |
| `_D4_THIS_COMMIT` | 5 (the to-do list, four files of `docs/drafts/d4_landing_prep_20261222/`) |
| `_register_nonscreen_hunks` | 3 (matches not read) |

**What decides the subject:** row B161 (`docs/TODO_CONSOLIDATED.md:429`); row B166 (`:434`); the owner's ruling, ruling file line 5004, and the advisor's of 2026-12-23 10:04 AM, both from the brief (B166 first, B161 refitted after it); `READY_D4.md:186` ("The lead replaces it with d4's sha in the next commit"); the attack `ATTACK_s589a.md` (no BREAK, no GAP); s620a's check `VERDICT_s620a.md` (round 2 holds; B166 "will need its own registration").

| Item | Label |
|---|---|
| B161 refitted after B166 | ALREADY RECORDED (ruling file line 5004) |
| B166's marker replaced by its landed sha | ALREADY RECORDED (`READY_D4.md:186`) |
| With B161 on top, the marker makes G-NONSCREEN red | NEW |
| Reds that are the same with and without the package | ALREADY RECORDED in part (`PROOF_NOTE2.md`); on `aafa0c0` NEW |
| Changes a ruling | none |

**Not searched:** the ruling file itself, VM101, SER8, the private repository, the inboxes.

## Result

`package_b161_r3refit.diff` applies to `aafa0c0` with exit 0. Base plus package is git tree `e2d07d5921a57a596a4dd09ff298cf606cb2e880`.

| File | +/- | Against round 2 |
|---|---|---|
| `chapter_13_diagnostics.py` | 20/2 | same hunks, same place, same sha256 |
| `chapter_13_orchestrator.py` | 101/1 | the same |
| `database_system.py` | 117/2 | the same |
| `prediction_generator.py` | 111/3 | the same |
| `window_optimizer_bayesian.py` | 1/0 | same hunk, moved from `:1539` to `:1573` |
| `tests/test_b161_sealed_write_back.py` | 1094/0 | same sha256 |
| `tests/test_discovery_boundary.py` | 47/3 | round 2's 44/2, plus 3/1 below |

With the `@@` and `index` lines taken out, the two packages are the same text for the first six files (`diff`: empty). So the diff of each production file against `aafa0c0`, which is that file's part of the package, is round 2's hunks moved. **No production hunk was re-worded.**

## The one line that is not round 2's

In `tests/test_discovery_boundary.py`, B166's entry for `window_optimizer_bayesian.py` (`:1996-1998`):

| Old (B166) | New |
|---|---|
| `(_D4_THIS_COMMIT, (` | `("aafa0c09e7b9eacc56762ff55225ef9f1540bbb7", (` and a two-line comment above it |

**Why it was needed.** The marker reads B166's lines from the working tree at fixed line numbers. B161's line shifts everything below it by one, so 8 of the 12 places are read one line early. With round 2's registration moved over and nothing else changed, the comparison for this file is different, and G-NONSCREEN would be red. Naming the landed commit fixes it; the offsets stay.

**For the lead:** the other two marker entries (`:1926`, `:2094`) are left alone. If you replace all three in a commit before B161 lands, this package will no longer apply at that line; drop its three-line hunk there and nothing else changes.

## Checked by reading and by script, not by running the file

`textcheck.py` (scratch) takes the test file's own functions and tables and makes the gate's text comparison. It does not run or import the test file.

| Tree | `window_optimizer.py` | `window_optimizer_bayesian.py` | `window_optimizer_integration_final.py` |
|---|---|---|---|
| `aafa0c0` alone | equal | equal | equal |
| package, marker left in | equal | **different** | equal |
| package as delivered | equal | equal | equal |

As delivered, the comparison accepts 0 of 264 one-character changes in B161's line, 0 of 6008 extra lines, and not the file without B161's line. The text that L1, L2 and L3 replace occurs once each in the new file.

**`tests/test_discovery_boundary.py` was not run here,** by the brief's rule. The refitted source is in the package and in `clone_files.tar`. Its 28 gates, 86 mutants and sentinel need the VM101 run: `python3 -B -u tests/test_discovery_boundary.py`.

## Refit reruns

How the list was made: the paths of `git diff --name-only 515dde4 aafa0c0` outside `docs/drafts/`, by file name without ending, `grep -rlE` over `tests/` and `scripts/`; then only files on the B161 proof list (`~/b161_proof_in/PROOF_LIST_B161.md`; it is not in `~/s600a_inputs/`). 35 files: 31 below; 4 VM101 only and not run: `tests/test_discovery_boundary.py`, `tests/test_gate12_cleantree_admission.py`, `tests/test_loop_entry_replay.py`, `tests/test_loop_wiring.py`.

Each run: a fresh tree of `aafa0c0`, 4 GB limit, no swap, one file at a time, 8 GB available before the start.

| File | exit, package | counts, package | exit, `aafa0c0` alone | counts, `aafa0c0` alone |
|---|---|---|---|---|
| `scripts/todo_landing_check.py` | 1 | 2 finding(s) | 1 | 1 finding(s) |
| `tests/test_registry_repair.py` | 0 | 5 passed | 0 | 5 passed |
| `tests/test_b160_step1_run_identity.py` | 0 | 20 passed | 0 | 20 passed |
| `tests/test_pwc_backup_stage3.py` | 1 | 9/14 PASS | 1 | 9/14 PASS |
| `tests/attack2_item7/test_res_leak.py` | 0 | 20 passed, 1 deselected | 0 | 20 passed, 1 deselected |
| `tests/test_b106_finalizer_alias_guard.py` | 0 | 20 passed | 0 | 20 passed |
| `tests/test_b107_trial_end_flush.py` | 0 | 26 passed | 0 | 26 passed |
| `tests/test_b120_default_obj_scratch.py` | 0 | 5 passed | 0 | 5 passed |
| `tests/test_b161_sealed_write_back.py` | 0 | 52 passed | ABSENT | not on `aafa0c0` |
| `tests/test_b39_s149_no_alias_write.py` | 0 | 4 passed | 0 | 4 passed |
| `tests/test_hash_policy_b1_b6.py` | 1 | 1 failed, 11 passed | 1 | 1 failed, 11 passed |
| `tests/test_miner_skip_switch.py` | 0 | 32 PASS lines, 0 FAIL lines | 0 | 32 PASS lines, 0 FAIL lines |
| `tests/test_registry_ll_register.py` | 1 | 1 failed, 8 passed | 1 | 1 failed, 8 passed |
| `tests/test_s172_d6_2_checkpoint_reconciliation.py` | 1 | 29/31 D6.2 gate checks green | 1 | 29/31 D6.2 gate checks green |
| `tests/test_s172_phase4_coordinator.py` | 1 | 62/63 checks green | 0 | 63/63 checks green |
| `tests/test_s172_phase6_p05_dataset_authority.py` | 1 | 25/37 checks green | 1 | 25/37 checks green |
| `tests/test_s172_run4_routing_patch.py` | 1 | 25/26 PASS | 1 | 25/26 PASS |
| `tests/test_seed_domain_cursor_amendment.py` | 1 | 36/41 checks green | 1 | 36/41 checks green |
| `tests/test_step0_switches_item6c.py` | 0 | 16 PASS lines, 0 FAIL lines | 0 | 16 PASS lines, 0 FAIL lines |
| `tests/test_step1_bayes_storage_path.py` | 0 | 3 PASS lines, 0 FAIL lines | 0 | 3 PASS lines, 0 FAIL lines |
| `tests/test_step1_screen.py` | 0 | 16 PASS lines, 0 FAIL lines | 0 | 16 PASS lines, 0 FAIL lines |
| `tests/test_step1_search_record_stage1.py` | 1 | GATES 5/46  MUTANTS 44/45 | 1 | GATES 5/46  MUTANTS 44/45 |
| `tests/test_step6_open_items_h2_s5_a6.py` | 0 | 7 passed | 0 | 7 passed |
| `tests/test_walk_forward_gate_attack_leak.py` | 0 | 11 passed | 0 | 11 passed |
| `tests/test_watcher_applied_record.py` | 0 | 44 passed | 0 | 44 passed |
| `tests/test_watcher_loop_lane_a.py` | 0 | 30 passed | 0 | 30 passed |
| `tests/test_window_anchor_brief2.py` | 0 | 18 PASS lines, 0 FAIL lines | 0 | 18 PASS lines, 0 FAIL lines |
| `tests/test_step0_trse_repair.py` | 0 | 44 PASS lines, 0 FAIL lines | 0 | 44 PASS lines, 0 FAIL lines |
| `tests/test_s172_miner_seed_start.py` | 1 | GATES 6/10  MUTANTS 10/10 | 1 | GATES 6/10  MUTANTS 10/10 |
| `tests/test_step1_search_record_stage1.py` (-syn) | 0 | GATES 46/46  MUTANTS 45/45 | 0 | GATES 46/46  MUTANTS 45/45 |
| `tests/test_s172_phase6_p05_dataset_authority.py` (-syn) | 1 | 34/37 checks green | 1 | 34/37 checks green |
| `tests/test_s172_miner_seed_start.py` (-syn) | 1 | GATES 9/10  MUTANTS 10/10 | 1 | GATES 9/10  MUTANTS 10/10 |
| `tests/test_seed_domain_cursor_amendment.py` (-syn) | 1 | 36/41 checks green | 1 | 36/41 checks green |
| `tests/test_s172_d6_2_checkpoint_reconciliation.py` (-syn) | 1 | 29/31 D6.2 gate checks green | 1 | 29/31 D6.2 gate checks green |
| `tests/test_s172_run4_routing_patch.py` (-syn) | 1 | 25/26 PASS | 1 | 25/26 PASS |
| `tests/test_step1_random_screen.py` | 0 | 24 PASS lines, 0 FAIL lines | 0 | 24 PASS lines, 0 FAIL lines |
| `tests/test_step1_b123_published_trial_config.py` | 0 | 530 passed | 0 | 530 passed |

**Red names.** Every red name is the same in both trees, except two that come from the package not being committed:

| File | Red in both trees |
|---|---|
| `scripts/todo_landing_check.py` | C2 at line 434. **Package only:** C1 (the to-do list is not changed) |
| `test_s172_phase4_coordinator.py` | none. **Package only:** Gate 22 (uncommitted `.py` files) |
| `test_pwc_backup_stage3.py` | gates G-MANIFEST, G-MINER-DEFS, G-MINER-SUBTREE, G-WATCHER-FLEET, G-WO-FUNCS; 16 mutants not killed; the full names are equal in both logs |
| `test_hash_policy_b1_b6.py` | `test_ENC_text_mode_parity` (known on main) |
| `test_registry_ll_register.py` | `test_ll_argv_behaviour` (known on main) |
| `test_s172_d6_2_checkpoint_reconciliation.py` | G-MISSING-STUDY, G-RESUME-INTEGRATED |
| `test_s172_run4_routing_patch.py` | G-ALLOWLIST-EXACT |
| `test_seed_domain_cursor_amendment.py` | G-DOMAIN-PREFLIGHT, two G-CURSOR-COMPLETE, R1-C, R1-C.2 |
| `test_s172_miner_seed_start.py` | made-up dataset: G-R5-ROUTES, the same single red as in the lead's run on `eb11b1b`; without a dataset also G-HOP, G-R2-ENDS, G-E2E |
| `test_s172_phase6_p05_dataset_authority.py` | made-up dataset: gates 31, 34, 37; gate 31 wants the real file's hash, and 34 and 37 were also red in the lead's run with the real dataset. Without a dataset: 12 gates |
| `test_step1_search_record_stage1.py` | made-up dataset: none, 46 of 46 gates and 45 of 45 mutants. Without a dataset: 41 of 46 gates |

## Limits of these reruns

- **The package is uncommitted in the trees,** because I may not commit. Gate 22 of `tests/test_s172_phase4_coordinator.py` refuses any uncommitted `.py` file, so it is red with the package and names B161's six files. The other 62 checks pass. With round 1 committed in the lead's clone the file ended zero. It needs one rerun in a clone with the package committed. `scripts/todo_landing_check.py` has its extra finding (C1) because the to-do edit is the lead's.
- **No real dataset.** I may not open it. `test_step1_search_record_stage1.py`, `test_s172_miner_seed_start.py` and `test_s172_phase6_p05_dataset_authority.py` read the tree's dataset, so I ran each twice per tree: without one, and with a made-up one (`-syn`; 12,000 random rows, no real draw). Three other red files had the same extra run; it changed nothing. One test of `test_res_leak.py`, `test_X1_CONTROL_committed_reservation_values_match_the_live_dataset_keys`, opens the main checkout's real file and was left out. These four need the lead's run with the dataset.
- **Git in the trees.** Many of these files call `git show`. Each tree got its own new, empty `.git` (`git init`) that reads the repository's objects. No clone, no remote, no `git config` command, no commit.
- **A fault in my runner, fixed.** It stopped while writing down the first result of `test_step1_random_screen.py` (a number format), so that file was run again in full. That first run had also passed. The peak memory it wrote for that file is capped at 2047 MB in `results.txt`; the log has the true figure.

## For the lead

1. **Three B166 test files name a path B161 changes and are on no B161 list,** because the list was made before B166 landed: `tests/attack_s411a/test_s411a_runs.py`, `tests/test_step1_b123_d4_s409a_lock.py`, `tests/test_step1_b123_d4_s434a_m10.py`. `tests/test_d4_attack_s552b.py` drives a helper, `tests/s552b_driver.py`, that names one too. The landing rule asks for them in NEW. I did not run them: the brief limits the reruns to the list.
2. `docs/TODO_CONSOLIDATED.md:434` (row B166) says "this commit", and `scripts/todo_landing_check.py` is red on `aafa0c0` alone for it.
3. The request puts the review clone at `~/tfm_worktrees/b161-beta-r1-20261223`, as before. If that folder already exists at `eb11b1b`, make it again at `aafa0c0`.
4. The request's `NOT yet known` BASE results of 10:10 AM are finished in `~/proofs/b161-20261223/base2_results.txt`. I compared the logs on `eb11b1b`: the red names are the same with and without round 1, apart from finding C1 of the to-do check.

## The request

`EDITS.diff` holds every change against s624a's version: base, clone, package name, hashes, moved lines (to-do rows, `:1573`, `window_optimizer_integration_final.py:3536`), the landing-order text now that B166 has landed, three new records, and the section "Refit after B166". That section is one block of points, not one paragraph. One mark is open: the VM101 result.

## Stopped on

Nothing.
