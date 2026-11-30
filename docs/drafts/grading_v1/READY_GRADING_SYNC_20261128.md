# READY · Grading link SYNC (code + tests in one tree) · 2026-11-28

Team Alpha task agent s11c (SYNC). Worktree `/mnt/scratch/tfm_worktrees/sub/20261128-174726-s11c_gradesync`
(= `/home/michael/tfm_worktrees/sub/20261128-174726-s11c_gradesync`), main `fcd2aeb`.
**Nothing committed, nothing pushed, nothing launched.** No GPU (`CUDA_VISIBLE_DEVICES=""` on every
python run), no rigs, no ssh, no WATCHER, no relay. Main tree read only. Synthetic draws only; no real
draw value was read or printed. No `.py` is left under `data/` (the suite output dirs were moved out of
the worktree to `/mnt/scratch/tfm_worktrees/sub/s11c_out/data_moved/`; `data/` no longer exists here).

## Prior record

### Searches run

1. This worktree (= main `fcd2aeb`):
   `/bin/grep -rlnE 'grading_link|GRADING_SYNC|pool_contract|sealed_pools|pool_grades|pool-source|survivor-source|seal-pool-ledger' docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`
   → **no hits** (exit 1).
2. Main tree, same names: `/bin/grep -rlnE 'pool_contract|sealed_pools|pool_grades|pool-source|seal-pool-ledger|GRADING_SYNC' docs/exchange/ docs/TODO_CONSOLIDATED.md docs/LEADS.md docs/BACKLOG.md`
   → no hits. `ls docs/exchange/to_beta | grep -i grad` → three `X-E2E-GRADE*` requests about the
   landed `e2e_grader.py`, already listed in the plan's prior record (not this link).
3. Read in full: the plan
   (`/home/michael/tfm_worktrees/sub/20261128-163255-s10b_grading/docs/drafts/grading_v1/PLAN_GRADING_LINK_W2_20261128.md`,
   its prior record covers the catalog, `TB_RULING_*`, `PROPOSAL_*`, `CHAPTER_*`, audits, TODO,
   BACKLOG, LEADS, `docs/exchange/`), both READY reports (code s11a, tests s11b), owner records
   `logs/e2e_session/OWNER_RULING_grading_link_20261128.txt` and
   `OWNER_RULING_architecture_reference_20261128.txt` (main tree), Beta
   `docs/exchange/from_beta/X-LOOP-OVERVIEW_R1_BETA_REVIEW.md` Q3 (`:58-64`, main tree).

### What already decides the subject

The plan's table (WP-2/WP-3, Stage A report, Ch13 audit B1/B2, Ch7 audit B1, S2.7, grader, H6),
the owner ruling of 2026-11-28 16:55-16:58 (W2 built inside this link; the earliest sealed pool is
graded, later ones `SUPERSEDED`), and Beta Q3 `:62` (one schema, one target draw and session, input
version and cutoff, distinct-`k` membership, abstain/pending/missing/stale apart from misses; a
normal-path grade needs W2).

### Labels

| Item | Label |
|---|---|
| The build (schema, grade states, earliest rule, W2, `--pool-source`) | ALREADY RECORDED (plan §3; owner ruling 2026-11-28 (1),(2)); this note only syncs and proves it |
| The code agent's six deviations (`mode=` keyword, diagnostics CLI switch, "earliest" = first ledger line, NOT_FROZEN rule, test file names, grading-version faults → STALE) | ALREADY RECORDED (`READY_GRADING_CODE_20261128.md` "Deviations") |
| The test agent's seven deviations (boundary mutants, SUPERSEDED/MISSING via Chapter 13, etc.) | ALREADY RECORDED (`READY_GRADING_TESTS_20261128.md` "Deviations") |
| `ERROR_MISSING` only for the latest draw of the grading version | ALREADY RECORDED (both READY reports, open points); restated below, not a new finding |
| Two extra existing suites run here (`test_selfplay_nn.py` Step 6 gates, `test_step1_screen.py` G-POOL-IDENTITY) | NEW (the code agent left them unrun) |

### Not searched

The host outside the named trees, ser8 archives, the private repository, project files not in the
repository, rigs.

## Deviations from the brief, said first

None in the work. Two small points of method:

1. The suites that demand `--out` under `<tree>/data/` (`test_ll6_inference_bundle.py`,
   `test_ll_feature_settings.py`, `test_ll7_signed_attribution.py`, `test_ll8_attribution_cycle.py`)
   were run there, then the whole output was moved out of the worktree after the run (they copy
   `.py` files under `data/`). All other outputs and `TMPDIR` were outside the worktree
   (`/mnt/scratch/tfm_worktrees/sub/s11c_out/`).
2. `test_selfplay_nn.py` was run with `all --only G-STEP6-SAME,G-TST-DEFAULT` (the two gates that run
   `prediction_generator.py`, `tests/test_selfplay_nn.py:1411,1512`), not the full suite;
   `test_step1_screen.py` with `--only G-POOL-IDENTITY` (the gate that imports
   `PredictionGenerator`, `tests/test_step1_screen.py:448-450`). The full list is the lead's
   fresh-copy proof.

## What was done

1. **Copied byte for byte** every changed or new file outside `data/` from the code worktree
   (`git -C …/20261128-165838-s11a_gradecode status --porcelain`) and the test worktree
   (`…/20261128-165839-s11b_gradetest`). Source and copy sha256 were equal for every file, and equal
   to the sha256 both READY reports state.
2. **Ran `tests/test_grading_link.py` against the code in this tree** (no `GRADING_CODE_ROOT`):
   **34 passed, 0 failed.** No mismatch between the two trees in names, signatures or schema was
   found, so **no file was edited, in the code or in the tests.** No real code fault showed.
3. **Every mutant rerun:** `tests/test_grading_link.py --mutants` → **35 of 35 KILLED**, exit 0
   (KILLED = gate passes unmutated, fails mutated on its own tag, mutated path ran;
   `tests/test_grading_link.py:1458-1500`). The code agent's own file
   `tests/test_grading_code_gates.py`: **13 of 13 gates pass, 13 of 13 mutants KILLED**,
   "RESULT: ALL PASS, ALL MUTANTS KILLED".
4. **Existing suites touching the changed files**, run one after another: all pass (table below).

## Gates (this tree)

All 34 PASS: G01 PENDING · G02 ABSTAINED · G03 hit rule · G04 ERROR_VALUE · G05 ERROR_MALFORMED ·
G06/G07 ERROR_STALE · G08 ERROR_NOT_FROZEN · G09 index shift · G10 draw 000 · G11 chance control ·
G12 parity with `e2e_grader` · G13 earliest rule · G14 release + idempotence · G15 missing ledger ·
G16 `consecutive_misses` · G17 Chapter 13 legacy unchanged vs `fcd2aeb` · G18 orchestrator switch ·
G19 Step 6 default unchanged vs `fcd2aeb` · G20 sealed record · G21 refuse target in history ·
G22 append-only · G23 signal-gate abstain · G24 parity with H6 · G25 W2 scored source · G26 W2 skip
rule · G27 `--seal-k` list · G28 producer not found · G29 SUPERSEDED same arm only · G30 grader reads
sealed records · G31 pending then final · G32 malformed line · G33 validation fields · G34 target
row without value. Log: `LOG_GRADING_SYNC_GATES_20261128.txt`.

## Mutant table (this tree)

| Mutant | Kind | Gate | Weaker behaviour | Verdict |
|---|---|---|---|---|
| M01 | WRAP | G01 | PENDING graded as GRADED_MISS | KILLED |
| M02 | WRAP | G02 | ABSTAINED graded as GRADED_MISS | KILLED |
| M03 | WRAP | G03 | baseline from raw pool length, not distinct k | KILLED |
| M04 | WRAP | G04 | value outside [0,999] wrapped into range | KILLED |
| M05 | WRAP | G05 | record/pool sha256 not checked | KILLED |
| M06 | WRAP | G06 | producer rows trusted as an index prefix | KILLED |
| M07 | WRAP | G07 | target already in producer history not caught | KILLED |
| M08 | WRAP | G08 | generated_at_utc not checked against published_utc | KILLED |
| M09 | WRAP | G09 | lookup by row index, not (date, session) | KILLED |
| M10 | WRAP | G10 | draw 000 treated as no outcome | KILLED |
| M11 | WRAP | G11 | near hits counted | KILLED |
| M12 | WRAP | G12 | hit on pool[:-1] | KILLED |
| M13 | WRAP | G13 | ledger read in reverse (latest wins) | KILLED |
| M14 | WRAP | G14 | grade lines appended on every run | KILLED |
| M15 | WRAP | G15 | missing ledger reported as GRADED_MISS | KILLED |
| M16 | WRAP | G16 | consecutive_misses on any exact_hits == 0 | KILLED |
| M17 | OUT | G17 | Chapter 13 legacy output gains a key | KILLED |
| M18 | WRAP | G18 | orchestrator does not pass --pool-source on | KILLED |
| M19 | OUT | G19 | default Step 6 output gains a key | KILLED |
| M20 | OUT | G19 | default Step 6 run writes a ledger | KILLED |
| M21 | OUT | G20 | sealed pool rotated by one | KILLED |
| M22 | OUT | G21 | refused run still appends | KILLED |
| M23 | OUT | G22 | second run rewrites the ledger | KILLED |
| M24 | OUT | G23 | signal-gate skip writes no abstain record | KILLED |
| M25 | OUT | G24 | sealed pool differs from H6's (reversed) | KILLED |
| M26 | IN | G25 | scored source ignored (intersection path) | KILLED |
| M27 | IN | G26 | scored rows use the default skip | KILLED |
| M28 | OUT | G27 | one record for several --seal-k | KILLED |
| M29 | WRAP | G28 | producer-not-found STALE turned into a grade | KILLED |
| M30 | WRAP | G29 | no SUPERSEDED for same arm | KILLED |
| M31 | WRAP | G30 | near hits, seen against the landed grader | KILLED |
| M32 | OUT | G31 | PENDING written as GRADED_MISS | KILLED |
| M33 | OUT | G32 | bad ledger line graded as GRADED_MISS | KILLED |
| M34 | OUT | G33 | prediction_validation without grade_state | KILLED |
| M35 | WRAP | G34 | target row with no usable value graded as miss | KILLED |

**35 of 35 KILLED, 0 survived** (`LOG_GRADING_SYNC_MUTANTS_20261128.txt`). Code-side file: U1 ×4,
U2, U3, U4 ×2, U5, U6, U7, C1, S2: **13 of 13 KILLED** (`LOG_GRADING_SYNC_CODE_GATES_20261128.txt`).
The code-side S1, S3, S4, S5 have no own mutant (as its READY report says); the same behaviours are
covered with mutants by G19 (M19, M20), G21 (M22), G13-G15/G31 (M13-M15, M32) and G17 (M17).

## Existing suites (this tree, sequential)

| Suite | Result |
|---|---|
| `test_1b_step6_nn_refusal.py` | 8/8 gates, 9/9 mutants, PASS |
| `test_ll6_inference_bundle.py` | 14/14 gates, 13/13 mutants |
| `test_ll_feature_settings.py` | 51/51 gates, 15/15 mutants |
| `test_ll7_signed_attribution.py` | 16/16 gates, 10/10 mutants, PASS |
| `test_ll8_attribution_cycle.py` | 30/30 gates, 23/23 mutants, PASS |
| `test_e2e_vote_ll5.py` | 3/3 gates, 3/3 mutants |
| `test_e2e_vote_ordering.py` | 6/6 gates, 3/3 mutants |
| `test_e2e_vote_harness.py` | 15/15 gates, 17/17 mutants |
| `test_selfplay_nn.py all --only G-STEP6-SAME,G-TST-DEFAULT` | 2/2 gates; 6 killed, 0 not killed, 4 skipped (the 4 skips are credited to gates outside `--only`: G-NN-NORM, G-ORIG-SCALE ×2, G-ZERO-SCALE) |
| `test_step1_screen.py --only G-POOL-IDENTITY` | PASS |

Not run: `test_registry_ll_register.py` (reads `HEAD` code, not the working tree, per the code
agent's report; UNVERIFIED by me), `tests/mutate_e2e_grader.py` (the grader is not edited; its only
hit is a comment string, `tests/mutate_e2e_grader.py:330`). Log: `LOG_GRADING_SYNC_SUITES_20261128.txt`.
No live `optuna_studies/` file was written during the run (checked by `find … -newer`).

## Open points (status, already recorded; facts, no verdict)

1. `ERROR_MISSING` is checked only for the latest draw of the grading version
   (`chapter_13_diagnostics.py:203-207`, `due_targets=[due]`). In a release of several back draws,
   an earlier new draw with no record gets no grade line. Every sealed record is still graded. Hit
   rate effect: none on GRADED_* counts; it changes only how many missing pools are counted. Owner
   or lead call; no gate enforces either way.
2. Not built (plan, both reports): S2.5/S1.5 checks under `scored` (item 4), how WATCHER fills
   `--target-date/--target-session` (item 6), the grader's later-version flag, manifest and
   parameter-registry lines for the new switches (owner by hand).
3. Next per CLAUDE.md: an attack agent that did not write the code (source-level mutants of
   `pool_contract.py` and the Step 6 seal path), then one Beta round (Step 6 is on the run path).

## Landing file list (sha256)

| File | State | sha256 | From |
|---|---|---|---|
| `pool_contract.py` | new | `a8f17b494cdcc43da85b53af1c2b2a28e477d4f56b35ce008bb409a207cac6cd` | s11a |
| `prediction_generator.py` | edited (+233/−7) | `ba016106f47faf53dfab5a243c9bfa6875e19251dfe655a19d32a92b13505389` | s11a |
| `chapter_13_diagnostics.py` | edited (+151/−6) | `612bbb726d4d3cfa4bfb0b2c182d6206e4b26ffb32050d8521a9da5d26cbf691` | s11a |
| `chapter_13_orchestrator.py` | edited (+21/−1) | `369af5830d1a7ff7e19e6bc1afaf486917d27c9190d87ac1877cd00d9a3ae3cd` | s11a |
| `tests/test_grading_link.py` | new | `403b3e164d5db48b6f4349bc77b120e2471fcec779640a586d4b937212441fa2` | s11b |
| `tests/test_grading_code_gates.py` | new | `5324d01f7671eb7b0bfccab6cd3aabeeeebf088756028387ccf9dd60e10d8aad` | s11a |
| `docs/drafts/grading_v1/READY_GRADING_CODE_20261128.md` | new | `5b5b1521e2b2bbf11001746805e0433d252c806b181d98e5dee7160ff29697b6` | s11a |
| `docs/drafts/grading_v1/READY_GRADING_TESTS_20261128.md` | new | `4a5d1d6213281d48d7c3438d0ef509f77dd29ba674a34b56ce862346c69341a5` | s11b |
| `docs/drafts/grading_v1/LOG_GRADING_TESTS_UNPATCHED_20261128.txt` | new | `1f58750fd68600589aee347b5ecb1c73142f12ab662c1cf2999952d6d69ef350` | s11b |
| `docs/drafts/grading_v1/LOG_GRADING_MUTANTS_DRY_S11A_20261128.txt` | new | `5be2db064210ed65da92df22a18741fa602dc8932151af8343ece2b787cbea12` | s11b |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_GATES_20261128.txt` | new | `99b2053d062dcb03bdfcbed3e435112740ab8f113a1d92bf4a4fab6c4e1d8aac` | s11c |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_MUTANTS_20261128.txt` | new | `8cda56bdef8244c81deea516b50d354da6224d1536df80cc161a0961eaa6d421` | s11c |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_CODE_GATES_20261128.txt` | new | `21f953ad07bc986cd8c5a3b99c883721a0132759dc4a272ab2e30c290df4d951` | s11c |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_SUITES_20261128.txt` | new | `4decf1259b453debbb73aaecc02be2fe9ccb88b65023f0fa101a555c2de20caa` | s11c |
| `docs/drafts/grading_v1/READY_GRADING_SYNC_20261128.md` | new | this file | s11c |

Not in this tree, lead's call: the plan
`…/20261128-163255-s10b_grading/docs/drafts/grading_v1/PLAN_GRADING_LINK_W2_20261128.md` (records cite
it). Owner by hand: `agent_manifests/prediction.json` (and registry lines). Untouched:
`agents/watcher_agent.py`, `e2e_grader.py`, `e2e_vote_harness.py`, `holdout_quality.py`,
`agent_manifests/`, `window_optimizer*.py`.

Full raw logs (outside the tree, git-ignored location; the four `LOG_GRADING_SYNC_*` files above
are filtered copies): `/mnt/scratch/tfm_worktrees/sub/s11c_out/` — `link_gates.log` `3df65a64…`,
`link_mutants.log` `8cda56bd…`, `code_gates.log` `4553c3a5…`, `suites/{1b,ll6,llfs,ll7,ll8,ll5,ordering,harness,selfplay_s6,step1_pool}.log`
`6b4754fa…`, `5b0aa337…`, `7357ce20…`, `80bfe4d9…`, `d0984f14…`, `5e0c4299…`, `aebbe318…`,
`79477ac2…`, `4c9710fb…`, `77ffb5f4…`.
