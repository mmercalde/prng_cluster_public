# READY · Item 4 sync · Step 2 tuned scorer settings reach Step 3; Step 5 records them · 2026-11-28

Team Alpha task agent s12c (sync, round 2). Worktree
`/mnt/scratch/tfm_worktrees/sub/20261128-194801-s12c_item4sync_r2` (= `/home/michael/tfm_worktrees/sub/…`),
on main `435a46b`. Nothing committed, pushed or launched. No pipeline, WATCHER, relay, rig or ssh. No GPU
(`CUDA_VISIBLE_DEVICES=""` on every python command). Synthetic draws only. No draw values in this file.
The main tree was only read.

## Prior record

### 1. Searches run (main tree `/home/michael/distributed_prng_analysis`, at `435a46b`)

| # | Command | Scope |
|---|---|---|
| S1 | `/bin/grep -rln -i -E "step2_apply\|step2-apply\|scorer-config-json\|optimal_scorer_config\.pin\|test_item4\|item4_v1\|ITEM4"` | `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` |
| S2 | `/bin/grep -n -i -E "item 4\|step ?2 (repair\|wiring\|settings)\|F1/F2"` | `docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md` |
| S3 | `/bin/grep -n -E "X-STEP2\|ITEM4\|ITEM-4"` | `docs/exchange/LEDGER.md` |
| S4 | `ls logs/e2e_session/ \| grep -i -E "item4\|step2"`, then read the scope and architecture rulings | main tree |
| S5 | Read the plan (s10a worktree), both READY reports (s12a, s12b), Beta `X-LOOP-OVERVIEW_R1_BETA_REVIEW.md` Q3 | as named |
| S6 | `git diff --name-only fcd2aeb 435a46b`; `git diff --quiet fcd2aeb 435a46b -- <every file copied in>` (SAME) | this worktree |
| S7 | Prior sync attempt: `git -C /home/michael/tfm_worktrees/sub/20261128-183615-s12c_item4sync status` | r1 worktree (read only) |

### 2. Documents that decide or record the subject

- Owner scope, 2026-11-28 16:59: Step 3 uses the seven scorer settings behind `step2_apply` (default off), Step 5
  records them; the four NN settings come next (`logs/e2e_session/OWNER_RULING_item4_scope_20261128.txt:1`).
- Owner: smallest version of each link; runs drive later changes
  (`logs/e2e_session/OWNER_RULING_architecture_reference_20261128.txt:3`); order, item 4 third (`:2`).
- Plan `/home/michael/tfm_worktrees/sub/20261128-163254-s10a_item4/docs/drafts/item4_v1/PLAN_ITEM4_STEP2_REACH_20261128.md`
  §4 (pieces A0, A, B) and §5 (nine checks). Its own prior record (O1/O2, defaults rule, W1, Ch3 audit F1/F2,
  Beta X-STEP2-WIRING R1, 930fa8b) is carried by reference.
- Code report `docs/drafts/item4_v1/READY_ITEM4_CODE_20261128.md` (s12a); test report
  `docs/drafts/item4_v1/READY_ITEM4_TESTS_20261128.md` (s12b). Both copied in, unchanged.
- Beta X-LOOP-OVERVIEW R1 Q3 (`docs/exchange/from_beta/X-LOOP-OVERVIEW_R1_BETA_REVIEW.md:58-64`): the item-6
  rerun must carry one pinned context (`:63`) and the item-7 gate the candidate's effective settings (`:64`).
  This build gives the context a name (`config_sha256`, pin `digest`); items 6 and 7 must pass it. Not built here.
- TODO row for Step 2 F1/F2 is still open: `docs/TODO_CONSOLIDATED.md:159`. Ledger row X-STEP2-WIRING R1:
  `docs/exchange/LEDGER.md:58`.
- S1: no hits. No catalog, TODO, ledger or exchange file names `step2_apply` or item 4's code yet.
- S7: the r1 sync (`…183615-s12c_item4sync`, on `fcd2aeb`) has the same files copied in plus an untracked `data/`
  tree (ch14 mutant copies) and wrote no report. It was not touched here.

### 3. Labels

| Item | Label |
|---|---|
| The item-4 code and test files, copied byte for byte | ALREADY RECORDED (READY_ITEM4_CODE §5, READY_ITEM4_TESTS §1) |
| Test baseline moved `fcd2aeb` → `435a46b` (today's main) | NEW (sync change; §2.1) |
| `scripts/diagnostics/e2e_step3_harness.py` signature guard accepts the item-4 parameters | NEW (sync finding and fix; §2.2) |
| Rig deploy of `utils/step2_config.py`; Step 6 `schema_check fail` for `on` runs; manifests owner hand-landed | ALREADY RECORDED (READY_ITEM4_CODE §4) |
| Anything that CHANGES A RULING | None |

### 4. Not searched

The host outside VM 101, ser8 archives, the private repository's other branches, project files not in the
repository, the rigs. `docs/CHAPTER_*` text beyond the S1 grep (no hits) was not read.

---

## 1. What was copied (byte for byte)

`git diff --name-only fcd2aeb 435a46b` lists none of the files below, and `git diff --quiet fcd2aeb 435a46b`
over all of them is empty. So each file was copied whole; **nothing needed merging onto `435a46b`.**
From `…165943-s12a_item4code` (`git status --porcelain`): the six tracked code files, `utils/step2_config.py`,
`utils/step2_input_check.py`, `tests/test_step2_launcher_c1.py`, `tests/test_step2_worker_c2.py`,
`READY_ITEM4_CODE_20261128.md`. From `…165943-s12b_item4test`: `tests/test_item4_step2_reach.py`,
`tests/fixtures/item4_step2_config_nondefault.json.txt`, `READY_ITEM4_TESTS_20261128.md`. Neither has a `data/`.
Every code sha256 equals the one in READY_ITEM4_CODE §5 and READY_ITEM4_TESTS §4.

## 2. Changes this sync made

### 2.1 Test baseline: `fcd2aeb` → `435a46b`

`tests/test_item4_step2_reach.py:10,83`. The "off is today" gates compare with `git archive` of the baseline.
Main is now `435a46b`, so "today" is `435a46b`. P0 still checks the baseline has no item-4 code
(`P0.baseline_is_pre_item4 baseline 435a46b: …`). No gate, mutant text or keyword changed: all 20 mutant texts
matched the final code as written. Not weakened.

### 2.2 `e2e_step3_harness.py` refused the new code (found by the existing selftests)

Fact: the e2e Step 3 harness pins exact signatures and refuses any change
(`scripts/diagnostics/e2e_step3_harness.py:96-109`, `check_signatures` `:194`). Item 4 adds a parameter at the end
of `generate_jobs` (`scorer_config_json`, default `None`) and of `score_survivors` (`scorer_config`, default `None`).
On the copied code, `e2e_step3_selftest.py` passed 6/18 and `e2e_walk_forward_selftest.py` stopped at its first
Step 3 (`REFUSED: signature of generate_step3_scoring_jobs.generate_jobs changed`; logs
`sync_logs/e2e_step3_selftest_UNFIXED_harness_6of18.txt`, `sync_logs/e2e_walk_forward_selftest_UNFIXED_harness.txt`).
Any walk-forward run on item-4 code would refuse the same way, so this belongs in the landing set.

Fix (8+ lines, following the guard's own LL-2 pattern at `:184`): accept exactly the old form or the old form plus
the item-4 tail (`ITEM4_SIGNATURE_TAIL`, `ITEM4_WORKER_TAIL`, `:186-191`; checks `:204-219`). Any other change still
refuses. The harness calls both functions by keyword and never passes the new arguments (`:682-687`, `:526-531`),
so its jobs carry no `--scorer-config-json` and its worker builds today's default scorer: it stays an `off` run.
The record gains two flags, `item4_worker_param_present` and `item4_step2_param_present`.
The harness gets no `--step2-apply` here; that is the item-7 gate's work (Beta X-LOOP Q3 `:64`).

Gate and mutant for this change: probe `sync_logs/sig_probe.pyt.txt`, result `sync_logs/sig_probe_result.txt`,
5/5: current code accepted; `generate_jobs` + a bogus parameter refused; `score_survivors` + a bogus parameter
refused; both old forms (without the item-4 tail) accepted. The mutant "harness without the allowance" is the
unfixed run above: it turns H1-H4, H6, M1-M6 red.

## 3. The item-4 suite on the final code

`CUDA_VISIBLE_DEVICES="" python3 -B -u tests/test_item4_step2_reach.py` (TMPDIR outside the worktree):
**62/62 gates pass, 20/20 mutants killed, rc 0, 178 s** (`sync_logs/reach_run_62of62.txt`). Includes G9: the C1 and
C2 suites inside it. Facts from the run, no verdict: on rows use residue moduli 7/97/997 on 40 of 40 rows;
`temporal_stability_*` differs on 19 of 40; `holdout_quality`/`holdout_features`/`holdout_hits` equal the off run
on 40 of 40 (label moduli 8/125/1000); Step 5 fingerprint unchanged (`c3fbc160`); the delivery is 239 bytes through
the coordinator heredoc.

| Mutant | Weaker code | Gate it turns red | Result |
|---|---|---|---|
| RM_transport_reencode | delivery re-encoded in transit | G4.transport_bytes | KILLED |
| CFG_schema_check_warn | Step 6 `schema_check warn` | G7 | KILLED |
| RM_off_applies | default scorer silently gets Step 2 settings | G1.worker_off_identical | KILLED |
| CM_gen_off_leaks | generator `off` takes the `on` path | G1.gen_off_identical | KILLED |
| CM_shell_off_leaks | shell passes `on` by default | G1.shell_off_identical | KILLED |
| CM_step5_off_checks | Step 5 checks with `off` | G1.step5_off_identical | KILLED |
| CM_gen_drops_arg | pin checked, settings not passed | G2.gen_on_delivers + G2.worker_on_uses_settings | KILLED |
| CM_shell_drops_flag | shell does not forward `on` | G2.shell_on_delivers | KILLED |
| CM_worker_ignores_config | scorer built with defaults | G2.worker_on_uses_settings | KILLED |
| CM_worker_no_stamp | rows not stamped | G2.rows_stamped | KILLED |
| CM_label_uses_applied | label from applied scorer (batch) | G3.label_unchanged | KILLED |
| CM_label_uses_applied_fallback | same, fallback path | G3.label_unchanged_fallback | KILLED |
| CM_no_npz_check | pin NPZ not compared | G5 pin_other_npz | KILLED |
| CM_no_config_sha_check | config bytes not compared | G5 pin_wrong_config_sha | KILLED |
| CM_no_digest_check | edited pin accepted | G5 pin_edited | KILLED |
| CM_no_key_check | missing key not refused cleanly | G5 config_missing_key | KILLED (traceback, no clean refusal) |
| CM_no_distinct_check | equal moduli accepted | G5 worker equal_moduli | KILLED |
| CM_worker_no_parse_check | worker trusts the delivery | G5 worker missing_key | KILLED |
| CM_step5_no_row_check | Step 5 skips the row check | G5 step5 rows_mixed | KILLED |
| CM_step5_no_record | Step 5 does not record | G6.step5_records | KILLED |

Known weak spot (carried from READY_ITEM4_TESTS §7): the worker `missing_key` keyword `max_offset` is always in the
refusal text, because the message lists every expected key. The gate still needs rc≠0, "refused" and no output.

## 4. Existing suites that touch the changed files (run one at a time, after the reach suite)

Found with `/bin/grep -l` for the six changed file names over `tests/*.py scripts/diagnostics/*.py`.

| Suite | Result | Log (`sync_logs/`) |
|---|---|---|
| `tests/test_step2_launcher_c1.py` (C1) | 17/17 cases, 13/13 mutants | `c1.txt` |
| `tests/test_step2_worker_c2.py` (C2) | 10/10 gates, 10/10 mutants | `c2.txt` |
| `tests/test_prng_encoding.py` | 8/8 | `prng_enc.txt` |
| `tests/test_step5_old_vmap_guard.py` (pytest) | 33 passed | `vmap_guard.txt` |
| `tests/test_ll_feature_settings.py` | 51/51 gates, 15/15 mutants | `ll_fs.txt` |
| `tests/test_benching_switch.py` (pytest) | 30 passed | `benching.txt` |
| `tests/test_ch14_diag_wave1.py` (pytest) | 37 passed | `ch14_w1.txt` |
| `tests/test_ch14_diag_wave2.py` (pytest) | 37 passed | `ch14_w2.txt` |
| `tests/test_ch14_diag_land_defaults.py` | 87/87 gates, 9/9 mutants | `ch14_land.txt` |
| `tests/test_flag_model_binding.py` (pytest) | 60 passed | `flag_bind.txt` |
| `tests/test_ll6_inference_bundle.py` | 14/14 gates, 13/13 mutants | `ll6.txt` |
| `tests/test_ll8_attribution_cycle.py` | 30/30 gates, 23/23 mutants | `ll8.txt` |
| `tests/test_registry_ll_register.py` | 9/9 | `registry.txt` |
| `tests/test_why_report_runner.py` | 35/35 gates, 11/11 mutants | `why_runner.txt` |
| `tests/test_e2e_vote_harness.py` | 15/15 gates, 17/17 mutants | `vote.txt` |
| `tests/test_selfplay_nn.py all` | 46/46 gates, 59/59 mutants | `selfplay_nn.txt` |
| `scripts/diagnostics/e2e_step3_selftest.py` | 18/18 (after §2.2; 6/18 before) | `e2e_step3_selftest_fixed.txt` |
| `scripts/diagnostics/e2e_walk_forward_selftest.py` | 108/108 (after §2.2; refused before) | `e2e_walk_forward_selftest_fixed.txt` |

Only those two selftests use `e2e_step3_harness.py` (`/bin/grep -l e2e_step3_harness`: plus `e2e_walk_forward.py`),
and both ran after the §2.2 edit. Runner: `sync_logs/run_suites2.sh.txt`.

Harness faults on my side, fixed and rerun (not code faults): my first runner moved `data/` out between suites,
so pytest could not make `--basetemp` (benching, ch14 w1/w2, flag_bind: errors at setup) and ch14_land's negative
control found no sibling file under `data/`; it also wrote its logs inside the worktree, which ch14_land's boundary
gate saw. The rerun kept logs outside and `data/` in place until the end. First-batch logs for those four are in
`logs/item4_sync/suites/` (git-ignored), not cited as results.

After the runs: `data/` (26,277 `.py` copies made by the suites) moved to `/mnt/scratch/tmp_item4sync_r2/data_moved/`;
no `data/`, `catboost_info/` or `.pytest_cache/` left in the worktree. `find` over the main tree for files newer
than 19:50 found nothing outside `.git` (no Optuna leak).

## 5. For the lead and owner

- Before-commit review class: `full_scoring_worker.py` is worker code. An attack agent that did not write it
  should run before any Beta round (CLAUDE.md "Beta reviews"). Not done here.
- The open items in READY_ITEM4_CODE §4 stand: rig deploy of `utils/step2_config.py` for `on` (UNVERIFIED how rig
  code is updated); Step 6 `schema_check fail` for `on` runs until W2; `step2_apply` manifest and registry lines
  are owner hand-landed and not drafted.
- None of this is a hit-rate result. The measurement that settles item 4 is walk-forward on back draws,
  `step2_apply off` vs `on`, same unseen draws and `k`, against `k/1000` (item 7 gate).

## 6. Landing file list (sha256)

Changed (tracked):

    83dbb17d08457ad8c724fe9579ff5006c7d7ce17e301d6a919846f0450de8bba  full_scoring_worker.py
    083f106ceeb79929b3c250540a256e2b98c602a96b3357abf95738a72ecb9602  generate_step3_scoring_jobs.py
    a231f28797479936af34f5fac49f51f68260da4bdb6fba7ae41dd45da01e96b4  meta_prediction_optimizer_anti_overfit.py
    d08e74309aadd33c9fb69283c22dfaf182b3fa9b826c00290d407a2069a38bf6  run_scorer_meta_optimizer.sh
    8a4b2aa02e257c6bc5cdf9196f5a0b7820f97d99be419d9f54454afc20632328  run_step3_full_scoring.sh
    eb6148e2610a04574af0f90dff6a5fa8d03c30a566677d87f788620bc8cfbecf  scorer_trial_worker.py
    abae66acf5235cf287f41f881172d56246e14eaaedd35629ed9026cb0c096097  scripts/diagnostics/e2e_step3_harness.py   (sync §2.2; was adde95e6… at 435a46b)

New (untracked):

    b32863e067d434c8f0e439ac47f7c254b44887786338d0f1a8e20b8d3aef651a  utils/step2_config.py
    05c7f121aa77d6372431bfdbbf8d464aaf0f6d46011eaae19f2a75f15f40930e  utils/step2_input_check.py
    1c91f49b612f494295414af8004d53a6086261f5c637e2d01ca18a64e8cce4f5  tests/test_step2_launcher_c1.py
    1ed7ba67101d628ac6425fe8b69927c564bbf6f75045ab2466f85d439f53e2fa  tests/test_step2_worker_c2.py
    04b45d89d0f0bf4aa5a82269275de1d92314d58e6de9b441db6522f1f5705c2d  tests/test_item4_step2_reach.py           (sync §2.1; s12b had 8d93d57e…)
    cd782b43e235cabee200e39321034f888c6e9c91dd5f5764f6f6ae6b22999e23  tests/fixtures/item4_step2_config_nondefault.json.txt
    8f4672983105520b7e042a9d2f49d336bcbce7e7b9314f1d5c5c6da7c263ef25  docs/drafts/item4_v1/READY_ITEM4_CODE_20261128.md
    f94848552421a3718e99d3ea9d440b1ae248968f5ea8f08d90ec544368f78e31  docs/drafts/item4_v1/READY_ITEM4_TESTS_20261128.md
    (this file)                                                         docs/drafts/item4_v1/READY_ITEM4_SYNC_20261128.md

Evidence `docs/drafts/item4_v1/sync_logs/`:

    34fcb4cadd747e6f0b472b4cd174013f307d020dbc1c126b878c20b453c4ef3b  benching.txt
    7e41e4469070309deb6346bc0e1d7189b6b58904719b3fdf915db6533a95dc50  c1.txt
    e11421f15e7e12e6b6c2783aebc75767327893d26bb106230ed8c212a06e2b57  c2.txt
    6e4a59e88086e4e13af4d0d4f48d26a86d5db1f0a41f676e4419b04118287b80  ch14_land.txt
    2d2d82de5414c2fb3cbc5028ab237fa51e607cc4cde6694952767ddfba0f0545  ch14_w1.txt
    80a3947a4414b1d9a28d7ff8c15e4384a93d0d27513680c2e309d560d2f49e8b  ch14_w2.txt
    553cf2e787fc30f1386aaae533f9c0ddee8177df3d3ff8ed62c829872735b785  e2e_step3_selftest_fixed.txt
    9ff54800610b9eb47fd16efc0c4e92df49cd5ec0be4c6cab72b05097c1221471  e2e_step3_selftest_UNFIXED_harness_6of18.txt
    c8cdae8d3f9ae974d7f9eaa2f4b17aefc86094557a3659b4b61a5e1711a597ea  e2e_walk_forward_selftest_fixed.txt
    1b26906b239394ae864828461b0e1bb45921d5795eaebc294fc804e1eac4543e  e2e_walk_forward_selftest_UNFIXED_harness.txt
    17a5640ee6d81bee89aa8b4560cf8a2abb130bb60a35a9f5266eba03a284c952  flag_bind.txt
    5d148714bd634a932c224931130a520676f98e3fe391fbcfa68eefc6f97f91cc  ll6.txt
    6002688fb5ea167879b259b2deeb1520d18920364b36ba7618e6516123c48736  ll8.txt
    bbfc81f3c0d9753afa31c5dcfaf2206fa5833578a70975b7e77df768c9791a3a  ll_fs.txt
    5638f11507ae27b33f857e03f02a444113c829a70b9a2f740ec263f686125905  prng_enc.txt
    2a1bc184a39b13a5c048f93b21d52f70be181bf39da8683f4224ff3bcb55a154  reach_run_62of62.txt
    850306dc8f5b30c20e9543d8de18eea6a3c662001f754918197c6eafb52879f7  registry.txt
    a92f2e9d851f985894cbfdad995734e40dc2ad896e2a873e3dd0b49303498051  run_suites2.sh.txt
    31a86032c99aee77a722d9b616cb1c7137706d4357d6a225fe324cfb1bb09058  selfplay_nn.txt
    c6e39661c67cbe922b6b7534d58414f5fb654f5f33fdc4e823494c54c765adad  sig_probe.pyt.txt
    255a294726479e65fc9446d63bedfab5de2fc37327b053d57231430166ebd6e3  sig_probe_result.txt
    9727ad5fe26e99c7741f5716bc397ee208fb7636d2bcca0e1d4af9bd94a9c5f1  vmap_guard.txt
    afed982111d8a84f349de569508bbc62c045dfceb251a088f1f4e4730f9126f3  vote.txt
    d7908d457029b55689567ce830f4dd2e4a8f7bb05008bab2001def1ac731ee37  why_runner.txt

Landing note: `scripts/diagnostics/e2e_step3_harness.py` is not on the owner-by-hand list; the six code files and
`utils/` are ordinary landings, but `full_scoring_worker.py` needs the before-commit review (§5).
