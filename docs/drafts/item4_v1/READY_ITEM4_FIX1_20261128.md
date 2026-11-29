# READY · Item 4 fix pass 1 · Step 5 refuses stamped rows under off and mixed rows in both modes; N4 · 2026-11-29

Team Alpha task agent s12e (fix pass, after attack s12d). Worktree
`/mnt/scratch/tfm_worktrees/sub/20261128-221342-s12e_item4fix` (= `/home/michael/tfm_worktrees/sub/…`), on main
`435a46b`. Nothing committed, pushed or launched. No pipeline, WATCHER, relay, rig or ssh. No GPU
(`CUDA_VISIBLE_DEVICES=""` on every python command). TMPDIR `/mnt/scratch/tmp_item4fix/tmp`. Synthetic draws only
(`list(range(300))` and the reach suite's fixtures). No draw values appear in this file. The main tree was only read.
The seeds named in refusal messages are the suite's synthetic survivor seeds.

## Prior record

### 1. Searches run (this worktree = main `435a46b` for tracked docs; main tree for `logs/e2e_session/`)

| # | Command | Scope |
|---|---|---|
| S1 | `/bin/grep -rln -i -E "step2_apply\|step2-apply\|metadata\.step2\|check_row_stamps\|stamped rows\|unstamped"` | `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` |
| S2 | `/bin/grep -rn -i -E "legacy-scoring\|legacy_scoring"` | same scope |
| S3 | `/bin/grep -n -E "F11\|Ch3.*N2\|legacy.scoring"` | `docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md` |
| S4 | `ls logs/e2e_session/ \| grep -i -E "item4\|item_4\|step2"`; read `OWNER_RULING_item4_scope_20261128.txt`, `OWNER_RULING_item4_20261125.txt` | main tree |
| S5 | Read `ATTACK_ITEM4_20261128.md` (s12d) in full; `READY_ITEM4_SYNC_20261128.md` §3, §4, §6 | as named |

### 2. Documents that decide or record the subject

- Owner scope: "Step 5 records the settings it trained on"; switch `step2_apply`, default off
  (`logs/e2e_session/OWNER_RULING_item4_scope_20261128.txt:1`).
- Task ruling for this pass (lead brief): every new behaviour behind a switch whose default leaves today's outputs
  byte-identical.
- Attack s12d: B1 (class 4), N1-N8 (`…/20261128-213853-s12d_item4attack/docs/drafts/item4_v1/ATTACK_ITEM4_20261128.md`
  §2, §4).
- Plan: Step 5 refuses mixed rows under `on` (`PLAN_ITEM4_STEP2_REACH_20261128.md:166-169`, as cited by the attack).
- N4 is the Ch3 audit's F11: "The `--legacy-scoring` branch aborts at exit 127" (`docs/CHAPTER_3_ALIGNMENT_AUDIT.md:277-294`),
  carried as new item N2 "BROKEN" (`:1055`, `:1087`). The same row records that `run_trial` takes
  `use_legacy_scoring` and never reads it (`:1055`).
- S1: hits only in the W3 binding exchange files (`X-W3-BINDING_R1/R2`), where "unstamped" means a report with no
  stamp. Read: not this subject.
- S3: no hit. F11/N2 is not scheduled in TODO, BACKLOG or LEADS.

### 3. Labels

| Item | Label |
|---|---|
| B1 fix: Step 5 refuses two configs or a stamped/unstamped mix (both modes), and any stamped row under off | ALREADY RECORDED as a break (attack s12d B1); the off half is NEW code; the `on` mixed refusal was in the plan (`:166-169`) |
| N4 fix: backslash before `--legacy-scoring` | ALREADY RECORDED (`docs/CHAPTER_3_ALIGNMENT_AUDIT.md:277-294`, F11 / N2) |
| `run_trial` ignores `use_legacy_scoring` | ALREADY RECORDED (`docs/CHAPTER_3_ALIGNMENT_AUDIT.md:1055`); not fixed here |
| N1-N3, N5-N8 | ALREADY RECORDED (attack §4); carried, not fixed |
| Anything that CHANGES A RULING | None |

### 4. Not searched

The host outside VM 101, ser8 archives, the private repository, project files not in the repository, the rigs.
`docs/CHAPTER_*` beyond the S1/S2 hits was not read.

---

## 1. Setup

From `S=/home/michael/tfm_worktrees/sub/20261128-194801-s12c_item4sync_r2` (`git -C $S status --porcelain`: 7
tracked, 6 untracked, no `data/`), copied byte for byte (`cp -p`): the 7 tracked files, `utils/step2_config.py`,
`utils/step2_input_check.py`, the 3 tests, the fixture, and `docs/drafts/item4_v1/` (3 READY reports,
`sync_logs/`). **All 15 sha256 equal `READY_ITEM4_SYNC_20261128.md` §6.** HEAD here = `$S` HEAD = `435a46b`.

## 2. What changed

### B1 — Step 5 refuses rows it should not train on (both modes)

- `utils/step2_config.py:398-449` new `_row_stamp()` and `check_row_stamps(rows, mode)`. One pass over the rows.
  A row is stamped if its `metadata` dict has the key `step2`; its identity is `(config_sha256, applied)`.
  Refuses (`Step2ConfigError`), in this order:
  1. more than one identity (`:429`) — "more than one Step 2 config identity", both modes;
  2. stamped and unstamped rows together (`:435`) — "mix stamped … and unstamped rows", both modes;
  3. after the full pass, mode not `on` and rows stamped (`:441`) — names the config sha and says
     "pass --step2-apply on (with the matching --step2-config)".
  Check 3 waits for the full pass so a two-config or mixed file names that reason under off too.
  Unstamped rows (today's rows) give no error and no print.
- `meta_prediction_optimizer_anti_overfit.py:3280-3295` new `_item4_row_stamp_check()`: on a refusal prints
  `ERROR: [item 4] Step 5 refused the scored rows (--step2-apply <mode>): <reason>` to stderr and exits 1. A file
  it cannot read or parse is left to the code after it (off: today's loader; on: `_item4_step2_check`), so such a
  file fails as before (N2 carried).
- Call at `:3454`, both modes, before the `on` pin check (`:3459-3460`), before `--compare-models` dispatch, before CUDA
  init, the lottery load and the optimizer. Nothing is written before it (gates check: no `models/`, no study DB).
- `on` is unchanged after the scan: `check_scored_rows` still compares every row with the pin.

Why off refuses any stamp, not only `applied: true`: Step 3 writes `metadata.step2` only under `on`
(`full_scoring_worker.py:718-721`, the only writer; `/bin/grep` for `step2` over `*.py` outside tests). So any stamp
means the rows did not come from an off run.

### N4 — `run_scorer_meta_optimizer.sh:169`

Added the missing ` \` after `--sample-size $SAMPLE_SIZE` in the legacy branch, so `--legacy-scoring` (`:170`) is
passed to `generate_scorer_jobs.py` (it accepts it, `generate_scorer_jobs.py:83`, and appends
`--use-legacy-scoring` to each job, `:139-140`). Limit: `run_trial` takes `use_legacy_scoring`
(`scorer_trial_worker.py:320`) and does not read it again (grep), as the Ch3 audit records (`:1055`). So the legacy
branch now runs; it is not shown to score differently. Not fixed here.

## 3. The attack's repro, before and after

Same CLI as attack §2 (lightgbm CPU, 1 trial, 2 folds, `--step2-apply` not given = off), on this run's suite rows
(`logs/test_item4_step2_reach/run/s5in_on`, all 40 rows stamped `cd782b43…`; `s5in_mixed`, 20 `ffff…` + 20
`cd782b43…`). Before = `$S` code, after = this worktree (`fix1_logs/repro_summary.txt`).

| Input | Before | After |
|---|---|---|
| `s5in_on` (one config, stamped) | rc 0; `best_model.meta.json`, `best_model.txt` written | rc 1; no `models/`, no study; "all 40 rows carry metadata.step2 (config_sha256 'cd782b43…' … pass --step2-apply on" |
| `s5in_mixed` (two configs) | rc 0; model written | rc 1; nothing written; "the rows carry more than one Step 2 config identity" |

## 4. Gates

`tests/test_item4_step2_reach.py --keep` (full, includes C1 and C2 as G9): **74/74 gates, 25/25 mutants killed,
rc 0, 215 s** (`fix1_logs/reach_full.txt`). Before this pass: 62 gates, 20 mutants (`sync_logs/reach_run_62of62.txt`).

New or changed gates:

| Gate | What it shows | Result |
|---|---|---|
| G1.step5_off_log_identical (new) | off on today's unstamped rows: stdout (20 lines) and stderr (34 lines) equal the `435a46b` baseline's line for line, digit runs masked | PASS |
| G1.step5_off_identical (kept) | data_context (timestamp, file_path removed) and feature_schema equal the baseline; fingerprint `c3fbc160` | PASS |
| G5.step5_off_refuses stamped_one_config (new) | off, no flag: rc 1, nothing written, "pass --step2-apply on" | PASS |
| G5.step5_off_refuses stamped_one_config_flag (new) | the same with `--step2-apply off` given | PASS |
| G5.step5_off_refuses two_configs (new) | off: "more than one Step 2 config identity" | PASS |
| G5.step5_off_refuses half_stamped (new) | off: 20 stamped + 20 unstamped: "mix stamped" | PASS |
| G5.step5_refuses rows_mixed (keyword changed) | on, two configs: now "more than one Step 2 config identity" (was "not from step 2 config"; the scan now names it first) | PASS |
| G5.step5_refuses rows_other_config (new) | on, all rows stamped with another config: "not from step 2 config" (takes over the pin-compare mutant) | PASS |
| G5.step5_refuses rows_half_stamped (new) | on, mix: "mix stamped" | PASS |
| C1 K-LEGACY (new) | `--legacy-scoring`: rc 0; 5 jobs, each ends `--use-legacy-scoring`, carries study args and `sample_size` 10; generator prints "Scoring method: LEGACY" | PASS |

Every refusal gate requires rc ≠ 0, "refused" in the output, the keyword, no "unrecognized arguments", and no
`models/` or `optuna.db` (`g_step5_refused`).

Limit on "byte-identical": Step 5's model file is not byte-stable run to run for the same code (LightGBM leaf values
and metrics differ between the base and new runs, and did so in the attack's run before this fix). So off-identity
is gated on data_context, feature_schema, and the masked log, not on model bytes.

## 5. Mutant table (new and retargeted)

| Mutant | Change | Target gate | Result |
|---|---|---|---|
| CM_s5_no_stamp_scan | drop the `_item4_row_stamp_check` call (`:3454`) = the attack's B1 code | G5.step5_off_refuses stamped_one_config | KILLED (rc 0, model written) |
| CM_s5_off_accepts_stamped | `if stamped and mode != "on":` → `if False:` | G5.step5_off_refuses stamped_one_config | KILLED (rc 0) |
| CM_s5_no_two_config_check | `if len(idents) > 1:` → `if False:` | G5.step5_off_refuses two_configs + G5.step5_refuses rows_mixed (both run) | KILLED (both) |
| CM_s5_no_mix_check | `if stamped and first_unstamped is not None:` → `if False:` | G5.step5_off_refuses half_stamped + G5.step5_refuses rows_half_stamped | KILLED (both: other reason named) |
| CM_s5_off_prints | the scan prints its counts | G1.step5_off_log_identical | KILLED (stdout +1 line) |
| CM_step5_no_row_check (retargeted) | pin compare skipped | G5.step5_refuses rows_other_config (was rows_mixed, which the scan now refuses first) | KILLED |
| C1 MS14 | drop the backslash again (the `435a46b` bug) | K-LEGACY | KILLED (rc 127) |

All 20 earlier reach mutants and C1 MS1-MS13 still KILLED. C1: 18/18 cases, 14/14 mutants. C2: 10/10, 10/10.

## 6. Other suites (each imports a changed file; run one at a time, after the reach suite)

Found with `/bin/grep -rlE "meta_prediction_optimizer_anti_overfit|step2_config|run_scorer_meta_optimizer"` over
`tests scripts` (`*.py`). Script: `fix1_logs/run_suites.sh.txt`. Logs: `fix1_logs/suites/`.

| Suite | Result |
|---|---|
| `tests/test_step5_old_vmap_guard.py` (pytest) | 33 passed, rc 0 |
| `tests/test_ll_feature_settings.py` | 51/51 gates, 15/15 mutants, rc 0 |
| `tests/test_benching_switch.py` (pytest) | 30 passed, rc 0 |
| `tests/test_ch14_diag_wave1.py` (pytest) | 37 passed, rc 0 |
| `tests/test_ch14_diag_wave2.py` (pytest) | 37 passed, rc 0 |
| `tests/test_ch14_diag_land_defaults.py` | 87/87 gates, 9/9 mutants, rc 0 |
| `tests/test_flag_model_binding.py` (pytest) | 60 passed, rc 0 |
| `tests/test_ll6_inference_bundle.py` | 14/14 gates, 13/13 mutants, rc 0 |
| `tests/test_ll8_attribution_cycle.py` | 30/30 gates, 23/23 mutants, rc 0 |
| `tests/test_registry_ll_register.py` | 9/9, rc 0 |
| `tests/test_why_report_runner.py` | 35/35 gates, 11/11 mutants, rc 0 |
| `tests/test_e2e_vote_harness.py` | 15/15 gates, 17/17 mutants, rc 0 |
| `tests/test_selfplay_nn.py all` | 46/46 gates, 59/59 mutants, rc 0 |
| `scripts/diagnostics/e2e_step3_selftest.py` | 18/18 gates, rc 0 |
| `scripts/diagnostics/e2e_walk_forward_selftest.py` | 108/108 gates, 2568 s (`suites/e2e_wf_rerun.txt`); rc 0 by reading (`:1081`), the rerun was backgrounded. The first run stopped at the batch script's 2400 s limit, rc 124, 28 PASS and 0 FAIL so far (`suites/e2e_wf.txt`); load average was 17-20 from other agents' runs; sync took 845 s |

C1/C2 ran inside the reach suite (G9). `tests/test_prng_encoding.py` imports none of the changed files; not rerun.

## 7. Carried (not fixed in this pass)

- N1 pin identity not bound to rows (rows carry only `config_sha256`).
- N2 truncated rows file or non-dict `metadata` under `on`: traceback, rc 1, nothing written. My scan leaves such a
  file to the code after it, so N2 is unchanged; under off a truncated file fails in today's loader as before.
- N3 `parse_delivery` does not check `config_sha256` against the settings.
- N5 sequential-fallback error rows stamped `applied: true`.
- N6 pin TOCTOU (generator and Step 5 re-read their inputs after checking).
- N7 Step 5 fingerprint is the same for on and off runs on one window.
- N8 `on` changes row order in `survivors_with_scores.json`.
- `run_trial` ignores `use_legacy_scoring` (Ch3 audit `:1055`).
- READY_ITEM4_CODE §4: rig deploy of `utils/step2_config.py`, Step 6 `schema_check fail`, manifests owner
  hand-landed.

New limits from this pass:
- Under off, Step 5 now reads the survivors file once more (ijson stream) before training. Time not measured on a
  full-size file (UNVERIFIED cost). The children of `--compare-models` repeat the scan.
- `utils/step2_config.py` is now imported by Step 5 under off too (it was imported only under on). It lands with this
  item; if it were missing, Step 5 off would stop with ImportError.

None of this is a hit-rate result. The measurement that settles item 4 is walk-forward on back draws,
`step2_apply` off vs on, same unseen draws and `k`, against `k/1000` (item 7 gate).

## 8. Landing file list (sha256)

Changed (tracked; * = changed in this pass):

    83dbb17d08457ad8c724fe9579ff5006c7d7ce17e301d6a919846f0450de8bba   full_scoring_worker.py
    083f106ceeb79929b3c250540a256e2b98c602a96b3357abf95738a72ecb9602   generate_step3_scoring_jobs.py
    34fc44c1fee396d8fdf7e84584a70d4efcb0ba200cbc2104febb82da519eea2b * meta_prediction_optimizer_anti_overfit.py
    021a2e34126b7dd87e3ae97e414d253ff1eb3ff5aa91d3163f1835b888d15f5a * run_scorer_meta_optimizer.sh
    8a4b2aa02e257c6bc5cdf9196f5a0b7820f97d99be419d9f54454afc20632328   run_step3_full_scoring.sh
    eb6148e2610a04574af0f90dff6a5fa8d03c30a566677d87f788620bc8cfbecf   scorer_trial_worker.py
    abae66acf5235cf287f41f881172d56246e14eaaedd35629ed9026cb0c096097   scripts/diagnostics/e2e_step3_harness.py

New (untracked):

    e8d5287ac85b955d239acbed485d8e9f7b1cc9644840abfc17850bfbbb230078 * utils/step2_config.py
    05c7f121aa77d6372431bfdbbf8d464aaf0f6d46011eaae19f2a75f15f40930e   utils/step2_input_check.py
    456312aad838fa83d3eaf210653c1ec693a3e6a8fbb214f824e6eef891a331d3 * tests/test_step2_launcher_c1.py
    1ed7ba67101d628ac6425fe8b69927c564bbf6f75045ab2466f85d439f53e2fa   tests/test_step2_worker_c2.py
    2a34f13f83f07231bc421b3627e8099b9cbf70a79063045e347c583ff6da079c * tests/test_item4_step2_reach.py
    cd782b43e235cabee200e39321034f888c6e9c91dd5f5764f6f6ae6b22999e23   tests/fixtures/item4_step2_config_nondefault.json.txt
    8f4672983105520b7e042a9d2f49d336bcbce7e7b9314f1d5c5c6da7c263ef25   docs/drafts/item4_v1/READY_ITEM4_CODE_20261128.md
    f94848552421a3718e99d3ea9d440b1ae248968f5ea8f08d90ec544368f78e31   docs/drafts/item4_v1/READY_ITEM4_TESTS_20261128.md
    db116ffb4c0c6458d72363b40521850bb296a2fc80d82702c5e3ec22339cc75e   docs/drafts/item4_v1/READY_ITEM4_SYNC_20261128.md
    (this file)                                                        * docs/drafts/item4_v1/READY_ITEM4_FIX1_20261128.md

Evidence `docs/drafts/item4_v1/fix1_logs/` (new; `sync_logs/` unchanged from $S):

    959834af42c5e7f7de9baeff9605af87655e420fe2ff8f9a95d042579ba9463e  c1.txt
    bfe47789d7f6e388e82894c322c1d7b8f614d1fdc84c6fe449c4b95620dfec23  c2.txt
    f5dfd43d597e116f082d68df2e6949e67d7bfe60b31c562942f5d38866f9c7a3  reach_full.txt
    6d2f51fb60b693b7484b5ceb4ac3c3b11bdebbc1965229fdbdcf4ca5fc182700  repro_after_s5in_mixed.txt
    c213654cb63ec262ac7d037e58f1a469b82dca03290b8b607788bc2cb818961a  repro_after_s5in_on.txt
    75a34dd05ca308c2c61cae9223b34ca140a8fdc14a095d8af48060cdcfcb2c09  repro_before_s5in_mixed.txt
    f92f4e8c1b29729aa7434ed7fb844a7d44367d0bdb98ce6627bc899327038152  repro_before_s5in_on.txt
    cb7e4983ba50daf77ca6984898beb164d53c979e132a066e61807a03d929514c  repro_summary.txt
    8fda68a5ee973682306152b37fd663a3374f270deabc213dfa0fa36c6b6ae10a  run_suites.sh.txt
    e1176345cb43a1e01356186f31e636b081afff9fbdfb3b26c360e26e38da8482  suites/benching.txt
    734b704274ce6125f3cbe3f00d94faedffe1fe30f006824c93eeb16c7b37187a  suites/ch14_land.txt
    c00cb66ff17e69e98884cf91c081313ce364ccf1cc8a3f2c4d6d470f4f693084  suites/ch14_w1.txt
    55e69fbd59c7622f0fdf9ca82e64afa3aa58495b34cd51c8bab1465f38ce5804  suites/ch14_w2.txt
    43dd9c3839ad78cdc4b2f6d58753e9a54191bbf722e2637aea88c484e9516a2c  suites/e2e_step3.txt
    1b9e67b73b34d02e650c21337dac7331d6652d06803b2d051d4792b16c3fba5f  suites/e2e_wf_rerun.txt
    d2c9e9af8e30f4791dde24d6e86611d59eee94ad23d4cae60dff866513817f76  suites/e2e_wf.txt
    c4b1aacd0fedfe9a7f70fd12208c481e6bfc5341955180d9259c09b158ed55cb  suites/flag_bind.txt
    6940f0bb330dced8206b20bcb38f35c200c5f120936189e89d1bc7a06def6e2c  suites/ll6.txt
    4507bd745c6270e5436cf0efad4dba6ffae7aa6cc23b37bcb01f9aedd8315097  suites/ll8.txt
    b09b8e5ddea3f648c3c08d67ef7f17f32c5e9cf02daca2b2167926262c416592  suites/ll_fs.txt
    b2c7b41baf11f268a95b68f394bf5aecad63deefff9074a3e8ff38d88f9d3453  suites/registry.txt
    095b40953c68ad857fc5d66aed121643b2626333c62e590deb1c9779b68946fc  suites/selfplay_nn.txt
    6c7917ff44c769f6b37ee4c380e519a4c5731b6efae748371f14b62b03f46a8c  suites/summary.txt
    d0dd788bf02d134b610097c3fc0e8a23b4dc82ab3267f74635346f0511192cbe  suites/vmap_guard.txt
    7be6917d5dd44030cfd0db9e4ca88609859a481945673f2f31ef17bb01acf610  suites/vote.txt
    0d0570cd417d9e99901c03e95d5e7af123db4b5765c7aef972cea092b89c08ef  suites/why_runner.txt

`data/` was moved out of the worktree at the end (to `/mnt/scratch/tmp_item4fix/data_moved/`). No `.py` under
`data/`. Suite scratch under `logs/test_item4_step2_reach/run` and `logs/test_step2_*` is git-ignored.
