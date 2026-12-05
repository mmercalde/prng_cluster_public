# READY · Item 4c fix 1 · B1 and B2 from attack s12n · 2026-11-29

Team Alpha task agent s12o. Worktree `/mnt/scratch/tfm_worktrees/sub/20261129-231417-s12o_item4cfix1` = main
`12751d0` + s12m item 4c (copied byte for byte from READY_ITEM4C §6, all 37 sha256 equal) + this fix. Nothing
committed, pushed or launched. No pipeline, WATCHER, relay, rig, ssh or GPU (`CUDA_VISIBLE_DEVICES=""`). Synthetic
draws only. Main tree only read. Every suite ran in a private tmpfs over `/dev/shm` (`item4c_fix1_logs/shmjail.sh.txt`);
host `/dev/shm` is empty after the runs.

## Prior record

### 1. Searches run

Scope `SC` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`, in this worktree (= main `12751d0`).

| # | Command | Scope |
|---|---|---|
| S1 | `/bin/grep -rlinE -- "<p>"` for `step3-binding`, `step3_binding`, `compare.models.{0,80}(child\|refus)`, `item 4c`, `stop the handoff`, `binding record` | SC |
| S2 | `/bin/grep -niE "item 4c\|4c" docs/TODO_CONSOLIDATED.md` | file |
| S3 | `/bin/grep -rniE "catboost.{0,40}(exit\|exited\|rc) ?1"` and `"return(s\|ed)? 0.{0,60}child\|child.{0,60}(exit\|return)s? 0"` | `docs/`, `docs/CHAPTER_6_*`, `docs/exchange/from_beta/` |
| S4 | Read in full: attack `ATTACK_ITEM4C_20261129.md` (s12n worktree) and its repros `attack_s12n/r1_*`, `r2_*`; READY_ITEM4C §2, §3, §5, §6 (s12m worktree) | as named |

### 2. Documents that decide, authorise, schedule or record the subject

- Beta `docs/exchange/from_beta/X-ITEM4-STEP2_R2_BETA_REVIEW.md:49`: "stop the handoff on a refused Step 3"; the
  current successful Step 3 result must match the scored file handed to Step 5. This fix serves that line.
- `docs/TODO_CONSOLIDATED.md:39`: item 4c "not landed; lands before the first counted `on` run"
  (`OWNER_RULING_item4c_and_offon_20261129.txt`).
- Attack s12n `ATTACK_ITEM4C_20261129.md` "Target 2": B1, B2; "Test gaps": G-1, G-2.
- `docs/CHAPTER_6_AUDIT.md:44` (B2 there): K = 20 folds reach 0 compare-models children. Same family (flags not
  passed to compare children), other flag. Not touched here.
- `docs/exchange/from_beta/X-CH14-DIAG_R3_BETA_REVIEW.md:79` and `docs/drafts/unit_w/READY_W3_20261127.md:380`:
  the CatBoost compare child exits 1 on a box without CUDA ("no CUDA-capable device"). Relevant to §5 item 1.
- S1 `step3-binding`, `step3_binding`: no hits in SC (the flag is item 4c's, not landed). `item 4c`: the sync record
  `docs/exchange/sync/1-4_*` (scope, sequence) only.

### 3. Items this report raises

| Item | Label |
|---|---|
| B1 fix: record removal moved above the preload | ALREADY RECORDED as a break (attack s12n B1); the fix is NEW |
| B2 fix: `--step3-binding` to every compare child; on parent exits 1 on a failed child | ALREADY RECORDED as a break (attack s12n B2); the fix is NEW |
| G-1, G-2 closed by gates | ALREADY RECORDED (attack s12n "Test gaps") |
| Under on, any failed compare child (CatBoost without CUDA too) now fails Step 5 compare | NEW consequence; the CatBoost exit is ALREADY RECORDED (X-CH14-DIAG R3 :79) |
| `rm -f` on an unwritable run dir stops the run with the record kept | NEW (theoretical, §5) |

No item changes a ruling.

### 4. Not searched

The host, ser8 archives, the private repository, project files not in the repository.

## 1. Fix B1 · a stop before the old record line keeps the record

**Was:** `run_step3_full_scoring.sh` (s12m) removed `survivors_with_scores.step2_binding.json` at `:170-175`, after the
preload (`:56-60`) and the `PYTHON_LOCAL` check (`:76-78`), under `set -e` (`:48`). A stop in either left the old
record, and Step 5 on trained on the old result (attack r1: rc 0, model written).

**Now:** `run_step3_full_scoring.sh:50-81` runs first, right after `set -e`. It reads the arguments in the same shape as
the parse loop (`:140-183`: the seven value flags skip 2, `--step2-apply` takes its value, `--dry-run` sets dry, others
skip 1). If the result is on and not dry-run, it removes the record (`:78-80`) and unsets its variables (`:81`). It
prints nothing. The old block at s12m `:170-175` is replaced by a pointer comment (`:203-205`). The preload is now at
`:86-94` (`source` `:87`, call `:89-93`). Off: the loop only reads; no file is touched, no output changes (gate G0.shell_full_off_identical, K.*).
On `--dry-run`: record kept, as before (K.dry_run_on_keeps_old_record).

Gates (`tests/test_item4c_history_binding.py`, real shell, real `ramdisk_preload.sh` on a private stand-in, real
worker, real Step 5; each starts with an earlier good on result and its record in the run dir):

| Gate | Stop | Checks |
|---|---|---|
| `G1.preload_missing_source_leaves_no_record` | default `holdout_history.json` absent; CLI names other holdout bytes (attack T1b) | shell rc≠0 with "Source file not found", no dispatch, record gone, Step 5 on refused "binding record", wrote nothing |
| `G1.preload_readonly_ramdisk_leaves_no_record` | ramdisk without `.ready`, read-only (attack T2) | as above, "Permission denied" |
| `G1.python_local_fail_leaves_no_record` | localhost `python_env` not executable | as above, "Failed to resolve local Python interpreter" |
| `K.off_stop_keeps_old_record` | off, preload stop | record byte-equal kept (as base) |
| `K.dry_run_on_keeps_old_record` | on `--dry-run` | rc 0, record byte-equal kept |

Helpers: `good_result` `:629`, `early_stop_setup` `:639`, `sc_early` `:667`, `sc_keep` `:695`.

Red before the fix: each G1 gate is red on the s12m code (`R.` rows, `--prefix-src` = s12m worktree, `:1000-1017`;
"record removed False; Step 5: rc 0 … wrote models/optuna") and on `12751d0` (`B.` rows).

Mutants (all KILLED):
- `CM_shell_record_after_preload_{preload_missing,preload_ro,pylocal}`: the removal moved back after the
  `--step2-apply` check (= the s12m code) → each G1 gate.
- `CM_shell_prescan_misses_on`: the loop never sees on → G1.preload_missing.
- `CM_shell_prescan_ignores_dry_run` → K.dry_run_on_keeps_old_record.
- `CM_shell_prescan_removes_off_too` → K.off_stop_keeps_old_record.
- existing `CM_shell_keeps_old_record` (its text now hits the new line once) → G1.refused_step3_leaves_no_record.

## 2. Fix B2 · `--step3-binding` dropped on the compare-models route

**Was:** the parent checked `--step3-binding` (`:3473-3475` s12m) but the child command got only `--step2-apply on
--step2-config` (s12m `:308-310`), and the args dict had no `step3_binding` (s12m `:3521-3523`). Children fell back to
the record beside `--survivors`, were refused, and the parent still exited 0.

**Now** (`meta_prediction_optimizer_anti_overfit.py`):
- `:3538`: the args dict carries `step3_binding`.
- `:311-313`: under on, each child gets `--step3-binding <same path>` when one was given (none given: child default,
  as before).
- `:353-361`: under on, after the child loop and before any winner is chosen or restored, any child with rc≠0 makes
  the parent print `ERROR: [item 4] --step2-apply on: compare-models child refused or failed {…}; no winner restored`
  and return 1 (`sys.exit(main() or 0)` `:3676` → exit 1, as the other Step 5 guards). Off: not reached; off exit is
  unchanged.

Gates (in-process driver `CMP_DRIVER` `:725`: the real parent `main()` with `--compare-models`; every child command
recorded; the lightgbm child runs for real, the other three are recorded only, rc 0, to save time):

| Gate | Setup | Checks |
|---|---|---|
| `G2.compare_children_get_step3_binding` | record moved to `rec/step3_record.json`, none beside `--survivors` | parent rc 0; all 4 child commands carry `--step3-binding rec`; lightgbm child rc 0 and its sidecar's `step3_binding_record` = rec |
| `G2.compare_refused_child_fails_parent` | as above; driver drops the flag from the lightgbm child (a child refused after the parent passed) | child refused rc 1; parent rc≠0 with the new error; no `best_model.meta.json` restored |
| `G0.compare_off_child_fail_rc_unchanged` | off, unstamped rows, every child returns 1 unrun | parent rc 0 on new and on `12751d0`; no child gets the flag |

Red before the fix: `R.G2.*` red on s12m (children without the flag, lightgbm rc 1, parent rc 0); `B.G2.*` red on
`12751d0` (no such flag, rc 2).

Mutants (all KILLED): `CM_cmp_child_no_step3_binding` and `CM_cmp_args_no_step3_binding` → G2.compare_children
(parent rc 1, children without the flag); `CM_cmp_child_fail_ignored` → G2.compare_refused_child_fails_parent;
`CM_cmp_fail_check_off_too` → G0.compare_off_child_fail_rc_unchanged (parent rc 1 vs base 0).

## 3. Runs (full suites, no `--only`; each in its own clone `/mnt/scratch/s12o_lanes/<name>` at `12751d0` + this worktree's non-doc changes; 2 lanes, longest first, MemAvailable ≥ 16 GiB at each start, `item4c_fix1_logs/queue.txt`)

Every lane log lists the sha256 of the nine changed code/test files it ran; all six lists are equal to the landing list
below.

| Suite | rc | Result | Time | Log |
|---|---|---|---|---|
| `tests/test_item4c_history_binding.py --prefix-src <s12m worktree>` | 0 | gates 47/47, red-on-base/prefix 33/33 (28 B. + 5 R.), mutants 35/35 | 829 s | `item4c.txt` |
| `tests/test_item4_step2_reach.py` | 0 | 80/80 | 261 s | `reach.txt` |
| `scripts/diagnostics/e2e_step3_selftest.py` | 0 | 18/18 | 102 s | `e2e_step3.txt` |
| `tests/test_step2_launcher_c1.py` | 0 | RESULT: PASS | 75 s | `c1.txt` |
| `tests/test_step5_old_vmap_guard.py` (pytest) | 0 | 33 passed | 166 s | `vmap_guard.txt` |
| `tests/test_item4b_input_binding.py` | 0 | gates 34/34, mutants 30/30 | 354 s | `item4b.txt` |

Also: `smoke_fixed.txt` / `smoke_prefix_s12m.txt` (`smoke.py.txt`), the first look at the new scenarios on the fixed
and on the s12m code; same verdicts as the suite. Walk-forward self-test NOT run, by instruction.

Checks after: suite Z gates pass (worktree status unchanged, `/dev/shm/prng` unchanged, no `.py` under `data/`). Main
tree `git status`: 6 untracked `docs/exchange/` files from other sessions, the same 6 the attack report saw; I wrote none.
No `data/` in this worktree; lane clones (with their `data/`) stay under `/mnt/scratch/s12o_lanes/`.

## 4. Red

Nothing red.

## 5. Not closed, stated plainly

1. **Under on, any failed compare child fails the compare run, not only a refused one.** The parent cannot tell a
   refusal from a crash by rc (both 1). Measured fact: on a box without CUDA the CatBoost compare child exits 1
   (Beta X-CH14-DIAG R3 :79; READY_W3 :380). So an on `--compare-models` run on a CPU-only box now exits 1 every time,
   where off still picks a winner from the others. On VM101 with its 3080 Ti this is not seen here (no GPU used;
   UNVERIFIED). Hit-rate effect: none on the fit (no rows change); it can stop an on Step 5 that today would have
   trained 3 of 4 families. Measurement that settles it: one on compare run on VM101. Alternative, flag-selectable
   if the owner wants it: a distinct child exit code for Step 2 refusals only, with the parent failing only on that
   code. Owner call.
2. `rm -f` of the record on an unwritable run dir fails under `set -e`: the run stops (rc 1) with the record kept.
   Theoretical; the aggregate could not be written there either. Not gated.
3. The compare gates run the lightgbm child for real and record the other three only. The flag reaching neural_net,
   xgboost and catboost is checked on their command lines, not by running them.
4. Attack items T-1…T-5 and G-3 are not touched (not in this task).

## 6. Landing list (vs `12751d0`)

Owner-by-hand set (memory note `owner_land`): none of these files is in it. `docs/drafts/item4_v1/item4c_logs/*` and
`READY_ITEM4C_20261129.md` are s12m's, byte-equal to its §6 (READY_ITEM4C itself is not hashed in its own §6; its sha256
here is of the copy). `full_scoring_worker.py`, `generate_step3_scoring_jobs.py`, `utils/step2_config.py`,
`tests/test_item4b_input_binding.py`, `tests/test_item4_step2_reach.py` are unchanged from s12m.

| File | Status | sha256 |
|---|---|---|
| `docs/drafts/item4_v1/item4c_fix1_logs/c1.txt` | new | `89b947109b7cece3742c4bb6991b2294f08a6bf038f3ac91576fce51a0e15a1b` |
| `docs/drafts/item4_v1/item4c_fix1_logs/e2e_step3.txt` | new | `636fb011ade2e7a28da1ffbd02dea1071171fa84738603e5f39c9daa6e7cf2c4` |
| `docs/drafts/item4_v1/item4c_fix1_logs/item4b.txt` | new | `d25509948c5c8e7b127bbc7cb124c5c0d5a3cdb1503336156dadc5022f7a9733` |
| `docs/drafts/item4_v1/item4c_fix1_logs/item4c.txt` | new | `653fff8a77630de55049ebf50156a7344b67280a7ba029c3a54b8293a048f48d` |
| `docs/drafts/item4_v1/item4c_fix1_logs/lane.sh.txt` | new | `5f46c7729d86b4e8c9fad528929f0aa76f4cdadc262ade913eeda89ec1902179` |
| `docs/drafts/item4_v1/item4c_fix1_logs/queue_nohup.txt` | new | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/item4_v1/item4c_fix1_logs/queue.sh.txt` | new | `e96d2847cbd33ba46f926398150f76aab2b60b3042990577b17504c3063631a3` |
| `docs/drafts/item4_v1/item4c_fix1_logs/queue.txt` | new | `a1fc73ba9f2f8d71718b267720e4aa62582e23bd041e7e2dd177a04bc9a8aabb` |
| `docs/drafts/item4_v1/item4c_fix1_logs/reach.txt` | new | `39c7d14a9e954de3a088e471cf846c67ab77be69af0b8833b32175ddb6961047` |
| `docs/drafts/item4_v1/item4c_fix1_logs/shmjail.sh.txt` | new | `79b30c6211178f84fca0b0afd11c2d4b2143f4f701db041c5b7c6b43345339f2` |
| `docs/drafts/item4_v1/item4c_fix1_logs/smoke_fixed.txt` | new | `de9396bd1ee166807506f1fdc7c642c64ea6de13d9aed232dab6386fdd5aea79` |
| `docs/drafts/item4_v1/item4c_fix1_logs/smoke_prefix_s12m.txt` | new | `80f95096294f9ae67d6bbcd5e088f84c85ce930e5d1ffc8a590d0b333b321371` |
| `docs/drafts/item4_v1/item4c_fix1_logs/smoke.py.txt` | new | `26a76e857d18cd050bfb02cd24f298762685705c5c698c2b2e58514e3955f76a` |
| `docs/drafts/item4_v1/item4c_fix1_logs/summary.txt` | new | `379338ad7adf246497b33aa7421f7d3a21a23416a866eac44c7b3c5300e7c70a` |
| `docs/drafts/item4_v1/item4c_fix1_logs/vmap_guard.txt` | new | `4492cfb21027d9df28fb08eb14de714e70acb65c608a984988114c769e1c10b6` |
| `docs/drafts/item4_v1/item4c_logs/benching.txt` | new | `896c2eb9d4dbe03cce029473318ad549b83a49cbaec57146a50466123f19e1a5` |
| `docs/drafts/item4_v1/item4c_logs/c1.txt` | new | `eba26b2bd93158c8564838ec31ed5155904532444535bff1e00c9ff12ddfdba3` |
| `docs/drafts/item4_v1/item4c_logs/c2.txt` | new | `766bff339ac2144296e4fd40f41e62a058730389a95ece40909f7e3dfbfe698b` |
| `docs/drafts/item4_v1/item4c_logs/ch14_land_seeded.txt` | new | `beae9c15aff335728d56ae1c67856ade557d80d0b305c04ff73be9582658fa1d` |
| `docs/drafts/item4_v1/item4c_logs/ch14_land.txt` | new | `44cbd68195a7ccab7056cbe8fcb247f3c3338fb186e7313d487d73ade0646b58` |
| `docs/drafts/item4_v1/item4c_logs/ch14_w1.txt` | new | `b865ef9113577b967f2bc6a9766e741d7382c526df376f01d40e18d3798c0373` |
| `docs/drafts/item4_v1/item4c_logs/ch14_w2.txt` | new | `72e620fa1ec91675067ae2dfd560c3e9e1db0b8fdce069ab6fb4bd7648e09d53` |
| `docs/drafts/item4_v1/item4c_logs/e2e_step3.txt` | new | `9cb51421d45c76b680e863516d8e85e3571600230e1b8b66bf215cbbd061ed30` |
| `docs/drafts/item4_v1/item4c_logs/e2e_wf_long.txt` | new | `49354b874580a1c272fd1aea3972eca12f9fb69dd669dbe6b4a834eb9ca0062a` |
| `docs/drafts/item4_v1/item4c_logs/e2e_wf.txt` | new | `dbcc79e1481194cb163c4f46a1e6f88f47ea1e832fc92e97c45fa2a9f8b7f67b` |
| `docs/drafts/item4_v1/item4c_logs/flag_bind.txt` | new | `fd3560fe12a64aedfa60895a000899fcde5778a1e35d065048a24265d0e0567c` |
| `docs/drafts/item4_v1/item4c_logs/item4b.txt` | new | `1e060796873adfc455dbe1c82f7db34de259b6ef838eb061251269e26282934b` |
| `docs/drafts/item4_v1/item4c_logs/item4c.txt` | new | `8275b0e5086e10ae5ca5e427c6771a816aa1a2b9d5487fcbd7afdb29f95a459f` |
| `docs/drafts/item4_v1/item4c_logs/lane.sh.txt` | new | `016c9209a8699868b1cfec58073d69492bba5ed009d3a698197b178bee00b041` |
| `docs/drafts/item4_v1/item4c_logs/ll6.txt` | new | `bd5e7c05a190df66d2892511129ced8fbccc1f928b277d7c09eb727e46f187ce` |
| `docs/drafts/item4_v1/item4c_logs/ll8.txt` | new | `7e13af1095fae73a71bbb2a60ed0f3cd51f7f50e904ebca2c506696893edf074` |
| `docs/drafts/item4_v1/item4c_logs/ll_fs.txt` | new | `2e46d074c926e70aee13f3c29d553442a5e5cf302cf1348c896a5360f160eabc` |
| `docs/drafts/item4_v1/item4c_logs/prng_enc.txt` | new | `88e1c511c5fce817d934c2a50b2ec5a93efbb635f265be78d50ce6083fe4a613` |
| `docs/drafts/item4_v1/item4c_logs/queue_nohup.txt` | new | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/item4_v1/item4c_logs/queue.sh.txt` | new | `ef2632af1ceed9f1e3472cf4b75138003c0b264477605f674da9d0303b2fc7b5` |
| `docs/drafts/item4_v1/item4c_logs/queue.txt` | new | `fe71437357b2edd7d7593294ec9196daa166502715bbeb450dff4e198ee7d548` |
| `docs/drafts/item4_v1/item4c_logs/reach.txt` | new | `4fcde25af9a2b6732fdc9d2cbaeec8538a68ee7135a31f6131752a14e6b48975` |
| `docs/drafts/item4_v1/item4c_logs/registry.txt` | new | `6f56ebe36ce97b2db94b8152bca5d4c88198e4e72385c22cc1cc6d152ac3ed74` |
| `docs/drafts/item4_v1/item4c_logs/selfplay_nn.txt` | new | `303fe7eff109cc3582893de959b395fcfbcd76863dd20b7e3b3bcf11f788f892` |
| `docs/drafts/item4_v1/item4c_logs/shmjail.sh.txt` | new | `79b30c6211178f84fca0b0afd11c2d4b2143f4f701db041c5b7c6b43345339f2` |
| `docs/drafts/item4_v1/item4c_logs/summary.txt` | new | `bfc051aba695a78d710a177f6fb0a7d3e99c74b73fc361aae7e4e46006d4bd60` |
| `docs/drafts/item4_v1/item4c_logs/vmap_guard.txt` | new | `ebd7841f2d176c7f4fd76dd237da8bf74efb51e0f06e6f5e04746c35651c2f1e` |
| `docs/drafts/item4_v1/item4c_logs/vote.txt` | new | `69e6a20d85fd5df7ffdad23012129d05862aebcbe7b2442407986667660df6d0` |
| `docs/drafts/item4_v1/item4c_logs/why_runner.txt` | new | `f0995f3afc2671067cabea3ded7dbc47a88116773c3758392864b749041924b9` |
| `docs/drafts/item4_v1/READY_ITEM4C_20261129.md` | new | `173926be5428a7421bddac4582cd5eef6d5e43278590057b54f5585628b00586` |
| `full_scoring_worker.py` | modified | `4de76488600446ec880c60c793d28e7858e781a74b91ab86078acf6921ca3c9c` |
| `generate_step3_scoring_jobs.py` | modified | `c8ac82ddafb8c7cf336c23d3ddbf0fe9ecb480973c7062c4b7ab830290871e72` |
| `meta_prediction_optimizer_anti_overfit.py` | modified | `3058fc0e0ab2f45a36f606bddffd93d1517eed3e931700826fc26e81f0b153e8` |
| `run_step3_full_scoring.sh` | modified | `c572afd3306da4e7f0fdacdb645fc133e949fc4912f7e3348909e8a73a95cee8` |
| `tests/test_item4b_input_binding.py` | modified | `f2e8039f63ff23c4660a9b3f70cec6a4ae63af06be1659f458189e1c9ea60f4a` |
| `tests/test_item4c_history_binding.py` | new | `50d969c536fe111c40e4c4859f3721778df557aa8aa86edf6cda58e07c808715` |
| `tests/test_item4_step2_reach.py` | modified | `d82cad337dd254443a6784b19f4164279f4981d96e50ac7b6cfb575cdb35a544` |
| `utils/step2_config.py` | modified | `bd1a20b8f3a5866e7ab66c6079eaf03f81c100ee4646a2792a9abfc7044ae86b` |
| `docs/drafts/item4_v1/READY_ITEM4C_FIX1_20261129.md` | new | this file (its own sha256 cannot be inside it) |
