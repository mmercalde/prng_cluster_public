# READY · Item 4c (with fix 1) ported onto main `d1dfa3f` · 2026-11-30

Team Alpha task agent s12p. Worktree `/mnt/scratch/tfm_worktrees/sub/20261130-060437-s12p_4cport` = main `d1dfa3f`
(grading link) + item 4c fix 1 from s12o (`/mnt/scratch/tfm_worktrees/sub/20261129-231417-s12o_item4cfix1`, base
`12751d0`). Nothing committed, pushed or launched. No pipeline, WATCHER, relay, rig, ssh or GPU
(`CUDA_VISIBLE_DEVICES=""` on every python command). Synthetic draws only. Main tree only read. Host `/dev/shm` never
written: each suite ran inside a private tmpfs mounted over `/dev/shm` in its own user and mount namespace
(`item4c_port_logs/shmjail.sh.txt`); host `/dev/shm` listing equal before and after.

## Prior record

### 1. Searches run

Scope `SC` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`, in this worktree (= `d1dfa3f`).

| # | Command | Scope |
|---|---|---|
| S1 | `/bin/grep -rniE -- "<p>"` for `item 4c`, `step3-binding\|step3_binding`, `record-training-input`, `compare.models child\|compare child`, `item4c_compare_failure\|STRICT` | SC |
| S2 | `ls logs/e2e_session/ \| grep -i "4c\|grading"`; read `OWNER_RULING_item4c_compare_failure_20261130.txt`, `OWNER_RULING_item4c_and_offon_20261129.txt` | main tree `logs/e2e_session/` (read only) |
| S3 | Read in full: s12o `READY_ITEM4C_FIX1_20261129.md`; `docs/TODO_CONSOLIDATED.md:36-41` | as named |
| S4 | `/bin/grep -rlE "<file stem>" --include='*.py' --include='*.sh' tests scripts` for each touched file (list of suites, §3) | `tests/`, `scripts/` |

### 2. Documents that decide, authorise, schedule or record the subject

- `docs/TODO_CONSOLIDATED.md:39`: item 4c "not landed; lands before the first counted `on` run"
  (`OWNER_RULING_item4c_and_offon_20261129.txt`).
- `docs/TODO_CONSOLIDATED.md:40`: "Strict at 4c landing (any failed child fails Step 5). Follow-up after 4c lands,
  option 2" (`OWNER_RULING_item4c_compare_failure_20261130.txt`, 2026-11-30 03:33: "keep strict for 4c's landing, then
  add option 2 as a small follow-up").
- `docs/TODO_CONSOLIDATED.md:41`: grading link LANDED; Step 5 `--record-training-input` defaults on (owner ruling
  2026-11-29 21:00); "Label-history hashing is item 4c".
- `docs/exchange/to_beta/X-GRADING-LINK_R2_ALPHA_REVIEW_REQUEST_code.md:100,137,146,263`: history hashing left to item 4c.
- `docs/exchange/from_beta/X-ITEM4-STEP2_R2_BETA_REVIEW.md:49` (via s12o READY §Prior record): source of 4c.
- s12o `READY_ITEM4C_FIX1_20261129.md` §1-§6: the fix being ported; §5 item 1 is the strict consequence the owner ruled on.
- S1 `step3-binding|step3_binding`: no hit in SC (the flag is 4c's, not landed).

### 3. Items this report raises

| Item | Label |
|---|---|
| Item 4c + fix 1 code and tests | ALREADY RECORDED (s12m READY_ITEM4C, s12o READY_ITEM4C_FIX1; TODO:39) |
| Strict compare-child failure under on | ALREADY RECORDED (TODO:40, owner ruling 2026-11-30 03:33); kept as is |
| Option 2 follow-up | ALREADY RECORDED (TODO:40); NOT built, by instruction |
| The port onto `d1dfa3f` and its one hand-resolved hunk | NEW |
| A compare child gets both `--step3-binding` and `--record-training-input` | NEW (checked here) |

No item changes a ruling.

### 4. Not searched

The host, ser8 archives, the private repository, project files not in the repository.

## 1. File list check

s12o `git status --porcelain --untracked-files=all`: 54 entries = 7 modified code/test files, 1 new test, 2 READY reports,
44 log files (29 in `item4c_logs/`, 15 in `item4c_fix1_logs/`). That equals READY_ITEM4C_FIX1 §6 (52 hashed rows +
`READY_ITEM4C_FIX1` itself + `tests/test_item4c_history_binding.py`, which §6 lists). The s12o sha256 of all eight
code/test files equal §6 (s12o lane log header, `item4c_fix1_logs/item4c.txt:2-9`, and my check before copying).
Full set used.

## 2. Port table

For each file: sha256 of `git show 12751d0:<f>` (base), this main `d1dfa3f` (ours), s12o (theirs).

| File | base = ours? | Action | Result sha256 | Hunks by hand |
|---|---|---|---|---|
| `full_scoring_worker.py` | yes | copied | `4de76488…` = s12o | none |
| `generate_step3_scoring_jobs.py` | yes | copied | `c8ac82dd…` = s12o | none |
| `run_step3_full_scoring.sh` | yes | copied | `c572afd3…` = s12o | none |
| `utils/step2_config.py` | yes | copied | `bd1a20b8…` = s12o | none |
| `tests/test_item4b_input_binding.py` | yes | copied | `f2e8039f…` = s12o | none |
| `tests/test_item4c_history_binding.py` | new (absent in both) | copied | `50d969c5…` = s12o | none |
| `meta_prediction_optimizer_anti_overfit.py` | no (`8cff3662…` vs `3b1aec03…`; grading link d1dfa3f) | `git merge-file` | `e4e14a80…` | **1** (below) |
| `tests/test_item4_step2_reach.py` | no (`e175144b…` vs `54acd3c4…`; grading link d1dfa3f) | `git merge-file` | `726145fc…` | none (clean) |
| 46 docs files (2 READY + 44 logs) | new | copied | all = s12o | none |

Every copied file: sha256 equal to the s12o file (52/52 checked after copy).

**Hand-resolved hunk (one).** `meta_prediction_optimizer_anti_overfit.py:308-320`, in `_s88_run_compare_models`.
Both sides inserted lines right after `cmd.extend(["--step2-apply", "on", …])` (`:310`): ours (grading fix 5/6) the
`--record-training-input` pass-on at column 8, outside the `on` block; theirs (4c fix 1 B2) the `--step3-binding`
pass-on at column 12, inside the `on` block. No design choice: the two are independent additions to `cmd`. Resolution:
theirs first, inside the block (`:311-313`), one blank line (`:314`), then ours unchanged (`:315-320`). The raw
conflict and the check are in `item4c_port_logs/merge_record.txt`: the merged file's change lines against base equal
the union of both sides' change lines, plus that one blank line.

Hunks merged automatically (anchors in the merged file): 4c strict child-fail check `:360-369` (returns 1 at `:368`);
`_item4_step2_check(…, step3_binding=None)` `:3318-3343`; `--step3-binding` argparse `:3481-3484`; call `:3502-3503`;
args dict `'step3_binding'` `:3555`, beside the grading link's `'record_training_input'` `:3551`.
`tests/test_item4_step2_reach.py`: grading's `dc.pop("training_input", None)` `:669` and 4c's `write_step3_record`
`:715-727`, call `:1112`; disjoint, no conflict.

**Both Step 5 changes survive, and a compare child gets both:**
- Probe (`item4c_port_logs/probe_both_flags.py.txt`, real parent `main()` with `--compare-models`, row checks stubbed,
  children recorded not run): `on` + default → all 4 children carry `--step3-binding REC.json` and
  `--record-training-input on`; `on` + `--record-training-input off` → `REC.json` and `off`; `on` without a binding →
  no `--step3-binding`, `on`; `off` → no `--step3-binding`, `on`. PROBE PASS (`probe_port.txt`). Control on pristine
  `d1dfa3f`: PROBE FAIL (argparse rejects `--step3-binding`, rc 2) (`probe_pristine_d1dfa3f.txt`).
- Real child (`item4c_keep.txt`, `compare_child_both_flags.txt`): item 4c G2 with `--keep`; the lightgbm compare child
  ran for real on the merged code with `--step2-apply on`, `--step3-binding` and `--record-training-input`, rc 0, and
  its sidecar holds both `data_context.step2` 4c keys (`rows_train_history_sha256`, `rows_holdout_history_sha256`,
  `step3_aggregate_sha256`, `step3_binding_record`) and the grading link's `data_context.training_input`
  (`file_sha256` = the aggregate sha256, rows 40). The refuse case: child rc 1, no sidecar.
- Strict rule kept as ruled: `:360-369` unchanged from s12o; gate `G2.compare_refused_child_fails_parent` green.
  Option 2 not built.

## 3. Runs

Each suite in its own fresh clone `/home/michael/agent_lanes_20261130/s12p/lanes/<name>` at `d1dfa3f` + this
worktree's non-doc changed/new files, own `TMPDIR` `/home/michael/agent_lanes_20261130/s12p/tmp/<name>`; at most 3
lanes (xargs -P 3), longest first; a lane starts only with MemAvailable ≥ 4 GiB and `/`, `/mnt/scratch` ≥ 5 GB free
(`queue.txt`: 17-18 GiB available at every start). SIGINT reset to default before each suite (`sigdfl.py.txt`; every
log shows `SigIgn …1001000`, bit 0x2 clear). Every lane log header lists the sha256 of the eight code/test files it
ran; all equal the landing list. Logs: `docs/drafts/item4_v1/item4c_port_logs/<name>.txt`.

**How the extra suites were found:** S4 grep of `tests/` and `scripts/` for each touched file's stem. Runnable suites hit:
the required ones plus `test_ch14_diag_land_defaults`, `test_selfplay_nn`, `test_ll8_attribution_cycle`,
`test_why_report_runner`, `test_ll6_inference_bundle`, `test_ch14_diag_wave1/2`, `test_ll_feature_settings`,
`test_e2e_vote_harness`, `test_flag_model_binding`, `test_benching_switch`, `test_registry_ll_register`,
`test_prng_encoding` (the same set s12m ran for 4c). Not run: `e2e_walk_forward_selftest.py` (lead's, by
instruction); `tests/phase6/wall_ab_gate.py` (real GPU and rigs; its header A6 "real GPU", B4 multi-rig); helper
modules that are not suites (`e2e_step3_harness`, `e2e_step5_*`, `e2e_pipeline_caps`, `e2e_walk_forward`,
`e2e_build_run_copy`, `e2e_miss_report`, `ll_step3_runner`, `*_mutants.py` drivers — run through their suites).

| Suite | Gates | Mutants | rc | Time | Log |
|---|---|---|---|---|---|
| `tests/test_item4c_history_binding.py --baseline-rev d1dfa3f --prefix-src <s12m worktree>` | 47/47; red-on-base/prefix 33/33 (B. at `d1dfa3f`, R. at s12m) | 35/35 | 0 | 773 s | `item4c.txt` |
| same, `--only-gates --keep` (for the child sidecar above) | 41/41 | — | 0 | 152 s | `item4c_keep.txt` |
| `tests/test_item4b_input_binding.py` | 34/34 | 30/30 | 0 | 359 s | `item4b.txt` |
| `tests/test_item4_step2_reach.py` | 80/80 | (CM_* in gates, all KILLED) | 0 | 237 s | `reach.txt` |
| `tests/test_step2_worker_c2.py` | 10/10 | 10/10 | 0 | 1 s | `c2.txt` |
| `tests/test_step2_launcher_c1.py` | 18/18 | 14/14 | 0 | 54 s | `c1.txt` |
| `scripts/diagnostics/e2e_step3_selftest.py` | 18/18 | — | 0 | 94 s | `e2e_step3.txt` |
| `tests/test_grading_link.py` | 62/62 | — | 0 | 302 s | `gl_gates.txt` |
| `tests/test_grading_link.py --mutants` (all) | — | 85/85 KILLED | 0 | 1730 s | `gl_mutants.txt` |
| `tests/test_grading_code_gates.py --out data/s12p/codegates` | 13/13 PASS, "ALL PASS" | 13/13 KILLED | 0 | 33 s | `codegates.txt` |
| `tests/test_step5_old_vmap_guard.py` (pytest) | 33 passed | — | 0 | 162 s | `vmap_guard.txt` |
| `tests/test_ch14_diag_land_defaults.py` (seeded negative control, as s12m) | 87/87 | 9/9 | 0 | 1834 s | `ch14_land_seeded.txt` |
| `tests/test_selfplay_nn.py all` | 46/46 | 59/59 | 0 | 862 s | `selfplay_nn.txt` |
| `tests/test_ll8_attribution_cycle.py` | 30/30 | 23/23 | 0 | 461 s | `ll8.txt` |
| `tests/test_why_report_runner.py` | 35/35 | 11/11 | 0 | 204 s | `why_runner.txt` |
| `tests/test_ll6_inference_bundle.py` | 14/14 | 13/13 | 0 | 224 s | `ll6.txt` |
| `tests/test_ch14_diag_wave1.py` (pytest) | 37 passed | — | 0 | 126 s | `ch14_w1.txt` |
| `tests/test_ch14_diag_wave2.py` (pytest) | 37 passed | — | 0 | 24 s | `ch14_w2.txt` |
| `tests/test_ll_feature_settings.py` | 51/51 | 15/15 | 0 | 81 s | `ll_fs.txt` |
| `tests/test_e2e_vote_harness.py` | 15/15 | 17/17 | 0 | 135 s | `vote.txt` |
| `tests/test_flag_model_binding.py` (pytest) | 60 passed | — | 0 | 52 s | `flag_bind.txt` |
| `tests/test_benching_switch.py` (pytest) | 30 passed | — | 0 | 16 s | `benching.txt` |
| `tests/test_registry_ll_register.py` | 9/9 | — | 0 | 2 s | `registry.txt` |
| `tests/test_prng_encoding.py` | 8/8 | — | 0 | 1 s | `prng_enc.txt` |

24 suite runs (23 suites + the `--keep` rerun), all rc 0. Plus the probe (port PASS, pristine control FAIL as expected).
Queue record: `queue.txt`, `summary.txt`, `queue_list.txt`, `queue.sh.txt`, `lane.sh.txt`.

Notes on the runs:
- `item4c` with `--baseline-rev d1dfa3f`, not the suite default `12751d0` (`tests/test_item4c_history_binding.py:70`):
  the B. rows (red on base) then use the real pre-port base. P0 passed at `d1dfa3f` ("item 4b present, no
  --train-history-sha256"). The R. rows use the s12m worktree (`/home/michael/tfm_worktrees/sub/20261129-200945-s12m_item4c`)
  as s12o did; `P1.prefix_src_is_4c_without_fix1` passed.
- `ch14_land` ran only in its seeded form (`data/s12p_negctl/seed.txt`, mtime −1 h), as s12m's 87/87 run; s12m
  READY_ITEM4C:196-201 records why the unseeded first run reds one BOUNDARY gate.
- `vote.txt` shows "Model loading failed: No CUDA GPUs are available" in a child; the suite is 15/15, 17/17, rc 0
  (CPU only by rule).

Checks after the queue: host `/dev/shm` listing equal before/after; main tree `git status` equal before/after (4
untracked `docs/exchange/` files from other sessions, present before); live `optuna_studies/` listing equal; this
worktree has no `data/` and no `.py` under any `data/`; item4c `Z.*` gates (worktree status, `/dev/shm/prng`, no `.py`
under `data/`) passed in its clone. Lane clones with their `data/` stay under `/home/michael/agent_lanes_20261130/s12p/`.

## 4. Red

Nothing red. No pristine or s12o comparison runs were needed.

## 5. Not closed, stated plainly

1. Strict as ruled: under `on`, any failed compare child (CatBoost without CUDA included, s12o READY §5.1) fails Step 5
   compare. Option 2 is recorded at `TODO_CONSOLIDATED.md:40` and not built.
2. The compare gates and the probe run the lightgbm child for real; the flags reaching neural_net, xgboost and catboost
   are checked on their command lines only.
3. s12o §5 items 2-4 carry over unchanged.
4. The walk-forward self-test and the full suite list are the lead's fresh-copy proof; not run here.

## 6. Landing list (vs `d1dfa3f`)

Owner-by-hand set (memory note `owner_land`): none of these files is in it. Docs from s12m/s12o are byte-equal to the
s12o worktree. 94 entries + this file.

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
| `docs/drafts/item4_v1/item4c_port_logs/benching.txt` | new | `f738e5e3f8aa15a96a1d720ae450925c016acb2f988383934c879e16608fe4e3` |
| `docs/drafts/item4_v1/item4c_port_logs/c1.txt` | new | `94497dbb0106d93d52b8dd1917ec9db6381ebf27d9e5d969e9874ca388ab7dcd` |
| `docs/drafts/item4_v1/item4c_port_logs/c2.txt` | new | `53bf0eac748c93a2faeebe3d98a9f0e3633fcd9a5dc0cc9a0506fd1cc14720a6` |
| `docs/drafts/item4_v1/item4c_port_logs/ch14_land_seeded.txt` | new | `4888cf618ff6e5293e104e17e0eac6a337d1175984a03919e6e77cc7c1b79287` |
| `docs/drafts/item4_v1/item4c_port_logs/ch14_w1.txt` | new | `bee371049728d90bd499f2800e82bf898c237fd4aad3b9f8fed936f6cd946179` |
| `docs/drafts/item4_v1/item4c_port_logs/ch14_w2.txt` | new | `492aaa178ca9090e7cc5599e7156dcfc09867eaf494dacf0df064f1594046f53` |
| `docs/drafts/item4_v1/item4c_port_logs/codegates.txt` | new | `264e41fee2ac8b16362aae98934fb175d9f3527698525752aaf96669fe6b7a7c` |
| `docs/drafts/item4_v1/item4c_port_logs/compare_child_both_flags.txt` | new | `bc1cfbd08944296b0c27c1ce30198b1df13e607c77c339b6c262654502978734` |
| `docs/drafts/item4_v1/item4c_port_logs/e2e_step3.txt` | new | `50b8026e53bd718f61111a2fafea46826bbc87cbd83fea106527d214bfd60f0e` |
| `docs/drafts/item4_v1/item4c_port_logs/FILES.txt` | new | `2c45d1d3999390a3c03273ae8f7eca6ba4c128ba5b9020fd6f5cd00fb85d6abb` |
| `docs/drafts/item4_v1/item4c_port_logs/flag_bind.txt` | new | `461aa68cc021e5e73422c6e54e96312e9340edb443a481547d13098409afcf73` |
| `docs/drafts/item4_v1/item4c_port_logs/gl_gates.txt` | new | `3f962b7065eda7a1ac3107d38c4b2862bf79f6a88334fce19b3979dc04385e66` |
| `docs/drafts/item4_v1/item4c_port_logs/gl_mutants.txt` | new | `cfda6832466efd5f69ae68579bdaf02ba26a3f56b3bd9445cb73236cf2c08313` |
| `docs/drafts/item4_v1/item4c_port_logs/item4b.txt` | new | `b088fdf267a713b2e2f3883cd53b8542d424c05330c728aab27727e04d8898dd` |
| `docs/drafts/item4_v1/item4c_port_logs/item4c_keep.txt` | new | `94e145aaf80c280d2475902dc67e90bdcdaa9d9baf1b23864ee7d040eedb930f` |
| `docs/drafts/item4_v1/item4c_port_logs/item4c.txt` | new | `d2d68f4320747d1a4507aa370ee54312af344c69058f7874a461d6600360d0cd` |
| `docs/drafts/item4_v1/item4c_port_logs/lane.sh.txt` | new | `c0bb5345acd414b1b6a91fa153a3ba0ab0d83cbcf510f205f998360acf3b0d08` |
| `docs/drafts/item4_v1/item4c_port_logs/live_optuna_before.txt` | new | `c48ddc5840500f6d6e42217f344ae596347c75748d3f4ced3c43447c8cf11ecb` |
| `docs/drafts/item4_v1/item4c_port_logs/ll6.txt` | new | `5a0632eeb29dcc271e8feb6023f075d79e00d4297530b9b9eadfbcbab192959d` |
| `docs/drafts/item4_v1/item4c_port_logs/ll8.txt` | new | `0ce51502fcdd965673c5beccca7570cac7727942277d095eeb16e4a9ff7e676a` |
| `docs/drafts/item4_v1/item4c_port_logs/ll_fs.txt` | new | `643696f7286fb6ab8717216cbe068371b329e48f6c3ff403347da693056cc597` |
| `docs/drafts/item4_v1/item4c_port_logs/main_status_before.txt` | new | `dd12a49151599e7e6fd8f1ea609e534b1eaea17a9b84d9ab0415018c8c89661e` |
| `docs/drafts/item4_v1/item4c_port_logs/merge_record.txt` | new | `c46144bae281470af988e2d8e290e1d9b4bcde99af180bed00f49cced1be4691` |
| `docs/drafts/item4_v1/item4c_port_logs/prng_enc.txt` | new | `aa27d449af950ba708b3e8f5dd77750bd3126b47770b03e51bc7f4b629d01044` |
| `docs/drafts/item4_v1/item4c_port_logs/probe_both_flags.py.txt` | new | `dac9ae0f8cbcb027424edaeb43eba6701ccb61e56dbe78879ecf579582860968` |
| `docs/drafts/item4_v1/item4c_port_logs/probe_port.txt` | new | `89b55b6c1edf78f1dada84dfacc96466076ea4d501f5de4a34c838adaf41201c` |
| `docs/drafts/item4_v1/item4c_port_logs/probe_pristine_d1dfa3f.txt` | new | `13c41601239a8188dc575c4f6812fb832fb9f54edeaa2011901ba1ff5fa03f37` |
| `docs/drafts/item4_v1/item4c_port_logs/queue_list.txt` | new | `1e10f3e9fe6f4e97afb8ce1a13728b4e0ee8325ecc6f64972fdb1c8f32c8f58e` |
| `docs/drafts/item4_v1/item4c_port_logs/queue_nohup.txt` | new | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/item4_v1/item4c_port_logs/queue.sh.txt` | new | `a879b27d41dd29026cd6da413e7bf2fec97a18840ed892e4c293834861744707` |
| `docs/drafts/item4_v1/item4c_port_logs/queue.txt` | new | `d1e1e8aa719c7419781ec95a7af4dbb267a5b7fb350234b65121c4c3ad0422a5` |
| `docs/drafts/item4_v1/item4c_port_logs/reach.txt` | new | `5d692034a70a7414898fa9778b638d021adab0305a1ce85d9dd2bf8c0b91f070` |
| `docs/drafts/item4_v1/item4c_port_logs/registry.txt` | new | `cfbf4ce2cc0ae685bebabd5ccfc8a55e7040b55a96f6c8b4079c85fa1c14161a` |
| `docs/drafts/item4_v1/item4c_port_logs/selfplay_nn.txt` | new | `93495e596454917c62822e0303b8404a11a3c3dbdcd196d9c8bab44a9211e34d` |
| `docs/drafts/item4_v1/item4c_port_logs/shmjail.sh.txt` | new | `79b30c6211178f84fca0b0afd11c2d4b2143f4f701db041c5b7c6b43345339f2` |
| `docs/drafts/item4_v1/item4c_port_logs/sigdfl.py.txt` | new | `1523ad4acbe9e1778f33cf3fb85c547e8d4042e280f5156843c278576516cec2` |
| `docs/drafts/item4_v1/item4c_port_logs/summary.txt` | new | `98ffc0899f3e2ab5bad899c3f693201c7de9765915d402c9ae6d4de26e69143c` |
| `docs/drafts/item4_v1/item4c_port_logs/vmap_guard.txt` | new | `cc1c3c9ab7dfa68eedcf0cd794a27886284753868700eb099de0dbc9c594db10` |
| `docs/drafts/item4_v1/item4c_port_logs/vote.txt` | new | `13befb65c32e1b75d3278ddd9b3a1952a57f1144068645248ff81242af6eb3cf` |
| `docs/drafts/item4_v1/item4c_port_logs/why_runner.txt` | new | `7729fcc84cf86d1b9bca51494b7f4412e1c6f158aa5d800df71de317a8483d2a` |
| `docs/drafts/item4_v1/READY_ITEM4C_20261129.md` | new | `173926be5428a7421bddac4582cd5eef6d5e43278590057b54f5585628b00586` |
| `docs/drafts/item4_v1/READY_ITEM4C_FIX1_20261129.md` | new | `071cc18f5f94dab5a78d00e907f866f6b58e5a3b24149953657d30764a5eeaa9` |
| `full_scoring_worker.py` | modified | `4de76488600446ec880c60c793d28e7858e781a74b91ab86078acf6921ca3c9c` |
| `generate_step3_scoring_jobs.py` | modified | `c8ac82ddafb8c7cf336c23d3ddbf0fe9ecb480973c7062c4b7ab830290871e72` |
| `meta_prediction_optimizer_anti_overfit.py` | modified | `e4e14a809178aab7db09fd4aa7888417c5afbe609a0dd0378061748b0a779d70` |
| `run_step3_full_scoring.sh` | modified | `c572afd3306da4e7f0fdacdb645fc133e949fc4912f7e3348909e8a73a95cee8` |
| `tests/test_item4b_input_binding.py` | modified | `f2e8039f63ff23c4660a9b3f70cec6a4ae63af06be1659f458189e1c9ea60f4a` |
| `tests/test_item4c_history_binding.py` | new | `50d969c536fe111c40e4c4859f3721778df557aa8aa86edf6cda58e07c808715` |
| `tests/test_item4_step2_reach.py` | modified | `726145fccae4585b02a88d531c2feefbe338a6d4c414b5b037942d97700ebd0b` |
| `utils/step2_config.py` | modified | `bd1a20b8f3a5866e7ab66c6079eaf03f81c100ee4646a2792a9abfc7044ae86b` |
| `docs/drafts/item4_v1/READY_ITEM4C_PORT_20261130.md` | new | this file (its own sha256 cannot be inside it) |

FILES.txt-style list (also `item4c_port_logs/FILES.txt`):

```
docs/drafts/item4_v1/item4c_fix1_logs/c1.txt
docs/drafts/item4_v1/item4c_fix1_logs/e2e_step3.txt
docs/drafts/item4_v1/item4c_fix1_logs/item4b.txt
docs/drafts/item4_v1/item4c_fix1_logs/item4c.txt
docs/drafts/item4_v1/item4c_fix1_logs/lane.sh.txt
docs/drafts/item4_v1/item4c_fix1_logs/queue_nohup.txt
docs/drafts/item4_v1/item4c_fix1_logs/queue.sh.txt
docs/drafts/item4_v1/item4c_fix1_logs/queue.txt
docs/drafts/item4_v1/item4c_fix1_logs/reach.txt
docs/drafts/item4_v1/item4c_fix1_logs/shmjail.sh.txt
docs/drafts/item4_v1/item4c_fix1_logs/smoke_fixed.txt
docs/drafts/item4_v1/item4c_fix1_logs/smoke_prefix_s12m.txt
docs/drafts/item4_v1/item4c_fix1_logs/smoke.py.txt
docs/drafts/item4_v1/item4c_fix1_logs/summary.txt
docs/drafts/item4_v1/item4c_fix1_logs/vmap_guard.txt
docs/drafts/item4_v1/item4c_logs/benching.txt
docs/drafts/item4_v1/item4c_logs/c1.txt
docs/drafts/item4_v1/item4c_logs/c2.txt
docs/drafts/item4_v1/item4c_logs/ch14_land_seeded.txt
docs/drafts/item4_v1/item4c_logs/ch14_land.txt
docs/drafts/item4_v1/item4c_logs/ch14_w1.txt
docs/drafts/item4_v1/item4c_logs/ch14_w2.txt
docs/drafts/item4_v1/item4c_logs/e2e_step3.txt
docs/drafts/item4_v1/item4c_logs/e2e_wf_long.txt
docs/drafts/item4_v1/item4c_logs/e2e_wf.txt
docs/drafts/item4_v1/item4c_logs/flag_bind.txt
docs/drafts/item4_v1/item4c_logs/item4b.txt
docs/drafts/item4_v1/item4c_logs/item4c.txt
docs/drafts/item4_v1/item4c_logs/lane.sh.txt
docs/drafts/item4_v1/item4c_logs/ll6.txt
docs/drafts/item4_v1/item4c_logs/ll8.txt
docs/drafts/item4_v1/item4c_logs/ll_fs.txt
docs/drafts/item4_v1/item4c_logs/prng_enc.txt
docs/drafts/item4_v1/item4c_logs/queue_nohup.txt
docs/drafts/item4_v1/item4c_logs/queue.sh.txt
docs/drafts/item4_v1/item4c_logs/queue.txt
docs/drafts/item4_v1/item4c_logs/reach.txt
docs/drafts/item4_v1/item4c_logs/registry.txt
docs/drafts/item4_v1/item4c_logs/selfplay_nn.txt
docs/drafts/item4_v1/item4c_logs/shmjail.sh.txt
docs/drafts/item4_v1/item4c_logs/summary.txt
docs/drafts/item4_v1/item4c_logs/vmap_guard.txt
docs/drafts/item4_v1/item4c_logs/vote.txt
docs/drafts/item4_v1/item4c_logs/why_runner.txt
docs/drafts/item4_v1/item4c_port_logs/benching.txt
docs/drafts/item4_v1/item4c_port_logs/c1.txt
docs/drafts/item4_v1/item4c_port_logs/c2.txt
docs/drafts/item4_v1/item4c_port_logs/ch14_land_seeded.txt
docs/drafts/item4_v1/item4c_port_logs/ch14_w1.txt
docs/drafts/item4_v1/item4c_port_logs/ch14_w2.txt
docs/drafts/item4_v1/item4c_port_logs/codegates.txt
docs/drafts/item4_v1/item4c_port_logs/compare_child_both_flags.txt
docs/drafts/item4_v1/item4c_port_logs/e2e_step3.txt
docs/drafts/item4_v1/item4c_port_logs/FILES.txt
docs/drafts/item4_v1/item4c_port_logs/flag_bind.txt
docs/drafts/item4_v1/item4c_port_logs/gl_gates.txt
docs/drafts/item4_v1/item4c_port_logs/gl_mutants.txt
docs/drafts/item4_v1/item4c_port_logs/item4b.txt
docs/drafts/item4_v1/item4c_port_logs/item4c_keep.txt
docs/drafts/item4_v1/item4c_port_logs/item4c.txt
docs/drafts/item4_v1/item4c_port_logs/lane.sh.txt
docs/drafts/item4_v1/item4c_port_logs/live_optuna_before.txt
docs/drafts/item4_v1/item4c_port_logs/ll6.txt
docs/drafts/item4_v1/item4c_port_logs/ll8.txt
docs/drafts/item4_v1/item4c_port_logs/ll_fs.txt
docs/drafts/item4_v1/item4c_port_logs/main_status_before.txt
docs/drafts/item4_v1/item4c_port_logs/merge_record.txt
docs/drafts/item4_v1/item4c_port_logs/prng_enc.txt
docs/drafts/item4_v1/item4c_port_logs/probe_both_flags.py.txt
docs/drafts/item4_v1/item4c_port_logs/probe_port.txt
docs/drafts/item4_v1/item4c_port_logs/probe_pristine_d1dfa3f.txt
docs/drafts/item4_v1/item4c_port_logs/queue_list.txt
docs/drafts/item4_v1/item4c_port_logs/queue_nohup.txt
docs/drafts/item4_v1/item4c_port_logs/queue.sh.txt
docs/drafts/item4_v1/item4c_port_logs/queue.txt
docs/drafts/item4_v1/item4c_port_logs/reach.txt
docs/drafts/item4_v1/item4c_port_logs/registry.txt
docs/drafts/item4_v1/item4c_port_logs/selfplay_nn.txt
docs/drafts/item4_v1/item4c_port_logs/shmjail.sh.txt
docs/drafts/item4_v1/item4c_port_logs/sigdfl.py.txt
docs/drafts/item4_v1/item4c_port_logs/summary.txt
docs/drafts/item4_v1/item4c_port_logs/vmap_guard.txt
docs/drafts/item4_v1/item4c_port_logs/vote.txt
docs/drafts/item4_v1/item4c_port_logs/why_runner.txt
docs/drafts/item4_v1/READY_ITEM4C_20261129.md
docs/drafts/item4_v1/READY_ITEM4C_FIX1_20261129.md
docs/drafts/item4_v1/READY_ITEM4C_PORT_20261130.md
full_scoring_worker.py
generate_step3_scoring_jobs.py
meta_prediction_optimizer_anti_overfit.py
run_step3_full_scoring.sh
tests/test_item4b_input_binding.py
tests/test_item4c_history_binding.py
tests/test_item4_step2_reach.py
utils/step2_config.py
```
