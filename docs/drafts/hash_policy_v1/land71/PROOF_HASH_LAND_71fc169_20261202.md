# PROOF: hash-policy landing patch on 71fc169, fresh-copy A/B (s70p, 2026-12-02/03)

Agent s70p (proof). No code changed. Lane A = `71fc169` + `HASH_LAND_ON_71fc169_20261202.patch`.
Lane B = clean `71fc169`. The full s60p/s68p suite list ran in both lanes, side by side, CPU only.

## Prior record

### 1. Searches run

In this worktree (HEAD `71fc169`), with `/bin/grep` (the shell `grep` skips git-ignored files):

```
SC="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md"
for P in "HASH_POLICY|hash.polic" "step5_identity|checkpoint_sha256|_CheckpointIdentityRefusal" \
         "HASH_R2|HASH_R3|HASH_R4|r4fix|HASH_LAND" "PROOF_STEP23_AND_HASH|PROOF_FIXUP_RERUN|PROOF_HASH_LAND" \
         "test_registry_ll_register|A-LL-ARGV" "test_pwc_backup_stage3|G-MINER-SUBTREE"; do
  /bin/grep -l -i -E -- "$P" $SC; /bin/grep -rl -i -E -- "$P" docs/exchange; done
/bin/grep -n -i -E "hash|C4|prediction_generator" docs/TODO_CONSOLIDATED.md
/bin/grep -n -i -A14 "Pre-existing reds" docs/exchange/to_beta/X-HASH-POLICY_R1_ALPHA_REVIEW_REQUEST_code.md
/bin/grep -n -i "HASH" docs/exchange/LEDGER.md
ls ~/distributed_prng_analysis/logs/e2e_session/ | /bin/grep -i -E "hash|step23|headpin"     # read only
find ~/.local/state/api-agents/worktrees /mnt/scratch/tfm_worktrees -name 'PROOF_*20261202*.md'
```

Read this session: `CLAUDE.md`, `AGENTS.md` §1; the R2, R3 and R4 READY reports (s64f, s67f, s69f);
s60p `PROOF_STEP23_AND_HASH_20261202.md` §2-4 and its `evidence_s60p/` (`lane.sh`, `lane_d.sh`, job lists,
`drive2.sh`, guards); s62p `PROOF_FIXUP_RERUN_20261202.md`; the unfinished s68p attempt at this same task
(`…/20261202-224307-s68p_hashland71proof/docs/drafts/hash_policy_v1/land71/PROOF_HASH_LAND_71fc169_20261202.md`,
table empty; its `/mnt/scratch/s68p_lanes/tools/jobs.tsv`, `run_job.sh`, `schedule.sh`, `split_patch.py`; no
s68p process was running); the owner rulings `OWNER_RULING_hash_chain_and_headpin_land_20261202.txt`
(sha256 `d285257e…1672407`), `OWNER_RULING_file_hash_policy_20261202.txt`,
`OWNER_RULING_land_step23_and_hash_fixpass_20261202.txt` (main tree, read only).

### 2. Documents that decide, authorise, schedule or record the subject

| Subject | Where |
|---|---|
| Landing authorised if verified: "Yes, if you have verified the wo rk I authorize you to land"; the verification asked = fresh-copy rerun at 71fc169 with and without the hash patches | `logs/e2e_session/OWNER_RULING_hash_chain_and_headpin_land_20261202.txt` (main tree) |
| File hashes are policy | `OWNER_RULING_file_hash_policy_20261202.txt` |
| The hash fix pass (Q10/Finding 2, Q13, Q14, Finding 3) | `OWNER_RULING_land_step23_and_hash_fixpass_20261202.txt`; Beta `docs/exchange/from_beta/X-HASH-POLICY_R1_BETA_REVIEW.md`; LEDGER row X-HASH-POLICY R1 (`docs/exchange/LEDGER.md:107`) |
| The five patches and what each fixes | s58h READY (combined), s62f READY (fixup), s64f/s67f/s69f READY (R2/R3/R4), all outside the repo |
| The suite list and invocation forms | s60p §2 + `evidence_s60p/`; s68p `jobs.tsv` (same list, two-clone form) |
| Pre-existing reds P1-P6 | `docs/exchange/to_beta/X-HASH-POLICY_R1_ALPHA_REVIEW_REQUEST_code.md:189-196`; s60p §4 |
| P4 root `test_prediction_generator.py` 12 failures | `docs/TODO_CONSOLIDATED.md:48` |
| C4 (Step 6 re-reads after the check) open, not touched | `docs/TODO_CONSOLIDATED.md:51` |
| HEAD-pin of the item4c and Step 2-3 tests to `d6b4235` (s65t) | landed by the owner as `abb7bc2` at 03:13 on 2026-12-03, during this run (git log, main tree) |

### 3. Labels

| Item | Label |
|---|---|
| Apply table on 71fc169; the landing patch, its file list and sha256 | NEW (measurement) |
| Fixup's `tests/test_why_report_flags.py` part already in 71fc169 | NEW as a landing-status fact (same finding as unfinished s68p); the change is ALREADY RECORDED (s62f READY, s62p) |
| A/B results, differences and failures | NEW (measurement) |
| P1, P2, P3, P4, P5, P6 | ALREADY RECORDED (request :189-196) — confirmed below |
| i4c 6 S.RD rows and st23_build `test_b16_unchanged_against_head` red at 71fc169 (HEAD-relative baseline) | NEW as a measurement at 71fc169; the fix is ALREADY RECORDED and landed (`abb7bc2`, s65t, owner ruling above) |
| Proof-layout artifacts (i6 workspace overlay, benching basetemp) | NEW (run mechanics, not code findings); benching basetemp ALREADY RECORDED as s60p deviation 2 |
| Changes a ruling | none |

### 4. Not searched

The host beyond the named reads; ser8 archives; the private repository; project files outside the repo;
the rigs. `docs/drafts/` only for the named reports. GPU/OpenCL paths were not run (CPU only).

---

## 0. Scope and rules kept

- No commit, push, pipeline, GPU or rig job, ssh, relay. No code changed. Nothing written in
  `~/distributed_prng_analysis`, `~/skipsw_run_*`, `/dev/shm/prng` or `~/miner_staging` (guards, §6).
- Work only in this worktree and `/mnt/scratch/s70p_lanes/`. Env: the user's normal env + `~/venvs/torch`;
  the runner sets only `CUDA_VISIBLE_DEVICES=""` and a per-job `TMPDIR`; SIGINT reset to default before each
  suite. One suite at a time per clone. nohup for every long run.
- These are plumbing results. Nothing here measures TFM's hit rate. No verdict about TFM.
- Evidence: `docs/drafts/hash_policy_v1/land71/evidence_s70p/` (tools, job lists, CHAIN, TIMES, RESULTS,
  SUMMARY, all 178 log sha256 in `LOG_SHA256SUMS.txt`, guards, and copies of every red or rerun log in
  `logs/`). All logs: `/mnt/scratch/s70p_lanes/logs/` (382 MB).

## 1. STEP 1 — the landing patch

Main tree HEAD at start: `71fc1693b0d5a53b63d2d74597e8355b3a36f803`, clean. Build clone:
`git clone --shared` at `71fc169`, clean (`evidence_s70p/build_apply.txt`). sha256 checked before use:

| # | Patch | sha256 (full in build_apply.txt) | Files |
|---|---|---|---|
| p1 | `HASH_POLICY_COMBINED_20261202.patch` (s58h) | `3c9dacca69d6…c76eedcf` | 16 |
| p2 | `PROOF_FIXUP_R1_R2_20261202.patch` (s62f) | `19528ea402b6…0ba3b6ab` | 2 |
| p3 | `HASH_R2_FIX_20261202.patch` (s64f) | `288094103b94…272e4abc` | 5 |
| p4 | `HASH_R3_FIX_20261202.patch` (s67f) | `54a2e734bc2b…d7a6aeecea` | 5 |
| p5 | `HASH_R4_FIX_20261202.patch` (s69f) | `efdd62872712…6eeea7b7a` | 4 |

Method (`evidence_s70p/tools/build.sh`): each patch split per file; in order, on the build state so far,
`git apply --check` then `git apply --reverse --check`. Forward OK → applied (`-v`). Reverse OK only →
already landed, skipped. Neither → stop. A second pass checked every per-file piece against clean
`71fc169` (`setup.txt`, `clean71|…` lines).

| Patch | File | Hunks | On the build state | On clean 71fc169 (fwd / rev) | Action |
|---|---|---|---|---|---|
| p1 | all 16 files | 67 | FWD-OK | FWD-OK / no | applied |
| p2 | `tests/test_ll6_inference_bundle.py` | 3 | FWD-OK | FWD-OK / no | applied |
| p2 | `tests/test_why_report_flags.py` | 2 | **REV-OK** | no / **REV-OK** | **already landed in 71fc169, skipped (both hunks)** |
| p3 | `prediction_generator.py`, `tests/test_grading_code_gates.py`, `tests/test_grading_link.py`, `tests/test_hash_fields_b7_b9_b10_b11.py`, `tests/test_hash_policy_b1_b6.py` | 9, 1, 1, 5, 22 | FWD-OK | no / no (base = p1) | applied |
| p4 | `scripts/diagnostics/e2e_vote_harness.py`, `tests/test_e2e_vote_harness.py` | 2, 3 | FWD-OK | FWD-OK / no | applied |
| p4 | `prediction_generator.py`, `tests/test_hash_policy_b1_b6.py`, `tests/test_hash_fields_b7_b9_b10_b11.py` | 3, 4, 2 | FWD-OK | no / no (base = p3) | applied |
| p5 | `prediction_generator.py`, `tests/test_hash_policy_b1_b6.py`, `tests/test_hash_fields_b7_b9_b10_b11.py`, `tests/test_e2e_vote_harness.py` | 3, 6, 1, 1 | FWD-OK | no / no (base = p4) | applied |

- No hunk conflicted. Nothing was hand-merged. No fuzz. Two offsets, both p1:
  `tests/test_item4_step2_reach.py` Hunk #1 at 674 (offset 3) and `tests/test_item4c_history_binding.py`
  Hunk #1 at 1722 (offset 264) — the overlap with the batch landed at `2b71e40` (`build_apply.txt`).
- The only already-landed content in the chain is p2's `tests/test_why_report_flags.py` (2 hunks).
- No reverse check on clean 71fc169 succeeded for any file of p1, p3, p4 or p5: none of the hash work
  itself is in 71fc169.

**Result: `HASH_LAND_ON_71fc169_20261202.patch`** (this folder), sha256
`494bc60863839f067569f4c26cb1d8baeb87d3e43eba351ee0d9ac2c8371d509`, 4376 lines, 19 files, +3513 −109:

```
adaptive_meta_optimizer.py (53)          chapter_13_diagnostics.py (88)       draw_ingestion_daemon.py (37)
meta_prediction_optimizer_anti_overfit.py (20)   prediction_generator.py (274)     selfplay_orchestrator.py (53)
window_optimizer.py (135)                scripts/diagnostics/e2e_vote_harness.py (10)
tests/test_1b_step6_nn_refusal.py (4)    tests/test_ch14_diag_land_defaults.py (3)   tests/test_e2e_vote_harness.py (65)
tests/test_grading_code_gates.py (40)    tests/test_grading_link.py (45)      tests/test_item4_step2_reach.py (3)
tests/test_item4c_history_binding.py (3) tests/test_ll6_inference_bundle.py (53)     tests/test_selfplay_nn.py (25)
tests/test_hash_fields_b7_b9_b10_b11.py (new, 1111)   tests/test_hash_policy_b1_b6.py (new, 1600)
```

**Apply proof.**
- Second fresh clone at `71fc169` (this is lane A): `git apply` of the landing patch, rc 0. All 19 files
  `cmp`-equal to the build tree (`setup2.txt`). Three more A clones (A2-A4) the same way, 19/19 `cmp`-equal
  to lane A (`setup3.txt`).
- Cross-check 1: all 19 files byte-identical to s69f's worktree (`d6b4235` + batch + watcher + p1-p5)
  (`setup2.txt`).
- Cross-check 2: the unfinished s68p patch (`f7d8ae79…f440bb`, p1-p4) + p5, on a fresh 71fc169, gives
  the same 19 files (`xchk.txt`). So the new patch = s68p's + R4, nothing else.
- On the owner's new main `abb7bc2` (landed during this run): `git apply --check` rc 0; apply rc 0; one
  offset, `tests/test_item4c_history_binding.py` Hunk #1 at 1725 (offset 3) (`abb7bc2_apply.txt`).

## 2. STEP 2 — how it ran

- **Clones.** All `git clone --shared ~/distributed_prng_analysis` under `/mnt/scratch/s70p_lanes/`, at
  `71fc169`. A side: `lane_A`, `lane_A2`, `lane_A3`, `lane_A4` (patch applied, cmp-checked). B side:
  `lane_B`, `lane_B2`, `lane_B3`, `lane_B4` (status empty). `base_2eb65de` for `G_BASE_ROOT`.
- **Deviation from "two clones": four clone pairs.** The task says two clones. To keep "one suite at a time
  per clone" and still use the box (CLAUDE.md "use every core"), the list ran in four streams, each on its
  own A/B pair. Each stream ran its suites one at a time; A and B of the same suite ran at once.
- **Phase 1:** the S172 chain + data-file pass on `lane_A`/`lane_B` (A then B, never overlapping; the
  data pass copies the main tree's five git-ignored `daily3*.json` read-only, sha256 in
  `lane_A.datafiles`/`lane_B.datafiles`), beside group 1 (coordinator suites) on pairs 2 and 3.
  **Phase 2:** group 2 (62 suites) over the four pairs, longest-first by s60p walls
  (`tools/make_streams.py`, `g2_*.jobs`). Invocations = s68p `jobs.tsv` with `s68p`→`s70p`.
- **Times.** Master 23:59:01 → 04:29:31. Load reached about 167 in phase 2. Another agent's suites
  (s71f, `/mnt/scratch/s71f_lanes/`) ran on the box at the same time (`ps`, 00:44).
- **Reruns in fresh per-suite clones** (`tools/rerun.sh`, `rerun_seq.sh`; s60p's one-suite-per-clone
  form): see §4 D1-D3. Plus st23_build and i4c on `abb7bc2` A/B (`tools/abb_run.sh`), §5.

## 3. The A/B table

Result = the log's own count line. rc 77 is not used; "absent" = the suite file does not exist at
71fc169, so B cannot run it. Full sha256 of every log: `evidence_s70p/LOG_SHA256SUMS.txt`.
`rerun:` rows are fresh per-suite clones; `abb7bc2:` rows are on the owner's new main.

| Suite | A (71fc169 + patch) | B (clean 71fc169) | Wall A / B (s) | Log sha256 A / B (first 16) |
|---|---|---|---|---|
| `s172_miner_seed_start` | rc 1: GATES 6/10, MUTANTS 10/10 (no pointer manifest) | rc 1: GATES 6/10, MUTANTS 10/10 (no pointer manifest) | 60 / 66 | `2e4ef63d8432f2c3` / `01ae964dc5fdab97` |
| `s172_p05_dataset_authority` | rc 1: 25/37, RESULT: FAIL (no pointer manifest) | rc 1: 25/37, RESULT: FAIL (no pointer manifest) | 8 / 7 | `73bae9ae983b20e3` / `1d0057d4065d7fcc` |
| `miner_skip_switch` | rc 0: 32/32 gates PASS; 48/48 mutants KILLED | rc 0: 32/32 gates PASS; 48/48 mutants KILLED | 69 / 68 | `bfc97d082c7f2b35` / `11f1f357ae44ad5a` |
| `pwc_backup_stage3` | rc 1: GATES 9/14 PASS; MUTANTS 12/28 killed; RESULT: FAIL | rc 1: GATES 9/14 PASS; MUTANTS 12/28 killed; RESULT: FAIL | 5 / 5 | `6ce0d028d076a527` / `aa7cf60ccee4981a` |
| `step1_search_record_stage1` | rc 1: GATES 4/39, MUTANTS 32/33 (no pointer manifest) | rc 1: GATES 4/39, MUTANTS 32/33 (no pointer manifest) | 5 / 5 | `7c6d4d080816b6fb` / `231f91436ce8d3f1` |
| `seed_domain_cursor_amendment` | rc 1: 37/41 (no pointer manifest) | rc 1: 37/41 (no pointer manifest) | 15 / 12 | `4a68c56323968130` / `0f200b3bba7a4bcf` |
| `i4b` | rc 0: SUMMARY gates 34/34 mutants 30/30 in 426 s | rc 0: SUMMARY gates 34/34 mutants 30/30 in 428 s | 427 / 429 | `6bd7d601b7ee71ad` / `78954d00e332f0c4` |
| `s172_miner_seed_start_d` | rc 1: GATES 9/10  MUTANTS 10/10 detected; COMPLETION SENTINEL: FAIL | rc 1: GATES 9/10  MUTANTS 10/10 detected; COMPLETION SENTINEL: FAIL | 390 / 385 | `9d44a904a6d307dd` / `1a7a3c4f0e1cf9fc` |
| `i4` | rc 0: 80/80 gates pass; 333 s | rc 0: 80/80 gates pass; 332 s | 334 / 334 | `5a94bcf593bd2701` / `e6cc5cd2f0e48a53` |
| `c1` | rc 0: 22/22 cases PASS; 18/18 mutants KILLED; RESULT: PASS | rc 0: 22/22 cases PASS; 18/18 mutants KILLED; RESULT: PASS | 109 / 109 | `eb6c7dd00f6e360b` / `0ce61ce905719e68` |
| `st23_build` | rc 1: 1 failed, 72 passed | rc 1: 1 failed, 72 passed | 13 / 13 | `c53924df97c21703` / `d513176d89667d13` |
| `st23_auto` | rc 0: 21 passed | rc 0: 21 passed | 8 / 8 | `4774b09defba68a0` / `7eb3de3451baf66a` |
| `b17` | rc 0: 16 passed | rc 0: 16 passed | 22 / 22 | `87ff3e93ba99ef47` / `cb63d9be1449cc25` |
| `s57f` | rc 0: 25 passed | rc 0: 25 passed | 13 / 13 | `868c7eab8bafebba` / `cf171eeb8ad27f11` |
| `s172_p05_dataset_authority_d` | rc 0: 37/37 checks green (without the live-fleet gate); RESULT: PASS | rc 0: 37/37 checks green (without the live-fleet gate); RESULT: PASS | 13 / 14 | `7ef37592de16c385` / `09b7e94cc1fe87fd` |
| `pwc_backup_stage3_d` | rc 1: GATES 9/14 PASS; MUTANTS 12/28 killed; RESULT: FAIL | rc 1: GATES 9/14 PASS; MUTANTS 12/28 killed; RESULT: FAIL | 3 / 4 | `6ce0d028d076a527` / `aa7cf60ccee4981a` |
| `step1_search_record_stage1_d` | rc 0: GATES 39/39  MUTANTS 33/33 detected; COMPLETION SENTINEL: PASS | rc 0: GATES 39/39  MUTANTS 33/33 detected; COMPLETION SENTINEL: PASS | 35 / 36 | `46eeca5bfa132c0b` / `e1a3c4983c50ab73` |
| `seed_domain_cursor_amendment_d` | rc 0: 41/41 checks green; COMPLETION SENTINEL: PASS | rc 0: 41/41 checks green; COMPLETION SENTINEL: PASS | 12 / 12 | `d80c8fc9bece6a9e` / `12a2eee5bf90ef7b` |
| `i4c` | rc 1: gates 62/68, red-on-base 35/41, mutants 61/61 | rc 1: gates 62/68, red-on-base 35/41, mutants 61/61 | 1512 / 1513 | `08adfc3e062baad3` / `1f6c6f11f7848e67` |
| `grading_link_mutants` | rc 0: 85 KILLED, 0 survived | rc 0: 85 KILLED, 0 survived | 6230 / 6230 | `093861a91218d144` / `093861a91218d144` |
| `wf_selftest` | rc 0: 108 gates pass | rc 0: 108 gates pass | 6249 / 6249 | `079b6af9edd5ba12` / `7f3e5e684afe6492` |
| `ll8_attribution_cycle` | rc 0: 30/30 gates, 23/23 mutants killed | rc 0: 30/30 gates, 23/23 mutants killed | 1271 / 1271 | `c5d0dc56519efa61` / `73468c4724a0b1bb` |
| `selfplay_nn` | rc 0: 46/46 gates; 59 mutants killed, 0 not killed | rc 0: 46/46 gates; 59 mutants killed, 0 not killed | 1722 / 1726 | `145030bc726b83ad` / `24098e1a7313d4e2` |
| `grading_link` | rc 0: 62 passed, 0 failed | rc 0: 62 passed, 0 failed | 669 / 674 | `5079d63abc32aca1` / `8112631f15224702` |
| `why_report_runner` | rc 0: 35/35 gates, 11/11 mutants killed | rc 0: 35/35 gates, 11/11 mutants killed | 557 / 557 | `20f39a4833006c1a` / `b08dc0ff3d358fb4` |
| `i6_laneA_mut` | rc 0: MUTANTS 51/51 killed | rc 0: MUTANTS 51/51 killed | 548 / 548 | `34d31d03b20e0c56` / `fff3842de5d4d053` |
| `ch14_wave1_mutants` | rc 0: 25/25 killed | rc 0: 25/25 killed | 289 / 290 | `eee075cc0dbd31d8` / `3c28cfdcd93be75e` |
| `step0_trse_repair` | rc 0: 44/44 passed | rc 0: 44/44 passed | 554 / 557 | `0b98be7e7d7e4fa1` / `6eb06aeda259b777` |
| `step0_switches_item6c` | rc 0: 16/16 passed; COMPLETION SENTINEL: PASS | rc 0: 16/16 passed; COMPLETION SENTINEL: PASS | 148 / 150 | `164af84fc23e43c5` / `8c0cdcc3fbde56b3` |
| `e2e_step3_selftest` | rc 0: 18/18 gates passed | rc 0: 18/18 gates passed | 120 / 118 | `30be7302ef6a3e81` / `7c7e8f4623eda1d1` |
| `i6_entry` | rc 1: 10/12 PASS (E09, E28 NOT_BUILT) | rc 1: 10/12 PASS (E09, E28 NOT_BUILT) | 286 / 285 | `8c33f198de823450` / `990ca17a12c18b9c` |
| `step1_screen` | rc 0: GATES 16/16, MUTANTS 15/15 | rc 0: GATES 16/16, MUTANTS 15/15 | 95 / 96 | `853d7347d32fba9d` / `f964ce0832f288df` |
| `i6_laneA` | rc 0: 30 passed, 0 failed | rc 0: 30 passed, 0 failed | 58 / 57 | `d5260d3a1c5cc3d6` / `e735851820a05045` |
| `ll_feature_settings` | rc 0: 51/51 gates pass; mutants killed 15/15 | rc 0: 51/51 gates pass; mutants killed 15/15 | 131 / 133 | `1e96c53cff5478fe` / `0807fa9d863979b1` |
| `why_flags_mutants` | rc 0: 25 ok (clean pass + mutants killed) | rc 0: 25 ok (clean pass + mutants killed) | 32 / 31 | `cffd934e4025a99e` / `cffd934e4025a99e` |
| `chapter1_p0` | rc 0: 12/12 checks green (6 gates + 6 mutants) | rc 0: 12/12 checks green (6 gates + 6 mutants) | 25 / 24 | `59bf2bf984f0b9c2` / `aa191cc2a8deadeb` |
| `outcome_known_k125` | rc 0: 11 passed, 0 failed | rc 0: 11 passed, 0 failed | 6 / 7 | `caa7088dc382ffcb` / `fc96f22090175827` |
| `i6_c13_G` | rc 0: 10 passed, 0 failed | rc 0: 10 passed, 0 failed | 14 / 14 | `af9bdf38633ced71` / `384b00089140477b` |
| `i6_diaglevel_mut` | rc 0: MUTANTS 3/3 killed | rc 0: MUTANTS 3/3 killed | 0 / 0 | `2013dff10f250c4a` / `2013dff10f250c4a` |
| `todo_landing_check` | rc 0: mutants: 14/14 killed (gates green) | rc 0: mutants: 14/14 killed (gates green) | 14 / 14 | `1950784de9901261` / `1950784de9901261` |
| `window_anchor_b2` | rc 0: GATES 18/18, MUTANTS 12/12 | rc 0: GATES 18/18, MUTANTS 12/12 | 104 / 107 | `3fd54bc8b3d24018` / `58396d5ae697519a` |
| `i6_wiring` | rc 1: 5/10 PASS (SETUP: IsADirectoryError) | rc 1: 5/10 PASS (SETUP: IsADirectoryError) | 53 / 53 | `43d1b1f7d35b07d8` / `fb4d402dc2bd480c` |
| `ch14_single` | rc 0: 87/87 gates pass; mutants killed 9/9 | rc 0: 87/87 gates pass; mutants killed 9/9 | 9674 / 9706 | `ab14c361e06b8d7b` / `7da5011d8a7be492` |
| `e2e_vote_ordering` | rc 0: gates 6/6, mutants 3/3 killed | rc 0: gates 6/6, mutants 3/3 killed | 48 / 48 | `511a69d34252a509` / `61911a064d57ae80` |
| `bench_switch_mutants` | rc 0: 21 ok (clean pass + mutants killed) | rc 0: 21 ok (clean pass + mutants killed) | 86 / 84 | `5194a1d60e471457` / `5194a1d60e471457` |
| `benching_switch` | rc 1: 1 failed, 29 passed | rc 1: 1 failed, 29 passed | 29 / 31 | `ef338976967dc0b2` / `e490c21e0e37ced2` |
| `ch14_wave2_mutants` | rc 0: 36/36 killed | rc 0: 36/36 killed | 69 / 70 | `5be730849d0d9647` / `1b596614f7635829` |
| `step2_worker_c2` | rc 0: 10/10 gates PASS; 10/10 mutants KILLED; RESULT: PASS | rc 0: 10/10 gates PASS; 10/10 mutants KILLED; RESULT: PASS | 1 / 1 | `e5969e343e850b17` / `b056e2c23685149d` |
| `root_pg_script` | rc 1: 12 test(s) failed | rc 1: 12 test(s) failed | 3 / 4 | `6b9289d444d4f637` / `671213d7e6b21c1b` |
| `i6_k3_mut` | rc 0: MUTANTS 22/22 KILLED | rc 0: MUTANTS 22/22 KILLED | 10 / 10 | `186688accd0d5074` / `17bb06b7cbc08e68` |
| `s43r_profile` | rc 0: 2 passed | rc 0: 2 passed | 2 / 2 | `69bed9b563f72afa` / `799a2f287f36968e` |
| `ll7_signed_attribution` | rc 0: 16/16 gates, 10/10 mutants killed | rc 0: 16/16 gates, 10/10 mutants killed | 713 / 713 | `f5d4be35c8a8413f` / `913aa75904ca7a45` |
| `i6_entry_mut` | rc 1: MUTANTS killed 3/12 (9 NOT_REACHED: workspace SETUP error) | rc 1: MUTANTS killed 3/12 (9 NOT_REACHED: workspace SETUP error) | 22 / 22 | `f1b1f2354d8a2424` / `1eff579076c63fe1` |
| `why_report_auto` | rc 0: 23/23 gates, 21/21 mutants killed | rc 0: 23/23 gates, 21/21 mutants killed | 242 / 244 | `799dd4551e809383` / `4d01eede4f2700dc` |
| `hash_fields` | rc 0: 7/7 gates PASS, 41/41 mutants KILLED | suite file absent at 71fc169 (B cannot run it) | 89 / 0 | `26ec86b1e3412f55` / `-` |
| `step5_old_vmap_guard` | rc 0: 33 passed | rc 0: 33 passed | 162 / 162 | `a4abcf445f5051fd` / `8d4c85df1ecdddcd` |
| `i6_wiring_mut` | rc 1: MUTANTS killed 11/13 (SETUP error) | rc 1: MUTANTS killed 11/13 (SETUP error) | 45 / 45 | `19af70cf31d8a9c1` / `d108beb69143ace4` |
| `e2e_vote_ll5` | rc 0: gates 3/3, mutants 3/3 killed | rc 0: gates 3/3, mutants 3/3 killed | 35 / 36 | `6e287d15c9109bcc` / `483005e8435d6b57` |
| `i6_c13_G_mut` | rc 0: MUTANTS 17/17 killed | rc 0: MUTANTS 17/17 killed | 29 / 28 | `5183e4c61a3d72bc` / `fe4ab65e4fb0eafc` |
| `watcher_safety` | rc 0: 21/21 PASS; COMPLETION SENTINEL: PASS | rc 0: 21/21 PASS; COMPLETION SENTINEL: PASS | 2 / 2 | `90d7e5bfddf2d739` / `907af6f0b436d196` |
| `g2_grade_scope_fix` | rc 0: 23 passed | rc 0: 23 passed | 5 / 5 | `132d37ccd392f70f` / `7eeb40cc032b275b` |
| `registry` | rc 1: 1 failed, 13 passed | rc 1: 1 failed, 13 passed | 3 / 3 | `77a7af27fe351d3c` / `e89eed64252dcfb9` |
| `outcome_known_k125_mutants` | rc 0: MUTANTS 15/15 killed | rc 0: MUTANTS 15/15 killed | 13 / 13 | `a886c818095edd4f` / `f1c47406f11b651d` |
| `i6_k3` | rc 0: GATES 13/13 PASS; CONTROL PASS (1) | rc 0: GATES 13/13 PASS; CONTROL PASS (1) | 5 / 5 | `de8995c3cc7e101c` / `2485933dae02df8e` |
| `st23_proof` | rc 0: 19 passed | rc 0: 19 passed | 31 / 31 | `f9482ab5a29a1dc6` / `1a64661bb8e8d5d1` |
| `prove_unchanged_outside` | rc 0: 49/49 passed | rc 0: 49/49 passed | 1 / 1 | `dde8f4e57ea9f658` / `dde8f4e57ea9f658` |
| `rerun:benching_switch` | rc 0: 30 passed | rc 0: 30 passed | 27 / 30 | `ac85eac706d1ea10` / `d64570e00ffaa64a` |
| `rerun:i6_wiring_mut` | rc 0: MUTANTS killed 13/13 | rc 0: MUTANTS killed 13/13 | 115 / 115 | `76126f63babac24d` / `6299ce7f3d171c55` |
| `rerun:i6_wiring` | rc 0: 10/10 PASS | rc 0: 10/10 PASS | 116 / 116 | `0e28c1437cc2ab10` / `5781db063695aa9b` |
| `rerun:i6_entry` | rc 1: 10/12 PASS (E09, E28 NOT_BUILT) | rc 1: 10/12 PASS (E09, E28 NOT_BUILT) | 306 / 307 | `4db20613d82912db` / `1569ba8f961b24d4` |
| `rerun:i6_entry_mut` | rc 1: MUTANTS killed 11/12 (M_E43G_JOURNAL survives) | rc 1: MUTANTS killed 11/12 (M_E43G_JOURNAL survives) | 582 / 584 | `81840b6561754afd` / `0fbd35910b2089fe` |
| `ch14_compare` | rc 0: 30/30 gates pass; mutants killed 2/2 | rc 0: 30/30 gates pass; mutants killed 2/2 | 13367 / 13359 | `a41a6a829f27d41d` / `9ff887859b506b85` |
| `ch14_diag_wave1` | rc 0: 37 passed | rc 0: 37 passed | 180 / 180 | `634dcfe392288bd8` / `bb9faef822e1c320` |
| `hash_b1_b6` | rc 0: 12/12 gates PASS; mutants red 53/53 | suite file absent at 71fc169 (B cannot run it) | 532 / 0 | `4d17686c7108bbf9` / `-` |
| `rerun:s172_miner_seed_start_q` | rc 1: GATES 9/10  MUTANTS 10/10 detected; COMPLETION SENTINEL: FAIL | rc 0: GATES 10/10  MUTANTS 10/10 detected; COMPLETION SENTINEL: PASS | 389 / 397 | `331e631499cd7861` / `b6ef5ce76446731a` |
| `ll6_inference_bundle` | rc 0: 14/14 gates pass; mutants killed 13/13 | rc 0: 14/14 gates pass; mutants killed 13/13 | 267 / 267 | `11a023d56679daf1` / `45611993f2073b3a` |
| `e2e_vote_harness` | rc 0: gates 16/16, mutants 18/18 killed | rc 0: gates 15/15, mutants 17/17 killed | 141 / 133 | `b44d739afb64cfa5` / `8cc67bb23bddd20c` |
| `ch14_diag_wave2` | rc 0: 37 passed | rc 0: 37 passed | 34 / 34 | `781e8c8fe1fcf574` / `c5806ec0e3dd11d3` |
| `1b_step6_nn_refusal` | rc 0: 8/8 gates, 9/9 mutants killed | rc 0: 8/8 gates, 9/9 mutants killed | 46 / 46 | `029c3858261a0f34` / `a17560eb2a39bda3` |
| `flag_model_binding` | rc 0: 60 passed | rc 0: 60 passed | 53 / 54 | `6e123aaad9d16fec` / `f28c2118326e2123` |
| `grading_code_gates` | rc 0: RESULT: ALL PASS, ALL MUTANTS KILLED | rc 0: RESULT: ALL PASS, ALL MUTANTS KILLED | 31 / 32 | `1a4d79aac68f4c99` / `63b2bcaa60e86ccf` |
| `why_report_flags` | rc 0: 32 passed | rc 0: 32 passed | 2 / 2 | `4cc6b49d016d91bb` / `8613d1a9cd32f232` |
| `switch_check` | rc 0: 20 passed | rc 0: 20 passed | 1 / 1 | `ff765c4a6524cacc` / `b02e2daa970bafa7` |
| `prng_encoding` | rc 0: 8/8 gates green | rc 0: 8/8 gates green | 0 / 0 | `5638f11507ae27b3` / `5638f11507ae27b3` |
| `i6_applied_record` | rc 0: 44 passed | rc 0: 44 passed | 58 / 58 | `5ad08bd464316d22` / `cb2f3c034900213a` |
| `i6_diaglevel` | rc 0: 3 passed, 0 failed | rc 0: 3 passed, 0 failed | 0 / 0 | `12222cea6e2a5457` / `12222cea6e2a5457` |
| `s50c_c5_c1` | rc 0: 8 passed | rc 0: 8 passed | 2 / 2 | `1852d276d3a1f2ba` / `2963c080eaf15eb3` |
| `rerun:s172_miner_seed_start_q2` | rc 0: GATES 10/10  MUTANTS 10/10 detected; COMPLETION SENTINEL: PASS | rc 0: GATES 10/10  MUTANTS 10/10 detected; COMPLETION SENTINEL: PASS | 393 / 368 | `558c2a7acb5aac35` / `579565b434fc81bc` |
| `abb7bc2:st23_build` | rc 0: 73 passed | rc 0: 73 passed | 11 / 11 | `cdcde7ec0d004776` / `ec98acad44a80ace` |
| `abb7bc2:i4c` | rc 0: gates 68/68, red-on-base 41/41, mutants 61/61 | rc 0: gates 68/68, red-on-base 41/41, mutants 61/61 | 1382 / 1382 | `6feb03807205f3df` / `013122021cb0fa46` |

## 4. Differences between A and B

The failing-line set of every suite was compared A vs B after removing clone paths, hex digests and
timings (`tools/summarize.py`, `SUMMARY.tsv`). Every red suite has the **same** failing set in A and B.
Every count line is the same in A and B except the three rows below.

1. **`e2e_vote_harness`: A 16/16 gates + 18/18 mutants; B 15/15 + 17/17. Explained by the patch.** R3 adds
   gate G6CK and mutant M27 (s67f/s69f READY: "16/16 gates pass; 18/18 mutants killed (M27 red)"). The A
   log has `G6CK` (2 hits), the B log none.
2. **`hash_b1_b6`, `hash_fields`: A only. Explained by the patch.** Both suite files are new in the patch.
   A: 12/12 gates, 53/53 mutants red; 7/7 gates, 41/41 mutants killed — the counts s69f recorded.
3. **`ch14_single`: same counts (87/87, 9/9), one detail line differs. Not explained by the patch;
   run-to-run training variance.** Gate `MUTANT S06_worker_changes_learning_rate` passes in both. Its
   detail prints the base run's learning rate: A `2.94e-05` (×1.5 = `4.41e-05`), B `3.75e-04` (×1.5 =
   `5.63e-04`). Both lanes' studies hold the same two trials with the same params (trial 0 lr
   `2.9375e-05`, trial 1 lr `3.7521e-04`, read with sqlite `immutable=1` from
   `data/s70p_ch14_single/runs/neural_net/*__study_copy__hc.db`). The trial scores differ run to run,
   even inside one lane: lane A `base` scores trial 1 higher (−0.0114 vs −0.0330) and lane A `base2`
   scores trial 0 higher (−0.0344 vs −0.1317). The printed value is the best trial's, so it follows
   that variance. The sampler is seeded (`TPESampler(seed=42)`,
   `meta_prediction_optimizer_anti_overfit.py:1932`). The patch's change to that file reads the data
   file once and records its sha256 in `data_context`. It does not touch sampling or training.

No other A/B difference.

## 5. Failures, each with its cause

All reds below are red in B too, with the same failing set. **None is caused by the patch.**

**P1 confirmed — `s172_miner_seed_start` G-E2E is load-sensitive.** With data, both lanes red 9/10:
`[FAIL] G-E2E … coordinator did not commit: aborted` after `class=serve_trial_timeout … serve_timeout of
300.0s` (`lane_A_s172_miner_seed_start_d.log:880`, `lane_B_…:799`), 1-minute load 69 at the start of A and 19 at its end; 19 at the start of B and 8 at its end.
Fresh-clone rerun `_q` (load 17→40, `hash_b1_b6 --jobs 6` beside it): A red, same timeout
(`R_A_…_q.log:777`); B 10/10. Quiet-box rerun `_q2` (load 1.6-2.9, nothing else of mine running): **A
10/10 gates, 10/10 mutants, PASS; B 10/10, 10/10, PASS** (`558c2a7a…` / `579565b4…`). Prediction
unchanged: G-E2E passes when the box is not loaded.

**P2 confirmed — dataset-authority suites in a fresh clone.** Without `daily3*.json`: `s172_miner_seed_start`
6/10 (`PointerResolutionError … no pointer manifest`, `lane_A_s172_miner_seed_start.log`), `s172_p05` 25/37,
`step1_search_record_stage1` 4/39 + 32/33, `seed_domain_cursor_amendment` 37/41 — A = B. With the data
files: 37/37; 39/39 + 33/33; 41/41 — A = B.

**P3 confirmed — `tests/test_registry_ll_register.py::test_ll_argv_behaviour`.** `1 failed, 13 passed`
in A and B: `AssertionError: [A-LL-ARGV] agent_manifests/reinforcement.json at HEAD differs from the
owner command's output plus the W3 (2b03fe8) additions` (`lane_A2_registry.log`, `lane_B2_registry.log`).
The patch does not touch `agent_manifests/`.

**P4 confirmed — root `test_prediction_generator.py`: `12 test(s) failed`** in A and B
(`lane_A4_root_pg_script.log`, `lane_B4_…`). ALREADY RECORDED, `docs/TODO_CONSOLIDATED.md:48`.

**P5 confirmed — `test_loop_entry_replay.py`.** Fresh clones: 10/12 (E09, E28 `NOT_BUILT`, "regime route
waits for item 7") and mutants 11/12 (`M_E43G_JOURNAL` SURVIVED), A = B (`R_A_i6_entry…`, `R_A_i6_entry_mut…`).

**P6 confirmed — `tests/test_pwc_backup_stage3.py`: gates 9/14, mutants 12/28**, with and without data,
A = B. First failure `G-MINER-SUBTREE: AssertionError: integration: a skip-switch hunk occurs 0 times at
its anchored place` (assert at `tests/test_pwc_backup_stage3.py:109`). The A logs and the B logs are each
byte-identical between the no-data and data runs (`6ce0d028…` / `aa7cf60c…`).

**P7 (NEW measurement at 71fc169) — `test_item4c_history_binding.py`: gates 62/68, red-on-base 35/41,
mutants 61/61, A = B.** The six failing rows are all `S.RD.* red at the start state (HEAD preload + Step 3
shell)`. The suite takes the start state from `RD_START_REV = "HEAD"`
(`tests/test_item4c_history_binding.py:1182`). At 71fc169 HEAD already holds the batch's
`ramdisk_preload.sh` and `scripts_coordinator.py` (`git diff --stat d6b4235 71fc169`: +149 and +343
lines), so these rows cannot be red there. Fixed by the owner's `abb7bc2` (pins the reference to
`d6b4235`). **On `abb7bc2`:** **gates 68/68, red-on-base 41/41, mutants 61/61 in A (abb7bc2 + patch) and B (clean abb7bc2)** (`6feb0380…` / `01312202…`).

**P8 (NEW measurement at 71fc169) — `test_step23_runtree_endpoints_build.py::test_b16_unchanged_against_head`:
1 failed, 72 passed, A = B.** `_head_module` loads `git show HEAD:scripts_coordinator.py`
(`tests/test_step23_runtree_endpoints_build.py:221-229`); at 71fc169 that is the batch's coordinator, not
the pre-batch one the test compares against. The exact path that gives `/home/...` vs `/mnt/...` was not
traced (UNVERIFIED). **On `abb7bc2`: 73 passed in A and B** (`cdcde7ec…` / `ec98acad…`). The patch
touches neither this test nor its imports (`execution_set`, `scripts_coordinator`, `step23_endpoints`
import no patched module; grep, `lane_A`).

**Proof-layout artifacts, not code (cleared by fresh-clone reruns):**
- D1. `i6_wiring` 5/10, `i6_wiring_mut` 11/13, `i6_entry_mut` 3/12 in A and B: `[SETUP]
  make_loop_workspace create rc=1 … IsADirectoryError: … data/s70p_ll_feature_settings/llfs/step5_cli/
  tree_allow_flag_alone/.recovery`. `make_loop_workspace` copies the source clone's untracked files
  (`scripts/make_loop_workspace.py:217`, copy at `:230`); an earlier suite in the same clone had left
  output there. s60p used one clone per suite. **Fresh per-suite clones: `i6_wiring` 10/10 A and B;
  `i6_wiring_mut` 13/13 A and B; `i6_entry_mut` 11/12 A and B (= P5).**
- D2. `benching_switch` `1 failed, 29 passed` in A and B: `git status failed in …/work/…/fake_repo
  (rc=128): not a git repository`. The s68p job list kept `--basetemp` outside the clone — s60p deviation
  2. **Standing form (`--basetemp` inside the clone), fresh clones: 30 passed in A and B.**

## 6. The conditional suites

- `tests/test_item4c_history_binding.py`: the patch touches the suite file (+3, the B4 set-aside) and
  modules it names (`window_optimizer.py`, `meta_prediction_optimizer_anti_overfit.py`, both patched). It
  ran in lane A — and in lane B, as part of the full list. Result P7.
- `tests/test_step23_runtree_endpoints_build.py`: the patch touches neither it nor its direct imports. It
  ran in A and B anyway as part of the full list. Result P8.

## 7. Guards

`guard_before.txt` / `guard_after.txt`: `~/miner_staging`, `/dev/shm/prng`, `optuna_studies/`,
`full_scoring_results/`, `scorer_trial_results/` unchanged. Main tree `git status` empty before and after.
**Main tree HEAD moved `71fc169` → `abb7bc2`** (owner commit, 2026-12-03 03:13, "tests: pin the pre-batch
references in the Step 2-3 and item4c tests to d6b4235 (s65t); TODO line 60 batch hash 2b71e40"). Not this
session. No `scripts_coordinator` process left after phase 1 or at the end (`coordinator_after_*.txt`
empty). No process of this run is left running.

## 8. Summary

- The landing patch builds cleanly on 71fc169 with no conflicts: 19 files, sha256 `494bc608…d509`.
  Only the fixup's `test_why_report_flags.py` was already landed. It also applies cleanly on `abb7bc2`.
- Lane A shows no red that lane B lacks. The A/B differences: e2e_vote_harness has one more gate and
  one more mutant (R3), and the two hash suites exist only in A. Both come from the patch. The
  ch14_single detail line follows run-to-run variance in training scores.
- P1-P6 confirmed. Two more reds at 71fc169 (P7, P8) are HEAD-relative test baselines, red in both
  lanes. The owner's `abb7bc2` pins them. On `abb7bc2`, both suites are green in A and B: i4c 68/68 + 41/41 + 61/61,
  st23_build 73 passed.
