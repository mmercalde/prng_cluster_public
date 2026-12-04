# AUDIT: uncommitted work in worktrees and scratch folders that is not on main (s93b, 2026-12-04)

Task s93b-worktrees. Owner, 2026-12-04 07:03: "I want to make 100% certain NOTHING gets ommitted like
self play previously.NOTHING!!!" Read-only everywhere. Nothing committed, pushed or launched. No relay, GPU
or rig. This is the only file written. Main = `7cd4158` (checked at 07:05; `git rev-parse main` =
`7cd41587594ef0586adabe2fd19c92fbced5694a`).

## Prior record

**Searches run** (all on main `7cd4158`, via `git grep -l -i -F "<pattern>" main -- <scope>`). Scope:
`docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`,
`docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`, `docs/drafts`. Patterns:
`WIP snapshot`, `unlanded`, `not landed`, `worktree list`, `orphan`, `tfm_worktrees/ch14`, `e2e-map`,
`step2-repair`, `selfplay-nn`, `pwc-offset`, `s93`, `RECONCILIATION`. Also
`git grep -n -i -E 'WIP snapshot|unlanded|not landed|branch-built'` on TODO, LEADS and the sync answer. Also
`git grep -o -E '/mnt/scratch/[A-Za-z0-9_./-]+' main`, which lists every scratch path main cites.

**Documents found that already record the subject:**
- `docs/drafts/item6_v1/RECONCILIATION_SELFPLAY_20261203.md` (`f66b534`): inventory of the selfplay
  branches (§2 "On branches only", §3, §12). This audit extends it to every worktree.
- `docs/TODO_CONSOLIDATED.md:15` (§0 corrected 2026-12-03), `:50`, `:67`, `:88`–`:93`, `:221`–`:222`: lane 3, LL-12, LL-14
  and the practice streams are branch-built and unlanded; the random sampler is BUILT, UNLANDED (`:92`).
- `docs/LEADS.md:661` (pwc-offset WIP snapshot `9809d7e`), `:757` (e2e-grader `d52e84b`), `:907`, `:1070`
  (ch14-learn `7368f34`): name WIP snapshots as "not on main".
- `docs/exchange/sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md:56`, `:91`, `:216`: worktrees read, not landed.
- `docs/TODO_CONSOLIDATED.md:100` (Process, owner 2026-11-30): after an item lands, temp folders and test
  copies are deleted, `*_logs` folders and reports are kept. **No row anywhere records that the cited
  reports and logs were copied onto main.** That is the largest finding below.

**Label per item:** the 34 WORK NOT ON MAIN groups in §2 are labelled there (ALREADY RECORDED with a TODO
line, or NEW). Nothing here CHANGES A RULING. The item 7 Lane 1 row (§2, W1) corrects a stale status line
(`TODO_CONSOLIDATED.md:69` "NOT BUILT … NOT RULED: build Lane 1"). The owner's go is on file
(`logs/e2e_session/OWNER_GO_lane1_after_reboot_20261201.txt`).

**Not searched:** see the last section.

## 0. Method

1. Folder list: `git worktree list --porcelain` (335 entries at 07:05), every `.git` under
   `/mnt/scratch` (except `s91`, `s92`, `lost+found`) and under `~/.local/state/api-agents/worktrees`, at any
   depth. Repos nested under another repo's `data/` or `logs/` (1,388 fixture repos) are left out, as the
   task excludes `data/` and `logs/`. The 6 `launcher_work` repos are kept. Result: **1,093 folder paths, 1,036 unique.**
   `~/tfm_worktrees` is a symlink to `/mnt/scratch/tfm_worktrees`, so 57 paths are duplicates.
2. Per folder (14 parallel processes, `GIT_OPTIONAL_LOCKS=0` so `git status` writes no index):
   `git rev-parse HEAD` and `git status --porcelain=v1 -z --untracked-files=all --no-renames`, leaving out
   `__pycache__`, `logs/` and `data/`. For each modified or untracked file, sha256 of the working file vs
   sha256 of the blob at the same path on main: **SAME AS MAIN / DIFFERS FROM MAIN / NOT ON MAIN**.
   Symlinks are hashed as their target text, which is git's blob form.
3. HEAD not reachable from main (`git rev-list main`): files changed between the nearest main ancestor and
   HEAD are labelled the same way.
4. A DIFFERS or NOT ON MAIN file whose exact content (git blob id) is anywhere in main's history
   (`git rev-list --objects main`) counts as landed and is dropped from reading.
5. The rest was grouped by the task name in the folder name (381 groups; 264 had something left). Seven
   read-only reading agents classified them, one per thread. The lead re-checked the main claims (§2 notes).
6. Extra pass: gitignored files under `docs/` and `tests/` (`git status --ignored`) whose content was never on
   main, because cited `*.log` and `logs/` evidence is invisible to step 2 (§4).

## 1. Counts (1,036 unique folders)

| Result | Folders |
|---|---|
| Clean (no changes, HEAD on main) | 131 |
| Same as main (every changed file is SAME AS MAIN, a deletion, or content already in main's history) | 106 |
| Runtime outputs only | 1 |
| HEAD unborn (`git init`, no commit; contents checked by hash, §3) | 10 |
| Not a TFM repo (6 `launcher_work` = `~/claude-api-agents` at `2dad560`; `tfm_state_backup_dryrun_s40_final/wc`) | 7 |
| At least one file whose content was never on main | **781** |
| … of which, after reading: landed in another form, superseded, or test scratch | 644 |
| … of which **hold WORK NOT ON MAIN** | **137** (in 130 task groups, collapsed to 34 groups in §2) |

27 folders have a HEAD not on main. 10 are WIP-snapshot branches ("uncommitted agent work, not reviewed, not
landed"): ch14-diag `1ba3d6f`, ch14-learn `7368f34`, e2e-grader `d52e84b`, e2e-map `953bcf4`, e2e-vote
`3c1f23f`, pm-record `6a09251`, practice-streams `f2c3b1e`, pwc-offset `9809d7e`, selfplay-nn `1338194`,
step2-repair `930fa8b`. Each appears twice (through the symlink): 20 paths. The other 7 are the
`launcher_work` repos and `tfm_state_backup_dryrun_s40_final/wc` (non-TFM). Out of scope but found and
scanned: 65 TFM clones under `~/agent_lanes_20261130`, `~/agent_lanes_20261201` and `~/tfm_loop_selftest`.
All have HEAD on main and are item 4c and item 6 proof or attack lanes: TEST SCRATCH (§3).

## 2. WORK NOT ON MAIN, by group

Paths: `SUB/` = `/mnt/scratch/tfm_worktrees/sub/`, `API/` = `~/.local/state/api-agents/worktrees/`,
`TW/` = `/mnt/scratch/tfm_worktrees/`. Hashes are sha256 prefixes unless marked as commits. "TODO" = line
in `docs/TODO_CONSOLIDATED.md` on `7cd4158`.

### 2a. Code, design and findings not on main

| # | Group (folders) | What is not on main (path, sha256) | TODO |
|---|---|---|---|
| W1 | **Item 7 Lane 1, gate v1 on CPU** (`SUB/20261201-204511-s37a_lane1brief`, `-204513-s37b_lane1driver`, `-211311-s38_U2`, `-211310-s38_U3`, `-211313-s38_U4`, `-211315-s38_T`; all HEAD `75dc413`; test copies in `/mnt/scratch/tfm_scratch/s38_U3`, `s38_U4`) | Brief `docs/drafts/item7_v1/BUILD_BRIEF_ITEM7_LANE1_20261201.md` 3897b100; U1 driver `e2e_walk_forward.py` eca28835 (+1004 lines vs `75dc413`) and selftest ac0a6f33; U2 `agents/walk_forward_gate.py` 3188a7b6 (lead re-hashed), `walk_forward_gate_stats.py` f755084f, `scripts/walk_forward_gate.py` 71ad3061, `configs/walk_forward_gate.json` 2d281aa3; U3 `agents/walk_forward_gate_apply.py` 418e9ae4, `walk_forward_gate_io.py` bf14ca21, hooks in `watcher_loop.py` 7a134870 and `watcher_applied_record.py` 468ab04b, `watcher_agent.py` e5bf59bc (owner-by-hand file); U4 `utils/gate_reservation.py` cea77dc8, `search_horizon.py` 734973f6, `step2_provenance.py` 0be33344; T `tests/test_walk_forward_gate_blind.py` 17b0fa9d and fixtures; READY_ITEM7_U1..U4 and T. Lead check: `git ls-tree -r main` has no `walk_forward_gate*` | **NO ROW.** `:69` says "NOT BUILT" and "NOT RULED: build Lane 1", which is stale (owner go `OWNER_GO_lane1_after_reboot_20261201.txt`) |
| W2 | Item 7 Beta R2 verified by the lead (`SUB/20261201-192621-s36d_verifyR2`) | `docs/drafts/item7_v1/VERIFY_BETA_R2_ITEM7_20261201.md` ed418169 | **NO ROW.** `:69` says R2 "claims are not yet verified by the lead" (stale) |
| W3 | LL-12 / LL-14 and selfplay records on branch `selfplay-nn` `1338194` (`TW/selfplay-nn`) | `chapter_13_hit_validation.py` d4e19398, `selfplay_proposer.py` 864d2aad, `tests/test_selfplay_loop.py` 7ad28fc5, READY_SELFPLAY_NN 431c8cd3, READY_SELFPLAY_RUNH 75c0f731 (cited by main `utils/nn_feature_scaler.py:5`), READY_LOOP_SELFPLAY fd34c2a4 | ALREADY RECORDED `:67`, `:90`, `:221`, `:222`; RECONCILIATION §2 |
| W4 | LL-12/LL-14 prior record (`API/20261204-055056-s92r-prior`, HEAD `7cd4158`) | `docs/drafts/item6_v1/PRIOR_RECORD_LL12_LL14_20261204.md` 50d8629c (149 lines; the "integration plan owed" input) | `:67` covers the need, not the draft: **NO ROW** for the draft |
| W5 | Random sampler through the cheap screen (`API/20261203-211758-s90d-random-screen`; attack `API/20261203-215035-s90dx-attack`; lanes `/mnt/scratch/tfm_worktrees/_scratch_s90dx`) | `utils/step1_sampler.py` 0b92e79e, `window_optimizer*.py`, `tests/test_step1_random_screen.py` bf6e8c57, READY_S90D be3a1b24, `s90d_logs/`, ATTACK_s90dx e2ca8cd6 (cited by X-RANDOM-SCREEN R1 request:23) | ALREADY RECORDED `:92`, `:93` |
| W6 | Loop overview v1.1 (`SUB/20261128-161320-s9a_overviewdoc`) | `docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_1.md` 5850b234 (251 lines, commit-pinned "where each part stands" appendix at `5c0e8d2`; endorsed in `X-LOOP-OVERVIEW_R1_BETA_REVIEW.md:56`); main landed v1_0 only (`12751d0`) | **NO ROW** |
| W7 | Hash-policy wording (`SUB/…-s53d_todolines2`) | `docs/drafts/hash_policy_v1/TODO_AND_POLICY_WORDING_V2_20261202.patch` 8e3390b1: CLAUDE.md rule 9 and AGENTS.md text (owner accepted 2026-12-02 07:55), the "superseded" header for the 21 `TODO_MASTER_*` files (owner yes 11:56). Lead check: CLAUDE.md and AGENTS.md have no hash-policy line | **NO ROW** (`:73` records the policy code only) |
| W8 | Open hash items (`s48d_hashcheckplan`, `s49x_hashattack2`, `s53d_todolines2`) | B8/P1 WATCHER runs Step 2 with its pin by default; H1–H5 WATCHER compares recorded hashes; survey B12–B15, C6–C8; s49x A3 `survivors_sha256` dropped at promotion, A4 `new_draw.flag` has no hash, A5 hash-fields suite not on the standing list; Step 3 off mode writes no input/output record; hash text written two ways. Plan `PLAN_HASH_CHECKING_B8_C1_C5_20261202.md` 294035ee | **NO ROW** (`:74`–`:79` cover R2-era items only; owner 11:16 ruled each open hash item gets a line) |
| W9 | Rows drafted in the s53d patch, status UNVERIFIED | `ROCM_HOSTNAMES` rule change with the rig re-addressing; `TFM_RIG_PROFILE=config` plus set id not refused; result-path drift `ml_coordinator_config.json` vs `distributed_config.json`; Step 2 worker sha on each rig (`:85` may cover); DeepSeek fallback | **NO ROW** (UNVERIFIED whether fixed in `2b71e40`) |
| W10 | Old bare-metal address maps (`SUB/20261201-213053-s39a_addrmap_repo`, `-213055-s39b_addrmap_hosts`) | `docs/drafts/addr_v1/MAP_OLD_ADDRESSES_REPO_20261201.md` 8b16e0b3, `.csv` 0406defb (1,973 rows), `MAP_OLD_ADDRESSES_HOSTS_20261201.md` dda4ad55; made under `OWNER_RULING_lift_baremetal_address_rule_20261201.txt` | **NO ROW** (`:70` covers O-6 for Steps 2-3 only) |
| W11 | Rig diagnoses 2026-12-01 (`SUB/20261201-214325-s41_rig-6600`, `-214326-s41_rig-6600b`) | `docs/drafts/rigs_v1/DIAG_rig-6600_20261201.md` 8df52a22 (CT100 on `.121` needs `/dev/kfd`; `.121` lacks `/etc/modules-load.d/amdgpu.conf`; owner yes 22:01; applied state UNVERIFIED); `DIAG_rig-6600b_20261201.md` 05d13eca (four cards powered with the GPU PSU off) | **NO ROW** (`:303`, `:455` are old generic boot-notify rows) |
| W12 | Observation Console O0 reconciliation (`SUB/20261130-072538-s20a_consoleO0`) | `docs/drafts/console_v1/O0_RECONCILIATION_20261130.md` 1f486926 (412 lines) | **NO ROW** (`:100` names the track only) |
| W13 | R-22 plan and probe (`SUB/…-s15b_plan_r22`; outputs `/mnt/scratch/r22_probe_out_20261129`) | `docs/drafts/r22_v1/PLAN_R22_NN_SETTINGS_20261129.md` 9dd29e7a, `probe_r22.py` d0806c0a, LOG_R22_PROBE 9c6ac574 | ALREADY RECORDED `:96` ("R-22 (plan written, unsent)"; the location is not given) |
| W14 | Step 2 B3 refit switch (branch `step2-repair` `930fa8b`, `TW/step2-repair`) | `utils/nn_refit.py` 7847c433, `tests/test_step2_b3_switch.py` f50c45bf, READY_STEP2_B3_SWITCH 8021b974 | ALREADY RECORDED `:53` (piece C not started), `:96` |
| W15 | Step 2 feature contract and parity compare (same branch) | `utils/feature_contract.py` 23d98c6d (strict mode fails closed), `scripts/diagnostics/step2_parity_compare.py` c389ad94. Lead check: absent on main | **NO ROW** (RECONCILIATION:71 only) |
| W16 | Step 2 diagnostic harness (branches `pwc-offset` `9809d7e`, `step2-repair` `930fa8b`) | `scripts/diagnostics/step2_diagnostic_harness.py` ca642042, selftest 15dfffe2 / 0c95935e; cited by main `docs/drafts/DRAFT_STEP2_DIAGNOSTIC_HARNESS_20261122.md:4,38-39` with these prefixes | **NO ROW** (RECONCILIATION:72, :83 only) |
| W17 | ch14-learn build and finding records (branch `ch14-learn` `7368f34`) | `docs/drafts/loop_v1/READY_LOOP_LEARN_W1A` cc54f8d4, `READY_LOOP_LEARN_W2` 754d9082, `READY_WHAT_MOVES` b4708153, `READY_WHY_BLOCK0` 75a3d540; cited by `docs/LEADS.md:846,900,906,952,991,1069` | **NO ROW** (`:90` names the plan only) |
| W18 | LL-7/LL-8 build records (`API/20261126-171331-fix2-ll8-anorm`) | READY_LL7_SIGNED_ATTRIBUTION a9f768b8, READY_LL8_ATTRIBUTION_CYCLE d7fcf591, MANIFEST_LL7 39a3542a, MANIFEST_LL8 bb41e85b, unsent `X-LL7-LL8_R2_ALPHA_CLOSING_NOTE_DRAFT` 1679aa78 (code landed `43caf0b`, `a85adb1`) | **NO ROW** |
| W19 | PM record index, held (branch `pm-record` `6a09251`) | `docs/drafts/masking_v1/PM_RECORD_INDEX_20261123.md` a4304555; held at `ef272cc` pending owner Q1 (project separation). It carries an open PIECE-MATCHER line, skip-sweep "REAL EXCEEDS BOTH CONTROLS" (57 vs 56/55). Not judged here (lead-handling rule) | **NO ROW** |
| W20 | PWC backup step-1 report (`TW/pwc-step1`, HEAD `976a6db`) | `docs/CLAUDE_CODE_REPORT_PWC_BACKUP_STEP1.md` 99f8ec92; cited as "not landed" by `docs/drafts/SCOPE_PWC_FULL_BACKUP_20261119.md:53` | **NO ROW** |
| W21 | Three relay LEDGER rows (`TW/rig-gpu-fault`) | `docs/exchange/LEDGER.md` 2512bb2e: X-PWC-CACHE-RESET R1 (2026-11-18 15:57), X-LEDGER-RELEASE R1 (18:26), X-PWC-CACHE-RESET R2 (11-19 12:40); exchange files landed `7444aea`, rows did not | **NO ROW** |
| W22 | api-agent launcher review records (`SUB/20261202-*-s55b_launcher`, `s56x`, `s58l`, `s59x`, `s60l`, `s61l`) | `docs/drafts/launcher_v1/` READY V1–V4, ATTACK s56x a1146832 / V2 775c78da, patches, `evidence_s5[68]l_proof`. Code landed outside TFM: `~/claude-api-agents` `9d00c9d` (s61l `launcher_work` matches it byte for byte). Whether the VM101 smoke tests in READY V4 §7 ran: UNVERIFIED | **NO ROW** (not a TFM item; owner to say where these are kept) |

### 2b. Evidence that main's landed records cite, held only in scratch

The code these records describe landed. The reports, patches and logs that main's READY, ATTACK, PROOF and
exchange files cite **by path or sha256** were never copied onto main. They sit only in the folders below.
Deleting those folders breaks the citations. `TODO_CONSOLIDATED.md:100` (Process) says the reports and logs
are kept, but no row records that they were moved.

| # | Thread (folders) | Not on main (examples; full lists in the reading notes of §5) | Cited by main at | TODO |
|---|---|---|---|---|
| E1 | Grading link (`SUB/2026112{8,9}-*-s10b`, `s11b`–`s11d`, `s11e_gradefix_r2`, `s11f`–`s11j`, `s11l`, `s17a`–`s17d`) | PLAN_GRADING_LINK_W2 9d100de9; LOG_GRADING_*; fix1–fix6 runs and `fix6/logs/` (117 files, gitignored); ATTACK/ATTACK2/ATTACK3/ATTACK_FIX5/ATTACK_FIX6 (95aa48a0) and probes | READY_GRADING_FIX1:113–337, FIX2:95–183, FIX3, FIX4, FIX5:18–457, FIX6:8–694; X-GRADING-LINK R1/R2 requests; TODO `:59` | **NO ROW** |
| E2 | Items 4, 4b, 4c (`SUB/…-s10a_item4`, `s12d`, `s12h`, `s12m`, `s12n`, `s12o`, `s12p`, `s12q`, `s12s`–`s12x`) | PLAN_ITEM4_STEP2_REACH 3e11e03e; ATTACK_ITEM4 05f825cb; attack4b_logs; READY_ITEM4C 173926be, READY_ITEM4C_FIX1 071cc18f, READY_ITEM4C_PORT f2c90f5c and 84 log files; ATTACK_ITEM4C ae4c29e4, _FIX1 0bf3e1b8; attack_s12t/v/x; fix2–fix4 logs | X-ITEM4C_R1 request:7–19, :339 (lists them in the landing set); READY_ITEM4_FIX1:20–30; ATTACK_ITEM4B:72–98; READY/ATTACK_ITEM4C_FIX2–4 | **NO ROW** |
| E3 | Step 0 repair (`SUB/…-s5a_step0design`, `s6b`, `s6e`–`s6h`, `s13a_w2gatefix`, `s13b_flagsgatefix`) | DESIGN_STEP0_REPAIR_20261128.md bd34ee25 (= `~/tfm_worktrees/_review/step0_design_v1.md`); `shadow_reference_build_NOT_FOR_LANDING.diff.txt` 110e2524 ("kept for audit"); `w2gate_*.log.txt` (5), `flagsgate_*.txt` (8) | READY_STEP0_CODE:6,13,37; ATTACK_STEP0_REPAIR..ATTACK4; READY_STEP0_TESTS:117,190; READY_W2GATE_FIX:109–127; READY_FLAGSGATE_FIX:53–112 | **NO ROW** |
| E4 | Unit W part 1 (`API/20261126-213336-build-w1`, `TW/w2_watcher_hook`) | `docs/drafts/unit_w/READY_W1_20261126.md` f596d059 | READY_W2_20261127.md:512,515; X-W1-RUNNER R1 request:6; X-W2-HOOK R2 request:11 | **NO ROW** |
| E5 | Outcome K (`SUB/20261130-105235-s22a_outcomeK`, `-111910-s22b_outcomeKattack`) | `docs/drafts/grading_v1/k125/` (SHA256SUMS 56d32d32 + 19 logs), `grading_v1/s22b/` (SHA256SUMS e35f369e, probes) | READY_OUTCOME_K125:189,198; ATTACK_OUTCOME_K125:60,187 | **NO ROW** |
| E6 | Item 6 attacks and plan inputs (`SUB/…-s26c`, `s26e`, `s26g`, `s15a`, `s16a`, `s21a`, `s23p`) | ATTACK_ITEM6_V2 69cdb9ca, V3 4781b3b9, V4 e1e13802; PLAN_ITEM6_LOOP_WIRING 3a74f8c4; TODO_BUILD_ORDER_SECTION_DRAFT d795719f; ITEM6_PREP 8b62afa2; PRIOR_RECORD_ITEM7 87ae7557 (the last four superseded, still cited) | `tests/test_watcher_loop_lane_a.py:1451,1666`; X-ITEM6 R1 request:132–134; PLAN_ITEM6_v2:9,11; PLAN_ITEM7_v1:14; sync answer:410 | **NO ROW** (`:68` records attack-v4 notes only) |
| E7 | Step 2-3 batch (`SUB/…-s42a`, `s42r`, `s43b`, `s43r`, `s43x`, `s45f`, `s50c_step23combine`, `s57f_step23fix`, `s38f_step23fixup`) | **READY_STEP23_BATCH_V2_20261202.md** 5085f419 and STEP23_BATCH_V2 patch 22523545 (the record of the build that landed as `2b71e40`); MAP_B17_AND_RAMDISK e7ad0e57; seven intermediate patches; `evidence_s43x/` | X-STEP23-BATCH R1 request:20,106; X-HASH-POLICY R1 request:20,91; READY_B17:19; READY_STEP23_AUTO:168,180; ATTACK_STEP23_AUTO:68,272 | **NO ROW** |
| E8 | Step 3 stale-chunk fix (`API/…-s81b`, `s83b`, `s84x`, `s85a`, `s85b`, `s87d`, `s88x`, `s89a`) | six patches (`step3_stale_chunk_fix*.patch`, `s85a`, `s85b`, `s87d`, `s89a`); `tests/attack_s84x/`, `tests/attack_s88x/` scripts and their evidence folders | READY_STEP3_STALE_CHUNK_FIX:128; …_V2:177; READY_S85A:14; ATTACK_STEP3_STALE_CHUNK_FIX:60,66; ATTACK2_…_V4:8–42; `tests/test_s81b_stale_chunk_off.py:457` | **NO ROW** |
| E9 | Hash policy records (`SUB/2026120[23]-*` and `API/2026120[23]-*`: s44h, s47h, s48h, s50x, s51f, s52x, s53f, s54f, s56y, s58h, s60p_freshproof, s60x, s62f_prooffixup, s62p_fixupproof, s62x_fixupattack, s64f, s66x, s67f, s68x, s69f, s70p_hashland71proof, s70x, s71f, s72p) | `docs/drafts/hash_policy_v1/**` (SURVEY_FILE_HASH 47eb04d5, every READY/ATTACK) and `docs/drafts/proof_20261202/**` (PROOF_STEP23_AND_HASH 05275c24, ATTACK_LAST_FIXUPS e9b2ba4e, PROOF_HASH_LAND_71fc169 314da8df, PROOF_HASH_FINAL a8dcdd29). Lead check: no `hash_policy_v1/` or `proof_20261202/` file on main | `tests/test_hash_policy_b1_b6.py:6`; X-HASH-POLICY R1 request:22–24,87–90,150,179; R2 request:16–18,208–210; TODO `:73`, `:86` | **NO ROW** |
| E10 | Overview inputs (`SUB/…-s8a_mapreconcile`, `-s8b_overviewclaims`) | RECONCILE_MAP_V1_2 3f6ec46f; OVERVIEW_CLAIMS_AND_STRUCTURE 88a44dc0 | X-LOOP-OVERVIEW R1 request:5 | **NO ROW** |
| E11 | CD-17 attack and the s90 proof (`API/20261203-215034-s90bx-attack`; `/mnt/scratch/s90p`) | `docs/drafts/item6_v1/attack_s90bx/` partial_write_probe.py 108a4dfa, mut_copy.py 946bfdc8, MX1–MX5.out; `/mnt/scratch/s90p/logs/` (23 logs + SHA256SUMS) | ATTACK_s90bx-attack:54,115–119; PROOF_S90_COMBINED:24,155–157 | **NO ROW** |
| E12 | loop_v1 records (`TW/e2e-map`, `TW/ll6-land`, `TW/step2-repair`, `API/…-verify-g2-933a4a0`, `TW/check0_33f21ea`) | SURVEY_CH14_LEARN d4b56737, SURVEY_ITEM5_BRANCHES 04268c0a; X-LL6-BUNDLE_R2_ALPHA_REPLY 8a0c45f1 (unsent, superseded); READY_STEP2_WIRING_STAGE3; `scratch_g2/repro_g2_output.txt` d11cee67; `logs/check0/watcher.log` | READY_LAND_LL6:8,73,93,110; READY_LAND_CH14_DIAG:277; DESIGN_LL2_WATCHER_ROUTE:27,44,124; READY_G2_GRADE_SCOPE_FIX:5; DESIGN_SELFPLAY_NN:38,236 | **NO ROW** |

Main cites 796 distinct `/mnt/scratch/...` path strings in 182 tracked files. 181 resolve today. The other
615 do not resolve as written. Many are patterns (`<lane>`, globs) or cut-off paths. How many name real
deleted evidence: UNVERIFIED.

## 3. Everything else (read, not WORK NOT ON MAIN)

- **Landed in another form** (earlier versions of landed files): item 4 `4135951`, 4b `e29271d`, 4c
  `883f39d`; grading `d1dfa3f`; item 3 / selfplay NN `5c0e8d2` (all s3*/s4*, `_scratch_a3v4`, `fixcheck`); Step 5
  vmap guard `fcd2aeb` (s3q, s3r, s5b, s7a, s7b); Step 0 `435a46b` (s6a–s6h code, `20261128-s6b_shadow_ref`);
  item 6 `62b3ad7` (s23*, s24s, s26a/d/f, s27a/b); item 6 plans `2eb65de`; item 7 plans `5f31fe2`; Step 2-3
  `2b71e40` and `71fc169` (s36a, s42–s46, s50c, s57f); runbook `e67ea98` (s75d, s77d, s80d); stale-chunk
  `b7f2a8c`; hash policy `aa29a31` (final patch 16cbc6de = s72p); head pin `abb7bc2` (s65t); practice streams,
  CD-17, LL-13 `406c889` (s90a, practice-streams branch); e2e driver `50cd683`, grader `76234eb`/`fe5ac3b`,
  vote `f7227e3`; LL-1..3 `7cac105`/`7f4505a`, LL-6 `c16f990`/`2384024`, LL-7/8 `43caf0b`/`a85adb1`, ch14-diag
  `ba1d73e`; benching `32e49f6`; Unit W2 `14815a7`; W3 `2b03fe8`; ch1p0 fixture `4135951`; exchange drafts
  whose sent copy is on main (s12r, s17e, s21b–d, s22c, s73b_betar2request `df92f2e`, s3d, w3_binding_design,
  ch14diag-land/2, fixpass-benching).
- **Superseded:** s11e_gradefix, s11k_gradefix5 (run killed, restarted as s11l), s17a code, s36b READY,
  s36c, s78d, s87d TODO draft, s50d (by s53d), s63b note, s66p/s68p land patches, `_records` Beta sandboxes,
  leads-tidy survey (acted on `ef272cc`), ll6-land, build-ll7-ll8 and fix-ll8-beta-r1 drafts.
- **Test scratch:** every proof or suite lane folder (`s12m_lanes` 23, `s12o_lanes` 6, `tmp_item4c` 21, `s47h_lanes`
  16, `s50c_lanes` 13, `s53f_lanes` 9, `s60p_proof` 177, `s62f_fixup` 2, `s62p_proof` 2, `s62x_attack` 4, `s63b_build` 2,
  `s64f_lanes` 6, `s66p_lanes` 5, `s67f_lanes` 6, `s68p_lanes` 4, `s69f_lanes` 3, `s70p_lanes` 148, `s71f_lanes` 5, `s72p_lanes` 2,
  `s73b`, `s74p_lanes` 143, `s85_combined` 18, `_scratch_s90dx` 16, `tfm_scratch` 13, `w2gate_runs` 3,
  `s6e/f/g/i_scratch`). Lane edits to `agent_manifests/window_optimizer.json` are `\u` re-escaping by test
  runs. Also: `s7b_scratch`/`s7c_scratch` (symlink mutant trees, every `T` entry a symlink into the s7b/s7c
  worktrees), attack copies s37x, s43x, s54x, s90ax, s90cx; s46d (a DeepSeek replay of s42a under a "TEST
  CONDITION" prompt); verify-g1; check0 runtime outputs; 65 out-of-scope clones in `~/agent_lanes_20261130`,
  `~/agent_lanes_20261201`, `~/tfm_loop_selftest`.
- **HEAD unborn (10):** `dsk_permtest*/repo` (empty); `s85b_check` (4 files, all in main history);
  `s47h_export`, `s47h_lanes/repro_item4c/tree_patched`, `s53f_lanes/applycheck.pN2K` (full trees; 7–8 `.py`
  not in main history each, hash-thread patch applications, landed as `aa29a31`, test scratch); four WM mutant
  repos holding only `.gitignore`.
- **Top level of `/mnt/scratch`, non-git:** `ch14part_00`–`03` = base64 xz tar of ch14 docs. All 7 docs are
  SAME AS MAIN or in main history; only FILES.txt and `land_ch14docs.sh` (transport) are new. Also logs
  (`relay_*.log`, `beta_relay_item4_r2.log`, `i4b_solo.log`, `tfm_state_backup_*.log`), `s11l_logs`, `s12m_logs`,
  `s17a_logs`, `s17c_logs`, `s12m_bin`, `s12n_attack` (the s12n attack run; its report is E2), `s85b_base`,
  `s85b_out/s85b.patch` (E8), `s90g` (practice gates, old test copy), `s90p` (E11), `quarantine_shm_step3_*`
  and `r22_probe_out_20261129` (run outputs; R-22 probe, W13), `dsk_grade_s46d` and `dsk_trial_20261202`
  (DeepSeek-vs-Opus agent trial; recorded in `~/claude-api-agents/README.md:18–33`, owner ruling 2026-12-02,
  not TFM work), `tmp_item4fix_sha.txt`, `s62p_patchfiles.txt`, `s11l_list.txt` (sha lists).

## 4. Gitignored evidence (the gap in the status method)

`git status` hides ignored files, so `*.log` and `*/logs/` evidence was invisible to §1. A second pass
(`git status --ignored` under `docs/` and `tests/`, content never in main's history) found 55 folders
holding such files. Largest: s17c 209, s17a 147, s11l 147, s70p_hashland71proof 54, s67f 33, s57f 32, s54x 31,
s66x 31, s61l 28, s60l 26. All belong to threads already listed in E1–E12 or W5/W22. Not otherwise placed:
`SUB/20261201-213716-s40_statebackup` `docs/drafts/backup_v1/` (DRYRUN_STATUS_LINES, INCLUDED/EXCLUDED lists),
`SUB/…-s35b_verify06` `verify_step06_evidence/`, `s14a` `ch1p0_fixture/*.log`, `s3l` `stale_tests_v1/*.log`,
`s6b/e/f` `step0_repair_v1/run_on_*.log`, and **the main checkout itself**
(`docs/drafts/item7_v1/verify_step06_evidence/` 2 files, `docs/drafts/item4_v1/i4b_proof_logs/` 1 file).
Whether each of these is cited: UNVERIFIED.

## 5. No row in the to-do list (30 groups; proposed one-line rows)

1. W1: `| 7 / 6 | Item 7 Lane 1 (gate v1 on CPU) | BUILT, UNLANDED 2026-12-01 under OWNER_GO_lane1_after_reboot_20261201.txt: brief s37a, U1 driver s37b, U2 gate core/stats/CLI/config, U3 apply+io+WATCHER hooks, U4 reservation/horizon/provenance, T blind tests, all on 75dc413 in SUB/20261201-2045{11,13}-s37{a,b}_* and SUB/20261201-2113{10,11,13,15}-s38_{U3,U2,U4,T}. Next: merge onto current main, settle U2's departures from the brief, gates, attack, Beta, owner yes; replace "NOT BUILT" in :69 |`
2. W2: `| 7 | Lead verification of Beta X-ITEM7-PLAN R2 done (s36d, SUB/20261201-192621-s36d_verifyR2/docs/drafts/item7_v1/VERIFY_BETA_R2_ITEM7_20261201.md, ed418169); land it and drop "not yet verified by the lead" from :69 |`
3. W4: `| 6 | LL-12/LL-14 prior record and draft integration outline (s92r, API/20261204-055056-s92r-prior/docs/drafts/item6_v1/PRIOR_RECORD_LL12_LL14_20261204.md, 50d8629c), unlanded; land it, then write the integration plan owed at :67 |`
4. W6: `| — | Loop overview v1.1 (Beta v1.0 + Alpha corrections + commit-pinned status appendix, endorsed X-LOOP-OVERVIEW R1 Q2) unlanded at SUB/20261128-161320-s9a_overviewdoc/docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_1.md (5850b234); owner: land (rebase appendix) or drop |`
5. W7: `| — | File-hash policy wording for CLAUDE.md rule 9 and AGENTS.md (owner accepted 2026-12-02 07:55) and the "superseded" header for the 21 TODO_MASTER_* files (owner yes 11:56) never landed; patch SUB/…-s53d_todolines2/docs/drafts/hash_policy_v1/TODO_AND_POLICY_WORDING_V2_20261202.patch (8e3390b1); owner lands by hand (governed files) |`
6. W8: `| — | Open hash items, one line each per the owner's 11:16 ruling: B8/P1 WATCHER Step 2 pin by default; H1-H5 WATCHER compares hashes; survey B12-B15, C6-C8; s49x A3 survivors_sha256 dropped at promotion, A4 new_draw.flag unhashed, A5 hash-fields suite not standing; Step 3 off writes no record; two hash text forms. Drafted in the s53d patch; re-check against aa29a31, then add |`
7. W9: `| — | Check against 2b71e40 the s53d-drafted rows (ROCM_HOSTNAMES with re-addressing; TFM_RIG_PROFILE=config + set id not refused; result-path drift ml_coordinator_config vs distributed_config; Step 2 worker sha per rig; DeepSeek fallback); add those still open |`
8. W10: `| — | Old bare-metal address cleanup beyond O-6: maps SUB/20261201-213053-s39a_addrmap_repo/docs/drafts/addr_v1/ (md + CSV, 1,973 rows) and SUB/20261201-213055-s39b_addrmap_hosts/…/MAP_OLD_ADDRESSES_HOSTS_20261201.md; land the maps, then owner rules on the CLAUDE.md text and per-file changes (OWNER_RULING_lift_baremetal_address_rule_20261201.txt) |`
9. W11: `| — | Rig diagnoses 2026-12-01 (s41): .121 amdgpu.conf (owner yes 22:01, applied state unverified), boot-notify DNS failure on every boot, rig-6600b four cards powered with GPU PSU off (owner wiring check); DIAG files in SUB/20261201-21432{5,6}-s41_rig-6600{,b}/docs/drafts/rigs_v1/; land them |`
10. W12: `| — | Observation Console O0 source reconciliation (SUB/20261130-072538-s20a_consoleO0/docs/drafts/console_v1/O0_RECONCILIATION_20261130.md, 1f486926) unlanded; land it and point the Console line at :100 to it |`
11. W15: `| — | Step 2 feature contract (utils/feature_contract.py, fails closed on renamed/missing features) and step2_parity_compare.py on branch step2-repair 930fa8b, not on main; port onto item 4's --step2-apply path or retire (relates to P0-A, :270) |`
12. W16: `| — | Step 2 diagnostic harness + selftest (scripts/diagnostics/step2_diagnostic_harness.py ca642042, branches pwc-offset 9809d7e / step2-repair 930fa8b), cited by DRAFT_STEP2_DIAGNOSTIC_HARNESS_20261122.md on main; owner: land or keep as draft |`
13. W17: `| — | ch14-learn records READY_LOOP_LEARN_W1A, _W2, READY_WHAT_MOVES, READY_WHY_BLOCK0 (branch ch14-learn 7368f34) cited by LEADS L-10..L-15 and READY_LAND_LL6/LL_SWITCHES; land docs-only on owner yes |`
14. W18: `| — | LL-7/LL-8 build records (READY_LL7, READY_LL8, two manifests) and the unsent X-LL7-LL8 R2 closing note in API/20261126-171331-fix2-ll8-anorm/docs/drafts/loop_v1/; land docs-only; owner decides whether the closing note is sent |`
15. W19: `| — | PM record index (branch pm-record 6a09251, docs/drafts/masking_v1/PM_RECORD_INDEX_20261123.md) held at ef272cc pending owner Q1 (project separation); it carries the open PM skip-sweep "real exceeds both controls" line |`
16. W20: `| — | PWC backup step-1 report docs/CLAUDE_CODE_REPORT_PWC_BACKUP_STEP1.md (TW/pwc-step1, 99f8ec92), cited as not landed by SCOPE_PWC_FULL_BACKUP_20261119.md:53; land docs-only |`
17. W21: `| — | Restore three relay LEDGER rows (X-PWC-CACHE-RESET R1/R2, X-LEDGER-RELEASE R1) verbatim from TW/rig-gpu-fault/docs/exchange/LEDGER.md (2512bb2e) into main's LEDGER in date order |`
18. W22: `| — | api-agent 0.3.0 review records (READY_LAUNCHER_ROUTES V1-V4, ATTACK s56x/s59x, patches, proof evidence) only in SUB/20261202-*-s5[5-9]*, s6[01]l_*/docs/drafts/launcher_v1/; code landed in ~/claude-api-agents 9d00c9d; owner: archive in ~/claude-api-agents/docs or drop; record whether the READY V4 §7 VM101 smoke tests ran |`
19–30. E1–E12, one row each, all in this form:
    `| — | Cited evidence for <thread> (<files>) exists only in <folders>; main's <records> cite it by path/sha256. Copy into docs/drafts/<dir>/ (rename *.log to *.txt; .gitignore ignores *.log), check each against the cited sha256, land docs-only before any worktree prune; or record an owner decision that it stays off main |`
    with <thread> = grading link (E1), items 4/4b/4c (E2), Step 0 repair (E3), Unit W1 (E4), outcome K (E5),
    item 6 attacks and plan inputs (E6), Step 2-3 batch incl. READY_STEP23_BATCH_V2 (E7), Step 3 stale-chunk
    (E8), hash policy (E9), overview inputs (E10), CD-17 attack and s90p proof logs (E11), loop_v1 records
    (E12). Fields as in §2b.

Rows that exist but need a location added (not counted above): W13 R-22 plan (`:96`, add
`SUB/…-s15b_plan_r22/docs/drafts/r22_v1/`).

**Before any worktree or scratch cleanup:** the E rows must be resolved first. `TODO_CONSOLIDATED.md:100`
("temp folders and test copies are deleted") would otherwise delete evidence that landed records cite.

## Not searched

- Branches as such (task s93a), except where a worktree HEAD sits on one. `git stash` (0 entries).
- `/mnt/scratch/s91`, `/mnt/scratch/s92` (excluded by the task).
- Repos nested under another repo's `data/` or `logs/` (1,388; fixture and mutant repos).
- Files ignored by `.gitignore` outside `docs/` and `tests/` (for example a worktree's `logs/`, `data/`, `results/`).
- Under `~`: only TFM clones up to depth 4 (65 found and scanned). Not searched: `~/miner_*`, `~/gate12_*`,
  `~/backups`, `~/doc_updates_staging`, `~/dsh-scratch`, `~/gemini_reviews`, `~/automation_tb_loop`,
  `~/claude-api-agents` (only its log and status were read), `~/tfm_worktrees/_review` and `_read` (non-git;
  agents read single files there), and other non-git folders.
- The Zeus host, `.127`, ser8, the rigs, the private repository's other branches, project files not in the
  repository (for example `TFM_HASH_POLICY_TRACKER`), and `logs/e2e_session/` beyond the files named here.
- Content not hand-diffed: the ~12 `test_selfplay_nn.py` variants (s3*/s4*), whether every cited sha256 in the E
  rows matches the scratch file (sampled: ATTACK_4B, W2GATE, FLAGSGATE, 4C FIX2–4 matched), and the s9a
  `PROJECT_FILE_CATALOG.md` edit 36e60b22.
- Process note: two reading agents each made a throwaway temp file (`/dev/shm/s93bD_names`, `/tmp/.x`) and
  removed it. The lead's working files are in `/tmp/s93b_*` (scan JSON, dossiers). None is cited as evidence.

## Appendix: every folder

Columns: status counts S = same as main, D = differs, N = not on main, X = deleted; after "/" = non-runtime files
whose content was never on main. Group = task name from the folder name. Rows tagged "[same folder via
~/tfm_worktrees symlink]" are duplicates and not counted in §1.

| Folder | HEAD | HEAD on main | status S/D/N/X / never-on-main non-artifact | Result | Group |
|---|---|---|---|---|---|
| `/home/michael/.local/state/api-agents/worktrees/20261125-234007-postland-ch14-ba1d73e` | ba1d73e60 | yes | S0 D0 N0 X0 / 0 | CLEAN | postland-ch14-ba1d73e |
| `/home/michael/.local/state/api-agents/worktrees/20261126-065026-verify-g1-933a4a0` | 933a4a08a | yes | S0 D0 N2 X0 / 2 | WORK NOT ON MAIN (candidate) | verify-g1-933a4a0 |
| `/home/michael/.local/state/api-agents/worktrees/20261126-065026-verify-g2-933a4a0` | 933a4a08a | yes | S0 D0 N2 X0 / 2 | WORK NOT ON MAIN (candidate) | verify-g2-933a4a0 |
| `/home/michael/.local/state/api-agents/worktrees/20261126-065026-verify-ll78-933a4a0` | 933a4a08a | yes | S0 D0 N0 X0 / 0 | CLEAN | verify-ll78-933a4a0 |
| `/home/michael/.local/state/api-agents/worktrees/20261126-070805-build-benching-switch-933a4a0` | 933a4a08a | yes | S2 D6 N1 X0 / 5 | WORK NOT ON MAIN (candidate) | build-benching-switch-933a4a0 |
| `/home/michael/.local/state/api-agents/worktrees/20261126-071516-fix-g2-grade-scope-933a4a0` | 933a4a08a | yes | S1 D2 N0 X0 / 2 | WORK NOT ON MAIN (candidate) | fix-g2-grade-scope-933a4a0 |
| `/home/michael/.local/state/api-agents/worktrees/20261126-072326-plan-ll78-rev-933a4a0` | 933a4a08a | yes | S0 D0 N0 X0 / 0 | CLEAN | plan-ll78-rev-933a4a0 |
| `/home/michael/.local/state/api-agents/worktrees/20261126-074830-pkg-benching-g2-watcher-933a4a0` | 933a4a08a | yes | S3 D14 N2 X0 / 14 | WORK NOT ON MAIN (candidate) | pkg-benching-g2-watcher-933a4a0 |
| `/home/michael/.local/state/api-agents/worktrees/20261126-090310-fixpass-benching-7f28109` | 7f281095c | yes | S7 D11 N2 X0 / 2 | WORK NOT ON MAIN (candidate) | fixpass-benching-7f28109 |
| `/home/michael/.local/state/api-agents/worktrees/20261126-104153-build-ll7-ll8-087bc36` | 087bc366f | yes | S1 D4 N5 X0 / 8 | WORK NOT ON MAIN (candidate) | build-ll7-ll8-087bc36 |
| `/home/michael/.local/state/api-agents/worktrees/20261126-104153-fix-flake-bench-087bc36` | 087bc366f | yes | S1 D0 N0 X0 / 0 | SAME AS MAIN | fix-flake-bench-087bc36 |
| `/home/michael/.local/state/api-agents/worktrees/20261126-104153-survey-rig-ready-087bc36` | 087bc366f | yes | S0 D0 N0 X0 / 0 | CLEAN | survey-rig-ready-087bc36 |
| `/home/michael/.local/state/api-agents/worktrees/20261126-110434-prep-run-i-087bc36` | 087bc366f | yes | S0 D0 N0 X0 / 0 | CLEAN | prep-run-i-087bc36 |
| `/home/michael/.local/state/api-agents/worktrees/20261126-114920-plan-6p2-safe-scraper` | aefdd74cb | yes | S0 D0 N0 X0 / 0 | CLEAN | plan-6p2-safe-scraper |
| `/home/michael/.local/state/api-agents/worktrees/20261126-114920-test-scraper-viable` | aefdd74cb | yes | S0 D0 N0 X0 / 0 | CLEAN | test-scraper-viable |
| `/home/michael/.local/state/api-agents/worktrees/20261126-120509-test-alt-draw-sources` | aefdd74cb | yes | S0 D0 N0 X0 / 0 | CLEAN | test-alt-draw-sources |
| `/home/michael/.local/state/api-agents/worktrees/20261126-122237-compare-full-history` | aefdd74cb | yes | S0 D0 N0 X0 / 0 | CLEAN | compare-full-history |
| `/home/michael/.local/state/api-agents/worktrees/20261126-122628-research-adm-switch-date` | aefdd74cb | yes | S0 D0 N0 X0 / 0 | CLEAN | research-adm-switch-date |
| `/home/michael/.local/state/api-agents/worktrees/20261126-123315-fetch-deep-history` | aefdd74cb | yes | S0 D0 N0 X0 / 0 | CLEAN | fetch-deep-history |
| `/home/michael/.local/state/api-agents/worktrees/20261126-132128-write-scraper-rev5` | aefdd74cb | yes | S0 D0 N0 X0 / 0 | CLEAN | write-scraper-rev5 |
| `/home/michael/.local/state/api-agents/worktrees/20261126-140421-write-scraper-rev6` | 95fa8fa85 | yes | S0 D0 N0 X0 / 0 | CLEAN | write-scraper-rev6 |
| `/home/michael/.local/state/api-agents/worktrees/20261126-153649-fix-ll8-beta-r1` | 95fa8fa85 | yes | S2 D3 N6 X0 / 8 | WORK NOT ON MAIN (candidate) | fix-ll8-beta-r1 |
| `/home/michael/.local/state/api-agents/worktrees/20261126-171331-fix2-ll8-anorm` | 95fa8fa85 | yes | S2 D3 N5 X0 / 5 | WORK NOT ON MAIN (candidate) | fix2-ll8-anorm |
| `/home/michael/.local/state/api-agents/worktrees/20261126-213336-build-w1` | a85adb196 | yes | S3 D3 N2 X0 / 2 | WORK NOT ON MAIN (candidate) | build-w1 |
| `/home/michael/.local/state/api-agents/worktrees/20261127-175057-s3a-selfplay-record` | 33f21ea0d | yes | S0 D0 N0 X0 / 0 | CLEAN | s3a-selfplay-record |
| `/home/michael/.local/state/api-agents/worktrees/20261127-175100-s3b-shared-path` | 33f21ea0d | yes | S0 D0 N0 X0 / 0 | CLEAN | s3b-shared-path |
| `/home/michael/.local/state/api-agents/worktrees/20261127-175100-s4c-step2-record` | 33f21ea0d | yes | S0 D0 N0 X0 / 0 | CLEAN | s4c-step2-record |
| `/home/michael/.local/state/api-agents/worktrees/20261127-191850-s3d-design` | 33f21ea0d | yes | S1 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s3d-design |
| `/home/michael/.local/state/api-agents/worktrees/20261127-191851-s6e-step6-stub` | 33f21ea0d | yes | S0 D0 N0 X0 / 0 | CLEAN | s6e-step6-stub |
| `/home/michael/.local/state/api-agents/worktrees/20261127-195143-s3e-build` | 33f21ea0d | yes | S3 D3 N0 X0 / 3 | WORK NOT ON MAIN (candidate) | s3e-build |
| `/home/michael/.local/state/api-agents/worktrees/20261127-195144-s3f-tests` | 33f21ea0d | yes | S1 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s3f-tests |
| `/home/michael/.local/state/api-agents/worktrees/20261127-195816-s6g-paths` | 33f21ea0d | yes | S0 D0 N0 X0 / 0 | CLEAN | s6g-paths |
| `/home/michael/.local/state/api-agents/worktrees/20261127-205617-s3g-attack` | 33f21ea0d | yes | S3 D4 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s3g-attack |
| `/home/michael/.local/state/api-agents/worktrees/20261127-213445-s3h-fixcode` | 33f21ea0d | yes | S5 D3 N0 X0 / 3 | WORK NOT ON MAIN (candidate) | s3h-fixcode |
| `/home/michael/.local/state/api-agents/worktrees/20261127-213447-s3i-fixsuite` | 33f21ea0d | yes | S3 D4 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s3i-fixsuite |
| `/home/michael/.local/state/api-agents/worktrees/20261127-235224-s3j-fix2code` | 33f21ea0d | yes | S5 D4 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s3j-fix2code |
| `/home/michael/.local/state/api-agents/worktrees/20261127-235224-s3k-fix2suite` | 33f21ea0d | yes | S5 D4 N0 X0 / 3 | WORK NOT ON MAIN (candidate) | s3k-fix2suite |
| `/home/michael/.local/state/api-agents/worktrees/20261127-235225-s3l-stale-tests` | 33f21ea0d | yes | S1 D3 N0 X0 / 3 | WORK NOT ON MAIN (candidate) | s3l-stale-tests |
| `/home/michael/.local/state/api-agents/worktrees/20261128-004943-s3m-attack2` | 33f21ea0d | yes | S18 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s3m-attack2 |
| `/home/michael/.local/state/api-agents/worktrees/20261128-004944-s3n-mockgate` | 33f21ea0d | yes | S18 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s3n-mockgate |
| `/home/michael/.local/state/api-agents/worktrees/20261128-051638-s3o-fix3code` | 33f21ea0d | yes | S18 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s3o-fix3code |
| `/home/michael/.local/state/api-agents/worktrees/20261128-051638-s3p-fix3suite` | 33f21ea0d | yes | S18 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s3p-fix3suite |
| `/home/michael/.local/state/api-agents/worktrees/20261128-053441-s3q-guardcode` | 33f21ea0d | yes | S1 D2 N0 X0 / 2 | WORK NOT ON MAIN (candidate) | s3q-guardcode |
| `/home/michael/.local/state/api-agents/worktrees/20261128-053441-s3r-guardtest` | 33f21ea0d | yes | S1 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s3r-guardtest |
| `/home/michael/.local/state/api-agents/worktrees/20261128-061248-s3s-h4gate` | 33f21ea0d | yes | S22 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s3s-h4gate |
| `/home/michael/.local/state/api-agents/worktrees/20261128-065821-s3u-h5gate` | 33f21ea0d | yes | S24 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s3u-h5gate |
| `/home/michael/.local/state/api-agents/worktrees/20261202-165612-s62f_prooffixup` | d6b4235af | yes | S41 D13 N2 X0 / 8 | WORK NOT ON MAIN (candidate) | s62f_prooffixup |
| `/home/michael/.local/state/api-agents/worktrees/20261202-172422-s62x_fixupattack` | d6b4235af | yes | S41 D13 N1 X0 / 7 | WORK NOT ON MAIN (candidate) | s62x_fixupattack |
| `/home/michael/.local/state/api-agents/worktrees/20261202-172424-s62p_fixupproof` | d6b4235af | yes | S0 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s62p_fixupproof |
| `/home/michael/.local/state/api-agents/worktrees/20261202-175214-s63b_betarequests` | d6b4235af | yes | S0 D0 N3 X0 / 1 | WORK NOT ON MAIN (candidate) | s63b_betarequests |
| `/home/michael/.local/state/api-agents/worktrees/20261202-185508-s64f_hashr2fix` | d6b4235af | yes | S41 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s64f_hashr2fix |
| `/home/michael/.local/state/api-agents/worktrees/20261202-190506-s65t_headpin` | 71fc1693b | yes | S0 D0 N0 X0 / 0 | CLEAN | s65t_headpin |
| `/home/michael/.local/state/api-agents/worktrees/20261202-194453-s64f_hashr2fix` | d6b4235af | yes | S43 D11 N2 X0 / 6 | WORK NOT ON MAIN (candidate) | s64f_hashr2fix |
| `/home/michael/.local/state/api-agents/worktrees/20261202-194456-s65t_headpin` | 71fc1693b | yes | S1 D1 N2 X0 / 2 | WORK NOT ON MAIN (candidate) | s65t_headpin |
| `/home/michael/.local/state/api-agents/worktrees/20261202-212605-s66x_hashr2attack` | d6b4235af | yes | S43 D11 N52 X0 / 47 | WORK NOT ON MAIN (candidate) | s66x_hashr2attack |
| `/home/michael/.local/state/api-agents/worktrees/20261202-212607-s66p_hashland71proof` | 71fc1693b | yes | S0 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s66p_hashland71proof |
| `/home/michael/.local/state/api-agents/worktrees/20261202-214133-s67f_hashr3fix` | d6b4235af | yes | S44 D12 N53 X0 / 47 | WORK NOT ON MAIN (candidate) | s67f_hashr3fix |
| `/home/michael/.local/state/api-agents/worktrees/20261202-224305-s68x_hashr3attack` | d6b4235af | yes | S44 D12 N31 X0 / 15 | WORK NOT ON MAIN (candidate) | s68x_hashr3attack |
| `/home/michael/.local/state/api-agents/worktrees/20261202-224307-s68p_hashland71proof` | 71fc1693b | yes | S0 D0 N2 X0 / 2 | WORK NOT ON MAIN (candidate) | s68p_hashland71proof |
| `/home/michael/.local/state/api-agents/worktrees/20261202-231024-s69f_hashr4fix` | d6b4235af | yes | S45 D11 N14 X0 / 11 | WORK NOT ON MAIN (candidate) | s69f_hashr4fix |
| `/home/michael/.local/state/api-agents/worktrees/20261202-235537-s70x_hashr4attack` | d6b4235af | yes | S45 D11 N24 X0 / 17 | WORK NOT ON MAIN (candidate) | s70x_hashr4attack |
| `/home/michael/.local/state/api-agents/worktrees/20261202-235539-s70p_hashland71proof` | 71fc1693b | yes | S0 D0 N44 X0 / 42 | WORK NOT ON MAIN (candidate) | s70p_hashland71proof |
| `/home/michael/.local/state/api-agents/worktrees/20261203-002822-s71f_hashr5fix` | d6b4235af | yes | S48 D8 N10 X0 / 11 | WORK NOT ON MAIN (candidate) | s71f_hashr5fix |
| `/home/michael/.local/state/api-agents/worktrees/20261203-011900-s72p_hashfinalproof` | 71fc1693b | yes | S0 D0 N2 X0 / 2 | WORK NOT ON MAIN (candidate) | s72p_hashfinalproof |
| `/home/michael/.local/state/api-agents/worktrees/20261203-023223-s73b_betar2request` | 71fc1693b | yes | S0 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s73b_betar2request |
| `/home/michael/.local/state/api-agents/worktrees/20261203-074905-s75d_runbook06` | aa29a315e | yes | S0 D0 N2 X0 / 2 | WORK NOT ON MAIN (candidate) | s75d_runbook06 |
| `/home/michael/.local/state/api-agents/worktrees/20261203-074908-s76r_ready06` | aa29a315e | yes | S1 D0 N0 X0 / 0 | SAME AS MAIN | s76r_ready06 |
| `/home/michael/.local/state/api-agents/worktrees/20261203-080834-s77d_runbook06merge` | aa29a315e | yes | S0 D1 N1 X0 / 2 | WORK NOT ON MAIN (candidate) | s77d_runbook06merge |
| `/home/michael/.local/state/api-agents/worktrees/20261203-093735-s78d_runbook06single` | aa29a315e | yes | S0 D2 N0 X0 / 2 | WORK NOT ON MAIN (candidate) | s78d_runbook06single |
| `/home/michael/.local/state/api-agents/worktrees/20261203-100948-s79x_runbook06check` | aa29a315e | yes | S1 D0 N0 X0 / 0 | SAME AS MAIN | s79x_runbook06check |
| `/home/michael/.local/state/api-agents/worktrees/20261203-102920-s80d_runbook06fix` | aa29a315e | yes | S1 D2 N0 X0 / 2 | WORK NOT ON MAIN (candidate) | s80d_runbook06fix |
| `/home/michael/.local/state/api-agents/worktrees/20261203-113103-s81b_stalechunkfix` | e67ea98ee | yes | S4 D7 N1 X0 / 8 | WORK NOT ON MAIN (candidate) | s81b_stalechunkfix |
| `/home/michael/.local/state/api-agents/worktrees/20261203-113105-s82r_stalechunkrepro` | e67ea98ee | yes | S1 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s82r_stalechunkrepro |
| `/home/michael/.local/state/api-agents/worktrees/20261203-123434-s83b_stalechunkf` | e67ea98ee | yes | S6 D9 N1 X0 / 10 | WORK NOT ON MAIN (candidate) | s83b_stalechunkf |
| `/home/michael/.local/state/api-agents/worktrees/20261203-123435-s84x_stalechunkattack` | e67ea98ee | yes | S4 D7 N7 X0 / 14 | WORK NOT ON MAIN (candidate) | s84x_stalechunkattack |
| `/home/michael/.local/state/api-agents/worktrees/20261203-141428-s85a_stalechunkgates` | e67ea98ee | yes | S5 D7 N1 X0 / 8 | WORK NOT ON MAIN (candidate) | s85a_stalechunkgates |
| `/home/michael/.local/state/api-agents/worktrees/20261203-141431-s85b_oldsuites` | e67ea98ee | yes | S9 D4 N1 X0 / 5 | WORK NOT ON MAIN (candidate) | s85b_oldsuites |
| `/home/michael/.local/state/api-agents/worktrees/20261203-141434-s86r_u34read` | e67ea98ee | yes | S1 D0 N0 X0 / 0 | SAME AS MAIN | s86r_u34read |
| `/home/michael/.local/state/api-agents/worktrees/20261203-141437-s87d_landingdocs` | e67ea98ee | yes | S3 D1 N1 X0 / 2 | WORK NOT ON MAIN (candidate) | s87d_landingdocs |
| `/home/michael/.local/state/api-agents/worktrees/20261203-152847-s88x_attackv4` | e67ea98ee | yes | S11 D5 N6 X0 / 11 | WORK NOT ON MAIN (candidate) | s88x_attackv4 |
| `/home/michael/.local/state/api-agents/worktrees/20261203-154709-s89a_attack2fixes` | e67ea98ee | yes | S13 D3 N1 X0 / 4 | WORK NOT ON MAIN (candidate) | s89a_attack2fixes |
| `/home/michael/.local/state/api-agents/worktrees/20261203-191011-s90r-lane3-record` | 2aa1d7cc7 | yes | S0 D0 N0 X0 / 0 | CLEAN | s90r-lane3-record |
| `/home/michael/.local/state/api-agents/worktrees/20261203-191012-s90c-lane3-code` | 2aa1d7cc7 | yes | S0 D0 N0 X0 / 0 | CLEAN | s90c-lane3-code |
| `/home/michael/.local/state/api-agents/worktrees/20261203-202119-s91a-recon` | 2aa1d7cc7 | yes | S0 D0 N0 X0 / 0 | CLEAN | s91a-recon |
| `/home/michael/.local/state/api-agents/worktrees/20261203-202120-s91b-recon` | 2aa1d7cc7 | yes | S0 D0 N0 X0 / 0 | CLEAN | s91b-recon |
| `/home/michael/.local/state/api-agents/worktrees/20261203-202121-s91c-recon` | 2aa1d7cc7 | yes | S0 D0 N0 X0 / 0 | CLEAN | s91c-recon |
| `/home/michael/.local/state/api-agents/worktrees/20261203-202122-s91d-recon` | 2aa1d7cc7 | yes | S0 D0 N0 X0 / 0 | CLEAN | s91d-recon |
| `/home/michael/.local/state/api-agents/worktrees/20261203-211756-s90a-practice-lib` | f66b5347b | yes | S2 D2 N0 X0 / 2 | WORK NOT ON MAIN (candidate) | s90a-practice-lib |
| `/home/michael/.local/state/api-agents/worktrees/20261203-211756-s90b-cd17-trend` | f66b5347b | yes | S4 D0 N0 X0 / 0 | SAME AS MAIN | s90b-cd17-trend |
| `/home/michael/.local/state/api-agents/worktrees/20261203-211757-s90c-ll13-lineage` | f66b5347b | yes | S3 D0 N0 X0 / 0 | SAME AS MAIN | s90c-ll13-lineage |
| `/home/michael/.local/state/api-agents/worktrees/20261203-211758-s90d-random-screen` | f66b5347b | yes | S0 D3 N5 X0 / 8 | WORK NOT ON MAIN (candidate) | s90d-random-screen |
| `/home/michael/.local/state/api-agents/worktrees/20261203-215033-s90ax-attack` | f66b5347b | yes | S2 D3 N0 X0 / 3 | WORK NOT ON MAIN (candidate) | s90ax-attack |
| `/home/michael/.local/state/api-agents/worktrees/20261203-215034-s90bx-attack` | f66b5347b | yes | S1 D3 N2 X0 / 5 | WORK NOT ON MAIN (candidate) | s90bx-attack |
| `/home/michael/.local/state/api-agents/worktrees/20261203-215034-s90cx-attack` | f66b5347b | yes | S1 D3 N0 X0 / 3 | WORK NOT ON MAIN (candidate) | s90cx-attack |
| `/home/michael/.local/state/api-agents/worktrees/20261203-215035-s90dx-attack` | f66b5347b | yes | S0 D3 N6 X0 / 9 | WORK NOT ON MAIN (candidate) | s90dx-attack |
| `/home/michael/.local/state/api-agents/worktrees/20261204-055056-s92r-prior` | 7cd415875 | yes | S0 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s92r-prior |
| `/home/michael/.local/state/api-agents/worktrees/20261204-070457-s93a-branches` | 7cd415875 | yes | S0 D0 N0 X0 / 0 | CLEAN | s93a-branches |
| `/home/michael/.local/state/api-agents/worktrees/20261204-070458-s93b-worktrees` | 7cd415875 | yes | S0 D0 N0 X0 / 0 | CLEAN | s93b-worktrees |
| `/home/michael/distributed_prng_analysis` | 7cd415875 | yes | S0 D0 N0 X0 / 0 | CLEAN | distributed_prng_analysis |
| `/home/michael/onecard_a24_20261124` | 41ad5091e | yes | S0 D0 N0 X0 / 0 | CLEAN | onecard_a24_20261124 |
| `/home/michael/onecard_a24r_20261124` | 41ad5091e | yes | S0 D0 N0 X0 / 0 | CLEAN | onecard_a24r_20261124 |
| `/home/michael/onecard_q26_20261124` | 41ad5091e | yes | S0 D0 N0 X0 / 0 | CLEAN | onecard_q26_20261124 |
| `/home/michael/onecard_r24_20261124` | 41ad5091e | yes | S0 D0 N0 X0 / 0 | CLEAN | onecard_r24_20261124 |
| `/home/michael/onecard_s24_20261124` | 41ad5091e | yes | S0 D0 N0 X0 / 0 | CLEAN | onecard_s24_20261124 |
| `/home/michael/onecard_s26_20261124` | 41ad5091e | yes | S0 D0 N0 X0 / 0 | CLEAN | onecard_s26_20261124 |
| `/home/michael/skipsw_run_i` | 95fa8fa85 | yes | S0 D0 N0 X0 / 0 | CLEAN | skipsw_run_i |
| `/home/michael/skipsw_run_off` | 00e2ee742 | yes | S0 D0 N0 X0 / 0 | CLEAN | skipsw_run_off |
| `/home/michael/skipsw_run_on` | 00e2ee742 | yes | S0 D0 N0 X0 / 0 | CLEAN | skipsw_run_on |
| `/home/michael/skipsw_run_on250` | 00e2ee742 | yes | S0 D0 N0 X0 / 0 | CLEAN | skipsw_run_on250 |
| `/home/michael/skipsw_run_on32` | 00e2ee742 | yes | S0 D0 N0 X0 / 0 | CLEAN | skipsw_run_on32 |
| `/home/michael/skipsw_run_thr3030` | 00e2ee742 | yes | S0 D0 N0 X0 / 0 | CLEAN | skipsw_run_thr3030 |
| `/home/michael/skipsw_run_thr3838` | 00e2ee742 | yes | S0 D0 N0 X0 / 0 | CLEAN | skipsw_run_thr3838 |
| `/home/michael/skipsw_run_thr4738` | 00e2ee742 | yes | S0 D0 N0 X0 / 0 | CLEAN | skipsw_run_thr4738 |
| `/home/michael/skipsw_run_thr4738n` | 00e2ee742 | yes | S0 D0 N0 X0 / 0 | CLEAN | skipsw_run_thr4738n |
| `/home/michael/stage4_run_miner` | 6eafad9df | yes | S0 D0 N0 X0 / 0 | CLEAN | stage4_run_miner |
| `/home/michael/stage4_run_pwc` | 6eafad9df | yes | S0 D0 N0 X0 / 0 | CLEAN | stage4_run_pwc |
| `/home/michael/stage4_run_pwc2` | b9b990c86 | yes | S0 D0 N0 X0 / 0 | CLEAN | stage4_run_pwc2 |
| `/home/michael/tfm_worktrees/1b_step6_nn` | a85adb196 | yes | S3 D6 N0 X0 / 0 | SAME AS MAIN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/_scratch_a3v4` | 33f21ea0d | yes | S23 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/anchor-brief2` | abdf9f7f8 | yes | S2 D1 N0 X0 / 0 | SAME AS MAIN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/ch14-diag` | 1ba3d6f69 | NO | S0 D0 N0 X0 / 6 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/ch14-learn` | 7368f34d7 | NO | S0 D0 N0 X0 / 10 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/ch14diag-land` | 7f4505aac | yes | S9 D9 N1 X0 / 4 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/ch14diag-land2` | 579dbb7e5 | yes | S10 D8 N5 X0 / 3 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/check0_33f21ea` | 33f21ea0d | yes | S0 D2 N1 X0 / 2 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/docs-a` | 03f371282 | yes | S12 D0 N0 X0 / 0 | SAME AS MAIN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/docs-b` | 03f371282 | yes | S2 D4 N0 X0 / 0 | SAME AS MAIN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/docs-loop` | 41ad5091e | yes | S2 D2 N0 X0 / 0 | SAME AS MAIN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/e2e-grader` | d52e84b28 | NO | S2 D1 N0 X0 / 2 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/e2e-map` | 953bcf405 | NO | S16 D2 N3 X0 / 12 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/e2e-vote` | 3c1f23f01 | NO | S4 D3 N0 X0 / 4 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/fixcheck_33f21ea` | 33f21ea0d | yes | S4 D3 N0 X0 / 3 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/gpu-fault-history` | 3579088b8 | yes | S2 D0 N0 X0 / 0 | SAME AS MAIN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/grader-dup-draw` | bce64073d | yes | S4 D2 N0 X0 / 0 | SAME AS MAIN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/leads-tidy` | 7cac1056e | yes | S2 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/ll6-land` | 7f4505aac | yes | S4 D3 N3 X0 / 2 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/miner-stall` | 7b9184a95 | yes | S15 D8 N0 X0 / 0 | SAME AS MAIN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/miner-stall-b11b6fd` | b11b6fde7 | yes | S6 D0 N0 X0 / 0 | SAME AS MAIN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/miner-stall-base` | 7b9184a95 | yes | S1 D0 N0 X0 / 0 | SAME AS MAIN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/miner-start` | b11b6fde7 | yes | S12 D11 N0 X0 / 0 | SAME AS MAIN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/owner_land` | 5e100b34c | yes | S3 D0 N0 X0 / 0 | SAME AS MAIN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/pm-record` | 6a0925183 | NO | S0 D0 N0 X0 / 1 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/practice-streams` | f2c3b1e81 | NO | S0 D0 N0 X0 / 4 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/pwc-backup` | 9034af842 | yes | S2 D0 N0 X0 / 0 | SAME AS MAIN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/pwc-offset` | 9809d7ef0 | NO | S0 D0 N0 X0 / 4 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/pwc-step1` | 976a6dba6 | yes | S3 D3 N1 X0 / 4 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/registry-repair` | 7f4505aac | yes | S17 D2 N2 X0 / 0 | SAME AS MAIN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/rig-gpu-fault` | 3579088b8 | yes | S109 D5 N1 X0 / 1 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/rm_gates` | fbd826445 | yes | S5 D0 N0 X0 / 0 | SAME AS MAIN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/rm_reads` | 30d94bd09 | yes | S1 D0 N0 X0 / 0 | SAME AS MAIN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/run4-prep` | 347b03699 | yes | S2 D0 N0 X0 / 0 | SAME AS MAIN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/screen-dupdraw` | b2b76fbf4 | yes | S3 D0 N0 X0 / 0 | SAME AS MAIN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/selfplay-nn` | 133819445 | NO | S0 D0 N0 X0 / 15 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/step1-credit-wal` | c47680a24 | yes | S8 D2 N0 X0 / 0 | SAME AS MAIN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/step1-credit-wal-base` | c47680a24 | yes | S0 D0 N0 X0 / 0 | CLEAN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/step1_rerun_a` | 87b318214 | yes | S1 D0 N0 X0 / 0 | SAME AS MAIN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/step1_search` | 76739247e | yes | S5 D8 N0 X0 / 0 | SAME AS MAIN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/step2-repair` | 930fa8b3b | NO | S0 D0 N0 X0 / 45 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/sub/20261128-061336-s3t-attack3` | 33f21ea0d | yes | S22 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/sub/20261128-083043-s3v_h6code` | 33f21ea0d | yes | S28 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/sub/20261128-083046-s3w_h6suite` | 33f21ea0d | yes | S28 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/sub/20261128-083048-s3x_h6stale` | 33f21ea0d | yes | S31 D5 N0 X0 / 4 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/sub/20261128-083050-s3y_s0record` | 33f21ea0d | yes | S1 D0 N0 X0 / 0 | SAME AS MAIN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/sub/20261128-085851-s3z_h6gates` | 33f21ea0d | yes | S37 D5 N0 X0 / 3 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/sub/20261128-085854-s4a_attack4` | 33f21ea0d | yes | S37 D5 N0 X0 / 3 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/sub/20261128-092813-s4b_h7code` | 33f21ea0d | yes | S40 D5 N0 X0 / 1 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/sub/20261128-092815-s4c_h7suite` | 33f21ea0d | yes | S40 D5 N0 X0 / 3 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/sub/20261128-100027-s4d_h7gates` | f0d99df39 | yes | S42 D5 N0 X0 / 0 | SAME AS MAIN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/sub/20261128-104301-s5a_step0design` | f0d99df39 | yes | S0 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/volume_limit` | 76739247e | yes | S2 D3 N0 X0 / 0 | SAME AS MAIN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/w2_watcher_hook` | 5f6c1924a | yes | S4 D4 N2 X0 / 2 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/w3_binding_design` | 14815a794 | yes | S9 D5 N3 X0 / 2 | WORK NOT ON MAIN (candidate) [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/wp1_stage_a` | 0066b6e9a | yes | S1 D0 N0 X0 / 0 | SAME AS MAIN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/home/michael/tfm_worktrees/wp2_stage_a` | 0066b6e9a | yes | S1 D0 N0 X0 / 0 | SAME AS MAIN [same folder via ~/tfm_worktrees symlink] | tfm_worktrees |
| `/mnt/scratch/alpha_applycheck_abb7` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | alpha_applycheck_abb7 |
| `/mnt/scratch/alpha_wf/A` | abb7bc2a6 | yes | S16 D3 N0 X0 / 0 | SAME AS MAIN | alpha_wf |
| `/mnt/scratch/alpha_wf/B` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | alpha_wf |
| `/mnt/scratch/dsk_permtest_20261202/repo` | - | - |  | NO COMMITS (HEAD unborn) | dsk_permtest_20261202 |
| `/mnt/scratch/dsk_permtest_pro_20261202/repo` | - | - |  | NO COMMITS (HEAD unborn) | dsk_permtest_pro_20261202 |
| `/mnt/scratch/postland_71fc169` | 71fc1693b | yes | S0 D0 N0 X0 / 0 | CLEAN | postland_71fc169 |
| `/mnt/scratch/s12m_lanes/benching` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12m_lanes |
| `/mnt/scratch/s12m_lanes/c1` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12m_lanes |
| `/mnt/scratch/s12m_lanes/c2` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12m_lanes |
| `/mnt/scratch/s12m_lanes/ch14_land` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12m_lanes |
| `/mnt/scratch/s12m_lanes/ch14_land_seeded` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12m_lanes |
| `/mnt/scratch/s12m_lanes/ch14_w1` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12m_lanes |
| `/mnt/scratch/s12m_lanes/ch14_w2` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12m_lanes |
| `/mnt/scratch/s12m_lanes/e2e_step3` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12m_lanes |
| `/mnt/scratch/s12m_lanes/e2e_wf` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12m_lanes |
| `/mnt/scratch/s12m_lanes/e2e_wf_long` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12m_lanes |
| `/mnt/scratch/s12m_lanes/flag_bind` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12m_lanes |
| `/mnt/scratch/s12m_lanes/item4b` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12m_lanes |
| `/mnt/scratch/s12m_lanes/item4c` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12m_lanes |
| `/mnt/scratch/s12m_lanes/ll6` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12m_lanes |
| `/mnt/scratch/s12m_lanes/ll8` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12m_lanes |
| `/mnt/scratch/s12m_lanes/ll_fs` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12m_lanes |
| `/mnt/scratch/s12m_lanes/prng_enc` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12m_lanes |
| `/mnt/scratch/s12m_lanes/reach` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12m_lanes |
| `/mnt/scratch/s12m_lanes/registry` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12m_lanes |
| `/mnt/scratch/s12m_lanes/selfplay_nn` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12m_lanes |
| `/mnt/scratch/s12m_lanes/vmap_guard` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12m_lanes |
| `/mnt/scratch/s12m_lanes/vote` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12m_lanes |
| `/mnt/scratch/s12m_lanes/why_runner` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12m_lanes |
| `/mnt/scratch/s12o_lanes/c1` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12o_lanes |
| `/mnt/scratch/s12o_lanes/e2e_step3` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12o_lanes |
| `/mnt/scratch/s12o_lanes/item4b` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12o_lanes |
| `/mnt/scratch/s12o_lanes/item4c` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12o_lanes |
| `/mnt/scratch/s12o_lanes/reach` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12o_lanes |
| `/mnt/scratch/s12o_lanes/vmap_guard` | 12751d078 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12o_lanes |
| `/mnt/scratch/s50c_lanes/auto` | d6b4235af | yes | S19 D13 N0 X0 / 9 | WORK NOT ON MAIN (candidate) | s50c_lanes |
| `/mnt/scratch/s50c_lanes/b17` | d6b4235af | yes | S18 D14 N0 X0 / 10 | WORK NOT ON MAIN (candidate) | s50c_lanes |
| `/mnt/scratch/s50c_lanes/build` | d6b4235af | yes | S18 D14 N0 X0 / 10 | WORK NOT ON MAIN (candidate) | s50c_lanes |
| `/mnt/scratch/s50c_lanes/c1` | d6b4235af | yes | S18 D14 N0 X0 / 10 | WORK NOT ON MAIN (candidate) | s50c_lanes |
| `/mnt/scratch/s50c_lanes/c2` | d6b4235af | yes | S18 D14 N0 X0 / 10 | WORK NOT ON MAIN (candidate) | s50c_lanes |
| `/mnt/scratch/s50c_lanes/final_check` | d6b4235af | yes | S19 D13 N0 X0 / 9 | WORK NOT ON MAIN (candidate) | s50c_lanes |
| `/mnt/scratch/s50c_lanes/i4` | d6b4235af | yes | S18 D14 N0 X0 / 10 | WORK NOT ON MAIN (candidate) | s50c_lanes |
| `/mnt/scratch/s50c_lanes/i4b` | d6b4235af | yes | S18 D14 N0 X0 / 10 | WORK NOT ON MAIN (candidate) | s50c_lanes |
| `/mnt/scratch/s50c_lanes/i4c` | d6b4235af | yes | S18 D14 N0 X0 / 10 | WORK NOT ON MAIN (candidate) | s50c_lanes |
| `/mnt/scratch/s50c_lanes/prof` | d6b4235af | yes | S18 D14 N0 X0 / 10 | WORK NOT ON MAIN (candidate) | s50c_lanes |
| `/mnt/scratch/s50c_lanes/proof` | d6b4235af | yes | S18 D14 N0 X0 / 10 | WORK NOT ON MAIN (candidate) | s50c_lanes |
| `/mnt/scratch/s50c_lanes/s50c` | d6b4235af | yes | S18 D14 N0 X0 / 10 | WORK NOT ON MAIN (candidate) | s50c_lanes |
| `/mnt/scratch/s50c_lanes/selftest` | d6b4235af | yes | S18 D14 N0 X0 / 10 | WORK NOT ON MAIN (candidate) | s50c_lanes |
| `/mnt/scratch/s57f_lanes/auto` | d6b4235af | yes | S30 D7 N0 X0 / 0 | SAME AS MAIN | s57f_lanes |
| `/mnt/scratch/s57f_lanes/b17` | d6b4235af | yes | S30 D7 N0 X0 / 0 | SAME AS MAIN | s57f_lanes |
| `/mnt/scratch/s57f_lanes/build` | d6b4235af | yes | S30 D7 N0 X0 / 0 | SAME AS MAIN | s57f_lanes |
| `/mnt/scratch/s57f_lanes/c1` | d6b4235af | yes | S30 D7 N0 X0 / 0 | SAME AS MAIN | s57f_lanes |
| `/mnt/scratch/s57f_lanes/c2` | d6b4235af | yes | S30 D7 N0 X0 / 0 | SAME AS MAIN | s57f_lanes |
| `/mnt/scratch/s57f_lanes/i4` | d6b4235af | yes | S30 D7 N0 X0 / 0 | SAME AS MAIN | s57f_lanes |
| `/mnt/scratch/s57f_lanes/i4b` | d6b4235af | yes | S30 D7 N0 X0 / 0 | SAME AS MAIN | s57f_lanes |
| `/mnt/scratch/s57f_lanes/i4c` | d6b4235af | yes | S30 D7 N0 X0 / 0 | SAME AS MAIN | s57f_lanes |
| `/mnt/scratch/s57f_lanes/prof` | d6b4235af | yes | S30 D7 N0 X0 / 0 | SAME AS MAIN | s57f_lanes |
| `/mnt/scratch/s57f_lanes/proof` | d6b4235af | yes | S30 D7 N0 X0 / 0 | SAME AS MAIN | s57f_lanes |
| `/mnt/scratch/s57f_lanes/repro` | d6b4235af | yes | S30 D7 N0 X0 / 0 | SAME AS MAIN | s57f_lanes |
| `/mnt/scratch/s57f_lanes/s50c` | d6b4235af | yes | S30 D7 N0 X0 / 0 | SAME AS MAIN | s57f_lanes |
| `/mnt/scratch/s57f_lanes/s57f` | d6b4235af | yes | S30 D7 N0 X0 / 0 | SAME AS MAIN | s57f_lanes |
| `/mnt/scratch/s57f_lanes/selftest` | d6b4235af | yes | S30 D7 N0 X0 / 0 | SAME AS MAIN | s57f_lanes |
| `/mnt/scratch/s60p_proof/base_2eb65de` | 2eb65de4e | yes | S0 D0 N0 X0 / 0 | CLEAN | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/AD_pwc_backup_stage3` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/AD_s172_miner_seed_start` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/AD_s172_p05_dataset_authority` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/AD_seed_domain_cursor_amendment` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/AD_step1_search_record_stage1` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/AQ_s172_miner_seed_start` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_1b_step6_nn_refusal` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_b17` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_bench_switch_mutants` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_benching_switch` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_benching_switch_stdbt` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_c1` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_ch14_compare` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_ch14_diag_wave1` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_ch14_diag_wave2` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_ch14_single` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_ch14_wave1_mutants` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_ch14_wave2_mutants` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_chapter1_p0` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_e2e_step3_selftest` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_e2e_vote_harness` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_e2e_vote_ll5` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_e2e_vote_ordering` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_flag_model_binding` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_g2_grade_scope_fix` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_grading_code_gates` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_grading_link` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_grading_link_mutants` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_hash_b1_b6` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_hash_fields` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_i4` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_i4b` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_i4c` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_i6_applied_record` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_i6_c13_G` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_i6_c13_G_mut` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_i6_diaglevel` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_i6_diaglevel_mut` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_i6_entry` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_i6_entry_mut` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_i6_k3` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_i6_k3_mut` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_i6_laneA` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_i6_laneA_mut` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_i6_wiring` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_i6_wiring_mut` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_ll6_inference_bundle` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_ll7_signed_attribution` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_ll8_attribution_cycle` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_ll_feature_settings` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_miner_skip_switch` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_outcome_known_k125` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_outcome_known_k125_mutants` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_prng_encoding` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_prove_unchanged_outside` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_pwc_backup_stage3` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_registry` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_root_pg_script` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_s172_miner_seed_start` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_s172_p05_dataset_authority` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_s43r_profile` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_s50c_c5_c1` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_s57f` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_seed_domain_cursor_amendment` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_selfplay_nn` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_st23_auto` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_st23_build` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_st23_proof` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_step0_switches_item6c` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_step0_trse_repair` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_step1_screen` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_step1_search_record_stage1` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_step2_worker_c2` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_step5_old_vmap_guard` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_switch_check` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_todo_landing_check` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_watcher_safety` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_wf_selftest` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_why_flags_mutants` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_why_report_auto` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_why_report_flags` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_why_report_runner` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/A_window_anchor_b2` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/BD_pwc_backup_stage3` | d6b4235af | yes | S0 D0 N0 X0 / 0 | CLEAN | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/BD_s172_miner_seed_start` | d6b4235af | yes | S0 D0 N0 X0 / 0 | CLEAN | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/BD_s172_p05_dataset_authority` | d6b4235af | yes | S0 D0 N0 X0 / 0 | CLEAN | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/BD_seed_domain_cursor_amendment` | d6b4235af | yes | S0 D0 N0 X0 / 0 | CLEAN | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/BD_step1_search_record_stage1` | d6b4235af | yes | S0 D0 N0 X0 / 0 | CLEAN | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/B_benching_switch` | d6b4235af | yes | S0 D0 N0 X0 / 0 | CLEAN | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/B_benching_switch_stdbt` | d6b4235af | yes | S0 D0 N0 X0 / 0 | CLEAN | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/B_i6_entry` | d6b4235af | yes | S0 D0 N0 X0 / 0 | CLEAN | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/B_i6_entry_mut` | d6b4235af | yes | S0 D0 N0 X0 / 0 | CLEAN | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/B_ll6_inference_bundle` | d6b4235af | yes | S0 D0 N0 X0 / 0 | CLEAN | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/B_pwc_backup_stage3` | d6b4235af | yes | S0 D0 N0 X0 / 0 | CLEAN | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/B_registry` | d6b4235af | yes | S0 D0 N0 X0 / 0 | CLEAN | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/B_root_pg_script` | d6b4235af | yes | S0 D0 N0 X0 / 0 | CLEAN | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/B_s172_miner_seed_start` | d6b4235af | yes | S0 D0 N0 X0 / 0 | CLEAN | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/B_s172_p05_dataset_authority` | d6b4235af | yes | S0 D0 N0 X0 / 0 | CLEAN | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/B_seed_domain_cursor_amendment` | d6b4235af | yes | S0 D0 N0 X0 / 0 | CLEAN | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/B_step1_search_record_stage1` | d6b4235af | yes | S0 D0 N0 X0 / 0 | CLEAN | s60p_proof |
| `/mnt/scratch/s60p_proof/lanes/B_why_report_flags` | d6b4235af | yes | S0 D0 N0 X0 / 0 | CLEAN | s60p_proof |
| `/mnt/scratch/s60p_proof/tree` | d6b4235af | yes | S39 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry/E20A/ws` | d6b4235af | yes | S39 D14 N5 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry/E25/ws` | d6b4235af | yes | S39 D15 N12 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry/E31a/ws` | d6b4235af | yes | S39 D15 N10 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry/E31b/ws` | d6b4235af | yes | S39 D15 N10 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry/E41/ws` | d6b4235af | yes | S39 D15 N11 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry/E41S/ws` | d6b4235af | yes | S39 D14 N5 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry/E42/ws` | d6b4235af | yes | S39 D15 N11 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry/E42B/ws` | d6b4235af | yes | S39 D14 N4 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry/E42B_tamper/ws` | d6b4235af | yes | S39 D14 N5 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry/E43G/ws` | d6b4235af | yes | S39 D15 N13 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry/E44/ws` | d6b4235af | yes | S39 D15 N8 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry/E45P/ws` | d6b4235af | yes | S39 D15 N14 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry_mut/mutants/M_E41S_NOCHECK/E41S/ws` | d6b4235af | yes | S39 D15 N8 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry_mut/mutants/M_E41_NODES/E41/ws` | d6b4235af | yes | S39 D14 N4 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry_mut/mutants/M_E41_NODES/E41S/ws` | d6b4235af | yes | S39 D14 N5 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry_mut/mutants/M_E42_JUNK/E42/ws` | d6b4235af | yes | S39 D14 N6 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry_mut/mutants/M_E42_JUNK/E42B/ws` | d6b4235af | yes | S39 D14 N4 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry_mut/mutants/M_E42_JUNK/E42B_tamper/ws` | d6b4235af | yes | S39 D14 N5 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry_mut/mutants/M_E43G_JOURNAL/E43G/ws` | d6b4235af | yes | S39 D15 N13 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry_mut/mutants/M_E43G_NOLIVE/E43G/ws` | d6b4235af | yes | S39 D15 N12 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry_mut/mutants/M_HIDE_PENDING/E20A/ws` | d6b4235af | yes | S39 D15 N11 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry_mut/mutants/M_NOFLOCK/E44/ws` | d6b4235af | yes | S39 D15 N8 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry_mut/mutants/M_OPEN_TAIL_DROP/E31a/ws` | d6b4235af | yes | S39 D15 N10 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry_mut/mutants/M_PUB_LASTROW/E45P/ws` | d6b4235af | yes | S39 D15 N12 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry_mut/mutants/M_PUB_NOK1/E45P/ws` | d6b4235af | yes | S39 D15 N9 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry_mut/mutants/M_PUB_ORDER/E45P/ws` | d6b4235af | yes | S39 D15 N11 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_entry_mut/mutants/M_Q3_PENDING/E25/ws` | d6b4235af | yes | S39 D15 N12 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_wiring/W01/ws` | d6b4235af | yes | S39 D14 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_wiring/W02/ws` | d6b4235af | yes | S39 D14 N3 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_wiring/W02_control/clone` | d6b4235af | yes | S0 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_wiring/W03/good/ws` | d6b4235af | yes | S39 D14 N1 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_wiring/W03/no_training_input/ws` | d6b4235af | yes | S39 D14 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_wiring/W03/other_model/ws` | d6b4235af | yes | S39 D14 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_wiring/W03/other_rows/ws` | d6b4235af | yes | S39 D14 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_wiring/W03/other_sha/ws` | d6b4235af | yes | S39 D14 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_wiring/W04/ws` | d6b4235af | yes | S39 D14 N3 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_wiring/W06/ws` | d6b4235af | yes | S39 D14 N3 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_wiring/base_tree` | 2eb65de4e | yes | S0 D0 N0 X0 / 0 | CLEAN | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_wiring_mut/mutants/M_C04_EXTRA/base_tree` | 2eb65de4e | yes | S0 D0 N0 X0 / 0 | CLEAN | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_wiring_mut/mutants/M_PUB_LASTROW_W/W06/ws` | d6b4235af | yes | S39 D14 N3 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_wiring_mut/mutants/M_PUB_NOK1_W/W06/ws` | d6b4235af | yes | S39 D14 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_wiring_mut/mutants/M_PUB_ORDER_W/W06/ws` | d6b4235af | yes | S39 D14 N3 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_wiring_mut/mutants/M_W01_NONEMPTY/W01/ws` | d6b4235af | yes | S39 D14 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_wiring_mut/mutants/M_W02_KEY/W02/ws` | d6b4235af | yes | S39 D14 N3 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_wiring_mut/mutants/M_W02_NODES/W02/ws` | d6b4235af | yes | S39 D14 N3 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_wiring_mut/mutants/M_W03_SHA/W03/other_sha/ws` | d6b4235af | yes | S39 D14 N1 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/A_i6_wiring_mut/mutants/M_W04_PRED/W04/ws` | d6b4235af | yes | S39 D14 N3 X0 / 7 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry/E20A/ws` | d6b4235af | yes | S0 D1 N5 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry/E25/ws` | d6b4235af | yes | S0 D2 N12 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry/E31a/ws` | d6b4235af | yes | S0 D2 N10 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry/E31b/ws` | d6b4235af | yes | S0 D2 N10 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry/E41/ws` | d6b4235af | yes | S0 D2 N11 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry/E41S/ws` | d6b4235af | yes | S0 D1 N5 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry/E42/ws` | d6b4235af | yes | S0 D2 N11 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry/E42B/ws` | d6b4235af | yes | S0 D1 N4 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry/E42B_tamper/ws` | d6b4235af | yes | S0 D1 N5 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry/E43G/ws` | d6b4235af | yes | S0 D2 N13 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry/E44/ws` | d6b4235af | yes | S0 D2 N8 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry/E45P/ws` | d6b4235af | yes | S0 D2 N14 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry_mut/mutants/M_E41S_NOCHECK/E41S/ws` | d6b4235af | yes | S0 D2 N8 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry_mut/mutants/M_E41_NODES/E41/ws` | d6b4235af | yes | S0 D1 N4 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry_mut/mutants/M_E41_NODES/E41S/ws` | d6b4235af | yes | S0 D1 N5 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry_mut/mutants/M_E42_JUNK/E42/ws` | d6b4235af | yes | S0 D1 N6 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry_mut/mutants/M_E42_JUNK/E42B/ws` | d6b4235af | yes | S0 D1 N4 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry_mut/mutants/M_E42_JUNK/E42B_tamper/ws` | d6b4235af | yes | S0 D1 N5 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry_mut/mutants/M_E43G_JOURNAL/E43G/ws` | d6b4235af | yes | S0 D2 N13 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry_mut/mutants/M_E43G_NOLIVE/E43G/ws` | d6b4235af | yes | S0 D2 N12 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry_mut/mutants/M_HIDE_PENDING/E20A/ws` | d6b4235af | yes | S0 D2 N11 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry_mut/mutants/M_NOFLOCK/E44/ws` | d6b4235af | yes | S0 D2 N8 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry_mut/mutants/M_OPEN_TAIL_DROP/E31a/ws` | d6b4235af | yes | S0 D2 N10 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry_mut/mutants/M_PUB_LASTROW/E45P/ws` | d6b4235af | yes | S0 D2 N12 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry_mut/mutants/M_PUB_NOK1/E45P/ws` | d6b4235af | yes | S0 D2 N9 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry_mut/mutants/M_PUB_ORDER/E45P/ws` | d6b4235af | yes | S0 D2 N11 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s60p_proof/work/B_i6_entry_mut/mutants/M_Q3_PENDING/E25/ws` | d6b4235af | yes | S0 D2 N12 X0 / 1 | WORK NOT ON MAIN (candidate) | s60p_proof |
| `/mnt/scratch/s62f_fixup/clean_tree` | d6b4235af | yes | S2 D0 N0 X0 / 0 | SAME AS MAIN | s62f_fixup |
| `/mnt/scratch/s62f_fixup/patched_ref` | d6b4235af | yes | S41 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s62f_fixup |
| `/mnt/scratch/s62p_proof/lanes/A` | d6b4235af | yes | S41 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s62p_proof |
| `/mnt/scratch/s62p_proof/lanes/B` | d6b4235af | yes | S0 D0 N0 X0 / 0 | CLEAN | s62p_proof |
| `/mnt/scratch/s62x_attack/clone_b6/M1_hash_value_zero` | d6b4235af | yes | S41 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s62x_attack |
| `/mnt/scratch/s62x_attack/clone_b6/M2_file_wrong` | d6b4235af | yes | S41 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s62x_attack |
| `/mnt/scratch/s62x_attack/clone_b6/M3_ckpt_hash_is_sidecar_hash` | d6b4235af | yes | S41 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s62x_attack |
| `/mnt/scratch/s62x_attack/clone_b6/M4_b6_off_marker_off` | d6b4235af | yes | S41 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s62x_attack |
| `/mnt/scratch/s63b_build/step23_only` | d6b4235af | yes | S31 D7 N0 X0 / 0 | SAME AS MAIN | s63b_build |
| `/mnt/scratch/s63b_build/tree` | d6b4235af | yes | S41 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s63b_build |
| `/mnt/scratch/s64f_lanes/base4patch` | d6b4235af | yes | S41 D13 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s64f_lanes |
| `/mnt/scratch/s64f_lanes/lane_B` | d6b4235af | yes | S43 D11 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s64f_lanes |
| `/mnt/scratch/s64f_lanes/lane_C` | d6b4235af | yes | S43 D11 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s64f_lanes |
| `/mnt/scratch/s64f_lanes/lane_D` | d6b4235af | yes | S43 D11 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s64f_lanes |
| `/mnt/scratch/s64f_lanes/lane_E` | d6b4235af | yes | S43 D11 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s64f_lanes |
| `/mnt/scratch/s64f_lanes/proofclone` | d6b4235af | yes | S43 D11 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s64f_lanes |
| `/mnt/scratch/s66p_lanes/base_2eb65de` | 2eb65de4e | yes | S0 D0 N0 X0 / 0 | CLEAN | s66p_lanes |
| `/mnt/scratch/s66p_lanes/step1/proofclone` | 71fc1693b | yes | S11 D6 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s66p_lanes |
| `/mnt/scratch/s66p_lanes/step1/tree` | 71fc1693b | yes | S11 D6 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s66p_lanes |
| `/mnt/scratch/s66p_lanes/treeA` | 71fc1693b | yes | S11 D6 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s66p_lanes |
| `/mnt/scratch/s66p_lanes/treeB` | 71fc1693b | yes | S0 D0 N0 X0 / 0 | CLEAN | s66p_lanes |
| `/mnt/scratch/s67f_lanes/laneA2_w4final` | d6b4235af | yes | S44 D12 N0 X0 / 5 | WORK NOT ON MAIN (candidate) | s67f_lanes |
| `/mnt/scratch/s67f_lanes/laneA_b1b6` | d6b4235af | yes | S44 D12 N0 X0 / 5 | WORK NOT ON MAIN (candidate) | s67f_lanes |
| `/mnt/scratch/s67f_lanes/laneB_fields` | d6b4235af | yes | S44 D12 N0 X0 / 5 | WORK NOT ON MAIN (candidate) | s67f_lanes |
| `/mnt/scratch/s67f_lanes/laneC_e2e` | d6b4235af | yes | S44 D12 N0 X0 / 5 | WORK NOT ON MAIN (candidate) | s67f_lanes |
| `/mnt/scratch/s67f_lanes/proofclone` | d6b4235af | yes | S44 D12 N0 X0 / 5 | WORK NOT ON MAIN (candidate) | s67f_lanes |
| `/mnt/scratch/s67f_lanes/proofclone2` | d6b4235af | yes | S44 D12 N0 X0 / 5 | WORK NOT ON MAIN (candidate) | s67f_lanes |
| `/mnt/scratch/s68p_lanes/base_2eb65de` | 2eb65de4e | yes | S0 D0 N0 X0 / 0 | CLEAN | s68p_lanes |
| `/mnt/scratch/s68p_lanes/build` | 71fc1693b | yes | S12 D7 N0 X0 / 5 | WORK NOT ON MAIN (candidate) | s68p_lanes |
| `/mnt/scratch/s68p_lanes/lane_A` | 71fc1693b | yes | S12 D7 N0 X0 / 5 | WORK NOT ON MAIN (candidate) | s68p_lanes |
| `/mnt/scratch/s68p_lanes/lane_B` | 71fc1693b | yes | S0 D0 N0 X0 / 0 | CLEAN | s68p_lanes |
| `/mnt/scratch/s69f_lanes/laneA` | d6b4235af | yes | S45 D11 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s69f_lanes |
| `/mnt/scratch/s69f_lanes/laneB` | d6b4235af | yes | S45 D11 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s69f_lanes |
| `/mnt/scratch/s69f_lanes/laneC` | d6b4235af | yes | S45 D11 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s69f_lanes |
| `/mnt/scratch/s70p_lanes/H_A` | abb7bc2a6 | yes | S13 D6 N0 X0 / 3 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/H_B` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | s70p_lanes |
| `/mnt/scratch/s70p_lanes/R_A_benching_switch` | 71fc1693b | yes | S13 D6 N61 X0 / 4 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/R_A_i6_entry` | 71fc1693b | yes | S13 D6 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/R_A_i6_entry_mut` | 71fc1693b | yes | S13 D6 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/R_A_i6_wiring` | 71fc1693b | yes | S13 D6 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/R_A_i6_wiring_mut` | 71fc1693b | yes | S13 D6 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/R_A_s172_miner_seed_start_q` | 71fc1693b | yes | S13 D6 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/R_A_s172_miner_seed_start_q2` | 71fc1693b | yes | S13 D6 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/R_B_benching_switch` | 71fc1693b | yes | S0 D0 N61 X0 / 0 | RUNTIME ARTIFACTS ONLY | s70p_lanes |
| `/mnt/scratch/s70p_lanes/R_B_i6_entry` | 71fc1693b | yes | S0 D0 N0 X0 / 0 | CLEAN | s70p_lanes |
| `/mnt/scratch/s70p_lanes/R_B_i6_entry_mut` | 71fc1693b | yes | S0 D0 N0 X0 / 0 | CLEAN | s70p_lanes |
| `/mnt/scratch/s70p_lanes/R_B_i6_wiring` | 71fc1693b | yes | S0 D0 N0 X0 / 0 | CLEAN | s70p_lanes |
| `/mnt/scratch/s70p_lanes/R_B_i6_wiring_mut` | 71fc1693b | yes | S0 D0 N0 X0 / 0 | CLEAN | s70p_lanes |
| `/mnt/scratch/s70p_lanes/R_B_s172_miner_seed_start_q` | 71fc1693b | yes | S0 D0 N0 X0 / 0 | CLEAN | s70p_lanes |
| `/mnt/scratch/s70p_lanes/R_B_s172_miner_seed_start_q2` | 71fc1693b | yes | S0 D0 N0 X0 / 0 | CLEAN | s70p_lanes |
| `/mnt/scratch/s70p_lanes/base_2eb65de` | 2eb65de4e | yes | S0 D0 N0 X0 / 0 | CLEAN | s70p_lanes |
| `/mnt/scratch/s70p_lanes/build` | 71fc1693b | yes | S13 D6 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/lane_A` | 71fc1693b | yes | S13 D6 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/lane_A2` | 71fc1693b | yes | S13 D6 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/lane_A3` | 71fc1693b | yes | S13 D6 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/lane_A4` | 71fc1693b | yes | S13 D6 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/lane_B` | 71fc1693b | yes | S0 D0 N0 X0 / 0 | CLEAN | s70p_lanes |
| `/mnt/scratch/s70p_lanes/lane_B2` | 71fc1693b | yes | S0 D0 N0 X0 / 0 | CLEAN | s70p_lanes |
| `/mnt/scratch/s70p_lanes/lane_B3` | 71fc1693b | yes | S0 D0 N0 X0 / 0 | CLEAN | s70p_lanes |
| `/mnt/scratch/s70p_lanes/lane_B4` | 71fc1693b | yes | S0 D0 N0 X0 / 0 | CLEAN | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_i6_entry/E20A/ws` | 71fc1693b | yes | S13 D7 N5 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_i6_entry/E25/ws` | 71fc1693b | yes | S13 D8 N12 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_i6_entry/E31a/ws` | 71fc1693b | yes | S13 D8 N10 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_i6_entry/E31b/ws` | 71fc1693b | yes | S13 D8 N10 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_i6_entry/E41/ws` | 71fc1693b | yes | S13 D8 N11 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_i6_entry/E41S/ws` | 71fc1693b | yes | S13 D7 N5 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_i6_entry/E42/ws` | 71fc1693b | yes | S13 D8 N11 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_i6_entry/E42B/ws` | 71fc1693b | yes | S13 D7 N4 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_i6_entry/E42B_tamper/ws` | 71fc1693b | yes | S13 D7 N5 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_i6_entry/E43G/ws` | 71fc1693b | yes | S13 D8 N13 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_i6_entry/E44/ws` | 71fc1693b | yes | S13 D8 N8 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_i6_entry/E45P/ws` | 71fc1693b | yes | S13 D8 N14 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_mut_i6_entry_mut/mutants/M_E41S_NOCHECK/E41S/ws` | 71fc1693b | yes | S13 D8 N8 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_mut_i6_entry_mut/mutants/M_E41_NODES/E41/ws` | 71fc1693b | yes | S13 D7 N4 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_mut_i6_entry_mut/mutants/M_E41_NODES/E41S/ws` | 71fc1693b | yes | S13 D7 N5 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_mut_i6_entry_mut/mutants/M_E42_JUNK/E42/ws` | 71fc1693b | yes | S13 D7 N6 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_mut_i6_entry_mut/mutants/M_E42_JUNK/E42B/ws` | 71fc1693b | yes | S13 D7 N4 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_mut_i6_entry_mut/mutants/M_E42_JUNK/E42B_tamper/ws` | 71fc1693b | yes | S13 D7 N5 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_mut_i6_entry_mut/mutants/M_E43G_JOURNAL/E43G/ws` | 71fc1693b | yes | S13 D8 N13 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_mut_i6_entry_mut/mutants/M_E43G_NOLIVE/E43G/ws` | 71fc1693b | yes | S13 D8 N12 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_mut_i6_entry_mut/mutants/M_HIDE_PENDING/E20A/ws` | 71fc1693b | yes | S13 D8 N11 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_mut_i6_entry_mut/mutants/M_NOFLOCK/E44/ws` | 71fc1693b | yes | S13 D8 N8 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_mut_i6_entry_mut/mutants/M_OPEN_TAIL_DROP/E31a/ws` | 71fc1693b | yes | S13 D8 N10 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_mut_i6_entry_mut/mutants/M_PUB_LASTROW/E45P/ws` | 71fc1693b | yes | S13 D8 N12 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_mut_i6_entry_mut/mutants/M_PUB_NOK1/E45P/ws` | 71fc1693b | yes | S13 D8 N9 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_mut_i6_entry_mut/mutants/M_PUB_ORDER/E45P/ws` | 71fc1693b | yes | S13 D8 N11 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_entry_mut_i6_entry_mut/mutants/M_Q3_PENDING/E25/ws` | 71fc1693b | yes | S13 D8 N12 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_wiring_i6_wiring/W01/ws` | 71fc1693b | yes | S13 D7 N0 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_wiring_i6_wiring/W02/ws` | 71fc1693b | yes | S13 D7 N3 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_wiring_i6_wiring/W02_control/clone` | 71fc1693b | yes | S0 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_wiring_i6_wiring/W03/good/ws` | 71fc1693b | yes | S13 D7 N1 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_wiring_i6_wiring/W03/no_training_input/ws` | 71fc1693b | yes | S13 D7 N0 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_wiring_i6_wiring/W03/other_model/ws` | 71fc1693b | yes | S13 D7 N0 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_wiring_i6_wiring/W03/other_rows/ws` | 71fc1693b | yes | S13 D7 N0 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_wiring_i6_wiring/W03/other_sha/ws` | 71fc1693b | yes | S13 D7 N0 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_wiring_i6_wiring/W04/ws` | 71fc1693b | yes | S13 D7 N3 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_wiring_i6_wiring/W06/ws` | 71fc1693b | yes | S13 D7 N3 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_wiring_i6_wiring/base_tree` | 2eb65de4e | yes | S0 D0 N0 X0 / 0 | CLEAN | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_wiring_mut_i6_wiring_mut/mutants/M_C04_EXTRA/base_tree` | 2eb65de4e | yes | S0 D0 N0 X0 / 0 | CLEAN | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_wiring_mut_i6_wiring_mut/mutants/M_PUB_LASTROW_W/W06/ws` | 71fc1693b | yes | S13 D7 N3 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_wiring_mut_i6_wiring_mut/mutants/M_PUB_NOK1_W/W06/ws` | 71fc1693b | yes | S13 D7 N0 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_wiring_mut_i6_wiring_mut/mutants/M_PUB_ORDER_W/W06/ws` | 71fc1693b | yes | S13 D7 N3 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_wiring_mut_i6_wiring_mut/mutants/M_W01_NONEMPTY/W01/ws` | 71fc1693b | yes | S13 D7 N0 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_wiring_mut_i6_wiring_mut/mutants/M_W02_KEY/W02/ws` | 71fc1693b | yes | S13 D7 N3 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_wiring_mut_i6_wiring_mut/mutants/M_W02_NODES/W02/ws` | 71fc1693b | yes | S13 D7 N3 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_wiring_mut_i6_wiring_mut/mutants/M_W03_SHA/W03/other_sha/ws` | 71fc1693b | yes | S13 D7 N1 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_A_i6_wiring_mut_i6_wiring_mut/mutants/M_W04_PRED/W04/ws` | 71fc1693b | yes | S13 D7 N3 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_i6_entry/E20A/ws` | 71fc1693b | yes | S0 D1 N5 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_i6_entry/E25/ws` | 71fc1693b | yes | S0 D2 N12 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_i6_entry/E31a/ws` | 71fc1693b | yes | S0 D2 N10 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_i6_entry/E31b/ws` | 71fc1693b | yes | S0 D2 N10 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_i6_entry/E41/ws` | 71fc1693b | yes | S0 D2 N11 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_i6_entry/E41S/ws` | 71fc1693b | yes | S0 D1 N5 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_i6_entry/E42/ws` | 71fc1693b | yes | S0 D2 N11 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_i6_entry/E42B/ws` | 71fc1693b | yes | S0 D1 N4 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_i6_entry/E42B_tamper/ws` | 71fc1693b | yes | S0 D1 N5 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_i6_entry/E43G/ws` | 71fc1693b | yes | S0 D2 N13 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_i6_entry/E44/ws` | 71fc1693b | yes | S0 D2 N8 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_i6_entry/E45P/ws` | 71fc1693b | yes | S0 D2 N14 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_mut_i6_entry_mut/mutants/M_E41S_NOCHECK/E41S/ws` | 71fc1693b | yes | S0 D2 N8 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_mut_i6_entry_mut/mutants/M_E41_NODES/E41/ws` | 71fc1693b | yes | S0 D1 N4 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_mut_i6_entry_mut/mutants/M_E41_NODES/E41S/ws` | 71fc1693b | yes | S0 D1 N5 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_mut_i6_entry_mut/mutants/M_E42_JUNK/E42/ws` | 71fc1693b | yes | S0 D1 N6 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_mut_i6_entry_mut/mutants/M_E42_JUNK/E42B/ws` | 71fc1693b | yes | S0 D1 N4 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_mut_i6_entry_mut/mutants/M_E42_JUNK/E42B_tamper/ws` | 71fc1693b | yes | S0 D1 N5 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_mut_i6_entry_mut/mutants/M_E43G_JOURNAL/E43G/ws` | 71fc1693b | yes | S0 D2 N13 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_mut_i6_entry_mut/mutants/M_E43G_NOLIVE/E43G/ws` | 71fc1693b | yes | S0 D2 N12 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_mut_i6_entry_mut/mutants/M_HIDE_PENDING/E20A/ws` | 71fc1693b | yes | S0 D2 N11 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_mut_i6_entry_mut/mutants/M_NOFLOCK/E44/ws` | 71fc1693b | yes | S0 D2 N8 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_mut_i6_entry_mut/mutants/M_OPEN_TAIL_DROP/E31a/ws` | 71fc1693b | yes | S0 D2 N10 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_mut_i6_entry_mut/mutants/M_PUB_LASTROW/E45P/ws` | 71fc1693b | yes | S0 D2 N12 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_mut_i6_entry_mut/mutants/M_PUB_NOK1/E45P/ws` | 71fc1693b | yes | S0 D2 N9 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_mut_i6_entry_mut/mutants/M_PUB_ORDER/E45P/ws` | 71fc1693b | yes | S0 D2 N11 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_entry_mut_i6_entry_mut/mutants/M_Q3_PENDING/E25/ws` | 71fc1693b | yes | S0 D2 N12 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_wiring_i6_wiring/W01/ws` | 71fc1693b | yes | S0 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_wiring_i6_wiring/W02/ws` | 71fc1693b | yes | S0 D1 N3 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_wiring_i6_wiring/W02_control/clone` | 71fc1693b | yes | S0 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_wiring_i6_wiring/W03/good/ws` | 71fc1693b | yes | S0 D1 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_wiring_i6_wiring/W03/no_training_input/ws` | 71fc1693b | yes | S0 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_wiring_i6_wiring/W03/other_model/ws` | 71fc1693b | yes | S0 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_wiring_i6_wiring/W03/other_rows/ws` | 71fc1693b | yes | S0 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_wiring_i6_wiring/W03/other_sha/ws` | 71fc1693b | yes | S0 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_wiring_i6_wiring/W04/ws` | 71fc1693b | yes | S0 D1 N3 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_wiring_i6_wiring/W06/ws` | 71fc1693b | yes | S0 D1 N3 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_wiring_i6_wiring/base_tree` | 2eb65de4e | yes | S0 D0 N0 X0 / 0 | CLEAN | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_wiring_mut_i6_wiring_mut/mutants/M_C04_EXTRA/base_tree` | 2eb65de4e | yes | S0 D0 N0 X0 / 0 | CLEAN | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_wiring_mut_i6_wiring_mut/mutants/M_PUB_LASTROW_W/W06/ws` | 71fc1693b | yes | S0 D1 N3 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_wiring_mut_i6_wiring_mut/mutants/M_PUB_NOK1_W/W06/ws` | 71fc1693b | yes | S0 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_wiring_mut_i6_wiring_mut/mutants/M_PUB_ORDER_W/W06/ws` | 71fc1693b | yes | S0 D1 N3 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_wiring_mut_i6_wiring_mut/mutants/M_W01_NONEMPTY/W01/ws` | 71fc1693b | yes | S0 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_wiring_mut_i6_wiring_mut/mutants/M_W02_KEY/W02/ws` | 71fc1693b | yes | S0 D1 N3 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_wiring_mut_i6_wiring_mut/mutants/M_W02_NODES/W02/ws` | 71fc1693b | yes | S0 D1 N3 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_wiring_mut_i6_wiring_mut/mutants/M_W03_SHA/W03/other_sha/ws` | 71fc1693b | yes | S0 D1 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/R_B_i6_wiring_mut_i6_wiring_mut/mutants/M_W04_PRED/W04/ws` | 71fc1693b | yes | S0 D1 N3 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_A2_i6_wiring_mut/mutants/M_C04_EXTRA/base_tree` | 2eb65de4e | yes | S0 D0 N0 X0 / 0 | CLEAN | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_A4_i6_entry/E20A/ws` | 71fc1693b | yes | S13 D7 N5 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_A4_i6_entry/E25/ws` | 71fc1693b | yes | S13 D8 N12 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_A4_i6_entry/E31a/ws` | 71fc1693b | yes | S13 D8 N10 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_A4_i6_entry/E31b/ws` | 71fc1693b | yes | S13 D8 N10 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_A4_i6_entry/E41/ws` | 71fc1693b | yes | S13 D8 N11 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_A4_i6_entry/E41S/ws` | 71fc1693b | yes | S13 D7 N5 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_A4_i6_entry/E42/ws` | 71fc1693b | yes | S13 D8 N11 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_A4_i6_entry/E42B/ws` | 71fc1693b | yes | S13 D7 N4 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_A4_i6_entry/E42B_tamper/ws` | 71fc1693b | yes | S13 D7 N5 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_A4_i6_entry/E43G/ws` | 71fc1693b | yes | S13 D8 N13 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_A4_i6_entry/E44/ws` | 71fc1693b | yes | S13 D8 N8 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_A4_i6_entry/E45P/ws` | 71fc1693b | yes | S13 D8 N14 X0 / 5 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_A4_i6_wiring/base_tree` | 2eb65de4e | yes | S0 D0 N0 X0 / 0 | CLEAN | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_B2_i6_wiring_mut/mutants/M_C04_EXTRA/base_tree` | 2eb65de4e | yes | S0 D0 N0 X0 / 0 | CLEAN | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_B4_i6_entry/E20A/ws` | 71fc1693b | yes | S0 D1 N5 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_B4_i6_entry/E25/ws` | 71fc1693b | yes | S0 D2 N12 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_B4_i6_entry/E31a/ws` | 71fc1693b | yes | S0 D2 N10 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_B4_i6_entry/E31b/ws` | 71fc1693b | yes | S0 D2 N10 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_B4_i6_entry/E41/ws` | 71fc1693b | yes | S0 D2 N11 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_B4_i6_entry/E41S/ws` | 71fc1693b | yes | S0 D1 N5 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_B4_i6_entry/E42/ws` | 71fc1693b | yes | S0 D2 N11 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_B4_i6_entry/E42B/ws` | 71fc1693b | yes | S0 D1 N4 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_B4_i6_entry/E42B_tamper/ws` | 71fc1693b | yes | S0 D1 N5 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_B4_i6_entry/E43G/ws` | 71fc1693b | yes | S0 D2 N13 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_B4_i6_entry/E44/ws` | 71fc1693b | yes | S0 D2 N8 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_B4_i6_entry/E45P/ws` | 71fc1693b | yes | S0 D2 N14 X0 / 1 | WORK NOT ON MAIN (candidate) | s70p_lanes |
| `/mnt/scratch/s70p_lanes/work/lane_B4_i6_wiring/base_tree` | 2eb65de4e | yes | S0 D0 N0 X0 / 0 | CLEAN | s70p_lanes |
| `/mnt/scratch/s71f_lanes/A` | d6b4235af | yes | S48 D8 N7 X0 / 8 | WORK NOT ON MAIN (candidate) | s71f_lanes |
| `/mnt/scratch/s71f_lanes/B` | d6b4235af | yes | S48 D8 N7 X0 / 8 | WORK NOT ON MAIN (candidate) | s71f_lanes |
| `/mnt/scratch/s71f_lanes/C` | d6b4235af | yes | S48 D8 N7 X0 / 8 | WORK NOT ON MAIN (candidate) | s71f_lanes |
| `/mnt/scratch/s71f_lanes/D` | d6b4235af | yes | S45 D11 N7 X0 / 11 | WORK NOT ON MAIN (candidate) | s71f_lanes |
| `/mnt/scratch/s71f_lanes/mk` | d6b4235af | yes | S48 D8 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s71f_lanes |
| `/mnt/scratch/s72p_lanes/build` | 71fc1693b | yes | S16 D3 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s72p_lanes |
| `/mnt/scratch/s72p_lanes/proof` | 71fc1693b | yes | S16 D3 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s72p_lanes |
| `/mnt/scratch/s73b/tree` | 71fc1693b | yes | S16 D3 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s73b |
| `/mnt/scratch/s74p_lanes/clones/A_s_1b_step6_nn_refusal` | abb7bc2a6 | yes | S16 D3 N0 X0 / 0 | SAME AS MAIN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/A_s_e2e_vote_harness` | abb7bc2a6 | yes | S16 D3 N0 X0 / 0 | SAME AS MAIN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/A_s_e2e_vote_ll5` | abb7bc2a6 | yes | S16 D3 N0 X0 / 0 | SAME AS MAIN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/A_s_e2e_vote_ordering` | abb7bc2a6 | yes | S16 D3 N0 X0 / 0 | SAME AS MAIN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/A_s_grading_code_gates` | abb7bc2a6 | yes | S16 D3 N0 X0 / 0 | SAME AS MAIN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/A_s_grading_link` | abb7bc2a6 | yes | S16 D3 N0 X0 / 0 | SAME AS MAIN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/A_s_grading_link_mutants` | abb7bc2a6 | yes | S16 D3 N0 X0 / 0 | SAME AS MAIN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/A_s_hash_b1_b6` | abb7bc2a6 | yes | S16 D3 N0 X0 / 0 | SAME AS MAIN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/A_s_hash_fields` | abb7bc2a6 | yes | S16 D3 N0 X0 / 0 | SAME AS MAIN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/A_s_i6_entry` | abb7bc2a6 | yes | S16 D3 N0 X0 / 0 | SAME AS MAIN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/A_s_i6_entry_mut` | abb7bc2a6 | yes | S16 D3 N0 X0 / 0 | SAME AS MAIN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/A_s_i6_laneA` | abb7bc2a6 | yes | S16 D3 N0 X0 / 0 | SAME AS MAIN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/A_s_i6_laneA_mut` | abb7bc2a6 | yes | S16 D3 N0 X0 / 0 | SAME AS MAIN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/A_s_i6_wiring` | abb7bc2a6 | yes | S16 D3 N0 X0 / 0 | SAME AS MAIN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/A_s_i6_wiring_mut` | abb7bc2a6 | yes | S16 D3 N0 X0 / 0 | SAME AS MAIN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/A_s_ll6_inference_bundle` | abb7bc2a6 | yes | S16 D3 N0 X0 / 0 | SAME AS MAIN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/A_s_ll7_signed_attribution` | abb7bc2a6 | yes | S16 D3 N0 X0 / 0 | SAME AS MAIN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/A_s_ll8_attribution_cycle` | abb7bc2a6 | yes | S16 D3 N0 X0 / 0 | SAME AS MAIN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/A_s_ll_feature_settings` | abb7bc2a6 | yes | S16 D3 N0 X0 / 0 | SAME AS MAIN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/A_s_selfplay_nn` | abb7bc2a6 | yes | S16 D3 N0 X0 / 0 | SAME AS MAIN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/A_s_step1_screen` | abb7bc2a6 | yes | S16 D3 N0 X0 / 0 | SAME AS MAIN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/A_s_wf_selftest` | abb7bc2a6 | yes | S16 D3 N0 X0 / 0 | SAME AS MAIN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/A_s_why_report_runner` | abb7bc2a6 | yes | S16 D3 N0 X0 / 0 | SAME AS MAIN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/A_x_wf_selftest` | abb7bc2a6 | yes | S16 D3 N0 X0 / 0 | SAME AS MAIN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/B_s_1b_step6_nn_refusal` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/B_s_e2e_vote_harness` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/B_s_e2e_vote_ll5` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/B_s_e2e_vote_ordering` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/B_s_grading_code_gates` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/B_s_grading_link` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/B_s_grading_link_mutants` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/B_s_hash_b1_b6` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/B_s_hash_fields` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/B_s_i6_entry` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/B_s_i6_entry_mut` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/B_s_i6_laneA` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/B_s_i6_laneA_mut` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/B_s_i6_wiring` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/B_s_i6_wiring_mut` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/B_s_ll6_inference_bundle` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/B_s_ll7_signed_attribution` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/B_s_ll8_attribution_cycle` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/B_s_ll_feature_settings` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/B_s_selfplay_nn` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/B_s_step1_screen` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/B_s_wf_selftest` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/B_s_why_report_runner` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/clones/B_x_wf_selftest` | abb7bc2a6 | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/sel` | abb7bc2a6 | yes | S16 D3 N0 X0 / 0 | SAME AS MAIN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_i6_entry/E20A/ws` | abb7bc2a6 | yes | S16 D4 N5 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_i6_entry/E25/ws` | abb7bc2a6 | yes | S16 D5 N12 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_i6_entry/E31a/ws` | abb7bc2a6 | yes | S16 D5 N10 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_i6_entry/E31b/ws` | abb7bc2a6 | yes | S16 D5 N10 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_i6_entry/E41/ws` | abb7bc2a6 | yes | S16 D5 N11 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_i6_entry/E41S/ws` | abb7bc2a6 | yes | S16 D4 N5 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_i6_entry/E42/ws` | abb7bc2a6 | yes | S16 D5 N11 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_i6_entry/E42B/ws` | abb7bc2a6 | yes | S16 D4 N4 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_i6_entry/E42B_tamper/ws` | abb7bc2a6 | yes | S16 D4 N5 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_i6_entry/E43G/ws` | abb7bc2a6 | yes | S16 D5 N13 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_i6_entry/E44/ws` | abb7bc2a6 | yes | S16 D5 N8 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_i6_entry/E45P/ws` | abb7bc2a6 | yes | S16 D5 N14 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_mut_i6_entry_mut/mutants/M_E41S_NOCHECK/E41S/ws` | abb7bc2a6 | yes | S16 D5 N8 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_mut_i6_entry_mut/mutants/M_E41_NODES/E41/ws` | abb7bc2a6 | yes | S16 D4 N4 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_mut_i6_entry_mut/mutants/M_E41_NODES/E41S/ws` | abb7bc2a6 | yes | S16 D4 N5 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_mut_i6_entry_mut/mutants/M_E42_JUNK/E42/ws` | abb7bc2a6 | yes | S16 D4 N6 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_mut_i6_entry_mut/mutants/M_E42_JUNK/E42B/ws` | abb7bc2a6 | yes | S16 D4 N4 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_mut_i6_entry_mut/mutants/M_E42_JUNK/E42B_tamper/ws` | abb7bc2a6 | yes | S16 D4 N5 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_mut_i6_entry_mut/mutants/M_E43G_JOURNAL/E43G/ws` | abb7bc2a6 | yes | S16 D5 N13 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_mut_i6_entry_mut/mutants/M_E43G_NOLIVE/E43G/ws` | abb7bc2a6 | yes | S16 D5 N12 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_mut_i6_entry_mut/mutants/M_HIDE_PENDING/E20A/ws` | abb7bc2a6 | yes | S16 D5 N11 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_mut_i6_entry_mut/mutants/M_NOFLOCK/E44/ws` | abb7bc2a6 | yes | S16 D5 N8 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_mut_i6_entry_mut/mutants/M_OPEN_TAIL_DROP/E31a/ws` | abb7bc2a6 | yes | S16 D5 N10 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_mut_i6_entry_mut/mutants/M_PUB_LASTROW/E45P/ws` | abb7bc2a6 | yes | S16 D5 N12 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_mut_i6_entry_mut/mutants/M_PUB_NOK1/E45P/ws` | abb7bc2a6 | yes | S16 D5 N9 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_mut_i6_entry_mut/mutants/M_PUB_ORDER/E45P/ws` | abb7bc2a6 | yes | S16 D5 N11 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_entry_mut_i6_entry_mut/mutants/M_Q3_PENDING/E25/ws` | abb7bc2a6 | yes | S16 D5 N12 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_wiring_i6_wiring/W01/ws` | abb7bc2a6 | yes | S16 D4 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_wiring_i6_wiring/W02/ws` | abb7bc2a6 | yes | S16 D4 N3 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_wiring_i6_wiring/W02_control/clone` | abb7bc2a6 | yes | S0 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_wiring_i6_wiring/W03/good/ws` | abb7bc2a6 | yes | S16 D4 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_wiring_i6_wiring/W03/no_training_input/ws` | abb7bc2a6 | yes | S16 D4 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_wiring_i6_wiring/W03/other_model/ws` | abb7bc2a6 | yes | S16 D4 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_wiring_i6_wiring/W03/other_rows/ws` | abb7bc2a6 | yes | S16 D4 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_wiring_i6_wiring/W03/other_sha/ws` | abb7bc2a6 | yes | S16 D4 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_wiring_i6_wiring/W04/ws` | abb7bc2a6 | yes | S16 D4 N3 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_wiring_i6_wiring/W06/ws` | abb7bc2a6 | yes | S16 D4 N3 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_wiring_i6_wiring/base_tree` | 2eb65de4e | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_wiring_mut_i6_wiring_mut/mutants/M_C04_EXTRA/base_tree` | 2eb65de4e | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_wiring_mut_i6_wiring_mut/mutants/M_PUB_LASTROW_W/W06/ws` | abb7bc2a6 | yes | S16 D4 N3 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_wiring_mut_i6_wiring_mut/mutants/M_PUB_NOK1_W/W06/ws` | abb7bc2a6 | yes | S16 D4 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_wiring_mut_i6_wiring_mut/mutants/M_PUB_ORDER_W/W06/ws` | abb7bc2a6 | yes | S16 D4 N3 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_wiring_mut_i6_wiring_mut/mutants/M_W01_NONEMPTY/W01/ws` | abb7bc2a6 | yes | S16 D4 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_wiring_mut_i6_wiring_mut/mutants/M_W02_KEY/W02/ws` | abb7bc2a6 | yes | S16 D4 N3 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_wiring_mut_i6_wiring_mut/mutants/M_W02_NODES/W02/ws` | abb7bc2a6 | yes | S16 D4 N3 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_wiring_mut_i6_wiring_mut/mutants/M_W03_SHA/W03/other_sha/ws` | abb7bc2a6 | yes | S16 D4 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/A_s_i6_wiring_mut_i6_wiring_mut/mutants/M_W04_PRED/W04/ws` | abb7bc2a6 | yes | S16 D4 N3 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_i6_entry/E20A/ws` | abb7bc2a6 | yes | S0 D1 N5 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_i6_entry/E25/ws` | abb7bc2a6 | yes | S0 D2 N12 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_i6_entry/E31a/ws` | abb7bc2a6 | yes | S0 D2 N10 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_i6_entry/E31b/ws` | abb7bc2a6 | yes | S0 D2 N10 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_i6_entry/E41/ws` | abb7bc2a6 | yes | S0 D2 N11 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_i6_entry/E41S/ws` | abb7bc2a6 | yes | S0 D1 N5 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_i6_entry/E42/ws` | abb7bc2a6 | yes | S0 D2 N11 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_i6_entry/E42B/ws` | abb7bc2a6 | yes | S0 D1 N4 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_i6_entry/E42B_tamper/ws` | abb7bc2a6 | yes | S0 D1 N5 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_i6_entry/E43G/ws` | abb7bc2a6 | yes | S0 D2 N13 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_i6_entry/E44/ws` | abb7bc2a6 | yes | S0 D2 N8 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_i6_entry/E45P/ws` | abb7bc2a6 | yes | S0 D2 N14 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_mut_i6_entry_mut/mutants/M_E41S_NOCHECK/E41S/ws` | abb7bc2a6 | yes | S0 D2 N8 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_mut_i6_entry_mut/mutants/M_E41_NODES/E41/ws` | abb7bc2a6 | yes | S0 D1 N4 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_mut_i6_entry_mut/mutants/M_E41_NODES/E41S/ws` | abb7bc2a6 | yes | S0 D1 N5 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_mut_i6_entry_mut/mutants/M_E42_JUNK/E42/ws` | abb7bc2a6 | yes | S0 D1 N6 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_mut_i6_entry_mut/mutants/M_E42_JUNK/E42B/ws` | abb7bc2a6 | yes | S0 D1 N4 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_mut_i6_entry_mut/mutants/M_E42_JUNK/E42B_tamper/ws` | abb7bc2a6 | yes | S0 D1 N5 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_mut_i6_entry_mut/mutants/M_E43G_JOURNAL/E43G/ws` | abb7bc2a6 | yes | S0 D2 N13 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_mut_i6_entry_mut/mutants/M_E43G_NOLIVE/E43G/ws` | abb7bc2a6 | yes | S0 D2 N12 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_mut_i6_entry_mut/mutants/M_HIDE_PENDING/E20A/ws` | abb7bc2a6 | yes | S0 D2 N11 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_mut_i6_entry_mut/mutants/M_NOFLOCK/E44/ws` | abb7bc2a6 | yes | S0 D2 N8 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_mut_i6_entry_mut/mutants/M_OPEN_TAIL_DROP/E31a/ws` | abb7bc2a6 | yes | S0 D2 N10 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_mut_i6_entry_mut/mutants/M_PUB_LASTROW/E45P/ws` | abb7bc2a6 | yes | S0 D2 N12 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_mut_i6_entry_mut/mutants/M_PUB_NOK1/E45P/ws` | abb7bc2a6 | yes | S0 D2 N9 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_mut_i6_entry_mut/mutants/M_PUB_ORDER/E45P/ws` | abb7bc2a6 | yes | S0 D2 N11 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_entry_mut_i6_entry_mut/mutants/M_Q3_PENDING/E25/ws` | abb7bc2a6 | yes | S0 D2 N12 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_wiring_i6_wiring/W01/ws` | abb7bc2a6 | yes | S0 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_wiring_i6_wiring/W02/ws` | abb7bc2a6 | yes | S0 D1 N3 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_wiring_i6_wiring/W02_control/clone` | abb7bc2a6 | yes | S0 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_wiring_i6_wiring/W03/good/ws` | abb7bc2a6 | yes | S0 D1 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_wiring_i6_wiring/W03/no_training_input/ws` | abb7bc2a6 | yes | S0 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_wiring_i6_wiring/W03/other_model/ws` | abb7bc2a6 | yes | S0 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_wiring_i6_wiring/W03/other_rows/ws` | abb7bc2a6 | yes | S0 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_wiring_i6_wiring/W03/other_sha/ws` | abb7bc2a6 | yes | S0 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_wiring_i6_wiring/W04/ws` | abb7bc2a6 | yes | S0 D1 N3 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_wiring_i6_wiring/W06/ws` | abb7bc2a6 | yes | S0 D1 N3 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_wiring_i6_wiring/base_tree` | 2eb65de4e | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_wiring_mut_i6_wiring_mut/mutants/M_C04_EXTRA/base_tree` | 2eb65de4e | yes | S0 D0 N0 X0 / 0 | CLEAN | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_wiring_mut_i6_wiring_mut/mutants/M_PUB_LASTROW_W/W06/ws` | abb7bc2a6 | yes | S0 D1 N3 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_wiring_mut_i6_wiring_mut/mutants/M_PUB_NOK1_W/W06/ws` | abb7bc2a6 | yes | S0 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_wiring_mut_i6_wiring_mut/mutants/M_PUB_ORDER_W/W06/ws` | abb7bc2a6 | yes | S0 D1 N3 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_wiring_mut_i6_wiring_mut/mutants/M_W01_NONEMPTY/W01/ws` | abb7bc2a6 | yes | S0 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_wiring_mut_i6_wiring_mut/mutants/M_W02_KEY/W02/ws` | abb7bc2a6 | yes | S0 D1 N3 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_wiring_mut_i6_wiring_mut/mutants/M_W02_NODES/W02/ws` | abb7bc2a6 | yes | S0 D1 N3 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_wiring_mut_i6_wiring_mut/mutants/M_W03_SHA/W03/other_sha/ws` | abb7bc2a6 | yes | S0 D1 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s74p_lanes/work/B_s_i6_wiring_mut_i6_wiring_mut/mutants/M_W04_PRED/W04/ws` | abb7bc2a6 | yes | S0 D1 N3 X0 / 1 | WORK NOT ON MAIN (candidate) | s74p_lanes |
| `/mnt/scratch/s85_combined/build` | e67ea98ee | yes | S4 D7 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s85_combined |
| `/mnt/scratch/s85_combined/final` | e67ea98ee | yes | S12 D3 N0 X0 / 3 | WORK NOT ON MAIN (candidate) | s85_combined |
| `/mnt/scratch/s85_combined/lane_a` | e67ea98ee | yes | S4 D7 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s85_combined |
| `/mnt/scratch/s85_combined/lane_b` | e67ea98ee | yes | S4 D7 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s85_combined |
| `/mnt/scratch/s85_combined/lane_c` | e67ea98ee | yes | S4 D7 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s85_combined |
| `/mnt/scratch/s85_combined/lane_d` | e67ea98ee | yes | S4 D7 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s85_combined |
| `/mnt/scratch/s85_combined/v4lane_a` | e67ea98ee | yes | S10 D5 N0 X0 / 5 | WORK NOT ON MAIN (candidate) | s85_combined |
| `/mnt/scratch/s85_combined/v4lane_b` | e67ea98ee | yes | S10 D5 N0 X0 / 5 | WORK NOT ON MAIN (candidate) | s85_combined |
| `/mnt/scratch/s85_combined/v4lane_c` | e67ea98ee | yes | S10 D5 N0 X0 / 5 | WORK NOT ON MAIN (candidate) | s85_combined |
| `/mnt/scratch/s85_combined/v4lane_d` | e67ea98ee | yes | S10 D5 N0 X0 / 5 | WORK NOT ON MAIN (candidate) | s85_combined |
| `/mnt/scratch/s85_combined/v5lane_a` | e67ea98ee | yes | S12 D3 N0 X0 / 3 | WORK NOT ON MAIN (candidate) | s85_combined |
| `/mnt/scratch/s85_combined/v5lane_b` | e67ea98ee | yes | S12 D3 N0 X0 / 3 | WORK NOT ON MAIN (candidate) | s85_combined |
| `/mnt/scratch/s85_combined/v5lane_c` | e67ea98ee | yes | S12 D3 N0 X0 / 3 | WORK NOT ON MAIN (candidate) | s85_combined |
| `/mnt/scratch/s85_combined/v5lane_d` | e67ea98ee | yes | S12 D3 N0 X0 / 3 | WORK NOT ON MAIN (candidate) | s85_combined |
| `/mnt/scratch/s85_combined/v6lane_a` | e67ea98ee | yes | S13 D2 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s85_combined |
| `/mnt/scratch/s85_combined/v6lane_b` | e67ea98ee | yes | S13 D2 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s85_combined |
| `/mnt/scratch/s85_combined/v6lane_c` | e67ea98ee | yes | S13 D2 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s85_combined |
| `/mnt/scratch/s85_combined/v6lane_d` | e67ea98ee | yes | S13 D2 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s85_combined |
| `/mnt/scratch/s85b_check` | - | - |  | NO COMMITS (HEAD unborn) | s85b_check |
| `/mnt/scratch/tfm_scratch/s38_U3/lw/W01/ws` | 75dc4130d | yes | S0 D4 N6 X0 / 10 | WORK NOT ON MAIN (candidate) | tfm_scratch |
| `/mnt/scratch/tfm_scratch/s38_U3/lw/W02/ws` | 75dc4130d | yes | S0 D4 N9 X0 / 10 | WORK NOT ON MAIN (candidate) | tfm_scratch |
| `/mnt/scratch/tfm_scratch/s38_U3/lw/W02_control/clone` | 75dc4130d | yes | S0 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | tfm_scratch |
| `/mnt/scratch/tfm_scratch/s38_U3/lw/W03/good/ws` | 75dc4130d | yes | S0 D4 N7 X0 / 10 | WORK NOT ON MAIN (candidate) | tfm_scratch |
| `/mnt/scratch/tfm_scratch/s38_U3/lw/W03/no_training_input/ws` | 75dc4130d | yes | S0 D4 N6 X0 / 10 | WORK NOT ON MAIN (candidate) | tfm_scratch |
| `/mnt/scratch/tfm_scratch/s38_U3/lw/W03/other_model/ws` | 75dc4130d | yes | S0 D4 N6 X0 / 10 | WORK NOT ON MAIN (candidate) | tfm_scratch |
| `/mnt/scratch/tfm_scratch/s38_U3/lw/W03/other_rows/ws` | 75dc4130d | yes | S0 D4 N6 X0 / 10 | WORK NOT ON MAIN (candidate) | tfm_scratch |
| `/mnt/scratch/tfm_scratch/s38_U3/lw/W03/other_sha/ws` | 75dc4130d | yes | S0 D4 N6 X0 / 10 | WORK NOT ON MAIN (candidate) | tfm_scratch |
| `/mnt/scratch/tfm_scratch/s38_U3/lw/W04/ws` | 75dc4130d | yes | S0 D4 N9 X0 / 10 | WORK NOT ON MAIN (candidate) | tfm_scratch |
| `/mnt/scratch/tfm_scratch/s38_U3/lw/W06/ws` | 75dc4130d | yes | S0 D4 N9 X0 / 10 | WORK NOT ON MAIN (candidate) | tfm_scratch |
| `/mnt/scratch/tfm_scratch/s38_U3/lw/base_tree` | 2eb65de4e | yes | S0 D0 N0 X0 / 0 | CLEAN | tfm_scratch |
| `/mnt/scratch/tfm_scratch/s38_U4/baseline` | 75dc4130d | yes | S0 D0 N0 X0 / 0 | CLEAN | tfm_scratch |
| `/mnt/scratch/tfm_scratch/s38_U4/postmerge` | 75dc4130d | yes | S0 D4 N8 X0 / 12 | WORK NOT ON MAIN (candidate) | tfm_scratch |
| `/mnt/scratch/tfm_state_backup_dryrun_s40_final/wc` | ff0c9e1d3 | NO | S0 D0 N0 X0 / 0 | NOT A TFM REPO | tfm_state_backup_dryrun_s40_final |
| `/mnt/scratch/tfm_worktrees/1b_step6_nn` | a85adb196 | yes | S3 D6 N0 X0 / 0 | SAME AS MAIN | 1b_step6_nn |
| `/mnt/scratch/tfm_worktrees/_records/tmp_preserve_20261126/beta-ll-switches.jVIB54Ln/tree` | b2b76fbf4 | yes | S5 D6 N0 X0 / 3 | WORK NOT ON MAIN (candidate) | _records |
| `/mnt/scratch/tfm_worktrees/_records/tmp_preserve_20261126/beta-ll6.Ssuzsi/tree` | 7f4505aac | yes | S0 D4 N0 X0 / 2 | WORK NOT ON MAIN (candidate) | _records |
| `/mnt/scratch/tfm_worktrees/_scratch_a3v4` | 33f21ea0d | yes | S23 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | _scratch_a3v4 |
| `/mnt/scratch/tfm_worktrees/_scratch_s90dx/lanes/A10_cli_seed_with_default_passthrough` | f66b5347b | yes | S0 D3 N2 X0 / 5 | WORK NOT ON MAIN (candidate) | _scratch_s90dx |
| `/mnt/scratch/tfm_worktrees/_scratch_s90dx/lanes/A1_postcheck_off` | f66b5347b | yes | S0 D3 N2 X0 / 5 | WORK NOT ON MAIN (candidate) | _scratch_s90dx |
| `/mnt/scratch/tfm_worktrees/_scratch_s90dx/lanes/A2_neg_seed_ok` | f66b5347b | yes | S0 D3 N2 X0 / 5 | WORK NOT ON MAIN (candidate) | _scratch_s90dx |
| `/mnt/scratch/tfm_worktrees/_scratch_s90dx/lanes/A3_label_missing_class_ok` | f66b5347b | yes | S0 D3 N2 X0 / 5 | WORK NOT ON MAIN (candidate) | _scratch_s90dx |
| `/mnt/scratch/tfm_worktrees/_scratch_s90dx/lanes/A4_pruning_not_carried` | f66b5347b | yes | S0 D3 N2 X0 / 5 | WORK NOT ON MAIN (candidate) | _scratch_s90dx |
| `/mnt/scratch/tfm_worktrees/_scratch_s90dx/lanes/A5_config_file_refusal_off` | f66b5347b | yes | S0 D3 N2 X0 / 5 | WORK NOT ON MAIN (candidate) | _scratch_s90dx |
| `/mnt/scratch/tfm_worktrees/_scratch_s90dx/lanes/A6_strategy_refusal_off` | f66b5347b | yes | S0 D3 N2 X0 / 5 | WORK NOT ON MAIN (candidate) | _scratch_s90dx |
| `/mnt/scratch/tfm_worktrees/_scratch_s90dx/lanes/A7_optcfg_record_dropped` | f66b5347b | yes | S0 D3 N2 X0 / 5 | WORK NOT ON MAIN (candidate) | _scratch_s90dx |
| `/mnt/scratch/tfm_worktrees/_scratch_s90dx/lanes/A8_label_class_by_module_ignored` | f66b5347b | yes | S0 D3 N2 X0 / 5 | WORK NOT ON MAIN (candidate) | _scratch_s90dx |
| `/mnt/scratch/tfm_worktrees/_scratch_s90dx/lanes/A9_hop3_seed_dropped_at_swap` | f66b5347b | yes | S0 D3 N2 X0 / 5 | WORK NOT ON MAIN (candidate) | _scratch_s90dx |
| `/mnt/scratch/tfm_worktrees/_scratch_s90dx/suites/test_miner_skip_switch` | f66b5347b | yes | S0 D3 N1 X0 / 4 | WORK NOT ON MAIN (candidate) | _scratch_s90dx |
| `/mnt/scratch/tfm_worktrees/_scratch_s90dx/suites/test_s172_d6_2_checkpoint_reconciliation` | f66b5347b | yes | S0 D3 N1 X0 / 4 | WORK NOT ON MAIN (candidate) | _scratch_s90dx |
| `/mnt/scratch/tfm_worktrees/_scratch_s90dx/suites/test_step0_switches_item6c` | f66b5347b | yes | S0 D3 N1 X0 / 4 | WORK NOT ON MAIN (candidate) | _scratch_s90dx |
| `/mnt/scratch/tfm_worktrees/_scratch_s90dx/suites/test_step1_bayes_storage_path` | f66b5347b | yes | S0 D3 N1 X0 / 4 | WORK NOT ON MAIN (candidate) | _scratch_s90dx |
| `/mnt/scratch/tfm_worktrees/_scratch_s90dx/suites/test_step1_screen` | f66b5347b | yes | S0 D3 N1 X0 / 4 | WORK NOT ON MAIN (candidate) | _scratch_s90dx |
| `/mnt/scratch/tfm_worktrees/_scratch_s90dx/suites/test_window_anchor_brief2` | f66b5347b | yes | S0 D3 N1 X0 / 4 | WORK NOT ON MAIN (candidate) | _scratch_s90dx |
| `/mnt/scratch/tfm_worktrees/_tmp_s13b/base_fcd2aeb` | fcd2aeb80 | yes | S0 D1 N0 X0 / 0 | SAME AS MAIN | _tmp_s13b |
| `/mnt/scratch/tfm_worktrees/_tmp_s13b/s0_clone` | fcd2aeb80 | yes | S42 D7 N0 X0 / 0 | SAME AS MAIN | _tmp_s13b |
| `/mnt/scratch/tfm_worktrees/_tmp_s13b/wfm_fcd2aeb/WM24_attempts_gitignore_dropped/repo` | - | - |  | NO COMMITS (HEAD unborn) | _tmp_s13b |
| `/mnt/scratch/tfm_worktrees/_tmp_s13b/wfm_fcd2aeb/WM9_gitignore_dropped/repo` | - | - |  | NO COMMITS (HEAD unborn) | _tmp_s13b |
| `/mnt/scratch/tfm_worktrees/_tmp_s13b/wfm_step0set/WM24_attempts_gitignore_dropped/repo` | - | - |  | NO COMMITS (HEAD unborn) | _tmp_s13b |
| `/mnt/scratch/tfm_worktrees/_tmp_s13b/wfm_step0set/WM9_gitignore_dropped/repo` | - | - |  | NO COMMITS (HEAD unborn) | _tmp_s13b |
| `/mnt/scratch/tfm_worktrees/anchor-brief2` | abdf9f7f8 | yes | S2 D1 N0 X0 / 0 | SAME AS MAIN | anchor-brief2 |
| `/mnt/scratch/tfm_worktrees/ch14-diag` | 1ba3d6f69 | NO | S0 D0 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | ch14-diag |
| `/mnt/scratch/tfm_worktrees/ch14-learn` | 7368f34d7 | NO | S0 D0 N0 X0 / 10 | WORK NOT ON MAIN (candidate) | ch14-learn |
| `/mnt/scratch/tfm_worktrees/ch14diag-land` | 7f4505aac | yes | S9 D9 N1 X0 / 4 | WORK NOT ON MAIN (candidate) | ch14diag-land |
| `/mnt/scratch/tfm_worktrees/ch14diag-land2` | 579dbb7e5 | yes | S10 D8 N5 X0 / 3 | WORK NOT ON MAIN (candidate) | ch14diag-land2 |
| `/mnt/scratch/tfm_worktrees/check0_33f21ea` | 33f21ea0d | yes | S0 D2 N1 X0 / 2 | WORK NOT ON MAIN (candidate) | check0_33f21ea |
| `/mnt/scratch/tfm_worktrees/docs-a` | 03f371282 | yes | S12 D0 N0 X0 / 0 | SAME AS MAIN | docs-a |
| `/mnt/scratch/tfm_worktrees/docs-b` | 03f371282 | yes | S2 D4 N0 X0 / 0 | SAME AS MAIN | docs-b |
| `/mnt/scratch/tfm_worktrees/docs-loop` | 41ad5091e | yes | S2 D2 N0 X0 / 0 | SAME AS MAIN | docs-loop |
| `/mnt/scratch/tfm_worktrees/e2e-grader` | d52e84b28 | NO | S2 D1 N0 X0 / 2 | WORK NOT ON MAIN (candidate) | e2e-grader |
| `/mnt/scratch/tfm_worktrees/e2e-map` | 953bcf405 | NO | S16 D2 N3 X0 / 12 | WORK NOT ON MAIN (candidate) | e2e-map |
| `/mnt/scratch/tfm_worktrees/e2e-vote` | 3c1f23f01 | NO | S4 D3 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | e2e-vote |
| `/mnt/scratch/tfm_worktrees/fixcheck_33f21ea` | 33f21ea0d | yes | S4 D3 N0 X0 / 3 | WORK NOT ON MAIN (candidate) | fixcheck_33f21ea |
| `/mnt/scratch/tfm_worktrees/gpu-fault-history` | 3579088b8 | yes | S2 D0 N0 X0 / 0 | SAME AS MAIN | gpu-fault-history |
| `/mnt/scratch/tfm_worktrees/grader-dup-draw` | bce64073d | yes | S4 D2 N0 X0 / 0 | SAME AS MAIN | grader-dup-draw |
| `/mnt/scratch/tfm_worktrees/land-hash-final` | abb7bc2a6 | yes | S16 D4 N0 X0 / 0 | SAME AS MAIN | land-hash-final |
| `/mnt/scratch/tfm_worktrees/land-headpin` | 71fc1693b | yes | S1 D2 N0 X0 / 0 | SAME AS MAIN | land-headpin |
| `/mnt/scratch/tfm_worktrees/land-run06-docs` | aa29a315e | yes | S4 D2 N0 X0 / 0 | SAME AS MAIN | land-run06-docs |
| `/mnt/scratch/tfm_worktrees/land-step3-fix` | e67ea98ee | yes | S26 D1 N0 X0 / 0 | SAME AS MAIN | land-step3-fix |
| `/mnt/scratch/tfm_worktrees/land-todo-rigsync` | b7f2a8ce8 | yes | S1 D1 N0 X0 / 0 | SAME AS MAIN | land-todo-rigsync |
| `/mnt/scratch/tfm_worktrees/leads-tidy` | 7cac1056e | yes | S2 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | leads-tidy |
| `/mnt/scratch/tfm_worktrees/ll6-land` | 7f4505aac | yes | S4 D3 N3 X0 / 2 | WORK NOT ON MAIN (candidate) | ll6-land |
| `/mnt/scratch/tfm_worktrees/miner-stall` | 7b9184a95 | yes | S15 D8 N0 X0 / 0 | SAME AS MAIN | miner-stall |
| `/mnt/scratch/tfm_worktrees/miner-stall-b11b6fd` | b11b6fde7 | yes | S6 D0 N0 X0 / 0 | SAME AS MAIN | miner-stall-b11b6fd |
| `/mnt/scratch/tfm_worktrees/miner-stall-base` | 7b9184a95 | yes | S1 D0 N0 X0 / 0 | SAME AS MAIN | miner-stall-base |
| `/mnt/scratch/tfm_worktrees/miner-start` | b11b6fde7 | yes | S12 D11 N0 X0 / 0 | SAME AS MAIN | miner-start |
| `/mnt/scratch/tfm_worktrees/owner_land` | 5e100b34c | yes | S3 D0 N0 X0 / 0 | SAME AS MAIN | owner_land |
| `/mnt/scratch/tfm_worktrees/pm-record` | 6a0925183 | NO | S0 D0 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | pm-record |
| `/mnt/scratch/tfm_worktrees/practice-streams` | f2c3b1e81 | NO | S0 D0 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | practice-streams |
| `/mnt/scratch/tfm_worktrees/pwc-backup` | 9034af842 | yes | S2 D0 N0 X0 / 0 | SAME AS MAIN | pwc-backup |
| `/mnt/scratch/tfm_worktrees/pwc-offset` | 9809d7ef0 | NO | S0 D0 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | pwc-offset |
| `/mnt/scratch/tfm_worktrees/pwc-step1` | 976a6dba6 | yes | S3 D3 N1 X0 / 4 | WORK NOT ON MAIN (candidate) | pwc-step1 |
| `/mnt/scratch/tfm_worktrees/registry-repair` | 7f4505aac | yes | S17 D2 N2 X0 / 0 | SAME AS MAIN | registry-repair |
| `/mnt/scratch/tfm_worktrees/rig-gpu-fault` | 3579088b8 | yes | S109 D5 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | rig-gpu-fault |
| `/mnt/scratch/tfm_worktrees/rm_gates` | fbd826445 | yes | S5 D0 N0 X0 / 0 | SAME AS MAIN | rm_gates |
| `/mnt/scratch/tfm_worktrees/rm_reads` | 30d94bd09 | yes | S1 D0 N0 X0 / 0 | SAME AS MAIN | rm_reads |
| `/mnt/scratch/tfm_worktrees/run4-prep` | 347b03699 | yes | S2 D0 N0 X0 / 0 | SAME AS MAIN | run4-prep |
| `/mnt/scratch/tfm_worktrees/screen-dupdraw` | b2b76fbf4 | yes | S3 D0 N0 X0 / 0 | SAME AS MAIN | screen-dupdraw |
| `/mnt/scratch/tfm_worktrees/selfplay-nn` | 133819445 | NO | S0 D0 N0 X0 / 15 | WORK NOT ON MAIN (candidate) | selfplay-nn |
| `/mnt/scratch/tfm_worktrees/step1-credit-wal` | c47680a24 | yes | S8 D2 N0 X0 / 0 | SAME AS MAIN | step1-credit-wal |
| `/mnt/scratch/tfm_worktrees/step1-credit-wal-base` | c47680a24 | yes | S0 D0 N0 X0 / 0 | CLEAN | step1-credit-wal-base |
| `/mnt/scratch/tfm_worktrees/step1_rerun_a` | 87b318214 | yes | S1 D0 N0 X0 / 0 | SAME AS MAIN | step1_rerun_a |
| `/mnt/scratch/tfm_worktrees/step1_search` | 76739247e | yes | S5 D8 N0 X0 / 0 | SAME AS MAIN | step1_search |
| `/mnt/scratch/tfm_worktrees/step2-repair` | 930fa8b3b | NO | S0 D0 N0 X0 / 45 | WORK NOT ON MAIN (candidate) | step2-repair |
| `/mnt/scratch/tfm_worktrees/sub/20261128-061336-s3t-attack3` | 33f21ea0d | yes | S22 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s3t-attack3 |
| `/mnt/scratch/tfm_worktrees/sub/20261128-083043-s3v_h6code` | 33f21ea0d | yes | S28 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s3v_h6code |
| `/mnt/scratch/tfm_worktrees/sub/20261128-083046-s3w_h6suite` | 33f21ea0d | yes | S28 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s3w_h6suite |
| `/mnt/scratch/tfm_worktrees/sub/20261128-083048-s3x_h6stale` | 33f21ea0d | yes | S31 D5 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s3x_h6stale |
| `/mnt/scratch/tfm_worktrees/sub/20261128-083050-s3y_s0record` | 33f21ea0d | yes | S1 D0 N0 X0 / 0 | SAME AS MAIN | s3y_s0record |
| `/mnt/scratch/tfm_worktrees/sub/20261128-085851-s3z_h6gates` | 33f21ea0d | yes | S37 D5 N0 X0 / 3 | WORK NOT ON MAIN (candidate) | s3z_h6gates |
| `/mnt/scratch/tfm_worktrees/sub/20261128-085854-s4a_attack4` | 33f21ea0d | yes | S37 D5 N0 X0 / 3 | WORK NOT ON MAIN (candidate) | s4a_attack4 |
| `/mnt/scratch/tfm_worktrees/sub/20261128-092813-s4b_h7code` | 33f21ea0d | yes | S40 D5 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s4b_h7code |
| `/mnt/scratch/tfm_worktrees/sub/20261128-092815-s4c_h7suite` | 33f21ea0d | yes | S40 D5 N0 X0 / 3 | WORK NOT ON MAIN (candidate) | s4c_h7suite |
| `/mnt/scratch/tfm_worktrees/sub/20261128-100027-s4d_h7gates` | f0d99df39 | yes | S42 D5 N0 X0 / 0 | SAME AS MAIN | s4d_h7gates |
| `/mnt/scratch/tfm_worktrees/sub/20261128-104301-s5a_step0design` | f0d99df39 | yes | S0 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s5a_step0design |
| `/mnt/scratch/tfm_worktrees/sub/20261128-113915-s5b_guardattack` | 5c0e8d21c | yes | S9 D3 N0 X0 / 3 | WORK NOT ON MAIN (candidate) | s5b_guardattack |
| `/mnt/scratch/tfm_worktrees/sub/20261128-114533-s6a_step0code` | 5c0e8d21c | yes | S2 D8 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s6a_step0code |
| `/mnt/scratch/tfm_worktrees/sub/20261128-114534-s6b_step0test` | 5c0e8d21c | yes | S3 D1 N1 X0 / 2 | WORK NOT ON MAIN (candidate) | s6b_step0test |
| `/mnt/scratch/tfm_worktrees/sub/20261128-120355-s6c_step0attack` | 5c0e8d21c | yes | S3 D8 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s6c_step0attack |
| `/mnt/scratch/tfm_worktrees/sub/20261128-122026-s6d_step0fix1` | 5c0e8d21c | yes | S3 D10 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s6d_step0fix1 |
| `/mnt/scratch/tfm_worktrees/sub/20261128-124331-s6e_step0sync` | 5c0e8d21c | yes | S13 D11 N1 X0 / 8 | WORK NOT ON MAIN (candidate) | s6e_step0sync |
| `/mnt/scratch/tfm_worktrees/sub/20261128-130547-s7a_guardfix` | 5c0e8d21c | yes | S11 D3 N0 X0 / 2 | WORK NOT ON MAIN (candidate) | s7a_guardfix |
| `/mnt/scratch/tfm_worktrees/sub/20261128-132703-s6f_step0attack2` | 5c0e8d21c | yes | S14 D11 N1 X0 / 8 | WORK NOT ON MAIN (candidate) | s6f_step0attack2 |
| `/mnt/scratch/tfm_worktrees/sub/20261128-134933-s6g_step0fix2` | 5c0e8d21c | yes | S24 D11 N1 X0 / 8 | WORK NOT ON MAIN (candidate) | s6g_step0fix2 |
| `/mnt/scratch/tfm_worktrees/sub/20261128-134934-s7b_guardattack2` | 5c0e8d21c | yes | S12 D3 N0 X0 / 2 | WORK NOT ON MAIN (candidate) | s7b_guardattack2 |
| `/mnt/scratch/tfm_worktrees/sub/20261128-141105-s7c_guardfix2` | 5c0e8d21c | yes | S13 D2 N0 X0 / 0 | SAME AS MAIN | s7c_guardfix2 |
| `/mnt/scratch/tfm_worktrees/sub/20261128-143303-s6h_step0attack3` | 5c0e8d21c | yes | S25 D11 N1 X0 / 8 | WORK NOT ON MAIN (candidate) | s6h_step0attack3 |
| `/mnt/scratch/tfm_worktrees/sub/20261128-144722-s8a_mapreconcile` | 5c0e8d21c | yes | S0 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s8a_mapreconcile |
| `/mnt/scratch/tfm_worktrees/sub/20261128-144722-s8b_overviewclaims` | 5c0e8d21c | yes | S0 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s8b_overviewclaims |
| `/mnt/scratch/tfm_worktrees/sub/20261128-152946-s6i_step0fix3` | 5c0e8d21c | yes | S40 D6 N0 X0 / 0 | SAME AS MAIN | s6i_step0fix3 |
| `/mnt/scratch/tfm_worktrees/sub/20261128-161320-s9a_overviewdoc` | 5c0e8d21c | yes | S0 D2 N3 X0 / 5 | WORK NOT ON MAIN (candidate) | s9a_overviewdoc |
| `/mnt/scratch/tfm_worktrees/sub/20261128-161827-s6j_step0attack4` | 5c0e8d21c | yes | S41 D6 N0 X0 / 0 | SAME AS MAIN | s6j_step0attack4 |
| `/mnt/scratch/tfm_worktrees/sub/20261128-163254-s10a_item4` | 5c0e8d21c | yes | S0 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s10a_item4 |
| `/mnt/scratch/tfm_worktrees/sub/20261128-163255-s10b_grading` | 5c0e8d21c | yes | S0 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s10b_grading |
| `/mnt/scratch/tfm_worktrees/sub/20261128-165838-s11a_gradecode` | fcd2aeb80 | yes | S1 D5 N0 X0 / 5 | WORK NOT ON MAIN (candidate) | s11a_gradecode |
| `/mnt/scratch/tfm_worktrees/sub/20261128-165839-s11b_gradetest` | fcd2aeb80 | yes | S1 D1 N2 X0 / 3 | WORK NOT ON MAIN (candidate) | s11b_gradetest |
| `/mnt/scratch/tfm_worktrees/sub/20261128-165943-s12a_item4code` | fcd2aeb80 | yes | S2 D9 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s12a_item4code |
| `/mnt/scratch/tfm_worktrees/sub/20261128-165943-s12b_item4test` | fcd2aeb80 | yes | S2 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s12b_item4test |
| `/mnt/scratch/tfm_worktrees/sub/20261128-174725-s13a_w2gatefix` | fcd2aeb80 | yes | S43 D6 N5 X0 / 5 | WORK NOT ON MAIN (candidate) | s13a_w2gatefix |
| `/mnt/scratch/tfm_worktrees/sub/20261128-174726-s11c_gradesync` | fcd2aeb80 | yes | S3 D6 N6 X0 / 12 | WORK NOT ON MAIN (candidate) | s11c_gradesync |
| `/mnt/scratch/tfm_worktrees/sub/20261128-181435-s13b_flagsgatefix` | fcd2aeb80 | yes | S43 D7 N8 X0 / 8 | WORK NOT ON MAIN (candidate) | s13b_flagsgatefix |
| `/mnt/scratch/tfm_worktrees/sub/20261128-183614-s11d_gradeattack` | fcd2aeb80 | yes | S3 D6 N11 X0 / 17 | WORK NOT ON MAIN (candidate) | s11d_gradeattack |
| `/mnt/scratch/tfm_worktrees/sub/20261128-183615-s12c_item4sync` | fcd2aeb80 | yes | S2 D10 N0 X0 / 5 | WORK NOT ON MAIN (candidate) | s12c_item4sync |
| `/mnt/scratch/tfm_worktrees/sub/20261128-190058-s11e_gradefix` | 435a46be6 | yes | S3 D6 N7 X0 / 13 | WORK NOT ON MAIN (candidate) | s11e_gradefix |
| `/mnt/scratch/tfm_worktrees/sub/20261128-194800-s11e_gradefix_r2` | 435a46be6 | yes | S4 D6 N9 X0 / 15 | WORK NOT ON MAIN (candidate) | s11e_gradefix_r2 |
| `/mnt/scratch/tfm_worktrees/sub/20261128-194801-s12c_item4sync_r2` | 435a46be6 | yes | S30 D10 N0 X0 / 5 | WORK NOT ON MAIN (candidate) | s12c_item4sync_r2 |
| `/mnt/scratch/tfm_worktrees/sub/20261128-204153-s11f_gradeattack2` | 435a46be6 | yes | S4 D6 N11 X0 / 17 | WORK NOT ON MAIN (candidate) | s11f_gradeattack2 |
| `/mnt/scratch/tfm_worktrees/sub/20261128-210910-s11g_gradefix2` | 435a46be6 | yes | S5 D6 N15 X0 / 21 | WORK NOT ON MAIN (candidate) | s11g_gradefix2 |
| `/mnt/scratch/tfm_worktrees/sub/20261128-213853-s12d_item4attack` | 435a46be6 | yes | S30 D10 N7 X0 / 12 | WORK NOT ON MAIN (candidate) | s12d_item4attack |
| `/mnt/scratch/tfm_worktrees/sub/20261128-221342-s12e_item4fix` | 435a46be6 | yes | S57 D10 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s12e_item4fix |
| `/mnt/scratch/tfm_worktrees/sub/20261128-225558-s11h_gradefix3` | 435a46be6 | yes | S6 D6 N20 X0 / 26 | WORK NOT ON MAIN (candidate) | s11h_gradefix3 |
| `/mnt/scratch/tfm_worktrees/sub/20261128-s6b_shadow_ref` | 5c0e8d21c | yes | S0 D8 N0 X0 / 8 | WORK NOT ON MAIN (candidate) | 20261128-s6b_shadow_ref |
| `/mnt/scratch/tfm_worktrees/sub/20261129-030336-s14a_ch1p0_fixture` | 435a46be6 | yes | S0 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s14a_ch1p0_fixture |
| `/mnt/scratch/tfm_worktrees/sub/20261129-033418-s14a_ch1p0_fixture` | 435a46be6 | yes | S6 D0 N0 X0 / 0 | SAME AS MAIN | s14a_ch1p0_fixture |
| `/mnt/scratch/tfm_worktrees/sub/20261129-040946-s12f_item4fix2` | 435a46be6 | yes | S65 D10 N0 X0 / 0 | SAME AS MAIN | s12f_item4fix2 |
| `/mnt/scratch/tfm_worktrees/sub/20261129-041025-s11i_gradefix4` | 435a46be6 | yes | S64 D16 N28 X0 / 34 | WORK NOT ON MAIN (candidate) | s11i_gradefix4 |
| `/mnt/scratch/tfm_worktrees/sub/20261129-041051-s12g_item4b` | 435a46be6 | yes | S94 D11 N0 X0 / 2 | WORK NOT ON MAIN (candidate) | s12g_item4b |
| `/mnt/scratch/tfm_worktrees/sub/20261129-082858-s11j_gradeattack3` | 413595152 | yes | S7 D6 N33 X0 / 38 | WORK NOT ON MAIN (candidate) | s11j_gradeattack3 |
| `/mnt/scratch/tfm_worktrees/sub/20261129-082858-s12h_item4battack` | 413595152 | yes | S30 D6 N3 X0 / 5 | WORK NOT ON MAIN (candidate) | s12h_item4battack |
| `/mnt/scratch/tfm_worktrees/sub/20261129-090324-s11k_gradefix5` | 413595152 | yes | S7 D8 N58 X0 / 64 | WORK NOT ON MAIN (candidate) | s11k_gradefix5 |
| `/mnt/scratch/tfm_worktrees/sub/20261129-090324-s12i_item4bfix1` | 413595152 | yes | S49 D6 N0 X0 / 0 | SAME AS MAIN | s12i_item4bfix1 |
| `/mnt/scratch/tfm_worktrees/sub/20261129-102245-s12j_testbase` | 413595152 | yes | S25 D1 N0 X0 / 0 | SAME AS MAIN | s12j_testbase |
| `/mnt/scratch/tfm_worktrees/sub/20261129-105544-s15a_plan_item6` | 413595152 | yes | S0 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s15a_plan_item6 |
| `/mnt/scratch/tfm_worktrees/sub/20261129-105544-s15b_plan_r22` | 413595152 | yes | S0 D0 N4 X0 / 4 | WORK NOT ON MAIN (candidate) | s15b_plan_r22 |
| `/mnt/scratch/tfm_worktrees/sub/20261129-105544-s15c_plan_outcomelog` | 413595152 | yes | S1 D0 N0 X0 / 0 | SAME AS MAIN | s15c_plan_outcomelog |
| `/mnt/scratch/tfm_worktrees/sub/20261129-124707-s11l_gradefix5b` | dd49f6470 | yes | S8 D8 N35 X0 / 40 | WORK NOT ON MAIN (candidate) | s11l_gradefix5b |
| `/mnt/scratch/tfm_worktrees/sub/20261129-131058-s12k_item4bfix1attack` | dd49f6470 | yes | S82 D7 N0 X0 / 0 | SAME AS MAIN | s12k_item4bfix1attack |
| `/mnt/scratch/tfm_worktrees/sub/20261129-161452-s12l_item4c` | e29271d05 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s12l_item4c |
| `/mnt/scratch/tfm_worktrees/sub/20261129-164639-s16a_beta_sequence` | e29271d05 | yes | S0 D0 N2 X0 / 1 | WORK NOT ON MAIN (candidate) | s16a_beta_sequence |
| `/mnt/scratch/tfm_worktrees/sub/20261129-200940-s17a_gradeport` | 12751d078 | yes | S8 D8 N36 X0 / 41 | WORK NOT ON MAIN (candidate) | s17a_gradeport |
| `/mnt/scratch/tfm_worktrees/sub/20261129-200943-s17b_gradeattack` | 12751d078 | yes | S0 D0 N13 X0 / 13 | WORK NOT ON MAIN (candidate) | s17b_gradeattack |
| `/mnt/scratch/tfm_worktrees/sub/20261129-200945-s12m_item4c` | 12751d078 | yes | S0 D8 N30 X0 / 35 | WORK NOT ON MAIN (candidate) | s12m_item4c |
| `/mnt/scratch/tfm_worktrees/sub/20261129-210253-s17c_gradefix6` | 12751d078 | yes | S11 D9 N76 X0 / 75 | WORK NOT ON MAIN (candidate) | s17c_gradefix6 |
| `/mnt/scratch/tfm_worktrees/sub/20261129-225644-s12n_item4cattack` | 12751d078 | yes | S0 D0 N11 X0 / 10 | WORK NOT ON MAIN (candidate) | s12n_item4cattack |
| `/mnt/scratch/tfm_worktrees/sub/20261129-231417-s12o_item4cfix1` | 12751d078 | yes | S0 D8 N46 X0 / 49 | WORK NOT ON MAIN (candidate) | s12o_item4cfix1 |
| `/mnt/scratch/tfm_worktrees/sub/20261130-003059-s17d_fix6attack` | 12751d078 | yes | S0 D0 N19 X0 / 19 | WORK NOT ON MAIN (candidate) | s17d_fix6attack |
| `/mnt/scratch/tfm_worktrees/sub/20261130-005421-s17e_r2draft` | 12751d078 | yes | S0 D0 N2 X0 / 2 | WORK NOT ON MAIN (candidate) | s17e_r2draft |
| `/mnt/scratch/tfm_worktrees/sub/20261130-060437-s12p_4cport` | d1dfa3fac | yes | S0 D8 N87 X0 / 87 | WORK NOT ON MAIN (candidate) | s12p_4cport |
| `/mnt/scratch/tfm_worktrees/sub/20261130-060437-s12q_4cattack` | d1dfa3fac | yes | S0 D0 N22 X0 / 21 | WORK NOT ON MAIN (candidate) | s12q_4cattack |
| `/mnt/scratch/tfm_worktrees/sub/20261130-070049-s12r_4cr1draft` | d1dfa3fac | yes | S0 D0 N2 X0 / 2 | WORK NOT ON MAIN (candidate) | s12r_4cr1draft |
| `/mnt/scratch/tfm_worktrees/sub/20261130-072538-s20a_consoleO0` | d1dfa3fac | yes | S0 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s20a_consoleO0 |
| `/mnt/scratch/tfm_worktrees/sub/20261130-100421-s12s_4cfix2` | d1dfa3fac | yes | S1 D8 N9 X0 / 15 | WORK NOT ON MAIN (candidate) | s12s_4cfix2 |
| `/mnt/scratch/tfm_worktrees/sub/20261130-100421-s21a_item6prep` | d1dfa3fac | yes | S0 D0 N2 X0 / 2 | WORK NOT ON MAIN (candidate) | s21a_item6prep |
| `/mnt/scratch/tfm_worktrees/sub/20261130-105235-s22a_outcomeK` | d1dfa3fac | yes | S1 D3 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s22a_outcomeK |
| `/mnt/scratch/tfm_worktrees/sub/20261130-105710-s21b_item6planv2` | d1dfa3fac | yes | S1 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s21b_item6planv2 |
| `/mnt/scratch/tfm_worktrees/sub/20261130-111910-s12t_4cfix2attack` | d1dfa3fac | yes | S1 D0 N19 X0 / 19 | WORK NOT ON MAIN (candidate) | s12t_4cfix2attack |
| `/mnt/scratch/tfm_worktrees/sub/20261130-111910-s22b_outcomeKattack` | d1dfa3fac | yes | S1 D0 N7 X0 / 7 | WORK NOT ON MAIN (candidate) | s22b_outcomeKattack |
| `/mnt/scratch/tfm_worktrees/sub/20261130-113356-s21c_item6planv3` | d1dfa3fac | yes | S1 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s21c_item6planv3 |
| `/mnt/scratch/tfm_worktrees/sub/20261130-115851-s12u_4cfix3` | d1dfa3fac | yes | S1 D8 N12 X0 / 14 | WORK NOT ON MAIN (candidate) | s12u_4cfix3 |
| `/mnt/scratch/tfm_worktrees/sub/20261130-115911-s22c_outcomeKr1draft` | d1dfa3fac | yes | S0 D0 N2 X0 / 2 | WORK NOT ON MAIN (candidate) | s22c_outcomeKr1draft |
| `/mnt/scratch/tfm_worktrees/sub/20261130-121556-s21d_item6planv4` | d1dfa3fac | yes | S0 D1 N1 X0 / 2 | WORK NOT ON MAIN (candidate) | s21d_item6planv4 |
| `/mnt/scratch/tfm_worktrees/sub/20261130-131530-s12v_4cfix3attack` | d1dfa3fac | yes | S1 D0 N23 X0 / 23 | WORK NOT ON MAIN (candidate) | s12v_4cfix3attack |
| `/mnt/scratch/tfm_worktrees/sub/20261130-150448-s23a_item6A` | 2eb65de4e | yes | S1 D4 N0 X0 / 4 | WORK NOT ON MAIN (candidate) | s23a_item6A |
| `/mnt/scratch/tfm_worktrees/sub/20261130-150450-s23g_item6G` | 2eb65de4e | yes | S4 D0 N0 X0 / 0 | SAME AS MAIN | s23g_item6G |
| `/mnt/scratch/tfm_worktrees/sub/20261130-150453-s23n_item6N` | 2eb65de4e | yes | S5 D2 N0 X0 / 2 | WORK NOT ON MAIN (candidate) | s23n_item6N |
| `/mnt/scratch/tfm_worktrees/sub/20261130-150456-s23d_item6D` | 2eb65de4e | yes | S7 D5 N0 X0 / 5 | WORK NOT ON MAIN (candidate) | s23d_item6D |
| `/mnt/scratch/tfm_worktrees/sub/20261130-150458-s23p_item7prior` | 2eb65de4e | yes | S0 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s23p_item7prior |
| `/mnt/scratch/tfm_worktrees/sub/20261130-171445-s23c_item6C` | 2eb65de4e | yes | S8 D3 N0 X0 / 2 | WORK NOT ON MAIN (candidate) | s23c_item6C |
| `/mnt/scratch/tfm_worktrees/sub/20261130-171447-s23k_K3` | 2eb65de4e | yes | S6 D2 N0 X0 / 2 | WORK NOT ON MAIN (candidate) | s23k_K3 |
| `/mnt/scratch/tfm_worktrees/sub/20261130-174348-s12w_4cfix4` | 2eb65de4e | yes | S1 D8 N11 X0 / 11 | WORK NOT ON MAIN (candidate) | s12w_4cfix4 |
| `/mnt/scratch/tfm_worktrees/sub/20261130-183028-s24s_item6sync` | 2eb65de4e | yes | S66 D16 N0 X0 / 13 | WORK NOT ON MAIN (candidate) | s24s_item6sync |
| `/mnt/scratch/tfm_worktrees/sub/20261130-184214-s12x_4cfix4attack` | 2eb65de4e | yes | S1 D0 N14 X0 / 14 | WORK NOT ON MAIN (candidate) | s12x_4cfix4attack |
| `/mnt/scratch/tfm_worktrees/sub/20261130-185427-s25a_item7plan` | 2eb65de4e | yes | S1 D0 N0 X0 / 0 | SAME AS MAIN | s25a_item7plan |
| `/mnt/scratch/tfm_worktrees/sub/20261130-212813-s26a_diaglevel` | 2eb65de4e | yes | S69 D15 N1 X0 / 13 | WORK NOT ON MAIN (candidate) | s26a_diaglevel |
| `/mnt/scratch/tfm_worktrees/sub/20261130-212814-s26b_trainrecords` | 2eb65de4e | yes | S0 D0 N1 X0 / 0 | SAME AS MAIN | s26b_trainrecords |
| `/mnt/scratch/tfm_worktrees/sub/20261130-215615-s26c_item6attack` | 2eb65de4e | yes | S0 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s26c_item6attack |
| `/mnt/scratch/tfm_worktrees/sub/20261130-221913-s26d_item6fix` | 2eb65de4e | yes | S72 D16 N2 X0 / 15 | WORK NOT ON MAIN (candidate) | s26d_item6fix |
| `/mnt/scratch/tfm_worktrees/sub/20261130-224648-s26e_item6reattack` | 2eb65de4e | yes | S0 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s26e_item6reattack |
| `/mnt/scratch/tfm_worktrees/sub/20261130-231138-s26f_item6fix2` | 2eb65de4e | yes | S84 D15 N2 X0 / 14 | WORK NOT ON MAIN (candidate) | s26f_item6fix2 |
| `/mnt/scratch/tfm_worktrees/sub/20261130-234147-s26g_item6reattack2` | 2eb65de4e | yes | S0 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s26g_item6reattack2 |
| `/mnt/scratch/tfm_worktrees/sub/20261201-000347-s26h_item6betareq` | 2eb65de4e | yes | S0 D0 N0 X0 / 0 | CLEAN | s26h_item6betareq |
| `/mnt/scratch/tfm_worktrees/sub/20261201-031842-s27a_publisher` | 883f39d7d | yes | S105 D7 N3 X0 / 6 | WORK NOT ON MAIN (candidate) | s27a_publisher |
| `/mnt/scratch/tfm_worktrees/sub/20261201-031842-s27b_k3release` | 883f39d7d | yes | S97 D9 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s27b_k3release |
| `/mnt/scratch/tfm_worktrees/sub/20261201-043640-s28a_lanec_regress` | 883f39d7d | yes | S115 D3 N3 X0 / 1 | WORK NOT ON MAIN (candidate) | s28a_lanec_regress |
| `/mnt/scratch/tfm_worktrees/sub/20261201-071718-s29a_ranges` | 62b3ad7b3 | yes | S1 D0 N0 X0 / 0 | SAME AS MAIN | s29a_ranges |
| `/mnt/scratch/tfm_worktrees/sub/20261201-071719-s29b_lottery` | 62b3ad7b3 | yes | S0 D0 N0 X0 / 0 | CLEAN | s29b_lottery |
| `/mnt/scratch/tfm_worktrees/sub/20261201-071719-s29c_selfplay` | 62b3ad7b3 | yes | S1 D0 N0 X0 / 0 | SAME AS MAIN | s29c_selfplay |
| `/mnt/scratch/tfm_worktrees/sub/20261201-080807-s30a_gpupolicy` | 62b3ad7b3 | yes | S1 D0 N0 X0 / 0 | SAME AS MAIN | s30a_gpupolicy |
| `/mnt/scratch/tfm_worktrees/sub/20261201-080808-s30b_oldruns` | 62b3ad7b3 | yes | S1 D0 N0 X0 / 0 | SAME AS MAIN | s30b_oldruns |
| `/mnt/scratch/tfm_worktrees/sub/20261201-080808-s30c_switchon` | 62b3ad7b3 | yes | S1 D0 N0 X0 / 0 | SAME AS MAIN | s30c_switchon |
| `/mnt/scratch/tfm_worktrees/sub/20261201-085926-s31a_item7planv2` | 62b3ad7b3 | yes | S0 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s31a_item7planv2 |
| `/mnt/scratch/tfm_worktrees/sub/20261201-090734-s32a_todocurrent` | 62b3ad7b3 | yes | S1 D1 N0 X0 / 0 | SAME AS MAIN | s32a_todocurrent |
| `/mnt/scratch/tfm_worktrees/sub/20261201-095645-s33a_item7planv3` | 673bfadf8 | yes | S2 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s33a_item7planv3 |
| `/mnt/scratch/tfm_worktrees/sub/20261201-100356-s34a_step06ready` | 32335aa72 | yes | S1 D0 N0 X0 / 0 | SAME AS MAIN | s34a_step06ready |
| `/mnt/scratch/tfm_worktrees/sub/20261201-100356-s34b_todocheck` | 32335aa72 | yes | S3 D0 N0 X0 / 0 | SAME AS MAIN | s34b_todocheck |
| `/mnt/scratch/tfm_worktrees/sub/20261201-104304-s35a_runbook06` | 32335aa72 | yes | S0 D1 N0 X0 / 0 | SAME AS MAIN | s35a_runbook06 |
| `/mnt/scratch/tfm_worktrees/sub/20261201-104305-s35b_verify06` | 32335aa72 | yes | S4 D0 N0 X0 / 0 | SAME AS MAIN | s35b_verify06 |
| `/mnt/scratch/tfm_worktrees/sub/20261201-192617-s36a_step23fix` | 75dc4130d | yes | S1 D6 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s36a_step23fix |
| `/mnt/scratch/tfm_worktrees/sub/20261201-192618-s36b_step23proof` | 75dc4130d | yes | S0 D1 N1 X0 / 2 | WORK NOT ON MAIN (candidate) | s36b_step23proof |
| `/mnt/scratch/tfm_worktrees/sub/20261201-192620-s36c_runbook06` | 75dc4130d | yes | S0 D1 N1 X0 / 2 | WORK NOT ON MAIN (candidate) | s36c_runbook06 |
| `/mnt/scratch/tfm_worktrees/sub/20261201-192621-s36d_verifyR2` | 75dc4130d | yes | S0 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s36d_verifyR2 |
| `/mnt/scratch/tfm_worktrees/sub/20261201-204510-s37x_step23attack` | 75dc4130d | yes | S3 D7 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s37x_step23attack |
| `/mnt/scratch/tfm_worktrees/sub/20261201-204511-s37a_lane1brief` | 75dc4130d | yes | S0 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s37a_lane1brief |
| `/mnt/scratch/tfm_worktrees/sub/20261201-204513-s37b_lane1driver` | 75dc4130d | yes | S0 D4 N2 X0 / 6 | WORK NOT ON MAIN (candidate) | s37b_lane1driver |
| `/mnt/scratch/tfm_worktrees/sub/20261201-211310-s38_U3` | 75dc4130d | yes | S0 D3 N7 X0 / 10 | WORK NOT ON MAIN (candidate) | s38_U3 |
| `/mnt/scratch/tfm_worktrees/sub/20261201-211311-s38_U2` | 75dc4130d | yes | S0 D1 N17 X0 / 18 | WORK NOT ON MAIN (candidate) | s38_U2 |
| `/mnt/scratch/tfm_worktrees/sub/20261201-211313-s38_U4` | 75dc4130d | yes | S0 D4 N10 X0 / 14 | WORK NOT ON MAIN (candidate) | s38_U4 |
| `/mnt/scratch/tfm_worktrees/sub/20261201-211315-s38_T` | 75dc4130d | yes | S0 D0 N25 X0 / 25 | WORK NOT ON MAIN (candidate) | s38_T |
| `/mnt/scratch/tfm_worktrees/sub/20261201-211317-s38f_step23fixup` | 75dc4130d | yes | S5 D7 N1 X0 / 8 | WORK NOT ON MAIN (candidate) | s38f_step23fixup |
| `/mnt/scratch/tfm_worktrees/sub/20261201-213053-s39a_addrmap_repo` | 75dc4130d | yes | S0 D0 N2 X0 / 2 | WORK NOT ON MAIN (candidate) | s39a_addrmap_repo |
| `/mnt/scratch/tfm_worktrees/sub/20261201-213055-s39b_addrmap_hosts` | 75dc4130d | yes | S0 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s39b_addrmap_hosts |
| `/mnt/scratch/tfm_worktrees/sub/20261201-213716-s40_statebackup` | 75dc4130d | yes | S0 D0 N0 X0 / 0 | CLEAN | s40_statebackup |
| `/mnt/scratch/tfm_worktrees/sub/20261201-214325-s41_rig-6600` | 75dc4130d | yes | S0 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s41_rig-6600 |
| `/mnt/scratch/tfm_worktrees/sub/20261201-214326-s41_rig-6600b` | 75dc4130d | yes | S0 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s41_rig-6600b |
| `/mnt/scratch/tfm_worktrees/sub/20261202-072120-s42a_step23auto` | 75dc4130d | yes | S6 D12 N2 X0 / 14 | WORK NOT ON MAIN (candidate) | s42a_step23auto |
| `/mnt/scratch/tfm_worktrees/sub/20261202-072123-s42t_step23autoproof` | 75dc4130d | yes | S4 D8 N1 X0 / 9 | WORK NOT ON MAIN (candidate) | s42t_step23autoproof |
| `/mnt/scratch/tfm_worktrees/sub/20261202-072126-s42r_b17map` | 75dc4130d | yes | S0 D0 N3 X0 / 3 | WORK NOT ON MAIN (candidate) | s42r_b17map |
| `/mnt/scratch/tfm_worktrees/sub/20261202-075543-s44h_hashsurvey` | 75dc4130d | yes | S0 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s44h_hashsurvey |
| `/mnt/scratch/tfm_worktrees/sub/20261202-075805-s43x_step23autoattack` | 75dc4130d | yes | S6 D13 N3 X0 / 15 | WORK NOT ON MAIN (candidate) | s43x_step23autoattack |
| `/mnt/scratch/tfm_worktrees/sub/20261202-075807-s43b_b17fix` | 75dc4130d | yes | S7 D14 N2 X0 / 16 | WORK NOT ON MAIN (candidate) | s43b_b17fix |
| `/mnt/scratch/tfm_worktrees/sub/20261202-075810-s43r_ramdiskfix` | 75dc4130d | yes | S7 D12 N2 X0 / 14 | WORK NOT ON MAIN (candidate) | s43r_ramdiskfix |
| `/mnt/scratch/tfm_worktrees/sub/20261202-083558-s45f_step23autofixup` | 75dc4130d | yes | S11 D11 N3 X0 / 13 | WORK NOT ON MAIN (candidate) | s45f_step23autofixup |
| `/mnt/scratch/tfm_worktrees/sub/20261202-091520-s46d_step23auto_deepseek` | 75dc4130d | yes | S4 D10 N4 X0 / 13 | WORK NOT ON MAIN (candidate) | s46d_step23auto_deepseek |
| `/mnt/scratch/tfm_worktrees/sub/20261202-094824-s47h_hashfields` | 75dc4130d | yes | S1 D8 N2 X0 / 10 | WORK NOT ON MAIN (candidate) | s47h_hashfields |
| `/mnt/scratch/tfm_worktrees/sub/20261202-095605-s48h_hashfields2` | 75dc4130d | yes | S1 D7 N2 X0 / 9 | WORK NOT ON MAIN (candidate) | s48h_hashfields2 |
| `/mnt/scratch/tfm_worktrees/sub/20261202-095607-s48d_hashcheckplan` | 75dc4130d | yes | S0 D0 N1 X0 / 1 | WORK NOT ON MAIN (candidate) | s48d_hashcheckplan |
| `/mnt/scratch/tfm_worktrees/sub/20261202-105959-s49x_hashattack2` | d6b4235af | yes | S1 D7 N2 X0 / 9 | WORK NOT ON MAIN (candidate) | s49x_hashattack2 |
| `/mnt/scratch/tfm_worktrees/sub/20261202-111655-s50c_step23combine` | d6b4235af | yes | S20 D13 N2 X0 / 11 | WORK NOT ON MAIN (candidate) | s50c_step23combine |
| `/mnt/scratch/tfm_worktrees/sub/20261202-111657-s50x_hashattack1` | d6b4235af | yes | S1 D8 N12 X0 / 20 | WORK NOT ON MAIN (candidate) | s50x_hashattack1 |
| `/mnt/scratch/tfm_worktrees/sub/20261202-111728-s50d_todolines` | d6b4235af | yes | S0 D3 N2 X0 / 5 | WORK NOT ON MAIN (candidate) | s50d_todolines |
| `/mnt/scratch/tfm_worktrees/sub/20261202-111816-s51f_hashfix2` | d6b4235af | yes | S3 D5 N7 X0 / 12 | WORK NOT ON MAIN (candidate) | s51f_hashfix2 |
| `/mnt/scratch/tfm_worktrees/sub/20261202-114945-s52x_hashattackv2` | d6b4235af | yes | S3 D5 N7 X0 / 12 | WORK NOT ON MAIN (candidate) | s52x_hashattackv2 |
| `/mnt/scratch/tfm_worktrees/sub/20261202-115658-s53f_hashfix1` | d6b4235af | yes | S3 D7 N2 X0 / 9 | WORK NOT ON MAIN (candidate) | s53f_hashfix1 |
| `/mnt/scratch/tfm_worktrees/sub/20261202-115727-s53d_todolines2` | d6b4235af | yes | S0 D24 N2 X0 / 26 | WORK NOT ON MAIN (candidate) | s53d_todolines2 |
| `/mnt/scratch/tfm_worktrees/sub/20261202-121136-s55b_launcher` | d6b4235af | yes | S0 D0 N6 X0 / 6 | WORK NOT ON MAIN (candidate) | s55b_launcher |
| `/mnt/scratch/tfm_worktrees/sub/20261202-121136-s55b_launcher/launcher_work` | 2dad56038 | NO | S0 D2 N8 X0 / 9 | NOT A TFM REPO | s55b_launcher |
| `/mnt/scratch/tfm_worktrees/sub/20261202-121138-s54f_hashfix3` | d6b4235af | yes | S3 D5 N7 X0 / 12 | WORK NOT ON MAIN (candidate) | s54f_hashfix3 |
| `/mnt/scratch/tfm_worktrees/sub/20261202-121140-s54x_step23batchattack` | d6b4235af | yes | S22 D13 N0 X0 / 9 | WORK NOT ON MAIN (candidate) | s54x_step23batchattack |
| `/mnt/scratch/tfm_worktrees/sub/20261202-124359-s56x_launcherattack` | d6b4235af | yes | S0 D0 N49 X0 / 49 | WORK NOT ON MAIN (candidate) | s56x_launcherattack |
| `/mnt/scratch/tfm_worktrees/sub/20261202-124359-s56x_launcherattack/launcher_work` | 2dad56038 | NO | S0 D2 N8 X0 / 9 | NOT A TFM REPO | s56x_launcherattack |
| `/mnt/scratch/tfm_worktrees/sub/20261202-124401-s56y_hashfixattack` | d6b4235af | yes | S3 D7 N10 X0 / 17 | WORK NOT ON MAIN (candidate) | s56y_hashfixattack |
| `/mnt/scratch/tfm_worktrees/sub/20261202-130449-s57f_step23fix` | d6b4235af | yes | S31 D7 N3 X0 / 3 | WORK NOT ON MAIN (candidate) | s57f_step23fix |
| `/mnt/scratch/tfm_worktrees/sub/20261202-131233-s58l_launcherfix` | d6b4235af | yes | S0 D0 N45 X0 / 45 | WORK NOT ON MAIN (candidate) | s58l_launcherfix |
| `/mnt/scratch/tfm_worktrees/sub/20261202-131233-s58l_launcherfix/launcher_work` | 2dad56038 | NO | S0 D2 N8 X0 / 9 | NOT A TFM REPO | s58l_launcherfix |
| `/mnt/scratch/tfm_worktrees/sub/20261202-131235-s58h_hashcombine` | d6b4235af | yes | S8 D8 N21 X0 / 28 | WORK NOT ON MAIN (candidate) | s58h_hashcombine |
| `/mnt/scratch/tfm_worktrees/sub/20261202-134424-s59x_launcherattack2` | d6b4235af | yes | S0 D0 N32 X0 / 32 | WORK NOT ON MAIN (candidate) | s59x_launcherattack2 |
| `/mnt/scratch/tfm_worktrees/sub/20261202-134424-s59x_launcherattack2/launcher_work` | 2dad56038 | NO | S0 D2 N8 X0 / 9 | NOT A TFM REPO | s59x_launcherattack2 |
| `/mnt/scratch/tfm_worktrees/sub/20261202-141225-s60l_launcherfix2` | d6b4235af | yes | S0 D0 N32 X0 / 32 | WORK NOT ON MAIN (candidate) | s60l_launcherfix2 |
| `/mnt/scratch/tfm_worktrees/sub/20261202-141225-s60l_launcherfix2/launcher_work` | 2dad56038 | NO | S0 D2 N8 X0 / 9 | NOT A TFM REPO | s60l_launcherfix2 |
| `/mnt/scratch/tfm_worktrees/sub/20261202-141227-s60p_freshproof` | d6b4235af | yes | S0 D0 N56 X0 / 55 | WORK NOT ON MAIN (candidate) | s60p_freshproof |
| `/mnt/scratch/tfm_worktrees/sub/20261202-141229-s60x_lastattack` | d6b4235af | yes | S31 D7 N22 X0 / 22 | WORK NOT ON MAIN (candidate) | s60x_lastattack |
| `/mnt/scratch/tfm_worktrees/sub/20261202-150526-s61l_launcherclaudemd` | d6b4235af | yes | S0 D0 N5 X0 / 5 | WORK NOT ON MAIN (candidate) | s61l_launcherclaudemd |
| `/mnt/scratch/tfm_worktrees/sub/20261202-150526-s61l_launcherclaudemd/launcher_work` | 2dad56038 | NO | S0 D2 N8 X0 / 9 | NOT A TFM REPO | s61l_launcherclaudemd |
| `/mnt/scratch/tfm_worktrees/sub/s47h_export` | - | - |  | NO COMMITS (HEAD unborn) | s47h_export |
| `/mnt/scratch/tfm_worktrees/sub/s47h_lanes/ch14_compare` | 75dc4130d | yes | S1 D8 N0 X0 / 8 | WORK NOT ON MAIN (candidate) | s47h_lanes |
| `/mnt/scratch/tfm_worktrees/sub/s47h_lanes/ch14_single` | 75dc4130d | yes | S1 D8 N0 X0 / 8 | WORK NOT ON MAIN (candidate) | s47h_lanes |
| `/mnt/scratch/tfm_worktrees/sub/s47h_lanes/chapter1` | 75dc4130d | yes | S1 D8 N0 X0 / 8 | WORK NOT ON MAIN (candidate) | s47h_lanes |
| `/mnt/scratch/tfm_worktrees/sub/s47h_lanes/flag_binding` | 75dc4130d | yes | S1 D8 N0 X0 / 8 | WORK NOT ON MAIN (candidate) | s47h_lanes |
| `/mnt/scratch/tfm_worktrees/sub/s47h_lanes/grading_code_gates` | 75dc4130d | yes | S1 D8 N0 X0 / 8 | WORK NOT ON MAIN (candidate) | s47h_lanes |
| `/mnt/scratch/tfm_worktrees/sub/s47h_lanes/grading_link` | 75dc4130d | yes | S1 D8 N0 X0 / 8 | WORK NOT ON MAIN (candidate) | s47h_lanes |
| `/mnt/scratch/tfm_worktrees/sub/s47h_lanes/hash` | 75dc4130d | yes | S1 D8 N0 X0 / 8 | WORK NOT ON MAIN (candidate) | s47h_lanes |
| `/mnt/scratch/tfm_worktrees/sub/s47h_lanes/item4_reach` | 75dc4130d | yes | S1 D8 N0 X0 / 8 | WORK NOT ON MAIN (candidate) | s47h_lanes |
| `/mnt/scratch/tfm_worktrees/sub/s47h_lanes/item4c` | 75dc4130d | yes | S1 D8 N0 X0 / 8 | WORK NOT ON MAIN (candidate) | s47h_lanes |
| `/mnt/scratch/tfm_worktrees/sub/s47h_lanes/item4c_2eb65de` | 75dc4130d | yes | S1 D8 N0 X0 / 8 | WORK NOT ON MAIN (candidate) | s47h_lanes |
| `/mnt/scratch/tfm_worktrees/sub/s47h_lanes/nn1b` | 75dc4130d | yes | S1 D8 N0 X0 / 8 | WORK NOT ON MAIN (candidate) | s47h_lanes |
| `/mnt/scratch/tfm_worktrees/sub/s47h_lanes/repro_item4c/tree_patched` | - | - |  | NO COMMITS (HEAD unborn) | s47h_lanes |
| `/mnt/scratch/tfm_worktrees/sub/s47h_lanes/step0_switches` | 75dc4130d | yes | S1 D8 N0 X0 / 8 | WORK NOT ON MAIN (candidate) | s47h_lanes |
| `/mnt/scratch/tfm_worktrees/sub/s47h_lanes/step0_trse` | 75dc4130d | yes | S1 D8 N0 X0 / 8 | WORK NOT ON MAIN (candidate) | s47h_lanes |
| `/mnt/scratch/tfm_worktrees/sub/s47h_lanes/vmap_guard` | 75dc4130d | yes | S1 D8 N0 X0 / 8 | WORK NOT ON MAIN (candidate) | s47h_lanes |
| `/mnt/scratch/tfm_worktrees/sub/s47h_lanes/vote_harness` | 75dc4130d | yes | S1 D8 N0 X0 / 8 | WORK NOT ON MAIN (candidate) | s47h_lanes |
| `/mnt/scratch/tfm_worktrees/sub/s53f_lanes/applycheck.pN2K` | - | - |  | NO COMMITS (HEAD unborn) | s53f_lanes |
| `/mnt/scratch/tfm_worktrees/sub/s53f_lanes/chapter1` | d6b4235af | yes | S2 D7 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s53f_lanes |
| `/mnt/scratch/tfm_worktrees/sub/s53f_lanes/flag_binding` | d6b4235af | yes | S2 D7 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s53f_lanes |
| `/mnt/scratch/tfm_worktrees/sub/s53f_lanes/grading_code_gates` | d6b4235af | yes | S2 D7 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s53f_lanes |
| `/mnt/scratch/tfm_worktrees/sub/s53f_lanes/grading_link` | d6b4235af | yes | S2 D7 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s53f_lanes |
| `/mnt/scratch/tfm_worktrees/sub/s53f_lanes/hash` | d6b4235af | yes | S2 D7 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s53f_lanes |
| `/mnt/scratch/tfm_worktrees/sub/s53f_lanes/nn1b` | d6b4235af | yes | S3 D7 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s53f_lanes |
| `/mnt/scratch/tfm_worktrees/sub/s53f_lanes/step0_trse` | d6b4235af | yes | S2 D7 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s53f_lanes |
| `/mnt/scratch/tfm_worktrees/sub/s53f_lanes/vote_harness` | d6b4235af | yes | S2 D7 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | s53f_lanes |
| `/mnt/scratch/tfm_worktrees/sub/s6e_scratch/base_5c0e8d2` | 5c0e8d21c | yes | S0 D1 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | s6e_scratch |
| `/mnt/scratch/tfm_worktrees/sub/s6f_scratch/clone` | 5c0e8d21c | yes | S0 D10 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s6f_scratch |
| `/mnt/scratch/tfm_worktrees/sub/s6g_scratch/clone` | 5c0e8d21c | yes | S0 D10 N0 X0 / 6 | WORK NOT ON MAIN (candidate) | s6g_scratch |
| `/mnt/scratch/tfm_worktrees/sub/s6g_scratch/control` | 5c0e8d21c | yes | S0 D0 N0 X0 / 0 | CLEAN | s6g_scratch |
| `/mnt/scratch/tfm_worktrees/sub/s6i_scratch/before` | 5c0e8d21c | yes | S0 D10 N0 X0 / 5 | WORK NOT ON MAIN (candidate) | s6i_scratch |
| `/mnt/scratch/tfm_worktrees/sub/s6i_scratch/clone` | 5c0e8d21c | yes | S4 D6 N0 X0 / 0 | SAME AS MAIN | s6i_scratch |
| `/mnt/scratch/tfm_worktrees/sub/s6i_scratch/control` | 5c0e8d21c | yes | S0 D0 N0 X0 / 0 | CLEAN | s6i_scratch |
| `/mnt/scratch/tfm_worktrees/sub/s7b_scratch/tree_mH` | 5c0e8d21c | yes | S0 D925 N42 X1633 / 962 | WORK NOT ON MAIN (candidate) | s7b_scratch |
| `/mnt/scratch/tfm_worktrees/sub/s7c_scratch/tree_mH` | 5c0e8d21c | yes | S0 D928 N48 X1630 / 971 | WORK NOT ON MAIN (candidate) | s7c_scratch |
| `/mnt/scratch/tfm_worktrees/sub/s7c_scratch/tree_mT` | 5c0e8d21c | yes | S0 D928 N48 X1630 / 971 | WORK NOT ON MAIN (candidate) | s7c_scratch |
| `/mnt/scratch/tfm_worktrees/sub/w2gate_runs/base` | fcd2aeb80 | yes | S1 D0 N0 X0 / 0 | SAME AS MAIN | w2gate_runs |
| `/mnt/scratch/tfm_worktrees/sub/w2gate_runs/mutant` | fcd2aeb80 | yes | S42 D6 N0 X0 / 1 | WORK NOT ON MAIN (candidate) | w2gate_runs |
| `/mnt/scratch/tfm_worktrees/sub/w2gate_runs/step0` | fcd2aeb80 | yes | S42 D6 N0 X0 / 0 | SAME AS MAIN | w2gate_runs |
| `/mnt/scratch/tfm_worktrees/volume_limit` | 76739247e | yes | S2 D3 N0 X0 / 0 | SAME AS MAIN | volume_limit |
| `/mnt/scratch/tfm_worktrees/w2_watcher_hook` | 5f6c1924a | yes | S4 D4 N2 X0 / 2 | WORK NOT ON MAIN (candidate) | w2_watcher_hook |
| `/mnt/scratch/tfm_worktrees/w3_binding_design` | 14815a794 | yes | S9 D5 N3 X0 / 2 | WORK NOT ON MAIN (candidate) | w3_binding_design |
| `/mnt/scratch/tfm_worktrees/wp1_stage_a` | 0066b6e9a | yes | S1 D0 N0 X0 / 0 | SAME AS MAIN | wp1_stage_a |
| `/mnt/scratch/tfm_worktrees/wp2_stage_a` | 0066b6e9a | yes | S1 D0 N0 X0 / 0 | SAME AS MAIN | wp2_stage_a |
| `/mnt/scratch/tmp_item4c/lanes/p_benching` | e29271d05 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | tmp_item4c |
| `/mnt/scratch/tmp_item4c/lanes/p_c1` | e29271d05 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | tmp_item4c |
| `/mnt/scratch/tmp_item4c/lanes/p_c2` | e29271d05 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | tmp_item4c |
| `/mnt/scratch/tmp_item4c/lanes/p_ch14_land` | e29271d05 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | tmp_item4c |
| `/mnt/scratch/tmp_item4c/lanes/p_ch14_w1` | e29271d05 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | tmp_item4c |
| `/mnt/scratch/tmp_item4c/lanes/p_ch14_w2` | e29271d05 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | tmp_item4c |
| `/mnt/scratch/tmp_item4c/lanes/p_e2e_step3` | e29271d05 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | tmp_item4c |
| `/mnt/scratch/tmp_item4c/lanes/p_e2e_wf` | e29271d05 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | tmp_item4c |
| `/mnt/scratch/tmp_item4c/lanes/p_flag_bind` | e29271d05 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | tmp_item4c |
| `/mnt/scratch/tmp_item4c/lanes/p_item4b` | e29271d05 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | tmp_item4c |
| `/mnt/scratch/tmp_item4c/lanes/p_item4c` | e29271d05 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | tmp_item4c |
| `/mnt/scratch/tmp_item4c/lanes/p_ll6` | e29271d05 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | tmp_item4c |
| `/mnt/scratch/tmp_item4c/lanes/p_ll8` | e29271d05 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | tmp_item4c |
| `/mnt/scratch/tmp_item4c/lanes/p_ll_fs` | e29271d05 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | tmp_item4c |
| `/mnt/scratch/tmp_item4c/lanes/p_prng_enc` | e29271d05 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | tmp_item4c |
| `/mnt/scratch/tmp_item4c/lanes/p_reach` | e29271d05 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | tmp_item4c |
| `/mnt/scratch/tmp_item4c/lanes/p_registry` | e29271d05 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | tmp_item4c |
| `/mnt/scratch/tmp_item4c/lanes/p_selfplay_nn` | e29271d05 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | tmp_item4c |
| `/mnt/scratch/tmp_item4c/lanes/p_vmap_guard` | e29271d05 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | tmp_item4c |
| `/mnt/scratch/tmp_item4c/lanes/p_vote` | e29271d05 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | tmp_item4c |
| `/mnt/scratch/tmp_item4c/lanes/p_why_runner` | e29271d05 | yes | S0 D8 N0 X0 / 7 | WORK NOT ON MAIN (candidate) | tmp_item4c |

Out-of-scope TFM clones found and scanned (65; HEAD on main; item 4c and item 6 proof or attack lanes, TEST SCRATCH):

| Folder | HEAD | HEAD on main | status S/D/N/X |
|---|---|---|---|
| `/home/michael/agent_lanes_20261130/proof4c/i4c_A_d1dfa3f_4B` | d1dfa3fac | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/proof4c/i4c_A_d1dfa3f_4C` | d1dfa3fac | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/proof4c/i4c_A_d1dfa3f_L0` | d1dfa3fac | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/proof4c/i4c_A_d1dfa3f_L1` | d1dfa3fac | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/proof4c/i4c_A_d1dfa3f_L2` | d1dfa3fac | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/proof4c/i4c_A_d1dfa3f_L3` | d1dfa3fac | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/proof4c/i4c_A_d1dfa3f_WF2` | d1dfa3fac | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/proof4c/i4c_B_d1dfa3f_4B` | d1dfa3fac | yes | S0 D0 N0 X0 |
| `/home/michael/agent_lanes_20261130/proof4c/i4c_B_d1dfa3f_L0` | d1dfa3fac | yes | S0 D0 N0 X0 |
| `/home/michael/agent_lanes_20261130/proof4c/i4c_B_d1dfa3f_L1` | d1dfa3fac | yes | S0 D0 N0 X0 |
| `/home/michael/agent_lanes_20261130/proof4c/i4c_B_d1dfa3f_L2` | d1dfa3fac | yes | S0 D0 N0 X0 |
| `/home/michael/agent_lanes_20261130/proof4c/i4c_B_d1dfa3f_L3` | d1dfa3fac | yes | S0 D0 N0 X0 |
| `/home/michael/agent_lanes_20261130/proof4c/i4c_B_d1dfa3f_WF2` | d1dfa3fac | yes | S0 D0 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12p/pristine_d1dfa3f` | d1dfa3fac | yes | S0 D0 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12q/base` | 12751d078 | yes | S0 D0 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12q/code` | 12751d078 | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12s/A2_4c` | d1dfa3fac | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12s/A3_4c` | d1dfa3fac | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12s/A_4c` | d1dfa3fac | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12s/B_4b` | d1dfa3fac | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12s/C_rest` | d1dfa3fac | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12s/D_grl` | d1dfa3fac | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12s/R_4b` | d1dfa3fac | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12s/R_4c` | d1dfa3fac | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12s/R_C` | d1dfa3fac | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12s/R_D` | d1dfa3fac | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12t_4cfix2attack/clone` | d1dfa3fac | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12u/R_4b` | d1dfa3fac | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12u/R_4c` | d1dfa3fac | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12u/R_4c2` | d1dfa3fac | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12u/R_C` | d1dfa3fac | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12u/R_D` | d1dfa3fac | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12u/smoke` | d1dfa3fac | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12v_4cfix3attack/clone` | d1dfa3fac | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12w_4cfix4/R_4b` | 2eb65de4e | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12w_4cfix4/R_4c` | 2eb65de4e | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12w_4cfix4/R_C` | 2eb65de4e | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12w_4cfix4/smoke` | 2eb65de4e | yes | S0 D8 N1 X0 |
| `/home/michael/agent_lanes_20261130/s12x_4cfix4attack/suite` | 2eb65de4e | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12x_4cfix4attack/tgt` | 2eb65de4e | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/s12x_4cfix4attack/v3clone` | 2eb65de4e | yes | S0 D8 N0 X0 |
| `/home/michael/agent_lanes_20261130/s22b_outcomeKattack/clone` | d1dfa3fac | yes | S0 D3 N0 X0 |
| `/home/michael/agent_lanes_20261130/s22b_outcomeKattack/gl` | d1dfa3fac | yes | S0 D2 N0 X0 |
| `/home/michael/agent_lanes_20261130/s23a_item6A/base` | 2eb65de4e | yes | S0 D0 N0 X0 |
| `/home/michael/agent_lanes_20261130/s23d_item6D/base_2eb65de` | 2eb65de4e | yes | S0 D0 N0 X0 |
| `/home/michael/agent_lanes_20261130/s23n_item6N/clone_base` | 2eb65de4e | yes | S0 D0 N0 X0 |
| `/home/michael/agent_lanes_20261130/s23n_item6N/clone_wrf` | 2eb65de4e | yes | S2 D3 N0 X0 |
| `/home/michael/agent_lanes_20261130/s24s_item6sync/c1` | 2eb65de4e | yes | S32 D16 N0 X0 |
| `/home/michael/agent_lanes_20261130/s24s_item6sync/c2` | 2eb65de4e | yes | S33 D20 N0 X0 |
| `/home/michael/agent_lanes_20261130/s24s_item6sync/old` | 2eb65de4e | yes | S0 D0 N0 X0 |
| `/home/michael/agent_lanes_20261130/s24s_item6sync/p1` | 2eb65de4e | yes | S32 D16 N0 X0 |
| `/home/michael/agent_lanes_20261130/s24s_item6sync/p2` | 2eb65de4e | yes | S32 D16 N0 X0 |
| `/home/michael/agent_lanes_20261130/s26c_item6attack/base` | 2eb65de4e | yes | S0 D0 N0 X0 |
| `/home/michael/agent_lanes_20261130/s26c_item6attack/clone` | 2eb65de4e | yes | S71 D19 N1 X0 |
| `/home/michael/agent_lanes_20261130/s26c_item6attack/mut_M1` | 2eb65de4e | yes | S71 D19 N1 X0 |
| `/home/michael/agent_lanes_20261130/s26c_item6attack/mut_M2` | 2eb65de4e | yes | S71 D19 N1 X0 |
| `/home/michael/agent_lanes_20261130/s26c_item6attack/mut_M3` | 2eb65de4e | yes | S70 D20 N1 X0 |
| `/home/michael/agent_lanes_20261130/s26c_item6attack/mut_M4` | 2eb65de4e | yes | S71 D19 N1 X0 |
| `/home/michael/agent_lanes_20261130/s26d_item6fix/l1` | 2eb65de4e | yes | S72 D16 N2 X0 |
| `/home/michael/agent_lanes_20261130/s26d_item6fix/l2` | 2eb65de4e | yes | S72 D16 N2 X0 |
| `/home/michael/agent_lanes_20261130/s26e_item6reattack/clone` | 2eb65de4e | yes | S81 D18 N2 X0 |
| `/home/michael/agent_lanes_20261130/s26e_item6reattack/clone_v2` | 2eb65de4e | yes | S81 D18 N1 X0 |
| `/home/michael/agent_lanes_20261130/s26g_item6reattack2/clone` | 2eb65de4e | yes | S95 D16 N2 X0 |
| `/home/michael/agent_lanes_20261201/s27b_k3release/clone` | 883f39d7d | yes | S98 D11 N0 X0 |
| `/home/michael/tfm_loop_selftest/run_20261202T100610/base_tree` | 2eb65de4e | yes | S0 D0 N0 X0 |
