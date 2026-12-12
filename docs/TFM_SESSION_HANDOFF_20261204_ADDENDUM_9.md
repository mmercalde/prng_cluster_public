# TFM session handoff 2026-12-04, addendum 9 (17:40 PST). START HERE.

This file stands on its own for a new chat and wins over addenda 1 to 8 where they differ. Main on VM101 (`~/distributed_prng_analysis`) and both remotes are at `56c5ee7`. Nothing is committed after it.

Owner 17:37: "lets begina new chat- make sure to include ALL master todo list - file audit you did for the missing self play-pending list and the running agents and anything else i missed".

## 1. First things the new chat does

1. Append the owner's 17:37 line (above, word for word) to `logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt` on VM101 if the last line of that file is still the 17:32 line.
2. `# run on VM101`: `api-agent status | tail -4`. Read the reports of the three agents in section 2 yourself.
3. Check the 16:10 and 18:10 auto-save runs: `systemctl status tfm-state-backup.service | head -12`.
4. Then follow section 4 in order.

VM101 web terminal: Chrome deviceId 337d9ee9-34bf-4c11-b6a3-c487c96374e1, http://127.0.0.1:7681, confirm hostname `zeus-ubuntu-vm` before typing. Clone the public repo (`mmercalde/prng_cluster_public`) before asking the owner for files.

## 2. Agents running (started 17:34, Opus, subscription route, each in its own clone of main at `56c5ee7`, none may commit)

| Agent | Folder | Brief | Report to read |
|---|---|---|---|
| s97a-item7-port (cap $12) | `~/tfm_worktrees/s97a` | `~/tfm_worktrees/_briefs/s97a.txt` | `docs/drafts/item7_v1/READY_ITEM7_PORT_20261204.md` in its folder |
| s97x-item7-attack (cap $12) | `~/tfm_worktrees/s97x` | `_briefs/s97x.txt` | `docs/drafts/item7_v1/ATTACK_ITEM7_LANE1_20261204.md` |
| s97d-docs-landing (cap $8) | `~/tfm_worktrees/s97d` | `_briefs/s97d.txt` | `docs/drafts/item6_v1/READY_S97D_DOCS_LANDING_20261204.md` |

- s97a: brings item 7 Lane 1 (walk-forward gate v1, built 2026-12-01 on `75dc413`, row A1) from the six folders under `/mnt/scratch/tfm_worktrees/sub/` (`20261201-204511-s37a_lane1brief`, `-204513-s37b_lane1driver`, `-211311-s38_U2`, `-211310-s38_U3`, `-211313-s38_U4`, `-211315-s38_T`) onto main, runs its tests, lists U2's departures from the brief. Lead check: of the existing files the gate changes, only `agents/watcher_agent.py` changed on main since `75dc413` (44 lines, `git diff --stat 75dc413 56c5ee7`); it is an owner-by-hand file.
- s97x: attacks the gate (leakage, pass bar, reservation, apply and rollback, statistics, fail-open paths).
- s97d: one documents landing: rows A13, A14, A17, A19 (A12 reported only), plus today's records (hash `56c5ee7` into the boundary row, B38 result, S149 defect row, missing-file row, owner's selfplay direction row, runbook corrections), then `scripts/todo_landing_check.py`.
- A check-in was scheduled for 18:00 in the old chat (trigger trig_01Xf4ex1LWBCVr9WT1UPyix8); the new chat must check by itself.
- After the agents: the lead reads all three reports, settles U2's departures with the owner, one fix pass if the attack finds anything, Beta before commit for item 7 (code), owner yes, owner lands. `/mnt/scratch` is 93% full (28 GB free); `~` has 375 GB free.

## 3. What happened today (2026-12-04)

Landings, all by the owner's hand: `3e0d75e` (exchange R1), `e446987` (documents, 63 files, includes the four audit reports), `166d911` (exchange R2), `700b2f2` (exchange R3), `56c5ee7` (discovery boundary code, 16 files).

Session permission fact: the auto-mode classifier refused the lead typing `land` into `owner_land.py`. Post the full command with a host tag; the owner types `land`.

### Screen trial 1 (row B38): finished, both arms

Development data on the discovery prefix `[0, 4402)`, seed range `[0, 2^26)`, VM101's 3080 Ti. Not a counted result, no verdict.

| | Bayesian arm | Random control arm |
|---|---|---|
| tries complete | 30 of 30 | 30 of 30 |
| tries with no survivors | 18 | 26 |
| tries with survivors | 12 | 4 |
| pool hits | 138 | 27 |
| expected by chance | 126.05 | 24.40 |
| hits / expected | 1.09 | 1.11 |

- Evidence: `~/tfm_worktrees/_read/s91/arm1_final.txt`, `arm2_final.txt`; trees `~/screen1_bayes_20261204` (study `window_opt_1796429748`), `~/screen1_random_20261204` (30 one-trial studies, sampler seeds 1001-1030, logs `logs/screen/rand_001..030`); inputs `~/screen1_inputs`; scripts `~/tfm_worktrees/_read/s91/screen1_*.sh`.
- Random arm checks: 30 of 30 explicit_shutdown, 0 tracebacks, 0 "no records reached the scorer", tree clean, port 5700 free.
- Limit: at this seed range most windows are empty, so the quick score mostly measured "any survivors". Settling measurement: the same trial at a larger seed range, on draws outside the prefix.
- Defect found (S149): `window_optimizer_bayesian.py:232-296` writes regular files `bidirectional_survivors_all.npz` / `_binary.npz` over the D3.5 finalizer's symlinks when a trial has 1 to 9 survivors; the finalizer then stops (`utils/run_finalizer.py:1407`, PublicationError). Seen at Bayesian launch 6; avoided with `PRNG_FLUSH_EVERY=1`. Stray files kept in `~/screen1_bayes_20261204/logs/screen/launch_006/s149_regular_files_moved_aside/`. Prior record: `docs/SESSION_CHANGELOG_20260321_S149.md`, `_S152.md`. Needs a code fix, Beta before commit.
- Two gaps: a fresh worktree has no `optuna_studies/` and no git-ignored `schemas/field_mappings.json`; Step 1 fails without them.

### Owner's selfplay direction (ruling file lines 16:36 to 17:18; quote from the file, not from here)

- The cheap screen is "basicaly a baby version of range- miner". Use RANGE-MINER as selfplay, "as a seperate script or code as its designed".
- RX 6600 rigs: brute force. 3080 Tis: ML (one allocated now, the design is for both).
- Selfplay runs when TFM has finished Steps 0-6 and its pools and is idle, waiting for new draws or WATCHER direction.
- "the operting contract is tenative- we are in development": plan from his words.
- 17:18: "this is a desgn decision- needs to goto beta also- also do we need to clone range miner so that it stays seperate?"
- Lead's position, not a decision: one engine, no clone; selfplay is a separate caller script with its own books and data. Speed fix for U-34 (B37) is RANGE-MINER's persistent workers, not a new mechanism.

### Backup (owner's item 6)

- Auto-save `tfm-state-backup.timer` runs every 2 h (`~/bin/tfm_state_backup.sh`; .bak `~/bin/tfm_state_backup.sh.bak-20261204-pre-roots`); it now also reads `/mnt/scratch/tfm_worktrees`, `s91`, `s92`. 14:10 run succeeded.
- Only-copy content (16.93 GB, 462,324 files) copied to `~/tfm_only_copy_20261204/` and `root@192.168.3.128:/mnt/crucial-bk/tfm-only-copy-20261204/`.
- The 282 GB image `/mnt/crucial-bk/dump/vzdump-qemu-101-2026_11_29-02_17_02.vma.zst` stays (owner 13:11). 173 GB free there.
- Rows C18, C19, C24 may still read as before these steps: check them and update in the documents landing.

## 4. Pending, in order

1. Read the three agent reports (section 2). Bring the documents landing command to the owner.
2. Item 7 port: settle U2 departures, fix pass if needed, Beta round, owner yes, landing (owner lands `watcher_agent.py` by hand).
3. Selfplay design: lead reads the prior record himself (`docs/drafts/item6_v1/PRIOR_RECORD_U34_MULTI_TRIAL_20261204.md`, `RECONCILIATION_SELFPLAY_20261203.md`, `PRIOR_RECORD_LL12_LL14_20261204.md`, `DESIGN_SELFPLAY_NN_20261127.md`, November selfplay designs), then one Beta design request with a proper Prior record and the owner's words verbatim; bring both views with one recommendation.
4. S149 code fix. U-34 fix (B37). LL-12/LL-14 rework (A3). Courtesy note to Beta on boundary fix pass 4 (Beta has not read it). Strict mutant credit in the other suites.
5. Branch read, owed by the lead himself (owner: "Read the differing files yourself; do not hand that to agents"): 40 of 53 differing files read (39 nothing to port, 1 real = row A9). 13 heavy files unread: step2-repair (`full_scoring_worker.py`, `generate_step3_scoring_jobs.py`, `meta_prediction_optimizer_anti_overfit.py`, `prediction_generator.py`, `run_step3_full_scoring.sh`, `utils/step2_config.py`); selfplay-nn (`chapter_13_acceptance.py`, `inner_episode_trainer.py`, `selfplay_fold_worker.py`, `selfplay_orchestrator.py`, `tests/test_selfplay_nn.py`, X-SELFPLAY-NN R1 request); `s173_pre_split_backup:persistent_worker_coordinator.py`. Notes: `~/tfm_worktrees/_read/s91/lineage.txt`, `small_diffs.txt`, `mid_diffs.txt`; `docs/drafts/item6_v1/BRANCH_FILE_LINEAGE_20261204.md`.
6. Runs 1-3 of Steps 0-6 (owner go, rig PSU; stale-chunk fix is in at `b7f2a8c`). Then rig code sync.
7. Owner words wanted: A12 (land or drop loop overview v1.1), A23 (keep or let go the 714 MB Step 3 blob), and the owner questions in rows B1-B3, B5, B7-B9, B12, B21, B22, B26, B27, B32, B33, C21.

Order agreed 2026-12-04: (1) runs 1-3 of Steps 0-6; (2) rig code sync and after-run rows; (3) selfplay: boundary (done `56c5ee7`), first screen trial (done), LL-12/LL-14; (4) item 7 gate. Owner 17:32 moved item 7 up as quick work with agents.

## 5. The file audit (what was built and never landed)

Owner 07:03: "I want to make 100% certain NOTHING gets ommitted like self play previously.NOTHING!!!". Four reports, all on main in `docs/drafts/item6_v1/`:

- `AUDIT_UNLANDED_BRANCHES_20261204.md` (382 lines)
- `AUDIT_UNLANDED_WORKTREES_20261204.md` (1,409 lines)
- `AUDIT_PASS2_FILES_20261204.md` (474 lines; s96b)
- `AUDIT_PASS2_GIT_OBJECTS_20261204.md` (203 lines)
- plus `BRANCH_FILE_LINEAGE_20261204.md` and `RECONCILIATION_SELFPLAY_20261203.md` (the selfplay record that started it).

Every finding has a row in section 0b of `docs/TODO_CONSOLIDATED.md` (A = built, not on main; B = open items with no earlier row; C = records and evidence with one copy). All rows are listed in section 6. Still owed from the audit: C15 (landing check that fails on unnamed unlanded work), C16 (rest of the second pass).

## 6. Master to-do list: every open row (`docs/TODO_CONSOLIDATED.md` at `56c5ee7`, 674 lines; the file is the authority, this is its short form)

### Section 0, build order

Landed: 1 LL-7/LL-8; 1b Step 6 scaler refusal; 2 Unit W; 3 selfplay trains the NN (lane 1); Step 5 old path refuses; Step 0 repair; 4 Step 2 settings reach Steps 3 and 5 (v1, 4b, 4c); grading link `d1dfa3f`; outcome-known log `2eb65de`; to-do landing check; file-hash policy; Step 3 stale-chunk fix `b7f2a8c`; practice streams library `406c889`; cheap screen `bd5eb56`; CD-17 `406c889`; random sampler `07e018b`; discovery boundary `56c5ee7`.

Open:
- 6: loop wiring, PARTLY LANDED `62b3ad7`; lane 3 (LL-12, LL-13, LL-14, CD-17) not all on main; follow-ups recorded.
- 7: walk-forward gate. Lane 1 built, unlanded (A1; agents s97a, s97x now). Lanes 2 (fleet/GPU route) and 3 (live route) not built. Not ruled: WATCHER changing gate settings, release rule, plan v3 OQ-2/4/5.
- Step 0-6 test pass under WATCHER: NOT RUN; three runs chosen, starting with run I's settings.
- 5: Step 5 trees in parallel: NOT STARTED.
- 8: practice streams: library landed; PRAC rows B16-B18 open.
- Full code sync to the rigs: NOT STARTED (after the three runs).
- B-2: two Step 2/3 runs on one host share `/dev/shm/prng/stepN`: NOT BUILT.
- Item 4c follow-ups (failed compare-models child follow-up; symlink guard; two weak gates; stale default history cache): recorded.
- Root `test_prediction_generator.py` red, 12 failures, pre-existing: fix or retire, owner's call.
- Chapter 13 `.previous_diagnostics.json` written in place, no lock: OPEN.
- Audit-only triggers still reach the approval call: recorded.
- Step 6 re-reads the scored file after the W2 check: recorded, due before counted W2 use.
- K2 paths independent (practice grade can reach the real grades file): guard due with item 6's first cycle.
- K1 writer sync-on-retry and clock; K5 malformed key; small K1 notes: recorded, due before activation.
- `.gitignore` lines for `predictions/outcome_known.jsonl` and K3 files: owner by hand.
- Hash open items H2, S5, A6, non-path checkpoint, LightGBM "gpu" log line, test follow-ups: recorded.
- Step 3 after-run rows: aggregate check compares seeds only; `_retry_on_localhost` deletes the failed result; old Step 3 producers lack the fix; smaller merge limits: OPEN.
- Reds P1-P6 measured on `71fc169`: recorded.
- LL-1 to LL-18 crosswalk: on main LL-1, 2, 3, 4, 6, 7, 8; the rest per the row.
- Sampler label missing in `step1_trial_history`: OPEN.

### Section 0b, A rows (built, not on main)

- A1 item 7 Lane 1: agents running. A2 lead's verification of Beta R2: landed in `e446987`.
- A3 LL-12/LL-14 material: prior record on main; integration plan owed.
- A4 Step 2 diagnostic harness; A5 Step 2 feature contract and comparator; A6 Step 6 guard under `--step2-apply on`: not on main (step2-repair branch); A6 to check against `d1dfa3f`.
- A7 ch14-learn notes (plan LL-1..LL-18 and four READY notes) on `origin/ch14-learn`.
- A8 PIECE-MATCHER record index on `origin/pm-record`, held for owner Q1.
- A9 S173 first-fault hooks, only on local branch `s173_pre_split_backup`: decision owed.
- A10 RANGE-MINER per-phase capture: parked by the owner 2026-11-21.
- A11 old documentation reconciliation: do not adopt; its drift checklist is not done.
- A12 loop overview v1.1: owner: land or drop.
- A13 hash-policy wording for CLAUDE.md / AGENTS.md and "superseded" headers: s97d.
- A14 old address maps: s97d. A15 rig diagnoses (applied state unverified; PSU wiring check).
- A16 Console O0 reconciliation: landed in `e446987`. A17 LL-7/LL-8 records: s97d. A18 PWC backup report: landed. A19 three LEDGER rows: s97d.
- A20 api-agent review records (other repository). A21 R-22 plan location: recorded.
- A22 three April warm-start commits, pinned (`refs/preserve/s166-*`): lead reads and ports or records.
- A23 714 MB dangling Step 3 blob `6aa35ac`, not pinned: owner: keep or let go.

### Section 0b, B rows (open items)

B1 Step 2 launcher left-outs (owner Q1). B2 Step 2 accepts 0-row generation (owner). B3 Step 3 label recipe under applied settings (owner). B4 `max_offset` inactive. B5 Step 2 digest in Step 5 fingerprint (owner). B6 piece C sub-decisions. B7 learning-loop owner questions Q1, Q2, Q6, Q7. B8 Chapter 13 canonical loader default (owner). B9 F-PARITY tolerance (owner). B10 walk-forward follow-ups (place with item 7). B11 lane 3 questions Q2, Q5. B12 selfplay `input_profile` default (owner). B13 CatBoost GPU reserves about 95% of the card. B14 NN feature importance empty. B15 selfplay residuals (small fix pass). B16 PRAC-1 masking settings. B17 PRAC-2 `lcg32` small `m` check. B18 PRAC-6 catalog line. B19 Chapter 14 items with no code (CD-14, 15, 16 and others). B20 CD-12 `llm_on` in `watcher_agent.py` (owner by hand). B21 Chapter 14 policy flips (owner yes or no). B22 Chapter 14 open questions. B23 Step 5 full diagnostics on run H then regrade. B24 stale comment `training_health_check.py:99`. B25 cheap screen TODO-SCREEN-2..7 (boundary part built). B26 Brief II open questions. B27 one-card macro view 2^26 or 2^28 (owner). B28 X-WINDOW-ANCHOR-II R1 never sent. B29 register remaining switches. B30 switch-map gaps (G6/LL-18, G12, G13). B31 lead follow-ups L-8, L-9 with no row. B32 multi-trial switched Step 1 search D1-D7 (owner). B33 grader Q4 (owner). B34 `step2_apply` ParameterSpec for the owner's hand. B35 open hash items, one row each. B36 rig rows drafted, unverified against `2b71e40`. B37 U-34 miner worker exits after every trial. B38 screen trial 1: RUN today (section 3); row update in s97d's landing.

### Section 0b, C rows (records and evidence with one copy)

C1 grading link evidence; C2 items 4/4b/4c records; C3 Step 0 repair records; C4 Unit W READY_W1; C5 outcome K logs; C6 item 6 attacks and plan inputs; C7 Step 2-3 batch record; C8 stale-chunk fix patches and attack scripts; C9 hash policy records; C10 loop overview inputs; C11 CD-17 attack and s90 proof; C12 loop_v1 surveys: all NOT ON MAIN, next: copy and check, or owner decision. C13 evidence in untracked worktree folders (no durable home). C14 branches to keep (`selfplay-nn`, `practice-streams`, `step2-repair`, others) until resolved. C15 landing-check rule: NOT BUILT. C16 second audit pass: partly done. C17 rig fault recorder logs, 1.4 GB. C18 state backup recorded nowhere on main. C19 `~/.claude/skills/` one copy. C20 run and fault evidence in home folders. C21 git-ignored run data in the main checkout (owner: what to keep). C22 non-git scratch records. C23 1,377 nested test repositories, hashed, not read. C24 only-copy content 16.93 GB: copied today (section 3).

### Not yet on the list (go in with s97d's landing)

S149 defect; missing `optuna_studies/` and `schemas/field_mappings.json` in fresh worktrees; owner's selfplay direction and the Beta design round; runbook corrections; courtesy note to Beta on fix pass 4; strict mutant credit in other suites; hash `56c5ee7` in the boundary row.

## 7. Standing rules

- Nothing gets omitted. Delete nothing without the owner's yes. The 282 GB image stays.
- Nothing committed, pushed or landed without his yes; he types `land`. Tell him before any GPU run (go is per run). nohup, not tmux. Host-tag every command block.
- Prior record first; every Beta request opens with a Prior record section listing the searches run. At most three Beta rounds per thread. Beta reviews are not binding; a LIVE objection holds a commit.
- Agents: Opus, own folder each, never commit; read their reports yourself; reports land the same day. Do not write in the main tree while a Beta relay runs.
- Yardstick: pool hits against k/1000 on draws the sieve never saw. No "true seed" verdicts. Development data is not a counted result.
- Plain language, short answers, one thing at a time, a recommendation rather than a list of options.
- Do not delete: `~/tfm_worktrees/s95a, s95b, s95d, s95x, s96a, s96b, s97a, s97x, s97d, land-s93, land-s94, land-s95, land-s96`, `/mnt/scratch/s91`, `s92`, `s90p/logs`, `tfm_worktrees/sub`, api-agent worktrees, every `~/screen1_*` folder, `~/tfm_only_copy_20261204`.
