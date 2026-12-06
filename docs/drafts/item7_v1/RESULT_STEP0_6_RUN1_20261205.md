# RESULT - Step 0-6 test run 1 under WATCHER on real data (run06r1 and run06r1b) - 2026-12-05

Facts-only record of run 1, per runbook section 6.8 (`RUNBOOK_STEP0_6_THREE_RUNS_20261203.md:1154-1167`, s108d copy).
Agent s109d (docs task, read-only on the run trees; clone of main at `1637ebe`). All times PST (VM101 log time) unless
marked Z. No draw value is printed here. Anything not read from a file or a command is marked UNVERIFIED.

## Prior record

**Searches run** (clone `/home/michael/tfm_worktrees/s109d/repo` at `1637ebe`; scope `docs/PROJECT_FILE_CATALOG.md
docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md
docs/exchange`, `grep -rlE`):

| Pattern | Hits |
|---|---|
| `run06r1` | none |
| `enable-linger\|Linger=` | none (outside scope: `docs/S159_CHAT_PROMPT.md:34`, `:58-60`, `:103-105`, bare-metal era) |
| `make_cut` | none |
| `2026-02-26` | `CHAPTER_13_AUDIT.md:455` (18,068 entries, last 2026-02-26 midday), `PROJECT_FILE_CATALOG.md:248`, `LEADS.md:779`, `:1059` |
| `best_val_round` | `CHAPTER_14_AUDIT.md`, `CHAPTER_6_AUDIT.md`, `CHAPTER_CORRECTIONS_REPORT_20261111.md`, others |
| `holdout_draws` | `CHAPTER_6_ANTI_OVERFIT_TRAINING.md`, `CHAPTER_10_AUTONOMOUS_AGENT_FRAMEWORK_v2.md` |
| `gpu_cleanup` | several chapters and proposals; none names the post-step cleanup's bare-metal hosts (lead's search, below) |
| `agent_halt`, `--clear-halt` | `CHAPTER_12_AUDIT.md:61`, `:80-82` (B3 two halt files), `CHAPTER_10_*`, `CHAPTER_12_WATCHER_AGENT.md`, exchange files |

**Documents that decide, authorise or record run 1:**
- `logs/e2e_session/OWNER_RULING_runs123_20261205.txt` (14:30: go for run 1; cap one-off given if the volume gate refuses).
- `OWNER_RULING_run1_window_20261205.txt` (18:18: V1 post-B cut `[14453, 18068)`, anchor 1434, window 12, midday).
- `OWNER_RULING_runbook_fix_now_20261205.txt` (18:02), `OWNER_RULING_fixpass_during_run1_20261205.txt` (18:28).
- `OWNER_GO_run06r1_20261205.txt` (19:22:32), `OWNER_GO_run06r1b_20261205.txt` (19:50:33).
- `TODO_ROWS_PENDING_20261205.md` (fix list R1-1..R1-7, with the lead's prior-record search at 21:12).
- `OWNER_RULING_B21_on_20261205.txt` (20:35).
- Runbook `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md` (s108d copy, sha256 `df6a88cf…5bef`).
- TODO row "Step 0-6 test pass under WATCHER on real data" (`docs/TODO_CONSOLIDATED.md:85` at `1637ebe`).

**Labels for what this report records:**

| Item | Label |
|---|---|
| Run 1 results (both attempts) | NEW (first run of this runbook) |
| R1-1 linger | ALREADY RECORDED for bare metal (`docs/S159_CHAT_PROMPT.md:34`; `TODO_MASTER_S159.md:39-40`); NEW for the CTs |
| R1-2, R1-3, R1-4, R1-7 | NEW (lead's search, `TODO_ROWS_PENDING_20261205.md:13-17`) |
| R1-5 (Step 5 grading) | ALREADY RECORDED (`CHAPTER_CORRECTIONS_REPORT_20261111.md:349`, `CHAPTER_14_AUDIT.md:228`, `:436`; TODO B21) |
| R1-6 (Step 5 holdout window, Step 6 refusal) | ALREADY RECORDED (`CHAPTER_6_AUDIT.md:255`; `READY_GRADING_FIX4_20261129.md:183`) |
| Dataset ends 2026-02-26 | ALREADY RECORDED (`CHAPTER_13_AUDIT.md:455`; scraper 6-P2 rows C25, B48 in the TODO file) |

**Not searched:** the Proxmox hosts and CTs (no ssh from this task), ser8 archives, the private state repository,
Telegram message history, project files outside the repository other than the sources named above.

## 1. The two attempts in one paragraph

Run 1 was started twice on the same cut, anchor and settings. **run06r1** (tree `/home/michael/run06r1_20261205`)
passed Steps 0 and 1 and **stopped at Step 2 with exit 4** at 19:39:51: 75 of 100 Step 2 trials, all on the three CTs,
recorded no survivors hash, because the CTs had login linger off and logind removed `/dev/shm/prng/step2` when each ssh
session ended (fix-list row R1-1). Linger was turned on for `michael` on all three CTs at 19:45 (owner yes). The owner
chose at 19:48 to start run 1 fresh. **run06r1b** (tree `/home/michael/run06r1b_20261205`) **passed Steps 0-5** and
**Step 6 refused** at 20:38:51 (exit 1): the Step 5 sidecar says the model's label history ends at draw 3892, past the
3,615-draw history (fix-list row R1-6). No prediction pool was written.

## 2. Run settings (both attempts)

| What | Value | Source |
|---|---|---|
| Cut | rows `[14453, 18068)`, 3,615 rows, 211,079 bytes | `logs/run06/cut.out` (both trees) |
| Cut sha256 | `6a4d1a9cd06ccc2b1bebcc2994465867fa386758ba609b5dc1378693b267b31b` (same in both trees) | `logs/stage4/cut.sha256` (both) |
| Version name, run06r1 | `daily3-20261206T031752491442Z-6a4d1a9cd06c` | `$T/daily3_current.json` `version_id` |
| Version name, run06r1b | `daily3-20261206T034901140351Z-6a4d1a9cd06c` | same |
| Lineage id (both) | `daily3-combined-L001-cut14453-run06r1` (the script writes `-run06r1` for run06r1b too) | `daily3_current.json` `dataset_lineage_id`; runbook P07a line `:804` |
| Cut script | `make_cut_run1_20261205.py`, sha256 `7ba5afb8fa6f81ef3cec79597dea2cd014ffa0c043cb00238c47b3d7c019ea41`, identical in both trees and equal to the runbook's P07a hash | `sha256sum`, `cmp` (this task) |
| Window | anchor 1434, window 12, midday (`W12_O1434`), thresholds 0.30/0.30, skip 0-16, one trial | `logs/stage4/params.json`; P13 `after_checks_P13_P16.txt:13` |
| Seed range | `[2147483648, 2415919104)` (268,435,456 seeds), java_lcg, both modes | `logs/stage4/volume_params.json`; `search_status.log` |
| Provision | run06r1 `PROVISION_OK 2026-12-06T03:18:16Z`; run06r1b `2026-12-06T03:49:15Z` | `logs/stage4/provision.ok` |
| Launch | run06r1 `2026-12-06T03:29:46Z` (19:29:46); run06r1b `2026-12-06T03:51:34Z` (19:51:34) | `logs/run06/launch.start` |
| Step 1 search | run06r1 `s1s-de7e50e1…`; run06r1b `s1s-93108fdf…`, state `gap` before, `search_complete` after (20:45:22) | `search_status.log`, `search_status_after.log` |

## 3. P10, the survivor-volume gate (both REFUSE; cap one-off given for run 1 only)

| Phase | run06r1 hits / sampled, projection | run06r1b hits / sampled, projection |
|---|---|---|
| 1 java_lcg | 2 / 67,108,864, 8.0 (95% 1.0-28.9) | 1 / 67,108,864, 4.0 (95% 0.1-22.3) |
| 2 java_lcg_reverse | 2 / 67,108,864, 8.0 | 1 / 67,108,864, 4.0 |
| 3 java_lcg_hybrid | 591,878 / 67,108,864, 2,367,512.0 | 592,955 / 67,108,864, 2,371,820.0 (95% 2,365,786.8-2,377,864.8) |
| 4 java_lcg_hybrid_reverse | 596,244 / 268,435,456, 596,244.0 | 596,244 / 268,435,456, 596,244.0 |

Verdict both times: `SURVIVOR-VOLUME GATE : REFUSE`, phases 3 and 4 above cap 50,000 (`OWNER_GO_run06r1_20261205.txt:8-16`,
`OWNER_GO_run06r1b_20261205.txt:8-16`). `volume_gate.log` sha256: run06r1 `3f02709c…d88b7b`, run06r1b `a54b6d84…e67f6`
(both re-hashed by this task and equal to the GO files). Cap file `config_manifests/survivor_volume.cap` unchanged
(cap sha256 `066cf229e1e4…`, `volume_gate_record.json`). The one-off is the 14:30 ruling, item 1.

**Residue.** P10 records `residue_sha256 e7948108ed19e2e6c892821240af946f5db8ef9d174f8ab12545ec525ad1cfda`
(run06r1b `volume_gate_record.json`, `.estimate.residue_sha256`). P13's trial context prints residue `e7948108ed19`
and dataset `6a4d1a9cd06c` (`after_checks_P13_P16.txt:25`): **matched** on the 12 hex digits P13 prints.

## 4. run06r1 (first attempt): stopped at Step 2

| Step | Start | End | Result | Source (`logs/gate12_20261205_192947.log`) |
|---|---|---|---|---|
| 0 TRSE | 19:31:26 | 19:31:30 | PASSED | `:16`, `:70` |
| 1 Window optimizer | 19:31:31 | 19:34:56 | PASSED; 12,323 rows published; 2,892 train / 723 holdout draws | `:84`, `:371`, `:405-406`, `:416` |
| 2 Scorer meta-optimizer | 19:34:57 | 19:39:51 | **exit 4**, ESCALATED | `:430`, `:1925-1932` |

- `:1922`: the coordinator collected 100 of 100 results; `:1925`: "Collection: 25 of 100 trials accepted (minimum 100);
  missing 75"; `:1927`: `STEP2 SURVIVORS HASH MISMATCH: 75 trial results scored a survivor file other than this run's
  NPZ (artifact_sha256 42b9ef69…)`, each listed with host on a CT and `survivors_sha256 None`.
- **Cause** (lead's record, `TODO_ROWS_PENDING_20261205.md:5`, row R1-1): `michael` had `Linger=no` on all three CT100s,
  so logind deleted `/dev/shm/prng/step2` when each ssh session ended. That the deletion happened is the lead's reading;
  this task did not ssh to the CTs (UNVERIFIED here).
- **Fix** (same row): 19:45, owner yes; `pct exec 100 -- loginctl enable-linger michael` on the hosts .121/.155/.163; a
  probe file survived logout on all three (lead's record; no probe output file found in the trees; UNVERIFIED here).
- **Halt flag.** The escalation wrote `/tmp/agent_halt`. A copy is kept as `logs/run06/agent_halt_at_stop.txt` (123
  bytes; its text ends mid-word, "overrid"). The lead cleared the flag at the owner's 19:48 choice
  (`OWNER_GO_run06r1b_20261205.txt:6`). The exact clear command is not in the trees (UNVERIFIED).
- `logs/run06/STOPPED_NOTE.txt`: tree kept as evidence. `logs/run06/evidence.sha256` (sha256 `a1c883f51f2d…`, 100
  lines): `sha256sum -c` by this task, **all match**.

## 5. run06r1b (second attempt): Steps 0-5 passed, Step 6 refused

| Step | Start | End | Time | Result | Source (`logs/gate12_20261205_195135.log`) |
|---|---|---|---|---|---|
| 0 TRSE | 19:53:13 | 19:53:17 | 4 s | PASSED | `:16`, `:70` |
| 1 Window optimizer | 19:53:18 | 19:56:40 | 3 min 22 s | PASSED | `:84`, `:416` |
| 2 Scorer meta-optimizer | 19:56:41 | 20:01:38 | 4 min 57 s | PASSED | `:430`, `:1962` |
| 3 Full scoring | 20:01:39 | 20:03:37 | 1 min 58 s | PASSED (`STEP 3 COMPLETE`) | `:1976`, `:2418`, `:2427` |
| 4 ML meta-optimizer | 20:03:38 | 20:03:41 | 3 s | PASSED | `:2441`, `:2552` |
| 5 Anti-overfit training | 20:03:42 | 20:38:43 | 35 min 1 s (3 runs) | PASSED (WATCHER PROCEED each time; health check CRITICAL 3 times, retries 2/2 used) | `:2566`, `:3872`, `:5178`, `:6456` |
| 6 Prediction generator | 20:38:44 | 20:38:51 | 7 s | **exit 1**, `STEP 6 REFUSED`, ESCALATED | `:6469`, `:6505-6508` |

Steps 0-5: WATCHER decision lines carry `success: true`, `action: proceed` (`after_checks_P13_P16.txt:124-129`). The log
prints no numeric exit code for them; exit 0 is UNVERIFIED. The pipeline summary (`:6533-6541`) lists Steps 0-5 with
score 1.0000 and Step 6 failed.

### 5.1 Survivors

| Phase (P13 stripes query: phase, family, stripes, done, survivors) | Survivors | Source |
|---|---|---|
| 1 java_lcg | 3 (4 of 4 stripes done) | `after_checks_P13_P16.txt:20` |
| 2 java_lcg_reverse | 4 | `:21` |
| 3 java_lcg_hybrid | 2,370,047 | `:22` |
| 4 java_lcg_hybrid_reverse | 596,244 | `:23` |
| **Bidirectional rows published** | **12,323** | `:11` (`GENERATION PUBLISHED 12,323 rows`), `:29`, `:409` |

The generation is `gen-20261206T035627587110Z-step1_java_lcg_2147483648`; the run's NPZ symlink resolves into it
(`:28`). Coverage certified `[2,147,483,648, 2,415,919,104)` for both modes, coverage_id `92eea8be7e991f53` (`:12`).
run06r1 also published 12,323 rows (section 4).

### 5.2 P13-P16 (from `logs/run06/after_checks_P13_P16.txt`, sha256 `5ab02b53ed8d…`)

| Check | Result | Lines |
|---|---|---|
| P13 Step 0 | `trse_context.json` written 19:53:17; confirmed windows 19:56:30 | `:2-6` |
| P13 Step 1 | no refusal; trial 0 = `W12_O1434_midday_S0-16_FT0.3_RT0.3`; dataset input hash = cut sha256, source `run_freeze`; no residue refusal; one trial context `(12, 1434, 0, '["midday"]')`; search credited; search state `search_complete`; `trial_range` delivery | `:7-46` |
| P14 fleet after Step 1 | no residue refusal on .122/.156/.164 | `:47-53` |
| P14b worker loop | no workers on rrig6600, 6600b, 6600c | `:131-137` |
| P15 (first try) | **bash syntax error**: the extracted range `1047-1062` included the bold heading line of the runbook; re-run on `1050-1062` | `:54-56`, `:138` |
| P15 Steps 2-3 | both children under `TFM_RIG_PROFILE=proxmox`, frozen set `a247b433…`; endpoints `.120->.122`, `.154->.156`, `.162->.164`; Step 2 input bound to NPZ `42b9ef69…`; **100 of 100 trials accepted**; jobs per host 28/28/28 on the CTs, 29 on localhost; Step 3: 13 jobs, chunks to all three CTs, `VALIDATION PASSED`, 91 features | `:139-151`, `:170-181` |
| P15b rows vs NPZ | scored 12,323, NPZ 12,323, distinct 12,323; scored seed set == NPZ seed set: True; 0 and 0 differences; 91 features | `:58-60` |
| P15c CT chunks | 13 chunks of this run on each CT | `:62-64` |
| P16 Step 4 | wrote `reinforcement_engine_config.json` (B11) | `:66` |
| P16 Step 5 | three binding runs `s5-20261206T040343Z-1807ef7d`, `…041624Z-a5082311`, `…042800Z-31cd6cfe`; each published all four model identities; compare winners catboost, xgboost, neural_net; health check `catboost severity=critical action=RETRY` each time ("Early stop ratio 0.00 (peaked at round 0/200)"); "Max training retries (2) exhausted -- proceeding to Step 6" | `:67-105`, `:152-156` |
| P16 Step 5 identity | model_type `neural_net`, checkpoint sha256 `73f6842ca97b…`; training_input recorded | `:106-108` |
| P16 Step 6 | `--survivor-source scored`, `--survivors-scored survivors_with_scores.json`; `STEP 6 REFUSED: the model's label history ends at draw 3892 (holdout_window), but the history before the target has 3615 draws`; no `predictions/next_draw_prediction.json` | `:109-116` |
| P16 tree changes | ` M` `diagnostics_outputs/model_skip_registry.json`, `models/reinforcement/best_model.txt`, `optimal_scorer_config.json`; new `diagnostics_outputs/s5-*` (3), `reinforcement_engine_config.json` | `:117-123` |
| LLM under `--no-llm` | started twice after the Step 5 health check (startup timeout, then `diagnostics_analysis.gbnf` call) | `:164-167` |
| GPU cleanup | `[CLEANUP] 192.168.3.120/.154/.162: rc=255` after Steps 1, 2, 3 | log `:340-342`, `:1799-1801`, `:2179-2181` |

**Step 6 cause** (lead's record, row R1-6): Step 5 writes the sidecar `holdout_window` from `--holdout-draws` (default
1000), not from the holdout it used (723: train 2,892 + holdout 723 = 3,615). 2,892 + 1,000 = 3,892, the number in the
refusal. The leak guard is correct to refuse. Blocks run 2 (same cut) until fixed.

**Pool.** None written; U-43 (whether Step 6 records the run-local version name as `version_id`) is **not settled**:
Step 6 did not seal a pool.

**Halt flag.** `/tmp/agent_halt` present, 123 bytes, written 20:38 (`ls -la`, this task, 2026-12-05 evening). Before
run 2 it must be absent (runbook section 11); the owner decides.

**Evidence.** `logs/run06/evidence.sha256` (sha256 `34acab77…7741`, 109 lines). `sha256sum -c` by this task: **one
mismatch**, `logs/run06/TODO_ROWS_PENDING_20261205.md` (the lead's copy, rewritten 21:10 after the 20:46 hash). All
other lines match. `logs/run06/gate12_20261205_195135.log` is byte-identical to `logs/gate12_20261205_195135.log`.

## 6. Fix list from run 1 (owner 19:45 "add these required fixes"; 20:34)

R1-1 CT linger (FIXED 19:45; docs and P02 check owed, done in this task's runbook copy); R1-2 Step 1 preflight hardcodes
`synthetic_lottery.json`; R1-3 post-step GPU cleanup uses bare-metal hosts; R1-4 Telegram text; R1-5 Step 5 health
grading (B21 owner-ON 20:35); R1-6 Step 5 sidecar holdout window (blocks run 2); R1-7 LLM started under `--no-llm`.
Full text: `logs/e2e_session/TODO_ROWS_PENDING_20261205.md:5-11`; rows added to `docs/TODO_CONSOLIDATED.md` by this task.

## 7. UNVERIFIED and open points

1. Exit code 0 for Steps 0-5 of run06r1b: the log prints `success: true` and PASSED, no numeric code.
2. The CT `/dev/shm/prng/step2` deletion at ssh logout, and the 19:45 linger fix with its probe: lead's record only; no
   ssh from this task, no probe output in the trees.
3. The command used to clear the halt flag at 19:48 (copy kept; command not recorded in the trees).
4. P15 log lines `Local tree: launch (job base: /home/michael/distributed_prng_analysis)` (`after_checks:171`, `:176`):
   what "job base" names for Steps 2-3 under a run tree was not checked by this task. P15b shows the scored seeds
   equal the run's NPZ.
5. The lineage id ends `-run06r1` in run06r1b's pointer too (hard-coded in the P07a script); whether that matters for
   run 2's tree is not checked.
6. Telegram messages: not read (no message log in the trees); R1-4's quotes are the lead's.
7. U-43 not settled (no pool).
8. Halt flag state after 20:38: present at this task's check; who clears it and when is the owner's call.
