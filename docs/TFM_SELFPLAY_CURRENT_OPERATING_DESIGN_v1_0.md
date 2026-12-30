# TFM Selfplay: current operating design, v1.2

**Status:** landed (v1.0 `f3e4dd7`, v1.1 `c15d1b0`, 2026-12-09); v1.2 applies Beta's courtesy review of v1.1 (`docs/exchange/from_beta/X-SELFPLAY-OPDESIGN_R1_BETA_REVIEW.md`). Written by Team Alpha on Beta's consolidation request of 2026-12-09.
**Authority:** documentation and reconciliation only. It changes no ruling, no build order and no code. Where it states the owner's intent it quotes his words and names the file. Where a record and his words disagree, his words govern (CLAUDE.md, "The yardstick" and "The learning loop").
**Base:** public main `d0ed7e5`; owner records in `logs/e2e_session/` on VM101 (git-ignored; quoted here with file and time); the 2026-12-05 plan `~/tfm_worktrees/s103i/PLAN_SELFPLAY_OPEN_ITEMS_20261205.md` (sha256 `5dd5c818da3768a6…`, matches the prefix Beta recorded).

This file is the first place any agent reads about selfplay. The records it cites stay the evidence.

---

## Prior record

**Searches run** (main `d0ed7e5` unless named):
- `docs/TODO_CONSOLIDATED.md` rows A3, B11, B12, B26, B37, B38, B39, B41, B44, B104 and items 6-8 of section 0, each status cell read in full; `docs/drafts/todo_recount_20261207/STATUS_A.md` for how B38 is counted.
- `docs/exchange/to_beta/X-SELFPLAY-ENGINE_R1_ALPHA_REVIEW_REQUEST_rangeminer_as_selfplay.md` (positions P1-P5); `docs/exchange/from_beta/X-SELFPLAY-ENGINE_R1_BETA_REVIEW.md` (Q1-Q5 and findings 1-2); `X-SELFPLAY-ENGINE_R1_CHAT_BETA_20261204.md`; `ls docs/exchange/*/ | grep -i selfplay` (DESIGN R1-R2, NN R1-R3 also exist).
- `docs/drafts/item6_v1/RECONCILIATION_SELFPLAY_20261203.md`, `PRIOR_RECORD_LL12_LL14_20261204.md`, `RUNBOOK_SCREEN_TRIAL_1_20261204.md` (grep for backend, sampler, objective), `screen_trial1_evidence/arm1_final.txt` and `arm2_final.txt` (read in full).
- `docs/drafts/e2e_v1/READY_SELFPLAY_RUNH_20261123.md` (sections 1-2); `docs/drafts/selfplay_nn_v2/DESIGN_SELFPLAY_NN_20261127.md:5-12, :365`.
- `CLAUDE.md:43-73` (learning loop), `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:22, :294`, `configs/selfplay_config.json`, `configs/discovery_boundary.json`, `configs/walk_forward_gate.json` (named only).
- Presence on main of each component file in section 15 (`test -e`).
- Owner files: `OWNER_RULING_s90_landing_20261204.txt`, `OWNER_RECORD_selfplay_evening_20261203.txt`, `OWNER_RULING_b44_selfplay_questions_20261207.txt`, `OWNER_RULING_owner_questions_batch1_20261207.txt`, `…batch2_20261207.txt`, `OWNER_RULING_lead_recommends_20261207.txt`, `OWNER_RULING_open_questions_20261209.txt`, `OWNER_RULING_selfplay_separate_20261209.txt`, `OWNER_RULING_selfplay_contract_not_binding_20261123.txt`, `OWNER_GO_vote_and_selfplay_20261123.txt`, `OWNER_GO_cheap_screen_20261123.txt`, `OWNER_DIRECTION_selfplay_nn_20261123.txt`.

**Labels.** Every design item here is ALREADY RECORDED; the source is named beside it. The 2026-12-09 owner clarification (section 2.1) is NEW to the repository. The idle-time schedule CHANGES A RULING: item 2 of the 2026-11-24 amendment says "continuously" (contract :22); the owner has spoken on this (2026-12-04 17:14, 17:16; 2026-12-09), and the wording edit of the governing files is decided (section 17, D2; contract v1.3). No item here is new design.

**Not searched:** the private repository, SER8 archives, the rig hosts, live ledgers and Optuna databases, agent worktrees other than s103i, claude.ai project documents other than this request.

---

## 1. Purpose and governing philosophy

Selfplay is TFM's independent research and discovery system. TFM runs the operational pipeline (Steps 0-6) with its current settings; selfplay uses otherwise idle compute to find windows of opportunity, better search settings, better scoring and feature settings, better ML settings and better ways to learn. It reports what it finds. It does not change production settings or the main code (CLAUDE.md:58-60).

"Selfplay is how TFM learns how to learn" (CLAUDE.md "Our vision"). The owner's own description: "self play is supposed to be almost like alpha go- and the monte carlo runs- its supposed to be free range to find things"; "Monte Carlo=a large number of random plays" (2026-12-03, `OWNER_RECORD_selfplay_evening_20261203.txt`).

What it is not: not a second prediction system, not seed or state recovery, not a claim of universal or 100% prediction. TFM's yardstick governs selfplay too: a finding counts only through pool hits above `k/1000` on draws not used to score it.

Failure is information: "if every family fails self play should restart- thats the whole point of self play to FIND - its not always going to find -which is why its searching" (2026-12-07 17:30, `OWNER_RULING_b44_selfplay_questions_20261207.txt`).

## 2. Current owner-approved operating contract

### 2.1 When selfplay runs

| Date | Owner's words | Source |
|---|---|---|
| 2026-11-24 | amendment item 2: "Selfplay is meant to run continuously, not only when triggered" | contract :22, :294; CLAUDE.md:58 |
| 2026-12-04 17:14 | "when tfm runs it processes step 0-6 then makes its predictions pool- then topadn aits for new draws(if watcher doent call for a regime chenge etc-) thats the time for self play to run-when TFM has done its work and is idle waiting for new draws or directin from watcher" | `OWNER_RULING_s90_landing_20261204.txt` |
| 2026-12-04 17:16 | "the operting contract is tenative- we are in development" | same file |
| 2026-12-07 19:33 | item 14 (B104), lead's line agreed: "selfplay runs continuously and only reports; no release bound (everything goes through the gate)" | `OWNER_RULING_owner_questions_batch1_20261207.txt` |
| 2026-12-09 | "it runs when tfm is idle or waiting for new draws- since TFM would be idel it could use any or all the resources." | `OWNER_RULING_selfplay_idle_any_resources_20261209.txt` (owner confirmed the quote) |
| 2026-12-09 | "draws arrive at set times 1:00 and 600. Just plan around this(verify times). Agreed with the rest." | `OWNER_RULING_selfplay_drawtimes_20261209.txt` (Daily 3, every day: entry closes at 1:00 p.m. and 6:30 p.m. California time and the draws follow; the official page gives entry-close times, not draw clock times. Corrected in v1.2 on Beta's review; TFM's receipt of the result is a later, separate event) |

**Reading that governs now (latest words):** selfplay computes when TFM has finished its operational work and is idle, waiting for new draws or for WATCHER. In those periods it may use any or all resources. "Continuous" means research that carries on across idle periods, not computation running alongside TFM. No GPU or rig is permanently assigned to selfplay.

The 2026-12-07 "no release bound" line is about promotion (everything goes through the gate), not about resources; the resource side is settled by the draw-time schedule (section 2.2, D1).

### 2.2 Resource hand-back

Decided (D1, owner 2026-12-09, `OWNER_RULING_selfplay_drawtimes_20261209.txt`): plan around the fixed draw times. The scheduled hand-back deadlines are the entry-close times, 1:00 p.m. and 6:30 p.m. California time: by each deadline the shared resources are released and usable by TFM, so TFM normally never waits. Admission of new selfplay work closes at a cutoff set ahead of each deadline by the measured release bound (below). From the deadline until TFM's cycle is done (Steps 0-6, pools, grading, WATCHER) the resources are TFM's. Off-schedule foreground work (a WATCHER regime action, an operator run) takes the resources at the next hand-back boundary: the end of the current trial during Step 1, the end of the current step during Steps 2-5. Both bounds, cutoff to verified release and off-schedule demand to verified release, are measured (section 16 item 8), not guessed; the off-schedule bound goes to the owner before unattended shared-resource use (the 2026-12-09 record sets the priority but no off-schedule wait limit). Until the claim, the measurements and resume exist, shared-resource selfplay is started by hand.

### 2.3 Separation

"obviooulsy they must be seperate" (owner 2026-12-09 09:08), confirming P1 of the 2026-12-04 design: selfplay is "a separate caller script with its own run trees, Optuna database, ledger and records" (`X-SELFPLAY-ENGINE_R1_ALPHA_REVIEW_REQUEST…md:63`; Beta Q1 NO OBJECTION). Section 6 lists what this covers.

### 2.4 Authority

Selfplay reports. The item 7 walk-forward gate on back draws judges what it finds against the incumbent settings; WATCHER applies what passes (CLAUDE.md:61-64). Promotion is only by passing that gate (owner 2026-12-09 08:46 item 20, `OWNER_RULING_open_questions_20261209.txt`; "a strict win = passing the walk-forward gate on back draws", 2026-12-07 19:33 item 4). Selfplay and Chapter 14 may both propose windows; WATCHER applies them only after the gate (2026-12-07 19:44, B26 Q7).

## 3. Separation between TFM and selfplay

```mermaid
flowchart LR
  subgraph Shared read-only
    E[RANGE-MINER engine<br/>miner/*.py]
    S1[Step 1 interface<br/>window_optimizer.py --use-range-miner]
    C[TFM code, trainers, grader]
  end
  subgraph TFM operational state
    T1[TFM run trees]
    T2[TFM Optuna studies]
    T3[TFM miner ledger]
    T4[TFM survivors, models, pools]
  end
  subgraph Selfplay experimental state
    P1[Selfplay run trees]
    P2[Selfplay Optuna studies]
    P3[Selfplay miner ledger]
    P4[Selfplay survivors, models, pools, play records]
  end
  S1 --> E
  T1 --- S1
  P1 --- S1
```

Shared: read-only code and explicitly authorised, identity-bound research inputs (the discovery prefix, practice streams). Never shared: any mutable state (section 6).

## 4. Shared computational architecture

**One engine, no clone** (P1; Beta Q1 NO OBJECTION; chat Beta agrees). Selfplay calls ordinary Step 1 with `--use-range-miner`, as every caller does. Step 1 supplies residue preparation, the anchor and holdout guards, the screen objective and survivor assembly; RANGE-MINER supplies distributed sieving, work partitioning, worker coordination, fault handling and its ledger. Selfplay never edits RANGE-MINER. Beta Q1 adds: check each new knob at its consumer before adding it to a study, and keep the runner on the ordinary settings interface under the Run-4 operator-origin rule (`docs/BACKLOG.md:567-592`).

Why one engine (owner 2026-12-04 16:36, 16:55, 17:07): "we have already solved the speed fix- remember range miner?"; "that definitly is the way to go as the sytem is already designed"; the screen as built is "basicaly a baby version of range- miner".

**The speed fix inside the engine (P2, row B37 / U-34).** Today every trial end sends `MinerShutdownMessage` and the worker exits (`miner/range_miner_coordinator.py:10706-10710`, `range_miner_worker.py:2884-2891`), so each trial restarts the fleet. Decided: option (b), persistent workers owned by the backend (owner 2026-12-07 19:33 item 12), after the Part B section 7 PWC investigation (Beta Q2). The 12-05 plan section B holds the design draft: a `trial_complete` frame separate from `shutdown`, an `allocation_id` bound at registration, token reaping, gates A6-TC1/2 and A9-A14; the owner accepted on 2026-12-09 that gate A6 gains a third, non-terminal outcome (D3).

## 5. Hardware use and scheduling

### 5.1 Roles (P3; Beta Q4 NO OBJECTION)
- RX 6600 rigs: distributed sieving (RANGE-MINER workers).
- RTX 3080 Ti: GPU learning (NN and GPU tree fits). One 3080 Ti is allocated to VM101 today; the second is in VM100 while that VM runs (CLAUDE.md section 3). Beta Q4: budget one card today, one GPU job at a time; treat the second as future capacity. Do not assume a card is free because it is in Zeus.
- CPU: tree models with no GPU gain; the selfplay NN runs on CPU, multicore, now ("at this time can run on cpu(multicore/thread) with the intent to code for GPU", 2026-12-07 17:30).
- rig-6600c is in the owner's own use (2026-12-08 17:10, "do not touch").

### 5.2 Schedule
Selfplay is admitted when TFM is idle (section 2.1) and may use any or all of the above. Beta's definition of idle (Q3): the foreground cycle is reconciled, its grading, pool publication and cleanup are done, and there is no unconsumed draw, queued or active WATCHER or operator run, regime action, actionable approval or pending recovery.

Daily pattern (D1): two draws a day, after entry closes at 1:00 p.m. and 6:30 p.m. California time; those are the hand-back deadlines. Idle windows are roughly from the end of the midday cycle to the evening cutoff, and from the end of the evening cycle to the next midday cutoff (overnight is the long window). No new trial or step is admitted after the cutoff; the cutoff sits ahead of the deadline by the measured release bound, so work admitted just before it is released by the deadline.

### 5.3 Hand-back: facts on record (D1 decided; these set the bounds and the build)
- Beta Q3, OBJECTION LIVE: a draw arriving just after a selfplay trial starts would leave TFM's cycle waiting for that trial and its cleanup. Beta asks for one real exclusive claim on the shared resources (port, devices, RAM disk), a measured maximum time from pending foreground work to release, and resume records.
- 12-05 plan section C, measured from screen trial 1's logs (no GPU run): wall time per launch 23 / 33 / 178 s (min / median / max, Bayesian arm); longest stripe in a launch up to 22.6 s; teardown 0.001 s; coordinator summary line to process end up to 10.6 s.
- 12-05 plan section C, missing today: no external cancel (no `import signal` in the coordinator or Step 1 files); abort cleanup up to 600 s; no claim on port 5700, the GPU or `/dev/shm` (only `EADDRINUSE`); WATCHER's claim is per workspace and not passed to children (`agents/watcher_loop.py:412-445`); no idle or pending record published; Optuna RUNNING trials never failed after a crash; selfplay has no resume.
- 12-05 plan section C, the question it put to the owner: "When a new draw arrives while selfplay is using a GPU, the rigs or the RAM disk that TFM also needs, may TFM wait at all? If yes, up to how many seconds?" A draft answer to Beta exists, unsent: `docs/exchange/to_beta/X-SELFPLAY-ENGINE_R2_ALPHA_ANSWER_Q3_draft.md` (in the s103i worktree only).

D1 is decided (section 2.2). These facts set the cutoff length and remain the build list for the claim, cancel and resume.

## 6. Database and artifact isolation

Required by the owner (section 2.3). Each item below has a TFM copy and a separate selfplay copy; none is combined or mixed.

| Mutable state | TFM (operational) | Selfplay (experimental) | Status |
|---|---|---|---|
| Optuna studies (SQLite) | run tree / `optuna_studies/` | its own study files per play series | Screen trial 1 used its own study databases under `~/screen1_*_20261204/` (12-05 plan, searches; `~/screen1_bayes_20261204/` named there). Selfplay runner paths: OUTSTANDING |
| Search history (`step1_trial_history`) | TFM run | selfplay run | OUTSTANDING for the runner |
| RANGE-MINER ledger (SQLite, sole writer per coordinator) | e.g. `~/miner_staging/miner_ledger.db` | its own ledger path | OUTSTANDING; the fact file says the one-active check is not protection against a second coordinator on the same ledger (`TFM_PROJECT_FACTS_SKILL.md:1663-1664`), so the paths must differ |
| Staging folder (`--staging-dir`) and RAM disk | TFM | selfplay | `--staging-dir` exists (`window_optimizer.py:2015`); the shared `/dev/shm` race is recorded (B-2); claim OUTSTANDING (section 5.3) |
| Miner port | default 5700 | its own or claimed | OUTSTANDING (the claim, section 5.3) |
| Configuration state | `optimal_window_config.json` and step configs in the TFM tree | selfplay's own configs and proposals | OUTSTANDING for the runner |
| Survivors and scoring artifacts | TFM run tree | selfplay run tree | screen trial 1: own run folders |
| Models and checkpoints | `models/reinforcement/` | selfplay's own model folder; never the live model | OUTSTANDING; the Chapter 14 proposal warns that a new output folder alone does not stop fixed relative paths, RAM disks, GPU caches or journals from being shared |
| Experimental ledger and learning history | Chapter 13 records | play records, CD-17 trend record, LL-13 lineage | partly landed (section 15) |
| Prediction pools | `predictions/` | sealed experimental pools in the selfplay tree | OUTSTANDING (Beta finding 2: a full play needs Step 6 and a sealed pool) |

Beta Q1 adds: pass the admitted discovery input and derived artifacts through every stage, and enforce the reservation for downstream readers, imported context, caches and checkpoints, not only at screened Step 1.

## 7. Experimental workflow

```mermaid
flowchart TD
    A[TFM Steps 0-6, pool sealed, grading done] --> B{TFM idle?}
    B -->|No| A
    B -->|Yes| C[Selfplay admitted]
    C --> D[Choose settings: random first, then a study fed by the hit score]
    D --> E[Step 1 with --use-range-miner on the discovery prefix]
    E --> F[Cheap screen: development pool hits]
    F --> G{Promising?}
    G -->|No| K
    G -->|Yes| H[Steps 2-5: scoring, features, four model families]
    H --> I[Step 6: seal an experimental pool]
    I --> J[Grade by pool hits on validation blocks inside the prefix]
    J --> K[Record the play: settings, effective values, survivors, models, hits, failures]
    K --> L[Update the study and the experimental history]
    L --> M[Report eligible findings]
    M --> N{Cutoff reached or TFM demand? Checked before each trial and at each step boundary}
    N -->|No| D
    N -->|Yes| O[Hand-back at the trial or step boundary, released by the deadline, D1]
    O --> A
    M -.-> P[Item 7 walk-forward gate on back draws]
    P --> Q[WATCHER applies what passes]
```

This is the intended design (P5 and Beta finding 2), not a claim that each link exists.

**One principal route, not a mandatory sequence.** The diagram is the full play. Not every experiment runs every stage. The record already has narrower routes, each on its own validated, isolated inputs:
- **Search only:** Step 1 with the cheap screen, scored by development pool hits. Screen trial 1 was this route (section 9.1).
- **Training only:** an inner episode on an existing Step 3 output, testing model families and settings without a new sieve. The run H episode was this route (section 9.2; `selfplay_orchestrator.py`, `inner_episode_trainer.py`, `policy_conditioned_episode.py` on main).
- **Report-only validation of a candidate:** the LL-12 hit and rank validator, rebuilt as a report-only tool (12-05 plan section D).
- **Full play:** the whole diagram, ending in a sealed pool (Beta finding 2).
Selfplay and Chapter 14 may both propose (B26 Q7, 2026-12-07 19:44), so a play may target one TFM function (a window, a threshold, a model family, a training setting) while the rest stays fixed at the incumbent. A route is admissible only where its inputs are permitted (section 11) and its state is selfplay's own (section 6). This document grants no new route; it names those on record.

What a play is (P5): one settings choice, sieved through Step 1 on the discovery prefix and scored by the cheap screen; promising ones go on through Steps 2-5 and are graded by pool hits on validation blocks inside `[0, 4402)`. Plays are chosen at random first, then steered by a study fed the hit score. Beta finding 2: a claim about a trained candidate needs Step 6 and a sealed pool before grading, carried in the play and its resume record.

## 8. Persistent experimental learning

Selfplay is meant to learn how to run better experiments, not only to keep records of them. Two things are needed and they are kept apart here: the memory (8.1) and the mechanisms that use it to choose the next experiment (8.2). No new learning architecture is proposed.

### 8.1 Experimental memory

Each play keeps: what was tried, why it was chosen, the settings actually executed, the resources used, what survived, how the models learned, what it produced, whether it beat its baseline, why it failed, and what it proposed next (Beta request 4.4).

| Mechanism | Status |
|---|---|
| Continuing Step 1 Optuna studies (resume, `load_if_exists`) | landed |
| CD-17 trend record (`modules/learning_telemetry.py`, `tests/test_selfplay_trend_record.py`) | landed `406c889` |
| LL-13 lineage fields (`tests/test_c13_lineage_ll13.py`) | landed `406c889`; default `promote_lineage=keep` decided 2026-12-09 (item 21), not built |
| Play record with one score and one sampler update, and resume after hand-back | OUTSTANDING (12-05 plan section C) |
| Cross-session experimental memory joined to the above | OUTSTANDING |

### 8.2 Choosing the next experiment from the evidence

| Mechanism | What it uses | Status |
|---|---|---|
| Step 1 Bayesian study (TPE) fed by the screen score | past trials' development pool hits | landed; ran in screen trial 1 |
| Random-control sampler | nothing (the control arm) | landed `07e018b` |
| LL-14 proposer: proposes the next transform from lineage and scores | play lineage and scores; `attribution_prior` deferred | built on branch; port as optional, default `inherit` (12-05 plan section D); main's `policy_conditioned_episode.py:373-398` still inherits only (TODO-E2E-LOOP-6) |
| LL-8 attribution cycle: `extraction_priorities.json` | signed attribution of trained models | landed `a85adb1`, observe-only; not yet read by the proposer (TODO-E2E-LOOP-5, `READY_LOOP_SELFPLAY_20261123.md`) |
| Chapter 14 why-reports and trend record | training diagnostics, degrading trends | landed (Unit W `689bc2b`; CD-17); selfplay and Chapter 14 may both propose (B26 Q7); the route from a why-report to a proposal is not built |
| Lineage keep-on-promotion | the promoted policy's transforms | decided 2026-12-09 item 21, not built |

Outstanding connections: one play score feeding one sampler update and the play record (12-05 plan section C); the LL-14 port; LL-8 priorities into the proposer; Chapter 14 findings into proposals. All are on record; none is new design.

## 9. Completed experimental evidence

Selfplay has run twice in part, once for each half of the system: the inner training (2026-11-23) and the outer search (2026-12-04). Together they show that both halves execute. Neither was a full play through Steps 1-6, neither ran under autonomous scheduling, and neither gives hit-rate evidence on unseen draws. The autonomous integration (runner, memory, idle admission, hand-back, gate intake) is outstanding (sections 15-16).

### 9.1 Screen trial 1, 2026-12-04 (row B38)

Step 1 cheap-screen discovery through the RANGE-MINER backend (`--use-range-miner --execution-set-nodes localhost --worker-pool-size 1`, one worker on VM101's 3080 Ti; `RUNBOOK_SCREEN_TRIAL_1_20261204.md:327-337`), seed range `[0, 2^26)`, discovery prefix `[0, 4402)` with `[3808, 4402)` held back, objective `screen_hits`. Owner GPU go 16:12 (Bayesian) and 17:07 (random).

| Measurement | Bayesian | Random control |
|---|---:|---:|
| Trials completed | 30 of 30 | 30 of 30 |
| Trials with survivors | 12 | 4 |
| Development pool hits | 138 | 27 |
| Expected hits | 126.05 | 24.40 |
| Time per launch (min / median / max) | 23 / 33 / 178 s | not separately recorded here |

Evidence: `docs/drafts/item6_v1/screen_trial1_evidence/arm1_final.txt`, `arm2_final.txt`; runbook `RUNBOOK_SCREEN_TRIAL_1_20261204.md`; config `screen_cfg_trial1.json.txt`. Bayesian launch 6 stopped in the finalizer (B39, since fixed, `75b4e8c`); launches 7-30 and the random arm ran with `PRNG_FLUSH_EVERY=1`. The arm 1 evidence file lists one traceback (`logs/screen/launch_001/optimizer.out`).

What it established: the existing Step 1 and RANGE-MINER machinery runs selfplay's sieve search, Bayesian and random arms both run, and selfplay needs no second brute-force engine. The remaining work is the runner, the experimental memory and the connections around the engine (chat Beta, 2026-12-04).

What it did not establish: any predictive advantage; that Bayesian sampling is better (with most windows empty at `2^26`, the score mostly measured whether any survivors existed; the hit totals sit near their expectations); a working autonomous selfplay loop; Steps 2-6 inside a play; hand-back and restart. Follow-up on record (row B38): "the same trial at a larger seed range, on draws outside the prefix". Read against section 11, it has two parts with different owners:
- **The larger seed range** is a selfplay experiment and stays inside the discovery prefix `[0, 4402)`.
- **Draws outside the prefix** are not selfplay's to read. Any measurement there is independent evaluation through the item 7 gate on its own slices. It does not widen selfplay's discovery access, and its results do not enter selfplay's experimental memory or steer its studies.
The B38 row wording is to be clarified to this at the next documents landing.

### 9.2 First selfplay episode on run H, 2026-11-23

Owner go 13:26 (`OWNER_GO_vote_and_selfplay_20261123.txt`). One inner episode on run H's Step 3 output (12,156 rows), arms T (trees) and TN (trees and NN), VM101 only; record `docs/drafts/e2e_v1/READY_SELFPLAY_RUNH_20261123.md` (branch work, now on main as a document). Its own null results: no hit-rate evidence of any kind (proxy R² and fitness only); every model had negative R²; TN's trees were bit-identical to T's and TN had no NN result; a rerun would give the same episode (map blocker 5 / Chapter 13 B14).

### 9.3 Later runs: none found in the sources inspected
Inspected: `docs/TODO_CONSOLIDATED.md` (every row naming selfplay or the screen), the drafts under `docs/drafts/item6_v1/`, `e2e_v1/`, `selfplay_nn_v2/` and `loop_v1/`, the exchange threads named in the prior record, the owner files listed there, and the 12-05 plan. Not inspected: live run folders and Optuna databases on VM101, agent worktrees other than s103i, SER8 archives, the private repository. In those sources no selfplay run after 2026-12-04 is recorded. The first real episode with the NN waits on the owner's go (`DESIGN_SELFPLAY_NN_20261127.md:365`). The master list counts B38 open because the same row also holds the follow-up (section 16, step 1).

## 10. Model families

Decided: selfplay trains all four families by default, as Step 5 does (owner 2026-12-04 19:33: "No need to add it as an open question. The answer is yes"). B44, owner 2026-12-07 17:30: if the NN fails and the trees succeed, the trees win; record the NN failure with a why-report and flag repeated NN failures; NN on CPU now, coded to move to GPU; if every family fails, record all four causes and restart the search, not a stop. First episode uses `input_profile step5` (B12, 2026-12-07 19:42).

## 11. Data boundaries

- Discovery reads `[0, 4402)` only (2000-01-01 to 2007-06-12), `configs/discovery_boundary.json` (schema v2, prefix file sha256 `a682d322…`; owner 2026-12-04 04:02 "#4 i agree").
- Item 7 gate slices: A `[4402, 9428)`, B `[9428, 14453)` sealed (same file, `context`). Selfplay never reads them.
- Practice streams: synthetic, kept apart from the real draws; truth files outside the learner's workspace; links and real-draw paths refused (`scripts/practice/practice_streams.py`, landed `406c889`). Release delay for practice streams 0, set in the stream's config (2026-12-09 item 11).
- Gaps on record: the branch LL-12 validator has no boundary refusal and `seal_from` defaults to None (12-05 plan section D); the runner must enforce the reservation for every downstream reader (Beta Q1).

## 12. Item 7 and WATCHER

Selfplay reports; it never changes production settings. The item 7 walk-forward gate on back draws judges each eligible finding against the incumbent and the baseline; promotion only by passing it (2026-12-09 item 20). WATCHER applies what passes.

| Part | Status |
|---|---|
| Gate v1, lane 1 on CPU: `agents/walk_forward_gate.py`, `_apply.py`, `_io.py`, `_stats.py`, `configs/walk_forward_gate.json`, `scripts/walk_forward_gate.py` | landed `c265d3c`, `d97d26a`; loaded by the loop at `agents/watcher_loop.py:1163-1172` |
| Gate application switch | landed, `"apply": "off"` (`configs/walk_forward_gate.json:6`) |
| WATCHER applied-values record (N1): `agents/watcher_applied_record.py` | landed with item 6, `62b3ad7` |
| Gate finish line: first real test (Step 2 off versus on, slice A, apply on), fleet lane, live route | outstanding (item 7 row) |
| Selfplay-specific intake: a selfplay finding packaged as a gate candidate, with its play record and provenance | outstanding (B11 Q5/Q6 decided 2026-12-09; builds with item 6 and the runner) |

These are the existing item 7 and item 6 rows; no new list entry is implied. Decided 2026-12-09 (items 21-22): `promote_lineage=keep` becomes the default; the walk-forward driver calls selfplay after each origin; the candidate comes from selfplay at origin i-1. Superseded and not to be revived: manual per-change approval as the promotion route (`OWNER_RULING_no_manual_approval_20261130.txt`, cited in the 12-05 plan section D).

## 13. Observation Console

The Console on SER8 stays read-only and separate: it never schedules selfplay, changes its settings or promotes anything. Quadrant 3 shows selfplay's experiments (ids, settings, progress, outcomes, failures, lineage); quadrant 2 model diagnostics; quadrant 4 evaluation evidence. It reuses existing telemetry (Proxmox node statistics, TFM's own records). This adds nothing to the current O2 scope (rows B110-B115, B126).

## 14. Committed configuration today

`configs/selfplay_config.json` on main:

```json
{"max_episodes": 3, "min_fitness_threshold": -1.0,
 "model_types": ["lightgbm", "xgboost", "catboost"], "n_estimators": 100,
 "k_folds": 3, "n_jobs": 22, "use_coordinator": false,
 "policy_conditioned": true, "emit_candidates": true}
```

This is an older executable default, not the approved design. Differences: three tree families, not four (B44); three episodes, not ongoing plays across idle periods; no RANGE-MINER caller (`use_coordinator: false`); no separate persistent experimental state. The NN option is landed and selectable (`5c0e8d2`).

## 15. Implementation inventory

| Component | Class | Evidence |
|---|---|---|
| RANGE-MINER engine | landed and verified | Gate 12 attempt 9, `e9ca800` |
| Step 1 Bayesian search | landed | `window_optimizer.py` |
| Random-control sampler | landed | `07e018b`; `tests/test_step1_random_screen.py` |
| Cheap screen | landed; screen trial 1 run | `bd5eb56`, fix `4075a8b`; row B38 |
| Discovery boundary | landed | `56c5ee7`; `configs/discovery_boundary.json`, `utils/discovery_boundary.py` |
| B39 (S149 alias write) fix | landed | `75b4e8c` |
| Selfplay NN option | landed | `5c0e8d2` (item 3) |
| Practice-stream library | landed; runner hook outstanding | `406c889` |
| CD-17 trend record | landed | `406c889` |
| LL-13 lineage fields | landed; `keep` default decided, not built | `406c889`; 2026-12-09 item 21 |
| Item 7 gate lane 1 (CPU) | landed | `c265d3c` |
| Four families by default | built, unlanded | s103m, `TW/s103m/docs/drafts/item6_v1/READY_SELFPLAY_FOUR_FAMILIES_20261205.md` (sha256 `a81ba85b…`); to update to the 12-07 answers, attack, Beta, land |
| LL-12 hit and rank validation | built on branch, rework planned | `origin/selfplay-nn` `1338194`; 12-05 plan section D; rows A3, B11 |
| LL-14 proposer | built on branch, rework planned | same |
| Q3 answer to Beta | drafted, unsent | s103i worktree, `X-SELFPLAY-ENGINE_R2_ALPHA_ANSWER_Q3_draft.md` |
| U-34 persistent workers | approved (option b), not built | B37; 12-05 plan section B |
| Separate RANGE-MINER caller (the selfplay runner) | approved (P1), not built | B41 |
| Idle admission (WATCHER idle record, resource claim) | direction set, not built | section 5; 12-05 plan section C |
| Hand-back | decided: schedule around the draw times (D1); claim and cutoff not built | section 2.2 |
| Play record and resume | planned | 12-05 plan section C |
| Persistent experimental memory | planned | section 8 |
| Gate intake of selfplay findings, application | planned | item 7 row |
| Superseded | `hit_rate_shadow` as a promoter, branch acceptance hunks, branch X/y helpers, G-LINEAGE and G-TREND | retired with a record per the 12-05 plan section D (replaced by `test_c13_lineage_ll13.py`, `test_selfplay_trend_record.py`) |

## 16. Remaining integration plan

**2026-12-29 (owner):** the M2 learning path, his direction of 12:37 PM: walk-forward is selfplay's reward, and M2 is done only when a later play uses what an earlier one learned. His words, sections 2, 4, 5 and 6: `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md`, addendum of 2026-12-29. The links and their rows: `docs/TODO_CONSOLIDATED.md`, section 0, track B. The list below stands as it was.

The established order stands: runs 1-3 of Steps 0-6 (done 2026-12-08), the rig code sync and after-run rows, then selfplay (`OWNER_RULING_s90_landing_20261204.txt` 07:01-07:03). Inside selfplay, the 12-05 plan's order, updated for what has since landed:

1. ~~S149 fix (B39)~~ landed `75b4e8c`. Master-list fix: record screen trial 1 as done on B38 and keep the larger-seed-range follow-up as the open part.
2. ~~Operating-contract wording (D2)~~ decided 2026-12-09; contract v1.3, CLAUDE.md, AGENTS.md and the overview reworded.
3. ~~D1~~ decided 2026-12-09 (schedule around the draw times). Rework the Q3 answer to Beta as that schedule, then send it.
4. The Part B section 7 brief, then the U-34 (b) design note to Beta, in one exchange with the cancel and reaping bounds (they share the allocation token). Then build on CPU loopback, attack, Beta before commit, rig sync, a two-trial run on one VM101 card, then the fleet measurement. D3 decided.
5. LL-12/LL-14 as a report-only tool on CPU, with the boundary refusal and mandatory `seal_from`; can run beside step 4.
6. Land the four-families build (B44) with the runner.
7. The selfplay runner: its own run trees, studies, ledger, staging, models and pools (section 6); the play record and resume.
8. Unattended selfplay on shared resources only after all of these (Beta, `docs/exchange/from_beta/X-SELFPLAY-OPDESIGN_R1_BETA_REVIEW.md` Q2): (a) one exclusive claim and one arbitration rule for the cutoffs and foreground demand across the selfplay runner, WATCHER and manual paths sharing the port, devices or RAM disk, checked at admission and before each trial; after a crash, the old allocation and its children are confirmed released before the claim moves (WATCHER's claim today is per workspace and closed in children, `agents/watcher_loop.py:427-430`); (b) measured release, from the cutoff or off-schedule demand to verified release including teardown, worker reaping and crash cleanup, with demand exercised just after admission, during Step 1, during downstream shared-resource use and after a parent crash; the off-schedule bound brought to the owner; (c) the play record and a verified restart: interruption between artifact publication and study update keeps the same play IDs, input and artifact hashes and last committed stage, with at most one score and sampler update after retry.

## 17. Owner decisions

All three decided 2026-12-09 (`OWNER_RULING_selfplay_drawtimes_20261209.txt`; step 1/4 items agreed). The rows keep the question and the options for the record.

| Id | Decision | Recorded options | Status |
|---|---|---|---|
| D1 | Hand-back: when TFM needs the resources, may it wait for selfplay at all, and for how long? How does an active play give them up? Also how the 2026-12-07 "no release bound" line applies after the 12-09 words | 12-05 plan section C: "zero" means unattended selfplay only on hardware the cycle never uses; otherwise start at 60 s for Step 1 on the 3080 Ti, measured, then accepted; Steps 2-5 get no bound until they stop cleanly; until decided, shared-resource selfplay is started by hand | DECIDED: schedule around the draw times (section 2.2) |
| D2 | Operating-contract wording for item 2 of the 2026-11-24 amendment, in the contract :22, :294, CLAUDE.md:58, AGENTS.md:50 and the overview :43, :76, :96, :108 | 12-05 plan section E options (A), (B), (C); the 12-09 words to be reflected | DECIDED: the 12-09 words; contract v1.3 |
| D3 | U-34 (b): accept that gate A6 gains a third, non-terminal outcome (`trial_complete`); explicit `shutdown` keeps its meaning (the A6 certification requires zero reconnects after it, `docs/CLAUDE_CODE_REPORT_DEFECT_A_TRANSPORT_RECOVERY.md:322`) | 12-05 plan section B | DECIDED: accepted |


Not decisions (moved here from v1.0's list):
- **Not part of D3, not decided:** whether `docs/PHASE7_PREREQUISITES.md:34-39`'s "long-lived" (it describes a run) bears on the worker process. Settled in the U-34 design note, not by D3 (narrowed in v1.2 on Beta's review).
- **Documentation task:** recover the 2026-11-24 owner-intent words. They are in no primary file on VM101; the cited `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md` was not found there (12-05 plan section E). Search the claude.ai project docs and file the words under `logs/e2e_session/`.
- **Settled:** no permanent hardware for selfplay. Under the owner's 2026-12-09 words it may use any available resources while TFM is idle (section 2.1); his 2026-12-04 16:55 "we will determine that later" is answered by them.

## 18. Sources and revision history

Governing: CLAUDE.md "The learning loop" and "Our vision"; `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md` (v1.2 amendment 2026-11-24, item 2 updated to v1.3 on 2026-12-09; tentative per owner 2026-12-04 17:16); `docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md`; AGENTS.md.

Design and review: X-SELFPLAY-DESIGN R1-R2; X-SELFPLAY-NN R1-R3; X-SELFPLAY-ENGINE R1 (request P1-P5, relay Beta review, chat Beta answer); `RECONCILIATION_SELFPLAY_20261203.md` (section 12 governs where it differs); `PRIOR_RECORD_LL12_LL14_20261204.md`; `PLAN_SELFPLAY_OPEN_ITEMS_20261205.md` (s103i, sha256 `5dd5c818…`; not on main); Beta's consolidation request 2026-12-09.

Evidence: `RUNBOOK_SCREEN_TRIAL_1_20261204.md`, `screen_trial1_evidence/arm1_final.txt`, `arm2_final.txt`; `READY_SELFPLAY_RUNH_20261123.md`.

Owner records: as listed in the prior record.

| Version | Date | Change |
|---|---|---|
| 1.0 draft | 2026-12-09 | First consolidation (Team Alpha, on Beta's request). |
| 1.0 | 2026-12-09 | Beta review (NO OBJECTION to the direction; six clarifications) applied: 8.1/8.2 memory versus experiment selection; section 7 principal route and the narrower routes on record; 9.1 follow-up split between selfplay (inside the prefix) and independent evaluation (outside it); both partial runs kept as inner-training and outer-search evidence, later-run search qualified by sources inspected; D4 moved to a documentation task and D5 settled by the 12-09 words, D1 still open; section 12 landed gate machinery versus outstanding selfplay intake. For owner acceptance. |
| 1.1 | 2026-12-09 | Owner rulings applied: D1 schedule around the draw times (1:00 p.m., 6:30 p.m. California time), D2 contract wording (v1.3), D3 accepted. Sections 2.1, 2.2, 5.2, 5.3, 6, 7, 15, 16, 17 updated. |
| 1.2 | 2026-12-09 | Beta courtesy review of v1.1 (`docs/exchange/from_beta/X-SELFPLAY-OPDESIGN_R1_BETA_REVIEW.md`; Q1 SUGGESTION, Q2 NEEDS EVIDENCE, Q3 NO OBJECTION, Q4 NEEDS EVIDENCE) applied: status line; 1:00 p.m. and 6:30 p.m. are entry-close times used as hand-back deadlines; admission cutoff versus release deadline defined, hand-back boundary for Steps 2-5; diagram check point; section 16 item 8 prerequisites (claim, measured release, resume); D3 narrowed, the Phase 7 question set apart; contract v1.3 in section 18. The measurements themselves are not done. |
