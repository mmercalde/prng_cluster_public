# Design note, U-34 option (b): RANGE-MINER workers that stay up across trials (v6)

## Prior record

### 0b. [v6 X0] This round
- **By s350a on `73e0f5d`, 2026-12-13.** v6 = v5.1 (sha256 `5e1bbffbae223c9ea147cda64194c85311a2af80e503ea901f36302b5fb5206b`) plus
  the changes marked **[v6 Xn]**; nothing else changes. Inputs: Beta's R3 review
  (`docs/exchange/from_beta/X-U34B-DESIGN_R3_BETA_REVIEW.md`, sha256 `51135fbb49e7dceb9aa35f83d011780dcf4d65157b63a8b78052cbb8c567dfd2`;
  "R3" below) and the s349a verification (`VERIFY_R3_LIVE_s349a.md`, this folder, sha256
  `f57bac414f447e88352060def013b97895396554d86077042d65e38bd34a6ca4`; "s349a" below): Q3 HOLDS (probe P1), Q4a HOLDS (P2), Q4b HOLDS on
  inventory (P3). v6 answers those three, Beta's suggestions Q1, Q2 (a)-(c), Q5 and Q6 (a)-(b), and Finding 1's citations. Row by row:
  `CHANGES_v5_1_to_v6.md`.
- **Owner ruling this round** (2026-12-13 18:31, quoted from brief s350a; the ruling file was not re-read): "v6 first, narrow: once s349a
  confirms which of R3 Q3 and Q4 hold, v6 answers those plus Beta's suggestions (Q1 TypeError arm, Q2 points, Q5 A26 arm, Q6 starter
  checks) and Finding 1's citations. One attack agent that did not write it. No R4 design round to Beta: Beta reads v6 with the code at the
  before-commit review. Then the CPU build starts on my go." Owner answers of 18:13 (section 10) are not reopened.
- **Searches.** No new search beyond s349a's (its Prior record 1: `X-U34B`, `boundary_ack_timeout`, `admission_timeout\|WORKER_ADMISSION_TIMEOUT`,
  `begin_close\|reaper`, `CLOSING`, `B148`, `s349a`, over the required scope with `/bin/grep -rl`): v6 adds no subject the record could
  already hold beyond those. s350a re-read at `73e0f5d` every code anchor v6 adds: COORD:405-417, 477, 6059-6060, 9714-9723, 9862-9906,
  10019-10029, 10255-10302; WORKER:1616-1624; STEP1:805-849; `launch_fleet_manual.sh:185-200, 390-415, 440-468, 508-534`;
  `gate12_launch.sh:271-318, 406-437, 487-503`; `scripts/gate12_cache_join_gate.py:48-61, 90-99, 191-216`; and the three Finding 1
  references (table in 2).
- **Labels.** Q3, Q4a, Q4b: ALREADY RECORDED as defects (R3 Q3, Q4; s349a HOLDS); the design answers are NEW. The suggestions and Finding 1:
  ALREADY RECORDED (R3 text, listed by s349a `:157-190`); their answers are NEW. Nothing in v6 CHANGES A RULING. Finding 2 (the B148 row) is
  carried with the exchange (`B148_ROW_s348a.md`), not by this note.

### 0a. [v5.1] This round
- **By s344a on `73e0f5d`, 2026-12-13.** v5.1 = v5 (sha256 `82b8179040cc749e7a82d987829fb23978b475ebf6b53aa1decbac33aa613aa9`) plus
  one sentence for each of the six NITs R1-R6 of the re-attack `REATTACK_v5_s342a.md` (this folder, sha256
  `06670548278f2575900b981b290499c889495665b98e76521931b00ebafc0792`, written by an agent that wrote neither v4 nor v5), each marked
  **[v5.1 Rn]**, and a pointer in section 10 to the split owner question (R7, `OWNER_QUESTIONS_v5_1.md`). Nothing else changes. All
  seven items are NEW (raised by s342a on v5; its own label); none changes a ruling. Every code anchor the six sentences cite was re-read at
  `73e0f5d` by s344a: COORD:9655, 9866-9871, 10822-10836, 12181-12206, 12589; STEP1:2209; `launch_fleet_manual.sh:347, 399`. No new
  search was needed beyond s341a's (below) and s342a's: the six sentences add no term the record could already hold. Row by row:
  `CHANGES_v5_to_v5_1.md`.

### 0. [v5] This round
- **By s341a on `73e0f5d`, 2026-12-13:** `/bin/grep -rl` (so `.json` is not skipped) over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_*
  docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md
  docs/exchange/` for: `NEVER_STARTED`; `start unresolved`; `evicted_readers`; `unpromoted`; `stripe_before_boundary`; `allow_nan`;
  `s341a\|s338a\|ATTACK_v4`; `ack deadline\|boundary_ack_deadline`; `worker_quarantined`; `RC_REMOTE`. Hits, each read in context:
  `unpromoted` in `docs/CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE.md:1605` (a sharding mode, unrelated); `allow_nan` in
  `docs/PROPOSAL_WATCHER_KPI_GOVERNANCE_STATES_v1_1.md:426,435,471` and `docs/TB_RULING_S177_KPI_GOVERNANCE.md` (KPI event lines, unrelated;
  the same strict-JSON idea, used here for the per-run provenance file); `ack deadline` in `X-SELFPLAY-OPDESIGN_R1_BETA_REVIEW.md:30` (draw
  hand-back deadlines, unrelated); `RC_REMOTE` in `X-CUPY-CACHE-RESET_R1_...:30,45` and `X-GCVM-LOCATED_R2_ALPHA_REPLY.md:216` (the launcher's
  remote exit codes, which v5 now cites at their definition). No other hits. Every v5 item is **NEW** except where the table in 3 says
  otherwise.
- **Input:** `ATTACK_v4_s338a.md` (this folder, sha256 `1ef83234ee78bbdfa8ca794cd9444e8eea71978a5e67fdad435d539eb7d1ae2a`), written by an
  agent that did not write v4, per the owner's order of 2026-12-13 16:33. Its two BREAKs, seven GAPs and nine NITs are answered here;
  `CHANGES_v4_to_v5.md` maps each to a place in this note. All its items are NEW (the attack's own label); none changes a ruling.
- **Owner rulings this round** (quoted from brief s341a; the git-ignored ruling file is not in this worktree and was not re-read):
  2026-12-13 16:33 "...2. Then design note v4 answering what holds ... 3. An attack agent that did not write it, then the R3 request to
  me before it goes to Beta. Design only, no code." and 16:58 "Continuing to v4 was right; keep going. Bring me the R3 request after the
  attack agent, with any owner questions in one batch." The owner questions are in `OWNER_QUESTIONS_v5.md` (this folder) and summarised
  in section 10.

### 1. Searches run
- By s195a on `9d17f3a`, s257a on `6ccc4f3` and s322a on `e8a4953`: as listed in v2 and v3, Prior record 1 (both in this folder).
- **[v4] By s333a on `73e0f5d`, 2026-12-13:** the searches listed in `VERIFY_R2_LIVE_s333a.md`, Prior record 1 (copied into this folder
  unchanged): `X-U34B`, `U-34`, `boundary_seq\|trial_boundary\|boundary_ack`, `_dispatch_pending`, `CANCEL_SEEN\|cancel observer`,
  `record_ingest`, `s333a`.
- **[v4] By s336a on `73e0f5d`, 2026-12-13:** `/bin/grep -rl` (so `.json` is not skipped) over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_*
  docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md
  docs/exchange/` for: `X-U34B`; `reserve_boundary\|boundary reservation\|reserved tuple`; `starts in progress\|start in progress\|in-flight
  start`; `evicted reader\|evicted_readers`; `_send_lock\|framing lock`; `record_ingest`; `provenance_write_failed\|per-run provenance`;
  `cache join`; `s333a\|s336a`. Hits: the R1 and R2 request and review and `docs/exchange/LEDGER.md:148,150` (`X-U34B`); the R2 review
  only for the boundary, start, reader and lock terms; the R1/R2 exchange for `record_ingest` and per-run provenance;
  `docs/exchange/from_beta/X-CACHE-POLICY_R2_BETA_REVIEW.md:96` and the R2 review for `cache join`; none for the session ids. Each hit was read
  in context. The new terms are recorded only in this exchange.
- Also read for v4: the R2 review in full (`docs/exchange/from_beta/X-U34B-DESIGN_R2_BETA_REVIEW.md`, sha256
  `fe6f5b4ea68b6aa98930c9e060191d5357679662f65e3e2872bbbc072f7fcfb7`, matching `docs/exchange/LEDGER.md:150`); the s333a verification in full;
  v3 in full; the four Finding 1 passages (table below); master-list rows B37 `:262`, B104 `:330`, B134 `:360`.

### 2. Documents that already decide or record the subject

| Document | What it settles |
|---|---|
| Owner 2026-12-07 19:33, item 12 (`OWNER_RULING_owner_questions_batch1_20261207.txt:12`; row B37, `docs/TODO_CONSOLIDATED.md:262` **[v4: anchor moved from :258]**) | Option (b), persistent workers |
| Owner 2026-12-11 07:28 (`OWNER_RULING_four_track_lanes_20261209.txt:302-312`; lead note `:319`) **[v4: range as Beta R2 reads it]** | The four decisions quoted below |
| Owner 2026-12-09 (`OWNER_RULING_selfplay_drawtimes_20261209.txt`; OPDESIGN:332) | D3: gate A6 gains a non-terminal outcome, `trial_complete`. Explicit `shutdown` keeps its meaning |
| **[v4] Owner 2026-12-13 16:33** (quoted from brief s336a; the ruling file was not re-read here) | This v4 round: verify Q1, Q3, Q5 first (done, s333a); then v4; an attack agent; then the R3 request to the owner before Beta |
| OPDESIGN:101, :318, :336 | One exchange with the cancel and reaping bounds; build order; the "long-lived" question is settled in this note |
| `docs/CLAUDE_CODE_INSTRUCTIONS_STAGING_DIR_PART_B.md:148-153`, `:175-191` | Provenance overwrite is a Phase-7 blocker that Part B scoped out; worker lifecycle belongs to the backend, adopt PWC's responsibility, never its code |
| INV (s180d, **not on main**, in this folder) | The section 7 investigation, the busy-worker probe, the 14 questions |
| PLAN section B `:84-144` (s103i, **not on main**, in this folder) | First draft: frame, `allocation_id`, token reaping, gate names A6-TC1/2, A9-A14 |
| `docs/exchange/from_beta/X-SELFPLAY-ENGINE_R1_BETA_REVIEW.md:42-48`, `X-SELFPLAY-OPDESIGN_R1_BETA_REVIEW.md` Q2, Q4 | What Beta wants proven |
| BETA-R1 (`X-U34B-DESIGN_R1_BETA_REVIEW.md`) | Answered in v3 |
| **[v4] BETA-R2** (`X-U34B-DESIGN_R2_BETA_REVIEW.md`) | Q1, Q3, Q5 OBJECTION LIVE; Q2, Q7 SUGGESTION; Q4 NO OBJECTION; Q6 NEEDS EVIDENCE; Finding 1 ALREADY RECORDED. Answered in this version |
| **[v4] s333a verification** (`VERIFY_R2_LIVE_s333a.md`, this folder, sha256 `e7163c961b47c480e2fd4be1ded7e8cd07bcf6a41a3f764c1619d0829f8e70da`) | All three LIVE objections HOLD; two by stub probe (Q1b, Q5a), the rest by reading; the framing-lock point left UNVERIFIED (resolved in v4, 4.3) |
| **[v4 F1] `docs/TEAM_ALPHA_D6_1_RETURN_TO_BETA.md:73-79`** | The D6.1 checkpoint failure contract: non-fatal, three visible tiers, all candidates retained on every failure path. Code: STEP1:762-768. Governs how Q9 item 2 reads checkpoint success (5, Q9) |
| **[v4 F1] `docs/exchange/from_beta/X-STEP1-RESUME_R1_BETA_REVIEW.md:83-89`** | Q5 of that review: the B107 forced flush is a pre-COMPLETE checkpoint **attempt**; durability only after a successful validated write; keep the nonfatal D6 contract unless Michael changes it |
| **[v4 F1] `docs/TODO_CONSOLIDATED.md:154, :333`** | `:154`: the D6.1 contract is a governing record an earlier prior record left out; `:333`: row B107 (forced flush, landed `70dedf8`) |
| **[v4 F1] `docs/CLAUDE_CODE_REPORT_DEFECT_A_TRANSPORT_RECOVERY.md:156-179, :322-325`** | Section 14: the budget "is **cumulative across the worker's life**, not per-episode" (`:169-171`), the certified rule decision 1 changes; the A6 explicit-shutdown, signal and stop-defended rows (`:322-325`) that stay byte-identical |
| FF 2.27, 2.32, 2.40, 2.50 and `:1409-1412` | Lease rules, Defect A, reader-exit records, launch-count rule, "one active trial per coordinator process". Quoted from v2; FF not re-read. **[v4]** For section 14 the Defect A report above is now the cited source |
| `docs/LEADS.md` L-7 (`:507`, tally `:590-592`), **OPEN** | Rig GPU faults follow a warm kernel path |
| `docs/PROPOSAL_PWC_LIFECYCLE_FIX_S156_v2_0.md:128-150, :302-312` | One pool per Step 1 session, owned by the Step 1 integration layer; two success measures |
| Row B104 (`docs/TODO_CONSOLIDATED.md:330` **[v4: anchor moved from :326]**) | Q3 (how long TFM may wait for a hand-back) is **PARKED** by the owner, 2026-12-09 13:49. Not reopened here |
| File-hash policy, `AGENTS.md:101-105`, `CLAUDE.md:158` (owner 2026-12-02) | Governs every record of this design (4.6) |
| Cache-policy launch checks, `docs/exchange/from_beta/X-CACHE-POLICY-D6_R1_BETA_REVIEW.md:83-96`; **[v4]** cache-join timing, `X-CACHE-POLICY_R2_BETA_REVIEW.md:96` | The backend rig starter inherits them (8.2 step 8) |
| Row B134 (`docs/TODO_CONSOLIDATED.md:360` **[v4: anchor moved from :356]**) | The FF edit for decision 1 waits on B134 and on the owner's word |
| **[v6 F1]** `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md:318-322, :332` (R3 Finding 1) | U-34's place in the build order (section 16 item 4: design note, CPU loopback build, attack, Beta before commit, rig sync, two-trial run on one VM101 card, fleet measurement; items 5-8 after it) and D3 (`:332`, gate A6's non-terminal `trial_complete`). Governs 8.2 |
| **[v6 F1]** `docs/PROPOSAL_DELEGATED_FLEET_EXECUTION_v1_1.md:50-63, :118-124` (R3 Finding 1) | What a delegated agent may do (A2 prelaunch gates from a clean committed tree; A3 fleet start with a fresh nonce; A6 governed files from committed HEAD, verified `30/30 MATCH`; A7 hash-frozen evidence) and counted runs (a run counts by the evidence it leaves). Governs 8.2 steps 6, 8 and 9 |
| **[v6 F1]** `docs/exchange/from_beta/X-CACHE-POLICY_R2_BETA_REVIEW.md:93-96` (R3 Finding 1) | First counted run: clean committed harness, deployed parity (committed-HEAD deployment and 30/30 if governed bytes change), verified freeze before accepting a result (`:95`); join and freeze timing in the first-run timing report (`:96`, already cited by v4). Governs 8.2 step 8 (a)-(c) and (d)-(e) |

### 3. Label per item

| Item | Label |
|---|---|
| Option (b), `trial_complete`, `allocation_id`, token reap, gates A6-TC1/2 and A9-A14 | ALREADY RECORDED (PLAN B, OPDESIGN:101) |
| Gate A6 gains a fourth session outcome | CHANGES A RULING, **already accepted** by the owner (D3) |
| Recovery budget restarts after a completed trial | **CHANGES A RULING** (Defect A report section 14, `:169-171`). **DECIDED** by the owner, 2026-12-11 07:28 item 1 |
| `per_trial` kernels on the rigs, `keep` on the 3080 Ti; option A on a failed commit; dead worker not replaced; rig starter in the build | **DECIDED**, same entry, items 2-4 |
| v3 items (boundary at admission, `shutdown` on failed delivery or clean-up, cancel observer, REGISTER bytes, per-run provenance, bounded dial, idle timer, wait record) | ALREADY RECORDED (BETA-R1; answered in v3) |
| **[v4 Q1a]** The boundary tuple is minted (reserved) when commit, delivery and clean-up read back done, carried on `trial_complete`, and made admissible only after all seven checks (3.5) | ALREADY RECORDED as a defect (BETA-R2 Q1; s333a HOLDS). Design answer NEW |
| **[v4 Q1b]** The stripe send itself is gated on the bound connection's confirmation (3.5) | ALREADY RECORDED as a defect (BETA-R2 Q1; s333a HOLDS, probe). Design answer NEW. The dispatch path is ALREADY RECORDED as code (`docs/PROJECT_FILE_CATALOG.md:240`) |
| **[v4 Q2]** What refuses an older or unrelated run at `applied + 1` (3.5) | ALREADY RECORDED (BETA-R2 Q2, SUGGESTION). Design answer NEW |
| **[v4 Q3a]** Starts in progress are registered and resolved before the close report (4.2) | ALREADY RECORDED as a defect (BETA-R2 Q3; s333a HOLDS). Design answer NEW |
| **[v4 Q3b]** Flag and reaper before the `CANCEL_SEEN` write; one total reaper deadline; reaper closes accepted sockets itself (4.1-4.3) | ALREADY RECORDED as a defect (BETA-R2 Q3; s333a HOLDS). Design answer NEW. The observer is ALREADY RECORDED (BETA-R1 `:76`) |
| **[v4 Q5a]** `record_ingest` success comes from the validated installed checkpoint and a zero pending count (Q9 item 2) | The flush contract is ALREADY RECORDED (D6.1 return `:73-79`; X-STEP1-RESUME R1 `:83-89`). Its use here is NEW |
| **[v4 Q5b]** Evicted reader handles kept until observed dead (Q9 item 4) | ALREADY RECORDED as a defect (BETA-R2 Q5; s333a HOLDS). Design answer NEW |
| **[v4 Q5c]** Per-run provenance written before the end frame in allocation mode; its own named cause (3.6, Q13) | ALREADY RECORDED (BETA-R2 Q5; Part B `:148-153` for the best-effort default). Design answer NEW |
| **[v4 Q7]** Gate 12's cache join and evidence freeze in the rig starter's carry-forward list (8.2 step 8) | ALREADY RECORDED (`gate12_launch.sh:406-432`; BETA-R2 Q7) |
| **[v4 F1]** The four governing documents | ALREADY RECORDED (s333a: all four exist and say what Beta says) |
| **[v5]** Answers to attack s338a: B1 (Q5c check 4 like with like), B2 (`NEVER_STARTED` only on a pre-`nohup` exit code), G1-G7, N1-N9 | NEW (raised by s338a on v4; no earlier record) |
| **[v5]** The full list of study-ending causes (4.5); what "completed" means in decision 1 (3.5); when the CPU build starts (8.2) | Put to the owner (`OWNER_QUESTIONS_v5.md`); no ruling changed here |

| **[v6]** Answers to R3: Q3 join rule (3.5); Q4a close-record I/O off the reap path (4.2); Q4b accept fence and accept/poll exit on `CLOSING` (4.2); suggestions Q1, Q2, Q5, Q6; Finding 1 | Defects ALREADY RECORDED (R3; s349a); design answers NEW |

Nothing in v4 or v5 changes a ruling beyond the ones already decided above. One point that touches an owner contract (the D6.1 non-fatal
checkpoint rule) is written as a question for Michael (section 10), not decided here.

### 4. Not searched
The rigs, ser8 archives, the private repository, host run logs, project files outside the repository (except INV, PLAN and the s333a
report in this folder), `logs/e2e_session/` (git-ignored; the owner ruling files, including 2026-12-11 07:28 and 2026-12-13 16:33, were not
re-read in this session; their words are quoted from v3 and from the brief), Optuna and CuPy internals, and FF.

---

## About this version

**[v6 X0] 2026-12-13, s350a.** Base: main `73e0f5d`. v6 = v5.1 with the changes marked **[v6 ...]** (listed in `CHANGES_v5_1_to_v6.md`).
Design only: no code, no test, nothing launched. Per the owner's ruling of 18:31 there is no R4 design round: Beta reads v6 with the code at
the before-commit review (8.2 step 4), and the CPU build starts on Michael's go. Everything below this paragraph is v5.1's text with the v6
changes in place.

**[v5] 2026-12-13, s341a.** Base: main `73e0f5d`. v5 = v4 (s336a, sha256 `ccc5c021a3628a0e5eaa0340010e23c8ed279cd75033195a6f88cd783d480327`)
revised to answer every item of attack s338a. Changes against v4 are marked **[v5 B1]**, **[v5 G3]**, **[v5 N4]** and so on, and are
listed row by row in `CHANGES_v4_to_v5.md`. Design only: no code, no test, nothing launched. Every anchor v5 adds was re-read at `73e0f5d`
by s341a. The text below this paragraph is v4's, with the v5 changes in place. No owner decision is changed: option (b), decisions 1-4
of 2026-12-11 07:28 and D3 stand as written.

**v4's own note:** 2026-12-13, s336a. Base: main `73e0f5d`. v3 (s322a, base `e8a4953`, sha256 `970d7dc9aca02b310bda2f29800876b136243dba884e18b8feddc35705c9da37`)
went to Beta as `X-U34B-DESIGN` R2. **v4 answers Beta's R2 review** (sha256 `fe6f5b4e...cfb7`, above): the three LIVE objections (Q1, Q3, Q5),
which s333a verified against the code before this design changed; the suggestions Q2 and Q7; Finding 1; and Q4 and Q6 (no change in
substance). Every change against v3 is marked **[v4 Qn]** or **[v4 F1]** in the text and listed row by row in `CHANGES_v3_to_v4.md`.

**Plan only. No code is written or changed. No test was run in this session.** No GPU, no rig, nothing launched. The code anchors new in v4
were re-read at `73e0f5d` by s336a. `git diff --stat e8a4953 73e0f5d` over `miner/range_miner_coordinator.py`,
`window_optimizer_integration_final.py`, `window_optimizer_bayesian.py` and `scripts/launch_fleet_manual.sh` is empty (s333a), so v3's code
anchors still hold. A claim with no anchor is marked UNVERIFIED. **Nothing here says anything about hit rate. This is a speed and lifecycle
change.**

**The owner's words, 2026-12-11 07:28** (`logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:302-312`, git-ignored; quoted from v3):

> Persistent workers: yes to all four.
> 1. The 180-second recovery budget restarts after each completed trial. Record that this changes the certified cumulative
>    rule, and why.
> 2. Rig workers recompile kernels every trial; the 3080 Ti keeps its kernels. Record the 4-of-4 warm / 0-of-8 cold fault
>    lead as the reason.
> 3. First build: a failed commit ends the study, and a worker that dies between trials is not replaced. Both name the cause.
> 4. Send the design note to Beta as its own exchange, after the current queue. Include the rig starter in the build order.

| Decision | Where it is entered |
|---|---|
| 1 | section 3.5 (when the restart happens; **[v4 Q1a]** the reserved tuple), section 5 Q7, Q12; section 7 |
| 2 | section 3.5 (when the kernel action runs), section 6.1 |
| 3 | section 3.4, 3.6, section 5 Q8, Q9, section 4.5 (the cause), gates A17 and A22 |
| 4 | section 8.2, step 8 |

Short names: **COORD** = `miner/range_miner_coordinator.py`, **WORKER** = `miner/range_miner_worker.py`, **PROTO** =
`miner/range_miner_protocol.py`, **STEP1** = `window_optimizer_integration_final.py`, **BAYES** = `window_optimizer_bayesian.py`, **PWC** =
`persistent_worker_coordinator.py`, **INV** = `PARTB_S7_PWC_INVESTIGATION_s180d.md`, **PLAN** = the 12-05 plan (s103i),
**FF** = `docs/TFM_PROJECT_FACTS_SKILL.md`, **OPDESIGN** = `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md`,
**DEFA** = `docs/CLAUDE_CODE_REPORT_DEFECT_A_TRANSPORT_RECOVERY.md`, **BETA-R1** / **BETA-R2** = Beta's R1 and R2 reviews,
**VERIFY** = `VERIFY_R2_LIVE_s333a.md`. "Allocation" = one set of workers started for one Step 1 study.

---

## 1. The design in thirteen lines **[v4: lines 6, 9, 11 changed; line 13 added]**

1. Step 1 opens one **allocation** per study. The code lives in a new backend module, `miner/allocation.py`.
2. Opening it mints an id, starts its cancel observer, binds the listening socket, writes a record file and then starts the workers.
3. The listening socket stays open until the study ends. Each trial still gets a **new coordinator** and a new `run_id`.
4. Each worker carries the allocation id and its start number on its command line, and sends both when it registers.
5. The coordinator refuses a worker whose pair is not the current one, **before** it binds the worker id.
6. After a trial whose commit, delivery **and** clean-up are all read back as done, **and, in allocation mode, whose per-run
   provenance file is written and read back [v4 Q5c]**, the coordinator **reserves the next boundary tuple and sends it on**
   `trial_complete` **[v4 Q1a]**. The worker drops its session and registers again.
7. After any other ending, **including a committed trial whose delivery or clean-up failed**, it sends `shutdown`, and the
   allocation closes. **[v3 Q3]**
8. Between trials the allocation checks that everything is clean and every worker is alive. If not, there is no next trial.
9. **[v3 Q3]** Every admitted worker must confirm the current trial boundary before it can get a stripe. The boundary is sent again
   at admission, so a worker that missed `trial_complete` still applies it. A missing or wrong confirmation ends the study and names
   the worker. **[v4 Q1a, Q1b]** The reserved tuple becomes admissible only after all seven between-trial checks pass. The
   confirmation belongs to the connection it arrived on, and **the stripe send itself** checks it, not only the choice of worker.
10. Cancel and reap both name the allocation id. Neither ever kills by process name.
11. **[v3 Q6]** A cancel reaches the reaper directly, from the allocation's own observer thread. It never waits for the serve loop.
    **[v4 Q3b]** The observer sets the flag and starts the reaper **before** it writes anything to disk.
12. With no allocation, every path behaves as it does today, **byte for byte on the wire [v3 Q7]**. The per-launch route stays as the
    baseline.
13. **[v4 Q3a]** Every worker start is registered as `starting` before it is dispatched. The close report is not written until each
    start is resolved: reaped, never started, or `UNAVAILABLE`. **[v5 B2]** "Never started" only when the start call itself ended with a
    failure before the worker's launch line; a start call still running at the deadline is `UNAVAILABLE`.

## 2. Parts

### 2.1 Who owns what

| Part | Owns | Does not own |
|---|---|---|
| `miner/allocation.py` (new) | id, record file, listening socket, worker table, **start table with `starting` rows [v4 Q3a]**, **boundary table: the reserved and admissible tuples [v3 Q3, v4 Q1a]**, between-trial check, **cancel observer and reaper thread [v3 Q6]**, **the registry of sockets accepted on its listener [v4 Q3b]**, reap, close report | leases, stripes, cohort, retries, **the trial's terminal state [v3 Q6]** |
| Coordinator (one per trial, as today) | everything it owns today, plus the register-time pair check, **the boundary check at admission [v3 Q3]**, **the send gate in `_dispatch_pending` [v4 Q1b]**, **the per-run provenance write and the boundary reservation, both before the end frame [v4 Q1a, Q5c]**, the choice of end frame, **the evicted-reader list [v4 Q5b]**, **the trial's terminal state (it stays the only authority) [v3 Q6]** | worker processes |
| Worker | GPU, its session, its idle timer, **its applied boundary and its admitted run [v3 Q3, v4 Q2]** | any decision about work |
| STEP1 | calls `open()` before the study, `begin_trial()` before each trial, **`record_ingest()` after each trial's ingest and checkpoint, with success read from the checkpoint state, not from the flush returning [v3 Q7, v4 Q5a]**, and `close()` in a `finally` | anything inside |

**Import rule.** Unchanged from v2. The rig parity gate governs every file the worker can import (`scripts/gate12_parity_gate.py:45-66`,
list `:174-185`), and the worker reaches COORD. So COORD must **not** import `miner/allocation.py`. Step 1 imports it and passes the object
through a new keyword-only `allocation=None` on `run_trial_miner` (explicit, because of the `**kwargs` tail at COORD:12521). PROTO, WORKER
and COORD are governed files, so the rigs need the code sync. **[v3 Q4]** The `per_trial` kernel action touches the in-memory kernel table
in `sieve_gpu_worker.py` (`:124-133`), also a governed file (`scripts/gate12_parity_gate.py:184`); if the build changes that file, its bytes
are synced and the parity gate is re-run (8.2 step 6).

### 2.2 What goes on the wire

| Message | Change | Old peer |
|---|---|---|
| `register` | **[v3 Q7]** two new fields, `allocation_id` and `incarnation`, **present only when the worker has an allocation**. With no allocation the frame's keys and values are exactly today's | an old coordinator drops unknown fields (PROTO `from_dict`, `:214-227`) |
| `trial_complete` (new) | **the boundary tuple [v4 Q1a, Q2]**: `allocation_id`, `boundary_seq`, `run_id`, `trial_number`, `prev_run_id`. It is the tuple the coordinator has just **reserved** for the trial it ends (3.5). Ends the session | never sent to an old worker (Q3) |
| **`trial_boundary` (new) [v3 Q3]** | the allocation's **current admissible** boundary tuple (same five fields) **plus `admitting_run_id`**, the run id of the coordinator that sends it **[v4 Q2]**. Sent once to every admitted worker in allocation mode, before any stripe. Does not end the session. The frame that stops the idle timer | never sent to an old worker |
| **`boundary_ack` (new, worker to coordinator) [v3 Q3]** | **[v5 N1] the envelope `worker_id`, set to the worker's own id** (the envelope default is `""`, PROTO:63, and the coordinator drops a frame whose `worker_id` is not the socket's bound id, COORD:11801-11806, so an ack sent with the default would never arrive); `allocation_id`, `incarnation`, `boundary_seq`, `run_id`, **`admitting_run_id` [v4 Q2]**, `outcome` (`applied` / `repeat` / `refused`), `resets_for_seq`, `kernel_action` (the configured policy), **`kernel_action_seq` (the seq at which that action last ran; 0 for a fresh process) [v4 Q1a]**, `cache_dir`, `state`, `current_stripe_id`, `pid` | an old coordinator never sends `trial_boundary`, so never receives it |

**[v4 Q1a] Which frames carry `incarnation`.** Only the two worker-to-coordinator frames: `register` and `boundary_ack`. The two
coordinator-to-worker frames (`trial_complete`, `trial_boundary`) carry `allocation_id` but not `incarnation`: they arrive on the worker's
own socket, and the worker knows its own start number. v3 2.3 said `trial_boundary` carries the token; that was wrong against v3's own
field list (VERIFY Q1, "§2.3 against §2.2: HOLDS"). 2.3 is corrected below.
| `shutdown` | unchanged | unchanged |

**[v3 Q7] How the REGISTER bytes stay the same.** PROTO serialises every dataclass field (`to_dict` = `asdict`, PROTO:67-72; also
`message_to_bytes`, `:263-265`). BETA-R1 Q7 reproduced that defaulted fields would add two keys to every no-allocation REGISTER. So the
two fields are **not** declared as plain defaulted fields that always serialise. `RegisterMessage.to_dict` drops both keys when
`allocation_id` is empty; the coordinator reads them with a default when absent. `from_dict` is unchanged. A20 compares the wire payloads
in both directions against `e8a4953` with the volatile `timestamp` fixed (8.1). The new frame types appear only in allocation mode.
If the build finds that overriding `to_dict` on one class moves a pinned protocol gate, it stops and reports; it does not widen the change.

**[v4 Q4] No change.** Beta R2 Q4: NO OBJECTION. Beta reproduced, on a test subclass, byte equality with a fixed timestamp, both
populated fields emitted, and decoding by the old class (PROTO:67-72, 214-227, 234-239, 263-271). A20 still owes the real two-way comparison
through the built default route. A6's existing shutdown and signal arms are kept (DEFA:322-325).

`IDENTITY_FIELDS` (WORKER) does **not** gain the new fields. The pair is fixed on the command line for the life of the process, so gate A7
and the frozen identity frame stay as they are.

### 2.3 The shared token
Unchanged from v2: `(allocation_id, incarnation)`, a fresh uuid4 and a start number from 1, an identifier and not a secret (PWC:258-273).

| User | How it uses the token |
|---|---|
| Registration | the pair must equal the allocation's table entry for that worker id |
| Boundary **[v3 Q3; v4 Q1a: wording fixed]** | `boundary_ack` carries the whole pair and the coordinator checks it against the table entry for the socket's bound worker id; `trial_complete` and `trial_boundary` carry only `allocation_id`, which the worker checks against its own; a mismatch either way ends the study (3.5) |
| Cancel | the request must name the current `allocation_id`; any other id is refused and logged |
| Reap | matches only processes whose command line carries this id **and**, for local workers, whose pid and start time are in the worker table **[v3 Q6]**; **a start still `starting` is resolved first and then matched the same way (4.2) [v4 Q3a]** |
| Crash clean-up at the next open | reads old record files and reaps by the id written there, **only when that record's owner pid and owner start time no longer name a live process [v3 Q6]**, never by name |

### 2.4 Two probes behind this design
Unchanged from v2 (`probe_held_listener_and_quarantine_s195a.py.txt`, `probe_output_s195a.txt`, one run on `9d17f3a`): a held listener
with a 12 s accept gap and an 8 s budget cost 1.0 s of budget in each arm (`probe_output_s195a.txt:1-3`); a stale worker refused through
the quarantine path keeps its id and the right worker is then `reject_dup_worker`. **[v3 Q1]** BETA-R1 Q1 accepts this as a baseline for one
queued worker. It is not a proof at the resolved worker count; A14 now runs at that count (8.1).

## 3. The worker's life across trials

### 3.1 States

| Now | Event | Next | Recovery budget |
|---|---|---|---|
| in session, idle | `trial_complete` with its own `allocation_id` and a tuple the worker's rule accepts as `applied` or `repeat` (3.5) | apply the boundary if new; close the session; dial and register again through the **bounded** dial (below) **[v3 Q1, Q3]** | reset once per boundary (3.5); the dial and REGISTER are charged, the wait after REGISTER is not **[v3 Q1]** |
| in session, idle | `trial_complete` from a different allocation, a tuple the rule refuses, or the worker has no token | treated as `shutdown`; the worker's log names why. **[v4 Q2]** Nothing is changed first: no reset, no accounting change, no kernel action | not used |
| in session | `trial_boundary` (3.5) **[v3 Q3]** | apply it if new; reply `boundary_ack`; stay in session | reset once per boundary |
| in session | `shutdown` frame | exit, zero reconnects (A6, unchanged) | not used |
| any | SIGTERM or SIGINT | exit, zero reconnects (A6, unchanged) | not used |
| in session | socket lost, no stop set | Defect A recovery, unchanged | charged |
| re-registering after `trial_complete` | the bounded dial or REGISTER fails | Defect A recovery, unchanged | charged |
| registered in allocation mode, waiting **[v3 Q1]** | idle limit reached with no frame from a coordinator | exit, cause `idle_limit` | not used |

**[v3 Q1] The dial after `trial_complete` is bounded.** The plain `connect()` has no timeout (WORKER:2279-2280); only the recovery path
passes one (WORKER:2824-2827, `timeout=remaining`) and bounds REGISTER with the residue (WORKER:2828-2843). The post-completion dial uses the
same two bounds, with the remaining budget after the boundary's reset, and then clears the socket timeout (as WORKER:2845). It is a new
small routine, not `_recover_session`, which stays byte-identical (section 7). Recovery accounting ends when REGISTER has been sent; the
read that follows blocks normally and is not charged. A failure here is ordinary Defect A recovery.

**[v3 Q1] The idle timer.** It starts at **every** REGISTER sent in allocation mode, whatever led to it: `trial_complete`, or a transport
loss followed by recovery. It stops at the first frame from a coordinator (in allocation mode that frame is `trial_boundary`). It is a
separate clock, not a socket timeout: gate A8-B3 requires a restored session to block normally (WORKER:2839-2845). v2 started it only at
`trial_complete`, which left a worker that reached the queue by transport loss without an idle bound.

In code terms: `_dispatch` gains two branches (`trial_complete`, `trial_boundary`), `_run_session` gains one outcome, and `serve_forever`
gains one branch before the exit test (WORKER:2634-2657). Neither new frame touches `_stop`.

**[v5 N9] The worker refuses work before the boundary.** In allocation mode (the worker has a token), the `stripe_assign` branch of
`_dispatch` (WORKER:2882-2884) first checks that this session has acknowledged a `trial_boundary` with `applied` or `repeat`. If not, the
worker does not compute: it logs cause `stripe_before_boundary`, drops the frame and ends as on `shutdown` (zero reconnects, as A6). This is
defence in depth beside the coordinator's send gate (3.5). It also settles the old-coordinator cell of the Q3 matrix: an old coordinator
never sends `trial_boundary`, so an allocation worker that reaches one exits at its first stripe instead of computing it. With no token
the branch is unchanged.

### 3.2 A busy worker
Unchanged facts from v2, one consequence corrected.

A worker is serial. It cannot read a frame while it computes. Two cases leave it busy: an aborted trial (the study ends, 3.4) and a
**committed hybrid trial** whose lease moved a stripe to another worker while the first was still computing (COORD:8593-8599; by reading).
In the second case the socket closes under it. It finishes the current sub-stripe. Then:

| What it meets | What it does | Where it ends |
|---|---|---|
| the send fails | transport loss; drops the assignment without replay (WORKER:2672-2681, 2718-2736); reconnects | registered on the held socket **without having read `trial_complete`** |
| the send lands, then the read fails (EOF) | same | same |
| the send lands and `trial_complete` is still readable | reads it | registered, boundary applied |

**[v3 Q3] v2 said "all three end in the same state". That was wrong**, as BETA-R1 Q3 shows: in the first two rows the worker never sees
`trial_complete`, so in v2 it would have joined trial 2 with its old recovery spend and its warm kernels. Alpha's own probe had already shown
the send-loss branch reconnecting (`probe_output.txt:2-5`). v3 closes this with the admission-time boundary (3.5): whichever row it took,
the worker cannot get a stripe in trial 2 until it has applied and confirmed the boundary.

**No old result can reach the new trial**, for two separate reasons (unchanged): the worker sends only on its current socket and drops
unsent work before it reconnects; and a stripe id carries its run id (`{run_id}__st{i}_s{idx}`, COORD:9729-9730, 10391-10394), so the new
coordinator finds no such stripe and refuses without touching the ledger (`get_stripe(run_id, stripe_id)` is None, COORD:4018-4020).
**[v3 Q3]** A10 now tests that fence on an **admitted** trial-2 connection, so it does not lean on the pre-registration pair check.

This worker may register late. Trial 2 then waits inside its normal admission window (`DEFAULT_WORKER_ADMISSION_TIMEOUT = 180.0`,
COORD:417). If one sub-stripe takes longer than that, trial 2 fails as it would today, and the study ends with that cause. The longest
sub-stripe per card is measurement M2.

### 3.3 The stale same-id worker, impossible by construction
Unchanged from v2, with BETA-R1 Q2's placement points written in. **[v3 Q2]**

**Rule.** A coordinator binds a worker id only if the presented pair equals its own expected pair. "No token" equals only "no token". The
check sits at the top of `_serve_register_frame` (COORD:11620), before `_serve_register` (COORD:11673). Both registration routes, the
admission drain (COORD:9936-9949) and the message path (COORD:10106-10118), reach `_serve_register_frame` before the first bind. **[v3 Q2]**
A missing or wrong pair for that worker id is refused **before** any identity map, registration count or ledger row is touched.

**[v3 Q2] `ok` is not admission.** The existing execution-set check can still quarantine a socket that registered (`_serve_register`, COORD:11684-11725).
Work goes only to `_eligible()` workers, which already excludes the quarantined (COORD:9722-9723). In allocation mode `_eligible()` also
requires a confirmed boundary (3.5; **[v6 Q3]** the stage admission cutoff counts *qualified* registrations, not `_eligible()`, by the join
rule in 3.5), **and [v4 Q1b] the stripe send in `_dispatch_pending` checks the same confirmation again, on the
connection it is about to use**. So a worker gets a stripe only after: pair check, execution-set check, not quarantined, boundary confirmed
on its current connection.
The duplicate, quarantine and frozen-cohort checks stay as they are.

**Why timing does not matter, what a refusal does, why `shutdown` is the courtesy frame:** as v2 3.3. A refusal binds no id and writes no
worker row (`INSERT OR REPLACE` by worker id, COORD:2049). **[v5 G5]** A refusal drops the socket the way the duplicate path does today
(`_drop_conn` with a close intent, then `reader_threads.pop`, COORD:11646-11666): it is therefore a **fourth** reader-eviction site, and in
allocation mode its reader handle goes to `evicted_readers` like the other three (Q9 item 4).

**[v5 G1] Quarantine in allocation mode.** A connection that passes the pair check can still be quarantined by `register_worker`, for an
execution-set reason or a capability reason (`status = "quarantined" if reason`, COORD:3961-3968). It never receives `trial_boundary`
(3.5), so it is never confirmed. The trial itself goes ahead under today's admission rule, without that worker; nothing about admission
changes. At the end of the trial it gets **`shutdown`, not `trial_complete`** (3.6, end-frame rule), and the coordinator returns on the
trial result, per worker id, why it got `shutdown` (`quarantined: <reason>`). The allocation records that worker as `quarantined` with the
reason in its worker table. At `begin_trial()`, check 6 then finds a worker in the table that is not alive **and names the quarantine as
the cause** (`worker_quarantined: <reason>`), not "a worker died between trials". So a quarantine at trial 1 ends the study after trial 1,
consistent with decision 3 (no replacement) and with the cause named.

**Remaining gap (unchanged):** a worker without a token reaching a coordinator without an allocation is today's route. **[v3 Q2]** An old
coordinator decodes and ignores the new keys, so the parity of the deployed coordinator and workers stays part of the run evidence (8.2 step 6).

### 3.4 When a trial does not commit
Unchanged from v2. **DECIDED (owner, 2026-12-11 07:28 item 3): option A**, the allocation closes and the cause is named (4.5). B is not
built now.

### 3.5 The trial boundary: reserved, admissible, confirmed **[v3 Q3, new section; v4 Q1a, Q1b, Q2: rewritten from "The boundary" on]**

**What it fixes.** BETA-R1 Q3: a worker that missed `trial_complete` (3.2, first two rows) re-registers on the held socket with its old budget
spend and warm kernels. The design must make the completed trial visible after a reconnect and must not give that worker work until it
has applied the boundary.

**[v4 Q1a] What v3 got wrong.** v3 kept one boundary record that `begin_trial()` advanced only after the between-trial check, yet had
`trial_complete` carry the boundary at the end of `serve_trial`, before that check runs. Step 1's ingest and flush, one of the seven
checks, runs only after the coordinator returns (STEP1:2179, then STEP1:1397-1409), while the end frame goes out in the coordinator's
teardown (COORD:10706-10710). So when `trial_complete` was sent, the tuple it had to carry did not exist yet (VERIFY Q1a, HOLDS). v4 splits
the tuple's life into **reserved** and **admissible**.

**The boundary tuple [v4 Q1a, Q2].** Five fields: `(allocation_id, boundary_seq, run_id, trial_number, prev_run_id)`. `run_id` and
`trial_number` name the trial the boundary closes. `prev_run_id` is the `run_id` of the tuple before it. A tuple is immutable once minted:
the bytes sent on `trial_complete`, written to the record file and sent on `trial_boundary` are the same.

**The boundary table.** The allocation keeps one **admissible** tuple and at most one **reserved** tuple, each with its state and the
commit event id of its trial (`{run_id}:commit`, COORD:8695). Every change is written to the record file atomically with its sha256 (4.6).

| Step | When | What happens |
|---|---|---|
| Seq 0 | `open()` | admissible = `(allocation_id, 0, "", -1, "")`. **Pinned [v4 Q1a]:** empty `run_id` and `prev_run_id`; `trial_number` -1, the coordinator's own "no trial" value (`context.get("trial_number", -1)`, COORD:10556) |
| Reserve | in `serve_trial`, allocation mode, after `commit_trial` returns (COORD:10670) and **before** the end-frame loop (COORD:10706) | the coordinator reads back `committed`, `commit_delivery_status = done` and `commit_cleanup_status = done` from the ledger **with `get_trial` (COORD:1816-1821) [v5 N5]**; the writers of those two fields are COORD:1968-1975 and 8806; writes and reads back the per-run provenance file (Q13); then calls `allocation.reserve_boundary(...)` on the object passed in (COORD never imports `miner/allocation.py`, 2.1). The allocation mints `seq = admissible.seq + 1`, `run_id` = this run, `prev_run_id = admissible.run_id`, writes it as `reserved`, and returns it. A second reserve while one is held is refused |
| Carry | the end frame | `trial_complete` carries exactly the reserved tuple. If the reserve raises or its record write fails, the frame is `shutdown` and the cause is `boundary_reserve_failed` (3.6, 4.5) |
| Promote | `begin_trial()` | only after **all seven** checks of Q9 read back clean, the allocation marks the same reserved tuple `admissible` (no field changes), writes the record and starts the next coordinator. That coordinator sends it on `trial_boundary` |
| Void | `begin_trial()`, any check fails | the reserved tuple is marked `void`, with the failed check named. The allocation closes (option A, 3.4). No coordinator is started, so **no `trial_boundary` ever carries that tuple** |
| **[v5 N6] Unpromoted at close** | the allocation closes while a tuple is still `reserved`: the last trial ended normally and no `begin_trial()` follows, or Step 1 raised before `begin_trial()` | the close routine marks it `unpromoted_at_close`, with the trigger, and writes the record. It is a final state like `void`; it is never sent on `trial_boundary`. The close report lists it |

A worker may apply a reserved tuple on the fast path (budget reset, kernel action) and then report `repeat` for it at the next admission.
If the tuple is voided instead, the allocation closes and reaps that worker (4.2). Why that is still safe is below.

**The worker's rule, for both `trial_complete` and `trial_boundary` [v4 Q2: rewritten].** The worker keeps: its applied tuple (seq 0
tuple above at start), the list of run ids it has applied in this allocation, `resets_for_seq`, `kernel_action_seq`, and its
**admitted run**, the `admitting_run_id` of the last `trial_boundary` it acknowledged with `applied` or `repeat` (empty at start).
**Every check runs before anything changes.** A refused tuple changes no budget spend, no `_last_stripe_acct`, no kernel table and no
cache folder.

| Order | Frame names | Worker does | `outcome` |
|---|---|---|---|
| 1 | another `allocation_id` | nothing; for `trial_complete` treat as `shutdown`; for `trial_boundary` reply then exit | `refused` |
| 2 | a malformed tuple (seq not a whole number, seq > 0 with an empty `run_id`, a missing field) | as row 1 | `refused` |
| 3 | `boundary_seq` = applied seq, and the whole tuple byte-equal to the applied tuple | nothing new | `repeat` |
| 4 | `boundary_seq` = applied seq + 1, **and** `prev_run_id` = the applied tuple's `run_id`, **and** `run_id` = the worker's admitted run, **and** `run_id` is not in its applied list | **apply once:** reset the recovery budget (decision 1), clear `_last_stripe_acct`, check it is idle with no assignment, run the configured kernel action (`keep` or `per_trial`, decision 2; 6.1) and set `kernel_action_seq`, then record the applied tuple and add `run_id` to the list | `applied` |
| 5 | anything else: a skipped seq, a lower seq, the applied seq with any field different, or `applied + 1` failing any part of row 4 | nothing | `refused` |

After row 3 or 4, a `trial_boundary` also sets the admitted run to its `admitting_run_id`. `trial_complete` carries no `admitting_run_id`.

**[v4 Q2] What refuses an older or unrelated run at `applied + 1`.** v3 accepted `applied + 1` by number and allocation alone. Now three
facts must also agree. A tuple for an **older** run fails because that `run_id` is already in the applied list, or is not the run the
worker was admitted to. A tuple for an **unrelated** run (one this worker never served) fails because its `run_id` is not the admitted run,
and its `prev_run_id` does not continue the worker's chain. Only the trial the worker was admitted into, closing right after the boundary it
last applied, passes. A23 tests these two cases **apart from** a skipped seq (row 5) and an exact repeat (row 3).

**The missed-frame path still works.** A worker admitted to `R1` that missed `trial_complete` re-registers and gets
`trial_boundary(seq 1, R1, prev "", admitting R2)`. Row 4 holds: seq is 0 + 1, `prev ""` matches, `R1` is its admitted run. It applies,
then records `R2` as its admitted run. A worker that read `trial_complete` gets the same frame and answers `repeat`.

**A worker that missed a whole trial** (out of contact through trial N's admission, by reading only) has applied seq N-2 at trial N+1 and is
offered seq N: row 5, `refused`, and the study ends naming it. v3's skipped-seq rule already did this. It is fail-closed by design and
consistent with decision 3 (no replacement). Gate A24 covers it.

**[v4 Q1a] Seq-0 values, pinned.** A fresh worker starts with applied tuple `(own allocation_id, 0, "", -1, "")`, an empty applied list,
`resets_for_seq` 0, `kernel_action_seq` 0 and an empty admitted run. Trial 1's coordinator `R1` sends `trial_boundary` with the seq-0 tuple
and `admitting_run_id = R1`. Row 3 holds, so the worker answers `repeat`, then records `R1` as its admitted run. Its `boundary_ack` is:
`allocation_id` and `incarnation` its own; `boundary_seq` 0; `run_id` ""; `admitting_run_id` R1; `outcome` `repeat`; `resets_for_seq` 0;
`kernel_action` its configured policy; `kernel_action_seq` 0 (no action has run; the process is fresh, so its kernel table and cache folder
are as started); `cache_dir` the folder it started with; `state` `idle`; `current_stripe_id` ""; `pid`.

**The coordinator's rule (allocation mode only).** After the pair check, the execution-set check and the quarantine check pass, it sends
`trial_boundary` with the allocation's **admissible** tuple and `admitting_run_id` = its own run id. It never sends a reserved or void
tuple. On `boundary_ack` it checks: `allocation_id` and `incarnation` equal the table entry for the worker bound to that socket;
`boundary_seq` and `run_id` equal the admissible tuple; `admitting_run_id` is its own run; `outcome` is `applied` or `repeat`;
`resets_for_seq` is exactly 1 when seq > 0 and 0 when seq = 0; `state` is `idle` and `current_stripe_id` is empty; `kernel_action` is the
one configured for that worker; **`kernel_action_seq` equals `boundary_seq` [v4 Q1a]**. Then that connection is confirmed.

**[v4 Q1b] Confirmation belongs to the connection.** It is a field on the `WorkerConnection` object. Registration creates a new object for
every REGISTER (`WorkerConnection(...)`, COORD:3973; stored at COORD:3983), so a re-registered worker starts unconfirmed. `_drop_conn`
removes the object with the identity maps (COORD:11553-11557), so the confirmation is dropped on disconnect. A `boundary_ack` sets the field
only on the object bound to the socket it arrived on (`worker_by_sock`, COORD:11718); an ack on any other socket is logged and ignored.
**[v6 Q3] Kept across a reconnect to the same worker id (R3 `:64`).** Both checks hold whatever the transport does: a reconnect under the
same worker id is a new `WorkerConnection`, starts unconfirmed, gets its own `trial_boundary` and its own ack window, and gets no stripe
until that connection is confirmed; its end frame is chosen for that connection by the rule in 3.6, never inherited from the dropped one.
No field keyed on the worker id carries confirmation or the end-frame choice.

**[v4 Q1b] The send itself is gated.** v3 enforced confirmation only through `_eligible()`, which covers cohort selection and new claims
(COORD:9722-9723, 10257). `_dispatch_pending` does not call it. It walks every `CLAIMED` row and sends on whatever socket `fs_by_worker`
holds (COORD:12061-12094); registration fills that map before any ACK can exist (COORD:11720); a failed send leaves the key out of
`dispatched` (COORD:12095-12097), and the stripe stays `CLAIMED` until lease expiry (300 s, COORD:626; expiry at COORD:10593). So a
reconnect inside the lease got the old claim sent to it before its ACK. s333a reproduced this with the real `_dispatch_pending` and a stub
ledger (VERIFY Appendix A). **v4:** in allocation mode, `_dispatch_pending` checks `self.connections.get(wid)` right after the
`fs is None` test (COORD:12069-12071) and before the payload build and `record_assignment_threshold` (COORD:12072-12087). If that connection is
absent or not confirmed, the stripe is skipped for this pass: it stays `CLAIMED`, stays out of `dispatched`, and is sent on a later pass once
the connection is confirmed, or is reclaimed by lease expiry as today. No threshold record is written for an unsent stripe. With no
allocation the gate is not active and dispatch is unchanged. `_dispatch_pending` has one caller, in the serve loop (COORD:10552), the same
thread that registers (by reading). `_dispatch_pending` joins the declared-changed lists (Q12).

**A missing or wrong confirmation ends the study.** Any failed check, a `refused` outcome, or no `boundary_ack` from an admitted worker within
its **ack deadline** calls `fail_trial` with a new terminal class, `boundary_unconfirmed`. The cause
names the worker id, incarnation, host and pid, the expected `(boundary_seq, run_id)` and what arrived, or "no ack by <time>". Option A
then closes the allocation (3.4).

**[v5 G2] The ack deadline runs per connection.** v4 bounded the ack by "the existing admission window (COORD:417)", which is measured from
trial start and has already passed for a Defect A reconnect in the middle of a trial. v5: each connection's ack deadline starts when
`trial_boundary` is sent on **that** connection, at trial start or mid-trial alike. It is a setting (`boundary_ack_timeout`), starting value
15 s, the same as the existing unregistered-read deadline (`serve_read_deadline`, COORD:9646), because the ack needs no GPU work: an idle,
just-registered worker checks the tuple, empties its kernel table and makes a new cache folder (6.1). Its final value comes from **M7**
(8.3). The admission window (COORD:417) keeps its present role, unchanged: how long trial start waits for enough registrations. A
connection still awaiting its ack when the trial ends is handled by the end-frame rule (3.6). A24 has a mid-trial arm.
**[v5.1 R6]** The "no GPU work" argument holds for `keep`; under `per_trial` (every rig card, 6.1) the ack follows emptying the kernel
table and a `mkdir` of a new cache folder on a CT that may be under load (L-7), so 15 s is not argued there, and a card's
`boundary_ack_timeout` takes its value from M7's own repeats for that card type and kernel action (8.3), never from the 15 s start;
until M7 has run, a value too short ends the study as `boundary_unconfirmed`, named and fail-closed.

**[v6 Q3] How the stage admission cutoff and the ack window join (R3 `:66`; s349a Q3 HOLDS, probe P1).** v5.1 said the admission window
"keeps its present role" while putting confirmation inside `_eligible()`. The window does not count registrations; it tests
`len(_eligible())` (COORD:10257, 10270), so with v5.1's change it would count confirmations: a required worker registering at 175 s with its
ack due by 190 s is aborted at 180 s as `worker_admission_timeout` (s349a P1). v6 joins the two clocks, in allocation mode only, while a
stage is unassigned (the admission phase, COORD:10261-10301); with no allocation the admission code is unchanged.

- **Two counts.** *Qualified* = bound connections that passed the pair check, the execution-set check and the quarantine check, and on
  which `trial_boundary` was sent without error (today's `_eligible()` plus "boundary sent"). *Confirmed* = qualified connections whose
  `boundary_ack` was accepted (3.5). `_eligible()` in allocation mode returns the confirmed set.
- **The stage cutoff applies to qualified registrations.** The test at COORD:10270 compares the **qualified** count with
  `expected_workers`. If the cutoff (`worker_admission_timeout`, COORD:417) passes with fewer qualified than expected, the trial ends as
  today with `worker_admission_timeout`. A registration that qualifies after the cutoff does not count toward it.
- **Each qualified registration gets its own bounded confirmation window,** from the `trial_boundary` send on that connection, of
  `boundary_ack_timeout` (above). The window is not cut short by the stage cutoff. So the stage's admission phase ends at the latest at
  cutoff + `boundary_ack_timeout` (180 s + 15 s at the starting values).
  > **Dated note [s407a Q2b, 2026-12-16]** (U-34 fix round 3; Beta X-U34B-CODE R1 Q2b, verified REAL in
  > `VERIFY_BETA_s405a.md`). The sentence above is not true of the code and is not a bound. The window runs from the send, and a
  > serve pass held past the cutoff sends later than the REGISTER's arrival stamp (G2), so a window ends after
  > cutoff + `boundary_ack_timeout` by the send delay (measured: REGISTER 179.5 s, send 182 s, ack accepted at 196 s). An expired
  > window may also be deferred by up to `expiry_max_deferred_passes` serve passes (G1), which are counted in passes, not time.
  > No number in seconds bounds the admission phase. The code's figure is renamed `admission_end_if_sent_by_cutoff_s()` (it was
  > `admission_bound_s()`), and is reported, not enforced. Which acks are accepted is unchanged.
- **Cohort selection and dispatch stay gated on confirmation.** The stage is assigned and the cohort chosen only from the confirmed set
  (COORD:10257 onward reads `_eligible()`); the send gate in `_dispatch_pending` (above) is unchanged. A qualified but unconfirmed
  connection holds its place in the count; it never holds a stripe.
- **Which cause wins.** Each event is offered with the monotonic time it happened; the earliest wins, as in the primary-cause rule (4.2,
  [v5 N3]); on an equal time the order below decides.
  1. A `refused` or wrong ack: `boundary_unconfirmed` at once, naming the worker, as in 3.5.
  2. An ack window that expires (below for what "expires" means): `boundary_unconfirmed` (`no ack by <time>`), **even after the stage
     cutoff**: the worker registered in time, so the missing ack is the cause, not admission.
  3. The connection drops, or the `trial_boundary` send fails, before the ack: the connection leaves both counts (`_drop_conn` as today;
     its reader goes to `evicted_readers`, Q9 item 4). Its record names `dropped awaiting boundary_ack` or `trial_boundary_send_failed`
     with the error. **Before** the cutoff this is not terminal: the worker may reconnect (Defect A) and qualify again with a new
     connection and a new window. **After** the cutoff, if the qualified count is now below `expected_workers`, the trial ends with
     `worker_admission_timeout`, and the reason names the lost connection and its cause, so it is not read as "never registered".
  4. The cutoff passes with fewer qualified than expected: `worker_admission_timeout`, as today; in allocation mode its reason also lists
     every connection lost while awaiting its ack in this stage (row 3).
- **Monotonic deadlines (R3 `:68`).** In allocation mode the stage cutoff and every ack window are measured on `time.perf_counter()`, the
  monotonic clock the reader already stamps on each frame at arrival (`FRAME_ARRIVAL_ATTR`, COORD:477, set at COORD:6059-6060). The
  stage start is armed at the same place as today (COORD:10267-10269) with a second, monotonic value beside the wall-clock one; wall time
  (`now`, COORD:9775) stays for records and reasons. With no allocation the stage clock stays `time.time()` as today.
- **A failed `trial_boundary` send** is a transport loss on that connection: row 3 above. It is never retried on the same connection.
- **An ack dequeued after its deadline.** Decided by the frame's arrival stamp, not by when the serve loop gets to it: an ack whose
  `FRAME_ARRIVAL_ATTR` is at or before the connection's deadline is checked as normal; one that arrived later, or carries no stamp, is
  refused as late (`boundary_unconfirmed: ack arrived <t> after deadline <d>`). An ack for a connection already dropped, or after the
  trial's terminal state is set, is logged and ignored. So that an in-time ack still in the queue is not overtaken, an expiry is declared
  only on a serve pass whose inbound drain ended `empty` (COORD:10026-10027); a pass that ended on its drain budget defers the expiry by one
  pass, and the existing inbound saturation budget bounds that.
- **M7 records** every window's outcome, not only successes: send time, arrival stamp, dequeue time, latency, and the outcome
  (`accepted`, `refused`, `expired`, `late`, `dropped`, `send_failed`), in the trial's own record (4.6). M7 is named in the one-card
  steps that set `boundary_ack_timeout` (8.2 steps 7 and 9a).
- **Mid-trial reconnect** (after the stage is assigned): no stage cutoff applies; only the connection's own ack window, rows 1-3 (A24's
  200 s arm, kept). A reconnect during a later stage's admission phase is a registration under that stage's cutoff and follows the rule
  above.

**Why the budget restart stays safe (decision 1) [v4 Q1a, Q2: rewritten].** A reset happens at most once per `boundary_seq` per process
(`resets_for_seq`), only for the worker's own allocation, and only for a tuple that row 4 accepts: the next seq, continuing the worker's own
chain, closing the very trial it was admitted into. A coordinator mints that tuple only after the trial's commit, delivery and clean-up read
back done and its per-run provenance is written: that is "after each completed trial", decision 1's own condition. The seven checks then
decide whether a **next trial** starts; they do not decide whether the trial just ended was completed. If a check fails, the reserved tuple
is voided and the allocation closes and reaps the worker. An orphan of another allocation, a refused duplicate, a repeated, older or
unrelated run, and a skipped or unknown seq never reset it. **[v5]** This reading of "completed" (commit, delivery, clean-up and per-run
provenance read back done, **before** Step 1's ingest and checkpoint) is the lead's, following Beta R2 Q1. It is put to the owner as
question B (`OWNER_QUESTIONS_v5.md`); the design keeps it until he answers.

**What bounds an orphan.** Three things, depending on where it is. (a) In recovery: the remaining budget, which a reset never grows past
180 s (Defect A section 14, DEFA:169-171; A8). (b) **[v4 Q2]** Registered and waiting with no answer, which costs no budget (3.1): the idle
limit (A11), not the budget. A23's orphan bound therefore includes A11's registered-wait case. (c) Refused with the courtesy `shutdown`
lost: its budget, as in v3. Gates A23 and A11 drive every one of these (8.1).

### 3.6 Which end frame **[v3 Q3, new section; v4 Q1a, Q5c: order and two rows added]**

**[v4 Q5c] The order in allocation mode.** Today the end frame goes out in teardown (COORD:10706-10710) and the provenance file is written
after teardown, best effort (COORD:10797-10799; `except OSError` returns `None`, COORD:10834-10836). So in v3 a failed per-run write could
not "fail the trial": `trial_complete` was already out and the trial already `committed` (VERIFY Q5c, HOLDS). v4 fixes the order, in
allocation mode only:

1. `commit_trial` (COORD:10670).
2. Read back the commit state from the ledger (delivery and clean-up `done`).
3. Build the provenance record and write `threshold_provenance_<run_id>.json` atomically (temp file, fsync, rename); read it back and take
   the sha256 of the bytes on disk (Q13). **[v5 G7]** In allocation mode "not written" is a failure: the writer returns `None` with no error
   when `config.staging_dir` is empty (COORD:10825-10827), and in allocation mode that `None` is `provenance_write_failed`, not a skip.
   `open()` also refuses an allocation whose staging folder is not set (cause `OPEN_FAILED: no staging_dir`), so the case should never
   reach a trial. **[v5.1 R5]** `open()` decides "not set" by calling `resolve_coordinator_staging_dir(staging_dir, miner_output_dir)`
   (COORD:12181-12206) with the same two inputs `run_trial_miner` passes it (COORD:12589), never by reading Step 1's raw
   `coordinator.staging_dir` (STEP1:2209), so the legal alias case where only `miner_output_dir` is set (the resolver's rule 2) opens, and
   only the resolver's own refusal (rules 3 and 4) becomes `OPEN_FAILED: no staging_dir`, naming the resolver's reason.
   **[v5 B1]** The per-run file is written with `sort_keys=True` and `allow_nan=False`; a non-finite value is a write failure.
   **[v5.1 R1]** The per-run writer turns `OSError`, `ValueError` (what `allow_nan=False` raises on a NaN or an infinity) and `TypeError`
   (a value `json.dumps` cannot encode) alike into `provenance_write_failed` with the exception named, where today's writer catches only
   `OSError` (COORD:10834), and A22 gets an arm that injects a NaN threshold and asserts that cause, the `shutdown` frame and the kept
   ledger commit. **[v6 Q1]** Both arms are rows of A22's table (8.1), not only text here: the NaN arm (`ValueError`) and a new
   non-serializable arm (`TypeError`: a value `json.dumps` cannot encode, e.g. a `set`, placed in the provenance record). Each asserts
   `provenance_write_failed` with the exception named, the ledger commit kept, the `shutdown` frame, and zero candidates at Step 1 ingress.
4. Reserve the boundary tuple (3.5).
5. Choose the end frame from steps 2-4 (table below) and send it in the existing teardown loop (COORD:10706), **per connection by the
   end-frame rule below [v5 G1, G2]**.

**[v5 G1, G2] The end-frame rule, per connection.** Today the loop sends the same frame to every entry of `fs_by_worker` (COORD:10706-10710).
In allocation mode, `trial_complete` goes only to a connection whose boundary is **confirmed** on this trial (3.5). Every other bound
connection gets `shutdown`: one that was quarantined (`quarantined: <reason>`, 3.3) and one still awaiting its ack (`unconfirmed at trial
end`). The trial result carries, per worker id, the frame sent and that reason, so check 6 of the next `begin_trial()` names the cause
(4.5) rather than "a worker died between trials". With no allocation the loop is unchanged.

Whether `threshold_provenance()` (COORD:10797) gives the same record when called before teardown as after it is UNVERIFIED; the build
checks it and stops to report if not. With no allocation, the order and the best-effort write stay exactly as today.

| What the ledger, the commit event and steps 3-4 show | Frame | Then |
|---|---|---|
| `committed`, `commit_delivery_status = done`, `commit_cleanup_status = done`, all read back; per-run provenance written and read back; tuple reserved | `trial_complete` carrying the reserved tuple, **to confirmed connections only; `shutdown` to the rest [v5 G1]** | the between-trial check (Q9) decides whether the tuple becomes admissible and trial 2 starts |
| `committed`, delivery `failed` | **`shutdown`** | the study ends; the ledger state and the delivery event's error are kept (4.5) |
| `committed`, delivery done, clean-up not `done` (or it raised) | **`shutdown`** | the study ends; the clean-up status and the exception are kept |
| **[v4 Q5c]** `committed`, delivery and clean-up done, per-run provenance write or read-back failed | **`shutdown`** | the study ends with cause `provenance_write_failed`; **the ledger commit is kept**; no tuple is reserved |
| **[v4 Q1a]** all of the above done, the reserve raised or its record write failed | **`shutdown`** | the study ends with cause `boundary_reserve_failed`; the ledger commit and the per-run file are kept |
| `aborted`, or anything else | `shutdown`, as today | the study ends |

The ledger marks `committed` before delivery (COORD:8705-8710), and a failing sink returns an event with `delivery = failed` and keeps the
reservations (COORD:8718-8738). Both are kept as they are. A peer that cannot read the `shutdown` frame is closed and reaped by the
allocation (4.2). A22 asserts the frame sent in every arm. **[v4]** Beta R2 Q1 agreed the table for the listed commit outcomes; the two new
rows keep the original delivery or clean-up cause and the recorded ledger state, as asked.

## 4. Cancel and reaping

### 4.1 Cancel **[v3 Q6: rewritten]**
- **Request:** a small file in the allocation's record folder that names the `allocation_id`, or SIGTERM to the Step 1 process. The file
  is the main route, because WATCHER waits only 1 s between SIGTERM and SIGKILL (`agents/watcher_agent.py:3771-3780`). The SIGTERM handler
  only sets a `threading.Event`; it does no work itself. **[v5 N8]** Step 1 installs no SIGTERM handler today (no `signal.signal` in STEP1,
  BAYES or `window_optimizer.py`; grep at `73e0f5d`), so today SIGTERM ends Step 1. The handler is installed by `open()` only, keeping the
  previous handler, and `close()` restores that previous handler as its last step. With no allocation open, SIGTERM behaves as today.
  Python installs signal handlers only from the main thread; if `open()` runs on another thread the handler is not installed, the record
  says so, and the cancel file stays the route.
- **Who sees it: the allocation's cancel observer**, a thread started first in `open()`, before the socket is bound and before any worker
  starts. It polls the file and waits on the event, with a period that is a setting (starting value 0.5 s; final value after M6).
- **What it does, without the serve thread [v4 Q3b: order changed]:** (1) sets the allocation's cancel flag, in memory, under the
  allocation lock; (2) calls the single close transition (4.2), which **starts the reaper thread at once**; (3) only then writes
  `CANCEL_SEEN` with the time to the record file **[v6 Q4a] by handing it to the record writer (4.2), never writing it on the observer
  or the reaper thread**. A write that fails or raises is recorded as a reap error (`cancel_seen_write_failed`,
  with the error) and cannot stop or delay the reap. v3 wrote first (v3 4.1, steps 1-3); that atomic write (temp file, fsync, rename) can
  block on fsync or raise before the flag is set (VERIFY Q3b, HOLDS). M6 now measures request to reaper start with no disk write inside.
  The observer does not wait for the serve thread, the abort, a sink call, `Future.result()` or an executor drain.
- **The serve loop** still sees the flag beside its other terminal tests and calls `fail_trial` with the terminal class `cancelled`, as in
  v2. It is now the slower of two paths, not the only one. **The coordinator stays the only authority for the trial's terminal state**: the
  reaper never writes a trial row.
- **Why v2 was not enough:** v2 routed cancel only through the serve loop (v2 4.1) and listed "flag, then `close()`" (v2 4.4). A sink call
  inside commit delivery (COORD:8718-8738) or the wait in `fail_trial` (`submit_abort(...).result()`, COORD:8832) can hold that loop before
  its next flag check, with the GPUs still busy (BETA-R1 Q6).
- **Who may ask, and how long the asker may wait, is Q3. It is parked (B104) and not designed here.**

### 4.2 Closing (one transition, one routine for every exit path, run on the reaper thread) **[v4 Q3: transition, starts and deadline added]**

**[v4 Q3] One close transition.** `begin_close(trigger)` is the only way into closing. It runs under the allocation lock. The cancel
observer, the partial-open error path in `open()` and STEP1's `finally` (`close()`) all call it. The first call sets the state to
`CLOSING` in memory, records its trigger first, and starts the one reaper thread. A later call adds its trigger to the list and joins the
same reaper. It never starts a second one. The primary cause rule below is unchanged.

**[v5 G4] What the allocation lock covers.** The lock is held only to read or change the allocation's state and its tables (state,
triggers, start table, worker table, boundary table, socket registry). Every join and every wait happens **outside** it: a caller of
`begin_close` releases the lock before it joins the reaper; the reaper releases it before it waits on a start call, a helper thread, a
subprocess or a grace period; the starter releases it before it dispatches and takes it again only to update its row on return. So an
in-flight start can always record its outcome, and no close can wait on a thread that waits on the lock.
**[v6 Q4a]** No file I/O happens under the lock, anywhere in the allocation: a record write takes a snapshot of the tables under the lock,
releases it, and only then writes. So a record write stalled on storage (the reserve's write in 3.5 included) can never hold up
`begin_close`. **[v6 Q4b]** The one exception to "state and tables only" is the accept fence below: a non-blocking `accept()` and the
registry insert, which never wait.

**[v6 Q4a] The record writer (R3 `:72`; s349a Q4a HOLDS, probe P2).** Every write of the allocation record file (state changes,
`CANCEL_SEEN`, start resolutions, tuple states, the close report) goes through one record-writer thread per allocation, which writes
snapshots in the order they were queued (temp file, fsync, rename, 4.6). The observer, the reaper and the starter only queue a snapshot;
none of them waits for a write on the path to listener shutdown, socket close, SIGTERM, SIGKILL or the process checks. Only two callers
ever wait on the writer, each with a bound: the reserve in 3.5 (its read-back decides `boundary_reserve_failed`; it is not on a close
path) and the reaper at step 6, for the close report, with the time left of the total reaper deadline. If the close report is not written
and read back by then, the close outcome is returned to Step 1 in memory with `close_report: UNAVAILABLE: record storage stalled since
<time>` and no sha256; the study's error carries it, and it never reads clean. A queued write that completes later is recorded by the
next `open()`'s sweep in the dated addendum (4.2, [v5.1 R3]), not silently.

**[v4 Q3a] Starts in progress.** A start can be in flight when a cancel lands: the launch has begun but has not yet returned a pid or an
ACK. Today's rig launch shows the gap: the remote worker is started with `nohup ... &`, the dispatch shell sleeps the settle time, and only
then prints the pid (`scripts/launch_fleet_manual.sh:399-412`); the whole ssh call runs in the background (`:413-414`). A local start has the
same gap until the spawn call returns. v3 reaped only "what started" (v3 4.4), so such a worker could be alive after a clean-looking close
report (VERIFY Q3a, HOLDS). v4:

- **Register before dispatch.** The starter takes the allocation lock, checks the state is `OPEN`, and adds a `starting` row to the start
  table (worker id, incarnation, host, slot, start id, time). Then it releases the lock and dispatches. If the state is `CLOSING`, it does not
  dispatch. So every start is either refused or visible to the reaper.
- **On return.** The row becomes `started` (pid and process start time for a local worker; the ACK's pid for a rig worker) or `start_failed`
  (with the error, or "no response").
- **Resolve before the close report.** For each row still `starting`, the reaper waits for the start call, up to a start-resolution deadline
  (a setting, inside the total deadline below; for a rig it must cover the ssh connect timeout and the settle time,
  `launch_fleet_manual.sh:393,405`). A late pid or ACK: reaped like any started worker. **[v5 B2: the rest of this item replaces v4's
  rule.]** What the start call's own ending says decides the resolution, not a search alone:

  | How the start call ended | Resolution |
  |---|---|
  | It **returned** with one of the remote script's own **pre-`nohup`** failure codes: `RC_REMOTE_MKDIR` 11 and `RC_REMOTE_CD` 12 (`launch_fleet_manual.sh:235-236`, used at `:394-395`) or `RC_REMOTE_CACHE_NOT_FRESH` 14 (`:187`, raised by the cache preparation that runs before `mkdir`, `:195-200`, prefixed at `:394`). For a local start: the spawn call raised, so no process exists | `NEVER_STARTED`. The token search still runs as a check; if it finds a worker anyway, that worker is reaped and the start reads `REAPED` |
  | It **returned** with any other status: 0 (pid printed), `RC_REMOTE_WORKER_EXITED_ZERO` 13 (`:237`), the worker's own exit status from the settle check (`:405-411`), or `RC_REMOTE_CACHE_ENV_MISMATCH` 15 (`:188`, after `nohup`; the script sends `kill` but does not wait, `:212-216`) | the worker **was started**. Resolved like any started worker: token search, reap, then `REAPED`, `STILL_HELD` or `UNAVAILABLE` |
  | It is **still running** at the start-resolution deadline, or it ended by a **local** timeout or kill, or by ssh's own transport status 255 (which the launcher keeps apart from its remote codes, `:231-234`) | **`UNAVAILABLE: start unresolved by <time>`**, whatever a token search finds. A worker the search does find is still reaped, but the resolution stays `UNAVAILABLE`, because the remote shell may still reach `nohup` after the search: `ssh -n` gives the remote side no tty, so killing the local client does not stop the remote shell |

  **[v6 Q2a] What the resolution reads (R3 `:56`).** The absence of a `[dispatch]` line is evidence only inside a **complete per-start
  transcript**: the start call's returned status, and its stdout and stderr captured **as two separate streams** (today both go to one
  dispatch log, `> "$DISPATCH_LOG" 2>&1`, `launch_fleet_manual.sh:413`), each read to end of file, with the dispatch process reaped and
  its status read. A transcript that is incomplete (a stream not read to EOF, a read error, the call killed or timed out) or a lost
  transport (ssh 255) leaves the start `UNAVAILABLE`, whatever the status says. **The status collision:** the settle path forwards the
  worker's own exit status and writes its marker, `[dispatch] worker failed during dispatch: exited <rc>`, to **stderr**
  (`launch_fleet_manual.sh:405-410`), so a worker that exits 14 during settle and a pre-launch cache refusal (`RC_REMOTE_CACHE_NOT_FRESH`,
  `:187`, whose refusal line `[cache] REFUSE reason=...` also goes to stderr, `:196`) return the same 14. So `NEVER_STARTED` needs all of:
  status 11, 12 or 14; a complete transcript; no `[dispatch]` line in **either** stream; and, for 14, the `[cache] REFUSE` line present.
  Otherwise the start was started (row 2) or is `UNAVAILABLE` (row 3). A **local** start reads `NEVER_STARTED` only when the spawn call
  itself raised before a child process existed; once a pid was returned, the worker was started, whatever it did next. Tests: the
  14-from-the-child collision (marker on stderr only) beside the pre-launch 11, 12 and 14 (A21 (f)).

  **How the token search matches** (local `/proc`, or the rig starter's remote command): the process's `/proc/<pid>/cmdline` is split on
  NUL into argv tokens, and it matches only if the token after `--allocation-id` equals this allocation id **exactly**, the token after
  `--incarnation` equals the incarnation exactly, each flag appears exactly once, and one argv token ends in `miner/range_miner_worker.py`.
  No substring or prefix match. This is the rule Gate 12's cache join already uses for `--run-nonce` (`scripts/gate12_cache_join_gate.py:19-33`,
  "adjacent tokens, no substring or prefix match"). **[v5.1 R2]** Because v5 applies the rule as a **scan** of every process, not to one
  known pid as Gate 12 does, the token ending in `miner/range_miner_worker.py` must be **argv[1]**, directly after the interpreter (both
  launch lines put it there, `launch_fleet_manual.sh:347, 399`, and the local starter does the same), and the scan excludes its own pid and
  every ancestor of it, so neither the search helper nor a `timeout`/`nice` wrapper carrying the same tokens is matched or signalled; A21
  (f) gets an arm with a decoy process carrying the same id, incarnation and path tokens at another position, which must survive the reap. **Code collision:** the settle check passes the worker's own exit status through
  (`:407-410`), so a worker that exited 11, 12 or 14 would look like a pre-`nohup` code. Today the worker exits 0 from `main` (WORKER:3079),
  1 from `SystemExit` with a message (WORKER:3062), 2 from argparse, or 128+n by signal, so the codes do not collide (by reading). The rig
  starter still requires, for `NEVER_STARTED`, that its dispatch log also has **no** `[dispatch]` line (`:408`, `:412`): either line means
  `nohup` ran. The dispatch shell itself (`bash -c '<script>'`) carries the id only inside one long
  token, so it never matches and is never the process signalled. Host unreachable: `UNAVAILABLE`.
  **[v6 Q2b] The match, tightened (R3 `:58`).** (i) Flag/value pairs are exact tokens on the NUL-split argv (as above). (ii) argv[1] is
  matched by its **resolved path** (`realpath` of the token against the process's own `/proc/<pid>/cwd`) equal to the resolved worker path
  the starter launched, or, where the remote root differs, by its **last two path components** being exactly `miner` and
  `range_miner_worker.py`; never by a suffix of the string. (iii) The remote helper keeps NUL boundaries: it returns each process's raw
  `/proc/<pid>/cmdline` and `/proc/<pid>/stat` start time base64-encoded, one section per read with that read's own status, the way the
  cache join's probe does (`scripts/gate12_cache_join_gate.py:48-61`, split and matched at `:90-99`); never `ps` text. (iv) **A failed or
  unreadable probe is not an empty match set.** A transport status other than 0, a section whose read status is non-zero, an encoder
  failure or a truncated reply makes that host's search `UNAVAILABLE` (the cache join's own handling, `:191-216`); only a complete probe
  with zero matches is "none found". (v) **Before signalling,** on both hosts (local and rig), the pid's start time and cmdline are read
  again and must equal the first read; otherwise nothing is signalled and the process is recorded as not matched (a reused pid). Tests:
  a **reused pid** (the matched process exits and a new one takes the pid before the signal), an **incomplete probe** (helper cut off
  mid-reply: `UNAVAILABLE`, not "none found"), beside R2's argv decoy (A21 (f)).
- **One resolution per start** in the close report: `REAPED`, `NEVER_STARTED`, `STILL_HELD` or `UNAVAILABLE`. The report is never written
  while a start is unresolved, and it never reads clean with a start `STILL_HELD` or `UNAVAILABLE`.
  **[v5.1 R3]** After the report, a start call that returns late writes its ending (status or pid, and time) into a dated addendum beside the
  closed record, never into the close report itself, and the next `open()`'s orphan sweep (A12, which gets this arm) re-runs the token search,
  locally or by the rig starter's remote command, for every start an earlier closed record left `UNAVAILABLE`, reaps any worker it finds and
  records that in the same addendum with its sha256 in the new allocation's record; meanwhile such a late worker cannot join another
  allocation (the pair check refuses another allocation id, 3.3), so its cost is GPU contention on that card until it is reaped or its
  own release wait or Defect A budget ends it.
  **[v6 Q2c] Late starts, after the report (R3 `:60`).** The addendum stays beside the immutable close report. (i) An **empty sweep does
  not resolve** a start: the next `open()`'s sweep may run before a delayed remote shell reaches `nohup`, so a start left `UNAVAILABLE`
  stays `UNAVAILABLE` after a sweep that finds nothing; the addendum records the sweep and its time. (ii) **A late success** (the start call
  returns with a pid or an ACK while its owner, the closed allocation's starter in this Step 1 process, can still observe it) triggers a
  **targeted** verification and reap of that pid on that host, by the match above, recorded in the addendum. (iii) **The slot carries the
  disposition.** A later `open()` (this process or another) that needs that host and device while a start there is still unresolved
  takes it into its admission decision: it does not start a worker on that slot, and refuses with `OPEN_FAILED: slot <host:gpu> has an
  unresolved start <start id> of allocation <id>`, named, fail-closed (option A). The slot clears only when the start resolves (its own
  late return, or a targeted reap of its worker). Clearing such a slot without a person is part of recovery from study-ending causes, row
  B148, a later build; not designed here. A12 gets the arm (8.1).

**[v4 Q3b] One total reaper deadline.** A setting, no number yet (M4 sets it). It covers every courtesy send and every remote command the
reaper makes. Each runs on a short-lived helper thread, or as a subprocess with its timeout set to the time left; the reaper joins it with
the time left and never waits beyond the deadline. A socket send timeout alone is not enough: `send_msg` takes the socket's send lock with a
plain blocking `with self._send_lock:` (WORKER:1616-1620) before any socket timeout applies, and the coordinator uses the same class
(`MinerFramedSocket`, COORD:9878). So a send can wait on that lock with no bound, and sends made one after another add up. (VERIFY left this
point UNVERIFIED because `send_msg` was not located; it is located now.) When the deadline passes, an unfinished send is
`SHUTDOWN_NOT_DELIVERED` and an unfinished remote command leaves that worker or start `UNAVAILABLE: no confirmation by <time>`. Then the
close report is written.

**The steps.**
1. Refuse new trials and new starts (the state is already `CLOSING`). Write the record file as `CLOSING`, with the triggers. **[v4 Q3b]** A
   failed write is a reap error; the reap goes on. **[v6 Q4a]** The `CLOSING` write is **queued** to the record writer (above) and the
   reaper goes straight to step 2. A write that blocks is no different from one that fails: steps 2-5 run regardless, and only step 6
   waits on storage, with the time left.
2. **[v3 Q6; v4 Q3b; v5 G3: order fixed]** Stop the listener and every accepted socket, in this order:
   - (a) **The registry is closed** (the state is already `CLOSING`). In allocation mode the coordinator adds each socket it accepts on the
     allocation's listener to the registry (at the accept, COORD:9874-9880) **under the allocation lock**, and removes it when it drops it.
     An add made while the state is `CLOSING` is refused: the coordinator shuts down and closes that socket at once and does not use it. So
     no socket the serve loop accepts after this point can escape the reap.
     **[v6 Q4b] The accept fence (R3 `:74`; s349a Q4b HOLDS, probe P3).** v5.1's add came *after* `accept()` returned (COORD:9874, then
     :9877-9904), so a serve loop paused between the two held a socket in a local variable that the reaper could not see: the reaper
     drained an empty queue, closed the listener and an empty registry, and the socket stayed open past the close report (s349a P3). v6,
     allocation mode only: the allocation's listener is non-blocking, and the serve loop runs `select` (COORD:9868-9869) **outside** any
     lock, as today. When `select` reports readable, the serve loop takes the allocation lock, checks the state is `OPEN`, calls `accept()`
     once (non-blocking; `BlockingIOError` gives no socket, as the existing `except` does, COORD:9875-9876), inserts the accepted socket
     into the registry, and releases the lock. If the state is `CLOSING` it does not call `accept()` at all and leaves the queue to the
     reaper. The `MinerFramedSocket` wrap, the per-connection maps, the reader start (COORD:9877-9904) and all I/O and joins happen after
     the lock is released, and the wrap first sets the accepted socket's blocking mode explicitly to what today's blocking listener gives
     (Python documents an accepted socket's mode after a non-blocking listener as platform-dependent; UNVERIFIED on VM101 until the build
     asserts it). The critical section holds one non-blocking system call and one dict insert, and never waits. So every socket
     the serve loop accepts is in the registry before the reaper can begin its drain, and the serve loop accepts nothing once the state is
     `CLOSING`: the reaper's inventory (the registry plus what it drains itself) is every accepted socket. A socket leaves the inventory
     only after it has been shut down and closed by whoever drops it (`_drop_conn`, or the reaper), or after a handoff that the registry
     records; there is no untracked handoff in this design. The reaper takes the lock with the time left of the total deadline; if it cannot,
     it records `UNAVAILABLE: accept fence not acquired by <time>`, goes on with steps 3-6, and the close report does not read clean.
     With no allocation, the accept path is today's.
   - (b) **Drain the listener's queue before closing it.** The reaper sets the listener non-blocking and calls `accept` until it raises
     `BlockingIOError` (EAGAIN), or until the total deadline. Each socket it accepts is its own; it is offered the courtesy `shutdown` frame
     on a helper thread (under the total deadline), then shut down and closed. A frame not sent in time is `SHUTDOWN_NOT_DELIVERED`, never
     retried. The serve loop may still be in `select` on the same listener; if it wins a connection, that socket goes through the add in (a)
     and is closed at once; if the listener is non-blocking when the serve loop calls `accept` and nothing is queued, the `OSError` is
     already caught there and gives no socket (`except (socket.timeout, OSError)`, COORD:9875-9876). Each queued connection is therefore
     taken by exactly one of the two, and closed either way. **[v6 Q4b]** With the accept fence, the serve loop does not accept once the
     state is `CLOSING` (it can no longer "win" a connection after that point), and a socket it accepted before is already in the registry,
     so it is closed by (d), not later by the serve loop.
   - (c) **Then** `shutdown(SHUT_RDWR)` and close the listener. A connection that arrives between the last `accept` and the close is reset by
     the operating system; v5 relies on nothing more than that the peer sees a failed connection (transport loss, then Defect A recovery
     against a closed port, ended by its budget or by step 3's reap). **[v5.1 R4]** After this close, the serve loop's `select` on the
     closed listener raises `ValueError` at once (fileno -1, caught at COORD:9870), so the loop would lose the `poll` wait it set at
     COORD:9655 and spin; in allocation mode that `except` branch therefore sleeps `poll` when the allocation state is `CLOSING`, keeping
     today's pass rate until the loop sees the cancel or the trial ends (no fd-reuse hazard, as the closed object's fileno stays -1), and
     with no allocation the branch is unchanged.
     **[v6 Q4b] Beta's preference taken (R3 `:76`): the serve loop leaves the accept/poll path on `CLOSING`.** In allocation mode the serve
     loop reads the allocation state at the top of each pass, beside its other terminal tests (4.1). On `CLOSING` it stops calling `select`
     and `accept` on the listener and takes the coordinator's existing terminal path, `fail_trial`, with the **original cause**: the first
     trigger recorded by `begin_close` (`cancelled` for a cancel; otherwise the trigger's own name), not a new cause of its own. The
     primary-cause rule (below) is unchanged. R4's sleeping `poll` stays only as the **fallback** for a pass that still reaches the
     `except` branch before the loop leaves (for example, `select` already in progress when the listener closed), so the loop never spins.
   - (d) **Close every socket in the registry** with `shutdown(SHUT_RDWR)` then close, without sending on it. This lets cancel close a
     silent accepted socket by itself: the 15 s unregistered-read deadline (`serve_read_deadline`, COORD:9646) is applied only inside the
     serve loop (COORD:10205-10227), so cancel cannot rely on it (VERIFY Q3, HOLDS). A `shutdown` from another thread wakes a reader blocked
     in `recv`; the coordinator already relies on that (COORD:11607-11611).
   Only the sockets the reaper accepted in (b), which no other thread has used, get a courtesy frame from the reaper. **[v5 N2]** So the
   reaper never waits on another thread's send lock (WORKER:1616-1620): its only possible send wait is a peer that does not read, which the
   helper thread and the total deadline bound.
3. SIGTERM the allocation's processes by token (and, for local workers, pid plus start time). Wait the grace period. SIGKILL what is left.
   **[v4 Q3a]** Resolve every `starting` row as above.
4. Check each process is gone. Report per worker `RELEASED`, `STILL_HELD` or `UNAVAILABLE`. An unreachable rig is `UNAVAILABLE`, never clean.
   **[v3 Q6]** Peer confirmation has its own deadline (a setting, inside the total deadline); when it passes, the worker reads
   `UNAVAILABLE: no confirmation by <time>`.
5. **[v3 Q6]** Report these as **separate observed facts**, never one "clean" flag: listener closed (time); each worker's exit (time, exit code
   or signal, or `NOT RECORDED`); **each start's resolution [v4 Q3a]**; staging release (held reservations by run id, read from the ledger,
   or `STILL_HELD`); orphan fetch threads and reader threads still alive, **including evicted readers (Q9 item 4) [v4 Q5b]** (count). A
   matching owner (pid plus start time) is preserved; an unreadable identity or an unreachable peer stays unresolved, never guessed.
6. Write the close report with the sha256 of each log it names, **the primary cause (4.5)** and the reap errors (4.6). **[v6 Q4a]**
   Queued to the record writer; the reaper waits for its read-back with the time left, and a report not on disk by then is
   `UNAVAILABLE: record storage stalled since <time>` (above).

**Primary cause kept.** The close report has one `primary_cause` field, set once, by the first of: the trial's own terminal record, the
commit delivery or clean-up failure, **the per-run provenance write failure, the boundary reservation failure, a between-trial check that
voided the reserved tuple [v4 Q1a, Q5c]**, the boundary failure, the dead worker, the cancel, the open failure. **[v5 N3] "First" means
first in time, not first in this list:** each cause is offered to the allocation under its lock with the time it was observed, and the
field is set by the earliest offer and never overwritten. The list names the kinds of cause; it is not a priority order. So a cancel
whose flag was set before a lease-expiry loss was written by a stuck serve loop stays the primary cause, and the loss is kept as a later
cause. A reap failure goes into
`reap_errors` and never replaces it. The exception that ends the study is the primary one; a reap exception is attached to it as context,
never raised in its place (the same pattern as the provenance path today, COORD:10661-10667).

**The reap does not wait for a stuck abort.** `fail_trial` waits on the abort with no limit (COORD:8832); the teardown waits on two executors
with no limit (COORD:10733-10738). The reaper thread runs regardless. The staging space is then reported as `STILL_HELD`, not freed
(BETA-R1 Q6 agrees).

**Local workers** start in Step 1's process group, so WATCHER's group kill reaches them too (unchanged from v2).

### 4.3 Bounds. Numbers come only from code or a record; otherwise the measurement is named

| Step | Bound | Source, or measurement |
|---|---|---|
| **[v3 Q6] Cancel request to reaper start** | observer period; **[v4 Q3b] no record write inside it** (the write comes after); **no enforced number yet** | **M6**. Does not depend on the serve thread |
| **[v6 Q4a] Reaper start to listener closed, sockets closed and SIGTERM sent** | no record write on this path (queued to the record writer, 4.2); the accept fence's critical section is one non-blocking `accept()` and one insert | **M6** (extended below). Independent of record storage |
| **[v6 Q4a] Close report on disk** | the time left of the total reaper deadline; otherwise `UNAVAILABLE: record storage stalled since <time>` | **M4** |
| **[v6 Q3] Stage admission phase, allocation mode** | qualified registrations by the stage cutoff (`worker_admission_timeout`, 180 s, COORD:417), then each one's own ack window: at most cutoff + `boundary_ack_timeout`; monotonic. **[s407a Q2b, 2026-12-16] Not a bound: see the dated note in 3.5; add the send delay after the cutoff and up to `expiry_max_deferred_passes` deferred passes** | COORD:417; **M7** for the ack window |
| **[v4 Q3b] Whole reap: courtesy sends and remote commands** | one total reaper deadline, a setting, no number yet; each send or command on a helper joined with the time left | **M4**. Outcome on expiry `SHUTDOWN_NOT_DELIVERED` or `UNAVAILABLE` |
| **[v4 Q3a] Start in flight at close** | the start-resolution deadline, a setting inside the total deadline; for a rig at least the ssh connect timeout plus the settle time (`launch_fleet_manual.sh:393,405`) | outcome `REAPED`, `NEVER_STARTED`, `STILL_HELD` or `UNAVAILABLE`; **[v5 B2]** a start call still running at the deadline is `UNAVAILABLE: start unresolved by <time>`, never `NEVER_STARTED` |
| **[v5 G2] `boundary_ack` after `trial_boundary`** | per connection, from the send on that connection; `boundary_ack_timeout`, a setting, starting value 15 s (the same as `serve_read_deadline`, COORD:9646) | **M7** |
| Cancel seen by the serve loop | one loop pass, no enforced number | **M1**. Now only bounds when the trial row says `cancelled`, not when the GPUs stop |
| Abort clean-up | **none today** | `phase5_abort_timeout` is never read (COORD:628-630). Release does not depend on it |
| Reader threads | 1 s each, up to 25 s for 25 workers | COORD:10724-10725 |
| **[v3 Q6] `shutdown` send to a queued or blocked peer** | send timeout, starting value 2 s, a setting; **[v4 Q3b] and the total reaper deadline**. **[v5 N2]** The reaper sends only on sockets it accepted itself (4.2 step 2 (b)), so no other thread holds their send lock; the lock point (WORKER:1620) is why it never sends on any other socket. Its remaining wait is a peer that does not read, bounded by the helper thread and the total deadline | outcome `SHUTDOWN_NOT_DELIVERED` |
| **[v3 Q6] Queued connection that never sends REGISTER** | during a trial, the serve loop's read deadline for unregistered connections, 15 s default (COORD:9646, applied at COORD:10205-10227). **[v4 Q3b] At close, not relied on:** the reaper closes every registered socket and drains the listener queue itself (4.2 step 2) | `serve_read_deadline`; the reaper's own close |
| Busy worker leaves after SIGTERM | end of the current sub-stripe (by reading) | **M2**. Recorded so far: longest **stripe** 22.6 s on the 3080 Ti (PLAN C) |
| Grace before SIGKILL | starting value 15 s, PWC's (PWC:285) | must exceed M2 on that card. Final value after M2 |
| After SIGKILL, local check | 10 s | PWC `:1817-1822` |
| **[v3 Q6] Lost rig transport during reap** | the rig starter's ssh call timeout (8.2 step 8) | outcome `UNAVAILABLE` |
| Idle worker with no trial | `--idle-limit`, no number yet | **M3** |
| Worker whose Step 1 process died | current sub-stripe, then at most the remaining 180 s budget | WORKER:1790-1809; gate A8 |
| Parked worker never released | 900 s | WORKER:2961 |
| Whole close, cancel to all `RELEASED` **and to the final close report [v3 Q6]** | no number yet | **M4**, reported to the owner before unattended use |

### 4.4 Exit paths **[v3 Q6: rows for partial open and cancel changed]**

| Path | What reaches the reap | Backstop |
|---|---|---|
| Last trial done | `close()` in STEP1's `finally` | idle limit |
| Exception out of the study, or ingest refused after commit | same | idle limit |
| Cancel file or SIGTERM | **the cancel observer starts the reaper directly (4.1)**; `close()` in the `finally` joins it | group kill |
| **[v3 Q6] Failure inside `open()` after some workers started** | `open()` runs the same close routine on what it started, writes `CLOSED` with cause `OPEN_FAILED: <step>`, then re-raises the original error | idle limit |
| **[v3 Q6] Cancel during `open()`** | the observer is already running (started first); **[v4 Q3a]** `begin_close` sets `CLOSING`, so no new start is dispatched; the reaper reaps what started and resolves every `starting` row before the close report (4.2) | idle limit |
| Lost ownership of the resources | same flag. Who decides that is Q3, parked | idle limit |
| SIGKILL or crash of Step 1 | no code runs. The kernel closes the socket; local workers die with the group if WATCHER killed it | the next `open()` reads each old record; **it treats the record as orphaned only if no process has that owner pid with that owner start time [v3 Q6]**; it reaps only processes carrying that record's allocation id and lists only that record's run ids for leftover reservations |
| Host or network of a rig lost | `UNAVAILABLE` in the close report | idle limit on the rig. With no keepalive set, a dead path is noticed only by the operating system: UNVERIFIED |

### 4.5 The cause, by name (owner, 2026-12-11 07:28 item 3)

| What ended the study | What the close report names | Where it is read |
|---|---|---|
| The trial was aborted | run id, trial number, terminal class, reason; stripe, worker and attempt when recorded | the trial's ledger row (COORD:1930-1945). **Not** the Step 1 error (STEP1:1385-1393) |
| The commit was recorded but its delivery failed | run id, **event id [v3 Q6]**, trial number, `commit_delivery_status`, the error text | ledger row read with `get_trial` (COORD:1816-1821; writer COORD:1968-1975) **[v5 N5]** for the status; the event that `commit_trial` returns (COORD:8725-8738) for the text. **[v3 Q6]** The build keeps that event at the call site (COORD:10670 drops it today) and copies it onto the coordinator **before** teardown starts, so the cause survives a later raise in teardown |
| The commit clean-up is not `done` | run id, event id, trial number, `commit_cleanup_status`, and the exception if one was raised | the ledger row read with `get_trial` (COORD:1816-1821; writer COORD:8806) **[v5 N5]**; the exception kept as above |
| **[v4 Q5c] The per-run provenance write failed (allocation mode)** | run id, event id, trial number, the path, the error; the ledger state (`committed`) kept | the coordinator's trial result, cause `provenance_write_failed` (3.6) |
| **[v4 Q1a] The boundary reservation failed** | run id, trial number, the error | the coordinator's trial result, cause `boundary_reserve_failed` (3.6) |
| **[v4 Q1a] A between-trial check failed** | which of the seven checks (Q9), what it read, the voided tuple | the allocation record (tuple state `void`) |
| **[v3 Q3] A worker did not confirm the boundary** | worker id, incarnation, host, pid, expected `(boundary_seq, run_id)`, what arrived or "no ack by <time>" | the coordinator's terminal record, class `boundary_unconfirmed` |
| **[v5 G1] A worker was quarantined, or still unconfirmed, when the trial ended** | worker id, incarnation, host, pid; `quarantined: <reason>` (the execution-set or capability reason, COORD:3961-3968) or `unconfirmed at trial end`; the frame sent (`shutdown`) | the trial result's per-worker end-frame record (3.6); the allocation's worker table. Check 6 names this cause, **not** "died" |
| **[v5 N9] A worker refused a stripe sent before its boundary** | worker id, incarnation, host, pid; cause `stripe_before_boundary` from the worker's log | the worker's log (sha256); the worker table |
| A worker died between trials | worker id, incarnation, host, pid; exit code or signal; the worker's own last stop cause if its log has one; the log's sha256 | the allocation's worker table, the local process handle, the worker's log; for a rig worker, the rig-side wait record (8.2 step 8) **[v3 Q5]** |
| **[v3 Q6] The open failed partway** | the step, the error, the workers started and their reap outcome | the allocation record |

If a cause cannot be read, the report says `NOT RECORDED` and lists what was looked at. It is never blank and never guessed. **[v3 Q5]** A
rig that is reachable but whose worker is gone with no exit evidence is a known loss with cause `NOT RECORDED`; an unreachable rig is
`UNAVAILABLE`. Both stop admission.

**[v3 Q6] Carried to Step 1.** The trial result and the close report both carry the run id, event ids, delivery and clean-up status and the
primary exception, including when clean-up itself raises before `serve_trial` returns a result.

### 4.6 Records and hashes **[v3 F1, new section]**
The file-hash policy (`AGENTS.md:101-105`, `CLAUDE.md:158`) governs every record this design adds:

| Record | Written | Hash |
|---|---|---|
| Allocation record file (id, owner pid and start time, worker table, **start table [v4 Q3a]**, boundary table **with each tuple's state: reserved, admissible, void [v4 Q1a]**, state, close report) | atomically (temp file, fsync, rename) at each state change. **[v4 Q3b]** A write made during close that fails is a reap error and never stops the reap. **[v6 Q4a]** Every write goes through the one record-writer thread, outside the allocation lock; a write that blocks never delays the reap; a close report not on disk by the deadline is `UNAVAILABLE` (4.2) | sha256 of each version written goes into the study's Step 1 record |
| `threshold_provenance_<run_id>.json` (Q13) | atomically, once per trial, **in allocation mode before the end frame (3.6) [v4 Q5c]** | sha256 of the bytes read back on disk, on the trial result; **Step 1 hashes the bytes it decides on (Q13) [v4 Q5c]** |
| **[v4 Q5a] Checkpoint state per trial** | by `record_ingest()` into the allocation record: checkpoint sequence, the installed checkpoint's digest, **[v6 Q5] the file sha256 of each installed member**, pending count; **[v5 N4]** `null` fields with a `checkpoint_note` when no checkpoint exists | the allocation record's sha256, as above |
| `boundary_ack` per worker per trial | in the trial's own record; **[v6 Q3]** with every ack window's outcome (`accepted`, `refused`, `expired`, `late`, `dropped`, `send_failed`), send time, arrival stamp and dequeue time (M7) | the record's sha256 on the trial result |
| **[v5 G1]** End frame per worker per trial (frame sent, and the reason for `shutdown`) | on the trial result, and copied into the allocation's worker table | the allocation record's sha256 |
| Close report | in the allocation record | names the sha256 of every log it cites |
| Rig start and release records (8.2 step 8) | by the rig starter | sha256 kept by the allocation |
| **[v6 Q2a, Q6b]** Per-start transcript: returned status, stdout and stderr as separate files, terminal source, ACK or refusal | by the starter, before any aggregation (8.2 step 8 (e)) | sha256 of each stream file, in the start table |
| **[v6 Q2c]** Dated addendum beside a closed record (late start returns, sweeps, targeted reaps, late record writes) | by the next `open()` or the closed allocation's starter | sha256 in the new allocation's record |

A later step that checks one of these files checks it by sha256, never by name, size or date.

## 5. The 14 questions

**Q1. Who owns the pool, and for how long?** Unchanged from v2: one allocation per Step 1 study, inside the backend; STEP1 only opens,
begins each trial, records ingest and closes it **[v3 Q7]**. Rig workers are started by the backend's rig starter (8.2 step 8; DECIDED).

**Q2. What is the trial-complete signal, and how does a busy worker learn of it?** **[v3 Q3: answer changed]** Two frames. `trial_complete`
after a fully done commit (3.6) is the fast path. `trial_boundary` at every admission is the sure path: a busy worker that missed the first
learns of the boundary from the second, before it can get work (3.5). Gate A6-TC3 proves the whole boundary: three arms in v3, six in v4 (8.1).
**[v4 Q1a]** Both frames carry the same tuple: reserved when the trial's commit, delivery, clean-up and per-run provenance read back done,
made admissible only after the seven checks. **[v4 Q1b]** Arm (d) covers a stripe claimed before a reconnect.

**Q3. What happens when coordinator and worker versions differ?** Unchanged from v2. **[v3 Q7]** An old coordinator still receives, from a new
worker with no allocation, exactly today's REGISTER bytes. **[v3 Q2]** Mixed versions are tested as this matrix defines them (A9d).

| | Old worker | New worker |
|---|---|---|
| **Old coordinator** | today | no allocation: today's bytes. With an allocation: extra keys dropped; gets `shutdown`; exits |
| **New, no allocation** | today | with no token: today. With a token: refused |
| **New, with allocation** | refused at register (no token), so it never receives a new frame | this design |

**Q4. How is a worker bound to the current allocation?** By the pair check before binding (3.3), the unchanged execution-set check, and
**[v3 Q3] the confirmed boundary** before any stripe.

**Q5. If old and new workers share an id, which wins?** Unchanged: the one with the current pair, in either order.

**Q6. What does a worker do between trials, and for how long?** It registers at once and waits in the held socket's queue. The wait costs no
recovery budget (probe 1). **[v3 Q1]** The idle timer starts at every allocation-mode REGISTER and stops at the first coordinator frame,
`trial_boundary`. *Open:* the number (M3).

**Q7. Does the recovery budget restart per trial? DECIDED: option B** (owner, 2026-12-11 07:28 item 1).

**[v3 Q3] The trigger is now exact:** the budget restarts once per `boundary_seq`, when the worker first applies that boundary, from either
`trial_complete` or `trial_boundary`, only for its own allocation and only for seq = applied + 1 (3.5). v2 tied it to "a `trial_complete` with
a `run_id` it has not seen", which a worker that missed the frame never received (BETA-R1 Q3). **[v4 Q1a, Q2]** The tuple must also continue
the worker's own chain and close the run it was admitted into (3.5, row 4), and it is minted only after the trial's commit, delivery,
clean-up and per-run provenance read back done. Beta R2 Q2 reads the same completed boundary delivered twice (once on each frame) as within
decision 1.

**This changes a certified rule. The record** (unchanged from v2 except the trigger and the source):
- *The rule:* **[v4 F1]** Defect A section 14: the budget "is **cumulative across the worker's life**, not per-episode. A per-episode budget
  would reset on every session and re-create the immortal orphan §14 forbids — a duplicate-rejection ping-pong would retry for ever"
  (DEFA:169-171; read for v4). v3 quoted FF 2.32 for the same rule, not re-read.
- *The owner:* "The 180-second recovery budget restarts after each completed trial. Record that this changes the certified cumulative rule,
  and why."
- *Why* (lead's note `:319`, not the owner's words): a healthy worker in a long study would otherwise leave once small losses add up to 180 s;
  the restart needs a boundary from its own allocation that an orphan or refused duplicate never receives.
- *What stays:* positive and finite, read from the 180 s admission constant, cumulative across all episodes between two boundaries.
- *Text that follows the code when it lands, not now:* FF 2.32 section 14 and the comment at WORKER:1918-1921. **[v3 F1]** The FF edit waits on
  row B134 (`docs/TODO_CONSOLIDATED.md:360` **[v4: anchor moved from :356]**: no session edits FF without telling the owner first) and on his word.
  **[v4 F1]** The Defect A report is a landed record of the certified result; it is not edited. The change is recorded beside it, not in it.

**Q8. What replaces a worker that dies between trials? DECIDED: nobody, in the first build.** Unchanged. **[v3 Q6]** A17 adds a death after the
first liveness check but before trial-2 admission.

**Q9. What must be proven clean before trial 2? [v3 Q7: list extended]** All of these, read back, not assumed. Any miss, or any item that cannot be
observed, means no trial 2: the study stops with that item named.
1. Trial 1 is `committed`, `commit_delivery_status = done` and `commit_cleanup_status = done` read back with `get_trial` (COORD:1816-1821) **[v5 N5]**; the writers are COORD:1968-1975 and 8806.
2. **[v3 Q7; v4 Q5a: how `ok` is read]** Step 1's ingest and checkpoint of trial 1 succeeded. STEP1 calls
   `allocation.record_ingest(run_id, ok, ...)` after the provenance wall, the assembly check (STEP1:1374-1398) and the forced flush
   (STEP1:1400-1409); `begin_trial()` refuses without it.
   **`ok` does not mean "the flush returned".** By the D6.1 contract the flush is non-fatal: it returns normally after a failed write or a
   failed validation and keeps every candidate in memory (STEP1:762-768; `except OSError` STEP1:870-880, `except Exception` STEP1:882-893;
   no run context STEP1:789-803; `TEAM_ALPHA_D6_1_RETURN_TO_BETA.md:73-79`). B107's forced flush is an **attempt**, durable only after a
   successful validated write (`X-STEP1-RESUME_R1_BETA_REVIEW.md:83-89`; row B107, `docs/TODO_CONSOLIDATED.md:333`). s333a reproduced a
   normal return with two records still pending (VERIFY Appendix B). So `ok` is true only when both hold:
   - `_flush_pending_count(accumulator) == 0` after the forced flush (STEP1:900-909). It counts records not yet in a written and validated
     checkpoint; it is 0 after a success and also for a legitimate empty tail (the flush returns early with nothing new, STEP1:783-787).
   - the failure count `_flush_failure_count` did not rise during that call (it rises on every failure path, STEP1:795, 874, 887).
   `record_ingest` also records the installed checkpoint's sequence (`_flush_sequence`, set only after the validated write, STEP1:845-849),
   the digest of that checkpoint (`canonical_state_digest` from the write transaction, STEP1:838-844, 866; the build keeps it beside
   `_flush_sequence`), and the pending count. **[v6 Q5] (R3 `:82`.)** It also records the **file sha256 of each installed checkpoint
   member** (the two files named by `_ctx.member_paths()`, STEP1:806), read from disk after the transaction returns, beside the logical
   `canonical_state_digest`: the logical digest says what the state is, the file hashes say which bytes are installed (file-hash policy,
   `CLAUDE.md:158`). A member that cannot be read or hashed makes `ok = false`. A15's nonempty failed-write and empty-tail cases stay as
   they are, and so does the owner's answer (section 10, question 1: stop the study, cause named, completed trial kept). This is the same reading Step 1 already makes for Optuna (`_record_checkpoint_durability`,
   BAYES:117-151, `_CKPT_DURABLE_ATTR` at BAYES:150). **The default route is unchanged:** the flush stays non-fatal there. In allocation
   mode, `ok = false` means no trial 2 (see section 10, question 1, for the owner).
   **[v5 N4] When no checkpoint exists.** Two cases leave `ok` true with no installed checkpoint to name: a trial 1 whose tail is empty with
   no earlier checkpoint (the flush returns early, STEP1:783-787, and `_flush_sequence` was never set), and the `accumulator is None`
   branch (STEP1:1402), where no flush runs at all. `record_ingest` then records `checkpoint_sequence: null`, `checkpoint_digest: null`,
   `pending: 0` and a `checkpoint_note` of `no_checkpoint_yet` or `no_accumulator`, so the record says why the fields are empty and is never
   blank. If a later trial records `null` after an earlier trial recorded a sequence, that is a failure (`ok = false`): a checkpoint cannot
   disappear.
3. Held reservations are **zero across all runs** in that ledger (the sum is global, COORD:1505-1523).
4. **[v3 Q7; v4 Q5b: evicted readers]** The old coordinator has stopped: every reader thread is no longer alive (the joins at
   COORD:10724-10725 have a 1 s timeout, so a join alone proves nothing); the staging and clean-up executors are shut down
   (COORD:10732-10738); the residual orphan fetch count is zero (COORD:10741-10745; today only a warning). The coordinator returns these as
   facts on the trial result.
   **Evicted readers count too.** Readers are added at `reader_threads[csock] = th` (COORD:9903) and removed from that map on three paths:
   EOF (COORD:10095), read deadline (COORD:10226) and duplicate reject (COORD:11666). Teardown joins only what is still in the map
   (COORD:10724-10725), so an evicted reader that is still alive is seen by no join and no count (VERIFY Q5b, HOLDS). **v4:** in allocation mode, at each of
   the three sites the coordinator moves the thread handle to an `evicted_readers` list instead of dropping it. (With no allocation the
   three sites stay as today.) Teardown joins both. A handle leaves the list only when the thread is
   observed dead. The trial result reports live readers from both, by connection id. Check 4 requires zero.
   **[v5 G5] The rule, not a list of sites.** In allocation mode, **every** removal from `reader_threads` moves the handle to
   `evicted_readers`. Today there are three (`grep` at `73e0f5d`: COORD:10095, 10226, 11666); v5's pair-check refusal at the top of
   `_serve_register_frame` drops the socket the way the duplicate path does (3.3) and is a fourth. The build adds no removal that bypasses
   the rule; A26 covers all four.
   **[v5 G6] Check 4 re-observes; it does not trust the snapshot.** The teardown facts on the trial result are taken after 1 s joins
   (COORD:10724-10725), before Step 1's ingest and flush, so they are stale by the time `begin_trial()` runs. In allocation mode the
   coordinator hands the thread objects themselves (from `reader_threads` and `evicted_readers`) to the allocation object it was given at
   teardown (`allocation.keep_readers(run_id, handles)`; COORD still does not import the module, 2.1). Check 4 calls `is_alive()` on each kept
   object at `begin_trial()` and requires zero alive; the snapshot stays on the trial result as a record. A reader that ended after the
   teardown snapshot therefore does not stop the study.
5. The listening socket is open and is the same one.
6. Every worker in the table is alive (and, from trial 2 on, will confirm the boundary before work, 3.5). **[v5 G1]** A worker that got
   `shutdown` at trial end because it was quarantined or unconfirmed (3.6) fails this check with that cause named
   (`worker_quarantined: <reason>` or `unconfirmed at trial end`), read from the trial result's end-frame record, not reported as a death.
7. **[v3 Q7; v4 Q5c]** Trial 1's per-run provenance file exists, was written before the end frame (3.6), and the bytes Step 1 decided on
   match the sha256 on its trial result (Q13).

**[v4 Q1a] What passing does.** When all seven pass, `begin_trial()` promotes the reserved tuple to admissible (3.5). When any fails, the
tuple is voided, the failed item is named, and the allocation closes. The seven are checked in the order listed; the first failure is
the cause.

Retained reservations are **never** released to make room. Keeping them after a failed delivery or clean-up is the certified rule
(COORD:8845-8847); the authorized clean-up path stays the only release. At `open()`, leftovers from an earlier crash refuse the open and are
listed by run id. *Open:* whether WATCHER may clear such leftovers by a rule of its own. Not designed here.

**Q10. How does every exit path reach the reap, and within what limit?** Section 4.4, 4.3. *Open:* M1, M2, M4, **M6 [v3 Q6]**.

**Q11. How is release confirmed before hand-off?** By the close report's separate facts (4.2 step 5). Anything else is not released. The claim
itself is parked (OPDESIGN section 16 item 8, Q3).

**Q12. Which certified text changes?**

| Text | Change |
|---|---|
| Gate A6 (`tests/test_s172_defect_a_transport_recovery.py:1208-1335`) | its existing arms stay byte-identical, **including its explicit-shutdown and signal arms [v3 Q7]**; new arms A6-TC1 to TC3 are separate. CHANGES A RULING, accepted (D3) |
| "Three causes, one discriminator" (`g_state_machine_three_way`) | stays for the three; the fourth outcome gets its own arm |
| Section 14, cumulative budget (FF; **[v4 F1]** DEFA:156-179) | restarts once per applied boundary (Q7). DECIDED. FF edit after B134 and the owner's word **[v3 F1]**. DEFA itself is a landed report and is not edited |
| **[v4 F1]** D6.1 checkpoint failure contract (`TEAM_ALPHA_D6_1_RETURN_TO_BETA.md:73-79`; STEP1:762-768) | unchanged on every route. In allocation mode its result is **read** (Q9 item 2), not changed. Whether stopping the study on it fits the contract is section 10, question 1 |
| "One active trial per coordinator process" (FF:1409-1412) | unchanged |
| "Long-lived" in `docs/PHASE7_PREREQUISITES.md:34-39` | reads as the run, not the worker. No change. **[v3 Q7]** BETA-R1 Q7 agrees |
| Release barrier | **[v3 Q7]** one per study satisfies the start-up sentinel rule for unchanged worker processes (WORKER:3050-3078; BETA-R1 Q7 agrees). **Each trial still owes its own admission and confirmed readiness before dispatch**: that is the pair check plus the boundary confirmation (3.5) |
| Fresh rig kernel cache | `per_trial` (6.1) |

Test pins that must move with a declared reason: **[v3 Q3] eleven message types, not eight** (`tests/test_s172_phase2_protocol.py:122-138`;
`trial_complete`, `trial_boundary`, `boundary_ack`); three close intents, not two (`tests/test_s172_attempt6_remediation.py:1165`);
`_serve_register_frame`, `_write_threshold_provenance` **and the commit call site in `serve_trial` [v3 Q6]** in the declared-changed lists
(`tests/test_s172_mp1_drain_attribution.py:1407`, `tests/test_s172_r1_drain_remedy.py:2129`); **[v3 Q7] `RegisterMessage.to_dict`** where a
protocol pin lists it. **[v4 Q1b, Q3b, Q5b]** Also declared changed: `RangeMinerCoordinator._dispatch_pending` (the send gate; it already
appears in `DECLARED_CHANGED` at `tests/test_s172_mp1_drain_attribution.py:1440` and `tests/test_s172_r1_drain_remedy.py:2153`, for an
earlier change; how those pins treat a further change is UNVERIFIED), `WorkerConnection` (the confirmation field), and `serve_trial` for the
accept-site registry (COORD:9874-9880), the evicted-reader sites (COORD:10095, 10226) and the reordered end of trial (3.6); the third
evicted-reader site is in `_serve_register_frame` (COORD:11666), already listed. **[v5 G5]** The fourth site, the pair-check refusal, is in the same method. **[v5 G1, G2]** The per-connection end frame (COORD:10706-10710) and the ack deadline are in `serve_trial`, already listed. **[v6 Q3, Q4b]** So are the qualified-count admission test and its monotonic stage clock (COORD:10267-10281), the accept fence (COORD:9868-9880) and the exit on `CLOSING`. **[v5 N9]** In WORKER, `_dispatch`'s `stripe_assign` branch (WORKER:2882-2884) changes; WORKER's own pins, if any list `_dispatch`, move with that reason (UNVERIFIED which do). Aim: no new `def` in COORD beyond what the build declares. `tests/test_s172_admission_stall.py:502-520` pins a changed
set too; whether it is green today is UNVERIFIED.

**Q13. Is each trial's evidence its own? [v3 Q7: now in this build]**
Run id, ledger rows, plan, manifests and results already are. `threshold_provenance.json` is not (COORD:10828). **In this build:**
`_write_threshold_provenance` also writes `threshold_provenance_<run_id>.json`, atomically (temp, fsync, rename), and returns its path
and sha256; the trial result carries both, next to the record itself (COORD:10797-10799, 10816). The compatibility basename is still written
for its two readers (`scripts/extract_miner_bundle.py:693`, `tests/smoke_s172_phase5_d6_zeus_single_gpu.py:670`).

**[v4 Q5c] Allocation mode: written before the end frame, fail closed.** The per-run file is written atomically and read back **before**
the end frame is chosen (3.6, steps 1-5). The sha256 on the trial result is of the bytes read back from disk. A write or read-back failure
sends `shutdown`, keeps the ledger's `committed` state, and is its own named cause, `provenance_write_failed` (3.6, 4.2 primary-cause list,
4.5, A22). It never reports `trial_complete`. With no allocation, the order and the best-effort write of today (COORD:10797-10799,
10821-10836) are unchanged, and so is the compatibility basename.

**[v4 Q5c] Step 1 decides on the bytes it hashed.** In allocation mode, before the provenance wall (STEP1:1382-1392) and before
`require_assembly` (STEP1:1397), STEP1 reads the per-run file **once** into memory and then works only from those bytes: (1) their sha256
equals the one on the trial result; (2) they parse; (3) the parsed record's `run_id` (the record carries it, COORD:9158) equals the trial's
run id; (4) **[v5 B1: rewritten]** the parsed record equals the **JSON-normal form** of the `threshold_provenance` dict on the trial
result, `json.loads(json.dumps(result_dict))`; (5) the wall then reads `validated` from the parsed record.
**[v6 Q1] (R3 `:50, :52`.)** Step 1's normalization in (4) uses the writer's strict encoding:
`json.loads(json.dumps(result_dict, sort_keys=True, allow_nan=False))`, so a non-finite or non-encodable value in the in-memory dict is a
refusal, not a silent mismatch. Every failure in (1)-(5), the read-back, the hash, the decode, the normalization (`ValueError`,
`TypeError`), the run-id check, the comparison and the `validated` test, refuses with a cause that names **the file path, the run id and
the failing operation** (`read`, `sha256`, `parse`, `normalize`, `run_id`, `compare`, `validated`) and the exception text where there is
one. (5) keeps the existing test exactly: `.get("validated") is True` on the parsed record (STEP1:1384), not truthiness.

**[v5 B1] Why (4) compares JSON-normal forms.** v4's check (4) compared the parsed file with the in-memory dict itself. That dict is keyed
by integer phase (`Dict[int, List[float]]`, COORD:9132-9145), goes onto the trial result unchanged (COORD:10816), and is written with
`json.dump` (COORD:10832), so the parsed keys are the strings `"1"`, `"2"`. Python dict equality between the two is false: s338a's probe of
the real builder and writer shows `parsed == in-memory dict: False` and `parsed == json round-trip of in-memory: True`
(`ATTACK_v4_s338a.md`, Appendix). v4's (4) would have refused every real trial that dispatched a stripe and ended every study after trial 1.
v5 compares like with like: both sides pass through the same JSON encoding. The in-memory dict on the trial result is not changed, so no
other reader of it is affected. Canonical bytes were not chosen because they tie the check to the writer's formatting (`indent=2`); (1)
already ties the decision to the bytes on disk. The per-run writer uses `allow_nan=False` (3.6 step 3), so a non-finite value, which would
compare unequal to itself after a round trip, fails the write instead of failing (4). Any miss refuses the trial's evidence before any candidate is ingested or the accumulator changes. It fails the trial; it is
not a warning. So a missing file, a writer failure, or another run's valid record (right shape, wrong run id or wrong hash) contributes
nothing to ingest, and no next trial starts.

A13 checks both per-run files after trial 2 and that neither was replaced by the compatibility file's bytes. **[v4 Q5c]** A13 and A15 add
three injections: a writer failure, a removed record, and another run's valid record (8.1). **[v5 B1]** Both gates add the mutant "check (4)
compares against the raw int-keyed dict", and A13's trials each dispatch at least one stripe, with the gate asserting a non-empty `payload`
before it relies on (4); an empty `payload` would pass (4) either way and hide the defect.
This is a change Part B scoped out (`docs/CLAUDE_CODE_INSTRUCTIONS_STAGING_DIR_PART_B.md:148-153`); this exchange names it for review.

**Q14. What is measured before any speed claim?** Unchanged from v2, plus: **[v3 Q4]** kernel launches are counted at the executor's launch
seam `_gpu_launch` (WORKER:1250-1252), not inferred from `subs_computed`; and the compile or cache decision is recorded at first use (6.1).
No speed claim is made here.

## 6. Second-trial state, item by item
As v2, with these rows changed:

| State | Treatment | Shown by |
|---|---|---|
| 180 s budget | the gap is free; **restarts once per confirmed boundary (3.5) [v3 Q3]** | A14, **A23 [v3 Q1]** |
| Current stripe, progress, unsent results | dropped by the existing no-replay routine; **idle state confirmed in `boundary_ack` [v3 Q3]** | A6-TC3, A10 |
| `_last_stripe_acct` | cleared **when the boundary is applied [v3 Q3]** | A6-TC1, A6-TC3 |
| Compiled kernels | **`per_trial` action runs when the boundary is applied, before `boundary_ack`, so before any dispatch [v3 Q3]** | A6-TC3 (stub), step 7 (card) |
| Heartbeat thread | may send one heartbeat before `register` on the new socket; dropped as unbound (COORD:11801-11806) | A6-TC1 |
| Provenance file | **per run, in this build [v3 Q7]** | A13 |

All other rows as v2 section 6.

### 6.1 Compiled kernels on the rigs. DECIDED: `per_trial` on the rigs, `keep` on the 3080 Ti
Decision and reason unchanged from v2: owner 2026-12-11 07:28 item 2; lead L-7 (`docs/LEADS.md:507`, tally `:590-592`), OPEN: warm faulted
4 of 4, cold clean 8 of 8, on rrig6600 and rrig6600c, phase 4. A worker that stays up keeps its kernels in the in-memory table
(`sieve_gpu_worker.py:124-133`), so trial 2 would start every phase warm.

**`per_trial`** at boundary apply: empty the in-memory kernel table, point `CUPY_CACHE_DIR` at a new empty folder, and record both in
`boundary_ack`. **[v3 Q4] What is still unknown, and why the log is not evidence.** `_get_kernel` logs "Compiled kernel" right after it
constructs `cp.RawKernel` (`sieve_gpu_worker.py:130-132`). That line proves an object was created, not that anything was compiled: whether
CuPy compiles, reads its disk cache or reuses an in-process module is decided at first launch, inside CuPy (UNVERIFIED; CuPy internals not
read). So the one-card check (8.2 step 7) must record, per trial, for the same worker pid and family, in `keep`, `per_trial` and a fresh-process
control: the cache folder used; whether it was empty at the start; the compile or cache decision at first use (folder listing and timing
before and after the first launch); and the launch count at `_gpu_launch` (WORKER:1250-1252). If a `per_trial` trial shows no new cache file
and no compile time, the reset did not recreate the cold path and the rig run does not go ahead. **[v3 Q4]** If the reset changes
`sieve_gpu_worker.py`, the synced bytes are recorded and the parity gate re-run.

**[v3 Q4] Carried to ROCm.** A VM101 CUDA result proves the boundary and the instrumentation on that stack only. The same cold-path proof is
repeated on one rig card before the fleet measurement is treated as a test of the decided policy (8.2 step 9a). L-7 stays open either way.

**[v4 Q6] No change in substance; what is owed, restated.** Beta R2 Q6 agrees that steps 7 and 9a put the evidence in the right order, and
says: "GPU evidence can be owed while the CPU build proceeds once the design issues above are resolved." **[v5 N7]** Beta's reviews are not binding (`CLAUDE.md`, opening paragraph), so the CPU build (8.2 step 2) starts on **Michael's go after
the R3 request** (owner 2026-12-13 16:33, 16:58; owner question C), not when Beta "settles" Q1, Q3 and Q5; the GPU evidence stays owed at **step 7** (CUDA, VM101) and **step 9a** (ROCm, one rig card). At first
use on each stack, the record must show a **positive** compile or cache decision for the same family on the same pid across both trials,
validated against `keep` and the fresh-process control. An ambiguous decision is `UNAVAILABLE`, not a pass. Folder listings and timings
corroborate; they do not decide. The "Compiled kernel" log line follows `RawKernel` construction (`sieve_gpu_worker.py:124-133`), and
`_gpu_launch` is the launch-count seam (WORKER:1250-1252, 1277-1284). Parity is kept on the bytes actually used at steps 9a and 9
(`scripts/gate12_parity_gate.py:174-185`). The cold-path result and speed evidence are **UNAVAILABLE** today.

## 7. What must not change, and how that is shown
As v2 section 7, with: **[v3 Q7]** A20 compares the wire payloads in **both directions** (worker to coordinator and back) against `e8a4953`,
with `timestamp` fixed, for a no-allocation trial; **[v3 Q1]** A18 and A13 run through the Step 1 entry point as well as the coordinator seam
(8.1). `_recover_session` and `_classify_session_end` stay byte-identical: the post-completion dial is its own routine (3.1) and the
budget reset sits outside both.

## 8. Tests and build order

### 8.1 CPU loopback gates, each with a mutant that must fail
Real coordinator, real worker, stub executor, no GPU. **[v3 Q1]** The two-trial gates (A6-TC3, A13, A18, A22) run twice: through the
coordinator seam and through the Step 1 entry point (`run_trial_miner` from STEP1:2174-2198), with **two trials whose effective settings
differ**; each trial's 22 arrays are compared with its own one-trial control, and the gate checks which settings and which provenance
record Step 1 actually ingested.

| Gate | Proves | Mutant |
|---|---|---|
| A6-TC1 | `trial_complete`: no recovery attempt, no stop flag, same identity registers again (heartbeat set very fast) | the frame sets `_stop` |
| A6-TC2 | `shutdown` after a `trial_complete` still exits with zero reconnects. **[v3 Q7]** Separate from A6's existing explicit-shutdown and signal arms, which stay as they are | `shutdown` handled as `trial_complete` |
| A6-TC3 **[v3 Q3: rewritten]** | the whole boundary, three arms: (a) `trial_complete` readable; (b) send error before any read; (c) send succeeds, then EOF. In every arm: the worker joins trial 2 idle; its old assignment and accounting are gone; the budget reset happened exactly once; the configured kernel action ran before its first dispatch; no stripe before `boundary_ack` | (i) replay of the unsent result; (ii) stripe dispatched before the ack; (iii) reset applied twice for one seq; (iv) kernel action skipped in arms (b) and (c) |
| A6-TC3, more **[v4 Q1a, Q1b]** | (d) **a stripe claimed to the worker and not yet dispatched** (its send failed on the dying socket), then a reconnect whose `boundary_ack` is **held back**: no `stripe_assign` reaches the new socket until the ack lands and is accepted; then exactly one, for that stripe and attempt. Also: (e) the fast path carries the reserved tuple, the worker applies it, and at admission answers `repeat` with `resets_for_seq` 1; (f) a between-trial check fails after the fast path: the tuple is voided, no `trial_boundary` is ever sent for it, the allocation closes | (v) the send without the gate (the v3 code path); (vi) confirmation kept on the worker id instead of the connection, so it survives the reconnect; (vii) `trial_complete` carries the admissible (old) tuple instead of the reserved one; (viii) a voided tuple sent on `trial_boundary` |
| A9 **[v3 Q2]** | stale worker, same id, old allocation, arriving first, last and during trial 2, **through both registration routes** (admission drain and message path): refused; no stale-worker row; the genuine connection unchanged; the right worker admitted; **assignment only after both the pair and the execution-set checks** | (i) check removed; (ii) refusal by quarantine; (iii) check placed after the bind |
| A9b | same id, same allocation, older incarnation: refused | only the allocation id compared |
| A9c | token against no token, both ways: refused | an empty token accepted as "any" |
| A9d **[v3 Q2, new]** | a worker in the current allocation table but **excluded by the execution set**: quarantined, never assigned; and the mixed-version matrix of Q3, cell by cell. **[v5 N9]** An allocation worker that receives `stripe_assign` before any `trial_boundary` (the old-coordinator cell, and a coordinator stub with the send gate removed) computes nothing and exits with `stripe_before_boundary` | `ok` from the pair check treated as admission; **[v5]** the worker-side rule removed |
| A10 **[v3 Q3]** | a late result with a trial-1 stripe id, **sent on an admitted, boundary-confirmed trial-2 connection**, changes no trial-2 row (refused at COORD:4018-4020) | stripe ids without the run prefix |
| A11 **[v3 Q1]** | idle limit: the process exits; entered both after `trial_complete` and after a transport loss; an admitted worker with no stripe does not exit. **[v4 Q2]** Also part of A23's orphan bound: a registered worker that never gets an answer spends no budget and exits on the idle limit | timer not started on the transport-loss entry |
| A12 | every row of 4.4 reaches a close report; parent SIGKILL covered by the next `open()`; a second allocation's workers survive the reap; **[v3 Q6] a record whose owner pid is live but whose start time differs is treated as orphaned, and one whose pid and start time match is left alone**. **[v6 Q2c]** Arm: a start left `UNAVAILABLE`, the next `open()`'s sweep run **before** the delayed start reaches `nohup` (stub dispatch that starts the worker after the sweep): the sweep finds nothing and the start stays `UNAVAILABLE`; the late success then triggers the targeted verification and reap, recorded in the addendum with its sha256; a second `open()` that needs the slot before that resolution refuses it, naming the unresolved start | reap by process name; backstop by pid alone; **[v6]** an empty sweep marking the start resolved; the slot reused while its start is unresolved |
| A13 **[v3 Q7]** | two committed trials in one process: N worker starts, not 2N; two cohorts, two run ids; **both per-run provenance files present after trial 2, each matching its trial result's sha256, neither replaced by the compatibility file**; each trial's own settings. **[v4 Q5c]** Three injections on trial 1: the per-run writer fails (frame `shutdown`, cause `provenance_write_failed`, ledger still `committed`); the file is removed before Step 1 reads it; another run's valid record is put in its place. Each time: the trial contributes nothing to ingest and no next trial dispatches. **[v5 B1]** Every A13 trial dispatches at least one stripe, and the gate asserts a non-empty `payload` before relying on check (4); a clean two-trial run passes (4) with int-keyed phases in memory. **[v5 G7]** Arm: no `staging_dir` configured: `open()` refuses (`OPEN_FAILED: no staging_dir`); with the open check bypassed, the writer's `None` gives `provenance_write_failed` | `shutdown` at every trial end; per-run file not written; **[v4]** the file written after the end frame; Step 1 hashes one read and parses another; run id inside the record not checked; **[v5 B1]** check (4) compares against the raw int-keyed dict (must refuse the clean run, so the gate catches it); **[v5 G7]** the writer's `None` treated as a skip |
| A14 **[v3 Q1]** | a gap longer than the recovery budget costs none of it, **at the resolved worker count, including a late eligible worker; the allocation sizes the backlog itself** (COORD:9648-9655 sizes it only for its own socket) | socket closed between trials; backlog of 1 |
| A15 | one held reservation, or a failed clean-up, stops trial 2, and nothing is released. **[v4 Q5a]** A failed checkpoint write with a **nonempty** tail (injected `OSError` in the write, run context installed): the flush returns normally, `record_ingest` records `ok = false` and the pending count, and trial 2 does not start. A legitimate empty tail records `ok = true`. **[v4 Q5c]** The same three provenance injections as A13. On the default route the same failed write still leaves the study running (non-fatal, unchanged). **[v5 N4]** Arms: trial 1 with an empty tail and no earlier checkpoint, and the `accumulator is None` branch: `ok = true`, fields `null`, `checkpoint_note` set | check counts only the current run; **[v4]** `ok` taken from the flush returning; empty tail treated as a failure; default route made fatal; **[v5 B1]** check (4) against the raw int-keyed dict; **[v5 N4]** `null` checkpoint fields with no `checkpoint_note` |
| **A26 [v4 Q5b, new]** | an evicted reader held alive (its socket evicted by the read deadline, as a duplicate, **[v5 G5]** by EOF, or by the pair-check refusal (all four removal sites), its thread blocked in a stub that ignores the wake-up): the trial result reports it alive by connection id, check 4 fails, trial 2 does not start, the cause names it. Released later, it leaves the list only once observed dead. **[v5 G6]** Arm: a reader alive at teardown that ends before `begin_trial()`: check 4 passes (it re-observes). **[v6 Q5]** Both outcomes **for an evicted handle** (R3 `:80`), at each of the four sites: (i) still alive at the `begin_trial()` check: check 4 fails and names it; (ii) exited after teardown but before the check: check 4 passes, and the handle leaves `evicted_readers` only then | handle dropped at the eviction site (today's code); **[v5]** the refusal site left out of the rule; check 4 reading the teardown snapshot |
| A16 | 100 short trials: event list capped, thread and file counts flat | cap removed |
| A17 **[v3 Q6]** | a worker killed between trials, **and one killed after the first liveness check but before trial-2 admission**: named, allocation closed, before the 180 s window; the close report names the cause | (i) liveness check removed; (ii) cause left out |
| A18 | 22 arrays equal to the one-trial controls (section 7) | one changed threshold in trial 2 |
| A19 **[v3 Q4]** | launches per trial equal in both routes, **counted at `_gpu_launch`** | sub-stripe size halved in trial 2 |
| A20 **[v3 Q7]** | default route: **wire payloads in both directions byte-equal to `e8a4953`** with `timestamp` fixed; REGISTER has no allocation keys | `trial_complete` sent without an allocation; empty allocation keys serialised |
| A21 **[v3 Q6]** | cancel with the right id stops the trial and closes; with a wrong id does nothing; **arms: during partial startup, idle between trials, while an abort is stuck, while commit delivery is stuck in the sink, and during close**. In each: reaper start time recorded (M6) and independent of the serve thread; listener close, worker exits and staging release reported as separate facts. **[v4 Q3a, Q3b]** More arms: (f) **one start held** (its launch call blocked) across the first reap pass, then released with a pid: that worker is reaped and its start reads `REAPED` before the close report; released with no response: `NEVER_STARTED` or `UNAVAILABLE`, never clean; **[v5 B2]** arms of (f): the start call **still blocked when the start-resolution deadline passes** (a stub dispatch that starts the worker after the token search): the outcome is `UNAVAILABLE: start unresolved by <time>`, never `NEVER_STARTED`, even though the search found nothing; the call ending with a pre-`nohup` code (11, 12, 14) and no `[dispatch]` line: `NEVER_STARTED`; ending with 13 or 15: resolved as started; a dispatch shell whose argv holds the id inside one token is never matched; **[v6 Q2a, Q2b]** more arms of (f): a worker that **exits 14 during settle** (marker `[dispatch] worker failed during dispatch` on stderr only) beside pre-launch 11, 12 and 14 (`[cache] REFUSE` on stderr, no `[dispatch]` line): the first is resolved as started, the others `NEVER_STARTED`; a transcript cut short (stream not read to EOF) or ssh 255: `UNAVAILABLE`; a local spawn that returned a pid and then exited: started, not `NEVER_STARTED`; a **reused pid** between match and signal: not signalled; an **incomplete probe** (helper reply truncated, or a section's read status non-zero): `UNAVAILABLE`, never "none found"; (g) the `CANCEL_SEEN` write made to fail or to block: the reaper still starts, at the same time, and the failure is a reap error; **[v6 Q4a]** and **the `CLOSING` write itself blocked** (a stub record store that does not return, as s349a P2): while it is blocked, the gate asserts the listener is closed, every registry socket is closed (the peer sees EOF), SIGTERM was sent and each process's disposition is recorded in memory; the close report then reads `UNAVAILABLE: record storage stalled` if the store is still blocked at the deadline, and is written in order once released; the allocation lock is never held across the blocked write; (h) a silent accepted socket that never sends REGISTER, with the serve loop stuck: the reaper closes it; **[v5 G3]** (h2) connections queued on the listener at close, and one accepted by the serve loop after the reaper's registry pass: every one is closed, none is left open; **[v6 Q4b]** and **a pause between `accept()` and the registry insert** (a test hook inside the accept fence, bounded): the reaper's drain waits for the fence, then finds the socket in the registry and closes it, and the close report lists it; the peer's socket is closed **before** the close report (s349a P3's failure reversed); a serve loop in `select` when `CLOSING` is set accepts nothing and leaves through `fail_trial` with the original cause (the cancel), without spinning; **[v5 G4]** (h3) a start returning while the reaper is waiting for it: its row is updated and the reaper sees it; (i) **[v5 N2: retargeted]** a reaper-accepted queued peer that never reads (tiny receive buffer, so the courtesy send blocks) and a black-holed remote command: the close report is written by the total deadline, with `SHUTDOWN_NOT_DELIVERED` / `UNAVAILABLE` | reaper started only from the serve loop; reap waits for the abort; **[v4]** start not registered before dispatch; record write before the flag; reaper relying on the serve loop's read deadline; courtesy send outside the total deadline; **[v5]** `NEVER_STARTED` decided while the call runs (B2); token matched by substring (B2); listener closed before its queue is drained, or a registry add accepted while `CLOSING` (G3); the reaper waiting on a start while holding the allocation lock (G4); **[v6]** the `CLOSING` write made synchronously on the reaper before step 2 (v5.1's order, Q4a); a record write under the allocation lock; the registry insert made after the fence is released (v5.1's order, Q4b); the serve loop still calling `accept` on `CLOSING`; `NEVER_STARTED` decided on status 14 alone (Q2a); a failed probe read as an empty match (Q2b); a signal sent without re-reading start time (Q2b) |
| A22 **[v3 Q3, Q6]** | a failed commit ends the study and names the cause. Arms: the trial aborts; the commit delivery fails; the clean-up is not `done`; **the clean-up raises before a result is returned; reaping also fails**. Each time: **the frame sent is `shutdown`**; no next trial starts; at the Step 1 ingress boundary the three causes are told apart; the close report and the study's error carry the primary cause, which survives the reap failure. **[v4 Q5c, Q1a]** Two more arms: **the per-run provenance write fails** (cause `provenance_write_failed`, ledger `committed` kept); **the boundary reserve fails** (cause `boundary_reserve_failed`). In both the frame is `shutdown`. **[v5 N3]** Arm: a cancel, then a lease-expiry loss written later by a stuck serve loop: `primary_cause` is the cancel, the loss is kept as a later cause. **[v6 Q1]** Two arms in this table (from 3.6 step 3): a **NaN** threshold in the provenance record (`ValueError` from `allow_nan=False`) and a **non-serializable** value (`TypeError`); in both: cause `provenance_write_failed` naming the exception, the ledger commit kept, the frame `shutdown`, zero candidates at the Step 1 ingress boundary. Also at Step 1: a non-encodable value in the in-memory dict refuses at `normalize` with the file, run id and operation named, and a `validated` that is truthy but not `True` refuses | (i) the next trial starts; (ii) the Step 1 provenance message reported instead; (iii) delivery error dropped; (iv) `trial_complete` sent after a failed delivery; (v) reap error replaces the primary; **[v4]** (vi) `trial_complete` sent after a failed provenance write or reserve; (vii) the ledger commit undone; **[v5 N3]** primary cause chosen by list order instead of time; **[v6 Q1]** the writer catching only `OSError` (the `TypeError` arm escapes); Step 1 normalizing without `allow_nan=False`; a refusal cause missing the file, run id or operation |
| **A23 [v3 Q1, new]** | the budget restart. Spend part of a short budget; one boundary resets it once; further losses use the rest cumulatively until the next boundary. No reset: on plain REGISTER or reconnect; on a repeated seq; on an older run after a newer one; on another allocation's id; on an unknown seq for the same allocation. Refusal with the courtesy `shutdown` lost: the stale worker still exits within its budget. The first post-completion dial to a black-holed route ends within the remaining allowance. **[v4 Q2]** Separate arms, each from the authorized completed-run tuple (3.5): **an older run carrying `applied + 1`**; **an unrelated run carrying `applied + 1`** (a run the worker was never admitted to, or a broken `prev_run_id`); a **skipped** seq; an **exact repeat** (answered `repeat`, no reset). For every refused tuple: spend, `_last_stripe_acct`, the kernel table and the cache folder are byte-for-byte unchanged afterwards. **Orphan bound:** includes A11's registered worker that gets no answer; it exits on the idle limit, with no budget spent | (i) valid reset removed; (ii) each invalid reset allowed, one mutant each; (iii) unbounded post-completion dial; **[v4]** (iv) `applied + 1` accepted by number and allocation alone; (v) the reset or kernel action run before the checks |
| **A24 [v3 Q3, new]** | a missing or wrong `boundary_ack` (no ack, wrong seq, wrong run, `refused`, not idle, wrong kernel action) fails the study with class `boundary_unconfirmed` and names the worker. **[v4]** More cases: wrong `admitting_run_id`; `kernel_action_seq` not equal to `boundary_seq`; an ack arriving on a socket not bound to that worker (ignored, logged); the seq-0 ack of a fresh worker exactly as pinned in 3.5 accepted; a worker that missed a whole trial is refused at the next one (A6-TC3 (d) covers the reconnect). **[v5 G2]** Mid-trial arm: a Defect A reconnect 200 s into a trial (past the admission window) acks within `boundary_ack_timeout` and gets work; one that never acks fails at its own deadline, not at once and not never. **[v5 N1]** An ack with the envelope `worker_id` left `""` is dropped (COORD:11801-11806) and ends as "no ack". **[v5 G1]** A worker quarantined at trial 1 (execution set; capability): no `trial_boundary`, no stripe, `shutdown` at trial end, and the study ends at `begin_trial()` with `worker_quarantined: <reason>`, not "died"; a connection still awaiting its ack at trial end gets `shutdown` with `unconfirmed at trial end`. **[v6 Q3] Admission-collision arms** (s349a P1; real coordinator, scripted monotonic clock): a required worker **registers at 175 s and acks at 181 s**: admitted, not `worker_admission_timeout`; registers at 175 s and never acks: `boundary_unconfirmed` at its own deadline (about 190 s), not `worker_admission_timeout` at 180 s; registers at 181 s: `worker_admission_timeout` at the cutoff; connection dropped at 178 s awaiting the ack, no reconnect: `worker_admission_timeout` at 180 s naming `dropped awaiting boundary_ack`; dropped at 183 s (inside its window, after the cutoff): `worker_admission_timeout` naming the drop; `trial_boundary` send fails: `trial_boundary_send_failed` recorded, the connection dropped, no stripe; an ack that **arrived** before its deadline but is **dequeued** after it (serve pass held): accepted; one that arrived after: refused as late; a wall-clock jump during the window changes no decision; a reconnect to the same worker id after confirmation starts unconfirmed and gets no stripe until its own ack; in every arm the outcome is in the trial record for M7. The mid-trial 200 s arm above is kept | the trial runs without the ack; **[v4]** an ack on another socket accepted; **[v5]** the ack deadline measured from trial start; `trial_complete` sent to an unconfirmed connection; quarantine reported as a death; **[v6 Q3]** the stage cutoff tested on the confirmed count (v5.1's `_eligible()`, aborts the 175/181 arm); the ack window cut at the stage cutoff; expiry decided at dequeue time instead of arrival; deadlines on `time.time()`; confirmation keyed on the worker id across a reconnect |
| **A25 [v3 Q6, new]** | failure inside `open()` after k of n workers started: those k reaped; record `CLOSED` with `OPEN_FAILED`; the original error raised. **[v4 Q3a]** Arm: worker k+1's start held across the first reap pass, then returned; it is resolved before the report. **[v4 Q3]** Arm: the open failure, a cancel and the `finally` all call close; exactly one reaper runs and all three triggers are listed. **[v5 N6]** Arm: a study whose last trial ends normally, and one where Step 1 raises before `begin_trial()`: the reserved tuple reads `unpromoted_at_close` in the record and the close report. **[v5 N8]** Arm: SIGTERM after `close()` behaves as before `open()` (previous handler restored); with no allocation no handler is installed | reap skipped on open failure; **[v4]** a second reaper started by a second caller; **[v5]** reserved tuple left `reserved` at close; handler left installed after close |

**These gates cannot show** anything about a GPU, a rig, real gap times or memory growth on a card.

### 8.2 Order (OPDESIGN section 16 item 4, with step 8 added by the owner, 2026-12-11 07:28 item 4)

| Step | Who or what starts it |
|---|---|
| 1. Beta reviews this note (R1 and R2 done; **[v4]** v4 goes first to an attack agent that did not write it, then to Michael as the R3 request, then to Beta as R3, per the owner's ruling of 2026-12-13 16:33. **[v5]** The attack ran (s338a); v5 answers it; v5 and `OWNER_QUESTIONS_v5.md` go to Michael as the R3 request, then v5 to Beta) | the lead |
| 2. Build on CPU loopback: PROTO, WORKER, COORD, `miner/allocation.py` with the **local** starter, STEP1's miner branch, **the per-run provenance file [v3 Q7]** | **[v5 N7]** **Michael's go**, after the R3 request (owner 2026-12-13 16:33, 16:58; question C). Beta's R3 review informs it and does not gate it (Beta is not binding). GPU evidence stays owed at steps 7 and 9a |
| 3. Attack by an agent that did not write it | after 2 |
| 4. Beta before commit (coordinator, worker and launch path) | after 3 |
| 4a. **[v3 Q1] Full two-copy fresh-copy proof** (the build touches `miner/` and the Step 1 integration, both shared paths; `CLAUDE.md` "API-credit agents", owner rule 2026-12-11 22:05) | before 5 |
| 5. Land: a **hand landing** (`miner/`, `scripts/owner_land.py:86-87`), one commit, with the master-list change in the same commit | the owner commits and pushes |
| 6. Rig code sync of the governed files, then the parity gate. **[v3 Q5]** Re-check parity against the exact bytes of step 9 if any governed byte changes after this step | **OWNER GO** (touches the rigs) |
| 7. Two-trial run on one VM101 card through the Step 1 path: M1 to M6 for that card, 22-array comparison, both kernel options, **the 6.1 instrumentation [v3 Q4]**; **[v6 Q3] M7 for that card in `keep` and `per_trial`, recording timeouts, late and dropped acks as well as accepted-ack latencies (3.5); this step sets `boundary_ack_timeout` for the 3080 Ti** | **OWNER GO** (GPU) |
| 8. The **rig** starter in the backend: build, attack (**including a partial-start failure [v3 Q5]**), Beta before commit. Carries forward (**[v3 Q5]**, from `scripts/launch_fleet_manual.sh:35-75, 168-220, 228-256, 390-424, 487-550` and the cache-policy launch checks, `X-CACHE-POLICY-D6_R1_BETA_REVIEW.md:83-96`): profile and slot resolution; per-device visibility and identity; the 3 s stagger; detached dispatch with a checked ACK and settle result; exclusive cache creation and exact environment verification; the complete nonce-bound sentinel and liveness checks before release. All bound to the allocation and the worker incarnation, with start and release evidence kept by sha256. **A rig-side wait record** per worker (allocation, worker, incarnation, host, pid, start time; exit code or signal; stop cause when seen; log sha256), because the dispatch shell exits after settle (`launch_fleet_manual.sh:393-413, 538-550`) and a later pid check cannot recover an exit status. Tests: death after ACK, unreachable rig, reused pid, failure before ACK. **[v4 Q7] Also carried forward, from Gate 12:** (a) **the cache join** (`gate12_launch.sh:406-418`; `scripts/gate12_cache_join_gate.py:19-33`): each rig worker's start-up cache record is joined to its nonce-, slot- and PID-matched parked liveness row, and `CUPY_CACHE_DIR` is **re-read from the running process's environment** (NUL-split, exactly one entry, whole-value match) **before release**; in the starter, the join is bound to the allocation and incarnation as well as the nonce; (b) **the evidence freeze** (`gate12_launch.sh:419-428`): the joined evidence is copied with a `SHA256SUMS` before any log can be reused by the next launch; a failed freeze refuses, as there (rc 97); (c) its timing goes in the first-run timing report (`X-CACHE-POLICY_R2_BETA_REVIEW.md:96`: serial probes with a per-probe timeout). **[v4 Q7] More tests:** a correct first ACK followed, at release, by a **wrong pid** or a **wrong cache path** in the process environment: release is refused and the start is reaped; and **Q3a's late start** (a start held past the first reap pass) for the wait record: the record still names the worker and its resolution. **[v6 Q6a] Three existing checks made explicit in the carry-forward (R3 `:86`):** (d) **the full configured slot set is verified independently of the dispatch rows**: the expected rig slots come from the committed fleet definition, not from the dispatch arrays, so a dispatch that never happened cannot shrink the expectation (precedent `launch_fleet_manual.sh:510-514` and `gate12_launch.sh:271-275`); a configured slot with no start row, no ACK or no joined record refuses the release; (e) **launch provenance before the first dispatch**: the invoked entry point, the starter and the gate files are hashed (each hash command's own status checked), and the Git identity is read with checked status (`git rev-parse --verify HEAD`, `git status --porcelain`), all written to the allocation record **before** any worker is dispatched; a failed read or hash refuses the open (precedent `gate12_launch.sh:276-312`, Beta X-CACHE-POLICY R1 Q1), so the evidence frozen in (b) describes what actually ran; (f) **release only after the checks and a ready listener**: parked workers are released only after (a), (b), (d) and (e) succeed **and** the allocation's own listener object is bound and listening (the backend owns it, so it checks that object directly rather than polling `ss`, precedent `gate12_launch.sh:487-493`); a failed check reaps the parked workers by token (4.2) and refuses the open. **[v6 Q6b] Per-start record before aggregation (R3 `:88`):** for each start the starter keeps the raw return code, the terminal source (remote script, ssh transport, local timeout or kill), the ACK or refusal line, and stdout and stderr as separate files (4.2 [v6 Q2a]; sha256 in 4.6), **before** it computes any fleet-level success (today the shell waits per dispatch and only then counts failures, `launch_fleet_manual.sh:442-467`). If the starter maps a post-launch failure to its own dispatch status, the child's raw exit status is still kept in the rig-side wait record. More tests: a **zero status without a positive ACK** (refused, as today's shell does at `:458-461`, and never counted as started-and-confirmed); a **missing configured slot** (no dispatch row at all): release refused, slot named; with Q2's status collision and late return (A21 (f), A12). **[v4 Q7]** Kept: a reachable rig whose worker is gone with no exit evidence is `NOT RECORDED`; an unreachable rig is `UNAVAILABLE` (4.5). **[v4 Q7]** The protocol stays at three new message types (`trial_complete` ends the session, `trial_boundary` keeps it, `boundary_ack` goes the other way); Beta R2 Q7 agrees, with A20's default envelope and A9d's mixed-version matrix kept. The old decoder refuses unknown message types (PROTO:62-72, 202-227), so the allocation checks and deployed parity (step 6) come before any new frame is sent | no GPU |
| 9a. **[v3 Q4]** One rig card: the 6.1 cold-path proof on ROCm; **[v6 Q3] M7 for that card type under `per_trial` (including the cache-folder `mkdir` under load), recording timeouts as well as latencies; this step sets the rig cards' `boundary_ack_timeout` (3.5, [v5.1 R6])** | **OWNER GO** (rig) |
| 9. Fleet measurement: first two trials with `per_trial` and the fault recorder on. **[v3 Q4] Records** per worker: pid, allocation and run, device and stack, cache path and compile decision, phase-4 dispatch-to-code timing, faults and recorder loss counters; and per run: commits, output hashes, process starts, launches and work per hour. `keep` on the rigs is a separate, later test and departs from decision 2 | **OWNER GO** (rigs) |

**Step 8 is DECIDED.** *Not chosen:* passing the id through `scripts/launch_fleet_manual.sh` for step 9.
`n_parallel` greater than 1 with an allocation is refused at `open()`.

### 8.3 Measurements owed

| Id | What | Sets |
|---|---|---|
| M1 | cancel request to abort recorded, 20 or more repeats per arrival point | when the trial row says `cancelled` |
| M2 | longest sub-stripe per card type and family | SIGTERM grace |
| M3 | gap between trials, median and maximum | idle limit |
| M4 | close start to all `RELEASED` **and to the final close report, with the `UNAVAILABLE` count when peer confirmation times out [v3 Q6]** | release bound, taken to the owner |
| M5 | host memory, VRAM and PageTables per trial, over 10 or more trials | any limit on study length |
| **M6 [v3 Q6, new]** | cancel request to reaper start, in each A21 arm, 20 or more repeats; **[v6 Q4a]** also reaper start to listener closed, to registry sockets closed and to first SIGTERM, including with the record store blocked (A21 (g)) | the observer period; **[v6]** shows the reap does not wait on storage |
| **M7 [v5 G2, new]** | `trial_boundary` send to accepted `boundary_ack`, per card type, in `keep` and `per_trial`, at trial start and after a mid-trial reconnect, 20 or more repeats; **[v6 Q3]** on the monotonic clock, with every outcome recorded, not only successes: `expired`, `late` (arrival vs dequeue), `dropped`, `send_failed`, and registrations within `boundary_ack_timeout` of the stage cutoff. Taken at 8.2 steps 7 and 9a | `boundary_ack_timeout` |

## 9. UNVERIFIED
- A real second trial on a surviving worker, on any GPU.
- The busy worker in a committed hybrid trial (3.2), and the heartbeat-before-register race: by reading.
- How a busy worker ends after SIGTERM: by reading.
- How CuPy treats a changed cache folder and an emptied kernel table inside a running process; where its compile decision is made.
- Whether a kernel kept in memory carries the L-7 risk.
- PLAN C's timings: quoted, not measured again.
- **[v3]** That overriding `to_dict` on `RegisterMessage` moves no pinned protocol gate (2.2).
- **[v3]** FF anchors (2.27, 2.32 section 14, 2.40, 2.50, `:1409-1412`): quoted from v2; FF is off limits to this session.
- **[v3]** The starting values 0.5 s (observer period) and 2 s (send timeout) are design choices, not measurements; M6 and M4 set them.
- **[v4]** That `threshold_provenance()` gives the same record when called before teardown as after it (3.6). The build checks it.
- **[v4]** How the `DECLARED_CHANGED` pins treat a further change to `_dispatch_pending`, which they already list (Q12).
- **[v4]** That a worker can miss a whole trial's admission and still be alive at the next one (3.5): by reading only; A24 covers it either way.
- **[v4]** The total reaper deadline and the start-resolution deadline have no numbers yet; M4 sets them.
- **[v4; v5 G3]** What the operating system does with connections still queued on a listener that is closed. v5 does not rely on it: the
  reaper drains the queue with non-blocking `accept` **before** it closes the listener (4.2 step 2 (b), (c)); a connection arriving after the
  last `accept` only needs to fail, which it does.
- **[v5]** That no live ledger returns `phase` as a string (s338a's probe limit). If one did, the keys would already be strings; v5's check (4)
  is correct either way, because both sides pass through the same JSON encoding.
- **[v5]** The worker exit codes that could collide with the pre-`nohup` codes 11, 12, 14 (4.2): by reading WORKER:3062, 3079 only.
- **[v5]** `boundary_ack_timeout`'s starting value 15 s is a design choice taken from `serve_read_deadline`, not a measurement; M7 sets it.
- **[v6 Q4b]** The blocking mode of a socket accepted from a non-blocking listener on VM101's and the rigs' Python (4.2 step 2 (a)); the build
  sets it explicitly and asserts it.
- **[v6 Q4a]** How long a record write can stall on VM101 storage (s349a P2 used a FIFO as a proxy); M6 with A21 (g) shows only that the reap
  does not wait on it.
- **[v6 Q3]** That deciding an ack's lateness by `FRAME_ARRIVAL_ATTR` (COORD:477, 6059-6060) covers every route an ack can take to the serve
  loop: by reading only; A24's dequeued-late arm tests it.
- Every new v4 code anchor, including those taken from Beta R2 (WORKER:1250-1252, 1277-1284; PROTO:62-72, 202-227), was re-read at
  `73e0f5d` in s336a. **[v5]** Every anchor v5 adds was re-read at `73e0f5d` in s341a: COORD:1816-1821, 3961-3968, 9132-9145, 9874-9876,
  10706-10710, 10816, 10825-10827, 10832, 11646-11666, 11801-11806; PROTO:63; WORKER:2882-2884, 3062, 3079; STEP1:783-787, 1402;
  `launch_fleet_manual.sh:187-188, 195-200, 212-216, 231-237, 393-395, 405-412`; `gate12_cache_join_gate.py:19-33`.

## 10. Questions for Michael **[v4, new; v5: one batch, in `OWNER_QUESTIONS_v5.md`]**

v5 changes no owner decision: option (b), decisions 1-4 of 2026-12-11 07:28 and D3 stand as written. The owner asked for any questions
in one batch (2026-12-13 16:58). They are in `OWNER_QUESTIONS_v5.md` (this folder), each with the lead's recommended answer. In short:

1. **(v4's question, kept.)** A failed checkpoint in allocation mode stops the **study** but does not fail the **trial**. Does that fit the
   D6.1 contract (`TEAM_ALPHA_D6_1_RETURN_TO_BETA.md:73-79`; STEP1:762-768; `X-STEP1-RESUME_R1_BETA_REVIEW.md:89`) as he intends it? Design
   default until he says otherwise: stop. Alternative offered: a flag-selectable rule that lets trial 2 start with the tail in memory and
   the gap recorded.
2. **(A, from s338a.)** Does option A (decision 3) cover, for the first build, every study-ending cause this design adds beyond a failed
   commit and a dead worker (4.5), each naming its cause?
3. **(B, from s338a.)** Is "completed" in decision 1 the coordinator's read-back of commit, delivery, clean-up and per-run provenance, before
   Step 1's ingest and checkpoint (3.5)?
4. **(C, from s338a N7.)** Does the CPU build (8.2 step 2) start on his go after the R3 request, rather than when Beta "settles" Q1, Q3, Q5?

Until he answers, the design follows the lead's recommendations, which are what this note already says.

**[v5.1 R7]** The batch now stands in `OWNER_QUESTIONS_v5_1.md` (this folder), which supersedes `OWNER_QUESTIONS_v5.md`: question 2 is
split per re-attack R7 into "died between trials", "quarantined at registration" and "unconfirmed at trial end", each with v5's default
(end the study, cause named) and, for the last two, a flag-selectable alternative off by default. The design default is unchanged.

**Owner answers (Michael, 2026-12-13 18:13, verbatim):** "1 yes. 2a yes. 2b yes. 2c yes for the first build, flag off. 2d yes for the first build, flag off. 3 yes. 4 yes, on my go after R3. Also open a master-list row now for recovery from the study-ending causes, so I am not left as the manual restart; name the row in the answers." The row is **B148** in `docs/TODO_CONSOLIDATED.md` (recovery from the study-ending causes of 4.5 and owner questions 2a-2d, option B, a later build; opened 2026-12-13, lands with this exchange). The design text is unchanged: it already followed these answers.

**[v6 O1] Owner, 2026-12-13 18:31** (quoted from brief s350a): no R4 design round; Beta reads v6 with the code at the before-commit review
(8.2 step 4); the CPU build (8.2 step 2) starts on his go.
