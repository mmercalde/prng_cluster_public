# Owner questions triage, 2026-12-07 (task todoG, main `f2da380`)

Input: `docs/TODO_CONSOLIDATED.md` sha256 `d703207e…` (todoE recount), section 1 "Owner questions open" (46 lines),
plus row A5 (Stage 2 Q1-Q4), which the todoF check found missing from the list (`CHECK_todoF.md` §4). 47 rows.
Nothing committed or pushed. No GPU, no rigs. No code changed.

## Prior record

1. Searches run:
   - `ls ~/distributed_prng_analysis/logs/e2e_session/OWNER_RULING_*` (118 files) and `OWNER_DELEGATION_*` (1 file).
   - `/bin/grep -il -- '<term>' OWNER_RULING_*` in that folder, one term set per question (e.g. `diagnostic harness`,
     `pm-record`, `s173_pre_split`, `PHASE_CAPTURE`, `dashboard`, `READY_C1`, `max_offset`, `fingerprint_hash`,
     `dropout|piece C`, `phone`, `PSU`, `macro|2^26`, `multi-trial`, `cutoff`, `input_profile`, `model-loader`,
     `F-PARITY|tolerance`, `TensorBoard|CD-18`, `Brief II|A12`, `U-34`, `crosscheck|G19`, `free keys|calibration`,
     `best_model|every family fails`, `F-W1`, `ConnectTimeout|required_inputs`, `run trees|below 0`,
     `parameter_advisor|s109h`, `operating contract`, `Observation Console`, `landing check`); each hit read by line.
   - The question text at its source, by line range: `DRAFT_STEP2_DIAGNOSTIC_HARNESS_20261122.md:163-167`,
     `docs/drafts/step2_repair_v1/READY_C1.md:33-35`, `READY_STEP2_WIRING_STAGE2_20261124.md:36-42` (on `930fa8b`),
     `docs/drafts/ch14_v1/PLAN_CH14_DIAGNOSTICS.md:296-304`, `docs/drafts/loop_v1/READY_LOOP_DIAG_2_20261123.md:236-242`,
     `docs/drafts/ch14_v1/PLAN_CH14_LEARNING_LOOP.md:249-257`, `docs/drafts/anchor_v1/STATUS_AND_PLAN_ANCHOR.md:233-241`.
   - The `docs/` prior-record set (`PROJECT_FILE_CATALOG`, `TB_RULING_*`, `PROPOSAL_*`, `CHAPTER_*`, audits, BACKLOG,
     LEADS, `docs/exchange/`) was not re-searched: every item here is already a row of the to-do list, which cites them.
2. Documents that settle a question: `OWNER_DELEGATION_retire_test_prediction_generator_20261202.txt`;
   `OWNER_RULING_defaults_20261123.txt` item 5 and the LEAD line; `OWNER_RULING_gemini_coder_20261207.txt` (lead
   proposal 14:12 item 4, owner "lets do it."). Precedents cited below do not settle their question by themselves.
3. Labels: every item is ALREADY RECORDED (a row of the list). The triage group is new.
4. Not searched: the host, ser8, the private repository, chat not written to a ruling file, project files outside
   the repository.

## Groups

- **ANSWERED**: a ruling or delegation on file settles it. Marked DONE/RULED in the list and the row.
- **LEAD-RECOMMENDS**: a low-stakes default with no effect on the yardstick or on design. One-line answer and why.
  The row stays open; the owner may say yes to all at once.
- **OWNER**: changes design, behaviour bearing on pools or hit rate, data used, or the build order.

Counts: ANSWERED 3, OWNER 21, LEAD-RECOMMENDS 23 (47 rows). Four OWNER rows (A5, B6, B22, B94) also carry
low-stakes parts; those parts get a lead recommendation and the row is counted OWNER.

## Table

| Row | Question | Group | Evidence |
|---|---|---|---|
| §0 root test (:88) | `test_prediction_generator.py` (12 fail): fix or retire | ANSWERED | `OWNER_DELEGATION_retire_test_prediction_generator_20261202.txt`: owner 2026-12-02 16:56 "…it should be retired?? your call"; Alpha: retire (`git rm`, by the owner's hand). Left: the owner's `git rm` (HAND) |
| A4 | Step 2 diagnostic harness Q1-Q5 | LEAD-RECOMMENDS | Land it as a tracked diagnostic, seeds 0, 1, 2; no Beta round (not a review class); Q1 and Q5 are overtaken by Step 2 running under WATCHER (B67: run 1, run 2c). Why: a diagnostic tool, no effect on pools. No ruling found |
| A5 | Stage 2 Q1 strict refuses Step 6's integer path; Q2 `holdout_quality` null under strict, Step 5 refuses | OWNER | Q1, Q2 decide whether a pool or a Step 5 run is produced. `READY_STEP2_WIRING_STAGE2_20261124.md:38-39` on `930fa8b`. No ruling found |
| A5 (part) | Stage 2 Q3 static check enough; Q4 same or separate Beta round | LEAD-RECOMMENDS (part) | Q3: run one real Optuna study-keying test when the code is ported; Q4: a separate Beta request with the port (the old bundle is frozen). Why: test method and review order. `:40-41` |
| A8 | PM record index disposition; do PM items belong on this list | OWNER | Project separation is scope. `OWNER_RULING_item4_20261125.txt:1` (HOLD until practice-streams is decided); no later ruling found |
| A9 | S173 v2 first-fault hooks (and S171 throttle): retire or re-apply | LEAD-RECOMMENDS | Retire with a record; the branch is kept (owner 2026-12-04 12:37 #5 "yes" to pushing `s173_pre_split_backup` to the private remote, `OWNER_RULING_s90_landing_20261204.txt:44-45`; the push itself not checked). Why: PWC non-certifying diagnostics, no pool effect |
| A10 | un-park RANGE-MINER per-phase capture | LEAD-RECOMMENDS | Keep it parked until a Stage 4 comparison needs the 10 fields; keep the folder (C13). Why: miner diagnostic capture, no pool effect. No ruling found |
| A12 | loop overview v1.1: land or drop | LEAD-RECOMMENDS | Land it with the status appendix re-pinned to current main. Why: docs only; Beta-endorsed (`X-LOOP-OVERVIEW_R1_BETA_REVIEW.md:56`, per the row). No ruling found |
| A17 | LL-7/LL-8 closing note: send or not | LEAD-RECOMMENDS | Send it. Why: a courtesy note; precedent owner 2026-11-25 21:45 "Land it" on the X-LL-SWITCHES R2 closing note (`OWNER_RULING_item4_20261125.txt:2`) |
| A24 | dashboard RANGE-MINER Phase B: wanted | LEAD-RECOMMENDS | No separate Phase B; fold the miner view into the Observation Console track (owner 2026-11-30: required, ser8 host, `OWNER_RULING_observation_console_20261130.txt:2-3`). Why: display only |
| B1 | Step 2 launcher C1 left-outs (READY_C1 Q1) | LEAD-RECOMMENDS | Delete the launcher's `scp` code push to three hard-coded IPs (code reaches the rigs through the rig code sync) and fix or remove `--legacy-scoring` as one small item. Why: hygiene; no-hardcoding rule. `READY_C1.md:33` |
| B2 | Step 2 on a 0-row generation or an all-rejected study (READY_C1 Q3) | LEAD-RECOMMENDS | Refuse both. Why: an empty input carries no signal; refusing changes nothing on valid data. `READY_C1.md:35` |
| B3 | W1: the Step 3 label recipe under applied settings | OWNER | Labels feed Steps 4-5 and so the pools. `BRIEF_STAGE1_STAGE2.md:36` (per the row). No ruling found |
| B4 | keep tuning the inactive `max_offset` | LEAD-RECOMMENDS | Take `max_offset` out of Step 2's search while `best_offset` is constant 0, recorded; re-add it when an offset is used. Why: no step reads it. No ruling found |
| B5 | Step 2 config digest in Step 5's `fingerprint_hash` | LEAD-RECOMMENDS | Yes. Why: traceability (CLAUDE.md §1 rule 9, `OWNER_RULING_file_hash_policy_20261202.txt`). No ruling on this point found |
| B6 | piece C: candidate defaults, strict-win rule; `--dropout` record or refuse | OWNER | Which settings win feeds Step 5 and the pools. Part: `--dropout`: record it (lead), as R-22 R2 shows the override on the chosen side (`OWNER_RULING_r22_package_finish_20261207.txt:1`); not a ruling on piece C |
| B7 | learning-loop Q1 (LL-2 default after one win), Q2 (LL-11 skip-shape carrier), Q6 (count evening draws), Q7 (windows in batches) | OWNER | Data used (Q6) and loop design. `PLAN_CH14_LEARNING_LOOP.md:249-257`. No ruling found |
| B8 | Chapter 13 `--c13-model-loader canonical` as the default | OWNER | Which model Chapter 13 grades decides the regime signal. No ruling found |
| B9 | F-PARITY tolerance for computed features (worst 9.4e-4) | ANSWERED | `OWNER_RULING_defaults_20261123.txt` item 5 ("the lead sets and records it; no owner ruling needed") and its LEAD line: 1e-3 absolute; metadata-backed fields and labels exactly equal. 9.4e-4 is inside it |
| B12 | selfplay `input_profile` default for the first approved episode | OWNER | Selfplay design. `DESIGN_SELFPLAY_NN_20261127.md:375` (per the row). No ruling found (B44's ruling does not cover it) |
| B22 | Chapter 14 Q3 (degrading selfplay trend: stop or other); Q4 (exclude `actual_mean`/`actual_std` by default, retrain) | OWNER | Q4 changes the model inputs; Q3 selfplay behaviour (cf. owner 2026-12-07 B44 Q4 "self play should restart", `OWNER_RULING_b44_selfplay_questions_20261207.txt:3`). `PLAN_CH14_DIAGNOSTICS.md:299-300` |
| B22 (part) | Q2 prune delete or move; Q5 retry pins; Q6 compare-models retry; Q7 TensorBoard; dead-unit default; `training_health_log` | LEAD-RECOMMENDS (part) | Q2 move; Q5, Q6 moot while Step 5 retries are 0 (`OWNER_RULING_step5_retries_0_20261205.txt:2`); Q7 not now; dead-unit: the new `always_negative_preact`; `training_health_log` on. Why: diagnostics only |
| B26 | Brief II Q2-Q7 and shortcut A12 | OWNER | Step 1 window domain and who may propose windows. `STATUS_AND_PLAN_ANCHOR.md:235-241`. Q1 answered 2026-11-23 (`OWNER_RULING_brief2_goes_ahead_20261123.txt`); Q2-Q7 not |
| B27 | one-card macro view, 2^26 or 2^28 seeds per window | OWNER | Sieve size changes the survivors. No ruling found |
| B32 | multi-trial switched Step 1 search, D1-D7 | OWNER | Step 1 design. `OWNER_RULING_next_work_20261126.txt:23` names multi-trial dispatch only as prior record of item 5; not D1-D7 |
| B33 | grader Q4, optional real-time cutoff | LEAD-RECOMMENDS | Not now; it stays default off and is added only if a run needs it. Why: no effect on grading as built. No ruling found |
| B37 | U-34, a miner worker per trial: which option | OWNER | Miner launch-path design. Owner 2026-12-04 16:36 on speed only (`OWNER_RULING_s90_landing_20261204.txt:50`); the option is not ruled |
| B47 | does a PSU replacement belong on this list | LEAD-RECOMMENDS | Yes, as an owner HAND row; the card-run rule while VM100 is in use stays. Why: the owner's hardware; no effect on TFM design |
| B50 | phone key in the Kamrui's `authorized_keys`: keep or reverse | LEAD-RECOMMENDS | Keep it; `authorized_keys.bak_20261202` reverses it. Why: the owner asked to fix phone access ("yes- fix the phone", `OWNER_RULING_phone_outside_ports_20261202.txt:3`); that line covers the config repoint, not the key |
| B75 | cross-check settings (16 blocks, 1e-12) and G19's hard-coded 1e-12 | LEAD-RECOMMENDS | Keep 16 and 1e-12; G19 reads the same setting. Why: one tolerance, no hardcoding. The cross-check itself was ruled (`OWNER_RULING_item7_s105a_3q_20261205.txt:4`), not these values |
| B87 | s109h Q1-Q4 (Q5 answered) | LEAD-RECOMMENDS | Q1 accept; Q2 keep the Strategy Advisor skip under --no-llm; Q3 skip `stop()`; Q4 reword the `info` description. Why: follows the --no-llm ruling (`OWNER_RULING_s109b_5q_20261205.txt:4`) |
| B93 | item 7 Q1-Q4 | LEAD-RECOMMENDS | Q1 keep `[]`; Q2 refuse; Q3 refuse; Q4 add the dataset prefix. Why: Q2 follows R7, Q3 follows F5 (`OWNER_RULING_item7_19q_20261205.txt:13`, `:23`); neither settles the exact question |
| B94 | Step 5 failed-family Q4: all families fail, exit 0 with the previous pass's files | OWNER | Decides whether stale models reach Step 6's pool. The B44 ruling (`OWNER_RULING_b44_selfplay_questions_20261207.txt:3`) is for selfplay only |
| B94 (part) | Q2 clear model files; Q3 refuse a line without `r2`; Q5 record each family | LEAD-RECOMMENDS (part) | Yes to all three. Why: fail closed; no stale model file in a failed family's archive |
| B95 | F-W1, WATCHER fails open when preflight raises | LEAD-RECOMMENDS | Fail closed: halt and report. Why: a crashed check is not a pass; no effect on a good run. No ruling found |
| B96 | ssh `ConnectTimeout` (Q2); who fixes manifests' `required_inputs` (Q3) | LEAD-RECOMMENDS | Q2 add `ConnectTimeout` to both; Q3 an agent drafts, the owner hand-lands (`agent_manifests/` is hand-landed). Why: a timeout; file ownership |
| B99 | Q3 (a value below 0); old run trees | LEAD-RECOMMENDS | Below 0 means off; leave old run trees as they are. Why: fail safe; precedent "Older run trees ... are left as they are" (`OWNER_RULING_step0_build_20261128.txt:3`, a different file) |
| B104 | s103i plan, pick E (operating-contract wording) | OWNER | Whether selfplay runs continuously is design. Owner 2026-12-04 17:16 "the operting contract is tenative" (`OWNER_RULING_s90_landing_20261204.txt:54`) does not pick E |
| B115 | Observation Console O0 Q1-Q4 | LEAD-RECOMMENDS | Q1 recorder output only, no new GPU reads; Q2 yes, host `/training`; Q3 yes, a durable record of applied values; Q4 aggregate only, no pool contents. Why: keeps recorded rules; rule 9. No ruling on these found |
| C15 | landing check Q1-Q8 | LEAD-RECOMMENDS | Land check C7 with the s100r2 widened rule; audit reports count as disposition records; the /mnt/scratch scan runs at each landing. Why: tooling. Landing check itself ruled (`OWNER_RULING_todo_landing_check_and_dupes_20261201.txt`) |
| §3(b) :574 | activate `draw_ingestion_daemon.py` on live draws | OWNER | Data used. No ruling found |
| §3(d) :611 | Phase 3B, Step 5 trees in parallel: when | OWNER | Build order (`OWNER_RULING_next_work_20261126.txt:24-27`; "item 5 after", `OWNER_RULING_architecture_reference_20261128.txt:2`) |
| §3(e) :633 | node watchdog / auto-restart layer | OWNER | Auto-restart meets the no-reboot rule (rebooted rigs come back as Ubuntu). No ruling found |
| §3(e) :634 | web dashboard auto-start with WATCHER | LEAD-RECOMMENDS | Fold into the Observation Console on ser8; no auto-start from WATCHER on VM101. Why: display only |
| §3(e) :635 | `run_status.json` push or status endpoint | LEAD-RECOMMENDS | Fold into the Observation Console as one of its read sources. Why: monitoring only |
| §3(e) :637 | Gemini as a builder: gemini in the default ROUTE_ORDER; standard Gemini CLI for bulk reading | ANSWERED | `OWNER_RULING_gemini_coder_20261207.txt`: lead proposal 14:12 item (4) "route builds to Gemini first, Claude fallback; … bulk reading to the standard Gemini CLI on copies", owner "lets do it." Left: the CLAUDE.md "Gemini reviews" edit (HAND) |
| §3(f) :664 | PRNG registry experiments (xorshift variants, `java_lcg_xor`) | OWNER | Step 1 search scope. No ruling found |
| §3(f) :665 | digit-triplet frequency drift probe | OWNER | Data used. No ruling found |
| §3(f) :666 | PA Pick 3 follow-up sweep | OWNER | Data used. No ruling found |
| §3(f) :668 | post-sweep analyses (4 entries) | OWNER | Data used (run data). No ruling found |

## Effect on the section 1 counts

QUESTION (46) plus A5 (was NONE) = 47 rows: OWNER 21, LEAD-RECOMMENDS 23, ANSWERED 3. ANSWERED rows: §0 root
test → HAND (the `git rm`); B9 → DONE; §3(e) Gemini → HAND (the CLAUDE.md edit). Totals: OWNER 21, LEAD 23,
HAND 16, NONE 89, DONE 85; the rest unchanged; 405 rows. A5's earlier class is inferred (it is in none of the
QUESTION/HAND/CLEANUP lists; its row names no fleet work); the STATUS_A file was not available to confirm it.
