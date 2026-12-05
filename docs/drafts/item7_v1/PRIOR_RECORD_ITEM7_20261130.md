# PRIOR RECORD · Item 7, the standing walk-forward gate · 2026-11-30

Read-only prior-record pass by a Team Alpha agent, worktree at `2eb65de`. Nothing was run but reads and searches.
No code, no GPU, no ssh, no network, no relay. No draw value is printed.

**Yardstick.** Nothing here measures hit rate. TFM's hit rate against `k/1000` on unseen draws for any setting the
gate would compare: **UNAVAILABLE**. The one counted grade on record (run H, one frozen pass) is a measured null for
that declared configuration only (`docs/drafts/e2e_v1/RESULT_E2E_GRADE_RUNH_20261123.md:225-230`).

Abbreviations: RUL = `/home/michael/distributed_prng_analysis/logs/e2e_session/` (main tree, git-ignored).
MT = main tree `/home/michael/distributed_prng_analysis/` (untracked files read there, read only).

## Prior record

### 1. Searches run

All in this worktree (`2eb65de`) unless marked. `/bin/grep` is used so `.json` is not skipped.

| # | Command (scope) | What it found |
|---|---|---|
| S1 | `/bin/grep -rniE "standing walk-forward\|walk-forward gate\|item 7\|BOOTSTRAP\|held-back\|holdout slice\|multiple.tries\|look-elsewhere\|rollback\|roll back\|stop switch\|kill switch\|incumbent\|challenger\|champion" --include=*.md docs CLAUDE.md AGENTS.md` (archive dropped) | 70+ files; the ones that decide or design are in §2 |
| S2 | `ls RUL \| grep OWNER_RULING`, then read 11 ruling files in full | §2 rows R1-R18 |
| S3 | `/bin/grep -niE "item 7\|walk-forward\|BOOTSTRAP\|held\|incumbent\|challenger\|chance\|k/1000\|approv\|rollback\|stop switch\|N1" docs/exchange/sync/*.md` | sync/1-4 |
| S4 | `/bin/grep -niE "item 7\|walk-forward\|BOOTSTRAP\|approv\|N1\|rollback\|stop\|record-only\|Q12\|counted grade" docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md`; read §3.5, §3.8, §3.10, §7, §8, §9 | §2 rows P1-P7 |
| S5 | KPI governance: `/bin/grep -niE "BOOTSTRAP\|CALIBRAT\|walk-forward\|minimum\|exit\|transition\|rollback\|override\|kill\|freeze"` over `docs/PROPOSAL_WATCHER_KPI_GOVERNANCE_STATES_v1_1.md`, `_v1_2_ADDENDUM.md`, `docs/TB_RULING_S176_WATCHER_KPI.md`, `S177`, `S178`, `S179`; read S176 §5, §9, Phase C; S179 §2.1, §8 | §2 rows K1-K8 |
| S6 | `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:1-80`; `docs/CHAPTER_13_AUDIT.md:85-95, :175-215` | §2 rows C1-C5 |
| S7 | Walk-forward driver: `git show --stat 50cd683`; `git log -- scripts/diagnostics/e2e_walk_forward.py`; read `:1-84`, every `add_argument` (`:403-496`), `:809-834`; grep `counted\|DEVELOPMENT\|compare\|baseline\|incumbent\|variant` | §2 rows W1-W4 |
| S8 | Grader `scripts/diagnostics/e2e_grader.py:1-230` (rules R1-R26) | §2 row W5 |
| S9 | `/bin/grep -rnE "held-back block\|reserved for the gate\|Reserve the historical\|rule C\|previously.inspected\|selection block" --include=*.md docs` | cheap-screen design, WF guide, grader drafts |
| S10 | Beta loop review: found only in MT (`find / -name "X-LOOP-OVERVIEW*"`); `git ls-files --error-unmatch` says untracked; read Q1 item 1 and Q3 | row B1 |
| S11 | `docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md` grep `walk-forward\|gate\|approv\|rollback\|bootstrap\|incumbent\|candidate\|held\|reserve` | row O1 |
| S12 | Stop and rollback in code: `/bin/grep -rnE "rollback\|learned_policy_active\|def promote\|halt\|kill.switch" --include=*.py .`; `agents/safety/kill_switch.py`; `chapter_13_orchestrator.py:74-75, :205-211`; `chapter_13_acceptance.py:635, :818-860`; `watcher_policies.json` `auto_approve\|test_mode\|cooldown` | rows X1-X4 |
| S13 | `/bin/grep -niE "walk-forward\|item 7\|gate\|incumbent\|challenger\|held\|reserved\|multiple\|approv\|rollback"` over `docs/LEADS.md`, `docs/BACKLOG.md`, `docs/research/chapter14/TFM_CHAPTER14_RESEARCH_PROPOSAL_v2_0.md`, `docs/drafts/selfplay_nn_v2/DESIGN_SELFPLAY_NN_20261127.md`, `docs/TFM_RESEARCH_PHILOSOPHY_AND_MINDSET.md`, `docs/PROJECT_FILE_CATALOG.md` | rows H1-H4; LEADS, BACKLOG, CATALOG: no item-7 hit (keyword hits read, all on other subjects) |
| S14 | `/bin/grep -rnE "person approves\|human approval\|Human approval" --include=*.md docs CLAUDE.md AGENTS.md` | rows A1-A6 |
| S15 | Power / draws needed: `/bin/grep -rniE "how much data\|enough draws\|power\|minimum detectable\|draws needed" --include=*.md docs` | rows D1-D3 |
| S16 | `docs/TODO_CONSOLIDATED.md` lines 1-60, `:166-169`, `:270-278`; grep `G7\|LL-16\|Phase 3A\|promote\|R-22` | rows T1-T5 |
| S17 | `docs/drafts/loop_v1/AUTONOMY_SWITCH_MAP_20261123.md` grep `G7\|G8\|G9\|LL-16`, read `:247-264` | rows G1-G3 |
| S18 | Item 4 off-vs-on acceptance: `docs/drafts/item4_v1/READY_ITEM4B_20261129.md:228-240`; `READY_ITEM4_FIX1_20261128.md:188-196` | row I1 |

### 2. Documents found that decide, authorise, schedule, record or design part of item 7

Labels: **AR** = ALREADY RECORDED; **NEW**; **CONFLICTS** = CONFLICTS WITH THE 2026-11-30 RULING.

#### Owner rulings (RUL, git-ignored)

| # | Where | What it says | Label |
|---|---|---|---|
| R1 | RUL/`OWNER_RULING_no_manual_approval_20261130.txt:1-6` | The ruling under study. Gate approves, not a person; item 6 loop requests record-only; approve command only a test hook and emergency override; regime route waits for item 7; BOOTSTRAP left at 30 counted grades (configurable), built with item 7; 13:14: three safeguards (a) held-back slice or multiple-tries bar, (b) beat incumbent AND `k/1000` on unseen draws with enough draws, (c) N1 record, rollback of last change, one stop switch. `:5` asks for a tracked TODO line | source |
| R2 | RUL/`OWNER_RULING_architecture_reference_20261128.txt:2` | "6 item 7 widened to the standing walk-forward gate on back draws" | AR |
| R3 | same file `:3` | "Build the smallest version of each link that makes the loop run, then let runs drive changes" | AR (bears on item 7 v1 size) |
| R4 | RUL/`OWNER_RULING_item4c_and_offon_20261129.txt:2` | Step 2 off-vs-on is the first acceptance case of the item 7 gate; `--step2-apply` stays default off until it passes; item 4 closes when it passes | AR |
| R5 | RUL/`OWNER_RULING_item3_scope_20261127.txt:8` | NN-Q, NN-A not gates; the NN "is judged like the tree models, by the walk-forward on unseen draws (to-do item 7)" | AR |
| R6 | RUL/`OWNER_RULING_item6_questions_20261130.txt:2` (Q3) | "the loop stops for approval; owner runs --approve-loop ..., then restarts --loop" | **CONFLICTS** (R1 `:1` says it supersedes Q3) |
| R7 | RUL/`OWNER_RULING_item6_build_after_r3_20261130.txt:1` | "Q12 ... asked to be explained; not yet decided" | AR, now answered: R1 `:2` "Q12 = yes" |
| R8 | RUL/`OWNER_RULING_watcher_applied_record_20261130.txt:1` | N1: append-only record of applied values incl. `old value`; built inside item 6; switch default off; "Nothing in TFM decides from it" | AR as the record of safeguard (c). **CONFLICTS** if rollback reads `old value` from N1 to decide what to restore, and if automatic apply may run with N1 off (owner Q6) |
| R9 | RUL/`OWNER_RULINGS_pending_list_20261124.txt:16` (4b) | "a person approves each proposed window for now; switch to WATCHER applying within owner-set limits once the walk-forward shows the proposals help" | **CONFLICTS** ("person approves" superseded); "owner-set limits" not set anywhere found (owner Q8) |
| R10 | same file `:14` (#3) | Selfplay is the sandbox and reports; WATCHER, fed by ML/NN results, changes settings | AR |
| R11 | same file `:25` | Next walk-forward run = `01_sieve_on` vs `00_base`; GPU go asked after cost. Result not found (`docs/exchange/sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md:292-296`, UNVERIFIED whether it ran) | AR |
| R12 | same file `:32` | Cheap screen may pick windows by hits on a selection block "before the held-back block; never on the held-back draws" | AR (precedent for safeguard a) |
| R13 | RUL/`OWNER_RULING_selfplay_contract_not_binding_20261123.txt:2-4` | Contract not binding; lead keeps one rule as a setting: "a candidate is never judged on the draws it is later tested on" | AR (safeguard a) |
| R14 | RUL/`OWNER_RULING_e2e_Q1_20261123.txt:2` | Run H: midday counted (904), evening reported not counted; "one counted test = learned pool vs chance, one-sided 5 percent" | AR for a frozen pass. The two-part bar (incumbent AND chance) is NEW |
| R15 | RUL/`OWNER_RULING_next_work_20261126.txt:12` | Release rule C: new draws graded against sealed pools first; backlog since 2026-02-26 midday is development data; a counted test starts from a date the owner picks | AR (decides which draws can be "unseen") |
| R16 | same file `:16` | All draws from 1992-04-13 onward go into the dataset when the scraper is built | AR. The run-H dataset file starts 2000-01-01 (read of `~/skipsw_run_thr3030/daily3.json`, 18,068 rows); which file the gate uses: UNVERIFIED |
| R17 | same file `:23` | Old list: "7 walk-forward comparison" | AR (widened by R2) |
| R18 | TODO `:42` citing `OWNER_RULING_outcome_log_before_item6_20261130.txt` | Order 4c → K1+K2+K5 → item 6 (+K3) → item 7 | AR |

#### Tracked project records

| # | Where | What it says | Label |
|---|---|---|---|
| T1 | `docs/TODO_CONSOLIDATED.md:53` | Item 7 row: NOT BUILT; driver `50cd683`; records the 2026-11-30 ruling and three safeguards; "BOOTSTRAP is left automatically at 30 counted grades. Other acceptance details are the owner's" | AR (rule 8 tracked line is in place) |
| T2 | same `:51` | Item 6: loop requests record-only (two default-off Chapter 13 settings); approve command a test hook only; N1 inside | AR |
| T3 | same `:39` | Item 4 closes when off-vs-on walk-forward passes as item 7's first acceptance case; 4c lands before the first counted `on` run | AR |
| T4 | same `:57-59`, `:169` | Chapter 14 diagnostic-guided research after item 7, judged by the walk-forward gate; needs R-22, D-23/G11, G7-G9/LL-16, items 6 and 7 | AR |
| T5 | same `:275` | Old entry "Walk-forward simulation", TM S148→S154, OWNER | AR (older form of the same subject) |
| T6 | same `:44` | Audit-only triggers still reach the approval call; close before the counted route uses the orchestrator | AR (a precondition of automatic apply) |
| I1 | `docs/drafts/item4_v1/READY_ITEM4B_20261129.md:237-239`; `READY_ITEM4_FIX1_20261128.md:193-194` | Off-vs-on: "walk-forward on back draws, off vs on, on the same unseen draws and the same `k`, against `k/1000`" | AR |
| A1 | `CLAUDE.md:61-63` (learning loop 8, 9) | "Walk-forward on back draws is the gate" (AR). "A person approves each change for now." | **CONFLICTS** (point 9) |
| A2 | `AGENTS.md:50-53` | Walk-forward on back draws is the gate; contract amendment governs | AR (no "person approves" line found in AGENTS.md) |
| C1 | `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:15-26` (owner amendment v1.2) | Promotion gate = walk-forward on back draws selfplay did not score itself on, against active settings; selfplay never sees "the back draws reserved for the gate"; KPI triggers audit-only "until a walk-forward baseline exists" | AR (safeguard a, the comparison) |
| C2 | same `:39-74` (body) | Chapter 13 "SOLE AUTHORITY" over promotion; WATCHER "NEVER: Decide promotion" | **CONFLICTS** (the gate decides, WATCHER applies). Body not binding (R13) |
| C3 | `docs/CHAPTER_13_AUDIT.md:183-186` (S1) | Retrain without human approval is SWITCHED-OFF-BY-RULING; `requires_approval=True` (`chapter_13_triggers.py:369`); no production auto-execute path | **CONFLICTS** (ruling lifts S1 for the gate route) |
| C4 | same `:188-192` (S2) | KPI triggers audit-only until calibrated (BOOTSTRAP); "The ruled repair needs a walk-forward baseline, which S179 `:546` ties to S172 Phase 7 scheduling" | AR (BOOTSTRAP); **CONFLICTS** on the exit rule (30 grades, no calibration) |
| C5 | same `:194-198` (S3) | Applying an LLM parameter proposal: switched off; needs apply function (B12), bounds per parameter (B17), `record_applied_changes` + `increment_run` callers | **CONFLICTS** only if an LLM proposal can be a challenger (owner Q8) |
| C6 | same `:88-90` (B3) | Rolling Hit@K repair authorised, audit-only until a walk-forward baseline exists; "no threshold may be chosen yet" | AR; the 30-grade count is a count, not a KPI threshold (owner Q4) |
| K1 | `docs/TB_RULING_S176_WATCHER_KPI.md:387-418` (§5.1) | BOOTSTRAP: performance KPIs recorded, never dispatch | AR |
| K2 | same `:422-436` (§5.2) | CALIBRATING: entered "once enough historical walk-forward or prospective observations exist"; shadow mode; "human review remains required" | **CONFLICTS** (ruling goes from BOOTSTRAP to real requests at 30 grades, gate approves) |
| K3 | same `:440-457` (§5.3) | GOVERNED evidence: adequate observation count, stable baseline across folds, false-trigger rate, cooldown, hysteresis, "safe rollback path" | "safe rollback path" AR as a named need; the bundle as an entry bar **CONFLICTS** |
| K4 | same `:799-821` (§9) | Not approved: any replacement hit-rate threshold now; 5% as minimum; random 2% Top-20 as healthy | AR (the gate's bar is chance, not a KPI threshold) |
| K5 | same `:692-727` (Phase C) | Causal walk-forward: nothing from draw t or later enters training, features, window choice, scoring, thresholds, pools for t | AR (leak rule) |
| K6 | `docs/PROPOSAL_WATCHER_KPI_GOVERNANCE_STATES_v1_1.md:44-51`, `:489` | Three states; "no count/stability bar is chosen here"; "Phase C walk-forward deferred to post-S172 Phase 7" | **CONFLICTS** (30 is a count bar; schedule) |
| K7 | `docs/TB_RULING_S179_IMPLEMENTATION_AUTH.md:525-532` | "BOOTSTRAP by default ... no autonomous retraining enabled" | **CONFLICTS** |
| K8 | same `:546` | "Do not launch the historical walk-forward until S172 Phase 7 scheduling permits it" | **CONFLICTS** with build order R2 (item 7 at pos 6; Phase 7 soak not run, TODO §3(a)) |
| K9 | same `:356-369`; `_v1_2_ADDENDUM.md:301-327` | Privileged `--manual-governance-override` with ledger events for manual runs | AR (fits "emergency override" in R1 `:2`) |
| K10 | same `:79-101` (§2.1) | `audit_only`: create no pending request | AR (built into item 6 via Q12) |
| P1 | `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:128` | "CHANGES A RULING: None. Human approval stays." | **CONFLICTS** |
| P2 | same `:792` | "Promotion authority stays with the standing walk-forward gate and human approval" | **CONFLICTS** |
| P3 | same `:797-839` | Q12 "still open" | AR, answered by R1 `:2` |
| P4 | same `:348-383` (§3.5) | Audit-only at creation for loop calls under BOOTSTRAP | AR |
| P5 | same `:384-415` (§3.6) | Bound approval route `--approve-loop` | AR (kept as test hook per R1) |
| P6 | same `:497-503` (§3.8) | "Whether a shifted split or a reused sieve window changes unseen-draw hit rate is for item 7's walk-forward comparison" | AR (an item 7 measurement) |
| P7 | same `:757-771` (§7) | Preconditions of a counted route: P6 owner yes to first counted publication and start date; P7 owner-declared target list, primary pool size, abstention rule | AR, open (feeds the pass bar) |
| P8 | same `:534-560` (§3.10) | N1 design: `old_value` = previous effective value; `applied: true` only for effective rows | AR (the data a rollback would need) |
| O1 | `docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md:44-45`, `:76-78`, `:97`, `:108-110` (architecture reference per R2-file `:1`) | Gate on "reserved back draws" vs active settings; selfplay must not use gate-reserved draws | AR (safeguard a) |
| O2 | same `:47`, `:78` | "Human approval for now"; "passing candidate -> authorized decision / human approval -> WATCHER" | **CONFLICTS** |
| B1 | MT/`docs/exchange/from_beta/X-LOOP-OVERVIEW_R1_BETA_REVIEW.md:64` (untracked) | Beta's gate shape: reserve outcomes before selfplay discovery; candidate and pinned active settings on the same draw IDs, same cutoff, pool rules, predeclared comparison; carry effective settings into the WATCHER handoff; KPI actions need a walk-forward baseline and owner authorization | AR (suggestion; not adopted, sync/2 `:316-318`) |
| B2 | same `:45` | "The owner's candidate-versus-active comparison on reserved back draws is still unwired"; `selfplay_window()` has only a self-test caller | AR |
| Y1 | `docs/exchange/sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md:288-320`, `:361` | Item 7: no plan or design document; acceptance OWNER DECISION OPEN; apply step G7-G9/LL-16 assigned to no item | AR (partly answered by R1) |
| Y2 | `docs/exchange/sync/3_BETA_REPLY_SEQUENCE_20261129.md:42-44`; `4_ALPHA_NOTE_SEQUENCE_20261129.md:15-17` | Item 7, then off-vs-on as its first acceptance case, then item 5 | AR |
| G1 | `docs/drafts/loop_v1/AUTONOMY_SWITCH_MAP_20261123.md:247` (G6) | Walk-forward, vote and grade harnesses have no manifest; 0 of their switches are WATCHER-reachable | AR (open gap for "apply through WATCHER") |
| G2 | same `:248-250` (G7-G9) | Apply step writing a new run record; call `record_applied_changes`/`increment_run`; prove effect per switch | AR, unassigned (owner Q9) |
| G3 | same `:264` (G18) | "Human approval stays the default" | **CONFLICTS** |
| A3 | `docs/CHAPTER_13_IMPLEMENTATION_PROGRESS_v1_2.md:432`, `:464` | Extension #3 autonomous trigger execution "Deferred"; v1 requires human approval | **CONFLICTS** (old progress record) |
| H1 | `docs/research/chapter14/TFM_CHAPTER14_RESEARCH_PROPOSAL_v2_0.md:42` | Gate = walk-forward on back draws reserved from selfplay, vs active settings | AR |
| H2 | same `:44` | "currently a person approves each change" | **CONFLICTS** |
| H3 | same `:20`, `:148`, `:238-242` (§5.11) | Reusable holdout and anytime-valid inference named as research; "no new gate" | AR (bears on safeguard a; research only) |
| H4 | `docs/drafts/selfplay_nn_v2/DESIGN_SELFPLAY_NN_20261127.md:19-20` | NN judged by item 7 walk-forward | AR |
| H5 | `docs/TFM_RESEARCH_PHILOSOPHY_AND_MINDSET.md:143`, `:153`, `:157` | Practice streams for selfplay; changes no gate | AR |

#### Code and draft designs (facts read, not run)

| # | Where | What it says | Label |
|---|---|---|---|
| W1 | `scripts/diagnostics/e2e_walk_forward.py:3-5`, `:82-84` | DEVELOPMENT driver, "NON-CERTIFYING ... it can never produce a counted verdict" | AR. A counted gate needs a counted route: NEW |
| W2 | same `:7-45` | Blocks, origins, per-origin train/labels/training, learned vs unlearned arm, `--model-choice`, sealed votes, leak checks L1-L6 (exit 4) | AR (safeguard a leak rules exist per origin) |
| W3 | same `:403-496` (all options) | No option for a pair of settings (incumbent vs challenger); arms are learned/unlearned/per-family | AR by Beta B2; a settings-vs-settings comparison is NEW |
| W4 | same `:809-834`; `e2e_walk_forward_selftest.py:730-740` | `selfplay_window(frame, i)`: validate on block i−1, use on block i, seal b_i; self-test caller only. Selftest 108/108 at `7cac105` (commit message) | AR |
| W5 | `scripts/diagnostics/e2e_grader.py:43-106` | R7 expected hits `Σ k_t/1000`; R8 exact Poisson-binomial one-sided p; R9 pool size, period, abstention, comparison declared first; R10 multiplicity, Bonferroni or Holm; R12 paired comparison on common draws, McNemar only when `k_t` equal, else "not tested: unequal budget"; R13 counted mode refuses a grade block overlapping `previously_inspected_blocks`; R22 `--mode counted\|development` | AR: the grader already holds most of safeguard (b) and the multiple-tries option of (a). Header `:5` "DRAFT, uncommitted" is stale (file is landed, last `fe5ac3b`) |
| D1 | `docs/drafts/anchor_v1/DESIGN_CHEAP_SCREEN_20261123.md:234-241` | Confirmation: one winner declared first, tested once, m = 1; selection paid by never grading the selection block again. Draws needed (one-sided α 0.05, power 0.8): k 20 at λ 1.5 → 1,550, λ 2 → 500. Step 1 holdout `[14454, 18068)` is DEVELOPMENT only "because they have been looked at" | AR (draft) |
| D2 | `docs/drafts/e2e_v1/RESULT_E2E_GRADE_RUNH_20261123.md:225-226` | 904 draws at k ≈ 20 need about 1.45× chance to reach 5 % | AR |
| D3 | `docs/drafts/miner_skip_switch_v1/PLAN_MULTITRIAL_SWITCHED_SEARCH.md:230-231` | 2 % vs 3 % at k 20 needs about 1,400 unseen draws per arm, about two years | AR (draft) |
| X1 | `chapter_13_acceptance.py:818-860` (`promote_candidate`) | Writes `learned_policy_active.json`; this function keeps no copy of the old policy (read) | Rollback of an applied change: **NEW** (no rollback found in code) |
| X2 | `chapter_13_acceptance.py:635`; `docs/CHAPTER_13_AUDIT.md:198`; `watcher_policies.json:45` | `record_applied_changes` has no caller; `cooldown_runs: 3` is vacuous | AR |
| X3 | `agents/safety/kill_switch.py:60`; `agents/watcher_agent.py:156, :391, :1159`; `chapter_13_orchestrator.py:74-75, :205-211` | Halt files exist: `/tmp/agent_halt` (global) and `.chapter13_halt` | AR (pieces). "One switch that stops all automatic changes": **NEW**. A halt file under `/tmp` is gone if `/tmp` is cleared (a 2026-11-22 crash wiped `/tmp`: UNVERIFIED here, from memory note only) |
| X4 | `watcher_policies.json:7, :102`; `agents/watcher_agent.py:3842-3861` | Auto-approve exists only with `test_mode` and `auto_approve_in_test_mode`, both false | AR |

#### Items the ruling raises that no document records

| # | Item | Label |
|---|---|---|
| N1 | The gate is the approver: pass → WATCHER applies automatically; fail → record and drop | NEW (only R1 and T1) |
| N2 | Two-part pass bar: beat the incumbent AND `k/1000` on unseen draws | NEW as one bar (parts AR: W5 R8, R12) |
| N3 | Held-back slice no challenger ever sees, or a multiple-tries bar | Parts AR (C1, O1, R12, R13, W5 R10/R13, D1); as a standing gate rule NEW |
| N4 | Roll back the last applied change | NEW (K3 names the need only) |
| N5 | One stop switch for all automatic changes | NEW (halt files exist, X3) |
| N6 | BOOTSTRAP left automatically at 30 counted grades, configurable | NEW; CONFLICTS with K2, K6, K7, C4 |
| N7 | On a request, train a challenger | NEW (request routes exist; gate-side training does not) |

### 3. Label counts

- Ruling and record rows in §2 (R2-R18, T, I, A, C, K, P, O, B, Y, G, H, W, D, X): **77**, plus R1 (the source).
- ALREADY RECORDED as the main label: **60** (three of them, R8, C4, K3, also carry a conflicting part).
- CONFLICTS WITH THE 2026-11-30 RULING: **19** rows touch a conflict; **16** have it as the main label (R6, R9, A1,
  C2, C3, C5 conditional, K2, K6, K7, K8, P1, P2, O2, G3, A3, H2); 3 in part (R8, C4, K3).
- NEW: **1** row as main label (X1, rollback), plus **7** ruling items no document records (N1-N7), plus NEW parts
  in W1, W3, X3.

Every conflict is with an older record or a Beta ruling. Under the 2026-11-11 rulings Beta rulings do not bind and
the owner's later ruling governs. Listing them is a status, not a finding. Six are text that now says the opposite of
the ruling (A1, O2, H2, G3, P1, P2) and would mislead a reader until edited. CLAUDE.md is the owner's to edit.

### 4. Not searched

- The host, ser8 archives, the private repository, project files outside the repo (including
  `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`, which CLAUDE.md cites).
- `logs/` other than RUL `OWNER_RULING_*` files listed, `TASK_LOOP_COMMON.txt:3` and the name list of `TASK_*` files.
  `TASK_LOOP_SELFPLAY.txt`, `TASK_LOOP_WF.txt` and the addenda were not read.
- Other worktrees, including the item 6 landing copies (KL, CL) and the `ch14-learn` plan (`PLAN_CH14_LEARNING_LOOP.md`,
  LL-16 text).
- MT untracked files other than `X-LOOP-OVERVIEW_R1_BETA_REVIEW.md`.
- `docs/archive/`; session changelogs beyond keyword hits; `docs/TB_RULING_REQUEST_CPU_PARALLELISM_S175.md` (2 keyword
  hits, not read); `docs/SOAK_TEST_PLAN_PHASE7_v1_0.md`, `docs/S172_PHASE_7_PREREQ_REPORT.md` (hits are miner rollback, not
  read in full).
- Python beyond the lines cited. Nothing was run, so every code fact is a read.

## Open owner questions the record leaves

1. **Which draws are the held-back slice?** The Step 1 holdout `[14454, 18068)` has been looked at and is DEVELOPMENT
   only (D1). Draws after 2026-02-26 midday are development data under rule C (R15). Draws before the dataset start
   (1992-04-13 onward, R16) are not in the run-H file. Pick a slice, or pick the multiple-tries bar (grader R10), or
   both. Is the slice spent after one test (D1's "m = 1") or reused, and how is it refreshed?
2. **Pass bar numbers.** α, margin over the incumbent, primary `k`, sessions counted (run H counted midday only, R14),
   abstention rule (P7), and the minimum draw count. Record facts: at k 20, λ 1.5 needs about 1,550 draws, λ 2 about
   500 (D1). The grader's paired test runs only when both arms have equal `k_t` (W5 R12).
3. **Both parts of the bar.** No setting has a measured lift over `k/1000` today (yardstick line). With "AND `k/1000`",
   a challenger that beats the incumbent but not chance is dropped. Is that intended for the first cases, including
   Step 2 off-vs-on (R4)?
4. **What counts toward the 30 grades?** Item 6 v1 replay grades are development data (P7, `PLAN_ITEM6_v4:759`).
   Live counted grades only, or replay grades too? Is 30 a count of grades only, with no hit-rate threshold (C6, K4)?
5. **The KPI ladder.** The ruling goes from BOOTSTRAP straight to gate-approved requests. Does CALIBRATING (shadow,
   human review, K2) drop out, and do S176 §5.3 and S179 §8 stop applying? (Beta rulings; owner's call.)
6. **Rollback and N1.** What is "the last change" (one key or the whole applied set)? Where does the old value come
   from? N1 holds `old_value` (P8) but its ruling says "Nothing in TFM decides from it" (R8). Is rollback by command
   or automatic (for example on a Chapter 13 regime signal)? Must automatic apply refuse when N1 is off?
7. **Stop switch.** Reuse `/tmp/agent_halt` (X3) or a durable file? Does it stop only applies, or also challenger
   training? Who clears it?
8. **Challenger sources and limits.** Which requests start a challenger (Chapter 13 retrain, regime, selfplay,
   Chapter 14, LLM proposals per C5)? Which settings may the gate apply ("owner-set limits", R9)?
9. **Apply step.** G7-G9 / LL-16 (apply, record, prove effect, G2) and the WATCHER reach gap G6 (G1) belong to no item
   (Y1). Do they go into item 7?
10. **Launch rule.** CLAUDE.md §1 rule 3: never launch the pipeline autonomously. Does an owner-started `nohup` loop
    cover the gate's own training runs (Steps 3/5 on cards; Step 1 for the regime route needs the fleet)?
11. **Schedule.** S179 `:546` and KPI v1.1 `:489` hold the historical walk-forward until S172 Phase 7 (K6, K8). Set
    aside by the build order?
12. **First acceptance case.** Does a pass on Step 2 off-vs-on flip `--step2-apply` automatically through the gate,
    or is the default change still owner-landed (R4, T3)?
13. **Text that now contradicts the ruling** (A1 CLAUDE.md point 9, O2, H2, G3, P1, P2, A3): edit now or at the next
    landing? CLAUDE.md is the owner's.
