# RESEARCH s185a: BOOTSTRAP, CALIBRATING, GOVERNED: design or built?

Date 2026-12-10. Tree: `dcbd478`. Read only. Nothing was changed except this file.

Owner's question (2026-12-10 07:52): "BOOTSTRAP, CALIBRATING and GOVERNED" were those merely design thoughts or
planning- is our current walk forward based on that ? if not thats an outdated rule- please get an agent on it to
research

**Answer.** The three stages were an approved design, written and reviewed in July 2026. They were never built. The
current walk-forward is not based on them. It shares one rule with the same ruling: no later draw may be used to
predict an earlier one. One small switch from the design was also built, in the loop: Chapter 13 requests are kept as
records only. The "30 counted grades" exit was a later plan. You removed it on 2026-12-01, and it is not in the code.

## Prior record

**Searches run** (repo root, `/bin/grep`, because the shell `grep` skips ignored files)

| # | Command | Scope |
|---|---|---|
| 1 | `-rnIE 'BOOTSTRAP\|CALIBRATING\|GOVERNED'` and the case-insensitive form | all files |
| 2 | `-rnE '\bS17[6-9]\b'`, `'kpi_governance\|global_state\|manual.governance.override'`, `'bootstrap_exit\|kpi_requests_to_gate'`, `'counted.?grades\|min_counted'` | `*.py *.json *.sh` |
| 3 | `-nE 'S17[6-9]\|BOOTSTRAP\|KPI\|audit.only\|30 counted\|calibrat'` | `docs/TODO_CONSOLIDATED.md` |
| 4 | `-nEi 'S17[6-9]\|KPI gov\|BOOTSTRAP\|audit.only\|human approv\|person approves'` | `CLAUDE.md`, `AGENTS.md`, fact file, `docs/CHAPTER_*.md`, selfplay contract, catalog, `docs/BACKLOG.md`, `docs/LEADS.md`, loop overview, behaviour model, selfplay design |
| 5 | `-rnIE 'S17[6-9]\|KPI\|GOVERNANCE_STATES\|BOOTSTRAP\|CALIBRATING'` | `docs/drafts/item7_v1/` |
| 6 | `-rlE 'S17[6-9]'` | `docs/` including `docs/exchange/`, `docs/PROPOSAL_*`, `docs/*_AUDIT.md` |
| 7 | `git log -S<string>` per hit; `git log --all -S'kpi_governance'` and `-S'CALIBRATING'` on `*.py *.json` (both empty) | history |

**Documents that decide or record the subject**

- `docs/TB_RULING_S176_WATCHER_KPI.md` §5, §7; `docs/TB_RULING_S177_KPI_GOVERNANCE.md` §2.1, Blocker 4;
  `docs/TB_RULING_S178_KPI_GOVERNANCE.md` §4; `docs/TB_RULING_S179_IMPLEMENTATION_AUTH.md` §1, §8. All landed in
  `833507e` (2026-07-21).
- `docs/PROPOSAL_WATCHER_KPI_GOVERNANCE_STATES_v1_1.md` §1, §12.
- `docs/CHAPTER_13_AUDIT.md:188-192`, `:506-507`; `docs/CHAPTER_13_LIVE_FEEDBACK_LOOP.md:715-717`: S179 did not land.
- `docs/drafts/item7_v1/PRIOR_RECORD_ITEM7_20261130.md:83-94` (rows C4, K1-K9) and
  `PLAN_ITEM7_v2_20261201.md:82`, `:116`, `:600-606`: the conflict with the owner's rulings was already found, and
  correction lines were listed.
- `docs/TODO_CONSOLIDATED.md:119` (item 7), `:104`, `:581`, `:828`.

**Labels**

| Item | Label |
|---|---|
| S179 governance not implemented | ALREADY RECORDED (`docs/CHAPTER_13_AUDIT.md:506`, `docs/TODO_CONSOLIDATED.md:828`) |
| 30-grade exit removed by the owner | ALREADY RECORDED (`docs/TODO_CONSOLIDATED.md:119`; `PLAN_ITEM7_v2_20261201.md:115-116`) |
| Manual-approval and stage texts superseded | ALREADY RECORDED as a correction list, v2 `:597-616`; v2 says "nothing edited" |
| Point-by-point comparison of the landed gate with S176 Phase C (section 3) | NEW |
| `decide()` comment and `SWITCH_ON_LIST_DRAFT` still carry the old wording (sections 2, 4) | comment: NEW. Draft: ALREADY RECORDED (v2 E17, `:615`) |
| Config `view_k` has no reader that I found (section 3) | NEW |
| Anything that changes a ruling | none proposed here |

**Not searched:** `logs/` (not in this worktree, so every `OWNER_RULING_*` file is cited through a tracked document);
the host; `/home/michael/tfm_gate_state`; the private repository; ser8; other worktrees. The 2026-12-10 07:47 and
2026-11-23 rulings are taken from the brief. I found no tracked document that quotes either one (UNVERIFIED here).

## 1. What S176-S179 specified

**BOOTSTRAP.** Used while too few real observations exist (`TB_RULING_S176:387-389`). Safety and file checks stay
active: pipeline integrity, schemas, pool checks, catastrophic failures (`:391-402`). Performance signals are recorded
only: Hit@20/100/300 collapse, misses, churn, drift, regime shift (`:404-416`). They may not start a retrain (`:418`).
S179 made this the default, with "no autonomous retraining enabled" (`TB_RULING_S179:527-533`). The owner could still
run things by hand through a logged override (`S179:362-369`).

**CALIBRATING.** Entered "once enough historical walk-forward or prospective observations exist to estimate
distributions" (`S176:424`). Candidate thresholds run in shadow mode: the system records what it would have done and
counts false alarms, overlap and recovery (`S176:426-434`). Nothing may execute (`TB_RULING_S178:180-203`). "Human
review remains required" (`S176:433`).

**GOVERNED.** Entered "only after candidate policies demonstrate acceptable behavior" (`S176:440`). The evidence list
is: enough observations, a stable baseline over several folds, acceptable false-trigger frequency, tested cooldown and
hysteresis, a clear action, an audit trail and a rollback path (`S176:442-454`). "Only then should performance-based
retraining or reruns become autonomous" (`S176:456`).

**What moves it along.**
- First step: the Phase C walk-forward supplies the baseline (`S176:692-727`).
- Second step: replay candidate triggers (Phase D, `:731-748`), then Team Beta verifies each trigger (Phase E, `:752-768`).
- No number was ever set. "No count/stability bar is chosen here" (`PROPOSAL_..._v1_1.md`, end of §1).
- Each trigger moves on its own (`S176:768`), never ahead of the global state (`S178:229-235`).

## 2. Was any of it built?

The state machine was not built. The stage names have no code behind them. `kpi_governance`, the config block that would
have held the states, has never been in any `.py` or `.json` file in git history (search 7).

Git shows the owner's account as author for every commit below. It does not show which agent wrote the text.

| Place | What it does today | First commit | Relation to S176-S179 |
|---|---|---|---|
| `agents/watcher_loop.py:1037` | One docstring line: "Under BOOTSTRAP a Chapter 13 request is audit-only and never changes the list". No stage is read or stored. `decide()` behaves this way in every case | `62b3ad7`, 2026-12-01 | Wording from the design. No state machine |
| `agents/watcher_loop.py:919-921`, `chapter_13_triggers.py:501-502`, `:524-549` | The loop always asks Chapter 13 for record-only requests. They go to a separate file that no approval reader uses | `62b3ad7` | **Partly from the design.** The item 6 plan says it "follows S179 §2.1" (`docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:359`). It is a fixed setting, with no stage and no exit. The code credits owner answer Q12 |
| `chapter_13_orchestrator.py:539-543` | Marks the cycle record `approval_requested = false`, citing S179 §2.1 | `62b3ad7` | Same piece as above |
| `scripts/diagnostics/attribution_cycle.py:16`, `:586`; `e2e_miss_report.py:52`, `:496`; `why_report_runner.py:106` | Statistical bootstrap (resampling for error bars) | `a85adb1`, 2026-11-26; `f7227e3`, 2026-11-25 | Shares the word only |
| `observation_console/ingest/extract_step5.py:970`, `o2_validate.py:391`, `static/app.js:670` | `bootstrap_type`, in a list of tree-model settings | `d01fa0c`, 2026-12-09 | Shares the word only |
| `run_soak_c.sh:323` | Name of a script block that makes synthetic history | `cd6804a`, 2026-02-06 (before S176) | Shares the word only |
| `agents/walk_forward_gate.py:464` `governed_config` | Makes the gate read its settings from the committed file | `c265d3c`, 2026-12-07 | Shares the word only |
| `scripts/gate12_parity_gate.py:43`, `scripts/owner_land.py:475`, `scripts/diagnostics/switch_check.py:62` | "Governed files": the files the owner lands by hand | `dd03f1d`, 2026-08-14 (first one) | Shares the word only |
| `CALIBRATING` | No stage or mode in any code or config file | none | Not built |

Three things outside the loop stay as they were before S176:

- Chapter 13's default is still `actionable`: it writes a pending request (`chapter_13_orchestrator.py:1269-1274`). The
  daemon and other non-loop callers still use it (`docs/TODO_CONSOLIDATED.md:104`).
- The old triggers still use the old numbers: 5 misses, collapse below 0.01, retrain after 10 draws
  (`chapter_13_triggers.py:314-356`; `watcher_policies.json:19-27`).
- Every fired trigger still asks for a person's approval (`chapter_13_triggers.py:438`).

**The 30-grade rule.**
- It came from the 2026-11-30 no-manual-approval ruling, line 4, not from S176-S179 (cited in
  `PLAN_ITEM7_v2_20261201.md:599`).
- Item 7 plan v1 designed it: `bootstrap_exit_counted_grades: 30` (`PLAN_ITEM7_v1_20261130.md`, §3.8, from `:302`).
- The owner removed it on 2026-12-01: "The 30 live pools was a beta requirement that I removed"
  (`docs/TODO_CONSOLIDATED.md:119`; `PLAN_ITEM7_v2_20261201.md:115`).
- It is not in the code: neither planned setting has a hit in any `.py` or `.json` file.
- A handoff that still says "BOOTSTRAP left automatically at 30 counted grades" is out of date.

## 3. Is the current walk-forward based on S176-S179?

**Independent in its stages and its promotion rule. One causal rule is shared.**

How the gate's own plans treat the design:

- Plan v1 read S176-S179 and listed its stages as conflicting with the owner's rulings (`PLAN_ITEM7_v1_20261130.md:508-511`).
- Plan v2 dropped the stage exit: "No BOOTSTRAP count; Chapter 13 requests are real gate requests from the start" (`:82`).
- Plan v3 took in one rule, after Beta asked for it (`docs/exchange/from_beta/X-ITEM7-PLAN_R1_BETA_REVIEW.md:19`). The
  rule is S176 Phase C's "no data from draw `t` or later" (`PLAN_ITEM7_v3_20261201.md:37`, `:229-235`).
- The build brief and its amendments do not mention S176-S179 or BOOTSTRAP. No gate code file or the gate config does.

The driver came first (`50cd683`, 2026-11-25). Its text does not cite S176. The grader and the Step 1 screen do cite
Phase C in their refusal messages (`scripts/diagnostics/e2e_grader.py:519`; `utils/step1_screen.py:268-269`, `:285`).

| Point | S176 asked for | The gate and driver today | Match |
|---|---|---|---|
| Purpose | Measure normal performance, then choose retrain triggers (`:692-748`) | Compare a changed setting with the current one, and with chance | Different |
| No look-ahead | Nothing from draw `t` or later in training, features, window, scoring, thresholds, prediction (`:717-727`) | Driver checks L1-L6 stop a leak (`e2e_walk_forward.py:33-50`). The gate checks the Step 1 search horizon (`walk_forward_gate.py:1088-1118`). The grader refuses a late cutoff | **Same rule** |
| Step size | One draw at a time: train, predict, reveal, advance (`:696-714`) | Blocks of about 600 draws. Pools are sealed at the block start (`e2e_walk_forward.py:12`, `:46`; config `wf.base_args`) | Different |
| Steps rerun | "The required TFM pipeline stages" | Steps 3 and 5, then the vote, per block. Step 1 survivors are an input (`e2e_walk_forward.py:33-38`, `:415`) | Partly |
| Measured | Hit@20, 100, 300, plus pool, survivor, confidence and window figures and would-be triggers (`:704-712`) | The verdict uses pool size 100 only (`walk_forward_gate.py:1439`, `:1492`). Config also lists 20 and 300 as `view_k`; I found it checked and copied into the declaration, but no code that computes it | Partly |
| "Calibration" | Set trigger thresholds from past performance; count false alarms (`:731-748`) | Test the pass test itself on made-up no-edge data, 20,000 runs per scenario. The upper 95% limit of the false-pass rate must be at or below 0.005 (config `calibration_*`, `node_alpha`; `walk_forward_gate_stats.py:549-579`) | Same word, different job |
| Bar to act | Nine kinds of evidence, no numbers (`:442-454`) | Beat chance AND beat the current setting, each at 0.005, on at least 1,000 draws (`walk_forward_gate_stats.py:251-257`; config `n_min`) | Different |
| Who approves | Human review in CALIBRATING; Team Beta before activation (`:433`, `:754`) | The gate. A pass also needs a matching calibration record (`walk_forward_gate.py:1967-1984`, `:2620`) | Different |
| Audit trail, rollback | Required (`:451-453`) | Built: journal, rollback, stop file (`walk_forward_gate_apply.py:2-6`, `:733`) | Similar aim |
| Cooldown, hysteresis | Required (`:448-449`) | A 7-day minimum between requests that would spend a try (`walk_forward_gate.py:2498-2507`). No hysteresis found | Partly |

**Status of the gate.** It is landed and switched off. `apply`, `c13_requests` and `fleet_route` are all `off` in
`configs/walk_forward_gate.json`. Its first real test is still listed as left to do (`docs/TODO_CONSOLIDATED.md:119`).
I did not read the gate's state folder.

## 4. Documents that still present the old rules as current

`AGENTS.md`, `docs/BACKLOG.md` and `docs/LEADS.md` have no hit. In the table, "gate approves" means the 2026-11-30
no-manual-approval ruling and "no count" means the 2026-12-01 item 7 Q1/Q2 answers (both via
`docs/TODO_CONSOLIDATED.md:119`). "Not binding" means the 2026-11-11 ruling (`CLAUDE.md:10-13`).

**A. Stage rules or S179 presented as live**

| File:line | What it says | Superseded by |
|---|---|---|
| `docs/TFM_PROJECT_FACTS_SKILL.md:1042-1047` | S179 "is the LIVE AUTHORITY"; landing not established | Not binding; gate approves; no count. "Not established" is also stale: `docs/CHAPTER_13_AUDIT.md:506` says it did not land |
| `docs/TFM_PROJECT_FACTS_SKILL.md:2683` | Landing "still unestablished" | Stale against the same audit line |
| `docs/PROJECT_FILE_CATALOG.md:129`, `:132` | S176 and S179 marked live; S179 "the live authority for KPI governance" | Not binding; gate approves; no count |
| `docs/PROJECT_FILE_CATALOG.md:1051` | Landing "still not established" | Stale against the same audit line |
| `docs/CHAPTER_13_AUDIT.md:188-192` (S2) | Triggers "must be audit-only until calibrated (BOOTSTRAP)" | No count, for the gate route. For requests outside the gate I found no later ruling that names this rule |
| `docs/CHAPTER_13_LIVE_FEEDBACK_LOOP.md:715-720`, `:1635-1636`, `:1711-1712` | S179 is the "authorised repair"; S1 and S2 switched off by ruling | S1: gate approves. S2: as the row above |
| `docs/CHAPTER_7_PREDICTION_GENERATOR.md:697`, `:1546`; `docs/CHAPTER_7_AUDIT.md:228`, `:402` | Pool ranking "governed by S179 §2.5" | Concerns pool ranking, not the stages. Not binding; no ruling on §2.5 itself found |
| `docs/CHAPTER_CORRECTIONS_REPORT_20261111.md:502-503` | KPI triggers held audit-only by S176/S179 | No count, for the gate route. Dated report |
| `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:20-21` | "S176/S179 hold the KPI triggers audit-only until a walk-forward baseline exists" | Labelled prior record, inside your own 2026-11-24 amendment. No count came a week later |
| `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:54`, `:229`, `:384` | A regime rerun needs both S179 gates; "no bypass of BOOTSTRAP" | Gate approves; regime route is a separate lane (item 7 Q9, `docs/TODO_CONSOLIDATED.md:119`). You accepted this design on 2026-11-14, so this one needs your word |
| `docs/TODO_CONSOLIDATED.md:104` | "Governing rule is audit-only" | No count, for the gate route. The non-loop gap it describes is real and open |
| `docs/TODO_CONSOLIDATED.md:581`, `:828` | S179 "approved, not implemented", open for review | Correct on the facts. Nothing found that closes it |
| `docs/drafts/item7_v1/SWITCH_ON_LIST_DRAFT_20261201.md:38-39`, `:164`, `:210` | BOOTSTRAP ends at 30 grades | No count |
| `docs/drafts/item6_v1/READY_ITEM6_SYNC_20261130.md:40` | "BOOTSTRAP 30 in item 7" | No count. Dated record |

**B. A person approves each change** (related, and not from S176-S179 alone)

| File:line | Superseded by |
|---|---|
| `CLAUDE.md:65` "A person approves each change for now." | Gate approves. Plan v2 listed this correction (E6, `:604`); the line is still there |
| `docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md:47`, `:78`, `:110` | Gate approves |
| `docs/CHAPTER_13_LIVE_FEEDBACK_LOOP.md:692-694`, `:1411`, `:1486`; `docs/CHAPTER_13_AUDIT.md:183-186` | Gate approves. It is still how the code outside the gate works |
| `docs/CHAPTER_13_IMPLEMENTATION_PROGRESS.md:71-75`, `:190`; `..._v1_2.md:432`, `:464`; `docs/CHAPTER_13_LIVE_FEEDBACK_LOOP_v1_1.md:480-482` | Gate approves. Older versions |

## 5. Short list for the owner

**(a) Only old planning: can be marked superseded**

1. The three stages and their exits. Never built, and the gate route does not use them.
2. "Human review remains required" and Team Beta sign-off per trigger. You ruled that the gate approves.
3. "No autonomous retraining" and "do not launch the walk-forward until S172 Phase 7" (`S179:532`, `:546`). Your later
   rulings and build order moved past both.
4. The 30-counted-grades exit. You already removed it; only leftover text remains.
5. The manual-override command set and the KPI ledger (S179 §5, §2.7). No code has them under those names.

**(b) Built and on main**

1. The walk-forward driver, with its leak checks. Development use.
2. The walk-forward gate (`c265d3c`). Landed, switched off, first real test not run.
3. Record-only Chapter 13 requests inside the loop. Always on when the loop runs. This is the one piece of S179's stage behaviour that exists.
4. The no-look-ahead rule, enforced in the driver, grader and Step 1 screen. The rule is still right whatever happens to the stages.

**(c) In the old design, still useful, and not covered by what is built**

1. A measured baseline over time. The gate records the current setting's hits in each test (`hits_incumbent`,
   `walk_forward_gate_stats.py:222`), but I found no standing series to compare later runs with.
2. False-alarm checks for the Chapter 13 triggers. The gate checks its own pass test, not the triggers. The old trigger
   numbers are still live, and S176 found that they do not mean what their names say (`S176:74-188`). On the gate route
   this matters less: one request can start the single retrain test, and later retrains follow a draw counter, not the
   triggers (`walk_forward_gate_apply.py:881-901`). It matters for the requests outside that route.
3. Hit@20 and Hit@300 beside Hit@100. Both are in the gate config, and I found no code that computes them.
4. Record-only protection outside the loop. The daemon and other callers still write pending requests
   (`docs/TODO_CONSOLIDATED.md:104`).
5. Some pause or hysteresis rule for automatic retrains. If the retrain policy passes its test, later retrains run on a
   draw counter (`walk_forward_gate_apply.py:881-901`).

**One caution.** S176's stage rules and its no-look-ahead rule sit in the same document. Marking the whole document
superseded would also retire a rule the driver, grader and gate plan rely on. Marking sections 5, 7D and 7E superseded
and keeping section 7C avoids that.
