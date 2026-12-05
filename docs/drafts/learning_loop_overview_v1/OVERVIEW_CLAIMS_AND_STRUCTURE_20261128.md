# Overview claims and doc structure — Part B (Team Alpha task agent, 2026-11-28)

Input: Team Beta's draft `TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md` (copy at
`/home/michael/tfm_inbox/beta_docs/`, cited below as **OV**:line). Checked against code at main
`5c0e8d2` in this worktree. Read only: nothing tracked was edited, nothing committed, no run, no relay,
no ssh. Every claim carries `file:line` or **UNVERIFIED**.

This is a documentation review. It gives facts and open questions. It does not judge whether TFM
works; the yardstick is pool hits above `k/1000` on unseen draws (`CLAUDE.md:17-41`).

---

## Prior record

### 1. Searches run (scope: this worktree at `5c0e8d2`, plus the main tree's untracked `logs/e2e_session/`)

```
/bin/grep -rln "TFM_SYSTEM_MAP_AND_LEARNING_ARCHITECTURE" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* \
   docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md \
   docs/BACKLOG.md docs/LEADS.md docs/exchange/
/bin/grep -rlin "CONTINUOUS_LEARNING_LOOP\|learning loop overview\|LEARNING_LOOP_OVERVIEW" docs/ AGENTS.md CLAUDE.md
/bin/grep -rln -i "walk-forward.*gate\|gate.*walk-forward" docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* \
   docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/
/bin/grep -n -i "walk-forward\|shadow\|selfplay\|promot\|Step 0\|TRSE\|item 6\|item 7\|loop wiring" docs/TODO_CONSOLIDATED.md
/bin/grep -n "SYSTEM_MAP\|PIPELINE_BEHAVIOUR_MODEL\|PROJECT_FILE_CATALOG\|LEARNING_LOOP" CLAUDE.md AGENTS.md \
   docs/PROJECT_FILE_CATALOG.md docs/PIPELINE_BEHAVIOUR_MODEL.md docs/TFM_SYSTEM_MAP_AND_LEARNING_ARCHITECTURE_v1_2.md
git grep -n -i "walk.forward\|walk_forward" -- '*.py' '*.sh' '*.json'
git grep -n "selfplay_window\|learned_policy_active\|request_selfplay\|prediction_pool.json\|ranked_predictions.json" -- '*.py'
ls /home/michael/distributed_prng_analysis/logs/e2e_session/ | grep OWNER     # then read 13 of the 56 hits in full
```

Code read in full or in the cited ranges: `chapter_13_triggers.py`, `chapter_13_orchestrator.py`,
`chapter_13_acceptance.py`, `chapter_13_diagnostics.py:1-120`, `agents/watcher_agent.py`
(`:386-440`, `:3036-3310`, `:3545-3790`, `:3840-3920`, `:4145-4255`), `agents/watcher_dispatch.py`
(`:116-260`, `:268-360`, `:459-520`), `selfplay_orchestrator.py` (CLI, `:700-740`, `:1470-1600`),
`policy_conditioned_episode.py:340-390`, `scripts/diagnostics/e2e_walk_forward.py:1-40, :805-835`,
`window_optimizer.py:880-896, :1205-1225`, `window_optimizer_bayesian.py:655-680`, `why_report_auto.py:1-20`.

### 2. Documents that already decide, schedule or record the subject

| Document | What it records |
|---|---|
| `CLAUDE.md:43-73` "The learning loop" | Owner intent, 9 links. Says it "does not say every link is wired" (`:70`) |
| `AGENTS.md:38-55` | Same loop for Beta; walk-forward is the gate; amendment governs the contract body |
| `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10-28` | Owner amendment 2026-11-24: walk-forward on back draws is the promotion gate; selfplay continuous; reward by permitted hits |
| `logs/e2e_session/OWNER_RULING_selfplay_contract_not_binding_20261123.txt` (main tree) | "#3 is a beta rule - not binding unless you say" (#3 = the contract) |
| `logs/e2e_session/OWNER_RULINGS_pending_list_20261124.txt` (main tree) | #3: selfplay reports, "Watcher or ml or nn needs to actually make changes"; 4a/4b: code may hand WATCHER a proposed window, a person approves for now; #6: never drop a model, why-report; open question: is selfplay an "alpha one" learner |
| `logs/e2e_session/OWNER_RULING_next_work_20261126.txt` (main tree) | Order of work: … 6 loop wiring; 7 walk-forward comparison; 8 practice streams |
| `logs/e2e_session/OWNER_DIRECTION_learning_loop_team_20261123.txt`, `_any_window_20261123.txt`, `_ml_adjusts_window_20261123.txt`, `_autonomy_switches_20261123.txt` (main tree) | "see WHAT made them score poorly and adjust- thats the whole point of chappter 13-14"; "choose any window"; "self play and ml need to be able to adjust these"; "autonomy is the goal" |
| `logs/e2e_session/OWNER_DIRECTION_step0_before_item6_20261128.txt`, `OWNER_RULING_step0_build_20261128.txt` (main tree) | Step 0 settled first, as the first piece of item 6; F2-A/F3-A build ruling |
| `docs/TODO_CONSOLIDATED.md:109` | Post-Step-6 trigger (WATCHER → Ch13 → selfplay) not wired; needs a ruling |
| `docs/TODO_CONSOLIDATED.md:114`, `:115` | Phase 9B.3 placeholder; promotion seam (`SelfplayCandidate` lacks `transforms`; ACCEPT changes no Step 1 setting) |
| `docs/TODO_CONSOLIDATED.md:117-118` | Selfplay NN built 2026-11-28 (item 3) |
| `docs/TODO_CONSOLIDATED.md:132-133` | Step 0 repair and two switches; switch (b) is OWNER (changes S122 Rule A policy) |
| `docs/TODO_CONSOLIDATED.md:227` | "Walk-forward simulation", OWNER |
| `docs/CHAPTER_13_AUDIT.md:43`, `:87-91`, `:93-97`, `:128`, `:149-158`, `:188-192`, `:236` | No opportunity trigger; KPI triggers audit-only until a walk-forward baseline exists; regime inputs are weak; promotion drops the policy (B11); attribution cannot execute (B15); "selfplay as a learning loop" wording (D1) |
| `docs/CHAPTER_14_AUDIT.md:64`, `:72` | Attribution status; no writer for `ranked_predictions.json` |
| `docs/CLAUDE_CODE_REPORT_STEP6_CH13_GRADING_CONTRACT_STAGE_A.md:43-60` (`ea85436`) | No Step 6 pool has been graded against a real draw; Ch13 reads a file nothing writes |
| `docs/PIPELINE_BEHAVIOUR_MODEL.md:11-27`, `:57-90`, `:106-150`, `:632-697` | Currency note; two numbering schemes; executable map; Ch13 as built |
| `docs/PROJECT_FILE_CATALOG.md:325`, `:327` | Map = "canonical system map"; behaviour model = "the authority on how the pipeline behaves" |
| `docs/TB_UPDATE_SELFPLAY_REFRAMING_2026-07-28.md:24` | Selfplay is a discovery front-end |
| `docs/drafts/step0_record_v1/RECORD_STEP0_TRSE_20261128.md` | Alpha's Step 0 record (not re-read here) |

### 3. Labels for what this report raises

| # | Item | Label |
|---|---|---|
| P1 | OV's prior-record section does not meet the rule (no search commands; scope not covered) | NEW |
| P2 | "Existing walk-forward gate" does not exist as a gate | NEW as a claim check; the gap itself ALREADY RECORDED (`CHAPTER_13_AUDIT.md:91`, `:192`; owner order item 7) |
| P3 | Routine path `[3,5,6]` runs Steps 3,4,5,6 on the `pending_approval.json` route | NEW (not found in TODO, audits or behaviour model) |
| P4 | Ch13 `--approve` through the orchestrator cannot run (no WATCHER reference) | NEW (not found in the searches above) |
| P5 | Step 6 → Ch13 grading link is broken | ALREADY RECORDED (`CLAUDE_CODE_REPORT_STEP6_CH13_GRADING_CONTRACT_STAGE_A.md:43-60`) |
| P6 | Promotion does not reach the main pipeline | ALREADY RECORDED (`TODO_CONSOLIDATED.md:115`; `CHAPTER_13_AUDIT.md:128`) |
| P7 | Selfplay is not continuous and nothing starts it automatically | ALREADY RECORDED in part (`TODO_CONSOLIDATED.md:109`); the "no caller of `request_selfplay`" detail is NEW |
| P8 | Map v1.2 outdated claims (list in §4) | mostly ALREADY RECORDED (cited per row); rows marked NEW where no record was found |
| P9 | Questions for the owner (§3) | each cites the record; none is resolved here. Q2/Q3 touch the contract ruling and would be CHANGES A RULING if answered either way |
| P10 | Structure options and drafted pointers (§5) | NEW (presentation) |

### 4. Not searched

The host (systemd, cron, deployed files), the ser8 archives, the private repository, project files not
in the repository — including `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`, which
`CLAUDE.md:71-72` names as the status record of each link (not present in the worktree;
`find /` found no copy), and the session handoffs after 2026-11-21. Of the 56 `OWNER_*` files in
`logs/e2e_session/`, 13 were read; the rest were not. `docs/exchange/` was searched by keyword only;
hits were not all read. Runtime artifacts (`pending_approval.json`, `learned_policy_*.json`,
`watcher_policies.json` live values) were not read.

---

## 0. Finding on the input itself

**OV does not carry a valid `## Prior record` section.** OV:8-14 is headed "Prior record and source
basis", lists documents read, and says it is "not a fresh exhaustive governance search" (OV:14). The
rule asks for the searches as commands covering `docs/TB_RULING_*`, `docs/PROPOSAL_*`,
`docs/CHAPTER_*`, `docs/*_AUDIT.md`, the TODO, `BACKLOG.md`, `LEADS.md` and `docs/exchange/`
(`CLAUDE.md:76-97`). Under that rule the owner rejects such a document and a session stops and
reports it (`CLAUDE.md:93-94`). This report is the reconciliation the lead asked for; it is not an
acceptance of OV. Governing records OV missed: `CHAPTER_13_AUDIT.md` (B11, B15, D1, S2),
`CHAPTER_14_AUDIT.md`, the Step 6 → Ch13 grading report, `TODO_CONSOLIDATED.md:109, :114, :115,
:227`, and the owner records of 2026-11-23, -24 and -26 listed above.

---

## 1. Every arrow and table row: BUILT / PARTIAL / INTENDED

Legend. **BUILT** = code exists and a named entry point runs it. **PARTIAL** = some code exists; what is
missing is named. **INTENDED** = not built. "BUILT" means the code path exists, not that it has run on
real draws.

### 1.1 Diagram arrows (OV:28-49)

| # | Arrow | Label | Evidence |
|---|---|---|---|
| E1 | Draw history → Step 0 | BUILT, runs only when a pipeline starts at Step 0 | `trse_step0.py`; `agents/watcher_agent.py:413`, `:435` (Step 0 in WATCHER's step tables); `--start-step` default is 1 (`agents/watcher_agent.py:3844-3846`) |
| E2 | Draw history → Step 1 | BUILT | `docs/PIPELINE_BEHAVIOUR_MODEL.md:124-131` (data flow; 2026-08-03 snapshot) |
| E3 | Step 0 -.-> Step 1 "optional regime context" | BUILT, passive | Step 1 reads `trse_context.json` by default (`window_optimizer.py:1660-1663`); Rule A caps the window at 32 on `short_persistence` (`window_optimizer_bayesian.py:664-678`); absent context = default bounds (`agents/watcher_agent.py:1172`). Write-back of the winning window to the context: `window_optimizer.py:1207-1225`. Repairs F1-F3 are planned, not built (`TODO_CONSOLIDATED.md:132`) |
| E4 | Step 1 → Step 2 | BUILT | `docs/PIPELINE_BEHAVIOUR_MODEL.md:112-114`, `:138-139` |
| E5 | Step 2 → Step 3 | BUILT; Step 2 repair is item 4 on the owner's order | Step 3 manifest takes `optimal_scorer_config.json` (`agent_manifests/full_scoring.json:8`, `:16`); order: `logs/e2e_session/OWNER_RULING_next_work_20261126.txt` (16:07 entry) |
| E6 | Step 3 → Step 4 | BUILT | `docs/PIPELINE_BEHAVIOUR_MODEL.md:115-116`, `:142-145` |
| E7 | Step 4 → Step 5 | BUILT; Step 4 output is "capacity only" | `docs/PIPELINE_BEHAVIOUR_MODEL.md:145` (not re-read in code) |
| E8 | Step 3 → Step 5 | BUILT | Step 5 trains on `survivors_with_scores.json` (`docs/PIPELINE_BEHAVIOUR_MODEL.md:117`, `:147`) |
| E9 | Step 5 → Step 6 | BUILT | `docs/PIPELINE_BEHAVIOUR_MODEL.md:118`, `:149` |
| E10 | Step 6 → Chapter 13 "grade each new draw" | **PARTIAL (link broken)** | Ch13 calls `generate_diagnostics()` with defaults (`chapter_13_orchestrator.py:305`), which read `prediction_pool.json` (`chapter_13_diagnostics.py:50`). No code writes that file; the only hits are expected-output strings (`agents/watcher_agent.py:2541`, `agents/pipeline/pipeline_step_context.py:148`). Step 6 writes `predictions/next_draw_prediction.json` (`docs/PIPELINE_BEHAVIOUR_MODEL.md:118`). Ch13 grades `draws[-1]` of `lottery_history.json` (`chapter_13_orchestrator.py:79`). ALREADY RECORDED: no pool has ever been graded against a real draw (`docs/CLAUDE_CODE_REPORT_STEP6_CH13_GRADING_CONTRACT_STAGE_A.md:43-55`). What does grade real pools today is the development path: `scripts/diagnostics/e2e_grader.py:35`, `:91`, `:1318` (DEVELOPMENT mode, never counted). The draw feed (scraper) is a separate track, not built (`OWNER_RULING_next_work_20261126.txt`, 13:20 and 16:07 entries) |
| E11 | Ch13 -.-> Step 3 "routine learning when authorized" (OV:71 "Steps 3 -> 5 -> 6") | **PARTIAL** | Triggers map CONSECUTIVE_MISSES, CONFIDENCE_DRIFT, HIT_RATE_COLLAPSE, N_DRAWS and LLM flag to `LEARNING_LOOP` (`chapter_13_triggers.py:246-311`), which is `[3, 5, 6]` (`:452-453`). The orchestrator only writes `pending_approval.json` (`chapter_13_orchestrator.py:439`, `:446`, `:453`, `:464`). Then three routes: (a) WATCHER daemon, production mode: Telegram notice only, no run (`agents/watcher_agent.py:3716-3755`); test mode + auto-approve: `run_pipeline(min, max)` (`:3678-3713`). (b) `watcher_agent.py --approve`: `run_pipeline(min(steps), max(steps))` (`agents/watcher_agent.py:4148-4186`). `run_pipeline` walks every step from start to end (`agents/watcher_agent.py:3114`, `:3123`), so **`[3,5,6]` runs Steps 3, 4, 5 and 6 on both these routes** (P3). (c) `chapter_13_orchestrator.py --approve` → `approve_request()` → `execute_learning_loop()`, which returns False because the orchestrator builds its trigger manager with `watcher_agent=None` (`chapter_13_orchestrator.py:148-151`; `chapter_13_triggers.py:603-608`) (P4). A true 3→5→6 sequence exists only in `dispatch_learning_loop` (`agents/watcher_dispatch.py:297-298`, `:333`), reached from a `watcher_requests/` file of type `learning_loop` (`agents/watcher_dispatch.py:459-472`) or the CLI (`agents/watcher_agent.py:4245-4248`). No code writes that request type from Ch13 (`git grep request_selfplay` finds only its definition and a doc script). Trigger inputs are weak: ALREADY RECORDED (`CHAPTER_13_AUDIT.md:87-97`) |
| E12 | Ch13 -.-> Step 1 "regime change: renewed search when authorized" | **PARTIAL** | REGIME_SHIFT → `FULL_PIPELINE` (`chapter_13_triggers.py:297-301`, `:313-318`) → `[1..6]` (`:454-455`). Same three routes as E11; routes (a)/(b) run 1→6. Step 0 is not in the list. Regime inputs: `window_decay` is 0 or 1 from one draw; `survivor_churn` is a count change (ALREADY RECORDED, `CHAPTER_13_AUDIT.md:93-97`). KPI triggers are to be audit-only until a walk-forward baseline exists; not in code (`CHAPTER_13_AUDIT.md:188-192`) |
| E13 | Ch13 -.-> Step 0 "planned optional TRSE refresh" | INTENDED | `TODO_CONSOLIDATED.md:133` switch (a); `chapter_13_triggers.py:455` has no Step 0. OV labels it planned — correct |
| E14 | Step 5 -.-> Chapter 14 "why-report" | **PARTIAL** | Step 5 diagnostics on by default in the manifest (`agent_manifests/reinforcement.json:179`); WATCHER health check after every Step 5 with retry (`agents/watcher_agent.py:3210-3246`); why-report flags per Step 5 run (`agents/watcher_agent.py:117`, `:3216-3219`); automatic why-report hook at pipeline end, **off by default** (`why_report_auto.py:10`; `agents/watcher_agent.py:3300-3302`). Missing: owner's "LEAD TODO-WHY-1" — automatic trigger and queue (`OWNER_RULINGS_pending_list_20261124.txt`, 10:56/11:05 entry) |
| E15 | Permitted historical draws → continuous selfplay | **PARTIAL** | Selfplay runs a fixed number of episodes and stops (`selfplay_orchestrator.py:728`); started by WATCHER `--dispatch-selfplay` (`agents/watcher_agent.py:3912`, `:4240-4243`) or a `selfplay_retrain` request file (`agents/watcher_dispatch.py:470`). No caller writes that request: `Chapter13TriggerManager.request_selfplay` (`chapter_13_triggers.py:762-817`) is never called. No continuous mode found in its CLI (`selfplay_orchestrator.py:1743-1821`). Which draws selfplay may read, and whether gate draws are kept out: UNVERIFIED (not traced) |
| E16 | Selfplay → walk-forward gate ("candidate report") | **PARTIAL** | Selfplay writes `learned_policy_candidate.json` (`selfplay_orchestrator.py:183`, `:1580-1600`). Nothing sends it to a walk-forward. The walk-forward exposes `selfplay_window()` "for selfplay's shadow validator" (`scripts/diagnostics/e2e_walk_forward.py:809-834`); its only caller is its own self-test (`scripts/diagnostics/e2e_walk_forward_selftest.py:730`) |
| E17 | Reserved back draws → walk-forward gate | **PARTIAL** | A development walk-forward driver exists with a leak rule (`scripts/diagnostics/e2e_walk_forward.py:1-40`), labelled "NON-CERTIFYING … can never produce a counted verdict" (`:3-5`, `:83`). It compares a learned arm with an unlearned arm (`:24`), not "candidate vs active settings" |
| E18 | Walk-forward gate → authorized candidate decision | **INTENDED** | The only candidate decision in code is `validate_selfplay_candidate`: fitness, `val_r2`, train/val gap, survivor count (`chapter_13_acceptance.py:716-813`). No hit rate, no back draws. Owner order puts "walk-forward comparison" at item 7, not done (`OWNER_RULING_next_work_20261126.txt`, 16:07) |
| E19 | Decision → WATCHER "apply authorized changes" | **INTENDED** for selfplay settings | `promote_candidate` writes `learned_policy_active.json` (`chapter_13_acceptance.py:818-861`); its only readers are selfplay files (`policy_conditioned_episode.py:53`, `selfplay_orchestrator.py:680`). No Step 1-6 code reads it; `SelfplayCandidate` has no `transforms` (`chapter_13_acceptance.py:221-235`); Phase 9B.3 proposals return the input unchanged (`policy_conditioned_episode.py:373-382`). ALREADY RECORDED (`TODO_CONSOLIDATED.md:114-115`; `CHAPTER_13_AUDIT.md:128`). WATCHER does apply approved *pipeline runs* (E11/E12) |
| E20 | WATCHER -.-> Step 1 "governed pipeline dispatch" | BUILT | `run_pipeline` (`agents/watcher_agent.py:3036`); authorization and pin checks before a step (`agents/watcher_agent.py:3036-3080`, read in part). Human-launched only (`CLAUDE.md` §1 rule 3) |

### 1.2 OV Table 3 (OV:85-98)

| Row | Label | Evidence and gap |
|---|---|---|
| Step 0 TRSE | BUILT (passive) | E1, E3. "No separate predictive metric" matches `TODO_CONSOLIDATED.md:132` ("No Step 0 hit-rate test") |
| Step 1 Window Optimizer / RANGE-MINER | BUILT | Optuna search + backend cascade (`docs/PIPELINE_BEHAVIOUR_MODEL.md:126-131`); miner route carries `seed_start` (`window_optimizer.py:890-895`). OV:100 "RANGE-MINER is the Step 1 execution backend" matches `PIPELINE_BEHAVIOUR_MODEL.md:336` §3.7 |
| Step 2 Scorer Meta-Optimizer | BUILT; repair queued | E5 |
| Step 3 Full Scoring | BUILT | 91 features / 89 trained (`docs/TFM_SYSTEM_MAP_AND_LEARNING_ARCHITECTURE_v1_2.md:144-157`) |
| Step 4 ML Meta-Optimizer | BUILT | "capacity only" (`docs/PIPELINE_BEHAVIOUR_MODEL.md:145`); OV's "select model-learning configuration" is wider than "capacity only" — wording note, not a status issue |
| Step 5 Anti-Overfit Training | BUILT | trees + NN; health check E14 |
| Step 6 Prediction Generator | BUILT | E9 |
| Chapter 13 "grade each new draw, monitor, identify adaptation needs and govern decisions" | PARTIAL | grading link broken (E10); triggers request approval only (E11, E12); "govern decisions" — see owner question Q2 |
| Chapter 14 | PARTIAL | E14. "No automatic removal" matches code: benching is a switch, off (`OWNER_RULINGS_pending_list_20261124.txt`, 10:50 entry; code location UNVERIFIED) |
| Selfplay | PARTIAL | trains trees and, since item 3, the NN (`TODO_CONSOLIDATED.md:117-118`); reports a candidate; not continuous (E15); cannot write active pipeline settings (`selfplay_orchestrator.py:42`) — matches "does not change main code" |
| Walk-forward gate | INTENDED as a gate | E16-E18. A development driver exists; it is not a gate |
| WATCHER | PARTIAL | runs approved pipeline runs (E11, E12, E20); does not apply selfplay settings (E19) |

### 1.3 OV Table 4 (OV:104-108)

| Path | Label | Evidence |
|---|---|---|
| Routine learning "authorized Steps 3, 5 and 6" | PARTIAL | E11. On the two working routes the run is 3→6 including Step 4 (P3); the true 3,5,6 route has no automatic writer. Ch13's grading input is broken (E10) |
| Regime adaptation "renewed window search (Steps 1-3) … then downstream" | PARTIAL | E12. Code dispatches 1→6; matches the owner's "new window search (Steps 1-3)" plus downstream. Step 0 refresh INTENDED (E13) |
| Continuous discovery "the **existing** walk-forward gate evaluates candidates … WATCHER applies" | **INTENDED** — the claim is wrong as written | E15-E19. There is no walk-forward gate in code; a development walk-forward driver exists (`scripts/diagnostics/e2e_walk_forward.py:3-5`). OV:12 lists "the historical walk-forward gate" as ALREADY RECORDED; it is recorded as owner intent (`CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:16-22`), not as built. Correct the word "existing" to "intended" |

---

## 2. Other OV statements checked

| OV | Statement | Check |
|---|---|---|
| OV:24 | Diagram is "owner-intended architecture … not proof of production wiring" | Good. But OV:71 ("routine learning: Steps 3 -> 5 -> 6") and OV:106 take this from code (`chapter_13_triggers.py:452-453`), not from the owner's text (Q1) |
| OV:100 | Step numbering follows `PIPELINE_BEHAVIOUR_MODEL.md` §1.3 | Correct (`docs/PIPELINE_BEHAVIOUR_MODEL.md:106-118`). The map uses the other scheme (`TFM_SYSTEM_MAP…v1_2.md:29-33`; `PIPELINE_BEHAVIOUR_MODEL.md:57-67`) |
| OV:110 | Selfplay "must not consume live outcomes or gate-reserved draws" | Matches amendment point 3 (`CONTRACT…:24-26`). Code check UNVERIFIED |
| OV:110 | "Selfplay is a discovery front-end … not a second replacement learning system" | Matches `TB_UPDATE_SELFPLAY_REFRAMING_2026-07-28.md:24`. May close an open owner question (Q5) |
| OV:118-123 | Step 0 plan | Matches `TODO_CONSOLIDATED.md:132-133` |
| OV:125 | Any-window direction "accommodated … without bypassing legitimate search geometry constraints or established governance" | Adds a qualifier the owner did not state (Q6). `TODO_CONSOLIDATED.md:133` marks switch (b) OWNER |
| OV:133 | Contract amendment "governs Selfplay and promotion over older contract wording" | Accurate for the three points; the body's standing is a question (Q3) |
| OV:134 | Map = "existing canonical system-map reference" | Matches `docs/PROJECT_FILE_CATALOG.md:325` |

---

## 3. OV against owner intent — questions for the owner (not resolved here)

Owner intent sources: `CLAUDE.md:43-73`, `CONTRACT…:10-28`, owner records in `logs/e2e_session/`.

- **Q1 (routine learning).** `CLAUDE.md:45-46`: "As new draws arrive, Steps 1-6 extract and learn in a
  loop." The intent text has no "routine 3→5→6" path; that path is code (`chapter_13_triggers.py:452`).
  OV puts it in the intended diagram (OV:38, :71, :106). On the working routes it also runs Step 4
  (E11). Is a routine 3→5→6 (or 3→6) retrain part of your design, and should Step 4 run in it?
- **Q2 (who decides).** OV Table 3 gives Chapter 13 "govern decisions" (OV:94). The contract body says
  "Chapter 13 decides" (`CONTRACT…:35`). Your amendment makes walk-forward the gate and has a
  person approve and WATCHER apply (`CLAUDE.md:63-66`), and on 2026-11-24 you said "Watcher or ml or
  nn needs to actually make changes" (`OWNER_RULINGS_pending_list_20261124.txt`). Does Chapter 13 still
  decide promotion, or only grade and detect regime change?
- **Q3 (contract standing).** 2026-11-23: the contract "is a beta rule - not binding unless you say"
  (`OWNER_RULING_selfplay_contract_not_binding_20261123.txt`). 2026-11-24: an owner amendment v1.2 was
  added to it (`CONTRACT…:10-13`). OV:133 lists it as governing. Is the body binding, advisory, or
  binding only where the amendment speaks?
- **Q4 (ML/NN proposing changes).** You said "ultimately self play and ml need to be able to adjust
  these" (`OWNER_DIRECTION_ml_adjusts_window_20261123.txt`) and ruled 4a: code may hand WATCHER a
  proposed window through a registered route (`OWNER_RULINGS_pending_list_20261124.txt`). OV's diagram
  routes only selfplay → gate → approval → WATCHER (OV:42-49). Should the ML/NN → WATCHER proposal route
  be drawn?
- **Q5 (selfplay as a learner).** Your open question of 2026-11-24 10:10 — is selfplay the same as
  "alpha one", or can it become one (`OWNER_RULINGS_pending_list_20261124.txt`). OV:110 says it is "not a
  second replacement learning system". Keep, soften, or leave open?
- **Q6 (any window).** "The sieve and /or ml / watcher needs to be able to choose any window"
  (`OWNER_DIRECTION_any_window_20261123.txt`). OV:125 adds "without bypassing legitimate search
  geometry constraints or established governance". Is that qualifier yours?
- **Q7 (Chapter 13-14 adjust).** "see WHAT made them score poorly and adjust- thats the whole point of
  chappter 13-14" (`OWNER_DIRECTION_learning_loop_team_20261123.txt`). OV gives Chapter 14 diagnosis
  only (OV:95). `CLAUDE.md:61-62` says Chapter 14 "says why". Is "adjust" meant for Chapter 13/14, or
  for WATCHER after the why?
- **Q8 (Step 0 "optional").** `CLAUDE.md:51` says "Step 1, with Step 0 regime context". OV calls the
  context "optional" (OV:30, :62). Code makes it passive (E3). Is "optional" your intent or only today's
  code?

Wording that matches intent and needs no question: target is an edge, not 100% (OV:20 / `CLAUDE.md:47`);
frozen pass (OV:20 / `CLAUDE.md:68`); never drop a model for poor health (OV:95 / `CLAUDE.md:55-56`);
selfplay reports and does not change main code (OV:96 / `CLAUDE.md:62-64`); human approval for now
(OV:110 / `CLAUDE.md:66`); reward by permitted hits (OV:110 / `CONTRACT…:24-26`).

---

## 4. Outdated architecture or status claims in map v1.2 (summary for the reconciliation)

| Map | Claim | Now | Label |
|---|---|---|---|
| `:7`, `:16`, `:247`, `:263` | Beta review "binding" | Beta reviews, not binding (`AGENTS.md` §2; `CLAUDE.md:8-12`) | ALREADY RECORDED (`PIPELINE_BEHAVIOUR_MODEL.md:12-15` says the same for that file) |
| `:29-35` | Pipeline in one screen: Step 2 = sieve, no Step 0, no Step 4, Ch13 "relearn" | Conceptual scheme; executable map has Step 0, Step 2 = Scorer Meta, Step 4 (`PIPELINE_BEHAVIOUR_MODEL.md:57-67`, `:110-118`) | ALREADY RECORDED (`PIPELINE_BEHAVIOUR_MODEL.md:64`) |
| `:48` | Live draw ingestion [WIRED] | Grading link broken; no real draw ever graded (E10) | ALREADY RECORDED (grading report `:43-55`) |
| `:56` | Retrain triggers [WIRED] | Triggers fire and request approval; orchestrator `--approve` cannot run; `[3,5,6]` runs 3→6 (E11) | partly ALREADY RECORDED (`CHAPTER_13_AUDIT.md:87-97`); P3, P4 NEW |
| `:58` | WATCHER autonomy "~85%" | UNVERIFIED figure; no source line | — |
| `:60` | Discover new heuristics [GAP]: "self-play is an evaluation harness" | Selfplay now trains trees and NN (`TODO_CONSOLIDATED.md:117-118`); 9B.3 still placeholder (`policy_conditioned_episode.py:373-382`) | ALREADY RECORDED (`TODO_CONSOLIDATED.md:114`) |
| `:62` | Promotion [GAP/BROKEN], `:224`, `:818` | Still true; lines now `chapter_13_acceptance.py:221-235`, `:818` | ALREADY RECORDED |
| `:74` | Lift "per-draw; not yet a rolling objective" | A development walk-forward driver now exists (`scripts/diagnostics/e2e_walk_forward.py:1-40`) | NEW to the map |
| `:91` | Blocker 1: "no writer exists anywhere" | An opt-in writer of `ranked_predictions.jsonl` exists in the vote harness (`scripts/diagnostics/e2e_vote_harness.py:83`, `:1341`); the Ch13 reader still defaults to `predictions/ranked_predictions.json` (`chapter_13_orchestrator.py:931`) | NEW to the map |
| `:93-97` | Blockers 2-4 (sidecar key, loader, scaler) | Canonical loader behind a setting, default `legacy` (`chapter_13_orchestrator.py:133-138`, `:588-590`); attribution with the training scaler (`per_survivor_attribution.py:416`, `:605`) | ALREADY RECORDED as LL-6 (`docs/exchange/to_beta/X-LL6-BUNDLE_R1_ALPHA_REVIEW_REQUEST_inference_bundle.md`, not read in full) |
| `:132` | No opportunity trigger | Still true (`chapter_13_triggers.py:246-318`) | ALREADY RECORDED (`CHAPTER_13_AUDIT.md:43`) |
| `:234` | Target at `selfplay_orchestrator.py:933` | Now `:1495-1496` | line drift only |
| `:238` | "Did not read Chapter 14" | Chapter 14 path now built in part (E14); the map has no Chapter 14 row | NEW to the map |
| `:284-286` | Document set "must exist" | None present | ALREADY RECORDED (`TODO_CONSOLIDATED.md:54`, `:141`) |
| whole map | No Step 0, no walk-forward gate, no regime-change path, no selfplay-continuous intent, no WATCHER-applies link | These are the 2026-11-24 intent links (`CLAUDE.md:43-66`) | NEW to the map |

Map sections that stay valid as evidence and should be kept as they are: §4.1, §4.5, §5, §7, §8, §9,
§10, §11, §12 (`:80-243`).

---

## 5. Documentation structure

### 5.1 How the documents point at each other today

| From | Points to | Line |
|---|---|---|
| `CLAUDE.md` | catalog (prior-record scope) | `CLAUDE.md:83` |
| `CLAUDE.md` | owner-intent project doc (not in repo); selfplay reframing | `CLAUDE.md:71-73` |
| `CLAUDE.md` | map | none |
| `CLAUDE.md` | behaviour model | none |
| `AGENTS.md` | `CLAUDE.md` "The learning loop"; contract amendment | `AGENTS.md:42`, `:51-52` |
| `AGENTS.md` | map, behaviour model, catalog | none |
| catalog | map ("The canonical system map") | `docs/PROJECT_FILE_CATALOG.md:325` |
| catalog | behaviour model ("the authority … second mandatory read") | `docs/PROJECT_FILE_CATALOG.md:327` |
| catalog | `CLAUDE.md` "The learning loop", contract amendment | none (catalog §1-8 is the 2026-08-20 snapshot; §9 indexes only 2026-11-13 documents, `:1090-1098`) |
| behaviour model | catalog | `docs/PIPELINE_BEHAVIOUR_MODEL.md:9`, `:21`, and others |
| behaviour model | map | `docs/PIPELINE_BEHAVIOUR_MODEL.md:64`, `:97`, `:466`, `:676-678` |
| map | catalog, behaviour model, `CLAUDE.md` | none |

So: the owner's intent (`CLAUDE.md`) and the map never point at each other; the map has no currency
note, while the behaviour model has one (`PIPELINE_BEHAVIOUR_MODEL.md:11-27`); the catalog calls the
map canonical with no warning.

### 5.2 Options

**Option A — map v1.3: OV becomes §0, every status row split into "intended" and "built".**
- Cost: high. Re-verify all 17 rows of map §2 and the 7 rows of §3 against code, add rows for Step 0,
  Chapter 14, walk-forward, regime path; then keep them current.
- Risk: the map becomes a second status table beside the TODO, the audits and the behaviour model —
  the drift OV itself warns against (OV:140). Two numbering schemes in one file. The map's evidence
  sections (§4-§13) get mixed with intent text. The owner's intent would sit in two places
  (`CLAUDE.md` and map §0) in different words.

**Option B — OV as a short companion with no status, plus a currency note on map v1.2.**
- OV is cut to: yardstick, the diagram with every arrow marked "intended", the responsibility table
  without status words, and the owner's nine links quoted word for word from `CLAUDE.md:51-66`
  (no paraphrase). It says: intent = `CLAUDE.md` "The learning loop"; built behaviour = behaviour
  model + TODO + audits; it decides nothing.
- The map body is unchanged. A dated currency note at its top (same form as
  `PIPELINE_BEHAVIOUR_MODEL.md:11-27`) lists the §4 rows above and points to OV for intent and to the
  TODO rows for status.
- Cost: low. One new file, one note block on the map, one catalog row, two one-line pointers.
- Risk: a third file describing the architecture. Kept small by no status table and word-for-word
  quotes of the owner text, so nothing in OV can drift from `CLAUDE.md` without being visibly a copy.

**Option C — no new file: add the diagram to `CLAUDE.md` "The learning loop" or to behaviour model §1.**
- Cost: lowest.
- Risk: `CLAUDE.md:43-73` is the owner's intent record; adding Beta's diagram there edits the owner's
  intent text, which is his call. The behaviour model is a 2026-08-03 snapshot (`:11-12`); adding 2026-11
  intent to it mixes eras.

**Recommendation: Option B.** It keeps the map's evidence and corrections as they are, puts status in
the places that already hold it (TODO, audits, behaviour model), and leaves one source of intent
(`CLAUDE.md`) that OV only quotes. Before landing, OV needs: a valid `## Prior record` (§0); "existing
walk-forward gate" changed to "intended" (OV:108); the routine 3→5→6 path marked as code, not owner
intent, until Q1 is answered; the owner questions Q1-Q8 either answered or listed in OV as open.

### 5.3 Drafted text (not applied)

**Catalog entry** — insert in `docs/PROJECT_FILE_CATALOG.md` §3.1 directly after the map row (`:325`):

```
| `TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md` | **What is the learning loop meant to look like, on one screen?** A diagram and responsibility table of the owner's intended loop (Steps 0-6, Chapter 13 grading and regime change, Chapter 14 why-reports, continuous selfplay, the walk-forward gate, WATCHER applying approved changes). **Intent only: it carries no status and decides nothing.** The owner's own words govern: `CLAUDE.md` "The learning loop" and the 2026-11-24 amendment at the top of `CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md`. What is built: `PIPELINE_BEHAVIOUR_MODEL.md`, `TODO_CONSOLIDATED.md` and the chapter audits. Drafted by Beta, reconciled by Alpha 2026-11-28. |
```

And one sentence appended to the map row (`:325`):

```
 Its status tables (§2, §3) predate the owner's learning-loop intent of 2026-11-24; read its currency note first, and `TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md` for the intended loop.
```

**AGENTS.md pointer** — after `AGENTS.md:42` ("… section "The learning loop". Read it."):

```
A one-screen diagram of the same loop, intent only and with no status: `docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md`. Where it differs from `CLAUDE.md`, `CLAUDE.md` governs.
```

**CLAUDE.md pointer** — after `CLAUDE.md:73` ("Earlier record of the same picture: …"):

```
One-screen diagram of this loop (intent only, no status): `docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md`. Where it differs from this section, this section governs.
```

`CLAUDE.md` and `AGENTS.md` are the owner's files; adding these lines is his decision (OV:142).

---

## 6. Limits

- Code was read, not run. "BUILT" means a path exists, not that it has run on real draws.
- `PIPELINE_BEHAVIOUR_MODEL.md` §1.3 (2026-08-03) was used for E2, E4, E6-E9 without re-reading the
  Step 2-6 code.
- Which draws selfplay reads, whether gate draws are kept from it, and selfplay's fitness formula were
  not traced (UNVERIFIED).
- Live `watcher_policies.json` values (`test_mode`, `auto_approve_in_test_mode`, `approval_route`)
  decide which E11 route runs; not read.
