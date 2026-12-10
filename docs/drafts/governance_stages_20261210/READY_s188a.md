# READY s188a: the S176-S179 stage rules marked superseded

Date 2026-12-10. Base: main `2ca1340`. Documents only. Nothing was committed, pushed or launched.

## Prior record

**Searches run** (repo root, `/bin/grep`)

| Command | Scope |
|---|---|
| `-rlE 'S179'` and `-rlE 'BOOTSTRAP\|CALIBRATING'` | `docs/` and all `.md` (covers the catalog, TODO, BACKLOG, LEADS, proposals, audits, chapters; hits under `docs/exchange/` were not opened) |
| `-nE 'S17[6-9]\|KPI_GOV'`, `-nE 'audit.only\|BOOTSTRAP\|calibrat'` | fact file, catalog, Chapter 13 chapter and audit, BACKLOG, LEADS, behaviour model, Chapter 14 |
| `-nEi 'WATCHER\|person\|approv'` and the stage names | `AGENTS.md` |
| `git grep -ln <document name>` | `.py`, `.sh`, `.json`, manifests: no file pins the hash of an edited document that I found |
| Read by line range | every place in section 4 of the research report |

**Documents that decide this**

- `docs/drafts/governance_stages_20261210/RESEARCH_s185a.md` sections 4 and 5: the list worked from.
- `logs/e2e_session/OWNER_RULING_no_manual_approval_20261130.txt:2`: "The walk-forward gate approves, not a person."
- `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`, entries 2026-12-10 07:47 to 08:23: WATCHER autonomy; "yes" to this change. It names the fact file, the catalog and `CLAUDE.md:65`.
- `docs/TODO_CONSOLIDATED.md:121` (item 7: gate landed, apply off, first real test left), `:325` (B129), `:587` (S179 row).

| Item | Label |
|---|---|
| Stage rules superseded | ALREADY RECORDED (owner, 2026-12-10 08:23). This change writes it down |
| No person approves each change | ALREADY RECORDED (owner, 2026-11-30) |
| Stage rules in the Step 1 rerun proposal | CHANGES A RULING if marked. Not touched; needs the owner |

**Not searched:** the rig hosts, ser8, the private repository, `/home/michael/tfm_gate_state`, other worktrees apart from the research report.

## Facts checked before editing

- The gate's apply switch is off: `configs/walk_forward_gate.json:6` reads `"apply": "off"`.
- Its first real test has not been run: `docs/TODO_CONSOLIDATED.md:121`, "Left: the finish line (first real test, ...)".
- The gate landed in `c265d3c`.
- Outside the loop a fired trigger still asks for a person: `requires_approval=True`, `chapter_13_triggers.py:438`. The notes in the Chapter 13 documents say so.

## Edits

All edits but the last only add text. No old text was removed except the one sentence in `CLAUDE.md`. Each note sits on the same
line as the text it marks, so line numbers do not move. `CLAUDE.md` grows by two lines, so its lines after 65 move by two.
Long old lines are shown by their start and end.

| # | File:line | Old text | New text |
|---|---|---|---|
| 1 | `docs/TFM_PROJECT_FACTS_SKILL.md:1047` | completion nobody has checked. **Does not touch a step-1-confined soak.** | ADDED: [SUPERSEDED 2026-12-10 (owner): the S176-S179 stage rules (BOOTSTRAP, CALIBRATING, GOVERNED) were planning and were never built; the current walk-forward gate (item 7, c265d3c) does not use them. Research: docs/drafts/governance_stages_20261210/RESEARCH_s185a.md. Owner rulings: 2026-11-30 (the gate approves, no manual approvals), 2026-12-10 (WATCHER autonomy, CLAUDE.md section 1 rule 3). Not superseded: the no-look-ahead rule of S176 section 7 Phase C, which the driver, the grader and the gate still use. The S179 implementation did not land (`docs/CHAPTER_13_AUDIT.md:506`).] |
| 2 | `docs/TFM_PROJECT_FACTS_SKILL.md:2683` | \| 8 \| whether the **S179-authorised KPI governance implementation landed** is still unestablished — no changelog in the entire Gate-12 window mentions KPI. **Not a claim that it did not land** \| | ADDED: [SUPERSEDED 2026-12-10 (owner): it did not land (`docs/CHAPTER_13_AUDIT.md:506`); the S176-S179 stage rules were planning and the current gate does not use them; `docs/drafts/governance_stages_20261210/RESEARCH_s185a.md`.] |
| 3 | `docs/PROJECT_FILE_CATALOG.md:129` | \| `TB_RULING_S176_WATCHER_KPI.md` (827L) \| Beta's review of the S176 WATCHER retrain-KPI f ... ntly checked against live public `main` at `0c3166a`. \| **RULED.** Follow-up: `CLAUDE_CODE_BRIEF_S176_FOLLOWUP_v1.md`. \| **YES** \| | ADDED: [SUPERSEDED 2026-12-10 (owner): the S176-S179 stage rules were planning, never built, and the current walk-forward gate does not use them; `docs/drafts/governance_stages_20261210/RESEARCH_s185a.md`. This covers its stage rules (sections 5, 7 Phases D and E). Not superseded: the no-look-ahead rule of S176 section 7 Phase C, which the driver, the grader and the gate still use.] |
| 4 | `docs/PROJECT_FILE_CATALOG.md:132` | \| `TB_RULING_S179_IMPLEMENTATION_AUTH.md` (552L) \| Beta's binding review of the **v1.2 add ... ntation has landed was **not established in this pass either** — see §7 gap 8. \| **YES** — the live authority for KPI governance \| | ADDED: [SUPERSEDED 2026-12-10 (owner): the S176-S179 stage rules were planning, never built, and the current walk-forward gate does not use them; `docs/drafts/governance_stages_20261210/RESEARCH_s185a.md`. S179 is no longer the live authority for them. It did not land (`docs/CHAPTER_13_AUDIT.md:506`).] |
| 5 | `docs/PROJECT_FILE_CATALOG.md:1051` | \| 8 \| **Whether the S179-authorised KPI governance implementation has landed is still not  ... . **This is not a claim that it did not land**; it is a claim that fourteen days of committed session records do not mention it. \| | ADDED: [SUPERSEDED 2026-12-10 (owner): it did not land (`docs/CHAPTER_13_AUDIT.md:506`); the S176-S179 stage rules were planning and the current gate does not use them; `docs/drafts/governance_stages_20261210/RESEARCH_s185a.md`.] |
| 6 | `docs/CHAPTER_13_AUDIT.md:192` | - What else must change: nothing in code is holding them back, so lifting changes no behaviour until S1 is also lifted. The ruled repair needs a walk-forward baseline, which S179 `:546` ties to S172 Phase 7 scheduling. | ADDED: [SUPERSEDED 2026-12-10 (owner): the S176-S179 stage rules (BOOTSTRAP, CALIBRATING, GOVERNED) were planning and were never built; the current walk-forward gate (item 7, c265d3c) does not use them. Research: docs/drafts/governance_stages_20261210/RESEARCH_s185a.md. Owner rulings: 2026-11-30 (the gate approves, no manual approvals), 2026-12-10 (WATCHER autonomy, CLAUDE.md section 1 rule 3). The code is unchanged: outside the loop a fired trigger still asks for a person's approval (`chapter_13_triggers.py:438`).] |
| 7 | `docs/CHAPTER_13_LIVE_FEEDBACK_LOOP.md:719` | >   except the human gate. | ADDED: [SUPERSEDED 2026-12-10 (owner): the S176-S179 stage rules were planning, never built, and the current walk-forward gate does not use them; `docs/drafts/governance_stages_20261210/RESEARCH_s185a.md`. The code is unchanged: outside the loop a fired trigger still asks for a person's approval (`chapter_13_triggers.py:438`).] |
| 8 | `docs/CHAPTER_13_LIVE_FEEDBACK_LOOP.md:1636` | > `audit_only` gate inside `request_selfplay` (governed; not implemented, U3). | ADDED: [SUPERSEDED 2026-12-10 (owner): the S176-S179 stage rules were planning, never built, and the current walk-forward gate does not use them; `docs/drafts/governance_stages_20261210/RESEARCH_s185a.md`.] |
| 9 | `docs/CHAPTER_13_LIVE_FEEDBACK_LOOP.md:1711` | \| S1 \| Retrain without human approval \| Chapter §10.1, §20.3; `docs/PIPELINE_BEHAVIOUR_MOD ... TATION_AUTH.md:525-532` \| A fired trigger running Steps 3→5→6 / 1→6 unattended (no production auto-execute path exists yet; B16) \| | ADDED: [SUPERSEDED 2026-12-10 (owner): the S176-S179 stage rules were planning, never built, and the current walk-forward gate does not use them; `docs/drafts/governance_stages_20261210/RESEARCH_s185a.md`. On the gate route the gate approves, not a person (owner 2026-11-30). The code is unchanged: outside the loop a fired trigger still asks for a person's approval (`chapter_13_triggers.py:438`).] |
| 10 | `docs/CHAPTER_13_LIVE_FEEDBACK_LOOP.md:1712` | \| S2 \| KPI triggers active before calibration \| `docs/TB_RULING_S176_WATCHER_KPI.md:795-82 ... TION_AUTH.md:513-547` \| Triggers requesting retrains on their present definitions (no behaviour change unless S1 is also lifted) \| | ADDED: [SUPERSEDED 2026-12-10 (owner): the S176-S179 stage rules were planning, never built, and the current walk-forward gate does not use them; `docs/drafts/governance_stages_20261210/RESEARCH_s185a.md`. The code is unchanged: outside the loop a fired trigger still asks for a person's approval (`chapter_13_triggers.py:438`).] |
| 11 | `docs/CHAPTER_CORRECTIONS_REPORT_20261111.md:503` | - Held by: `TB_RULING_S176:795-821`; `S179:513-547`. | ADDED: [SUPERSEDED 2026-12-10 (owner): the S176-S179 stage rules were planning, never built, and the current walk-forward gate does not use them; `docs/drafts/governance_stages_20261210/RESEARCH_s185a.md`.] |
| 12 | `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:21` | >    exists" (`docs/CHAPTER_13_AUDIT.md:90`, `:192`). | ADDED: [SUPERSEDED 2026-12-10 (owner): the S176-S179 stage rules were planning, never built, and the current walk-forward gate does not use them; `docs/drafts/governance_stages_20261210/RESEARCH_s185a.md`. Point 1 itself is unchanged.] |
| 13 | `docs/drafts/item7_v1/SWITCH_ON_LIST_DRAFT_20261201.md:39` | BOOTSTRAP ends at 30 counted grades, built with item 7. | ADDED: [SUPERSEDED 2026-12-10 (owner): no BOOTSTRAP stage was built, and the owner removed the 30-grade exit on 2026-12-01; `docs/drafts/governance_stages_20261210/RESEARCH_s185a.md`.] |
| 14 | `docs/drafts/item7_v1/SWITCH_ON_LIST_DRAFT_20261201.md:165` | (TODO `:55`; `OWNER_RULING_no_manual_approval_20261130.txt:4`). | ADDED: [SUPERSEDED 2026-12-10 (owner): no BOOTSTRAP stage was built, and the owner removed the 30-grade exit on 2026-12-01; `docs/drafts/governance_stages_20261210/RESEARCH_s185a.md`.] |
| 15 | `docs/drafts/item7_v1/SWITCH_ON_LIST_DRAFT_20261201.md:210` | 5. Item 7 (the gate, BOOTSTRAP at 30): then `--regime-step0` (once it is wired), `--step2-apply on` as the | ADDED: [SUPERSEDED 2026-12-10 (owner): no BOOTSTRAP stage was built, and the owner removed the 30-grade exit on 2026-12-01; `docs/drafts/governance_stages_20261210/RESEARCH_s185a.md`.] |
| 16 | `docs/TODO_CONSOLIDATED.md:587` | \| [2026-12-07 recount: the open question is partly answered: `d1dfa3f` built a sealed-pool ledger (`predictions/sealed_p ... (note added at the start of the cell) | ADDED: [2026-12-10 (task s188a): research s185a (`docs/drafts/governance_stages_20261210/RESEARCH_s185a.md`) found that the S176-S179 stages (BOOTSTRAP, CALIBRATING, GOVERNED) were an approved design and were never built, and that the current walk-forward gate (item 7, `c265d3c`) does not use them. The owner marked the stage rules superseded (2026-12-10 08:23). This row is about S179's other parts (ranked unique artifact, Hit@K availability, evaluation identity); no owner ruling on those was found. Closing or re-scoping this row is the owner's call. Still OPEN, counts unchanged] |
| 17 | `CLAUDE.md:65` | 9. **WATCHER** applies what passes. A person approves each change for now. | REPLACED by: 9. **WATCHER** applies what passes. The walk-forward gate approves each change; no person approves it (owner ruling, 2026-11-30). The gate's apply switch is off on main until its first real test (`configs/walk_forward_gate.json:6`). |

**Wording beyond the brief's form**

- The S176 notes say that its no-look-ahead rule (section 7 Phase C) is **not** superseded. The research report asks for this: the driver, the grader and the gate still use it.
- Edits 6 to 16 go past the three files named in the owner's question. The brief asked for every listed place. Each is a separate line, so any one can be dropped.
- Edit 12 sits inside the owner's own amendment of 2026-11-24. It marks only the "Prior record" sentence. **The owner may want to look at this one.**

## Checked and left alone

| Place | Reason |
|---|---|
| `AGENTS.md` | No person-approves sentence and no stage rule. `:50-56` already says walk-forward is the gate; `:135` already covers WATCHER |
| `docs/TB_RULING_S176*` to `S179*` | Rulings are history |
| `docs/PROJECT_FILE_CATALOG.md:130`, `:131` | Already say superseded by S178 and S179 |
| `docs/PROJECT_FILE_CATALOG.md:541`, `:543`, `:982` | Say the state-machine proposals are recommend-only. Not presented as in force |
| `docs/CHAPTER_7_PREDICTION_GENERATOR.md:697`, `:1546`; `docs/CHAPTER_7_AUDIT.md:228`, `:402` | S179 section 2.5 is about pool ranking, not the stages. No owner ruling on it was found |
| `docs/TODO_CONSOLIDATED.md:106` (`:104` in the research) | "Governing rule is audit-only". The gap it records (daemon and non-loop callers) is real and open. The brief allows one TODO note |
| `docs/TODO_CONSOLIDATED.md:834` (`:828` in the research) | Settled row; points to `:587` |
| `docs/drafts/item6_v1/READY_ITEM6_SYNC_20261130.md:40` | Dated record of the owner's answer on that day |
| `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_0.md`, `_v1_1.md` | Needs the owner's word; see below |
| `docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md:47`, `:78`, `:110` | **Still wrong.** Says human approval is required "under the current owner intent". It is the same stale sentence as `CLAUDE.md:65`, but it is not a stage rule and the brief gives no edit for it. Recommended as a follow-up |
| `docs/CHAPTER_13_LIVE_FEEDBACK_LOOP.md:692-694`, `:1411`, `:1486`; `docs/CHAPTER_13_AUDIT.md:183-186` | Person approval is still how the code outside the gate works (`chapter_13_triggers.py:438`) |
| `docs/CHAPTER_13_IMPLEMENTATION_PROGRESS.md:71-75`, `:190`; `..._v1_2.md:432`, `:464`; `docs/CHAPTER_13_LIVE_FEEDBACK_LOOP_v1_1.md:480-482` | Older versions; describe v1 |

Not on the research list, seen on the way, left alone: `docs/CHAPTER_13_AUDIT.md:29-30`, `:90`, `:125-126` and
`docs/CHAPTER_13_LIVE_FEEDBACK_LOOP.md:1416` also cite S179 as the approved repair.

The installed skill copy `~/.claude/skills/tfm-project-facts/SKILL.md` already differed from the tracked fact file before this
change and was not edited. Sessions that load the skill will still read "LIVE AUTHORITY" until it is refreshed. The pasted
Project-instructions copy of `CLAUDE.md` also needs the new item 9.

## The Step 1 rerun proposal (not touched)

The brief names v1.0. **v1.1 supersedes it** (`docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:5`) and is the version the owner
accepted on 2026-11-14 (`:6`). Both carry the stage rules.

**v1.1, lines that rely on the stage rules or the S179 gates**

- `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:54`

  ```text
  | 12 | `docs/TB_RULING_S176_WATCHER_KPI.md:456`, `:692-727`; `docs/TB_RULING_S179_IMPLEMENTATION_AUTH.md:225-300`, `:513-546` | Reruns become autonomous only after a walk-forward baseline. A rerun request needs the consumer gate **and** the execution-chokepoint recheck. BOOTSTRAP: regime triggers audit-only | ALREADY RECORDED. §2.5 lifts nothing |
  ```
- `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:229`

  ```text
  | An approved Chapter 13 full-pipeline request (regime shift) | Only after **both** S179 gates exist: the request-consumer gate and the execution-chokepoint recheck. A request marked approved is not a substitute | Not enabled by this design. Audit-only under BOOTSTRAP |
  ```
- `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:341`

  ```text
  - **The next-chunk loop, launch and approval gates.** Separate tracks (S179; the delegated
  ```
- `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:383`

  ```text
  6. Authority and freshness: the clean stops; no default search on error; no bypass of
  ```
- `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:384`

  ```text
  BOOTSTRAP; no inherited pins.
  ```

`:410` only records that the S179 gates were not checked on VM101.

**v1.0, the same**

- `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_0.md:47`

  ```text
  | 10 | `docs/TB_RULING_S176_WATCHER_KPI.md:456`, `:692-725`; `docs/TB_RULING_S179_IMPLEMENTATION_AUTH.md:205-300`, `:513-546` | Reruns become autonomous only after a walk-forward baseline exists. The walk-forward forbids draw t or later from reaching window selection. BOOTSTRAP: every regime trigger is audit-only. A `pipeline_rerun` request must pass a generic gate | ALREADY RECORDED. §2.5 routes through it and lifts nothing |
  ```
- `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_0.md:180`

  ```text
  | An approved Chapter 13 full-pipeline request (regime shift) | `agents/watcher_agent.py:3845-3883`, after the S179 gate | Human approval today. Audit-only under BOOTSTRAP until S179's gates are built |
  ```
- `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_0.md:257`

  ```text
  - **The next-chunk loop, launch and approval gates** (Stage A Q8 rows 3, 6, 11). R5 for
  ```
- `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_0.md:258`

  ```text
  those depends on the S179 and delegated-run gates, which are separate tracks.
  ```

`:312` only records that the S179 gates were not checked on VM101.

**What would change if they were marked superseded.** The regime-change route to a new Step 1 search would no longer wait for the
two S179 gates or for a BOOTSTRAP exit, and the acceptance check "no bypass of BOOTSTRAP" (v1.1 `:383-384`) would fall away.
The owner would then need to name what authorises that route instead, which his 2026-12-10 rulings point to as WATCHER's own rules (B129, B109).

## Landing check

`python3 scripts/todo_landing_check.py` in this worktree: "todo landing check: pass against base HEAD", exit code 0.
No test suite was run; no code changed.

## Landing file list

| File | sha256 |
|---|---|
| `CLAUDE.md` | `2daeff1c2d7ac78bd10ddc90b1ce21a738da3bc5b2bf49186968d5375529cd03` |
| `docs/CHAPTER_13_AUDIT.md` | `ab5df6f2275bd7386e067240cedb75e9b91d82e5cdbdd25ee8e6b0029f8958d5` |
| `docs/CHAPTER_13_LIVE_FEEDBACK_LOOP.md` | `f82a678824b9df758bc4354338367e9098a2dc8c055f43fee0eed55a3a3cfcca` |
| `docs/CHAPTER_CORRECTIONS_REPORT_20261111.md` | `9c37ad5bc66fc161b15ce7a95c651bbccd1d054c67a877fcfdc2931f2a795342` |
| `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md` | `5054954e9b86e5af0f1fe2ccb674bcf1757bc01303d0ec53f9bea9c3fbe1378e` |
| `docs/PROJECT_FILE_CATALOG.md` | `ae22c69169d1bf456c3fd392bf1505b144e65c9a7a5ce4fe5fcf3aa80acd7ca0` |
| `docs/TFM_PROJECT_FACTS_SKILL.md` | `cc8dadf683f1f40e90df71181db689a01eb3405bd8f5879007e20442cf8c1390` |
| `docs/TODO_CONSOLIDATED.md` | `9f3bdc112c6c7bfbc32800c0de20d93d3ccf3ca9e6a5da80fd9ea2cde3717229` |
| `docs/drafts/item7_v1/SWITCH_ON_LIST_DRAFT_20261201.md` | `a00c56551bcb5ef93bb7107e10046991cd071c39abcf381dd3ee5d58929693ff` |
| `docs/drafts/governance_stages_20261210/RESEARCH_s185a.md` | `1592a11b640bc38b651a5dab69b29cf9575694f4f37fa69581404c63e0884a5f` |
| `docs/drafts/governance_stages_20261210/READY_s188a.md` | this file; its hash is in the agent's final message |

`RESEARCH_s185a.md` is a byte-for-byte copy of the report in the s185a worktree (same sha256).
