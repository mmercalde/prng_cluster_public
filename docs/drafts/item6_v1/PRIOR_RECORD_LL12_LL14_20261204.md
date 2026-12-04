# Prior record and draft outline: item 6 lane 3, LL-12 (hit and rank validation) and LL-14 (selfplay proposer)

Task s92r-prior, 2026-12-04. Read-only on code. Base: main `7cd4158`. Branch: `origin/selfplay-nn` `1338194`
("WIP snapshot ... not reviewed, not landed"). Plan: `origin/ch14-learn` `7368f34`.
No code was run. Nothing here measures pool hit rate; every test figure cited is a CPU fixture count from a record.

## Prior record

### Searches run (from the worktree root, at `7cd4158`)

Pattern `P='LL-12|LL-14|selfplay_proposer|chapter_13_hit_validation|hit_rate_shadow|lane 3'`:

```
/bin/grep -lE "$P" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* \
  docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md
/bin/grep -rlE "$P" docs/exchange/
/bin/grep -rln '0, 4402' docs
git show 1338194:<file> ; git diff 41ad509 1338194 --stat
git show origin/ch14-learn:docs/drafts/ch14_v1/PLAN_CH14_LEARNING_LOOP.md | grep -n 'LL-12\|LL-14'
/bin/grep -n <imported names> selfplay_orchestrator.py inner_episode_trainer.py policy_transform.py \
  chapter_13_acceptance.py policy_conditioned_episode.py
```

Hits: catalog, TB rulings, TB ruling requests, proposals, BACKLOG, LEADS: none.
`docs/CHAPTER_4_AUDIT.md:60` matches "lane 3" only as a feature group in `survivor_scorer.py`. It is not about this subject.
`docs/TODO_CONSOLIDATED.md`: rows below. `docs/exchange/`: the X-SELFPLAY-DESIGN R1/R2, X-SELFPLAY-NN R1, X-ITEM6-PLAN R1
reviews; `sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md:157-158,264,371`; four Alpha requests (not cited separately, since
the Beta answers and the owner files carry the decisions).

### Records that already decide something about LL-12 or LL-14

| # | Record | What it says | Label |
|---|---|---|---|
| R1 | `logs/e2e_session/OWNER_RULING_item3_scope_20261127.txt:3-7` | Owner, 19:16, word for word: "you are led developer- i trust your direction". Lead decision 1 under that: "Lane 3 (selfplay_proposer.py, chapter_13_hit_validation.py, the transforms field and promote_lineage in chapter_13_acceptance.py; LL-12, LL-13, LL-14, CD-17) moves to to-do item 6 (loop wiring)." | ALREADY RECORDED |
| R2 | same file `:8` | NN-Q and NN-A are not gates; "The neural net is judged like the tree models, by the walk-forward on unseen draws (to-do item 7)." | ALREADY RECORDED |
| R3 | `logs/e2e_session/OWNER_RULING_selfplay_contract_not_binding_20261123.txt:2-4` | Owner, word for word: "#3 is a beta rule - not binding unless you say" (#3 = `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md`). Lead keeps one rule as a leak control and a setting: "a candidate is never judged on the draws it is later tested on." The branch LL-12 implements this as `judge_test_separation` (`1338194:chapter_13_hit_validation.py:33-38`, default `enforce` at `:132`). | ALREADY RECORDED |
| R4 | `logs/e2e_session/OWNER_RULING_defaults_20261123.txt:2-4,8,10` | Owner, word for word: "I'm not sure on those questions", then "Yes" to recommendation 4: "Selfplay keeps a winner's changes when it is promoted (promote_lineage = keep as default)." Condition: "each default flips only when that piece of work is landed, which still needs his yes at the time." | ALREADY RECORDED. On main `promote_lineage` defaults to `drop` (`chapter_13_acceptance.py:73`, `:747-754`); the flip still needs the owner's yes |
| R5 | `logs/e2e_session/OWNER_RECORD_selfplay_evening_20261203.txt:2-3` | Owner, word for word: "self play is supposed to be almost like alpha  go- and the monte carlo runs- its supposed to be free range to find things"; "Monte Carlo=a large number of random plays". | ALREADY RECORDED. Bears on LL-14: a one-field local move is not the free-range search (R11) |
| R6 | same file `:6` | Owner 20:40, word for word: "...Selfplay's proposer, lineage and hit scoring sit on the branch selfplay-nn. They were moved to item 6, whose plan left them out, and the follow-up plan was never written. ... And it needs landed!" | ALREADY RECORDED. This document is the prior record for that owed plan |
| R7 | same file `:11-12` | Owner 21:12, word for word: "Bayesian for the first run, and wire random in alongside it." Lead's reading: the random sampler is wired "in parallel with the lane 3 landings, for the continuous selfplay loop." | ALREADY RECORDED (sampler work is the X-RANDOM-SCREEN thread, not lane 3) |
| R8 | `logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt:10-12` | Owner 04:02, word for word: "# 2 ye #3 yes #4 i agree". Read as: land practice library, CD-17, LL-13 as one commit; random sampler to Beta first; "discovery play reads [0, 4402) only". Tracked at `docs/TODO_CONSOLIDATED.md:94` ("Not enforced in code yet: no discovery play reads real history until a refusal exists"). | ALREADY RECORDED. Binds any LL-12 run on real history |
| R9 | `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:786-792` | "Lane 3 is not in this plan (BR1 F2)." It "gets its own plan, 'item 6 lane 3', after this one"; "item 6 is not closed until lane 3 lands. Promotion authority stays with the standing walk-forward gate and human approval". | ALREADY RECORDED |
| R10 | `docs/exchange/from_beta/X-SELFPLAY-DESIGN_R2_BETA_REVIEW.md:55-56` | Beta Q4: LL-12 and LL-14 "Rework first" (section 3 below). | ALREADY RECORDED (not binding) |
| R11 | `docs/exchange/from_beta/X-SELFPLAY-DESIGN_R1_BETA_REVIEW.md:71` | One-field proposer: "Drop it as the primary search. Keep valid field checking, seeded reproduction and duplicate rejection for an optional local move within a broader sampler." | ALREADY RECORDED (not binding) |
| R12 | `docs/exchange/from_beta/X-SELFPLAY-NN_R1_BETA_REVIEW.md:34` | "Leave the branch's LL-12 `fit_predict_neural_net`/`X_score` seam and its score-result collector with the hit-validation caller." Main's changelog confirms it was not carried: `inner_episode_trainer.py:38-39`. | ALREADY RECORDED |
| R13 | `docs/drafts/item6_v1/RECONCILIATION_SELFPLAY_20261203.md:66,68` (§2), `:93` (§4), `:212-215` (§12 Q4 table) | LL-12, LL-14 branch-built on `1338194` ("part of 10/10 gates, 34/34 mutants", CPU fixtures); a hit score inside selfplay's loop is "missing from the integrated main path" (`:193`); dispositions as Beta R2 Q4. | ALREADY RECORDED |
| R14 | `docs/TODO_CONSOLIDATED.md:50` (item 3 row), `:67` (item 6 row), `:90` (LL crosswalk), `:221` (§3(b) proposal heuristics), `:222` (§3(b) promotion seam) | Item 6 row: "LL-12 and LL-14 stay branch-built, unlanded, rework first, and their main integration plan is owed. Item 6 stays open." `:221`: `propose_transform_update` returns the transforms unchanged, still OPEN. `:222`: "ACCEPT still changes no Step-1 parameter. Still OPEN". | ALREADY RECORDED |
| R15 | `origin/ch14-learn:docs/drafts/ch14_v1/PLAN_CH14_LEARNING_LOOP.md:142,144,231,235` | LL-12: `selfplay_validation {r2_legacy, hit_rate_shadow}`, default `r2_legacy`; "Default is bit-identical"; Beta class "Yes for the grading leg (verifier); the rest no". LL-14: `proposer {inherit, attribution_prior, local_search}`, default `inherit`; Beta class "No". Order: "W2-b: LL-12. It starts after `selfplay-nn` lands"; "W3-a: LL-14 ... Then LL-16". | ALREADY RECORDED (plan never landed on main) |
| R16 | `logs/e2e_session/OWNER_RULING_item7_q7_allowlist_20261201.txt:2` | Gate requesters: "Not yet: selfplay directly, LLM proposals." | ALREADY RECORDED. Any LL-14 output reaching the gate needs a new owner decision |
| R17 | `logs/e2e_session/OWNER_RULING_no_manual_approval_20261130.txt:1-3` | Owner: "I don't want to be manually approving". The walk-forward gate (item 7) approves. | ALREADY RECORDED. LL-12's Chapter 13 decision is development evidence, not the approver |
| R18 | `docs/drafts/item6_v1/READY_s90c-ll13-lineage_20261204.md`; `chapter_13_acceptance.py:84,258-260,771-835` | LL-13 landed `406c889`: optional `transforms`, `parent_policy_id`, `fingerprint`, inert under `drop`. | ALREADY RECORDED |

Items this document raises: the gap table (section 2) is NEW as a consolidated list, though each "absent at the base"
fact for `resolve_step5_mirror` and `fit_predict_neural_net` is ALREADY RECORDED (R10, R12). The integration outline
(section 5) is NEW. Nothing here CHANGES A RULING. The `promote_lineage` default flip (R4) and selfplay as a gate
requester (R16) are named as owner decisions, not taken.

## 2. Branch code versus main

### 2a. What the branch LL-12 / LL-14 code needs that main does not have (since `5c0e8d2`)

| Needed by | Branch reference | Main state |
|---|---|---|
| LL-12 `_resolve_xy` | `1338194:chapter_13_hit_validation.py:376` imports `selfplay_orchestrator.resolve_step5_mirror` (defined `1338194:selfplay_orchestrator.py:335-349`) | Absent. Main has `survivors_to_xy_step5` (`selfplay_orchestrator.py:445`) and `input_profile` `selfplay`/`step5` (`:236-238`). |
| LL-12 `fit_and_score` | `:223` imports module-level `survivors_to_xy(..., target_field, exclude_features, feature_names)` (`1338194:selfplay_orchestrator.py:352-360`) | Absent under that name and signature. Main has the method `SelfplayOrchestrator._survivors_to_xy(self, survivors)` (`selfplay_orchestrator.py:1504`) and `survivors_to_xy_step5(survivors)` (`:445`). |
| LL-12 NN arm | `:236` imports `inner_episode_trainer.fit_predict_neural_net` (`1338194:inner_episode_trainer.py:431`) | Absent; "LL-12 fit_predict_neural_net / X_score seam NOT carried" (`inner_episode_trainer.py:38-39`). Main NN path: `_train_fold_subprocess` `:967`, `_run_fold_in_dir` `:1006`. |
| LL-12 `TrainerConfig(...)` kwargs | `:229-233`: `model_types, n_jobs, random_state, device_profile, nn_options, subprocess_work_dir, keep_subprocess_artifacts` | Present on main (`inner_episode_trainer.py:159,176,179,187,189`, by grep of the class body `:151-232`). Constructor behaviour not re-checked: UNVERIFIED. |
| LL-12 decision | `:709-711` calls `validate_selfplay_candidate(cand, hit_evidence=ev, active_policy=...)` with `validation_mode` `hit_rate_shadow` (`1338194:chapter_13_acceptance.py:74-80,791-799,769-773`) | Absent. Main signature takes `policies` and `promote_lineage` only (`chapter_13_acceptance.py:860-866`); no `VALIDATION_MODES`, no `hit_rate_shadow`. |
| LL-12 walk-forward mode | `WF_INTERFACE` (`:602-613`) against "e2e_walk_forward.py 0.2.0, sha256 31b033c4..." | Main driver is `0.2.0-draft-20261123 (ADDENDUM_1)` (`scripts/diagnostics/e2e_walk_forward.py:85`), sha256 prefix `3640f8457145` (taken this session). The interface paths must be re-verified; pins are spec-supplied and checked at run time (`:481-489`), so a mismatch fails closed. |
| LL-12 rank source | `--emit-value-ordering full_vote` (`:117-123`), harness "sha256 bbb04e81..." | The flag exists on main (`scripts/diagnostics/e2e_vote_harness.py:91,1123,1337`); main harness sha256 prefix `3f2574f924ad`. Grader `rank_summary` and `previously_inspected_blocks` exist (`scripts/diagnostics/e2e_grader.py:240,406`). |
| LL-14 wiring | `SelfplayConfig.proposer/proposer_seed/proposer_options` (`1338194:selfplay_orchestrator.py:213-217`), validation `:552-556`, call `:886-896`, CLI `--proposer` `:1399` | Absent: no `proposer` in `selfplay_orchestrator.py` (grep, 0 hits). `propose_transform_update` is still the placeholder (`policy_conditioned_episode.py:373-382`, called `:475`). |
| LL-14 imports | `1338194:selfplay_proposer.py:57-63`: `ABSOLUTE_MIN_SURVIVORS, FORBIDDEN_MASK_FIELDS, PolicyViolationError, apply_policy, compute_policy_fingerprint` | All present (`policy_transform.py:45,48,61,489,590`). |
| LL-14 field list | declared refused list with "TODO-E2E-LOOP-1: replace ... by the LL-1 feature manifest namespace" (`1338194:selfplay_proposer.py:39-44`) | LL-1 manifest is on main (`7cac105`, per `docs/TODO_CONSOLIDATED.md:90`); the proposer does not read it. |

### 2b. What main has that the branch code does not expect

| Main | Effect on the branch code |
|---|---|
| LL-13 rebuilt as inert optional fields with lineage validation (`chapter_13_acceptance.py:84,258-260,771-835`; `drop` default `:747-754`) | Branch `SelfplayCandidate.transforms` (`1338194:chapter_13_acceptance.py:255,276`) and its own fingerprint check (`:756-763`) are replaced; LL-12 must call the landed fields, not port its own. Beta: the branch fingerprint "checks transforms alone and allows a missing declared fingerprint" (`X-SELFPLAY-DESIGN_R1_BETA_REVIEW.md:69`). |
| CD-17 `record_event` (`modules/learning_telemetry.py:502`; caller `selfplay_orchestrator.py:1409-1429`) | Branch's CD-17 hunk (`1338194:selfplay_orchestrator.py:1067-1080`) is superseded; do not port it. |
| Lane 1 NN in selfplay: `input_profile`, `fold_work_root`, `n_jobs_cap` (`selfplay_orchestrator.py:230-241`), NN-VERIFY, `_train_fold_subprocess` (`inner_episode_trainer.py:675-1006`) | The branch's `fit_predict_neural_net` seam was written against a different trainer shape; Beta says reuse current trainer interfaces (`X-SELFPLAY-DESIGN_R2:55`). |
| Item 6 loop, replay only (`agents/watcher_loop.py:281-282`), K3 practice-only (`scripts/stage_release.py:34-36`), N1 applied record | LL-12 runs nowhere near a counted route today; integration must not open one. |
| Discovery boundary `[0, 4402)`, decided, not enforced in code (`docs/TODO_CONSOLIDATED.md:94`) | Branch LL-12 has `labels_end_index` and `judge_test_separation` but no reservation check; a refusal must exist before any real-history LL-12 play. |
| Practice-stream library, opt-in (`scripts/practice/practice_streams.py`, `docs/TODO_CONSOLIDATED.md:88`) | Possible fixture source; truth must stay outside the learner's workspace. |
| `selfplay_window` (`scripts/diagnostics/e2e_walk_forward.py:812`), called only by its self-test (`RECONCILIATION_SELFPLAY_20261203.md:51`) | LL-12's walk-forward mode is one candidate caller; not wired on the branch. |

## 3. What Beta says must be reworked, and the review class

Beta's reviews are not binding (CLAUDE.md opening paragraph). Quoted from `X-SELFPLAY-DESIGN_R2_BETA_REVIEW.md`.

| Piece | Rework (Beta) | Review class (Beta) |
|---|---|---|
| LL-12 hit validator (`:55`) | "Rework first. The branch imports `resolve_step5_mirror` and `fit_predict_neural_net`, which are absent at the base. Reuse its two-arm shape and origin checks with current trainer interfaces, causal inputs and sealed outputs. Its per-origin scratch promotion is development. The arms use one origin's survivor input, which is useful for comparing transforms but cannot compare different sieve windows." | "**After commit** for a development-only report tool. **Before commit** for the counted verifier and any counted launch path." |
| LL-14 proposer (`:56`) | "Rework first. Retain the seeded local move and field guards as optional discovery components. The existing one-field move cannot stand in for the broader search, and the weight option only updates top-level `score`. Trace effective consumers before admitting each move." | "**After commit** for a report-only research tool. **Before commit** for changes that enter a counted launch or verifier." |
| Scoring (R1 `:52`) | "Use one prespecified distinct `k` and paired targets"; paired difference at that `k`, excess over chance as a separate screen; declare missing-pool handling; report coverage; retain failures. | design, applies to LL-12 |
| Leaks (R1 `:54-57`) | C5 boundaries: reservation bound before discovery opens real history; each play restricted to its declared earlier prefix; truth to the grader only after sealing. | design, applies to LL-12 |
| Lineage handoff (R2 `:54`) | Bind effective settings, origin, model and sealed evidence before lineage is used for a promotion that counts. | before commit once counted (LL-12 decision path touches it) |

Branch-side note (not Beta): the LL-14 docstring itself says `weight` "is a no-op for training" under today's target
chain (`1338194:selfplay_proposer.py:28-31`), consistent with Beta.

## 4. Open owner and lead questions

| Q | Words (verbatim) | Recorded at | Status |
|---|---|---|---|
| Lane 3 Q5 (lead) | "Should the WF driver call `run_walk_forward_origin` after each origin's Step 3? Or should the lead run it per origin from the CLI?" | `1338194:docs/drafts/loop_v1/READY_LOOP_SELFPLAY_20261123.md:135` | Open; Beta R2 `:38`: "Q5 and Q6 remain open as integration choices." |
| Lane 3 Q6 (lead) | "In walk-forward mode, should the candidate come from a selfplay run at origin i−1 on origin i−1's survivors, or be given by the operator? Today it is given, as JSON." | same file `:136` | Open (same Beta line) |
| Lane 3 Q1 (owner) | "Should `promote_lineage=keep` become the default? Today promotion drops the transforms, so a promoted policy changes nothing." | same file `:337` | Answered in principle by R4 (`OWNER_RULING_defaults_20261123.txt:8`); the flip needs the owner's yes at switch-on (`:10`). Beta R2 `:38` agrees. |
| Lane 3 Q2 (owner/lead) | "Which rule should promote? `excess_and_above_background` (the default here), McNemar (rarely testable, because pool sizes differ), or rank. And should hits and rank both have to agree?" | same file `:338` | Split by Beta R2 `:38`: the discovery score is a design choice (open); the promotion rule is item 7's (beat the incumbent and k/1000; `OWNER_RULING_no_manual_approval_20261130.txt:3`). Accepted by the lead, `RECONCILIATION_SELFPLAY_20261203.md:198`. |
| Lane 3 Q3, Q4 (lead) | Q3: "Which block should selfplay validate on in the walk-forward? ..."; Q4: "Should the shadow validator move to the walk-forward driver's origins ...?" | same file `:339-340` | Answered in the branch note (`:42-59`); Beta R2 `:38` agrees. Now also bounded by `[0, 4402)` (R8). |
| Learning-loop Q5 | "Should Step 1 gain the optional "unlearned hits on the selection block" objective (LL-17b) next to survivor count? Or should the learner only choose among finished runs, with Optuna's objective left alone?" | `origin/ch14-learn:docs/drafts/ch14_v1/PLAN_CH14_LEARNING_LOOP.md:255` | Partly answered: hits-only development objective counts as answered (`RECONCILIATION_SELFPLAY_20261203.md:197`); rank as a selection objective not ruled. |
| Learning-loop Q6 | "With 904 counted midday draws, two settings must differ by about 2× in hits before a test can reliably tell them apart. For comparing settings only, should evening draws also be counted (1,807 draws)? This changes the 08:08 ruling for that use." | same plan `:256` | Beta R2 `:39`: use the item 7 session ruling for the gate; "Retain Q6 only for comparisons outside that ruling." Open for LL-12 discovery comparisons (the branch default `validation_sessions` is both, `1338194:chapter_13_hit_validation.py:111`). |
| Learning-loop Q4 | "Where should the learner's selection block come from? ..." | same plan `:250-253` | Bounded by R8: discovery reads `[0, 4402)`; the exact discovery and confirmation blocks inside it "remain to be declared" (Beta R2 `:39`). |
| Direct selfplay intake | "Not yet: selfplay directly, LLM proposals." | `OWNER_RULING_item7_q7_allowlist_20261201.txt:2` | Open, owner: needed before any LL-14 output reaches the gate (Beta R2 `:46`). |
| Item 6 plan Q12 | "Q12 is new in v4 and still open." | `PLAN_ITEM6_v4_20261130.md:799` | Later answered yes per `OWNER_RULING_no_manual_approval_20261130.txt:2` ("Q12 = yes"); the plan line was not updated. Not lane 3. |

## 5. Draft outline of integration steps (no code, no patch)

Review class follows Beta R2 Q4 unless marked. Every step is default-off and reads no real draws unless stated.

1. Owner answers or defers lane 3 Q5, Q6 and learning-loop Q6 for discovery; record verbatim (lead, no review).
2. Plan document "item 6 lane 3 v1" opening with this prior record; to Beta as a plan round (plan review, before build).
3. LL-12a: port the pure pieces (`resolve_spec`, `_overlaps`, ledger, `apply_rule`, `apply_rank_rule`, `session_report`, `judge_test_separation`) into a new module on main, with no trainer import (after commit, development tool).
4. LL-12b: xy resolution through main's `survivors_to_xy_step5` / `input_profile`, no new `resolve_step5_mirror` unless a trace shows Step 5's loader differs (after commit, development tool).
5. LL-12c: NN arm through main's `_train_fold_subprocess` / NN-VERIFY, no revived `fit_predict_neural_net` seam unless a separate trainer change is reviewed (after commit for the tool; trainer change before commit if it touches shared code).
6. LL-12d: scoring per Beta R1 Q4: one declared distinct `k`, paired targets, excess over `k/1000` screen, declared missing-pool rule, coverage, failures retained; rank and sessions as explanation (after commit, development tool).
7. LL-12e: discovery refusal: refuse any dataset, survivors, history or artifact whose horizon leaves `[0, 4402)` or the play's declared prefix; truth to the grader only after sealing (after commit while development-only; before commit once any counted path relies on it).
8. LL-12f: re-verify `WF_INTERFACE` against main's driver (`e2e_walk_forward.py` sha256 `3640f8...`) and wire per the Q5 answer (after commit, development tool).
9. LL-12g: per-origin scratch decision against main's LL-13 fields, into the module's own out dir only; no `validation_mode` added to `chapter_13_acceptance.py` yet (after commit while scratch-only).
10. LL-14a: port field guards, seeded move, duplicate rejection as an optional module; read refusals from the LL-1 manifest; drop `weight` from offered moves until a consumer trace admits it (after commit, report-only tool).
11. LL-14b: trace each move's effective consumer (filter, mask) through `policy_transform.apply_policy` to the trained target, recorded in the READY note (lead, no code).
12. LL-14c: optional `proposer` setting in `SelfplayConfig` and CLI, default `inherit` bit-identical, gate on that (after commit while report-only).
13. LL-14d: proposer as a local move inside a broader sampler (the random sampler wired per R7), not the primary search (design note first; after commit while report-only).
14. Fixture proof: disposable generated inputs (practice library or synthetic), no-op pair, controlled pool-hit difference, visibility failures (Beta R1 Q5 `:63`) (after commit).
15. Attack agent that did not write steps 3-13, then lead fresh-copy proof with parallel lanes, each in its own clone (CLAUDE.md agent rules).
16. Owner lands (development tools). Item 6 row updated; item 6 closes only when lane 3 lands (`PLAN_ITEM6_v4:790-791`).
17. Later, separate: `validation_mode hit_rate_shadow` in Chapter 13 acceptance, lineage handoff binding, any counted verifier or launch use, any selfplay→gate intake (before commit; owner decision for intake, R16).

## 6. Not searched

- The host (Proxmox, rigs), ser8 archives, the private repository, project files outside the repository (including
  `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md` and handoffs not in the tree).
- `logs/e2e_session/` beyond the files named above (e.g. `TASK_LOOP_SELFPLAY.txt`, `TASK_LOOP_ADDENDUM_*.txt`).
- Branch files other than `chapter_13_hit_validation.py`, `selfplay_proposer.py`, and the named hunks of
  `selfplay_orchestrator.py`, `chapter_13_acceptance.py`, `inner_episode_trainer.py`; the branch tests
  (`tests/test_selfplay_loop.py`) were not read or run, so the 10/10 and 34/34 figures are from records only.
- `docs/exchange/to_beta/` request bodies and `X-RANDOM-SCREEN` beyond its positions table; the X-ITEM6-PLAN R1
  Finding 2 body beyond `:96-98`.
- The other branch pieces on `step2-repair` and `pwc-offset`.
