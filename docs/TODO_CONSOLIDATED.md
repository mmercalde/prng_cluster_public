# TFM consolidated to-do list

State of the public clone `/tmp/repos/prng_cluster_public` at commit `a15b524` (2026-08-28). Compiled 2026-11-11, read-only. The clone has one commit, so git history was not available as a surface.

**Brought current 2026-12-01 at `62b3ad7`** (owner, 2026-12-01 09:06 PST: "bring the file up to date and current. That may be more than one line", `logs/e2e_session/OWNER_RULING_todo_bring_current_20261201.txt`). Re-checked: section 0 (every row, against the commits and the code at `62b3ad7`); sections 2, 3 and 4 (every OPEN and UNKNOWN row, against the 148 commits `a15b524..62b3ad7`, the handoffs, LEADS, BACKLOG, `docs/exchange/`, `docs/drafts/`, later reports and the cited code); section 1 (recounted). Changed rows carry a dated bracket note; no row was deleted. Sections 5, 6 and 7 were not re-checked, and the paragraph below still describes `a15b524`. Report: `docs/drafts/item7_v1/TODO_BRING_CURRENT_REPORT_20261201.md`.

**Section 0 updated 2026-12-01 evening at `32335aa`** (owner 19:06 PST, yes to commit and push): the item 7 row and two new rows (Step 0-6 test pass; to-do landing check). Nothing else was re-checked.

TFM is functional mimicry of PRNG output. Nothing here concerns seed recovery or state reconstruction.

**Where the project stands at this commit.** RANGE-MINER passed Gate 12 (attempt 9, 2026-08-17). Window-Anchor Brief I is implemented and repaired but not accepted: the first production-shaped run on 2026-08-22 failed at Phase-5 assembly, the repair is committed, and the acceptance run ("Run 4") has not happened. A third run that day coincided with a host freeze that is still unexplained. The Run-4 routing patch was approved and committed on 2026-08-28. The rig fleet was powered off at the last session. The Phase-7 soak has not run. PWC and ZMQ are non-certifying, and Brief I closed the legacy fused reverse engine's dispatch routes.

**Three statements in the fact file (v27.1) and catalog (2026-08-20) are stale against later documents in the same repo**, and this report follows the later documents: Brief I exists; `G-PROD-SHAPE` has been run (and failed, partly for reasons of its own scoping); both `_bp` falsifier fields have been observed in production.

**Reading the tables.**
- Counts are of list entries. A row that stands for several entries says so ("4 entries") and is counted that many times. Sub-tasks that a source treats as one phase (for example Chapter 14 tasks 4.1–4.8) count once.
- **Waits on.** FLEET: needs the GPU rigs running. OWNER: needs the owner's decision, hands, host access or data that is not in the clone. REVIEW: the source says a ruling, brief or authorization is needed before work may begin, or the change touches a certified surface. NONE: work can begin from the repo alone; landing it still goes through the project's normal review. Where two apply, the first named is the one counted.
- Abbreviations: FF = `docs/TFM_PROJECT_FACTS_SKILL.md`; BL = `docs/BACKLOG.md`; CAT = `docs/PROJECT_FILE_CATALOG.md`; SM = `docs/TFM_SYSTEM_MAP_AND_LEARNING_ARCHITECTURE_v1_2.md`; TM = the `TODO_MASTER_S*` series (first→last file the entry appears in); CL0822A / CL0822B / CL0828 = the session changelogs of 2026-08-22 (Window-Anchor Brief I; Brief I production-shape repair) and 2026-08-28; STEP23 report = `docs/S172_WINDOW_ANCHOR_BRIEF_I_CLOSURE_STEP23_REPORT.md`. Paths without a directory are in `docs/` or the repo root. Line numbers are at `a15b524`.

## 0. Build order (owner)

Added 2026-11-29 at `e29271d` (owner yes, 17:29 PST). This section is the tracked copy of the order. The owner's
words are in `logs/e2e_session/`, which is git-ignored; each row names its ruling file. Full reconciliation with Team
Beta: `docs/exchange/sync/` (request, answer, reply, 2026-11-29).

Two owner records set the order. **Item numbers** are the to-do list of 2026-11-26 16:07 PST
(`OWNER_RULING_next_work_20261126.txt:23`; 1b `:30`; item 5 scope `:24-27`). **Pos** is the place in the build order of
2026-11-28 16:14 PST, which governs what is left: "1 Step 5 guard; 2 Step 0 repair; 3 item 4 (Step 2 settings reach
Steps 3 and 5); 4 NEW: Step 6 writes the pool and Chapter 13 grades it; 5 item 6 loop wiring; 6 item 7 widened to the
standing walk-forward gate on back draws; item 5 (trees in parallel) after" (`OWNER_RULING_architecture_reference_20261128.txt:2`).
16:28: "Build the smallest version of each link that makes the loop run, then let runs drive changes" (`:3`).

No item below has had a live counted run on the fleet. At `62b3ad7` the loop runs replay workspaces only and K3 refuses a real stream (item 6 row).

| Item / pos | What | Status | Ruling / record |
|---|---|---|---|
| 1 / — | LL-7 signed attribution; LL-8 attribution-cycle script (observe-only) | LANDED `43caf0b`, `a85adb1` | `OWNER_RULING_next_work_20261126.txt:32-33` |
| 1b / — | Step 6 refuses an NN without its scaler | LANDED `8128dcb` | same file `:30` |
| 2 / — | Unit W: why-report runner, WATCHER trigger (off), flag names its model | LANDED `689bc2b`, `14815a7`, `2b03fe8`. Queue half waits for real why-reports | `OWNER_RULING_ll78_plan_20261126.txt:5` |
| 3 / — | Selfplay trains the NN (lane 1). Lane 3 (LL-12, LL-13, LL-14, CD-17) moved to item 6; the NN is judged by item 7 | LANDED `5c0e8d2`. Next selfplay piece: Phase 3A research (§3(b), selfplay rows). Lane 3 is not built at `62b3ad7` (item 6 row) | `OWNER_RULING_item3_scope_20261127.txt` |
| — / 1 | Step 5 old persistent-worker/vmap path refuses | LANDED `fcd2aeb` | `OWNER_DIRECTION_step5_old_vmap_path_20261127.txt` |
| — / 2 | Step 0 (TRSE) repair, first piece of item 6 | LANDED `435a46b` | `OWNER_RULING_step0_build_20261128.txt` |
| 4 / 3 | Step 2 settings reach Steps 3 and 5 (`--step2-apply`, default off) | v1 LANDED `4135951`; 4b LANDED `e29271d`. **4c** (train/holdout history files hashed per job, checked by worker, aggregate and Step 5; Step 5 tied to the current Step 3 aggregate): LANDED `883f39d` (committed 2026-12-01, fix 4; lead landing under the owner's advance authority, `OWNER_RULING_land_auth_4c_fix4_and_batching_20261130.txt`). Fix 4 attack s12x: 0 BREAK; Beta X-ITEM4C R4: no objection to landing; fresh-copy proof i4c4 (A = `2eb65de` + fix 4, B = `2eb65de`): walk-forward 108/108 in both, `test_item4c_history_binding.py` 82/82 gates and 54/54 mutants, A has no failure beyond B. Reports: `docs/drafts/item4_v1/READY_ITEM4C_FIX{2,3,4}_20261130.md`, `ATTACK_ITEM4C_FIX{2,3,4}_20261130.md`. **Piece C** (the four NN settings, with the Ch6 B3 = R-22 refit fix): not started; runs alongside item 6, does not block the loop (lead, 2026-11-29). **Item 4 closes** when the off-versus-on walk-forward passes as item 7's first acceptance case | `OWNER_RULING_item4_scope_20261128.txt`; `OWNER_RULING_item4c_and_offon_20261129.txt` |
| — / 3 | Item 4c: a failed compare-models child under `--step2-apply on` | Strict, landed with 4c at `883f39d` (any failed child fails Step 5). Follow-up, not built at `62b3ad7` (no later commit touches `meta_prediction_optimizer_anti_overfit.py`), option 2: a refusal on mismatched inputs fails the run; a crash (no GPU, missing file) drops that model, the run finishes, the sidecar records it | `OWNER_RULING_item4c_compare_failure_20261130.txt` |
| — / 3 | Item 4c follow-ups: symlink guard on the history inputs (Beta X-ITEM4C R4 Q2); two weak gates (R4 Q3); a stale default history cache (attack N-3); the other attack notes N-1..N-5 (s12t, s12x) | RECORDED, not blocking; Beta R4 calls Q2 and Q3 suggestions | `docs/exchange/from_beta/X-ITEM4C_R4_BETA_REVIEW.md`; `docs/drafts/item4_v1/ATTACK_ITEM4C_FIX2_20261130.md`; `ATTACK_ITEM4C_FIX4_20261130.md` |
| — / 4 | Grading link: Step 6 seals the pool, Chapter 13 grades it; W2 inside | LANDED `d1dfa3f` (2026-11-30, lead landing under the owner's go-ahead). Fix 6 (agent s17c, on `12751d0`): 62/62 gates, 85/85 mutants; fix-6 attack (s17d) 0 BREAK over 17,906 crash states; Beta X-GRADING-LINK R2: no LIVE code objection; its Q4 condition, the lead A/B fresh-copy proof, was run 2026-11-30 (`~/tfm_worktrees/_proof/grl_*`). Step 5 `--record-training-input` defaults on (owner ruling 2026-11-29 21:00; `off` writes nothing), so Step 6 W2 binds scored rows to the training file by sha256. Before live counted use (Beta R2 Q4): the outcome-known log writer (K1, landed in the next row) and grade-before-release (K3). 2026-12-01: K3 landed with item 6 at `62b3ad7` for practice streams only; K1 is called only through the K3 intake (`pool_contract.py:634`, from `scripts/stage_release.py:299` and `scripts/make_loop_workspace.py:499`). No real-stream intake exists (needs 6-P2), so every live real-stream sealed grade is still `ERROR_SEAL_UNPROVEN` (not counted). Label-history hashing is item 4c | `OWNER_RULING_grading_link_20261128.txt`; `OWNER_RULING_record_training_input_on_20261129.txt`; `OWNER_RULING_grading_land_auth_20261130.txt` |
| — / 4b | Outcome-known log: K1 (writer `append_outcome_known`), K2 (Chapter 13 orchestrator `--outcome-known-log`, `--sealed-ledger`, `--pool-grades`), K5 (known-time order check in the grader) | LANDED `2eb65de` (2026-11-30, lead landing under the owner's advance authority). Build s22a: 11/11 gates, 15/15 mutants; grading link 62/62 gates, 85/85 mutants with K5 in place; attack s22b 0 BREAK; lead fresh-copy proof k125 on `d1dfa3f`: A has no failure beyond B's, walk-forward 108/108 both sides (rerun WF3; the first run was 107/108 on W7 because the lead wrote the main tree during it); Beta X-OUTCOME-K125 R1: no LIVE code objection to the inactive set, Q1-Q3 THEORETICAL (pre-activation rows below). Inactive when landed. 2026-12-01: **K3** (candidate pointer, stage and release, the intake boundary `outcome_known_intake`) LANDED with item 6 at `62b3ad7`, practice streams only: `scripts/stage_release.py` refuses a real stream (`:34-36`, `:92-121`, `:227`; `docs/drafts/grading_v1/READY_K3_20261130.md`). The writer is called only through that intake (practice and replay), so every live real-stream sealed grade stays `ERROR_SEAL_UNPROVEN`. K3 open points: fsync after EIO is UNVERIFIED on this filesystem; an adopted cutoff can cost one counted draw (READY_K3 §7 items 1-2). NOT BUILT: K4 backfill floor, K6 practice stream, the real fetcher (6-P2), any real publication | `OWNER_RULING_outcome_log_before_item6_20261130.txt` (order 4c → K1+K2+K5 → item 6 (+K3) → item 7); `OWNER_RULING_land_auth_4c_outcomeK_20261130.txt`; `docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md`; `READY_OUTCOME_K125_20261130.md`; `ATTACK_OUTCOME_K125_20261130.md` |
| — / not placed | Root `test_prediction_generator.py` red: 19 pass / 12 fail. It calls `SurvivorScorer` methods that no longer exist (`build_prediction_pool`, `calculate_survivor_overlap_ratio`) | PRE-EXISTING. Same 12 failures on pristine `12751d0` (grading proof phase B); not caused by the grading link. Fix or retire the test: owner's call | `docs/drafts/grading_v1/READY_GRADING_FIX6_20261129.md` §5 |
| — / not placed | Chapter 13 `.previous_diagnostics.json` is written in place, no lock or rename (`chapter_13_diagnostics.py` `save_diagnostics`). Concurrent Chapter 13 runs can leave it unreadable; later cycles then fail until it is repaired | NEW 2026-11-30 (fix-6 attack P1). Still OPEN at `62b3ad7`: `save_diagnostics` writes in place (`chapter_13_diagnostics.py:1108-1115`); item 6 keeps one writer per loop workspace (plan v4 §7 P4, `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:767`), and P4 is to close before the recurring counted route. Counted grades not lost; cost is lost Chapter 13 diagnostics and triggers while broken, so a regime-change signal could be missed. Fix: atomic write (temp file + rename) under a lock | s17d `ATTACK_GRADING_FIX6_20261130.md` P1 |
| — / not placed | Audit-only triggers still reach the approval call: a counted miss can raise a `hit_rate_collapse` approval request through the orchestrator | RECORDED, measured by Beta R2 Q4 (stubbed approval). Governing rule is audit-only (`docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md`; `docs/CHAPTER_13_AUDIT.md:188-192`). Close before the counted route uses the orchestrator. 2026-12-01, item 6 lane G at `62b3ad7`: Chapter 13 has `--approval-requests audit_only` (default `actionable`, `chapter_13_orchestrator.py:1269-1300`) and the loop passes it on every call (`agents/watcher_loop.py:899-901`). The daemon and non-loop callers still wait for the general fix (plan v4 §7 P2) | `docs/exchange/from_beta/X-GRADING-LINK_R2_BETA_REVIEW.md` Q4 |
| — / not placed | Step 6 re-reads the scored file and sidecar after the W2 check: a file swapped mid-run is not caught | RECORDED (fix-5 attack T2/T4, attack-3 N8), measured by Beta R2 Q3 (injected swap). Before counted W2 use: Steps 5, 6 and the seal use the same frozen artifacts, or identity is checked on the bytes actually loaded. 2026-12-01: item 6 adds digest read-back only (plan v4 §7 P3, `PLAN_ITEM6_v4_20261130.md:766`); the general fix is still OPEN, a precondition of the counted route | `docs/exchange/from_beta/X-GRADING-LINK_R2_BETA_REVIEW.md` Q3 |
| — / not placed | K2 paths are independent: a partial or crossed set (dataset pointer, ledger, grades, known log) can put a practice grade in the real `predictions/pool_grades.jsonl` (attack s22b N1, C2) or count a seal against another stream's known log (N2, C3) | RECORDED, measured. Beta R1 Q3: the guard lands with item 6, before its first practice or counted cycle: bind every path to the declared stream at the entry point and refuse partial and crossed sets before any real-stream file or approval state changes. 2026-12-01: LANDED for the loop at `62b3ad7`: `bind_stream` binds pointer, ledger dir and grade output to the declared stream and refuses `STREAM_CROSSED` (`agents/watcher_loop.py:457-485`). A direct Chapter 13 run with the K2 flags outside the loop is not bound (no stream check in `chapter_13_orchestrator.py`) | `docs/drafts/grading_v1/ATTACK_OUTCOME_K125_20261130.md` N1, N2; `docs/exchange/from_beta/X-OUTCOME-K125_R1_BETA_REVIEW.md` Q3 |
| — / not placed | K1 writer, before any intake relies on it: (a) a retry after a failed file fsync, or after a swallowed directory-fsync error, returns success with no sync (Beta R1 Finding 2, fault injection); (b) first write wins, so two writers on clocks that disagree can make a late seal count (attack N3); (c) recovery after a torn first line must keep the first cutoff or leave the target unproven (Finding 4) | RECORDED. Due before activation: sync on the retry path and propagate sync errors; one clock, or append when a later call carries an earlier time; test recovery with an intervening seal. CLOSED 2026-12-01 for the intake path by K3 at `62b3ad7`: (a) strict file and directory fsyncs that raise (`pool_contract.py:562-586`); (b) the intake lock serialises intakes on one clock, while K1's direct callers (K4, not built) keep first-write-wins; (c) open intents are adopted and the first cutoff kept (`pool_contract.py:634-673`). Gates KD1-KD3, KD6 (`READY_K3_20261130.md` §2, §5) | `X-OUTCOME-K125_R1_BETA_REVIEW.md` Q1, Findings 2, 4; `ATTACK_OUTCOME_K125_20261130.md` N3 |
| — / not placed | K5 scan: a correctly named, digest-matching publication version with a malformed key (array-valued date) raises `TypeError`; the orchestrator reports a cycle error, not a per-target unproven grade | RECORDED (Beta R1 Finding 3, synthetic case). Due before the sealed known-log route is used: validate key shape in `Publications.info` and route through the existing error return, with a test. CLOSED 2026-12-01 by K3 at `62b3ad7`: a date or session that is not a string is a `ValueError` on the per-target route (`pool_contract.py:841-844`); gate KD5 | `X-OUTCOME-K125_R1_BETA_REVIEW.md` Q2, Finding 3 |
| — / not placed | Small K1 writer notes: future `known_utc` accepted (N4; K5 caps it at the first publication); `source`/`run_id` free text (N5); `valid_target` accepts non-ASCII digits (N7, pre-existing, fails closed) | RECORDED, low. Beta R1 Q5: backlog; before wiring intake, derive `known_utc` at the controlled pre-request boundary and set `source`/`run_id` from controlled identifiers. PARTLY CLOSED 2026-12-01 by K3 at `62b3ad7`: the intake takes `known_utc` itself before the read, makes `run_id`, and checks `source` against `INTAKE_SOURCE_RE` (`pool_contract.py:589-593`, `:634-673`). Direct `append_outcome_known` callers are unchanged; N7 unchanged | `ATTACK_OUTCOME_K125_20261130.md` N4, N5, N7; `X-OUTCOME-K125_R1_BETA_REVIEW.md` Q5 |
| — / not placed | `.gitignore` lines for `predictions/outcome_known.jsonl` and its `.lock` | OWNER by hand. Still absent at `62b3ad7` (`.gitignore` has no `outcome_known` line). K3 adds `release_record.jsonl`, `*.intake.lock` and `stage_release.lock`, also not ignored (`READY_K3_20261130.md` §7 item 4) | `READY_OUTCOME_K125_20261130.md` §5 |
| 6 / 5 | Loop wiring: Steps 1-6 as one loop under WATCHER; Step 0 switches (a), (b) (§3(b), "Step 0 (TRSE) two switches" row); lane 3; N1 WATCHER-applied record inside; K3 alongside | **PARTLY LANDED** `62b3ad7` (2026-12-01; lead landing incl. the owner-by-hand files at the owner's word, `OWNER_RULING_item6_no_beta_r2_20261201.txt`). Landed: the loop (`agents/watcher_loop.py`, `--loop*` in `agents/watcher_agent.py`), Step 0 switches (a) and (b) (`agents/watcher_regime_step0.py`, `utils/rule_a_cap.py`), N1 (`agents/watcher_applied_record.py`), K3 (`scripts/stage_release.py`), the Chapter 13 audit-only flags (lane G), the loop workspace builder (`scripts/make_loop_workspace.py`), `diagnostics_level` (manifest and registry). **Lane 3 (LL-12, LL-13, LL-14, CD-17) is NOT BUILT**: "item 6 is not closed until lane 3 lands", and it gets its own plan, "item 6 lane 3", which is owed (`docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:788-791`). Its earlier code is only on the unlanded branch `origin/selfplay-nn` (`1338194`, "not reviewed, not landed"). **Status of the loop at `62b3ad7`:** it runs replay workspaces only: `load_workspace` refuses any marker mode other than `replay` ("v1 runs replay only", `agents/watcher_loop.py:281-282`), and every cycle carries `DEVELOPMENT_DATA` (plan v4 `:772-773`). K3 refuses a real stream ("v1 is for practice streams only", `scripts/stage_release.py:34-36`; guards `:92-121`, `:227`). The preconditions of a counted loop run are listed in plan v4 §7 P1-P7 (`:757-770`). No first real loop run yet; it is the owner's (`nohup`). Beta X-ITEM6 R1: Q1, Q2, Q5, Q6 NO OBJECTION; Q7 LIVE on Findings 2 (replay publisher order and K1) and 3 (K3 release record after a new stage), both fixed (s27a, s27b); no Beta round 2 by owner ruling. Combined fresh-copy proof i6p (A = `883f39d` + v5, B = `883f39d`): walk-forward 108/108 both; two lane C regressions found and fixed in v6 (s28a, certified tests unchanged); replay suites rerun on v6 (i6r). Plan v4 `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md` (owner answers in its §9); Beta X-ITEM6-PLAN R1-R3. Plan rounds stopped after R3: build from v4 with R3's four LIVE points as required gates. No manual approvals: loop requests are record-only (two default-off Chapter 13 settings); the approve command is a test hook only. Step 5 diagnostics: the loop passes `diagnostics_level` `full` to every Step 5 run it starts; the Step 5 manifest key (owner by hand) and the registry entry land with item 6; the CLI default stays `legacy`. This closes the 2026-11-23 "full diagnostics by default" ruling, which never took effect because the manifest entry was never built (owner 2026-11-30 evening, item 1) | `OWNER_RULING_item3_scope_20261127.txt`; `OWNER_RULING_item6_questions_20261130.txt`; `OWNER_RULING_item6_build_after_r3_20261130.txt`; `OWNER_RULING_watcher_applied_record_20261130.txt`; `OWNER_RULING_no_manual_approval_20261130.txt`; `OWNER_RULING_evening_diagnostics_frontier_20261130.txt`; `OWNER_RULING_item6_no_beta_r2_20261201.txt` |
| — / 5 | Item 6 follow-ups (recorded, not blocking; Beta X-ITEM6 R1 Q3, Q4 SUGGESTION): N1 record stores path settings as hashes and writes its row after `Popen` (item 7 safeguard (c) needs a durable rollback reference and launch-intent reconciliation); attack v4 N-1 (bind an approved request to its pinned fixture), N-2 (check the effective Step 5 diagnostics level, not the token), N-3 (Step 1 manifest read at start and at use: check at execution-set resolution); s28a open point: the n_parallel partition worker still reads `max_window_size` unconditionally (`window_optimizer_integration_final.py` partition path; real bounds, no output change); K3 open point 1 (a pre-fix releasing-only strand is not repaired; none exists) | RECORDED | `docs/exchange/from_beta/X-ITEM6_R1_BETA_REVIEW.md`; `docs/drafts/item6_v1/READY_ITEM6_s28a_lanec_regress_20261201.md`; `docs/drafts/item6_v1/READY_ITEM6_s27b_k3release_20261201.md` |
| 7 / 6 | Walk-forward, widened to the standing walk-forward gate on back draws. First acceptance case: Step 2 off versus on | NOT BUILT. Driver exists (`50cd683`). Owner 2026-11-30: no manual approvals; the gate approves, with three safeguards: a held-back slice of history no challenger sees (or a multiple-tries pass bar); beat the incumbent AND k/1000 on unseen draws; every applied change recorded, rollback of the last change, one stop switch. **Plan (2026-12-01):** plan v1 (`docs/drafts/item7_v1/PLAN_ITEM7_v1_20261130.md`) was answered by the owner; plan v2 went to Beta (X-ITEM7-PLAN R1: 9 OBJECTION LIVE, 1 NEEDS EVIDENCE). **Plan v3** (`docs/drafts/item7_v1/PLAN_ITEM7_v3_20261201.md`) answers it and went back as R2 (2026-12-01 10:37 PST: Q4 NO OBJECTION; Q7 SUGGESTION; Q9, Q10 NEEDS EVIDENCE; Q1 reuse, Q2 dependence, Q3 horizon, Q5 retrain, Q6 apply path, Q8 live route OBJECTION LIVE; `docs/exchange/from_beta/X-ITEM7-PLAN_R2_BETA_REVIEW.md`; its claims are not yet verified by the lead; one round is left). Owner v3 decisions: d1 one PASS closes the slice ("A"); d2 one retrain cadence is tested and only that cadence is entitled ("I'm going with your A. These last two are chagable later if we decide to go another way"). Owner 2026-12-01 18:30 on R2 points 1-3: "these are all adjustable parameters- remember we should get the code funtioning THEN find out what is broken". NOT RULED: build Lane 1 with those three as settings, or plan v4 and the last Beta round first; whether WATCHER may change the gate's own settings by itself (lead proposed: WATCHER proposes, the owner's yes applies, never mid-try, automatic later); the release rule (what is visible between tries); plan v3 OQ-2, OQ-4, OQ-5. The plan went to Beta through the relay before the build ("Yes. Your new plan need to go before beta also"). Three lanes in parallel: gate v1 on CPU; fleet/GPU route under the delegated fleet policy; live route (real-draw fetcher, live mode for the loop, counted switch). **Finish line** (owner "Yes", 08:09): item 7 is done when the gate has run its first real test, Step 2 off versus on, on slice A with apply on; before that the item 6 loop gets its first real run (predict, seal, grade on live draws). Code defaults stay off; each switch-on is the owner's go. GPU: "The decision is GPU -we are only building via CPU to verify functionality"; "Regarding the GPU policy - that is in the repo". **Removed:** the 30-counted-grades BOOTSTRAP bar ("The 30 live pools was a beta requirement that I removed"); Chapter 13 requests go to the gate as real tests from the start (Q2 "A"; a per-request rate limit was proposed, not ruled). **Owner answers 2026-12-01** (all config values, adjustable): Q1 split the held-back range by date, test on about 2006-2013 now, about 2013-2021 sealed as a spare, 10 tries per slice ("It needs room to learn"); Q3 primary k ("Initially 100"), 20 and 300 as views; Q4 alpha 0.05 one-sided shared over a slice's tries ("A"); Q5 rollback by command in v1, automatic later ("with the intention of making this automatic once we learn more"); Q6 one durable stop file, automated later ("A is my choice with the intention that it will be automated later"); Q7 allowlist `step2_apply`, `step2_config` to start ("Let start with A"); Q8 a retrain is tested fresh versus stale ("A . Final answer"); Q9 regime route built in a parallel lane ("C"); Q10 the retrain policy is tested once ("A"); Q11 the owner starts the gate service once, it then runs CPU tests by itself ("A"); Q12 a pass is applied through a gate active-settings file, undo by one command ("A your recommendation"). Lead-level choices told to the owner, open to overrule: both sessions pooled with session views; n_min 1000 graded draws. To-do lines owed at the item 7 landing: automatic rollback, automatic stop | `OWNER_RULING_architecture_reference_20261128.txt:2`; `OWNER_RULING_item4c_and_offon_20261129.txt:2`; `OWNER_RULING_no_manual_approval_20261130.txt` (its line 4, the 30-grade bar, is superseded); `OWNER_RULING_item7_q1_gate_slice_20261201.txt` … `_q12_apply_and_gpu_20261201.txt`; `OWNER_RULING_item7_finish_line_20261201.txt`; `OWNER_RULING_item7_plan_v2_beta_20261201.txt`; `OWNER_RULING_item7_plan_v3_20261201.txt`; `OWNER_RULING_item7_v3_d1_pass_closes_slice_20261201.txt`; `OWNER_RULING_item7_v3_d2_retrain_cadence_20261201.txt`; `OWNER_RECORD_evening_20261201.txt`; delegated fleet policy `docs/PROPOSAL_DELEGATED_FLEET_EXECUTION_v1_1.md` (adopted in principle `:4-5`; its three guard-rail tools are built and tested but no launch path calls them, and one of its six section 11 requirements is met: agent report `docs/drafts/item7_v1/REPORT_GPU_POLICY_FOR_GATE_20261201.md`) |
|  / not placed | Step 0-6 test pass under WATCHER on real data: one frozen pass, not a measurement of the loop (owner 2026-12-01 10:02 "How close are we to running a test run-step 0-6"; 10:42 "Do it." for a temporary runbook) | NOT RUN. A full 0-6 pass cannot complete at `32335aa`; Steps 0, 1 and 2 can run. Blockers: (1) Step 3 from a run tree reads the main tree's `scoring_chunks/` and its aggregator looks in the run tree (ALREADY RECORDED, `docs/drafts/e2e_v1/MAP_E2E_THIN_PATH_20261122.md:93`, `:158`); a code fix, coordinator code, Beta before commit. (2) The Step 2-3 scripts use the bare-metal addresses while WATCHER and Step 1 use the Proxmox ones (ALREADY RECORDED, O-6, `docs/CHAPTER_9_AUDIT.md:162`); under Proxmox Steps 2-3 fall back to VM101. (3) Step 6 with the default `survivor_source` raises on miner-path Step 1 output (ALREADY RECORDED, `docs/CHAPTER_7_AUDIT.md:44-47`); a run needs `survivor_source: scored` in its params; the runbook does not carry this yet (update owed). `--no-llm` changes no decision (all manifests are `file_exists`, `docs/CHAPTER_12_AUDIT.md:26-30`). Step 4's output is read by nothing downstream. NOT RULED: fix (1) and (2) first and then run 0-6, or run Steps 0-2 now; the Step 1 configuration (lead recommends run I's); `--step2-apply` off. Rigs not checked after the 2026-12-01 Zeus reboot. When run, it answers the open row "first full 0->6 run with TRSE" | `OWNER_RULING_step06_test_runbook_20261201.txt`; `docs/drafts/item7_v1/REPORT_STEP0_6_TEST_RUN_READINESS_20261201.md`; `RUNBOOK_STEP0_6_TEST_RUN_20261201.md`; `VERIFY_STEP0_6_UNVERIFIED_POINTS_20261201.md` |
|  / not placed | To-do landing check (owner 2026-12-01 10:02: "Landing check for the todo list") | BUILT, NOT LANDED: `scripts/todo_landing_check.py` and its test, in agent worktree s34b only (agent's own report: 22 gates, 14/14 mutants; on this file it reports one finding, the item 3 row). Landing needs the owner's yes. The weekly re-check agent and a standing yes for to-do-only commits were not ruled | `OWNER_RULING_todo_landing_check_and_dupes_20261201.txt` |
| 5 / after | Step 5 trees in parallel, as many as fit (card or all cores); measure first | NOT STARTED | `OWNER_RULING_next_work_20261126.txt:24-27` |
| 8 / not placed | Practice streams | NOT STARTED. Q1 yes; Q2-Q5 not asked; place in the order is the owner's. 2026-12-01: K3 v1 runs practice streams only (`scripts/stage_release.py:34-36`), but the practice stream itself (K6) is not built | `OWNER_RULINGS_pending_list_20261124.txt:8` |

Not numbered (recorded elsewhere; assignment is the owner's): R-22 (plan written, unsent), D-23/G11, G7-G9/LL-16,
Phase 3A, TRSE F6, outcome-known log (K1+K2+K5 landed `2eb65de`; K3 landed `62b3ad7`, practice streams only; K4, K6 not built; four owner questions in the plan §8 open), scraper 6-P2 (separate track). Chapter 14
diagnostic-guided learning research comes after item 7 and needs R-22, D-23/G11, G7-G9/LL-16, items 6 and 7 (§3(b), "Chapter 14 diagnostic-guided learning" row). Frontier-model review of training records (owner 2026-11-30 evening, items 2-4): on the Chapter 14 research line, after item 7; Beta's note `docs/research/chapter14/TFM_RESEARCH_NOTE_FRONTIER_INTELLIGENCE_20261130.md` (no implementation authority); the read-only inventory of retained training records ran 2026-11-30 (`docs/research/chapter14/TRAINING_RECORDS_INVENTORY_20261130.md`) and further inventory work runs alongside the Console track. Recording Optuna trial runs (`meta_prediction_optimizer_anti_overfit.py:2033-2034`) waits for that review (`OWNER_RULING_evening_diagnostics_frontier_20261130.txt`).

Observation Console (owner 2026-11-30): a required separate research track, hosted on SER8, reading copied finished files; it must not delay the build order (`OWNER_RULING_observation_console_20261130.txt`). Process (owner 2026-11-30): after an item lands, its temp folders and test copies are deleted and its `*_logs` folders and reports are kept; result files are copied into the logs first (`OWNER_RULING_scratch_cleanup_20261130.txt`).

## 1. Summary

**300 distinct entries.**

| Status | Entries |
|---|---:|
| DONE | 65 |
| SUPERSEDED | 71 |
| OPEN | 144 |
| UNKNOWN | 20 |

**OPEN by group and by what it waits on**

| Group | FLEET | OWNER | REVIEW | NONE | Total |
|---|---:|---:|---:|---:|---:|
| (a) Needed to finish RANGE-MINER / S172 Phase 7 | 8 | 1 | 15 | 1 | 25 |
| (b) Self-learning: selfplay, Chapter 13, LLM autonomy | 4 | 1 | 16 | 6 | 27 |
| (c) Documentation and chapters | 1 | 4 | 1 | 9 | 15 |
| (d) Downstream pipeline, Steps 2 to 6 | 2 | 0 | 6 | 8 | 16 |
| (e) Infrastructure and hygiene | 0 | 5 | 13 | 0 | 18 |
| (f) Other | 3 | 13 | 23 | 4 | 43 |
| **Total** | **18** | **24** | **74** | **28** | **144** |

Two things the counts hide. First, most of group (a) is a chain: fleet power-on and its checks → Run 4 → Brief I acceptance → Brief II; the soak is a separate run on the same fleet. Second, most REVIEW entries are not waiting on a submitted request. They are items the sources record as "not scoped" or "no fix authorized", so the next step for each is a brief or ruling request.

**Recount 2026-12-01 at `62b3ad7`.** The tables above are the 2026-11-11 counts, kept as compiled. The table below counts the same 300 entries again after the 2026-12-01 re-check. How: an OPEN entry whose row now carries a CLOSED, DONE, REPAIRED, DECIDED, RAN, BUILT (gate built) or LANDED note moved to DONE; one with a DROPPED note (owner ruling) moved to SUPERSEDED; an UNKNOWN entry marked SETTLED moved to OPEN in the group named in its note; PARTLY rows stay OPEN. A row whose Waits-on changed is counted under the new value: Run Step 2 REVIEW → FLEET; Phase 3B REVIEW → OWNER (build order item 5). Rows added to section 3 after 2026-11-11 (Chapter 14 research, Step 0 repair, Step 0 switches) are not counted, as before.

| Status | 2026-11-11 | 2026-12-01 | Change |
|---|---:|---:|---|
| DONE | 65 | 78 | +13: Run 4, G-PROD-SHAPE scoping, WATCHER failure authority, `use_range_miner` default, `chapter1_p0` (a); selfplay NN enablement (2 entries), multi-model NN (b); chapter audit, `run_step3_full_scoring.sh` doc, Chapter 1 gate arms (c); `java_lcg_cpu` audit (d); TRSE `logger` (f) |
| SUPERSEDED | 71 | 73 | +2: pre-Run-4 power check, physical circuit check (a), dropped by owner ruling 3 |
| OPEN | 144 | 131 | −15 closed, +2 from UNKNOWN (S179 KPI implementation → (b) REVIEW; Step 5 multi-trial dispatch → (d) OWNER) |
| UNKNOWN | 20 | 18 | −2 (above) |

| Group (2026-12-01) | FLEET | OWNER | REVIEW | NONE | Total |
|---|---:|---:|---:|---:|---:|
| (a) | 6 | 0 | 12 | 0 | 18 |
| (b) | 4 | 1 | 14 | 6 | 25 |
| (c) | 0 | 4 | 1 | 7 | 12 |
| (d) | 3 | 2 | 4 | 7 | 16 |
| (e) | 0 | 5 | 13 | 0 | 18 |
| (f) | 3 | 13 | 23 | 3 | 42 |
| **Total** | **16** | **25** | **67** | **23** | **131** |

The group (a) chain has moved: Run 4 ran (2026-11-15), the owner let Brief II go ahead without Brief I acceptance (2026-11-23), and Brief II partly landed (2026-11-24). Brief I acceptance (a G-PROD-SHAPE run on a fleet run) and the soak remain.

## 2. Can start today

Every OPEN entry tagged NONE: 27 rows, 28 entries at 2026-11-11; 22 rows, 23 entries at 2026-12-01 (closed entries are marked here, not removed). The letter is the group. "Start" means begin the work; several of these end in a submission for review, and P0-C's final step needs real data.

- [a] [CLOSED 2026-11-29, `4135951`; §3(a)] `chapter1_p0` 8/12→10/12 improved with cause not established; flagged for its own investigation — CL0822A AC7 section
- [b] Bundle Factory Track 2: three retrieval functions return `[]` — TM S101→S148; TODO_PHASE7 v3 :267, :327; Ch13 progress v3_9 :141
- [b] Feed `results/` trial history to the Strategy Advisor — TM S101→S127
- [b] [PARTLY 2026-11-25..26, LL-5..LL-8; §3(b)] Attribution activation P0-C: ranked-prediction artifact (no writer exists), canonical model loader in Ch13, NN scaler, A-NORM parity gate, signed contributions, one observe-only real-data cycle — found: SM §13 P0-C, §4.2
- [b] Chapter 14 Phase 4: dashboard charts (4.1–4.8) — TM S101→S145 (as "web dashboard refactor"); Ch14 checklist
- [b] Chapter 14 Phase 5: TensorBoard (optional) — TM S132; Ch14 checklist
- [b] `_record_training_incident()` is defined and never called — TM S101→S127
- [c] [CLOSED 2026-11-12; §3(c)] Audit the eleven never-audited chapters (4–14, ~11,000 lines) — BL §1; CAT §7 gap 6; FF §8
- [c] [PARTLY, v27.2 `dd43c8b`; §3(c)] Skill revision owed: v27.1 lacks EXEC-PIN-1, the proposed SR-3 (privileged seams), the stale-root-watcher fact, and still says Brief I does not exist and G-PROD-SHAPE never ran; third copy (ser8) unverified — BL §17, §23 skill note; CL0822A; CL0828 §4
- [c] `TODO_TFM_FEATURE_CONTRACT_AND_ATTRIBUTION_ACTIVATION_v1_0.md`, `PROPOSAL_SELFPLAY_LEARNING_LOOP_REV2_1_ADDENDUM.md`, `PROPOSAL_TFM_ATTRIBUTION_DRIVEN_DISCOVERY_LOOP_v1_0.md` — named as the document set, none present — found: SM §15
- [c] [CLOSED 2026-11-11, Chapter 4; §3(c)] No committed document describes what `run_step3_full_scoring.sh` does (`STEP_SCRIPTS[3]` vs `full_scoring.json` divergence) — CAT §7 gap 2
- [c] Step 0 (TRSE) has no chapter — CAT §7 gap 3
- [c] Three binaries in `docs/` unread (two PDFs, `TEAM_BETA_REVIEW_kfolds_S100.docx`); the k-folds review may hold a ruling — CAT §7 gap 7
- [c] [PARTLY; §3(c)] Chapter doc sync (Ch12, Ch13, Ch14, operating guide, README) by patch script — TM S120→S145; Ch13 progress v3_9 :137
- [c] `THRESHOLD_GOVERNANCE.md` still gives a 1K–10K survivor target — TM S145→S148
- [c] Chapter 2 VIR-6 residual: bodies of the 40 non-java_lcg kernels unread — Ch2 §14.3
- [d] [PARTLY 2026-11-25, LL-1; §3(d)] P0-A: canonical 91-feature extraction and 89-feature model-input manifests; remove duplicated static feature lists — found: SM §13 P0-A, §9
- [d] [PARTLY 2026-11-25, LL-2; §3(d)] P0-B: Step-3 semantic parity — exact metadata guard, identical batch and sequential merges, F-PARITY tests, fail closed — found: SM §13 P0-B, §7.3
- [d] Step-3 output validation floor is `< 46` against a 91/89 contract — BL §15
- [d] `full_scoring.json` declares 26 GPUs; frozen set is 25 (documentation drift) — BL §16
- [d] [DONE 2026-11-13, `29a6cb9`; §3(d)] `java_lcg_cpu` non-zero-skip reachability audit (read-only; no fix authorized) — BL §8.1; Ch2 §12.1; FF §8
- [d] Skip-output work: first settle whether a hit mask reaches the host; then restore `skip_mean/std/entropy` behind a validity mask under a schema-version decision for the five dead placeholders — BL §2; SM §8.3
- [d] DEP-ABI-V2-NPZ-SEMANTICS: audit every consumer of canonical `offset` before nonzero generator phase is allowed — BL DEP-ABI-V2
- [d] sklearn feature-name warnings in Step 5 — TM S120→S170
- [f] `run_with_config` writes `[]` and prints success — Ch1 §17.3
- [f] TRSE `except` handler calls `logger`, not defined at module level — Ch1 §17.3 - CLOSED 2026-11-28 (Step 0 repair: the handler now prints)
- [f] Threshold optimization heatmap (Display 2.1) and other post-run plots (2.2) (2 entries) — TODO_DISPLAY 2.1, 2.2

## 3. OPEN items

### (a) Needed to finish RANGE-MINER / S172 Phase 7

| Item | Sources (first → last) | Waits on | Blocks | Anchor |
|---|---|---|---|---|
| [RAN 2026-11-15: attempt 3 over [2^31, 2^32) credited clean (docs/CLAUDE_CODE_REPORT_RIG_GPU_FAULT_DECODE_20261115.md:154); attempt 1 was refused credit on a non-empty ledger -wal, fixed `3579088`. Whether attempt 3 reached Phase-5 publication is not stated in the record (UNVERIFIED). Acceptance: Brief I row below. Recounted as DONE] **Run 4** — Brief I acceptance run: pinned geometry (k=12, anchor 25, midday, 0.71/0.47, skip 6–99), Step 1 only, one trial, must reach Phase-5 assembly and publication | TB_RULING_BRIEF_I_PATCH_REVIEW (closing para) → CL0828 §7 | FLEET (owner launches) | Brief I acceptance; B5/B6/B8 and B7 classification; Brief II; VM101 memory change (BL §20) | TB_RULING_RUN4_ROUTING_AND_PINNED_GEOMETRY.md dispositions table; CL0828 §0, §7 ("Run 4 — Michael-authorized separately") |
| [DROPPED 2026-11-11, owner ruling 3: power caps, circuit check and power telemetry are not needed before Run 4; netconsole stays (docs/PROPOSAL_S172_COMPLETION_PLAN_v1_1.md:21). Recounted as SUPERSEDED] Pre-Run-4 infrastructure check: actual GPU power caps and off-host power telemetry (R2 post-commit step 3) | TB_RULING_RUN4_ROUTING_PATCH_REVIEW_R2_APPROVED → CL0828 §7 | FLEET | Run 4 | R2 ruling "After commit" step 3; CL0828 §5 step 3 PARTIAL, §7 "Unverifiable fleet-down" |
| [2026-11-15 measured: the persistence files exist but boot-time arming failed on every host inspected ('vmbr0 doesn't exist'); arming was by hand (docs/CLAUDE_CODE_REPORT_RIG_GPU_FAULT.md:79-85). Still OPEN] Re-arm netconsole on power-on and confirm three NCPROOF lines before any run; correct RUNBOOK_NETCONSOLE_REARM §2 (`[RECONSTRUCTED]`) on first live execution; reboot persistence is unconfigured | LEADS L-3 follow-up 1; CL0828 §7 | FLEET | Run 4 (R2 step 3 names persistent netconsole) | LEADS.md:269-271; CL0828 §7 rows 2–3 |
| [DROPPED 2026-11-11, owner ruling 3 (docs/PROPOSAL_S172_COMPLETION_PLAN_v1_1.md:21). Separately, rig-6600 idle resets were traced to a failed PSU breakout board (docs/RIG6600_RESET_CAUSE_20261122.md, `d58e120`); its bearing on H2 is UNVERIFIED. Recounted as SUPERSEDED] Physical circuit check: circuit map for the three rigs and per-rig supply logging across a phase boundary (forensic hypothesis H2, shared-circuit sag at the 24-GPU phase-4 resume, still co-leading) | CL0828 §7 | OWNER | closing H2; confidence in any full-fleet run | CL0828 §7 "Physical circuit check — OWED" |
| [2026-11-15 correction: the freeze time per the ledger is 18:32, not 18:42-18:52; kernel-event status UNOBSERVED (docs/LEADS.md L-3 correction). Still OPEN] L-3: cause of the 2026-08-22 mid-run freeze (bounded to 18:42–18:52, no hypothesis) | LEADS L-3; RIG_CRASH_FORENSIC_20260822.md | FLEET | nothing ruled; lead may not be closed | LEADS.md:179-182, :272-274 |
| [2026-11-23 owner "Yes": Brief II goes ahead without Brief I acceptance; the Brief I G-PROD-SHAPE re-run waits for the rigs, "as paperwork not as a gate" (logs/e2e_session/OWNER_RULING_brief2_goes_ahead_20261123.txt). No acceptance record is committed. Still OPEN; no longer blocks Brief II] Brief I final acceptance: report the Run-4 outcome against the repair commit; until then F-4 / C-2 / D-3 (`offset` fusion) read "repair implemented, acceptance pending" | CL0822A "Post-commit closure still owed"; Ch1 §17.3 rows D-3, C-2; Ch2 §12 F-4, §14.3 | REVIEW (after Run 4) | Brief II; unqualified REPAIRED wording in Ch1/Ch2; D.1 differential | TB_RULING_BRIEF_I_PRODUCTION_SHAPE_FAILURE.md header ("Brief I NOT ACCEPTED"); Ch2 §14.3 F-4 row |
| [PARTLY 2026-11-12, `b10e1ef`: B7 now judges spooled shards only; 'none' is the correct value for inline shards (docs/CLAUDE_CODE_REPORT_PROD_SHAPE_RUN_SCOPING.md §1.5). B5/B6/B8 not yet judged on a publishing run. Still OPEN] B7 `remote_delete_status`: a writer exists and has never fired (0/5632, 0/29,082); B5/B6/B8 to be reclassified after a publishing run | STEP23 report §4.2; CL0822B table | FLEET (then REVIEW) | G-PROD-SHAPE PASS | S172_WINDOW_ANCHOR_BRIEF_I_CLOSURE_STEP23_REPORT.md:121-135; TB_RULING_BRIEF_I_PRODUCTION_SHAPE_FAILURE dispositions B5/B6/B8, B7 |
| [BUILT 2026-11-12, `b10e1ef`: `--run-id` and `--ledger` scope the verdict to one run, read-only ledger; tests/test_gate_prod_shape_scoping.py; Beta X-0001 R1-R2 (docs/exchange/LEDGER.md:11-12). No PASS on a counted run is recorded (Brief I row). Recounted as DONE] `G-PROD-SHAPE` is not run-scoped: sections B and C aggregate the shared ledger and staging dir (seven aborted runs, 512 C2 orphan files), so it cannot PASS for any run on this host. Recorded, not repaired | STEP23 report §4.1 | REVIEW | Phase-7 certification by its own verifier | S172_WINDOW_ANCHOR_BRIEF_I_CLOSURE_STEP23_REPORT.md:119-131; classification report :330 (raw 15 pass / 6 fail) |
| `OBSERVABILITY_GAP_1`: `commit_trial` captures the Phase-5 exception to an in-memory dict; no log line, ledger keeps three-state status only | CL0822B table | REVIEW | next major certification sequence (Beta: repair before it; not a prerequisite to Run 4) | TB_RULING_BRIEF_I_PRODUCTION_SHAPE_FAILURE.md dispositions row OBSERVABILITY_GAP_1 |
| `HARNESS-LEDGER-ORDER-1`: the launch harness cannot bootstrap a fresh ledger (sampler needs the ledger the coordinator creates) | CL0822B table; classification report §10.3 | REVIEW | any fresh deployment or ledger reset | S172_BRIEF_I_PRODUCTION_SHAPE_CLASSIFICATION_REPORT.md:319-323 |
| [PARTLY LANDED 2026-11-24, `bd5eb56` + `abdf9f7`: `derived_anchor_domain` and `anchor_holdout_guard`, default off; unblocked by the owner 2026-11-23. Not built: registry/manifest offset bounds, AC4, NPZ generation metadata, D.1 (docs/drafts/anchor_v1/READY_ANCHOR_BRIEF2.md). The `grep BRIEF_II` anchor is stale. Still OPEN] Window-anchor **Brief II** (Optuna, registry, `distributed_config.json`, NPZ generation metadata, `WindowConfig.offset`, AC4; inherits mutant M8 100→149). Not written; blocked until Brief I is accepted. Then post-change acceptance, merge, D.1 differential experiment | CL0822A "Not done, deliberately"; TB_RULING_WINDOW_ANCHOR_SEQUENCING | REVIEW | window-anchor merge; D.1 | TB_RULING_BRIEF_I_PRODUCTION_SHAPE_FAILURE.md:6 ("Brief II remains BLOCKED"); `ls docs \| grep BRIEF_II` returns nothing |
| [NOT RUN as of 2026-12-01. The manifest-default decision listed under Blocks was made without it (owner 2026-11-20, `6d75f71`; see the `use_range_miner` row)] **Phase-7 soak**: 50-trial WATCHER run, `--start-step 1 --end-step 1`, `n_parallel=1`, 25 frozen identities; first at-scale run of the S166 in-memory clear (RAM series is the result) | FF §8, §2.54 | FLEET (owner launches) | S172 Phase 7 closure; manifest-default decision below | FF §2.54 (:2794-2840), §8 (:3111-3130). The 2026-08-04 soak failed (FF §2.54) |
| [REPAIRED 2026-11-11, `b6cb789` (an explicit step failure beats file existence) and `cf9edaa` (the learning loop stops on a failed step); docs/CLAUDE_CODE_REPORT_WATCHER_SAFETY_REPAIRS.md. No Beta review of it found in docs/exchange. Recounted as DONE] WATCHER failure-authority defect: after `Step 1 failed with code 1` WATCHER reported PASSED on file existence and triggered Step 2 | FF §2.34, §2.51 #9, §8 | REVIEW | Phase-7 autonomy ("Required before Phase-7 autonomy") | FF :1919-1925, :2588 |
| RANGE-MINER has no worker-launch mechanism; the fleet is hand-started with `scripts/launch_fleet_manual.sh` | FF §2.54, §8 | REVIEW | unattended operation | FF :2839-2840, :3114 |
| [DECIDED 2026-11-20, owner: "Yes, range miner is the new default"; landed by hand `6d75f71` (`use_range_miner` true, `use_persistent_workers` false; PWC by flag). Recounted as DONE] Decision owed after Phase-7 acceptance: manifest `default_params.use_range_miner` is `false` (PWC `use_persistent_workers: true` is still the manifest default); the manifest says not to enable until Phase 7 acceptance completes | found: agent_manifests/window_optimizer.json | REVIEW (after soak) | RANGE-MINER being the default WATCHER path | agent_manifests/window_optimizer.json:215, :261, :269 |
| [2026-11-13, `0066b6e`: scripts/env_freeze_gate.py compares pip freeze; no baseline and not wired into a launch path. The CT diff has not been run. Still OPEN] rrig6600c runs Python 3.10.12 against 3.10.4 on the other two; a `pip freeze` diff across the three CTs settles it | FF §2.51 #1 | FLEET | "identical frozen clones" invariant | FF :2553-2558; STEP23 report :110-111 |
| F1/F2 heartbeat renewal path not certified by Beta | FF §2.51 #7 | REVIEW | — | FF :2578-2580 |
| Gate-12 attempt-5 initiating reader-exit cause unresolved | FF §2.51 #6 | REVIEW | — | FF :2576 |
| [2026-11-14: still red (d6_production_adapter 0/9, d0 0/12, d6_threshold_path 1/17, d4 4/8; docs/CLAUDE_CODE_REPORT_RUN4_LAUNCH_PREP.md:193-200). No repair. Still OPEN] Red S172 suites: `test_s172_phase5_d6_production_adapter` 0/9 (stale fixture since F1); RC-1 — eight suites share the F1 claiming-model fixture mechanism; d0 / d1_workflow / d2 fixtures unmigrated. No RC-1 repair authorized | FF §2.51 #5; CL0822A finding 4 and AC7 section | REVIEW | a clean regression battery (AC7: 32 green / 15 red) | FF :2570-2574; CL0822A "Findings for Beta" 4, "AC7" |
| [2026-11-14..20: more observations (76/78 baseline, RXP-3/6, RXP-3/7; docs/CLAUDE_CODE_REPORT_RUN4_LAUNCH_PREP.md:189). Not patched. Still OPEN] attempt-6 RXP-1/4 flake (one 77/78 in five runs) recorded, not patched | FF §2.51 #4 | REVIEW | — | FF :2566-2568 |
| [CLOSED 2026-11-29, `4135951`: the cause was tree and fleet dependence (dataset pointer and ssh preflight); the test now builds its own dataset, 12/12 offline (docs/drafts/ch1p0_fixture/READY_CH1P0_FIXTURE_20261129.md:90-116)] `chapter1_p0` 8/12→10/12 improved with cause not established; flagged for its own investigation | CL0822A AC7 section | NONE | — | CL0822A ("an unexplained green is as suspicious as an unexplained red") |
| [2026-11-19: Run O ended `inbound_saturation_timeout` with the inbound queue full in phase 3; an agent note attributes it to staging lock contention, not bytes (docs/TFM_SESSION_HANDOFF_20261119.md:76-78). No RSS series yet. Still OPEN] L-2 / coordinator ingress bounded by count, not bytes: add a coordinator RSS sampler on the next run; measure staging throughput vs payload; Beta ruling on a volume-aware bound; VM101 memory raise only after Brief I closes | LEADS L-2 = BL §20 | FLEET (sampler rides the next run); REVIEW for the ruling; OWNER for memory | knowing the safe survivor-volume region | miner/range_miner_coordinator.py:9602 per LEADS.md:96-100; LEADS.md:160-167; BACKLOG.md:520-534 |
| L-1 float32/float64 survivor-filter seam: sweep certified generations for affected boundaries; rule which side is intended; decide whether it shares a ruling with the §2.36 quantization item. Repair not authorized | LEADS L-1 = BL §21 | REVIEW | reproducibility of survivor populations at round thresholds | LEADS.md:77-88; BACKLOG.md:540-563 |
| WATCHER-MANIFEST-ROUTING-1 and the R2 recorded-but-unrepaired list: six-of-seven optimizer completeness check; `_ws_source` mislabels operator pins; `step_runner` is a separate uncertified dispatch surface | TB R2 ruling §8; CL0828 §7 | REVIEW | none blocked the commit | TB_RULING_RUN4_ROUTING_PATCH_REVIEW_R2_APPROVED.md §8 |
| Non-terminating multi-stripe loopback (`total_seeds = 2 × miner_stripe_size`): fixture limitation or production defect is not established; awaiting Beta ruling | BL §6 | REVIEW | — | BACKLOG.md:124-140; the only `TB_RULING*` hit for `loopback` is the S150 IPC request, which predates it |

### (b) Self-learning: selfplay, Chapter 13, LLM autonomy

| Item | Sources (first → last) | Waits on | Blocks | Anchor |
|---|---|---|---|---|
| [PARTLY 2026-12-01, item 6 `62b3ad7`: WATCHER `--loop` runs Chapter 13 as a child every cycle, its requests record-only (agents/watcher_loop.py:899-901); replay workspaces only (§0 item 6 row). Selfplay dispatch from the pipeline or the loop is not built. Still OPEN] Post-Step-6 autonomy trigger (4 list entries): call `dispatch_selfplay()` / `dispatch_learning_loop()` from `run_pipeline`, dispatch Chapter 13 from the WATCHER daemon, and test WATCHER→Ch13→selfplay. The dispatch functions, CLI and request scanning exist; `run_pipeline` has no such trigger. FF §0.6 defines Chapter 13 as "not a WATCHER step", so whether this wiring is still wanted needs a ruling | TM S120→S163KARG | REVIEW | — | agents/watcher_agent.py:2717-3114 (no selfplay/Ch13 call), :3189, :3834-3842; FF :167 |
| Part B task B3: `chapter_13_parameter_vocabulary.py` (auto-extract tunables from manifests). File absent; no manifest or policy read found in `chapter_13_llm_advisor.py`, although Phase-7 v3 says "already in advisor" | TODO_SELFPLAY B3; TODO_PHASE7 v3 :242 | REVIEW | Part B parameter application | `ls chapter_13_parameter_vocabulary.py` fails; grep of chapter_13_llm_advisor.py for `agent_manifests\|watcher_policies\|bounds` finds only prompt text (:23, :100) |
| Part B task B12 and its three preconditions: one threshold chokepoint; audit recommended / approved-applied / effective; make `watcher_policies.json` `parameter_application: true` truthful (advisory-only today) | TODO_SELFPLAY :105-131, B12 | REVIEW | LLM-proposed parameter changes taking effect | TODO_SELFPLAY_AND_LLM_AUTONOMY.md:112-131; watcher_policies.json:63; diagnostics_analysis_schema.py:73-74 |
| Bundle Factory Track 2: three retrieval functions return `[]` | TM S101→S148; TODO_PHASE7 v3 :267, :327; Ch13 progress v3_9 :141 | NONE | advisor context (outcomes, trends, incidents) | agents/contexts/bundle_factory.py:453-496 (three `return []`) |
| Feed `results/` trial history to the Strategy Advisor | TM S101→S127 | NONE | — | no reference in agents/contexts/bundle_factory.py or parameter_advisor.py (grep `trial_history\|results/`) |
| [2026-11-27: assigned to item 6 lane 3 (`selfplay_proposer.py`, `OWNER_RULING_item3_scope_20261127.txt`); NOT BUILT at `62b3ad7` (docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:788-791). Code exists only on the unlanded branch `origin/selfplay-nn` (`1338194`, "not reviewed, not landed"). Still OPEN] Phase 9B.3 proposal heuristics: `propose_transform_update` returns the transforms unchanged | TM S101→S163KARG; TODO_PHASE7 v3 :266, :326; FF §2.5 | REVIEW | selfplay proposing anything | policy_conditioned_episode.py:373-382; FF :378 |
| [2026-11-27: assigned to item 6 lane 3 (transforms field, `promote_lineage`); NOT BUILT at `62b3ad7` (PLAN_ITEM6_v4_20261130.md:788-791). `SelfplayCandidate` still has no `transforms` (chapter_13_acceptance.py:224). Still OPEN] Selfplay promotion seam: ACCEPT does not change Step-1 parameters; `SelfplayCandidate` lacks `transforms` | TM S120→S127; FF §2.5 | REVIEW | selfplay affecting the pipeline | chapter_13_acceptance.py:221-232; PIPELINE_BEHAVIOUR_MODEL.md:677-680 |
| No opportunity trigger: every Chapter-13 trigger is degradation-based | FF §2.5; SM §6 | REVIEW | — | PIPELINE_BEHAVIOUR_MODEL.md:640-649; SM §6 |
| [LANDED 2026-11-28 `5c0e8d2`, item 3: docs/drafts/selfplay_nn_v2/READY_H7_CODE_SELFPLAY_NN_20261128.md; the NN is judged by item 7 (`OWNER_RULING_item3_scope_20261127.txt`). Recounted as DONE] Selfplay NN enablement (2 entries): remove the neural_net guard in `inner_episode_trainer.py` and port y-normalization. The guard carries a stated reason ("500,000x worse MSE"), and SM §12.4 makes NN reinstatement conditional on gates NN-Q and NN-A | TM S145→S170 | REVIEW | NN in selfplay episodes | inner_episode_trainer.py:71, :497-501; SM §12 item 4 |
| [LANDED 2026-11-28 `5c0e8d2`, item 3: docs/drafts/selfplay_nn_v2/READY_H7_CODE_SELFPLAY_NN_20261128.md; the NN is judged by item 7 (`OWNER_RULING_item3_scope_20261127.txt`). Recounted as DONE] Selfplay multi-model `train_best()` with NN (needs subprocess isolation) | TM S145 | REVIEW | — | TODO_MASTER_S145.md:82-86 |
| [NN now trains in selfplay (item 3). Next: Phase 3A vmap batching, fold ids from the split first: docs/drafts/nn_card_packing_v1/NOTE_NN_CARD_PACKING_20261127.md] vmap batching for selfplay (deferred until NN is stable) | TM S150 | REVIEW | — | TODO_MASTER_S150.md:64 |
| [PARTLY 2026-11-25..26: ranked-prediction writer in the vote harness, default off (`f7227e3`); single inference bundle with the NN scaler for Step 6 and Chapter 13 (`2384024`, LL-6); signed attribution (`43caf0b`, LL-7); attribution-cycle script, observe-only (`a85adb1`, LL-8). No record of a real-data observe-only cycle. Still OPEN] Attribution activation P0-C: ranked-prediction artifact (no writer exists), canonical model loader in Ch13, NN scaler, A-NORM parity gate, signed contributions, one observe-only real-data cycle | found: SM §13 P0-C, §4.2 | NONE (design and loader work authorized; the real run needs data) | any valid attribution result; P1 | SM §4.2, §13, §14; chapter_13_orchestrator.py:582, :877; no `ranked_predictions.json` writer (grep) |
| P1: connect attribution to discovery (multi-draw evidence, advisory prior for selfplay) | found: SM §13 P1, §11 | REVIEW (authorized only after P0) | — | SM §13, §14 |
| [RESEARCH, after item 7; owner 2026-11-29] Chapter 14 diagnostic-guided learning: Chapter 14 observations propose experiments (supported NN settings first, residual MLP later) run in selfplay isolation, judged by the walk-forward gate. Needs first: R-22 (winning NN settings reach the final fit), D-23/G11, G7-G9/LL-16, items 6 and 7 | Team Beta research proposal v2.0, 2026-11-29 (replaces v1.0) | REVIEW (no work authorised yet) | - | docs/research/chapter14/TFM_CHAPTER14_RESEARCH_PROPOSAL_v2_0.md (v1.0 in archive/); owner correction (practice streams are a learning source: "learn HOW to learn"): docs/research/chapter14/NOTE_OWNER_SELFPLAY_CORRECTION_20261129.md; Alpha read: NOTE_ALPHA_READ_v2_0_20261129.md; independent reviews: docs/research/independent_reviews/ (Gemini initial and revised) |
| Chapter 14 Phase 8 remainder: 8.4 marked in progress; tests 8.5–8.7 not run | TM S101→S147; Ch14 checklist | FLEET (Zeus + real data) | Phase 9 | CHAPTER_14_TRAINING_DIAGNOSTICS.md:3071-3074; chapter_13_orchestrator.py:652 |
| Chapter 14 Phase 9: first diagnostic investigation (9.1–9.6) | TM S101→S145; Ch13 progress v3_9 :131 | FLEET (Zeus + real data) | — | CHAPTER_14_TRAINING_DIAGNOSTICS.md:3076-3081 |
| Chapter 14 Phase 4: dashboard charts (4.1–4.8) | TM S101→S145 (as "web dashboard refactor"); Ch14 checklist | NONE | 9.3 | CHAPTER_14_TRAINING_DIAGNOSTICS.md:3034-3041; no `def chart_` in web_dashboard.py |
| Chapter 14 Phase 5: TensorBoard (optional) | TM S132; Ch14 checklist | NONE | — | CHAPTER_14_TRAINING_DIAGNOSTICS.md:3043-3048; no `SummaryWriter` in any .py |
| Chapter 14 task 3.6: catboost-with-diagnostics test | found: Ch14 checklist | FLEET (Zeus + real data) | — | CHAPTER_14_TRAINING_DIAGNOSTICS.md:3031 |
| `_record_training_incident()` is defined and never called | TM S101→S127 | NONE | retry audit trail for the advisor | agents/watcher_agent.py:1402 (only hit for the name in agents/) |
| Activate `draw_ingestion_daemon.py` on live draws | TM S120→S145 | OWNER | 24/7 feedback loop; waits on the scraper item | file present; TODO_MASTER_S145.md:46 |
| [2026-11-26: REV5 design reviewed by Beta, X-6P2-SCRAPER R1 (`95fa8fa`), LIVE objections on Q3-Q10; REV6 is a draft outside the repo. Not built; separate track (§0). "No design document" is stale: docs/exchange/to_beta/X-6P2-SCRAPER_R1_ALPHA_REVIEW_REQUEST_rev5_design.md. Still OPEN] Scraper into a scheduler / 6-P2: `daily3_scraper.py --recent` overwrites the dataset; unit stays disabled until 6-P2 is certified; REV4 is a draft; no design document | TM S120→S145; CAT §7 gap 5; FF §8 | REVIEW | live draw ingestion | FF §2.9 (:531-547); CAT §7 gap 5; docs/TEAM_ALPHA_6P2_TRANSITION_RULING_REQUEST.md exists |
| 24-hour synthetic soak of the Chapter-13 loop (Soak C ran ~77 minutes) | TM S120→S145 | FLEET (Zeus) | going live | CHAPTER_13_IMPLEMENTATION_PROGRESS_v3_9.md:49-57 |
| WATCHER PRNG autonomy policy (switch `prng_type` between runs) | TM S114→S127 | REVIEW | — | only agent_grammars/sieve_analysis.gbnf:4 mentions `prng_type` |
| [LANDED 2026-11-28 `435a46b`: docs/drafts/step0_repair_v1/; refresh evidence logs/e2e_session/step0_landing_refresh_*/] Step 0 (TRSE) repair, behaviour unchanged, first piece of item 6 (decided 2026-11-28; lands after item 3 and the Step 5 guard): F1 remove `window_size`, `stride`, `trse_context` from `agent_manifests/trse.json` (Step 0 manifest only; script unchanged; retirement of the two controls documented); F2 freshness by input identity (dataset, cut-off), separate from the Step 1 write-back; F3 `confirmed_windows` survives a refresh (F1 does not land without it); context identity; the undefined `logger` in the write-back handler. Folds in the TRSE rows of sections 2 and 3(f). Before F1 closes: WATCHER builds a valid Step 0 command, Step 0 writes the existing schema, Step 1 reads it. No Step 0 hit-rate test: the learning loop judges | found: owner 2026-11-28; Beta design review R1 and F1 supplement 2026-11-28 | NONE (design running; owner lands the manifest) | item 6 regime re-run | docs/drafts/step0_record_v1/RECORD_STEP0_TRSE_20261128.md; logs/e2e_session/OWNER_DIRECTION_step0_before_item6_20261128.txt; logs/e2e_session/BETA_POSITION_step0_F1_supplement_20261128.txt |
| [LANDED 2026-12-01 `62b3ad7`, item 6 lane C: (a) regime Step 0 switch, default off (agents/watcher_regime_step0.py); (b) Rule A cap switch, default on (utils/rule_a_cap.py), both Rule A paths. Using (b) off still changes the S122 Rule A policy (owner). F6 open] Step 0 (TRSE) two switches, built inside item 6, both defaulting to today's behaviour and independent: (a) run Step 0 in front of an approved regime re-run (must really recompute; starts nothing by itself); (b) Rule A cap off, honoured in both Rule A paths. With each search record the Step 0 settings, context identity, the bounds that applied and the search identity. F6 stays open | found: owner 2026-11-23 (any window), 2026-11-28; Beta design review R1 | OWNER (using (b) changes the S122 Rule A policy) | the loop trying Step 0 settings | window_optimizer_bayesian.py:665-679; window_optimizer_integration_final.py:3002-3046; chapter_13_triggers.py:455 |

### (c) Documentation and chapters

| Item | Sources (first → last) | Waits on | Blocks | Anchor |
|---|---|---|---|---|
| [CLOSED 2026-11-12: chapters 3-14 audited and corrected against `a15b524` (`741822b`, `955d0fd`, `040697f`; docs/CHAPTER_{4..14}_AUDIT.md; pass report docs/CHAPTER_CORRECTIONS_REPORT_20261111.md, `6cc2af6`). The chapters predate code landed since] Audit the eleven never-audited chapters (4–14, ~11,000 lines) | BL §1; CAT §7 gap 6; FF §8 | NONE | trust in everything after the sieve | CAT §7 gap 6; BACKLOG.md:15-36 |
| [PARTLY: fact file v27.2 (`dd43c8b`, 2026-11-17) and a further edit in `f090c69` (2026-11-24); a notice table corrects Brief I and G-PROD-SHAPE (docs/TFM_PROJECT_FACTS_SKILL.md:41-42), the body keeps the old text; EXEC-PIN-1, SR-3 and the stale-root fact are still absent. ser8 copy not checked. Still OPEN] Skill revision owed: v27.1 lacks EXEC-PIN-1, the proposed SR-3 (privileged seams), the stale-root-watcher fact, and still says Brief I does not exist and G-PROD-SHAPE never ran; third copy (ser8) unverified | BL §17, §23 skill note; CL0822A; CL0828 §4 | NONE (draft); OWNER installs the three copies | sessions loading a stale skill | FF :8-19 (currency v27.1); grep `EXEC-PIN-1\|SR-3\|_operator_pin_params` in the skill returns nothing; BACKLOG.md:623-630 |
| `TODO_TFM_FEATURE_CONTRACT_AND_ATTRIBUTION_ACTIVATION_v1_0.md`, `PROPOSAL_SELFPLAY_LEARNING_LOOP_REV2_1_ADDENDUM.md`, `PROPOSAL_TFM_ATTRIBUTION_DRIVEN_DISCOVERY_LOOP_v1_0.md` — named as the document set, none present | found: SM §15 | NONE | P0-A/B/C coding ("must exist before either broad proposal enters coding") | SM §15; `find . -name 'TODO_TFM*'` and `ls docs \| grep -iE 'REV2_1\|DISCOVERY'` return nothing |
| [CLOSED 2026-11-11: Chapter 4 describes the script and the STEP_SCRIPTS[3]/manifest split (docs/CHAPTER_4_FULL_SCORING.md:19, :25, :70; `955d0fd`)] No committed document describes what `run_step3_full_scoring.sh` does (`STEP_SCRIPTS[3]` vs `full_scoring.json` divergence) | CAT §7 gap 2 | NONE | — | CAT §7 gap 2 |
| Step 0 (TRSE) has no chapter | CAT §7 gap 3 | NONE | — | CAT §7 gap 3 |
| Three binaries in `docs/` unread (two PDFs, `TEAM_BETA_REVIEW_kfolds_S100.docx`); the k-folds review may hold a ruling | CAT §7 gap 7 | NONE | the k_folds clamp item below | CAT §7 gap 7 |
| [PARTLY: Ch12-14 corrected against `a15b524` (`741822b`); README yardstick framing (`f186f2d`); operating guide untouched. Ch12 and Ch13 predate the item 6 loop and the grading link. Still OPEN] Chapter doc sync (Ch12, Ch13, Ch14, operating guide, README) by patch script | TM S120→S145; Ch13 progress v3_9 :137 | NONE | — | TODO_MASTER_S135.md:69; overlaps the chapter audit |
| `THRESHOLD_GOVERNANCE.md` still gives a 1K–10K survivor target | TM S145→S148 | NONE | — | docs/THRESHOLD_GOVERNANCE.md:69, :111; docs/CHAPTER_1_WINDOW_OPTIMIZER.md:594 |
| Chapter 2 VIR-6 residual: bodies of the 40 non-java_lcg kernels unread | Ch2 §14.3 | NONE | — | CHAPTER_2 §14.3 last row |
| [2026-11-17, `f186f2d`: recorded as "confirmed, unresolved", with the CPU-level status as fact (CHAPTER_2 §3.5). Still OPEN] Chapter 2 F-7: whitepaper `G(s,−i)` vs forward-against-reversed-residues, named not resolved | Ch2 §12, §14.3 | REVIEW | — | CHAPTER_2 §12 F-7 |
| No `TB_RULING_*` file for the 2026-07-30/31 session-stream rulings | Ch2 §12.1 | OWNER (ruling text is outside the repo) | — | `ls docs \| grep -iE 'TB_RULING.*(SESSION\|DATASET\|LIFECYCLE\|STREAM)'` returns only an S172 Phase-4 request |
| Gate-12 brief corpus lives in `~/dashboard_work`, not the repository | CAT §7 gap 9 | OWNER | traceability from a clone | CAT §7 gap 9 |
| ser8 pre-repository archive never inventoried | CAT §7 gap 13; FF §8 | OWNER (credential) | ~20-changelog backfill and the S-numbering decision (SR-2) | CAT §7 gap 13 |
| [2026-11-12: role documented, no code reads it (CHAPTER_10_AUTONOMOUS_AGENT_FRAMEWORK_v3.md §13.4, `040697f`). Still untracked; track or retire is the owner's. Still OPEN] `agent_manifests/definitions.json` untracked, gitignored, role undocumented | CAT §7 gap 4 | OWNER (file is on the host) | — | `git ls-files agent_manifests` lists 7 files, none is definitions.json |
| [CLOSED 2026-11-29, `4135951`: the Chapter 1 test builds its own dataset and runs 12/12 on localhost (docs/drafts/ch1p0_fixture/READY_CH1P0_FIXTURE_20261129.md:90-99). Whether fleet coverage is also wanted is the owner's] Four arms of the Chapter-1 executable gate need a reachable fleet | Ch1 §17.3 | FLEET | — | CHAPTER_1 §17.3 last row |

### (d) Downstream pipeline, Steps 2 to 6

| Item | Sources (first → last) | Waits on | Blocks | Anchor |
|---|---|---|---|---|
| [REPAIRED 2026-11-29, `4135951` (Step 2 repair C1): the converter call and the `mv` are gone; Step 2 accepts only the finalizer's symlink whose NPZ matches the sidecar sha256 (run_scorer_meta_optimizer.sh:1-13; utils/step2_input_check.py). No Step 2 run via WATCHER on current survivors is recorded. Still OPEN; now waits on FLEET] Run Step 2 on current survivors. Through WATCHER, `STEP_SCRIPTS[2]` reaches `run_scorer_meta_optimizer.sh`, which calls the prohibited legacy converter and `mv`s a regular file onto the finalizer-owned symlink | TM S163→S163KARG; FF §8 | REVIEW | Steps 2–6 on RANGE-MINER output via WATCHER | run_scorer_meta_optimizer.sh:87, :97; FF :3121-3125 |
| D3.0-B: `convert_survivors_to_binary.py` fabricates `java_lcg` for records with no identity; Beta ruled OPEN, requires completion; not scoped | BL §12; FF §2.18, §8 | REVIEW | any use of the legacy converter | convert_survivors_to_binary.py:184; BACKLOG.md:250-292 |
| [PARTLY 2026-11-25, `7cac105` (LL-2): Option A built as the switch `per_seed_sieve_features`, default off (survivor_scorer.py:79-106; full_scoring_worker.py:333); no WATCHER Step 3 route declares it. Off versus on not measured. Still OPEN] `forward_matches` / `reverse_matches` are in the NPZ and absent from the Step-3 merge list; needs a governed schema decision (Option A or B). Same item as "S103 Part 2" | TM S120→S170 (S103 Part 2); BL §1; Ch2 §12.1; SM §7.3 | REVIEW | per-seed sieve signal reaching the model | survivor_scorer.py:774-779; SM §7.3 item 3 |
| [PARTLY 2026-11-25, `7cac105` + `7f4505a` (LL-1): models/feature_manifest.py and .json, 91 names, schema versions; Step 6 `schema_check` default off (`3216bc4`). Removal of the other duplicated static lists: not done (UNVERIFIED beyond the merge list). Still OPEN] P0-A: canonical 91-feature extraction and 89-feature model-input manifests; remove duplicated static feature lists | found: SM §13 P0-A, §9 | NONE | P0-C; honest importance and drift tooling | SM §9, §13, §14 ("Authorized") |
| [PARTLY 2026-11-25, `7cac105` (LL-2): identical merges via `fallback_metadata_merge=shared` (default `legacy6`); F-PARITY gate in tests/test_ll_feature_settings.py:665. Exact metadata guard unchanged (generate_step3_scoring_jobs.py:95-100). Still OPEN] P0-B: Step-3 semantic parity — exact metadata guard, identical batch and sequential merges, F-PARITY tests, fail closed | found: SM §13 P0-B, §7.3 | NONE | training on fallback output (Beta: P0) | generate_step3_scoring_jobs.py:95-100; SM §7.3 items 1–2; no `F-PARITY` in any .py |
| Step-3 output validation floor is `< 46` against a 91/89 contract | BL §15 | NONE | — | run_step3_full_scoring.sh:475-478 |
| `full_scoring.json` declares 26 GPUs; frozen set is 25 (documentation drift) | BL §16 | NONE | — | agent_manifests/full_scoring.json:105-109 |
| [DONE 2026-11-13 as a read-only audit, `29a6cb9`: docs/CLAUDE_CODE_REPORT_CPU_GPU_GENERATOR_CONTRACT_STAGE_A.md (WP-1 Stage A), caller inventory and options; no option chosen (owner/Beta). Recounted as DONE] `java_lcg_cpu` non-zero-skip reachability audit (read-only; no fix authorized) | BL §8.1; Ch2 §12.1; FF §8 | NONE | a correct known-answer reference | survivor_scorer.py:124; full_scoring_worker.py:305 |
| Skip-output work: first settle whether a hit mask reaches the host; then restore `skip_mean/std/entropy` behind a validity mask under a schema-version decision for the five dead placeholders | BL §2; SM §8.3 | NONE (the hit-mask question); REVIEW for the schema change | three dead features | window_optimizer_integration_final.py:140-151; BACKLOG.md:60-63; SM §8.3 |
| DEP-ABI-V2-NPZ-SEMANTICS: audit every consumer of canonical `offset` before nonzero generator phase is allowed | BL DEP-ABI-V2 | NONE (read-only audit) | ABI v2 / nonzero phase | BACKLOG.md:453-491 |
| k_folds deeper clamp `max(3, n_train // 3000)` (the S124 guard is in; this is not) | TM S101→S163 | REVIEW (list requires TB review) | — | meta_prediction_optimizer_anti_overfit.py:2026; no `n_train // 3000` in the file |
| [2026-11-26: placed in the owner's build order as item 5, "Step 5 trees in parallel", NOT STARTED, after item 7 (§0; `OWNER_RULING_next_work_20261126.txt:24-27`). Now waits on OWNER (build order)] Phase 3B: parallel tree trials (parallel Optuna exists for neural_net only) | TM S101→S148 | REVIEW (list requires TB review) | Step-5 wall clock | meta_prediction_optimizer_anti_overfit.py:1746-1751 |
| [2026-11-28: the old Step 5 persistent-worker/vmap path now refuses (owner direction 2026-11-27; docs/drafts/step5_vmap_guard_v1/). The vmap work continues in selfplay, row 119.] Phase 3A vmap: k_folds scaling test and benchmark on real data (2 entries) | TM S101→S145 | FLEET (Zeus + real survivors) | — | TODO_MASTER_S145.md:130 |
| sklearn feature-name warnings in Step 5 | TM S120→S170 | NONE | — | no `filterwarnings` in meta_prediction_optimizer_anti_overfit.py |
| Low-variance warning in the legacy converter ignores window size | TM S163 | REVIEW (legacy converter is under D3.0-B) | — | convert_survivors_to_binary.py:189-193 |

### (e) Infrastructure and hygiene

| Item | Sources (first → last) | Waits on | Blocks | Anchor |
|---|---|---|---|---|
| `.s172_accumulator/generations/` has no backup policy (unowned) | BL §19; FF §2.51 #8, §8 | OWNER | only copy of certified generations is VM101 | BACKLOG.md:421-449 |
| D6.3: `.s172_checkpoint/<run_id>/` never pruned (~10.7 KB/run, non-blocking) | FF §2.9, §8 | REVIEW | — | FF :528-531 |
| `dataset_provenance/*.json` never pruned | BL §7; FF §2.9 | REVIEW | — | BACKLOG.md:144-149 |
| [2026-12-01: the lines are now agents/watcher_agent.py:2888, :2892, :2896, text unchanged; the file has been edited since Run 4 (e.g. `6d75f71`, `62b3ad7`) and is owner-by-hand. Still OPEN] Three `[WATCHER][RETRY]` lines still announce changes the step filter may drop | BL §4 | REVIEW (file is the certified Run-4 digest) | misreading a soak log | agents/watcher_agent.py:2378, :2382, :2386 (BACKLOG cites the old :1725-1733) |
| `.gitignore:42` dead negation; stale NPZ negation removable as hygiene | BL §9, §19 | REVIEW | — | .gitignore:42; BACKLOG.md:439-440 |
| `_RusageChildrenSampler` reads a process-lifetime high-water mark; scope-correct fix flagged, not actioned | BL §11; FF §2.9 | REVIEW (edits a certified D4/D5 arm) | any new D5 arm reaping a large child | tests/test_s172_phase5_d5_process_sharded.py:2107-2119 |
| Stale root-level `watcher_agent.py` (72,042 B) beside the live `agents/watcher_agent.py`; deletion not proposed, Beta's ruling | BL §23; CL0828 §7 | REVIEW | — | root file size confirmed 72042; BACKLOG.md:596-621 |
| Root directory clutter ("S110 root cleanup"); standing ruling leaves stale duplicates alone absent a ruling | TM S120→S170 | REVIEW | — | 836 root entries (`ls \| wc -l`); BACKLOG.md:619-621 |
| `results/` FIFO pruning and post-run hook (2 entries) | TM S101→S145 | REVIEW (retention policy) | — | TODO_MASTER_S145.md:150 |
| Post-run JSON cleanup | TM S170 | REVIEW (retention policy) | — | TODO_MASTER_S170.md:92-93 |
| Fallback parity pass 2 (needs `.127` booted; Zeus runs one OS at a time); pytest 9.1.1 not yet in a committed env artifact | CAT §7 gap 12; CL0828 §9 | OWNER | fallback box parity | CAT §7 gap 12; CL0828 "Fallback parity" |
| SR-1 analog for the pinned-executable-source vs live-helper coupling hazard: recommended, not enacted | CL0822A finding 3 | REVIEW | — | CL0822A "Findings for Beta" 3 |
| ROCm prelude hostname guard is dead on every live rig (`rig-6600*` vs `rrig6600*`); do not rename hosts; any repair keys from a profile property | Ch2 §12 F-5 | REVIEW | — | sieve_filter.py:26 |
| Node watchdog / auto-restart layer. Constraint since: a rebooted rig returns as Ubuntu, not Proxmox, and no agent reboots a host unasked | TM S120→S127 | OWNER | unattended 24/7 | FF :8 (v27.1 boot-selector rule) |
| Web dashboard auto-start with WATCHER | TM S163KARG | OWNER (dashboard work is host state) | — | TODO_MASTER_S163KARG.md:49-51 |
| `run_status.json` push or status endpoint for remote polling | TM S163KARG | OWNER | — | TODO_MASTER_S163KARG.md:78-80 |
| Telegram alert on worker quarantine / rig reboot (boot notify exists; quarantine alert not found) | TM S152→S154 | REVIEW | — | SESSION_CHANGELOG_20260719_TELEGRAM_PROXMOX.md:8-20 covers boot only; execution_set.py:17 says boot notify is Telegram-only |

### (f) Other

| Item | Sources (first → last) | Waits on | Blocks | Anchor |
|---|---|---|---|---|
| Hybrid kernels ignore sampled `skip_min`/`skip_max` (`expected_skip = 5`); remedy is wire-in, not removal; decision open | FF §2.7 #4; Ch1 §17.3 D-1/D-2; BL §3 | REVIEW | hybrid certification; sampler comparison | FF :403; CHAPTER_1 §17.3 row 1 |
| Certifying TPE-vs-random sampler comparison waits on hybrid skip-bound semantics or a phase-aware search space | BL §3; FF §8 | REVIEW | autonomous sampler selection | BACKLOG.md:71-92 |
| [2026-12-01, item 6 `62b3ad7`: the Rule A cap switch (utils/rule_a_cap.py, default on) can lift the 32 cap in both paths. `recommended_window_size` is still read and unused (window_optimizer_bayesian.py:656). Still OPEN] `recommended_window_size` is read and never used; Rule A uses literal 32 | FF §2.7 #5b | REVIEW | — | window_optimizer_bayesian.py:609; FF :405 |
| `skip_learning_rate` configured 0.2–0.7, kernel adapts at 1.0 | FF §2.7 #6 | REVIEW | — | FF :406 |
| Sampler provenance guard (fail before study) required before another sampler is registered | BL §8.2; Ch1 §17.3 | REVIEW (no fix authorized) | BoTorch or any new sampler | window_optimizer_bayesian.py:925-927; BACKLOG.md:179-191 |
| BoTorch dual-GPU sampler | TM S170 | REVIEW | — | TODO_MASTER_S170.md:64-72; blocked by the provenance guard |
| NP2 checkpoint transaction design for `n_parallel > 1` | BL §13; FF §8 | REVIEW | Optuna parallelism above 1 | BACKLOG.md:296-301 |
| Session-separated dataset authority artifact; includes the list's "per-segment pipeline runs" (per-session is now the rule, combined is prohibited by default) | BL §5; TM S120→S148 | REVIEW | certifiable per-session runs | BACKLOG.md:104-120 |
| Combined-session mode is still offered first and sampled | Ch1 §17.3 | REVIEW | autonomous runs landing on an uncertifiable configuration | window_optimizer.py:182-186 |
| `run_with_config` writes `[]` and prints success | Ch1 §17.3 | NONE | — | CHAPTER_1 §17.3 row 6 |
| [CLOSED 2026-11-28, Step 0 repair: the handler now prints] TRSE `except` handler calls `logger`, not defined at module level | Ch1 §17.3 | NONE | — | window_optimizer.py:1084 — the only occurrence of `logger` in the file |
| `min_workers` defaults: 1 in the signature, 24 at the CLI | Ch1 §17.3 | REVIEW | — | window_optimizer.py:1147, :1501 |
| `args_map` maps two fail-closed threshold flags (dormant) | Ch1 §17.3 | OWNER (manifest owner) | — | CHAPTER_1 §17.3 row 9 |
| `parameter_bounds` admits `window_size` 2 where the S172 search floor is 6 | Ch1 §17.3 | REVIEW | — | agent_manifests/window_optimizer.json parameter_bounds window_size (2, 50); agents/step_runner/command_builder.py:151-170 |
| [PARTLY 2026-12-01, item 6 `62b3ad7`: the loop refuses a workspace without a declared execution set (agents/watcher_loop.py:295-317). The main `args_map` still lacks both flags. Still OPEN] `--rig-profile` / `--execution-set-nodes` not in `args_map` | Ch1 §17.3 | OWNER (manifest owner) | WATCHER selecting a partial fleet | CHAPTER_1 §17.3 row 11 |
| `GridSampler` unconstructible at live bounds; design decision | Ch1 §17.3; FF §2.9 | REVIEW | — | CHAPTER_1 §17.3 row 12 |
| Search-strategy repair (`random`/`grid`/`evolutionary` gated at CLI) pending Beta ruling Q3 | Ch1 §17.3; FF §2.9 | REVIEW | — | CHAPTER_1 §17.3 row 13 |
| TRSE Rules B and C activation decision (logged only) | TM S122→S148 | REVIEW | — | window_optimizer_bayesian.py:632-641 |
| [2026-11-28: entries now in trse_context_confirmed_windows.json, labelled Step 1 sieve-search configurations, not predictive success] TRSE `confirmed_windows` accumulation analysis | TM S122 | OWNER (needs run artifacts) | Rule A refinement | TODO_MASTER_S122.md:55 |
| [2026-11-28, grading link: measured on the main-tree dataset, keys only, the one break in the two-session schedule since 2002-11-04 is the absent 2019-01-25 midday (docs/drafts/grading_v1/READY_GRADING_FIX1_20261128.md:100-104). Source-site check still owed. Still OPEN] `2019-01-25` evening-only record | BL §14 | OWNER (needs the dataset and the source site) | — | BACKLOG.md:305-310 |
| Battery Tier 1B and related features (7 entries): linear complexity, lag 12/25/27 autocorrelation, bit avalanche, bit-plane runs, spectral lattice, real-vs-synthetic battery comparison, binary matrix rank. Any new feature is a schema-version change | TM S114→S148 | REVIEW | — | none of the names in survivor_scorer.py (grep); SM §8.3, §13 |
| PRNG registry experiments (2 entries): run Step 1 with xorshift variants; `java_lcg_xor` | TM S114→S127 | OWNER | — | no `java_lcg_xor` in prng_registry.py |
| Digit-triplet frequency drift probe | TM S120→S127 | OWNER (needs data) | — | TODO_MASTER_S127.md:114 |
| PA Pick 3 follow-up sweep | TM S143→S148 | OWNER | — | pa_pick3_scraper.py tracked; dataset not in the clone |
| Threshold calibration follow-ups (3 entries): `phase2_threshold`, other PRNG families, real draws | TM S148 | FLEET | — | TODO_MASTER_S148.md:53-58 |
| Post-sweep analyses (4 entries): yield decay, seed distribution, quality vs seed range, sufficiency threshold | TM S145→S148 | OWNER (needs run data) | — | TODO_MASTER_S148.md:116-119 |
| [2026-12-01: now §0 item 7, the standing walk-forward gate on back draws, NOT BUILT; driver `50cd683`. Still OPEN] Walk-forward simulation | TM S148→S154 | OWNER | — | TODO_MASTER_S154.md:116 |
| Add throughput metrics to Optuna trial metadata | TM S125b | REVIEW | — | TODO_MASTER_S125b.md:22 |
| Threshold optimization heatmap (Display 2.1) and other post-run plots (2.2) (2 entries) | TODO_DISPLAY 2.1, 2.2 | NONE | — | no `visualization/` directory; web_dashboard.py:49 is a feature-importance heatmap, not thresholds |
| Results-system integration remainder (Nov 2025 roadmap): `--legacy-format` flag, direct `window_optimizer.py`, sweep, pattern tools, `unified_system` reader and menu | INTEGRATION_ROADMAP.txt | REVIEW (whether still wanted) | — | INTEGRATION_STATUS_REPORT.txt:40-67; no `sweep_adapter.py` in integration/ |

### Duplicates across sources

Each of these is one row above. The sources describe the same thing in different words.

| Item | Appears in |
|---|---|
| `forward_matches` / `reverse_matches` not reaching the model | TM "S103 Part 2" (S120→S170) · BL §1 · Chapter 2 §12.1 and §14.3 · SM §7.3 and P0-B item 5 |
| Unaudited chapters | BL §1 (names 5) · CAT §7 gap 6 (names 11) · FF §8 · TM "chapter docs patch script" overlaps it |
| `java_lcg_cpu` non-zero-skip mismatch | BL §8.1 · Chapter 2 §12.1 · FF §8 Wall C caution |
| Sampler provenance guard | BL §8.2 · Chapter 1 §17.3 · FF §2.9 |
| Hybrid `skip_min`/`skip_max` dead at the kernel | FF §2.7 #4 · Chapter 1 §17.3 D-1/D-2 · BL §3 (as the blocker of the sampler comparison) |
| `offset` fusion (F-4 / C-2 / D-3 / FF §2.7 #5) | Chapter 1 §17.3 (two rows) · Chapter 2 §12 and §14.3 · FF §2.7 #5 · now the Brief I acceptance row |
| Coordinator ingress byte bound | LEADS L-2 · BL §20 · TB R2 ruling §8 |
| float32/float64 seam | LEADS L-1 · BL §21 · TB R2 ruling §8 |
| Accumulator backup policy | BL §19 · FF §2.51 #8 · FF §8 |
| D3.0-B | BL §12 · FF §2.18 · FF §8 |
| NP2 checkpoint design | BL §13 · FF §8 · TM "n_parallel partition design" is its superseded ancestor |
| D6.3 and `dataset_provenance` retention | FF §2.9 · FF §8 · BL §7 |
| Scraper / 6-P2 | TM "wire scraper into WATCHER scheduler" · CAT §7 gap 5 · FF §2.9 and §8 |
| Fallback parity pass 2 | CAT §7 gap 12 · footer of CL0822A, CL0822B, CL0828 |
| ser8 archive inventory | CAT §7 gap 13 · FF §8 · behind TM "write S159 changelog" (UNKNOWN) |
| Stale root `watcher_agent.py` | BL §23 · TB R2 ruling §8 · TM S147 notes the stale root copy · TM "S110 root cleanup" is the general case |
| Skill currency | CAT §7 gap 10 (closed at v27) · BL §17 · BL §23 skill note · CL0822A (EXEC-PIN-1 not recorded) |
| Bundle Factory Track 2 stubs | TM S101→S148 · TODO_PHASE7 v3 deferred table · Chapter 13 progress v3_9 |
| Phase 9B.3 heuristics | TM S101→S163KARG · TODO_PHASE7 v3 · FF §2.5 (`propose_transform_update` no-op) |
| Chapter 14 phases | TM (with its own, different phase numbers until S132) · the chapter's checklist · Chapter 13 progress v3_9 |
| Dispatch of selfplay / learning loop | TODO_SELFPLAY B13/B14 and TODO_PHASE7 v3 Part B (done) · TM S120→S163KARG (a different, post-Step-6 trigger, open) |
| Selfplay Part A tests | TODO_SELFPLAY A1–A7 · TODO_PHASE7 v3 Part A · TM S120 completed table |
| Dead skip features | BL §2 · SM §8.3 · ZMQ `skip_sequences` entry in TM S159→S163 |
| Per-session runs | TM "per-segment pipeline runs" · BL §5 · Chapter 1 §17.3 combined-session row |
| WATCHER failure-authority defect | FF §2.34 · FF §2.51 #9 · FF §8 · CL 2026-08-20 §5 |
| First observation of `_bp` falsifiers | FF §2.51 #3 and §2.54 (still "owed") · TB ruling of 2026-08-22 (recorded) |
| Netconsole re-arm | LEADS L-3 follow-up · CL0828 §7 (two rows) · TB R2 ruling step 3 |

## 4. UNKNOWN items

Could not be determined from a public clone.

| Item | Sources | What was searched, and what would settle it |
|---|---|---|
| [2026-12-01: not in the VM101 main tree docs/; a file of that name with a PIECE-MATCHER header is in ~/piece_matcher_project/ (same file UNVERIFIED). Owner disposition not found. Still UNKNOWN] `docs/SESSION_CHANGELOG_20260819_S1.md` — untracked, unattributed, S-numbered against SR-2; owner disposition pending | CAT §7 gap 1; CL 2026-08-20 §5 | Not in the clone (`ls docs` shows 20260728_S1 and 20260801_S1 only). Settles on the host: `git status --porcelain docs/` on VM101 and the owner's decision |
| [SETTLED 2026-11-13: approved, not implemented (docs/CLAUDE_CODE_REPORT_STEP6_CH13_GRADING_CONTRACT_STAGE_A.md:322-325); same grep empty at `62b3ad7`. Recounted as OPEN, group (b), REVIEW] Whether the S179-authorized KPI governance implementation landed | CAT §7 gap 8 | `grep -ci kpi agents/watcher_agent.py` = 0; six `watcher_kpi_*.py` analyzers exist at root. The implementation may use other names. Settles by reading TB_RULING_S179_IMPLEMENTATION_AUTH.md's three code conditions and tracing each in WATCHER / Chapter 13 |
| Two doc-generator defects "carried forward, not re-characterised" | BL §9 | BACKLOG.md:208 does not say what they are. Settles by finding the original statement (search the 2026-08-01…03 changelogs and TEAM_ALPHA submissions for "doc-generator") |
| Chapter 2 F-3: is the three-lane redundancy residue of an unbuilt lane-parallel CRT design | Ch2 §12, §14.3 | Chapter says not determinable from available surfaces. Settles from the ser8 pre-repository archive (CAT §7 gap 13) |
| [2026-12-01 read: no switch by that name; chapter_13_orchestrator.py:398 always calls `_detect_hit_regression`, and `gate=True` in test_phase_8_soak.py only logs its return. What the S132 list meant is UNVERIFIED. Still UNKNOWN] Regression diagnostic gate → True | TM S120→S163KARG | `gate=True/False` appears only in test_phase_8_soak.py:558-563; the production switch was not found by that name in tracked .py files; config JSON is gitignored. Settles by tracing `_detect_hit_regression` consumers in chapter_13_orchestrator.py and the host's watcher_policies / config |
| TODO_SELFPLAY A7: `chapter_13_acceptance.py --validate-selfplay` test | TODO_SELFPLAY A7 | CLI exists (chapter_13_acceptance.py:945); no record of the run found in TODO_PHASE7 v3 (A1–A5 only) or docs grep. Settles from the S57–S59 / S116 changelogs or by running it |
| [SETTLED: defined in docs/SESSION_CHANGELOG_20260220_S100.md:77 (`n_jobs` hardcoded to 2; intra-GPU batching), which is in the repo; now §0 item 5 (`OWNER_RULING_next_work_20261126.txt:23-27`). Recounted as OPEN, group (d), OWNER] Multi-trial dispatch (Step 5) | TM S101→S114 | One line, never defined, dropped at S120 with no completion note. Settles from the S100/S101 changelogs (not found in the clone; may be on ser8) |
| Write SESSION_CHANGELOG for S159 | TM S159 | Only `SESSION_CHANGELOG_20260402_S159G.md` is present. ~20 changelogs are ser8-only (FF §1.3 SR-2). Settles from the ser8 backfill |
| Claude Project housekeeping (2 entries): remove 27 stale files; upload updated docs / stale files | TM S101→S163; Ch13 progress v3_9 :136 | The Claude Project is outside the repository. Settles by the owner checking the project |
| Display Phase 1 live items 1.2–1.5 (GPU utilization, trial progress, survivor counts, ETA) | TODO_DISPLAY 1.2–1.5 | progress_display.py:74-112 has trial/best/ETA fields; web_dashboard.py exists but has 0 references to the miner. RANGE-MINER-era dashboard work is in `~/dashboard_work` (host). Settles by inspecting the running dashboard on VM101 |
| [2026-11-16: indexed in docs/REGISTER_GPU_FAULT_PRIOR_WORK.md:217, :710; host state still unread. Still UNKNOWN] Rig host settings from S154 (3 entries): disable syncthing, 8 GB swap, `vm.overcommit_memory` | TM S154 | Host state on rigs that have since moved to Proxmox CT100 clones (SESSION_CHANGELOG_20260719_TELEGRAM_PROXMOX.md:3-5). Settles on the rigs when powered |
| [2026-11-16 register: the dpm-pin service was disabled at S165; the 900 mV harness was deferred at S170 (docs/REGISTER_GPU_FAULT_PRIOR_WORK.md:1665, :2038). Host state not read. Still UNKNOWN] DPM harness (900 mV / 2100–2200 MHz) as a persistent service | TM S170 | TM S163KARG records an `amdgpu-dpm-pin.service` on all rigs; R2 step 3 now asks for "actual GPU power caps" to be verified. Whether the harness was superseded by the pin is host state. Settles with the fleet up |
| [2026-11-16 register: the file is ser8-only (docs/REGISTER_GPU_FAULT_PRIOR_WORK.md:2185); the fixes are not recorded as done. Still UNKNOWN] `crash_forensic_daemon.py` three bugs | TM S163KARG→S170 | File is not in the clone (`find . -name 'crash_forensic*'` empty). Settles on VM101 / Zeus |
| [2026-11-16 register: used on all rigs at S151 (docs/REGISTER_GPU_FAULT_PRIOR_WORK.md:573); not in the repo. Still UNKNOWN] rig crash monitors deployed before launch | TM S152→S154 | `rig_crash_monitor.sh` is not in the clone; netconsole is the current fault surface (LEADS L-3). Settles on the rigs |

## 5. SUPERSEDED items

"PWC-only" was checked, not assumed: the `miner/` package's imports (read in all nine modules) include none of `persistent_worker_coordinator`, `sieve_gpu_worker`, `pwc_*` or `zmq_*`, and FF §0.7 / :559 record PWC and ZMQ as retired from certifying use.

| Item | Sources | Superseded by | Anchor |
|---|---|---|---|
| Verify S101 full run results | TM S101→S114 | later real-data runs | agents/watcher_agent.py:169 ("real data yields 85"); TODO_MASTER_S120.md:4 |
| Step-5 `n_jobs` investigation ("hardcoded to 2") | TM S101→S114 | S95 design: `n_jobs` = detected GPUs for neural_net, 1 otherwise; remaining question is Phase 3B | meta_prediction_optimizer_anti_overfit.py:1746-1751 |
| `--save-all-models` flag | TM S101→S135 | withdrawn: S170 lists it under "Do NOT Include in TODO Lists" | TODO_MASTER_S170.md:134-136 |
| Chapter 14 "Phase 5: FIFO history pruning" | TM S101→S127 | numbering: the chapter's Phase 5 is TensorBoard; S132 re-audited the list | CHAPTER_14_TRAINING_DIAGNOSTICS.md:3042; TODO_MASTER_S132.md:45 |
| MultiModelTrainer inline path "dead code" comment-out | TM S101→S145 | premise no longer holds: the inline path is the documented fallback and the tree path | meta_prediction_optimizer_anti_overfit.py:370, :1178-1180, :2112 |
| Always launch pipeline in tmux | TM S101→S143 | invariant "always use nohup, never tmux" | TODO_MASTER_S145.md:203 |
| NN needs 500+ survivors | TM S120→S127 | survivor volume is no longer the limit (13.1M phase-3 survivors in run 3) | BACKLOG.md:508-510 |
| Fix Zeus double-dispatch (`n_parallel=2` partition design) | TM S120→S127 | built S125, then `n_parallel=2` scrapped; `n_parallel=1` is binding and NP2 is separate new work | TODO_MASTER_S163KARG.md:24; BACKLOG.md:296-301; manifest `n_parallel: 1` |
| Run 200-trial Step 1 / monitor 200-trial study / update `search_bounds` from it (3 entries) | TM S120→S143 | production sweep, then RANGE-MINER; search floor since set by S172 ruling | TODO_MASTER_S145.md:11-20; CHAPTER_1 §17.3 row 10 |
| Force-refresh `trse_context.json`; first full 0→6 run with TRSE (2 entries) | TM S122, S135 | TRSE context is read by every Step-1 command since | CL0828 §5 (`--trse-context trse_context.json` in the built command) |
| Verify NPZ accumulator fix end-to-end | TM S139→S143 | D3.5 finalizer and per-generation accumulator | BACKLOG.md:426-432 |
| Production sweep on PWC (9 entries): recalc timing, smoke-test script fix, launch Run 1, resume Run 1, commit NPZ to git, sweep_run2, sweep_run3, sweep_run4, window-12 decision | TM S145→S159 | RANGE-MINER Gate-12 runs; NPZ payloads must not go back into git; Run 4 uses k=12 | FF §0.7 (:181-189); BACKLOG.md:436-438; s145r1_smoke_tests.sh:32 still tests the JSON |
| Q0 zero-survivor branch proof; hybrid forward prune-rate monitoring; Q2 refinement phase (3 entries) | TM S147→S148 | these live in the PWC `run_trial_persistent` path; miner package imports none of it | miner/*.py import lists (no `persistent_worker_coordinator`, `sieve_gpu_worker`, `pwc_*`, `zmq_*`) |
| Fix `soak_s130.sh` | TM S147→S148 | PWC soak; PWC is non-certifying | soak_s130.sh:46-47; FF :188-189 |
| Z10 kernel missing from `sieve_gpu_worker.py` | TM S135 | PWC worker only | miner import lists (above) |
| rrig6600c throughput deficit weighting | TM S135 | pull model: daemons pull stripes | FF §2.50 (:2529-2533) |
| Optuna node-failure resilience | TM S132→S148 | F1/F2 active-lease scheduler on the sieve path. Note: no storage-error retry exists in window_optimizer_bayesian.py (grep) | FF §2.27 (:1523-1540) |
| Persistent-worker session drops on AMD rigs; investigate drops after extended runs (2 entries) | TM S139→S152 | PWC SSH/TCP sessions | FF §0.7; §2.50 |
| Write survivors to disk as found | TM S152 | coordinator staging per sub-stripe plus D6.2 checkpoint | FF §2.19 (:1019-1029); FF §2.9 (:503-512) |
| rrig6600c sshd verification, MaxSessions investigation, slim_v1 re-enable, sshd check in PWC preflight, sshd in the node checklist (5 entries) | TM S152 | PWC over SSH | FF §0.7 |
| Circuit breaker v3; respawn-storm fix; OOM preflight check; syncthing preflight check (4 entries) | TM S152→S154 | PWC respawn / preflight | FF §0.7; §2.50 |
| Remove legacy dict-list coordinator parser; GPU-utilization measurement of Pass 3/4 (2 entries) | TM S150→S154 | PWC; and standing ruling leaves stale code alone absent a ruling | BACKLOG.md:619-621 |
| `java_lcg_reverse` kernel arg mismatch patch | TM S154 | miner worker builds the 12-argument reverse call itself; the S153 patch file is not in the clone | miner/range_miner_worker.py:333-334 |
| ZMQ validation ladder (6 entries) | TM S159 | completed S159–S160, then ZMQ retired from certifying use | TODO_MASTER_S163.md:11; FF :559 |
| Raise `seed_cap_amd` 2M→10M | TM S159 | stripe sizing (`miner_stripe_size` 2^26); raising launch count per trial is itself constrained | FF §2.50 (:2538-2541) |
| ZMQ cleanup hardening; ZMQ `skip_sequences` empty-list check (2 entries) | TM S159→S163 | ZMQ retired; the `skip_sequences` question continues as BL §2 | FF :559; BACKLOG.md:40-49 |
| `free_all_blocks()` removal in `sieve_gpu_worker.py` | TM S163→S170 | PWC worker only (still present there) | sieve_gpu_worker.py:91-92 |
| Zeus `cudaErrorDevicesUnavailable` proposal | TM S163 | Zeus local PWC sieve path | miner import lists |
| Pre-warm CuPy kernel cache; TCP worker persistence across trials; ephemeral coordinator benchmark (3 entries) | TM S163 | persistent per-GPU daemons | FF §0.7 (:184-186) |
| Zeus TCP worker path; TCP-PWC job pre-fetch; ZMQ job pre-fetch (3 entries) | TM S163KARG→S170 | pull-model daemons | FF §2.50 |
| Stability curve test for `seed_cap_amd` | TM S170 | PWC stabilisation; FF names S162–S170 pacing work as band-aids replaced by RANGE-MINER | FF §2.50 (:2543-2547) |
| rrig6600 "script write failed" investigation | TM S170 | PWC-TCP transport | FF §0.7 |
| rrig6600c `GCVM_L2_PROTECTION_FAULT` root cause | TM S170 | attributed to the PWC launch storm; avoided, not eliminated. The soak's GCVM criterion reports UNAVAILABLE, never PASS | FF §2.50 (:2533-2541); FF §2.17 (:890-905) |
| TODO_SELFPLAY B15: wire the LLM advisor into the WATCHER daemon | TODO_SELFPLAY B15 | advisor is called by the Chapter-13 orchestrator; WATCHER consumes its requests | chapter_13_orchestrator.py:51, :386; agents/watcher_agent.py:3189 |
| TODO_SELFPLAY B16–B19: tests via `watcher_agent.py --validate-proposal` | TODO_SELFPLAY B16–B19 | no such CLI; the accept / reject / escalate cycle was exercised by Soak C (81 cycles, 73 auto-executed, 6 rejected) | CHAPTER_13_IMPLEMENTATION_PROGRESS_v3_9.md:49-57 |
| TODO_PHASE7 (REVISED) open Part B / Part D boxes | TODO_PHASE7 REVISED | v3 of the same list, all parts complete | TODO_PHASE7_WATCHER_INTEGRATION_REVISED_v3.md:5 |

## 6. DONE items

| Item | Sources | Evidence |
|---|---|---|
| k_folds `n_splits <= n_samples` guard | TM S132 | meta_prediction_optimizer_anti_overfit.py:2026 |
| Ch14 Phase 6 WATCHER integration; Phase 7 LLM integration | TM S101→S127 | CHAPTER_14_TRAINING_DIAGNOSTICS.md:3050-3066; diagnostics_llm_analyzer.py, grammars/diagnostics_analysis.gbnf present |
| Feature names in `best_model.meta.json` | TM S101→S148 | meta_prediction_optimizer_anti_overfit.py:587-593, :2903 (under `feature_schema`; Ch13 reads the wrong key — SM §4.2 blocker 2) |
| WATCHER survivor threshold 100→50 | TM S120→S145 | agents/watcher_agent.py:169-172 |
| Manifest fix (`enable_pruning`, `n_parallel`, study flow) committed | TM S120→S127 | agent_manifests/window_optimizer.json:5 (v1.8.0), :33-34, default_params |
| NN y-label normalization (Step 5) | TM S120→S143 | train_single_trial.py:504-510, :689-690 |
| XGBoost device-mismatch fix | TM S120→S148 | models/wrappers/xgboost_wrapper.py:231-245 |
| Remove CSV writer from `coordinator.py` | TM S120→S170 | no `csv` in coordinator.py (grep); still listed in S170 |
| Variable-skip bidirectional count in the Optuna score | TM S125b→S148 | window_optimizer_integration_final.py:1888, :1945-1950; still listed in S148 |
| GPU throughput probes and seed-cap update (8 entries) | TM S125b→S127 | scripts/probe_phase_A_amd.sh, probe_phase_A_rtx.sh, probe_phase_C_stability.sh, scripts/apply_caps.py; TODO_MASTER_S132.md:89-95 |
| WATCHER Step-1 timeout | TM S139→S145 | agents/watcher_agent.py:3575 |
| `--force-step N` | TM S139→S152 | agents/watcher_agent.py:1768-1771, :3537-3543 |
| Remove hardcoded W8_O43 warm start | TM S143 | window_optimizer_bayesian.py:769 |
| Telegram boot-notify hardening on all rigs | TM S120→S127 | SESSION_CHANGELOG_20260719_TELEGRAM_PROXMOX.md:8-20 |
| CuPy memory-pool OOM fix | TM S154 | sieve_gpu_worker.py:397-425; persistent_worker_coordinator.py:120-123 |
| SESSION_CHANGELOG for S152 | TM S154 | docs/SESSION_CHANGELOG_20260322_S152.md |
| Manifest: `pwc_transport` default tcp; `use_zmq_sqlite` default and docs in sync; transport flag | TM S159→S163KARG | agent_manifests/window_optimizer.json:42-43; default_params `pwc_transport: tcp`, `use_zmq_sqlite: false`; param_docs default false |
| TODO_PHASE7 v3 Parts A, B0, B, C, D | TODO_PHASE7 v3 | v3 :57-128; agents/watcher_dispatch.py; agents/watcher_agent.py:3834-3846 |
| Soak tests A, B, C | TODO_PHASE7 v3 :293-301 | CHAPTER_13_IMPLEMENTATION_PROGRESS_v3_9.md:49-57 |
| Parameter advisor (Item B) | TODO_PHASE7 v3 :265, :325 | parameter_advisor.py; chapter_13_orchestrator.py:840; Ch13 progress v3_9 :112 |
| TODO_SELFPLAY A1–A6 | TODO_SELFPLAY Part A | TODO_PHASE7_WATCHER_INTEGRATION_REVISED_v3.md:57-65 |
| TODO_SELFPLAY B1, B2, B4–B11, B13, B14 (files and functions exist) | TODO_SELFPLAY Part B | llm_proposal_schema.py; agent_grammars/chapter_13.gbnf; chapter_13_diagnostics.py; chapter_13_llm_advisor.py; chapter_13_acceptance.py:327; agents/watcher_agent.py:3834-3842 |
| TODO_SELFPLAY B20 selfplay dispatch dry run | TODO_SELFPLAY B20 | TODO_PHASE7 v3 :125 |
| D6 threshold propagation precondition for Part B | TODO_SELFPLAY :82-110 | tests/test_s172_phase5_d6_threshold_path.py; miner/range_miner_coordinator.py:9061, :9117; FF :400 |
| Display 1.1 auto-attach progress monitor (legacy coordinator path) | TODO_DISPLAY 1.1 | coordinator.py:129-149 |
| Results system: coordinator integration | INTEGRATION_ROADMAP week 2 | coordinator.py:1874-1881; integration/coordinator_adapter.py |
| CA draw-procedures PDF in the repo | BL §9; Ch2 §12.1 | docs/reference/CA_DAILY_SLP_DRAW_PROCEDURES_20210609.pdf |
| Skill stale at v26 | CAT §7 gap 10 | FF :8 (v27.1); SESSION_CHANGELOG_20260820_SKILL_V27.md. A new revision is owed — see group (c) |
| Window-anchor Brief I does not exist | CAT §7 gap 11; FF §8 | docs/S172_WINDOW_ANCHOR_BRIEF_I.md; CL0822A; legacy routes closed at coordinator.py:835, distributed_worker.py:292 |
| Ch1 D-4 threshold CLI flags fail closed | Ch1 §17.3 | CHAPTER_1 §17.3 row 3 |
| STEP2 descriptive trace untracked | Ch2 §12.1 | docs/STEP2_BIDIRECTIONAL_SIEVE_DESCRIPTIVE_TRACE.md is in the clone |
| No executable gate covers Chapter 2 | Ch2 §14.3 | tests/test_chapter2_content_gate.py:1-8; 12/12 per CL0822A (chapter text not updated) |
| `_pump_deferred` docstring debt | FF §2.51 #2 | FF :2560-2562 (discharged at d8b21e3) |
| First production observation of both `_bp` falsifier fields | FF §2.51 #3; FF §2.54 | TB_RULING_BRIEF_I_PRODUCTION_SHAPE_FAILURE.md dispositions ("NOW LEGITIMATELY RECORDED", 30 and 126); the skill still says owed |
| S172 Run-4 Route-A routing patch | TB_RULING_RUN4_ROUTING_AND_PINNED_GEOMETRY | CL0828 §0–§5; tests/test_s172_run4_routing_patch.py; tests/run4_prelaunch_provenance_check.py |
| Hardcoded 0.25 miner threshold / Optuna thresholds dropped / staging controls swallowed | FF §2.7 #1, #2, #7 | FF :400-401, :407 |

## 7. Sources read, and surfaces unavailable

### Named sources (line counts)

| File | Lines | How read |
|---|---:|---|
| docs/TFM_PROJECT_FACTS_SKILL.md | 3,227 | §0.6, §0.7, §1 (all), §2.5, §2.7, §2.9, §2.17, §2.19 (head), §2.20, §2.27 (head), §2.29, §2.32 (head), §2.34 (defect paragraph), §2.50, §2.51, §2.54, §3, §8, header |
| docs/BACKLOG.md | 630 | in full |
| docs/PROJECT_FILE_CATALOG.md | 1,085 | §3.9, §7, §8, section index |
| docs/LEADS.md | 277 | in full |
| docs/TODO_MASTER_S101 / S114 / S120 / S122 / S127 / S132 / S135 / S139 / S143 / S145 / S148 / S150 / S152 / S154 / S163 / S170 | 102 / 172 / 169 / 182 / 196 / 130 / 143 / 130 / 159 / 211 / 172 / 76 / 103 / 135 / 132 / 136 | each in full |
| TODO_MASTER_S147.md, TODO_MASTER_S159.md (repo root) | 109 / 144 | each in full |
| docs/TODO_MASTER_S125b / S126 / S163KARG | 173 / 192 / 136 | by full diff against the neighbouring file already read in full (S122→S125b, S125b→S126, S126→S127, S163→S163KARG) |
| docs/TODO_SELFPLAY_AND_LLM_AUTONOMY.md | 425 | in full |
| docs/TODO_DISPLAY_AND_VISUALIZATION.md | 150 | in full |
| docs/TODO_PHASE7_WATCHER_INTEGRATION_REVISED_v3.md | 345 | status lines throughout; :236-345 in full |
| docs/TODO_PHASE7_WATCHER_INTEGRATION_REVISED.md | 206 | status lines throughout |
| INTEGRATION_ROADMAP.txt | 422 | :1-30, :240-295, :360-422, heading scan of the rest |
| docs/CHAPTER_1_WINDOW_OPTIMIZER.md | 2,310 | §17.3 |
| docs/CHAPTER_2_BIDIRECTIONAL_SIEVE.md | 1,502 | §12, §12.1, §14.3 |

### Other open-item lists found and consolidated

| File | Lines | What was taken |
|---|---:|---|
| docs/SESSION_CHANGELOG_20260828_RUN4_ROUTING_PATCH.md | 333 | in full; §7 "Carried forward" |
| docs/SESSION_CHANGELOG_20260822_WINDOW_ANCHOR_BRIEF_I.md | 117 | in full |
| docs/SESSION_CHANGELOG_20260822_BRIEF_I_PRODUCTION_SHAPE_REPAIR.md | 122 | in full |
| docs/SESSION_CHANGELOG_20260820_FIELD6_AND_WINDOW_ANCHOR_DESIGN.md | 145 | §5 |
| docs/TB_RULING_RUN4_ROUTING_PATCH_REVIEW_R2_APPROVED.md | 153 | :60-153 |
| docs/TB_RULING_RUN4_ROUTING_AND_PINNED_GEOMETRY.md | 214 | :1-80 |
| docs/TB_RULING_BRIEF_I_PATCH_REVIEW.md | 180 | :110-180 |
| docs/TB_RULING_BRIEF_I_PRODUCTION_SHAPE_FAILURE.md | 262 | dispositions table |
| docs/TB_RULING_WINDOW_ANCHOR_SEQUENCING.md | 66 | dispositions table and first two ruling items |
| docs/S172_WINDOW_ANCHOR_BRIEF_I_CLOSURE_STEP23_REPORT.md | 228 | §4 |
| docs/S172_BRIEF_I_PRODUCTION_SHAPE_CLASSIFICATION_REPORT.md | 374 | :305-335 |
| docs/S172_RUN4_PROPOSAL_PINNED_GEOMETRY.md | 197 | :1-60 |
| docs/RIG_CRASH_FORENSIC_20260822.md | 475 | :1-45 |
| docs/TFM_SYSTEM_MAP_AND_LEARNING_ARCHITECTURE_v1_2.md | 292 | §4–§6, §7.2–§15 (the binding landing order P0-A/B/C, P1) |
| docs/PIPELINE_BEHAVIOUR_MODEL.md | 1,617 | :620-700 |
| docs/CHAPTER_14_TRAINING_DIAGNOSTICS.md | 3,199 | implementation checklist :3006-3081 |
| docs/CHAPTER_13_IMPLEMENTATION_PROGRESS_v3_9.md | 258 | :49-57, :128-147 |
| docs/SESSION_CHANGELOG_20260719_TELEGRAM_PROXMOX.md | 79 | :1-40 |
| agent_manifests/window_optimizer.json | — | parsed; `default_params`, `parameter_bounds`, :212-273 |

Code read for status checks (each cited by line in the tables): `agents/watcher_agent.py`, `agents/contexts/bundle_factory.py`, `agents/step_runner/command_builder.py`, `meta_prediction_optimizer_anti_overfit.py`, `train_single_trial.py`, `inner_episode_trainer.py`, `policy_conditioned_episode.py`, `chapter_13_orchestrator.py`, `chapter_13_acceptance.py`, `chapter_13_llm_advisor.py`, `diagnostics_analysis_schema.py`, `survivor_scorer.py`, `full_scoring_worker.py`, `generate_step3_scoring_jobs.py`, `run_step3_full_scoring.sh`, `run_scorer_meta_optimizer.sh`, `convert_survivors_to_binary.py`, `window_optimizer.py`, `window_optimizer_bayesian.py`, `window_optimizer_integration_final.py`, `coordinator.py`, `sieve_filter.py`, `sieve_gpu_worker.py`, `persistent_worker_coordinator.py`, `miner/*.py` (import lists; `range_miner_worker.py` :177-196, :328-340), `models/wrappers/xgboost_wrapper.py`, `tests/test_chapter2_content_gate.py` (header), `tests/test_s172_phase5_d5_process_sharded.py` (:2107-2119), `.gitignore`.

### Open-item lists found and not itemised

A grep for headings containing "open items", "carried forward", "what remains open", "deferred", "next steps", "known gaps" or "TODO" returned about 80 non-changelog files. These were not itemised, for the reason given:

- `docs/PIPELINE_BEHAVIOUR_MODEL.md` §16 (DIVERGENT register, 19 rows) and §17 (INCOMPLETE list). These are registers of doc-versus-code disagreement, recorded "neither adjudicated". They are a separate consolidation job.
- `docs/CHAPTER_13_IMPLEMENTATION_PROGRESS_v1_2 … v3_8`, `docs/S1xx_CHAT_PROMPT.md` (13 files), `S148_CHAT_PROMPT.md`, `S162_CHAT_PROMPT.md`, `CURRENT_STATUS.txt`, `CURRENT_Status.txt`, `SESSION_81_HANDOFF.md`, `SESSION_NOTES_20260102.md`, `SOAK_TEST_HANDOFF_PROMPT.md`: dated snapshots superseded by a later version that was read, or by the TODO_MASTER file of the same session.
- `docs/CLAUDE_CODE_REPORT_*`, `docs/TEAM_ALPHA_REVIEW_S172_PHASE4_REV*`, `docs/TB_SUBMISSION_GATE12_FORENSICS_F1_DEFECT.md`, `docs/CLAUDE_CODE_REPORT_F1_F2_R1.md` and the other Gate-12-era reports: their open items were either closed by the Gate-12 pass or carried into FF §2.51, which was read.
- `docs/PHASE7_PREREQUISITES.md`, `docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_7_SOAK.md`, `docs/D6_THRESHOLD_AUTONOMY_SIGNPOSTS.md`, `docs/FALLBACK_PARITY_PASS1_20260815.md`, `docs/TEAM_ALPHA_6P2_TRANSITION_RULING_REQUEST.md`, `docs/CHAPTER_3_ALIGNMENT_AUDIT.md`, `docs/PROPOSAL_WATCHER_KPI_GOVERNANCE_STATES_v1_1.md`: not opened. Their subjects are represented above through the fact file, catalog or backlog, but anything they add beyond those is not in this report.
- The 181 session changelogs other than the five listed: not read.

### Rules and reminders in the sources that are not tasks (not counted)

| Where | What |
|---|---|
| BL §10 | standing reminders (VIR-6, gitignored files, keyword hits, cited is not read) |
| BL §17 | a skill revision lives in three places — the process rule; the owed revision is counted in group (c) |
| BL §18 | no Chapter-13 retrain approval or learning-loop invocation while a soak runs |
| BL §22 | `_operator_pin_params` / `_pin_bundle` are privileged seams; no new populator without governance review |
| Ch2 §12.1 | 44-entry registry vs 4 compiled variants — registry size is load-bearing for the uint8 encoding |
| FF §2.7 #3 | PWC hybrid threshold quarantined (`PWC_HYBRID_THRESHOLD_CONTRACT_UNCERTIFIED`), deliberately not repaired |
| CL0822A / CL0822B | Gate 22 blind spot (recorded, no change proposed); nested-tally rule; EXEC-PIN-1 standing rule |
| TM (all) | the "Architecture invariants" blocks at the foot of each TODO_MASTER file |

### Surfaces unavailable from this clone

- **Git history.** The public mirror has a single commit. No commit hash cited by the documents (`e9ca800`, `d8b21e3`, `48a8705`, `3e2537b`, …) could be checked; they are quoted from the documents.
- **Gitignored files.** `.gitignore:41` is `*.json`. Seven manifests and `watcher_policies.json` are force-tracked and were read. `agent_manifests/definitions.json`, `distributed_config.json`, all run outputs, sidecars, and the lottery datasets are absent.
- **Host state.** systemd units, cron, rig state, `~/dashboard_work`, the miner staging directory and ledger, `logs/`, the accumulator generations, installed skill copies.
- **The private repo and ser8.** Including the ~20 ser8-only changelogs.
- **Team Beta ruling texts** that were never saved as `TB_RULING_*` files.
- **Nothing was executed.** No test suite was run; test results ("26/26", "12/12", "0/9") are quoted from the documents named.

### Observations that are not list entries

- `docs/PROJECT_FILE_CATALOG.md` was regenerated on 2026-08-20. It describes BACKLOG as 19 entries, does not index `docs/LEADS.md`, and its gaps 10 and 11 have since closed.
- `docs/BACKLOG.md` §9 says Chapter 1 §17.3 has 14 open items; the table at this commit has 15 rows.
- Two TODO_MASTER entries stayed on the list for weeks after the code was fixed (CSV writer; variable-skip count). The series' checkboxes are not a reliable status, in either direction.
