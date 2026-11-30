# X-GRADING-LINK R2 - pre-commit code review: grading link + W2, fixes 4-6 answer R1

Sent by the Alpha lead 2026-11-30 03:10 PST with the owner's yes (03:09). Drafted by agent s17e.

Review class: verifier path of a counted grade (CLAUDE.md "Beta reviews"; WP-2 Stage B,
`docs/PROPOSAL_FINDINGS_20261113_RESOLUTION_v1_1.md:65-86`). Base: main `12751d0` (item 4 v1
`4135951` and item 4b `e29271d` are on it). Code under review: the 11 files in the s17c worktree
`/home/michael/tfm_worktrees/sub/20261129-210253-s17c_gradefix6` (hashes at the end; all 11
re-hashed by s17e on 2026-11-30 and equal to `READY_GRADING_FIX6_20261129.md` §6). Owner order:
item 4 lands first, then this (`logs/e2e_session/OWNER_RULING_architecture_reference_20261128.txt:2`).
Not binding.

Short names: `READY_x` = `docs/drafts/grading_v1/READY_GRADING_x_*.md` in the s17c worktree.
`s17c:` = a path in that worktree.

This is plumbing for counted grades. It is not a hit-rate result. TFM's hit rate against
`k/1000` on unseen draws is not measured here.

## Prior record

### Searches run (main tree `/home/michael/distributed_prng_analysis`, read only, 2026-11-30)

Scope for S1-S9 = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`, each as `/bin/grep -rlE "<pattern>" <scope>`.

| # | Pattern | Hits |
|---|---|---|
| S1 | `X-GRADING-LINK` | TODO_CONSOLIDATED.md; from_beta X-GRADING-LINK_R1, X-ITEM4-STEP2_R1, X-ITEM4-STEP2_R2; to_beta X-GRADING-LINK_R1; sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md; LEDGER.md |
| S2 | `pool_grades\|sealed_pools` | to_beta X-GRADING-LINK_R1 only |
| S3 | `outcome.known` | TODO_CONSOLIDATED.md; sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md |
| S4 | `record-training-input\|record_training_input\|training_input` | sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md |
| S5 | `test_prediction_generator` | 0 hits |
| S6 | `G-SIGINT\|SIGINT` | PROPOSAL_EPISTEMIC_AUTONOMY_UNIFIED_v1_3.md; from_beta X-SELFPLAY-NN_R3 (selfplay SIGINT gates, another subject) |
| S7 | `_close_torn_line\|torn-line\|TORN-TAIL` | to_beta X-GRADING-LINK_R1 only |
| S8 | `primary arm\|arm-draw` | from_beta X-GRADING-LINK_R1; to_beta X-E2E-GRADE_R1 |
| S9 | `S140b.*sealed\|sealed.*S140b` | from_beta X-GRADING-LINK_R1 only |
| S10 | `ls logs/e2e_session/ \| grep OWNER_RULING` (grading, next_work, record_training_input) | the three rulings below |
| S11 | `ls ~/tfm_worktrees/_proof/` (newest entries) | latest is `sync_land.sh` 11-29 17:34; no grading proof after fix 6 |

Hits read in context. S6's hits are on selfplay SIGINT boundaries, not this. Each fix agent's
own search is in its READY's Prior record (READY_FIX4, READY_FIX5, READY_FIX6).

Also read in full: your R1; our R1 request; READY_CODE, READY_FIX1-FIX6; the s17a port diff
(`s17c:docs/drafts/grading_v1/port_s17a/step5_port_vs_12751d0.diff.txt`); attack reports 2, 3
and fix-5 (paths below); `docs/TODO_CONSOLIDATED.md` §0.

### Documents that decide, authorise, schedule or record the subject

Owner rulings (main tree `logs/e2e_session/`, git-ignored):

| Record | What it holds |
|---|---|
| `OWNER_RULING_grading_link_20261128.txt:1` | build W2 inside the grading link; if one draw has two sealed pools, grade the earliest, later ones SUPERSEDED |
| `OWNER_RULING_next_work_20261126.txt:9-12` | release rule option C (grade each new draw against sealed pools first, then release); backlog since 2026-02-26 midday is development data; counted test starts later from a date the owner picks |
| `OWNER_RULING_record_training_input_on_20261129.txt` | 2026-11-29 21:00 PST: Step 5 `--record-training-input` defaults to ON (lead recommendation, owner approved); off stays and writes nothing; built in fix 6 with the X1 fix |
| `OWNER_RULING_architecture_reference_20261128.txt:2` | build order: item 4 (pos 3) before the grading link (pos 4) |

Records your R1 Finding 1 named (now part of this request's inventory):

| Record | What it holds |
|---|---|
| `docs/PROPOSAL_FINDINGS_20261113_RESOLUTION_v1_1.md:65-86` | WP-2 Stage B (one contract, Beta review before commit); WP-3 (distinct k, one membership hit per draw, primary pool declared in advance, missing/stale are errors) |
| `docs/CLAUDE_CODE_REPORT_STEP6_CH13_GRADING_CONTRACT_STAGE_A.md:375-408` | §8.2: only GRADED_* in the hit rate; near hits must not feed S140b; grading idempotent |
| same, `:434-447` | Option B: no S140b write-back unless GRADED_*; Step 1's consumer of `downstream_score` needs its own ruling; ERROR/PENDING/ABSTAINED must not move `consecutive_misses` or fire HIT_RATE_COLLAPSE |
| `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10-26` | owner amendment 2026-11-24: walk-forward is the gate; triggers audit-only |
| `docs/TB_RULING_S179_IMPLEMENTATION_AUTH.md:513-547` | cited by your R1 Finding 1 (walk-forward eligibility, trigger status) |
| `docs/CHAPTER_13_AUDIT.md:87-90, 175, 188-192` | B3 one-snapshot `hit_rate_collapse`; N1 near hits in `best_rank`; S2 KPI triggers audit-only until calibrated |

Tracked and exchange records:

| Record | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md:40` | grading row: "ACTIVE. Fix 5 in a worktree; then attack, proof, Beta X-GRADING-LINK R2, landing" (stale: fix 6 is built; draft update in `TODO_UPDATE_DRAFT.md` beside this file) |
| `docs/TODO_CONSOLIDATED.md:39` | item 4 row: 4c (history files hashed per job, Step 5 tied to the current Step 3 aggregate) not landed; lands before the first counted `on` run |
| `docs/TODO_CONSOLIDATED.md:46-47` | "outcome-known log (plan written, unsent)", not numbered, assignment is the owner's |
| `docs/exchange/LEDGER.md:92` | X-GRADING-LINK R1: Q1 OBJECTION (LIVE), Q2 NO OBJECTION, Q3 SUGGESTION, Q4 OBJECTION (LIVE) |
| `docs/exchange/sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md:137, 172-178, 373, 451` | grading R2 not sent; outcome-known log plan unsent with four owner questions; the Step 5 default question (answered by the 21:00 ruling) |
| `/home/michael/tfm_worktrees/sub/20261129-105544-s15c_plan_outcomelog/docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md` | plan for the writer of the outcome-known log (planning only, unsent) |

Fix and attack reports (worktrees, not in the repository):

| Record | What it holds |
|---|---|
| `s17c:docs/drafts/grading_v1/READY_GRADING_FIX4_20261129.md` (s11i) | F1-F8: the answer to your R1 |
| `s17c:docs/drafts/grading_v1/READY_GRADING_FIX5_20261129.md` (s11l) | attack-3 B1 (whole grade line cut before its newline), B2 (foreign scored set with Step 2 off) |
| `s17c:docs/drafts/grading_v1/port_s17a/` | s17a port of fix 5 onto `12751d0`; stopped by the lead 21:05 before its proof |
| `s17c:docs/drafts/grading_v1/READY_GRADING_FIX6_20261129.md` (s17c) | attack-5 X1 fix; Step 5 default on |
| `/home/michael/tfm_worktrees/sub/20261128-204153-s11f_gradeattack2/docs/drafts/grading_v1/ATTACK2_GRADING_20261128.md` | B4, B5 (fixed in fix 2; in our R1) |
| `/home/michael/tfm_worktrees/sub/20261129-082858-s11j_gradeattack3/docs/drafts/grading_v1/ATTACK3_GRADING_20261129.md` | F1-F8 re-check (`:53-64`), B1, B2, notes N1-N8 |
| `/home/michael/tfm_worktrees/sub/20261129-200943-s17b_gradeattack/docs/drafts/grading_v1/ATTACK_GRADING_FIX5_20261129.md` | X1 (`:55-103`), test gaps 1-3 (`:175-181`), notes T1-T4 |

### Labels

| Item raised here | Label |
|---|---|
| Fix 4 F1-F8 (answers to your R1) | NEW to you (built after R1; no record in the repository) |
| Fix 5 B1, B2 and Step 5 `--record-training-input` | NEW to you; attack-3 B1/B2 are recorded only in the s11j report |
| Fix 6 X1 fix (torn-line closer in one write; reader closes a cut closing again) | NEW (X1 is recorded only in the s17b report) |
| Step 5 default on | ALREADY RECORDED (`OWNER_RULING_record_training_input_on_20261129.txt`); this is its build. It moves the Step 5 sidecar at defaults by one key; see Q2 below |
| Outcome-known log has no writer, so every live sealed grade is `ERROR_SEAL_UNPROVEN` | ALREADY RECORDED (READY_FIX4 F1 limit and §4 item 1; `docs/TODO_CONSOLIDATED.md:46-47`; s15c plan) |
| Label cutoff is a declared count, histories not hashed | ALREADY RECORDED (READY_FIX4 F6 limit; item 4c, `docs/TODO_CONSOLIDATED.md:39`) |
| One-snapshot `hit_rate_collapse` on a counted miss; triggers audit-only | ALREADY RECORDED (`docs/CHAPTER_13_AUDIT.md:88-90, 188-192`) |
| S140b skipped, not rebuilt, in sealed cycles | ALREADY RECORDED (Stage A `:443-446` needs an owner ruling on Step 1's consumer) |
| `test_prediction_generator.py` 12 failures | ALREADY RECORDED as red (READY_FIX4 §2 root tests; READY_FIX5 §4); not in the repository (S5: 0 hits). New row drafted |
| selfplay SIGINT reds under the fix-6 test queue | NEW harness fact (READY_FIX6 §5 item 1); not code |
| `predictions/` not git-ignored | ALREADY RECORDED (READY_FIX4 §4 item 2) |
| Attack-3 N1-N8, fix-5 attack T1-T4 | ALREADY RECORDED in the attack reports; not fixed |
| CHANGES A RULING | None. Cross-arm eligibility is not changed: one primary arm per draw (see Q1 k-arm row) |

### Not searched

The Proxmox host, ser8 archives, the private repository, project files that are not in the
repository (e.g. `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`), the rigs, live run state.

## R1 point by point

"Gate" = `tests/test_grading_link.py` in s17c unless named. "Mutant" = `--mutants` of the same
file; all 85 (M01-M85) KILLED on fix 6 (`s17c:docs/drafts/grading_v1/fix6/logs/mut01.txt`-`mut14.txt`).
Before/after for G47-G56: `s17c:docs/drafts/grading_v1/fix4/new_gates_before_20261129.txt` (10/10
FAIL on the R1 code, BEHAVIOUR); G57-G59: `fix5/new_gates_before_after_20261129.txt`; G59-G62:
`fix6/dev/before_G*.txt`.

| # | R1 point | What changed (fix, file:line in s17c) | Gate / mutant | Status |
|---|---|---|---|---|
| 1 | **Finding 1** governing records omitted | This request's Prior record lists WP-2/WP-3, Stage A §8.2 and Option B, the 2026-11-26 release ruling, the 2026-11-24 amendment, S179 auth, the Ch13 audit | — | Addressed (documentation) |
| 2 | **Finding 2** sealed orchestrator feeds S140b and triggers from unavailable or near-only grades | Fix 4 F5. Sealed cycle skips S140b (`chapter_13_orchestrator.py:328-340`, `steps.s140b.written: false`), so Step 1 warm-start reads nothing from it. Triggers run only when this cycle wrote a counted grade of the primary arm for the due draw (`chapter_13_orchestrator.py:409-415`; `counted_due_new`, `chapter_13_diagnostics.py:302`). Trigger hit rate = primary arm's counted membership rate (`chapter_13_diagnostics.py:681-686`) | G53 (real `run_cycle`, DB and approvals stubbed: missing seal, abstention, near-only miss) / M65, M66 | Addressed. Remaining, recorded: a counted miss can still fire the one-snapshot `hit_rate_collapse` (audit-only, `docs/CHAPTER_13_AUDIT.md:88-90, 188-192`); a sealed S140b score is not built (Stage A `:443-446`, owner ruling needed); Step 1b still reads the legacy pool in sealed cycles, observe-only (attack-3 N7) |
| 3 | **Finding 3** scored rows, model and label cutoff can come from another generation | Fix 4 F6: Step 2 stamp on rows = sidecar `data_context.step2`; label end ≤ draws before target (`prediction_generator.py:1174-1228`). Fix 5 B2: scored file sha256 and row count = sidecar `data_context.training_input`, Step 2 on or off; count-only fallback marked `survivor_count_only` in the seal (`prediction_generator.py:1118-1170`; `utils/training_input.py`). Fix 6: Step 5 writes `training_input` by default (`meta_prediction_optimizer_anti_overfit.py:3455, 3527, 3596-3600`; children `:315-316`) | G54 / M67; G58 / M73-M76; G59 / M77-M79; G61 / M83; G62 / M84, M85 | Addressed for the scored file and the Step 2 identity. **Not addressed:** the label cutoff is Step 5's declared window count, not a hash of the history Step 3 labelled on (READY_FIX4 F6 limit). Deferred to item 4c (history files hashed per job, Step 5 tied to the current Step 3 aggregate), `docs/TODO_CONSOLIDATED.md:39`: "lands before the first counted `on` run" |
| 4 | **Finding 4** config-only scored route fails before config load | Fix 4 F7: early check reads the flag, else the config's `survivor_source` (`_peek_config_survivor_source`, `prediction_generator.py:1332`); paths re-checked on the effective source after load | G55 / M68 | Addressed |
| 5 | **Q1 durable seal** (record stamped before its durable append) | Fix 4 F1: `append_sealed` (`pool_contract.py:381`; called `prediction_generator.py:1589`) writes and fsyncs under the ledger lock, then takes `durable_utc` and appends one receipt per record. Grader uses the receipt time; no receipt → `ERROR_SEAL_UNPROVEN` (`pool_contract.py:884`); durable at or after publication → `ERROR_NOT_FROZEN` | G47 (delayed append), G49 (valid earlier seal counts) / M56, M58 | Addressed |
| 6 | **Q1 outcome availability** (known but not yet released) | Fix 4 F1: seal must predate the outcome-known time from an append-only log (`OutcomeKnown`, `pool_contract.py:450`; `--outcome-known-log`, `chapter_13_diagnostics.py:1257`). No entry → `ERROR_SEAL_UNPROVEN` (`pool_contract.py:901-909`); known at or before seal → `ERROR_NOT_FROZEN` | G48 / M57; G49 | Reader addressed. **Writer not built:** nothing writes the log yet, so every live sealed grade is `ERROR_SEAL_UNPROVEN` (never counted). Deferred: outcome-known log plan (s15c, unsent, four owner questions), `docs/TODO_CONSOLIDATED.md:46-47`. A switch that takes publication time as known time is not built (it would reopen this gap) |
| 7 | **Q1** "use the same frozen seal set for the grade and release" | Grader reads ledger and receipts under the ledger lock as one snapshot (fix 4, READY_FIX4 F1) | — | **Not addressed:** release is not built. Deferred with the release rule (`OWNER_RULING_next_work_20261126.txt:9-12`: nothing is released until the owner says yes) and the scraper 6-P2 track (`docs/TODO_CONSOLIDATED.md:46-47`) |
| 8 | **Q1 torn seal** (unterminated line → second counted grade) | Fix 4 F2: ledger/receipt last line without newline = `OPEN_TAIL`, never graded, claims nothing (`read_ledger`, `pool_contract.py:505`); sealer closes it first with `TORN_CLOSER` (`:88`, `close_open_tail` `:348`); first decision per (arm, target) pinned from the grade file (`first_for_key`). Fix 5 B1: a whole grade line cut before its newline is ended, not glued (`_end_whole_grade_tail`, `:1158`). Fix 6 X1: torn-line closing is one fsynced write (`_close_torn_line`, `:1130-1155`); a reader that finds a cut closing takes it as torn again (`_read_grades_ex`, `:1071-1123`) | G50 (A partial object, B complete object, C/D/E) / M59-M62; G57 / M70-M72; G60 (every byte cut, 266 + 530 states) / M80-M82; G44 / M50-M52 | Addressed |
| 9 | **Q1 concurrency** (two graders, same grade key twice) | Fix 4 F3: fcntl lock on `<grades>.lock` around read/check/write (`file_lock`, `pool_contract.py:319`; `grade_sealed_ledger` `:1177`); both entry points reach the writer only through it | G51 (diagnostics thread + real orchestrator thread, read slowed 0.6 s: one counted row) / M63 | Addressed. Recorded, not fixed: one file named by two paths takes two locks (fix-5 attack T1, needs a misconfiguration) |
| 10 | **Q1 k-arm denominator** | Fix 4 F4: `--sealed-arm` is the predeclared primary arm (`chapter_13_diagnostics.py:1253`; orchestrator `:1135`). One-arm ledger uses that arm; several arms and none declared → nothing counted. `summary_current` = primary arm only (`chapter_13_diagnostics.py:296`); `summary_by_arm` (`:297`); cross-arm total labelled `"unit": "arm-draw pairs"` (`pool_contract.py:1296`) | G52 / M64 | Addressed. No ruling change asked: one draw, one primary arm (WP-3, proposal `:78-85`) |
| 11 | **Q3 R1 counter** (fresh first miss = 0; crash after grade write; several draws in one release) | Fix 4 F8: `miss_streak` (`pool_contract.py:1303`) counts the primary arm's counted grades in draw order back to the last hit; used with or without previous diagnostics (`chapter_13_diagnostics.py:681-686, 1011`) | G56 (fresh miss → 1; grade, no save, restart → 1, 1; two draws → 2) / M69, M46 (redefined, READY_FIX4 §3) | Addressed (your Q3 suggestion built, not deferred) |
| 12 | **Q4** sealed orchestrator behaviour | = row 2 | G53 | Addressed |
| 13 | **Q4** add the R1 cases to the next proof | G47-G62 are in the grading-link gate file; gl_gates 62/62 (`s17c:.../fix6/logs/gl_gates.txt`) | — | Addressed |
| 14 | **Q4** for W2 counted use resolve Finding 3 | = row 3 | — | Partly (row 3 residual, item 4c) |
| 15 | **Q4** rerun the grading proof against the exact item 4 that lands | Fix 6 suites ran on `12751d0`, which holds item 4 v1 and 4b | see Proof evidence | Addressed for 4 v1 and 4b. Item 4c is not landed; whether it touches a grading file is UNVERIFIED. If 4c lands first, the grading suites rerun on that base |
| 16 | **Q4** counted run: reconcile target list with one primary-arm row per draw; seal and input cutoff evidenced; `Σ membership_hit` vs `Σ(k_distinct/1000)`; counts of unavailable grades | `summarize` reports counts by state, `graded`, `hits`, `expected_hits` = Σ k/1000 (`pool_contract.py:1268-1279`); every counted grade carries `seal_durable_utc`, `outcome_known_utc` (READY_FIX4 F1) and the seal carries `w2_input` | G52, G49 | Partly. The reconciliation against a declared target list belongs to the counted-run report, which is item 7 (NOT BUILT, `docs/TODO_CONSOLIDATED.md:42`) |
| 17 | **Evidence note** G30 CLI under `/tmp` | Fix 4: G30 runs the pinned grader's read/resolve/membership in process always, its CLI only where R21 allows; grader unchanged | `fix4/g30_tmpdir_before_after_20261129.txt` | Addressed |
| 18 | **Evidence note** A/B `CHAIN.txt` incomplete; no completed fresh-copy proof | Fix 6 ran every suite in its own fresh `git clone --shared` of `12751d0` + the 11 files (READY_FIX6 §4) | see Proof evidence | Partly: per-suite fresh clones, all logs final. **No lead A/B fresh-copy proof has run on fix 6** (S11) |
| — | **Q2** switch-off parity | NO OBJECTION in R1. Fix 6 changes the Step 5 default by owner ruling: the default sidecar now carries one added key, `data_context.training_input`; `off` writes none | G59, G61 (default sidecar equals main `12751d0`'s except that key) / M79, M83 | Status. Q2 below asks you to recheck parity on this basis |

Count: 18 numbered R1 points (findings 1-4, Q1 six sub-points, Q3, Q4 six asks, two evidence
notes). **13 addressed, 4 partly addressed (rows 3, 14, 16, 18), 1 not addressed (row 7).** The
open parts are each deferred by a record: item 4c (`TODO:39`), the outcome-known log (`TODO:46-47`),
the release rule (`OWNER_RULING_next_work_20261126.txt:9-12`), item 7 (`TODO:42`).

## Fix-5 attack X1 and its fix in fix 6

- **X1 (s17b, pre-existing since fix 2).** `_close_torn_line` wrote and fsynced `"\n"`, then
  appended the marker as a second write. A stop between them left a terminated bad line no
  marker names, and the reader raised on every later read: all counted grades in the file,
  pins included, unreadable until a hand edit (`ATTACK_GRADING_FIX5_20261129.md:72-96`). It
  reported no wrong count; counted grading stopped. Same on the fix-4 `pool_contract.py`.
- **Fix 6.** One fsynced write: a newline only if the file lacks one, then one marker per torn
  line (`pool_contract.py:1130-1155`). The reader takes unnamed bad lines as torn when only bad
  lines and markers follow the first of them (`:1104-1112`); a bad line with any grade after it
  still raises (`:1121`, the fix-2 hand-edit rule).
- **Proof.** G60 cuts at every byte of the closing (266 states), then every byte of a
  re-closing (530 states): all clean, both hand-edit shapes refused. On the s17a code: 263 of 266
  not recovered (`fix6/dev/before_G60.txt`). Attack repros on fix 6: a5_r4 counted 2; a5_r1
  families A/B/C 37/43/32, 0 not clean (`fix6/dev/a5_r4_on_fix6.txt`, `a5_r1_on_fix6.txt`).
  Mutants M80-M82 KILLED (`mut13.txt`); M50-M52 KILLED (`mut12.txt`).
- **Trade-off, stated plainly.** A hand edit that appends one bad line at the very end, with only
  markers after it, is now taken as torn and named by a marker, not refused. A bad line before any
  grade is still refused (G44, G60). A grade in that tail is bad JSON, so it was never counted.
- Fix-5 attack test gaps 1-3 are closed by G60, G61, G62 (READY_FIX6 §2, §3).

## Fix-6 attack: 0 BREAK

Agent s17d, which did not write the code: `/home/michael/tfm_worktrees/sub/20261130-003059-s17d_fix6attack/docs/drafts/grading_v1/ATTACK_GRADING_FIX6_20261130.md`.

- Torn-line closer and reader: 17,906 crash states (cycle 1 cut at every byte; cycle 2's closing and grades cut at every byte with line 2 torn at 5 points; 800 random walks up to 6 crashes deep). 0 not clean. Control: the same sweep at 1/8 scale on the fix-5 `pool_contract.py` gave 195 not clean, all the X1 shape.
- Hand-edit probes H1-H6: no counted grade is hidden; a grade lost to a damaged line is graded again from the sealed ledger.
- 60 concurrent trials (3 processes each, 30 with a SIGKILL): the grade file passed the judge every time.
- Step 5 default on: single lightgbm, symlinked input, neural_net and compare-models (kept sidecar and 3 children) all record the given file; off writes nothing, children included. The sidecar equals `12751d0` except `data_context.training_input`, within main's own run-to-run noise.
- Test gaps (covered by hand in the attack, no gate yet): G60 does not cut the append after a re-closing or chains of more than 2 crashes; G59 does not check compare children's sidecars under off.
- Pre-existing, NEW, not this change (P1): `save_diagnostics` writes `.previous_diagnostics.json` in place with no lock or rename (main `12751d0` `chapter_13_diagnostics.py:909`). Concurrent Chapter 13 runs can leave it unreadable, and later cycles then fail until it is repaired. Counted grades were not lost. Cost: Chapter 13 diagnostics and triggers stop while it is broken, so a regime-change signal could be missed. Goes to the backlog; not fixed here.

## Step 5 default on (owner ruling 2026-11-29 21:00)

`OWNER_RULING_record_training_input_on_20261129.txt`: "Step 5 --record-training-input defaults
to ON (lead recommendation ...). off stays available and writes nothing." Built in fix 6:
`default='on'` (`meta_prediction_optimizer_anti_overfit.py:3455`); record written after the
fingerprint, so `fingerprint_hash` does not move (`:3596-3600`); compare-models passes on or off
to each child (`:315-316`). Effect at defaults: Step 6 W2 binds scored rows by file sha256, not
by count (G62: a same-count rescored file, 3,731 feature values changed, is refused; the same
sidecar without the key seals it as `survivor_count_only`). Tests whose expectation moved only for
this key or flag: `tests/test_item4_step2_reach.py:665-669`, `tests/test_ch14_diag_land_defaults.py:425-432, 481-494`,
`tests/test_step5_old_vmap_guard.py:964-982` (READY_FIX6 §3). CLAUDE.md rule 8: this ruling
moves an acceptance criterion; the tracked line is drafted in `TODO_UPDATE_DRAFT.md` beside this
file, for the lead to apply.

## Red items, stated plainly

1. **`test_prediction_generator.py` (root): rc 1, 19 passed / 12 failed.** The same 12 failures on
   pristine `12751d0` (`fix6/logs/root_pg_pristine.txt`; diff of the failure lines vs
   `root_pg.txt` is empty, rechecked by s17e). Cause in the log: the test calls `SurvivorScorer`
   methods that do not exist (`build_prediction_pool`, `calculate_survivor_overlap_ratio`,
   `root_pg.txt:48-57`). Red before fixes 4, 5 and 6 (READY_FIX4 §2; `fix5/logs/root_pg_before.txt`).
   This change does not cause or alter it. A TODO row is drafted.
2. **selfplay (`tests/test_selfplay_nn.py all`): 6 G-SIGINT gates red under the fix-6 test queue,
   green when started normally.** The queue starts jobs with `&` from non-interactive bash, which
   sets SIGINT to ignored in the child (`fix6/logs/sigprobe.txt`: `SigIgn 0000000001001007`).
   Pristine `12751d0` through the same queue: the same 6 fail (`selfplay_pristine_queue.txt`).
   Pristine started directly: 46/46 (`selfplay_pristine_ign.txt`). Fix 6 with SIGINT reset to
   default: 46/46 gates, 59/59 mutants, rc 0 (`selfplay3.txt`). Fix 4 and fix 5 runs (xargs) were
   46/46 (`fix4/c13_selfplay_nn_all.log`; READY_FIX5 §4).

## Proof evidence

All logs under `s17c:docs/drafts/grading_v1/fix6/logs/` (index `SUMMARY.txt`; table READY_FIX6 §4).

- Each suite in its own `git clone --shared` of `12751d0` plus the 11 files, own `TMPDIR` and
  `GRADING_SELFTEST_DIR`, at most 4 at once (`fix6/bin/sched.sh.txt`, `fix6/logs/sched.txt`).
  Which file copy each lane got: `lane_files_vs_final.txt` (35 lanes all final; 15 early lanes
  all final except `tests/test_ch14_diag_land_defaults.py`, read only by the landdef suites, which
  were rerun on the final copy).
- 46 suites counted: **45 green, 1 red (root_pg, pre-existing).** selfplay counted as selfplay3.
- Key results: gl_gates 62/62; mutants 85/85 KILLED in 14 groups; walk-forward self-test 108/108
  (`walkforward.txt`, 6237 s); item4 80/80; item4b 64/64; landdef_single2 87/87; landdef_compare2
  30/30; vmap 33; codegates all pass; step1 16/16; soak8 11/11.
- Main tree read only: `git status` and `optuna_studies/` listing unchanged
  (`fix6/dev/main_status_before.txt`, `fix6/dev/main_optuna_diff.txt` empty).
- Not run: `test_s95_gpu_detection.py` (imports no changed file), `test_subprocess_isolation_gpu.py`
  (needs a GPU). No GPU, rig or fleet run.
- Not done: a lead A/B fresh-copy proof on fix 6 (A = `12751d0` + set, B = `12751d0`).

## Landing list (sha256, vs `12751d0`; from READY_FIX6 §6, re-hashed 2026-11-30)

| File | vs 12751d0 | sha256 |
|---|---|---|
| `chapter_13_diagnostics.py` | modified | `ef06f9dbc21bf433e0a6e9105d3800f653d03587ff49feb5bfa17d238eb82aae` |
| `chapter_13_orchestrator.py` | modified | `896045e5a53be67b66c2ed125828a3645da85a3f44fcc07f38d2045b713d7989` |
| `meta_prediction_optimizer_anti_overfit.py` | modified | `3b1aec034102d043395bcb17f9b9b26a4d94d28a451f22a602e0fa231faee162` |
| `prediction_generator.py` | modified | `1a4510da6d822ef540b7bf8e7b9ee1c7ac899bdd723960553c260173c35e220a` |
| `tests/test_ch14_diag_land_defaults.py` | modified | `56b636f502c63a0214acc5b37bb3377ac6d9517c54d962943255f97f038154ee` |
| `tests/test_item4_step2_reach.py` | modified | `54acd3c4b9a21530bbb454dbf896ab4d31b9feeba2fde7e52b61dedce1157cdb` |
| `tests/test_step5_old_vmap_guard.py` | modified | `8cc5c429f7d986d0876f38b491b5472eaafa80d13f73a6f8c94209bf4cda6e1a` |
| `pool_contract.py` | new | `7631e17d973dc49682c96922aebd3022cd63440ada0c3cb50bf9e8d573d657e1` |
| `tests/test_grading_code_gates.py` | new | `18d6d4fdc097bea9809d0aa91b6956cb4522be59216f14f03c0b8b63565c86f8` |
| `tests/test_grading_link.py` | new | `3ad348c1955df99139f959291246d8c42c5ef6fa610689601a5131716e496284` |
| `utils/training_input.py` | new | `df24453f22fa66bf559ec5d267b33a54567fed8d0125dc16cd5d2f375695c026` |
| `docs/drafts/grading_v1/READY_GRADING_FIX6_20261129.md` | new | `f097ad22e202cbb6b9944d45e8c1aaada1870b9f75e30ef90b8fee8da5ee515b` |

Plus the evidence under `docs/drafts/grading_v1/` (194 files carried from s17a and `fix6/`), each
with its sha256 in READY_FIX6 §6.

## Questions

Q1. Do fixes 4-6 close your R1 Q1 LIVE objection: can any path still count a draw that should not
count, or count one (arm, draw) twice, through a torn ledger, receipt or grade file (G50, G57,
G60), two graders (G51), several arms (G52), or a seal made after durable publication or after
the outcome was known (G47-G49)?

Q2. With the Step 5 default now on by owner ruling, is parity acceptable as: Step 6 and Chapter 13
legacy outputs unchanged (G17-G19, G46), and the Step 5 default sidecar equal to `12751d0`'s except
`data_context.training_input` (G61)?

Q3. For Finding 3, is the binding sufficient for commit: Step 2 stamp = sidecar identity (G54),
scored file sha256 and rows = Step 5's recorded training input, now by default (G58, G59, G62),
label end by declared count, with history hashing left to item 4c before the first counted `on`
run?

Q4. Does anything block commit of this set, given that every live sealed grade stays
`ERROR_SEAL_UNPROVEN` until the outcome-known log has a writer, release is not built, and no lead
A/B fresh-copy proof has yet run on fix 6? Which of these, if any, must close before commit rather
than before the first counted run?

Q5. Is the X1 trade-off acceptable (a trailing bad line with only markers after it is taken as
torn and kept, not refused)?
