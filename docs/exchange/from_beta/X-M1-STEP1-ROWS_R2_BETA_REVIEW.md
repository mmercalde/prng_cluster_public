# X-M1-STEP1-ROWS · R2 · Beta pre-commit review · 2026-12-29

## Prior record

I repeated Alpha's four searches in the catalog, Beta rulings, proposals, chapters, TODO, backlog, leads and exchange. I also searched the wider docs and local owner record for D6.2, B166, study ownership, locked or unreadable stores, fresh fallback, session offers, missing arrays and read errors. I read the relevant parts of READY_s956a, ATTACK_s966a and `CLAUDE.md:68–103`. I did not search remote repositories, rigs, live studies or run folders.

- **ALREADY RECORDED** — Owner direction in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:8511,8571–8575,8592,8610–8613,8715`. Preserve recovery, check compatibility before changing study state and distinguish failed reads from absence. See finding 1 for the governing records missing from the request.
- **ALREADY RECORDED** — R1 findings 2–5 and 7–9, R1 request lines 39–45 and R2 request lines 39–44. This includes the old one-session study limit. The earlier mixed-study rule is in `docs/exchange/to_beta/X-STEP1-RESUME_R2_ALPHA_REPLY.md:78–87`.
- **NEW** — A lock during the new session read redirected an explicit resume to another study after the earlier preflight succeeded. **CHANGES A RULING** — none proposed.

## Material reviewed

Main and review clone HEAD `00aef4d513c8992a1b1a7d7a05706c7c9f6398a8`. Request SHA-256 `b4c85b22ac3d6af660be018dd041d91ca31aa0478d4bc46005a164cd99d175ae`. The supplied patch, staged and working diffs in `/mnt/scratch/beta_copies/rows-r3-20261229`, and my isolated test diff against HEAD matched SHA-256 `89d07525488c448c911c056ecad7a005ebbc45ad4bb98c73e741a671aa71b36f`. Applying it in isolation produced tree `941a2ef836341bc104835cb891adf71a58dd0894`.

`git status --porcelain` at read, main then supplied clone

```text
?? docs/exchange/to_beta/X-M1-STEP1-ROWS_R2_ALPHA_REVIEW_REQUEST_asked_where_the_study_is_chosen.md

A  tests/test_s935a_row_number_sessions.py
A  tests/test_s947a_row_identity.py
A  tests/test_s956a_session_refusal_order.py
M  tests/test_sequence_alignment_s909a.py
M  tests/test_step1_b123_published_trial_config.py
M  tests/test_step1_random_screen.py
M  utils/sequence_alignment.py
M  window_optimizer.py
M  window_optimizer_bayesian.py
M  window_optimizer_integration_final.py
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Writes before a session refusal | NO OBJECTION | — |
| Q2 · Recovery and autonomy | OBJECTION | LIVE — A transient SQLite lock during the new session check caused a named resume to complete a trial in a different study. |
| Q3 · Same rows and floor | NO OBJECTION | — |
| Q4 · Failed generation lookup | NO OBJECTION | — |
| Q5 · Scope, reuse and cost | SUGGESTION | — |

**Both R1 LIVE objections are closed on the serial path. Hold for Q2.** A known mismatch is handled correctly. A failed compatibility read can still turn a named continuation into a fresh run.

Below, B is `window_optimizer_bayesian.py`, I is `window_optimizer_integration_final.py`, W is `window_optimizer.py` and A is `utils/sequence_alignment.py`. Line numbers refer to the package unless marked otherwise.

## Findings and answers

1. **Prior record omissions.** The lock-holder write is required by B166 (`docs/TODO_CONSOLIDATED.md:584`, `docs/exchange/to_beta/X-B123-SETTINGS_R5_ALPHA_REVIEW_REQUEST_d4_checkpoint_folder_lock.md:109–114`). The named unreadable-store expectation and earlier preflight result appear in `docs/exchange/to_beta/X-STEP1-RESUME_R1_ALPHA_REVIEW_REQUEST_code_before_commit.md:170` and `docs/exchange/to_beta/X-RANDOM-SCREEN_R2_ALPHA_CLOSING_NOTE.md:23–26`. The latter covers an already unreadable store. Finding 2 concerns a later read. The ownership and loaded-study rules are in `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:250–257` and `docs/CLAUDE_CODE_INSTRUCTIONS_S172_D6_2_BOUNDED_REPAIR.md:74–91,128–142`.

2. **Q2 · Named resume changed destination on a read failure.** I ran one synthetic midday trial, then named the same study with the same dataset, range and offer, without a checkpoint or registered search. The budget preflight reported one COMPLETE trial. I wrapped only the call to the real `_session_options_conflict` at selection, took `BEGIN EXCLUSIVE` on the temporary study from a second SQLite connection and released it in `finally`. Optuna raised `StorageInternalError` caused by `sqlite3.OperationalError: database is locked` on SELECT. The run printed “Could not load” and “No resumable study found”, then completed trial 0 in `window_opt_1798557935`. The requested `window_opt_1798557933` still had only trial 0. The stub ran twice across the two invocations. A one-shot attribute read error gave the same result.

   The earlier reads succeeded (I:2051–2058,2084–2088,2225–2229). The new read at B:2321–2322, I:2266–2273 is inside B:2294–2298,2398–2401. The broad handler predates R2 (base B:2368–2371,2393–2394). It lets the new failure reach fresh creation at B:2423–2424,2458–2462,2472–2480. Separately, injecting one EIO into the candidate stat at B:2283 produced “Study DB not found” and a fresh trial. This second route is inherited. Neither observation requires a missing database.

   **Smallest correction.** Distinguish confirmed absence from a failed lookup at selection. Surface an indeterminate named read through the existing preflight error with the study and cause. For automatic selection, retain the failure if no eligible study can be read so that an error alone cannot justify starting fresh. Keep the existing behavior for a verified session mismatch and a successfully read study with zero COMPLETE trials. Exercise a failed read after preflight, zero new trials or studies, then a healthy retry on the original study. No new wait or recovery mechanism is needed.

   **Scope.** D6.2 separately bars fresh fallback with a checkpoint (B:2439–2450). WATCHER names an explicit study and otherwise requests fresh (`agents/watcher_agent.py:3504–3523`). A bound search checks ownership again at chunk open (I:2469–2476, `utils/step1_search_ledger.py:872–883,901–915`). I therefore expect an ownership refusal there. I did not demonstrate a wrong credited WATCHER chunk.

3. **Q1 · What changes on a known mismatch.** The named refusal now precedes the deferred resume write, mixed mark and optimization (B:2350–2361,2398–2399,2452–2456,2509–2521,2643–2645, I:4211–4213,4496–4499). Both R1 reproductions and their matching controls passed (`tests/test_s956a_session_refusal_order.py:50–96`). On an interrupted modern label I also compared the database and both checkpoint files by hash. All were unchanged, the label still selected the same run, and no new stub call occurred.

   **One literal write remains.** The same `checkpoint.lock` inode received a new holder record before recovery (I:1232–1239, `utils/checkpoint_folder_lock.py:487–498`). I saw its hash change. The package test compares that file by inode only (`tests/test_s956a_session_refusal_order.py:29–32`). Keep the lock. The exception handler also attempts an uncredited ledger entry (I:4528–4535,2508–2527). Neither changes resume eligibility. For pre-B160 checkpoints, limit 1 also includes installation of a repaired pair when recovery requests it, alongside provenance (I:1250–1252,1267–1283, READY_s956a.md:68–71).

4. **Q2 · Recovery controls and the known upgrade limit.** A named next-range run at 1000 continued the same study with ordinals 1, 2 and two COMPLETE trials. The expected mixed mark appeared (B:201–211,2509–2521). Automatic selection skipped a newer incompatible study and resumed an older compatible one. Existing identity refusals still take precedence if none qualifies (B:2370–2385,2411–2424). Crash recovery with and without a generation, two-session untagged reuse, and FAIL-only and PRUNED-only fresh fallback passed (`tests/test_s935a_row_number_sessions.py:140–155,250–259`, `tests/test_s956a_session_refusal_order.py:139–146`).

   **Yes, there is a resume the base accepts.** I created an untagged midday-only study and modern labelled checkpoint in a separate base clone, removed the synthetic completion marker to model interruption, and held the harness repository identity constant. R2 refused all sets versus [1, 1] with zero stub calls. The database and checkpoint payload hashes and label selection stayed unchanged. The base then resumed that very checkpoint at ordinal 2. This is R1 limit 4 (base `tests/test_step1_b123_published_trial_config.py:110–117,194–203,219–229`, package W:174–189,1050–1054, I:2266–2276). A fresh study cannot continue that checkpoint. The compatibility rule was already in R1. I found no additional rejection of a readable, matching serial study.

5. **Q3 · Equal results for valid inputs.** The forward result is independent of the reverse threshold. Once all reverse counts match, every later selection would retain each count (A:298–312,407–419, R1 A:410–415). The one-match and no-match cases passed (`tests/test_s947a_row_identity.py:154–163`). The ambiguity message now names sessions (A:385–392).

   The selective loader hashes the sidecar and whole NPZ and takes the same maximum from the same ordinal array (B:636–655,730–733, R1 B:724–733). I verified agreement on a published fixture. **Failure behavior is narrower.** In a deliberately malformed, rehashed archive missing only `score`, the full loader raised KeyError and the selective floor returned 1. The finalizer's array check rejected it (`utils/run_finalizer.py:979–1001,1360`). This was a synthetic contract violation. Ordinary byte damage still fails the hash check. No evidence of different rows or floors on a valid publication.

6. **Q4 · Generation lookup.** Only FileNotFoundError from the initial lstat takes the absence branch. A present empty ordinal array also yields zero by design (B:724–737). I verified zero on a fresh root, refusal on EIO, EACCES, ENOTDIR, ELOOP, ESTALE and a dangling pointer, and the package's healthy retry at ordinal 2 (`tests/test_s935a_row_number_sessions.py:158–188`). A later validation or file read failure is outside that inner catch (`utils/run_finalizer.py:1121–1131,1146–1159`). The separate study lookup in finding 2 does not use this rule.

7. **Q5 · Reuse and cost.** One predicate serves both selection and first-trial tagging (I:2266–2289,2456–2461). The test supplies the real check and a neutral tag (`tests/test_step1_random_screen.py:1391–1402`). I found no experiment-specific pin, new numbering system or added serialization. The floor still reads the full archive for SHA-256. The remaining avoidable cost is building a list of every earlier trial even when the tag already matches, followed by another trial scan for COMPLETE (I:2269–2273, B:2350–2353). Return on equal tags before fetching trials and reuse the count at selection where practical. No production timing claim. The existing partition-store and singleton limits remain as recorded in R1 and R2 request line 42.

## Verification

I activated `~/venvs/torch`, ran only from isolated package and base copies under `/tmp/beta-rows-r2.nxI8mqbP`, removed both WATCHER halt variables and PYTHONPATH, and isolated HOME, caches, temporary data, databases and exports. I used made-up draws and the B123 stub (`tests/test_step1_b123_published_trial_config.py:123–141,185–203`). The three s935a, s947a and s956a modules gave **47 passed, 28 warnings**. Seven additional diagnostic cases and the three-process base/package/base comparison ran. The diagnostic cases include reproductions of failures. All 17 listed log hashes matched and `git diff --check HEAD` passed. Other suite results are Alpha's evidence.

The optional results export logged missing `schemas/field_mappings.json` in isolation (`integration/sieve_integration.py:313–318`, `core/results_manager.py:112–115,138–144`). I checked study and checkpoint state directly. Full export, WATCHER execution, real searches, workers, rigs, GPU behavior and hit rate were **UNAVAILABLE** in this review.
