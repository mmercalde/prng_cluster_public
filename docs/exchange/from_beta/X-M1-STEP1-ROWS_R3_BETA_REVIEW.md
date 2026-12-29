# X-M1-STEP1-ROWS · R3 · Beta pre-commit review · 2026-12-29

## Prior record

I repeated Alpha's searches for load failures, missing stores, resume selection, preflight errors and R1_STEP_FAILED in the named programs, tests and exchange. I checked the owner log, AGENTS.md, CLAUDE.md:68–103, R1/R2, the cited resume and random-screen exchanges, s988a's attack, BACKLOG, TODO, Beta rulings, proposals, chapter audits and related docs for directory failures, damaged stores, KeyError, checkpoint binding and first-run setup. I did not search remote repositories, other hosts, live studies or run state.

- **ALREADY RECORDED** — R2 finding 2, owner log `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:8610,8715,8721–8727`, `AGENTS.md:228–234`. The R2 named lock reproduction now stops safely. See finding 1 for the missing first-run record.
- **CHANGES A RULING** — The 07:56 order supersedes the previous automatic skip of unreadable stores and my narrower R2 suggestion. A readable older study cannot justify passing over an indeterminate read. No further change proposed.
- **NEW** — Failure of the second directory read can still create a replacement. A nested KeyError can redirect the partition selector. A locked SELECT is reported as a commit failure.

## Material reviewed

Base and supplied clone HEAD `5c42f74b95810f49dd156a56b0b5e21cb4ad97af`. Main `6fabceee0e2235b9fcdede0fd3ed44939d4b838d` differs by three exchange files. Request SHA-256 `7c38bf1276546f26c26878832118936c5ddf27e74883ca9a0bf04130b97e2dc1`. Both package copies, supplied staged and working diffs, and my isolated diff matched `976d00c59acf34c7a3e12e2ed8c38e638ea87e479ae0009a56fdf92ac35446fd`. Applying the package to the base produced tree `0351dbae4f28864a30a987e332c28cbfb472e666`.

`git status --porcelain` at read, main then supplied clone

```text
?? docs/exchange/to_beta/X-M1-STEP1-ROWS_R3_ALPHA_REVIEW_REQUEST_unreadable_is_not_absent.md

A  tests/test_s935a_row_number_sessions.py
A  tests/test_s947a_row_identity.py
A  tests/test_s956a_session_refusal_order.py
M  tests/test_sequence_alignment_s909a.py
M  tests/test_step1_b123_published_trial_config.py
M  tests/test_step1_bayes_storage_path.py
M  tests/test_step1_random_screen.py
M  utils/sequence_alignment.py
M  utils/step1_sampler.py
M  window_optimizer.py
M  window_optimizer_bayesian.py
M  window_optimizer_integration_final.py
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Can a failed read still redirect a resume? | OBJECTION | LIVE — A single EIO during automatic discovery caused a serial run to complete a trial in a new study. |
| Q2 · Legitimate continuation and recovery | NO OBJECTION | — |
| Q3 · Does a skipped KeyError prove absence? | OBJECTION | THEORETICAL — A damaged direction redirected selection on the partition path, which requires the unused n_parallel > 1 configuration. |
| Q4 · Accurate diagnostics | OBJECTION | LIVE — On a locked serial checkpoint read the new refusal reported a commit failure even though the failed SQL was SELECT. |
| Q5 · Limitations, duplication and cost | SUGGESTION | — |

**Hold for Q1 and Q4.** The named resume kept its history and recovered on retry. The remaining serial replacement occurred with automatic selection, outside WATCHER's named-or-fresh choice.

Below B is `window_optimizer_bayesian.py`, I is `window_optimizer_integration_final.py`, S is `utils/step1_sampler.py` and T is `tests/test_s956a_session_refusal_order.py`. Anchors refer to the package or the installed libraries named below.

## Findings and answers

1. **Prior record omission · Q2.** B40 in `docs/TODO_CONSOLIDATED.md:461` and `docs/drafts/item6_v1/READY_S90D_RANDOM_SCREEN_20261204.md:135–137` record the missing-directory prerequisite. R1 request line 58 mentions it. R3's “no folder” case starts with an **empty existing directory** made by `tests/test_s935a_row_number_sessions.py:44–56` before T:237–248. I removed that empty fixture directory before automatic selection. It reached fresh creation and failed with “unable to open database file”, with zero stub calls (B:2279–2289,2478–2482,2493–2500). This is B40, no new R3 refusal. Rename the case to describe what it proves.

2. **Q1 · Both automatic paths discard a successful listing.** B:2279–2289 and I:3829–3839 call listdir, discard the names, then use glob. Python 3.10 glob scans again and swallows OSError (`/usr/lib/python3.10/glob.py:93–97,146–164`). T:172–183,203–210 faults listdir alone.

   I let listdir return the real names and raised EIO once from the following scandir of exactly `optuna_studies`. The serial listing contained `window_opt_1798567066.db`, with one COMPLETE trial. The run printed “No resumable study found”, created `window_opt_1798567068.db` and completed trial 0 there. Each file then held one COMPLETE trial (B:2443–2444,2478–2482,2493–2500). No checkpoint or registered search was involved. With the same fault the isolated partition selection block saw `window_opt_1.db` in listdir and created `window_opt_1798567069.db` with zero trials (I:3849–3863,3872–3890, `tests/test_step1_random_screen.py:1374–1410`). No worker ran.

   **Smallest correction for Q1 and Q5.** Use the names from the one checked listing, filter for `window_opt_*.db`, join the folder and retain the existing mtime sort. Keep confirmed folder absence distinct from other errors. The same operation serves both selectors. Test a successful listing followed by a failing second scan. A single-read implementation should resume the original study without needing that scan. Keep the first-read refusal test.

3. **Q3 · A nested KeyError is not a name lookup.** I made two temporary Optuna databases, each with its matching study and one COMPLETE trial. I changed only the newer study's `study_directions.direction` to `BROKEN`. The real loader raised LookupError caused by KeyError('BROKEN'). S:295–303 converted that cause to `KeyError: 'BROKEN'`. S:338–348 skipped it. Both the picker and the extracted route returned the older `window_opt_1`. Restoring the direction returned `window_opt_2`. Serial selection correctly refused this damage (B:2309–2314,2414–2421).

   Installed `optuna/study/study.py:85–90,1404–1407` resolves the name before fetching directions. See `optuna/storages/_rdb/storage.py:336–364`, `optuna/storages/_rdb/models.py:62–89,92–97` and `sqlalchemy/sql/sqltypes.py:1706–1719`. Both missing ID and missing name can raise the same KeyError. I found no serial redirection from a direct KeyError on a stable, present study. The post-load damaged trial test passed (T:216–234).

   Keep the original exception and the lookup stage for the decision. Only a confirmed missing name should allow the skip. Use the nested cause for display only. A focused control is the existing other-name case beside a malformed direction (`tests/test_step1_random_screen.py:1504–1506,1522–1530`). This partition issue holds nothing under `docs/TODO_CONSOLIDATED.md:1230` and `docs/BACKLOG.md:296–301`.

4. **Q4 · The outcome is right, the stated cause is wrong.** I took an exclusive SQLite lock at the session check during an exact checkpoint resume (T:36–47,156–169, B:2338, I:2269–2272). B:2270–2273,2420–2421 printed Optuna's “An exception is raised during the commit” and suggested invalid commit data. The chained OperationalError said “database is locked” and its statement was `SELECT … FROM studies WHERE studies.study_id = ?`. Installed `optuna/storages/_rdb/storage.py:75–78,88–95` supplies the generic text for errors inside the read as well. I:4534–4539 passes the outer text to the uncredited-record handler. Show the underlying driver reason when available, retaining the study, refusal and exception chain. The existing cause extraction at S:301–303 is useful for display.

   **Partition wording.** On a failed stat, S:288–293,327–331,341–344 says the store “exists”. I induced EIO on a known absent scratch path and received exactly that claim. Report that the path could not be checked. Scope “nothing was written” to the study, since the folder lock already records its holder (I:3550–3561, `utils/checkpoint_folder_lock.py:487–498`).

5. **Q2 · Recovery controls.** In finding 4 the study hash and checkpoint payload hashes were unchanged, the lock inode stayed the same and no extra stub call occurred. The healthy retry completed trial 1 in the same study with ordinals 1, 2 (T:29–32,66–71, B:2459–2476). An automatic identity mismatch refused at range start 1000 and resumed at the original start. A newer non-database blocked an older readable study without appending (B:2386–2397,2420–2421,2436–2444). Matching resumes, session refusal, missing named file, FAIL-only and PRUNED-only fallback, and interrupted recovery with and without a generation passed (T:50–96,139–146,186–213,237–248, `tests/test_s935a_row_number_sessions.py:140–155,250–259`). R1 limit 4 for old one-session studies remains (`docs/exchange/from_beta/X-M1-STEP1-ROWS_R2_BETA_REVIEW.md:64`).

   **Recorded empty-file behavior.** The claim in `ATTACK_s988a.md:60` that a zero-byte store stops both automatic routes is too broad. Serial automatic selection grew my empty file to 114,688 bytes, reported a missing record and opened fresh (B:2303–2314,2416–2419, installed `optuna/storages/_rdb/storage.py:234–240`). Schema initialization was recorded in `docs/exchange/from_beta/X-B123-SETTINGS_R5_BETA_REVIEW.md:101–103`. There was no study history in this fixture. The separate named case is recorded in `docs/exchange/to_beta/X-RANDOM-SCREEN_R2_ALPHA_CLOSING_NOTE.md:23–26`.

6. **Q5 · Operational cost.** The extra folder scan is avoidable and creates finding 2. I found no new wait or recovery service. An unreadable candidate can require intervention before automatic selection can continue. The stricter stop follows the owner's order. The serial CLI offers automatic selection (`window_optimizer.py:2224–2238`). WATCHER sets a named resume or fresh start and escalates explicit non-skippable failure (`agents/watcher_agent.py:3504–3523,2157–2184`). I verified retry by a new invocation only. I found no basis here to require a new retry policy or to claim a measured speed penalty.

## Verification

I activated `~/venvs/torch` and ran from an isolated checkout under `/tmp/beta-rows-r3.8bJWK4rG`, with both WATCHER halt variables and PYTHONPATH unset, local HOME, temporary files and caches, synthetic draws and the B123 stub (`tests/test_step1_b123_published_trial_config.py:123–140,185–203`). The s956a, s935a and s947a modules gave **56 passed, 1 skipped, 28 warnings**. The skip is the named case that does not enumerate the folder (T:191–192). I ran nine additional diagnostic cases, repeating the checkpoint lock to capture SQL. These include the failures above. All six supplied log hashes matched. I read the other suite results and ran `git diff --check HEAD` successfully.

The optional results export logged the B40 missing schema (`integration/sieve_integration.py:313–318`, `core/results_manager.py:138–142`). I inspected the synthetic databases and checkpoint files directly. Full export, WATCHER execution, real searches, partition workers, rigs, GPU behavior and hit rate were **UNAVAILABLE**.
