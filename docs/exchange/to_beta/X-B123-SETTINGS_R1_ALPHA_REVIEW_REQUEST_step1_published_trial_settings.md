# X-B123-SETTINGS R1 - Alpha review request: CODE review before commit (Step 1, what `optimal_window_config.json` says about the published survivors, row B123)

## Prior record

**Thread check.** No thread on this subject: `ls docs/exchange/to_beta docs/exchange/from_beta | grep -i -E 'B123|SETTINGS|STEP1'` lists only the STEP1-CREDIT-WAL, STEP1-RESUME, STEP1-SEARCH and STEP1-SEARCH-CODE threads, `X-PWC-BACKUP_R1..._pwc_step1` and `X-STEP2-WIRING_R1..._step2_settings...`. This thread is new; this is Round 1.

**Searches run** (worktree of main at `3f1d274`, 2026-12-10, `/bin/grep -rlE`; the first four repeated on main at `513224a` with `git grep -lE`, and the commits in between add no line on this subject in `docs/exchange/`), each over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*.md` (covers the requests), `docs/PROPOSAL_*.md`, `docs/CHAPTER_*.md`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`:
- `B123|U-38`: only the to-do list.
- `published_trials|step1_run_record|settings_study_problems`: no hit.
- `optimal_window_config`: 43 files. Matching lines read in the Beta and Alpha exchange files, the window-anchor ruling, the S172 proposal v1.4.4, the incremental-output proposal and the Chapter 1, 3, 5, 7 and 12 audits; the other hits (agent-framework proposals, Chapters 10 to 13) were seen by file name only.
- `latest_trial|best_trial_number`: the to-do list, the incremental-output proposal, the S172 proposal, Chapter 1 and its audit; seen by file name only.
- `B123|U-38|optimal_window_config` over `logs/e2e_session/OWNER_RULING_*.txt` (git-ignored, main tree); hits read.
- Agent records read: `READY_s205a.md`, `ATTACK5_s212a.md`, `READY_s219a.md` and `ATTACK6_s224a.md` in full; sections of `READY_s184a.md`, `READY_s190a.md`, `READY_s193b.md` and `ATTACK4_s198a.md`. `ATTACK2_s187b.md` and `ATTACK3_s192b.md` were read through those.

**Documents that decide or record the subject**

| Document | What it settles |
|---|---|
| `docs/TODO_CONSOLIDATED.md`, row B123 | The defect as measured in Run 3, the owner answers and the status notes |
| `logs/e2e_session/OWNER_RULING_open_questions_20261209.txt:16` (2026-12-09; `logs/` is git-ignored, so this file and the next are only in the main tree) | The file describes the trial whose survivors were published; the latest trial goes in a separate field |
| `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:18` (2026-12-10 07:47) | "#1 agreed": the file lists every trial that contributed survivors, and the top-level fields describe the newest |
| `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:30` (2026-12-10 08:57) | "Newest" means last published, not last run |
| `CLAUDE.md` section 1 rule 9 | Files are recorded and checked by sha256 |
| `docs/PROPOSAL_S172_RANGE_MINER_v1_4_4.md:304` (TB Q4) | Do not add `best_result`, `all_results` or `mod` to this file inside S172. This package adds none of them |
| `docs/TB_RULING_WINDOW_ANCHOR_PROPOSAL_V1_0.md:14`, `:40` | The window-anchor schema. Untouched here: `offset` keeps its name, as on main |
| `docs/exchange/from_beta/X-STEP1-RESUME_R3_BETA_REVIEW.md:75` | A test that lifts declared fields out by name can hide a nested field. Considered in the test change, see Q8 |

**Labels**

| Item | Label |
|---|---|
| Top-level fields describe the newest published trial; every contributor is listed; `latest_trial` is separate; newest = last published | ALREADY RECORDED (the three owner rulings above). Built here, not asked |
| One settings file per generation, its sha256 in a second file, and a run record on each trial that joins the survivor rows to their trial | NEW (how the rulings are carried out) |
| When the trial is not proven the settings are null and the entry says why (`unavailable`) | NEW (how the rulings are carried out) |
| Break 8 (time zones) and its repair | NEW (attack s212a, repaired by s219a, attacked by s224a) |
| The two rare cases in which wrong settings are still possible (open limits 2 and 6) | NEW as measured results (`ATTACK6_s224a.md` sections 1 and 3). Asked in Q9 |
| After a run that finds nothing, the WATCHER Step 1 context sees the earlier published trial's counts | ALREADY RECORDED as open (`READY_s184a.md`, open question 1). It follows from the 07:47 ruling. `agents/` is not changed here |

No CHANGES A RULING item. **Not searched:** the rig hosts, ser8 archives, the private repository, project files outside the repository, other agents' worktrees except s212a, s219a and s224a.

## Request

- **Review class:** BEFORE COMMIT. Step 1 code on the launch path that WATCHER runs.
- **Base commit:** `513224aeb29dd3936c10abd8e39a3c3ba4c0c27f` (current main). The package was built and attacked on `3f1d274`; the commits in between change only files under `docs/`, and the diff applies to both with the same result.
- **Where the work is:** `/home/michael/tfm_worktrees/b123-20261210` (the lead stages it there before the relay), with the package applied and uncommitted. Read it there. `git diff` shows the four changed files; the fifth, the new test file, is untracked. `docs/drafts/step1_b123_20261210/package_s219a.diff` holds all five. The main tree does not hold the work.
- **Files under review (sha256):**
  - `window_optimizer.py` `dd7c9f31ec4d046463b96a93cacd3d44249804ff2b35bfbab37e773016779fe3`
  - `window_optimizer_bayesian.py` `c2ea814c15bc932baa52003ba14fe6c4a62543a40b836d560cc901b8142bb339` (most of the change; the block that starts at `:328` and ends before `create_incremental_save_callback`)
  - `window_optimizer_integration_final.py` `8ea7426b118acf571c533900e2d2b9fcb1d8f8afc5cbe5454da9c58997f4e21a`
  - `tests/test_step1_random_screen.py` `308b096528b0f19a157208ed4f0ea7ec1351738310defcfaf984911ffc2c96cb`
  - `tests/test_step1_b123_published_trial_config.py` (new) `55e00b254e632f458d7e529c51f0538054b7c3a94d6a087e4b43a20a6b04632b`
  - `docs/drafts/step1_b123_20261210/package_s219a.diff` `2c270964b536777c9d5eeb803df91b38812f431ec6ea2b942fab8e6567e77610`
- **Records**, in `docs/drafts/step1_b123_20261210/`: `PACKAGE_B123_FINAL.md` (what it does, file list, open limits; it replaces `PACKAGE_s219a.md`), `READY_s219a.md` (the last code round), `READY_s205a.md` (limits), `ATTACK5_s212a.md`, and `ATTACK6_s224a.md` (the last attack).
- **Who wrote what:** builds by s184a, s190a, s193b, s205a and s219a; attacks by s187b, s192b, s198a, s212a and s224a, none of whom wrote the code. The last change (s219a, the break-8 repair, about ten lines) was attacked by s224a. No code changed after that attack.

**Why it exists.** Run 3 of 2026-12-08: after a run that found nothing, the file described that empty trial, while the published survivors came from an earlier trial with another window.

**Evidence, with its limits.** CPU only. The sieve is scripted in almost every test; one attack test group runs the real route code with the GPU calls stubbed. One clone per suite, on the files above:

| Suite | Result |
|---|---|
| `tests/test_step1_b123_published_trial_config.py` | 101 passed |
| `attack2_restated_s190a.py`, `attack3_s192b.py`, `attack4_s198a.py`, `attack5_s212a.py` | 33, 46, 60 and 66 passed |
| `attack2_s187b.py` (the original) | 28 passed, 5 failed. The same five as in round 2; each contradicts an owner ruling or the brief (`READY_s190a.md`, "The attack's reproducers") |
| `tests/test_step1_random_screen.py` | gates 24/24, mutants 70/70 |
| `attack6_s224a.py` | 88 passed, 3 errors in the clean-up (the attack's own fixture, not the package). A pass here does not always mean "right": some tests print what the file records |
| `attack6b_s224a.py` | 5 passed |

**The sixth attack (`ATTACK6_s224a.md`), on the break-8 repair:**
- **Break 8 is closed for the zones tried** (section 2): 21 pairs of time zones after a kill, always `unavailable`; the same 21 pairs after a good run with a lost settings file, always the right trial. Three cases of one study with trials from two zones, and four cases in zones that are in summer time now, were also right.
- **No false refusals** (section 4): six sets of 30 ordinary runs without a kill gave 0 `unavailable` and 0 wrong entries. All settings files were kept, so these runs never needed the studies.
- **Two rare cases can still give wrong settings** (sections 1 and 3): open limits 2 and 6 below, and Q9.
- **Mutants** (section 5): nine mutants of the changed lines. The attack's tests catch 9 of 9. The build's own tests catch 4 of 9. The five that survive there (Z1, Z2, Z3, Z5, Z7) are gaps in the tests; the code is right in all five cases. Four small tests would close the gaps; they are not written.

The suites `tests/test_step1_search_record_stage1.py`, `tests/test_step1_credit_wal.py`, `tests/test_step1_screen.py` and `tests/test_step1_bayes_storage_path.py` last passed on the s205a code and were not rerun for the break-8 repair. The repository's full list runs after this review and before the owner lands. Nothing at Step 1 is graded, and nothing here measures pool hit rate.

## Open limits, stated plainly

**Limits 2, 4 and 6 can give wrong settings.** In limits 2 and 6 that always needs a **look-alike**: another finished trial with the same row number, window, seed range and survivor counts. The survivor rows themselves are not changed by any limit here.

1. **A run that died in trial 0 can block a good trial's recovery** (called "limit 6" in `ATTACK5_s212a.md`). A warm start puts the same window in trial 0 of every fresh study. If run 1 dies in trial 0, run 2 finishes trial 0 and is then killed, and run 3 finishes run 2 from its checkpoint, the good trial reads `unavailable`, although no file was lost. The result is only ever `unavailable`, never wrong settings. In the real studies on VM101, 9 of 58 unfinished trials have the same row number and window as a finished trial in another study. That is an upper bound.
2. **A clock that is set back gives wrong settings without a warning when a look-alike exists.** Both ways were run, with changed stored times and not a real clock change (`ATTACK6_s224a.md` section 3):
   - After a kill: the clock goes back past the killed trial's start, between that start and the publication. The wrong settings go into the settings file.
   - Without a kill: the clock goes back between the trial and its publication, and the settings file is later lost. The wrong settings then come from the study.
   - A summer-time or winter-time change during a trial never gave wrong settings. The only loss is `unavailable`.
3. **A trial killed after its rows reached the checkpoint** and before it was marked finished stays `unavailable`.
4. **A deleted study cannot be noticed.** Another trial with the same row number, window, seed range and counts would then be taken without a warning.
5. **One unreadable file in `optuna_studies/` blocks every lookup** in the studies until it is repaired. Entries with a good settings file are not affected.
6. **Damaged run records.** A malformed record, for example one whose UTC offset is missing or damaged, is skipped and named, but it raises no doubt. If a look-alike exists, **the look-alike's settings can be recorded, with a warning** that names the malformed trial (`settings_study_problems`). Run with seven forms of a bad offset (`ATTACK6_s224a.md` section 1):
   - The malformed trial's run was killed: the wrong settings go into the settings file.
   - The run was good but its settings file is lost: the wrong settings come from the study.
   - None of the 124 real studies on VM101 holds a run record today, and no landed code ever wrote one.
   - Damage inside the counts is passed over without a warning. By reading of `_b123_fits`, not run: the damaged trial then no longer fits, so a look-alike's settings would be recorded without a warning.
7. **Run 3's own generation** has no settings file and no matching study, so its entry reads `unavailable`.
8. **The sha256 detects damage, not forgery:** someone who rewrites both files is not detected.
9. **Left for later:** a console line when an entry is left out; the lookup cost, which grows with the number of studies; a label saying that the `best_*` fields and the confidence are about this run; the WATCHER context after an empty run; the writer reading the whole generation chain.

Not run: a real sieve, miner or GPU, `--n-parallel` above 1, a real power loss, a real clock change.

## Questions

Allowed answers: `NO OBJECTION` / `OBJECTION` (with `LIVE` or `THEORETICAL` and one sentence) / `SUGGESTION` / `NEEDS EVIDENCE`.

Unless another file is named, line numbers are in `window_optimizer_bayesian.py`.

**Q1. Which trial found which rows.** `_b123_row_groups` (`:426-481`) walks the generation chain and gives each row to the oldest generation that already held its seed with the same score. It then groups by row number and window. Can a row be given to the wrong generation, or can two trials fall into one group, in a chain that `utils/run_finalizer.py` really writes?

**Q2. Another trial's settings are never recorded as the truth.** The match is made in `_b123_fits` (`:500-522`), `_B123Studies._matches` (`:653-674`) and `settings` (`:676-698`), and used by the writer (`:535-571`). Apart from limits 2, 4 and 6 above, is there a realistic Step 1 sequence (fresh run, resume, kill, checkpoint finished under another study) in which an entry carries the wrong thresholds, sessions or trial number without a warning?

**Q3. The break-8 repair, attacked by s224a and held in every time zone tried.** Each run record now stores the UTC offset of the process that ran the trial (`:365-366`). `_b123_utc` (`:492-497`) uses that offset and no longer the reader's time zone. A record without the offset counts as malformed. Is this right for start and end times, and for a study whose trials ran under different time zones?

**Q4. A publication is never harmed.** The settings file is written directly after the publication, and an error there is only printed (`window_optimizer_integration_final.py:2775-2788`, call at `:4187-4188`). Reading is guarded in `window_optimizer.py:1190-1210`. Two new writes to the study surround each trial's sieve (`window_optimizer_integration_final.py:3774-3785`, `:3801-3804`). Can any of this fail a run that would have succeeded on main, change a survivor row, or leave a half-written settings file that is believed?

**Q5. The counts that join a trial to its rows.** `step1_mode_counts` (`:374-383`) takes them from the rows the trial appended, rounded to float32 as the generation stores them. The caller keeps hold of the row list, because a flush replaces it. Does this hold on all routes (legacy, persistent workers, ZMQ, RANGE-MINER)?

**Q6. Open limit 1: land as it is?** Alpha's position: it does not block the landing. It errs on the safe side, the survivors and their counts stay right, and it only bites when a trial has to be looked up. A later change could accept the settings when every candidate trial has the same ones. Is limit 1, or any other limit listed above except 2 and 6 (those are Q9), `LIVE` in the sense of a wrong result?

**Q7. Readers of the file.** The table in `READY_s184a.md` ("Readers of `optimal_window_config.json`") says that no Step 2 to 6 reader uses a field whose meaning changed. WATCHER decides on Step 1 by file check (`agent_manifests/window_optimizer.json:300`, `agents/watcher_agent.py:1378-1437`). Its Step 1 context (`agents/contexts/window_optimizer_context.py:80-99`) will show the earlier published trial's counts after a run that found nothing. By reading, that does not change WATCHER's decision today. Is there a reader we missed, or a path on which the context does decide?

**Q8. The changed test does not weaken its gate.** `tests/test_step1_random_screen.py` compares this file byte for byte with main's. It now lifts out seven named top-level fields, and only when the file's text is exactly the JSON dump of its content (`:1916-1941`). It then checks their values (`_dres_b123`, `:2022`). Would a wrong build now pass?

**Q9. May the two rare cases land as stated limits?** They are open limit 2 (clock set back: wrong settings without a warning) and open limit 6 (missing or damaged offset: wrong settings with a warning). Each needs a look-alike trial. Alpha's position: yes. Main today describes the wrong trial without any such event, as Run 3 showed. A later change could let a malformed record that otherwise fits count as a doubt, so that the entry reads `unavailable`; the clock case has no repair proposed yet.

## Not asked

- What the file should describe and what "newest" means: the owner decided both.
- The WATCHER context (`agents/`): another lane, recorded as open.
