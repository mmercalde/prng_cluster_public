# ATTACK s582a on B161, sealed write-back (Claude build s577a)

Base: 9f3db39d86c9fb0d4250f2431c773d5e0c65ec4f (`git rev-parse HEAD` first: equal). Package: `package_b161.diff`, sha256 `5ab7ce2e...`.
Attacker: a Claude agent that wrote none of it, on the Kamrui, CPU only, 2026-12-22. Nothing here measures hit rate.
Proof and scratch folder: `~/s582a_scratch/`.

**Result: no BREAK. The switched-off path is identical to BASE, every suite count equals READY, and 32 of 32 mutants are killed. One gap (F1, credit to the wrong study) is reproduced and must be closed before the switch goes on.**

## Prior record

**Searches run** (worktree at BASE). Scope S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` (`docs/TB_RULING_*` covers `TB_RULING_REQUEST_*`).
Command: `/bin/grep -rl -- "<term>" S`. Files found: `B161` 1 (the to-do list), `step1_generation` 0, `sealed_write_back` 0,
`step1_sealed_grade` 0, `rows_skipped` 0, `membership_hit` 4 (grading-link and scraper reviews), `study_name` 34 (none opened).
Also `/bin/grep -rn "B203\|B204" docs/*.md`: 0.

**Documents read:** rows B161, B179, B180, B195, B150, B166 of `docs/TODO_CONSOLIDATED.md`;
`docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:259-269`; the inputs folder (build brief, READY, `OWNER_POINTS.md`,
`PRIOR_RECORD_b161.md` sections 1 to 6 in part, `RULING_1858.txt`); B179's build brief sections 2 to 4.

| Item | Label |
|---|---|
| F1, credit to a trial of another study | ALREADY RECORDED as an unproven risk (READY "For the owner" 1). The reproduction is NEW |
| F2, null `membership_hit` stored as 0 | NEW |
| F3, empty database made in the working folder | NEW |
| F4, F5, F6 (nits) | NEW |
| Limits L1 to L10 | ALREADY RECORDED (build brief, READY) |
| Rows B203 and B204 are not on the to-do list at BASE | NEW |
| Anything that changes a ruling | none |

**Not searched:** the owner's ruling file itself (RF lines are cited from the inputs), VM101, SER8, the private repository, the
lead's board, Codex's and Gemini's inboxes.

## Findings

| # | Kind | What | Where |
|---|---|---|---|
| F1 | GAP, decide before switch-on | A sealed grade can be written for a trial that did not find the rows | `database_system.py:593-596` |
| F2 | NIT | A `GRADED_HIT` whose `membership_hit` is null is stored as `membership_hit` 0 | `database_system.py:581` |
| F3 | GAP, only with the switch on | Started outside the repo root, the write-back creates an empty `prng_analysis.db` there and skips everyone | `chapter_13_orchestrator.py:370` |
| F4 | NIT | Step 6 binds a contributor with a negative trial number; the write-back then refuses the whole record | `prediction_generator.py:1631`, `chapter_13_orchestrator.py:143` |
| F5 | NIT | A field that is the literal text "absent" is logged as "sealed before B161" | `chapter_13_orchestrator.py:124` |
| F6 | NIT | A newline in `published_generation_error` splits the `[B161]` log line in two | `prediction_generator.py:1659` |

**F1 in full.** READY's point 1 is real. `test_f1_no_credit_to_another_studys_trial[0]` uses the real Step 1 route of the B123 suite with
a checkpoint in the format from before B160:
1. Study S0 runs trials 0 and 1. Trial 1 finds 8 rows. They are checkpointed and not published.
2. Study S1 has one trial. It resumes S0's checkpoint. Its own next trial is also number 1, and finds nothing.
3. The published generation lists S0's trial 1 with its 8 rows, under this run's id.
4. The history has a verified row for (this run, 1). It is S1's trial 1, with window 20. The rows came from window 12.
5. The write-back writes one row: (this run, trial 1, `study_name` S0, 8 rows). The trial it is tied to is S1's.

So anything that later joins on (run id, trial number), such as row B180, credits window 20 with rows that window 12 found.
When S1's trial 1 also finds rows (`[5]`), S1's entry is listed first and is written, and S0's 8 rows are skipped as
`same_run_and_trial_listed_twice`. That outcome is right, but for the wrong reason.
B160 refuses this resume for checkpoints in the new format, so only old checkpoints reach it. The written row does keep the right `study_name`,
so a wrong row can be found later. The fix is one condition: `AND study_name=?` in the look-up, with its own skip reason.

## P1 to P12

| Point | Verdict | Evidence |
|---|---|---|
| P1 | HOLDS | The same object on both `--seal-k` records and on abstentions, no setting (`test_p1_p11...`, six cases; g1) |
| P2 | HOLDS | Upper case on either or both sides, 63 characters on both, and a digest only outside `data_context.step2`: all `none`. The self-comparison mutant W1b is killed |
| P3 | HOLDS | `none`, "no Step 2 binding"; exit code, records and pool equal BASE's |
| P4 | HOLDS | `none`; `model_sidecar_sha256` null, so no sidecar was read for B161 (g4); all else equals BASE |
| P5 (i) | HOLDS | Only `run_id` is added (g24). A sidecar with `run_id` missing, null, empty or a number raises on BASE too, with the same text. `x` and `step1_java_lcg_0` raise on neither. No Step 1 config write newly fails |
| P6 | HOLDS | `step1_trial_history` is identical before and after; no UPDATE or DELETE on the new table |
| P7 | HOLDS | Not written: a rerun and `counted_due` that is not new (g13), another arm (g12), a counted grade from a back-fill (`test_p7_...`) |
| P8 | HOLDS, wider than its text | With another result: first stands, both logged (g14). With the **same** result on a later version: also nothing written, also logged as "an earlier grade ... stands". P8 speaks only of "another result". The behaviour fits "the first write stands"; the log line prints both, so it does not mislead |
| P9 | HOLDS, but see F1 | All five untied cases of g16, `run_id_verified=0` and the duplicate among them. A negative trial number refuses the whole record instead (F4) |
| P10 | HOLDS | Flag and keyword work; `--help` lists it (g23); `git diff agents/` is empty |
| P11 | HOLDS | Top-level key; `config_id` equals BASE's in six cases; an edited field gives `ERROR_MALFORMED` (g19) |
| P12 | Not testable | A Claude agent built it (READY) |

## Production files

**`prediction_generator.py`: HOLDS.**
- One read of the config (g6) and one parse of the sidecar (g7). The second sidecar read is still there (`:1595`). Swapping the file between
  the two changes `w2_input.sidecar_sha256` and not the field. One record can then hold two different sidecar hashes. BASE had the same second read.
- Encoding: five sidecars (non-ASCII, Latin-1, byte-order mark, CRLF, a bare CR in a string) under `C.UTF-8`, `C`, and `C` with Python's
  UTF-8 mode off: NEW and BASE gave the same result or the same error in all 15.
- `reason` can hold up to 200 characters of any exception text from Step 1. That can include absolute paths and generation ids.
  Long, multi-line, lone-surrogate, object and empty values never stop the seal.
- `json.load` calls: 3 at BASE and 3 now (ENC red, unchanged).

**`chapter_13_diagnostics.py`: HOLDS.**
- The record carried is the graded one, by line and digest. When the ledger changes after grading, nothing is written (g25, and my moved-line test).
- With the switch on, `due_record_*` keys reach three files: `post_draw_diagnostics.json`, its copy in `diagnostics_history/`, and
  `.previous_diagnostics.json`. With `--result-json` they also reach that file (`build_once_result` copies the block; read, not run).
  The LLM prompt is built from named keys and does not get them.

**`chapter_13_orchestrator.py`: HOLDS, with F3 and F5.**
- F3 measured: the empty database is made, and every contributor is skipped as `no_verified_trial_history_row`.
- A writer that raises, and a locked database, end in one logged skip. Outcome and triggers equal a cycle with the switch off.
  A locked database holds the cycle about 5 seconds, and that grade is never written back later (L9).

**`database_system.py`: HOLDS, with F1 and F2.**
- Two first writers (g21) and a reader during a write lock (g20) are right.
- F2 is not reachable today: `pool_contract.py:1307` always sets a true or false value on a graded record. A missing key writes nothing.
- Stated: `written_at` is local time with no zone (`:647`). `with sqlite3.connect(...)` commits but does not close the connection,
  as in the methods beside it.

**`window_optimizer_bayesian.py`: HOLDS.** One line, see P5.

Every hunk of the diff ties to W1 to W6 or to the new test file. None is left over.

## Default off

HOLDS. For a hit and a near miss, a full cycle on BASE's two Chapter 13 files, on NEW with no keyword, and on NEW with `off` wrote the same
files with the same bytes, apart from timestamps and `duration_seconds`. `s140b` and the log line are equal and `database_system` is never
imported (g9; G53 green, unedited). `on` with `legacy`, and `ON`, `True`, `1`, an empty text and `None`, are refused at construction.

## A record whose two values disagree

- **Seal:** `none`, both digests in `reason`, no generation fields, empty contributors, one log line and one stderr line (g2). Exit code,
  the rest of the record and the pool equal BASE's.
- **Write-back:** a hand-made `bound` field with two different digests, sealed again, is refused as malformed. No row.
- **Self-consistent but wrong:** a `bound` field whose digests agree with each other and with nothing Step 6 read **is written** (3 rows).
  Nothing stops it. The record holds `upstream_config_sha256`, but the write-back does not check it against anything. Only Step 6 makes this
  field, and credit still needs verified trial rows. With the switch off it does not matter. With it on, it takes a hand-made seal with a receipt.

## Suites

One test file at a time, each inside one 4 GB limit, each started above 6144 MB available. Long files were split into parts inside that one limit.

| Suite | BASE | NEW | READY |
|---|---|---|---|
| `test_b161_sealed_write_back.py` | 41 failed, 2 passed | 43 passed | same |
| `test_grading_link.py` | 61 passed, red G61 | 61 passed, red G61, same assertion; G53 green | same |
| `test_grading_code_gates.py` | all pass, all mutants killed | the same | same |
| `test_c13_audit_result_g.py` | 10 passed | 10 passed | same |
| `test_b160_step1_run_identity.py` | 20 passed | 20 passed | same |
| `attack_s386a`, `s388a`, `s390a` | 6, 10, 6 passed | 6, 10, 6 passed | same |
| `test_seal_damaged_b133.py` | 56/56 | 56/56 | same |
| `test_lost_receipt_b193.py` | 14/14 | 14/14 | same |
| `test_b183_ledger_header.py` | 18 passed | 18 passed | same |
| `test_hash_policy_b1_b6.py` | 11 of 12, red ENC | 11 of 12, red ENC, same assertion | same |
| `test_step1_b123_published_trial_config.py` | 530 passed | 530 passed | same |
| `--mutants` | | 32 of 32 killed, clean control first for each gate | same |
| `tests_s582a.py` | | 59 passed, 2 strict expected failures (F1, F2) | |

One harness mistake of mine, corrected: in a first split run of `test_grading_link.py` on NEW, two parts shared a fixture folder and six gates
crashed with `FileExistsError`. The unsplit run before it and the corrected split run both gave 61 passed, red G61.
No command was killed at the memory limit. The highest peak measured was 2003 MB (my probes, three parts side by side).

Not run, as told: `tests/test_hash_fields_b7_b9_b10_b11.py`. It has **no result on NEW** and needs the lead's proof on VM101.

## Files shared with other packages

My inputs folder holds no other package. I read three package files the lead has elsewhere on this machine, without changing them. The lead should confirm they are the current ones.

| File | Other open package | Result |
|---|---|---|
| `prediction_generator.py` | B150 (`~/b150_clean_inputs/package_b150_with_s551a.diff`) | Applies in either order. Its hunks are at `:682`, `:716`, `:1160`; B161 has none there. B161's 43 tests pass with both applied |
| `window_optimizer_bayesian.py` | B166 / d4 (`~/d4_chk_inputs/d4_landing_prep_20261222/package_d4_land.diff`) | Applies in either order (W6 moves 34 lines). d4 does not touch `describe_published_generation`. B161's 43 tests pass with both applied |
| `chapter_13_diagnostics.py` | Row B195, not built | It will edit the printed text in the same function, `load_sealed_grading` |
| `chapter_13_orchestrator.py`, `database_system.py` | none found | |
| `pool_contract.py` | B179, not built (three Codex stop notes, no diff) | B161 does not edit it |

**B179.** I could not run both together, because there is no package. Instead I recorded every record the B161 gates grade: 43 grades, and in every one the target draw is in the grading version. So no B161 gate should change under B179. Run the file again when the package exists.

## Limits

| Limit | Verdict |
|---|---|
| L1 | True for the manifest route. The learning loop's own Step 6 already uses `scored` (`agents/watcher_loop.py:1592`), so there only the Step 2 binding is missing |
| L2 | True (back-fill test) |
| L3 | True. The accumulator is not read again |
| L4 | True by reading: the digest is the only value compared |
| L5 | True. With the switch on, the list is also copied into the diagnostics files |
| L6 | True (g22). The count on VM101 was not read |
| L7 | True, but under F1 a trial that contributed nothing can get a row |
| L8 | True: no reader of `step1_sealed_grade` outside its writer and the tests |
| L9 | True (rerun and locked-database tests) |
| L10 | True by reading (`prediction_generator.py`, `_step1_generation_record`): `pin_digest` does not decide the state |

## For the owner

1. **Credit to the wrong study (F1, READY point 1).** It reproduces. Recommendation: also require the history row's `study_name` to match,
   and skip and log it otherwise. It is one condition and one test. Add it now, before Beta, so that Beta reads the final code. It must be in before the switch goes on.
2. **The same run and trial listed twice (READY point 2).** Confirmed as built: the first is written, the second is skipped, logged and counted.
   Recommendation: keep it. The only route I found to a duplicate is the one in point 1. Do the study check before the duplicate check, so the log gives the right reason.
3. **No database in the working folder (F3).** Recommendation: when `prng_analysis.db` does not exist, skip with that reason and create nothing.
   It can go in with point 1, or wait until switch-on.

**Is it ready for Beta?** Yes: there is no BREAK and nothing is switched on. I recommend adding point 1's one condition first. If it goes to Beta as it is, F1 must be named in the request as an open item.

## For the lead

- Rows B203 and B204 hold the switch-on (owner 6:58 PM) but are not on `docs/TODO_CONSOLIDATED.md` at BASE.
- `tests_s582a.py`: strict expected failures for F1 and F2; the rest is green. Run it from the root of a tree with the package applied.
- Departures: the short text edits to my own files and one syntax check of my test file ran outside `systemd-run`. No test did.
- My worktree holds the applied package, unedited, and this folder.
