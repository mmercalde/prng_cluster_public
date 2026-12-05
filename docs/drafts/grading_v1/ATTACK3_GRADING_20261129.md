# ATTACK 3 · grading link after fix 4 (s11j, 2026-11-29)

Team Alpha attack agent. I did not write this code. Worktree
`/mnt/scratch/tfm_worktrees/sub/20261129-082858-s11j_gradeattack3`, main `4135951` (item 4 landed),
with the grading set from `READY_GRADING_FIX4_20261129.md` §5 copied in byte for byte from s11i:
63/63 files plus the report, 0 FAILED (`attack3/copyin_sha256.txt`). Nothing was committed, pushed or
launched. No relay was run. CPU only (`CUDA_VISIBLE_DEVICES=""`). Synthetic draws only (seeded rng,
dates in 2000; the self-test's own fixture). No rigs and no ssh. TMPDIR and all run output went to
`/mnt/scratch/tfm_scratch_attack3/` (outside the tree). No `.py` file was left under `data/` or
`logs/`: the scripts are kept as `.py.txt`.

## Prior record

**Searches run** (main tree `/home/michael/distributed_prng_analysis`, read only). Each pattern was
run over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`,
`docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`,
`docs/BACKLOG.md`, `docs/LEADS.md` and `docs/exchange/`:

    /bin/grep -rliE "<pattern>" <scope above>
    patterns: "pool_grades|grade file"  "torn"  "survivor_source|scored survivors|foreign"
              "outcome.known|seal receipt|durable seal"  "fallback_mean|mean fallback"

I also searched the grading drafts in this worktree, `docs/drafts/grading_v1/*.md`, for
`final newline|torn` (grade file) and `survivor_count|file_path|foreign|same-schema`.

**Documents found that decide or record the subject**

| Record | What it holds |
|---|---|
| `docs/exchange/from_beta/X-GRADING-LINK_R1_BETA_REVIEW.md` (Q1, findings 2-4) | F1-F8. Finding 3 asks Step 6 to "refuse a same-schema foreign artifact" |
| `docs/drafts/grading_v1/READY_GRADING_FIX4_20261129.md` §1 F2, F6, §4 | the fixes under attack. F6 limit: the label end is a count, not a history hash |
| `docs/drafts/grading_v1/READY_GRADING_FIX2_20261128.md:128-136`, G44, M50/M51 | n1: a torn last grade line that is **bad JSON** is skipped, closed and marked |
| `docs/exchange/from_beta/X-ITEM4-STEP2_R1_BETA_REVIEW.md:33,53` | item 4: stale or foreign inputs in **on** mode (chunk refresh) |
| `docs/CHAPTER_7_AUDIT.md:201-212` | Step 6 mean fallback (`fallback_mean`) exits 0 |
| `docs/exchange/to_beta/X-GRADING-LINK_R1_ALPHA_REVIEW_REQUEST_code.md` | the R1 request (torn-line handling in scope) |

The other hits were keyword matches on other subjects: KPI governance "torn", the Step 1 credit WAL,
and Unified Agent Context `survivor_source`.

**Labels**

| Item | Label |
|---|---|
| B1 · a whole grade line with no final newline is accepted, then glued | NEW. A variant of ALREADY RECORDED n1 (`READY_GRADING_FIX2:128-136`), which covers bad-JSON tails only |
| B2 · F6 accepts a foreign scored set when Step 2 is off | NEW residual of Beta R1 finding 3 (ALREADY RECORDED as the request). The fix-4 label-end limit is ALREADY RECORDED and is not this |
| N3 · mean fallback on a missing checkpoint | ALREADY RECORDED (`CHAPTER_7_AUDIT.md:201-212`) |
| other notes | NEW, notes only |
| CHANGES A RULING | none |

**Not searched:** the host, ser8 archives, the private repository, and project files outside the
repository (e.g. `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`).

## F1-F8 re-check

| Item | Result |
|---|---|
| F1 durable seal | Holds against what I tried. A line without a receipt is UNPROVEN and claims no slot (`pool_contract.py:883-885, 1015`). `seal_t = max(receipt, generated)` is compared with publications and the known time (`:886-915`). The receipt is written under the ledger lock after the fsync (`:392-413`), and the grader reads ledger and receipts under the same lock (`:1177-1181`). |
| F2 torn seal line | Holds for the **ledger** and the **receipts** (`:505-518, 348-362, 408`). Does **not** hold for the **grade file**: see B1. |
| F3 one lock | Holds (`:1160-1206`). |
| F4 arms | Holds. `summary_current` is the primary arm's only (`chapter_13_diagnostics.py:295`, the `primary_grades` filter). |
| F5 consumers | Holds for S140b and `hit_rate_collapse`. The S140b write is skipped (`chapter_13_orchestrator.py:334-340`). Triggers are gated on `counted_due_new` (`:409-420`), and the trigger hit rate is `hits/counted` of the primary arm (`chapter_13_diagnostics.py:1012-1013, 680-682`). |
| F6 scored identity | Incomplete: see B2. |
| F7 config-only route | Holds. The peek reads the same section as `from_json` (`prediction_generator.py:1281-1284` vs `:151`). |
| F8 miss counter | Holds (`pool_contract.py:1252-1274`). |

## BREAKS

### B1 · class (4): a grade line cut before its newline is accepted, then the next grade is glued onto it

- **Code.** `_read_grades_ex` treats an open tail as torn only when it is bad JSON
  (`pool_contract.py:1086-1107`). A last line that holds a whole JSON object but has no final newline
  is parsed as a good grade, so `torn` is `None`. `grade_sealed_ledger` then appends the next grades
  with `append_records` (`:1205-1206`, `:300-310`) and does not close that tail first. The new grade
  goes onto the same line, giving `}{`. Fix 4 closes this case for the ledger and the receipts
  (`close_open_tail`, `:348-362`) but not for the grade file.
- **Repro.** `attack3/a3_r1_torn_grade_line.py.txt`, log `attack3/a3_r1_torn_grade_line.log`. It runs
  the real `generate_diagnostics(pool_source="sealed", sealed_arm="step6_k20")`, the real
  `append_sealed`, and pointer-named versions.
  1. Cycle 1 grades a sealed hit: `GRADED_HIT`, `first_for_key True`.
  2. A crash cuts the single append write after `}` (I simulate it by dropping the last byte). The
     reader still returns that grade, with `torn None`.
  3. Cycle 2, the next draw, grades a miss. The grade file now has one line containing `}{`.
  4. Cycle 3, a rerun, raises `ValueError: predictions/pool_grades.jsonl line 1: bad JSON (Extra data
     ...) the grade file is append-only and must not be hand-edited`.
- **Effect.** Both counted grades are lost, the hit and the miss, together with the `first_for_key`
  pin that F2 relies on. Every later sealed Chapter 13 run on these paths stops until someone edits
  the file by hand, which the file's own rule forbids. Beta R1 named the same shape for the ledger,
  "a complete object missing its final newline".
- **Needs no outside actor.** It needs only an interrupted write. The grade append is one buffered
  text write (`:306-309`), and a cut after the closing brace is one of its possible prefixes.

### B2 · class (3): with Step 2 off, Step 6 `--survivor-source scored` seals on a foreign scored set

- **Code.** `_w2_input_identity` (`prediction_generator.py:1118-1195`, called at `:1487-1495`)
  compares only the Step 2 stamp of the rows with the sidecar's `data_context.step2.config_sha256`.
  With `step2_apply` off, the default, both are `None` and the check passes. Nothing compares the
  rows with what the model was trained on. The sidecar records `data_context.survivor_source.file_path`
  and `survivor_count` (`meta_prediction_optimizer_anti_overfit.py:592-596`), but Step 6 does not
  read them.
- **Repro.** `attack3/a3_r3_f6_foreign_unstamped.py.txt`, log `attack3/a3_r3_f6_foreign_unstamped.log`.
  It uses the self-test's own Step 6 fixture (real worker rows, LightGBM sidecar). The sidecar's
  `survivor_source` says 41 rows. The foreign set has 20 rows, the same schema, and every seed
  different. The run used `--survivor-source scored --survivors-scored ... --seal-pool-ledger ...
  --schema-check fail`.
  - Own rows: rc 0, 1 record sealed.
  - Foreign rows: rc 0, 1 record sealed, `w2_input` `row_ident=None model_ident=None rows=20`.
    Not refused.
- **Effect.** A same-schema scored file from another generation (another window, another Step 3
  run) is voted on by a model trained on different rows. The result is sealed, and later counted as
  `GRADED_*` for `step6_k20`. Beta R1 finding 3 asked for this refusal in so many words. G54 tests
  only the stamped cases (`tests/test_grading_link.py:2614-2617`). The same gap is open when both
  sides carry the **same** applied stamp but come from different Step 3 runs (UNVERIFIED by run; it
  follows from the same code).

## NOTES (not breaks)

- **N1.** The grade file has no binding to its ledger. `grade_key`, `final_lines` and the F2 pins are
  keyed by ledger line number only (`pool_contract.py:1058-1065, 1163-1175`). If one `--pool-grades`
  file is used with two `--sealed-ledger` paths, pins and `current` mix across ledgers (Chapter 13
  flags `chapter_13_diagnostics.py:1248-1251`). This needs a misconfiguration.
- **N2.** A grade that is `ERROR_SEAL_UNPROVEN` because the known entry is missing is not regraded on
  the **same** version once the entry arrives: the `grade_key` is already done (`:1195-1197`). It
  counts only on a new version. This matches G49 as written. It is a liveness question only.
- **N3.** A missing checkpoint with `--survivor-source scored` refuses rc 1 by default, because the
  feature schema is required. With `--no-require-schema` the ALREADY RECORDED mean fallback applies
  (`prediction_generator.py:404-419, 942-944`; log `attack3/a3_r4_scored_no_model.log`).
- **N4.** Due-grade choice: `for_due` takes the lowest non-SUPERSEDED line
  (`chapter_13_diagnostics.py:237-243`). A line with no receipt (crash before its receipt) is shown
  as the due grade (UNPROVEN) even when a receipted retry counted. The miss streak and the summary
  are still right. The only effect is that triggers are not run that cycle. UNVERIFIED by run.
- **N5.** If the ledger file does not exist when the grader checks, it reads without the ledger lock
  (`pool_contract.py:1177-1178`). A seal that lands in that gap can be graded UNPROVEN for that
  version. This is a race and needs an outside actor.
- **N6.** In a sealed cycle, `window_decay` still uses the previous diagnostics' `current_hit_rate`,
  which may be a legacy value or the 0.0 of an uncounted cycle (`chapter_13_diagnostics.py:715-719`).
  It is not `hit_rate_collapse`. It feeds only the regime-shift trigger, which is audit-only.
- **N7.** Step 1b (root cause, observe-only) runs before the F5 gate and reads the legacy
  `prediction_pool.json` in sealed cycles (`chapter_13_orchestrator.py:374-379`).
- **N8.** The sidecar is read twice, once by F6 and once by the generator (`:1490`, `:318`). It can
  change in between only by an outside actor.

## Runs

Only the three repro scripts were run. Suites were not rerun: that is the lead's fresh-copy proof.
The logs and their sha256 are below. Neither break is a hit-rate result. TFM's hit rate against
`k/1000` on untouched draws is **UNAVAILABLE** here.

| File (`docs/drafts/grading_v1/attack3/`) | sha256 |
|---|---|
| `a3_r1_torn_grade_line.log` | `475ad4f411509aa18f0a27eacd811c327fe1adc715f3a5d48868bee59478aa6d` |
| `a3_r1_torn_grade_line.py.txt` | `cf9606ef325ce4c7a484bcf02855961171632c79a0b37286f694e06abad2fdd7` |
| `a3_r3_f6_foreign_unstamped.log` | `3cc18ba6d70b24a6fac41f6344f3ead9b1623f5b4c3bc7f09a6a2b3b830a485c` |
| `a3_r3_f6_foreign_unstamped.py.txt` | `36327f041136ef251c3ba7b7b118480c9fdc71d4f0e41a7739c6cccb59f2aee0` |
| `a3_r4_scored_no_model.log` | `b5f7f83f6c250ab524df40e64625ea9eb0e5824aaf8a501fa6a057d584fe5700` |
| `a3_r4_scored_no_model.py.txt` | `16ece3dadfd629e8adfa12646854012b00978e4ee77eff2fb8ef03d521b93af6` |
| `copyin_sha256.txt` | the copy-in check (64 OK, 0 FAILED) |

Owner landing: Michael commits and dual-pushes.
