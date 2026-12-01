# READY · item 6 fix s27b · K3 release record after a new stage (Beta X-ITEM6 R1 Finding 3)

2026-12-01, Team Alpha build agent. Nothing committed, pushed or launched. CPU only, no rigs.

## Prior record

- **Searches run:** `/bin/grep -rln -i "stage_release\|release record\|release_record"` over
  `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
  docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` (main tree).
  Hits: `docs/exchange/from_beta/X-ITEM6_R1_BETA_REVIEW.md`, `docs/exchange/to_beta/X-ITEM6_R1_ALPHA_REVIEW_REQUEST_code.md`,
  `docs/exchange/to_beta/X-OUTCOME-K125_R1_ALPHA_REVIEW_REQUEST_code.md`, `docs/exchange/sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md`.
  `/bin/grep -n -i releas docs/TODO_CONSOLIDATED.md`: rows :42-43 (K3 "not built", with item 6).
- **Documents that decide the subject:** Beta review X-ITEM6 R1, Finding 3 and Q7 (LIVE); owner rule
  grade-before-release `logs/e2e_session/OWNER_RULING_next_work_20261126.txt:9-12` (option C);
  build order `docs/TODO_CONSOLIDATED.md:43`; K3 plan `docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md` §2-§4 (cited by the code, not re-read).
- **Labels:** the stranded-record defect is ALREADY RECORDED (Beta X-ITEM6 R1 Finding 3). The fix and
  gate KE6(c) are NEW (they answer it). CHANGES A RULING: none.
- **Not searched:** the host, ser8 archives, the private repository, project files not in the repository.

## Base

main `883f39d` + all 151 files of `_land_item6_v4/FILES.txt` (`sha256sum -c SHA256SUMS`: all OK) +
manifest fragments applied in the test clone only (`add_keys_null`, `add_after_item_4c_lands`
(4c is in `883f39d`), `add_keys_value`, `add_parameter_bounds`). Test clone:
`/home/michael/agent_lanes_20261201/s27b_k3release/clone`.

## Choice: reconcile, not refuse

Stage, under the stage lock and before any write, finishes the released pointer's own record.
Why this keeps grade-before-release: a `releasing` line is written only after `_release_checks`
found a grade line against that exact version (`scripts/stage_release.py:362-407`, `:450`), and the
pointer now resolves to that sha256. The `released` line is a copy of that `releasing` line
(same `grade_refs`), so no grade is made, changed or skipped. The release itself already happened;
only its end line is missing. Refusing would block the loop until someone runs `--release` by hand,
which writes the same line (`:435`). If the reconcile append itself fails, stage exits 2 before
the intake, so stage still cannot move on with an open record.

## Files and line ranges (against `_land_item6_v4`)

| File | Lines | Change |
|---|---|---|
| `scripts/stage_release.py` | 26-28 | docstring: stage reconciles first |
| | 293-295 | `do_stage`: `reconciled = _reconcile_release_record(p, cur)` inside the lock, after the pending check, before intake |
| | 303, 339-340 | say when a record was recovered |
| | 410-422 | new `_reconcile_release_record(p, cur)` (the old recovery code, moved) |
| | 434-436 | `do_release` same-version retry calls the helper (behaviour unchanged) |
| `tests/test_stage_release_k3.py` | 25-28 | gate list text |
| | 140-157 | mutants MS21, MS22 |
| | 934-1026 | KE6(c) `_ke6c_stage_before_retry` |

## Gate KE6(c)

Release 1 moves the pointer; the `released` append raises `OSError` (rc 2, record `[releasing]`).
Seal NEXT2; run a NEW stage while the test holds the stage lock (no release line may appear while
held); then stage rc 0 with the record recovered; release before grading rc 3; grade; release rc 0;
retry rc 0 with no new line. Checks: exactly one `releasing` and one `released` line per moved
pointer (two pointers), `released.grade_refs == releasing.grade_refs` and non-empty, each ref names
one grade line with that version's sha256, key and state, and the grade file only grew (old bytes are a prefix).

On the unfixed v4 `stage_release.py`, KE6 fails at "(c) stage 2" (record stays `releasing` only):
`docs/drafts/item6_v1/fix_s27b_k3release/k3_old_code_KE6.txt`. This reproduces Beta's probe.

## Mutants (applied in memory; executed; detected)

| Mutant | What | Applied (hits) | Result |
|---|---|---|---|
| MS21 | drop the reconcile in stage | 1 | KILLED by KE6 "(c) stage 2" |
| MS22 | reconcile before taking the stage lock | 1 | KILLED by KE6 "(c) stage wrote 1 release line(s) while the stage lock was held" |
| MS01-MS20 | existing | 1 each | all KILLED |

## Suites (run once each, in parallel, venv `~/venvs/torch`, `CUDA_VISIBLE_DEVICES=""`)

| Suite | Result | Log |
|---|---|---|
| `tests/test_stage_release_k3.py` | 13/13 gates PASS, control KX0 PASS | `docs/drafts/item6_v1/fix_s27b_k3release/k3.txt` |
| `tests/test_stage_release_k3.py --mutants` | 22/22 KILLED | `.../k3mut.txt` |
| `tests/test_outcome_known_k125.py` | 11/11 PASS | `.../k125.txt` |

Free memory before the runs: 17 GB available.

## Open points

1. A pre-fix strand (a `releasing`-only line for a version that is no longer the released pointer)
   is not repaired: only the current pointer's move can be proven from durable state. With this fix
   the tools cannot make one (stage reconciles before any next candidate). No such stream exists
   (K3 is unlanded; `docs/TODO_CONSOLIDATED.md:43`). A chain proof (a later release naming it as
   `predecessor_sha256`) could repair one if ever needed. UNVERIFIED that none exists outside this repo.
2. The lock gate uses a 2 s window; a slow box makes it slower, not flaky (the held lock blocks
   the fixed code for the full window).
3. Beta Finding 2 (publisher) is not in this lane. Q7 needs both fixes through their gates before the combined proof.
4. Nothing here measures hit rate.
