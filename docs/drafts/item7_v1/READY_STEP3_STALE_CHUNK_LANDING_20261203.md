# READY: landing folder for the Step 3 stale-chunk fix (lead, 2026-12-03 18:10 PST)

Landing folder `~/tfm_worktrees/land-step3-fix`, a clone at `e67ea98`. Nothing committed. No GPU, no ssh, no rig.

## Prior record

The searches, the deciding documents and the labels are in the design note beside this file
(`DESIGN_STEP3_STALE_CHUNK_FIX_20261203.md`, section "Prior record") and in the Beta request
(`docs/exchange/to_beta/X-STEP3-STALE-CHUNK_R1_ALPHA_REVIEW_REQUEST_code.md`). The lead did not re-run them.
This note raises nothing new: it records what is in the landing folder. Labels: the fault and the on-arm fix
are ALREADY RECORDED; the off-arm fix is NEW; CHANGES A RULING: none. Not searched: the rigs, ser8 archives,
the private repository.

## What is in the folder

1. **The code and tests: patch v6** = v5 + three wording edits. v5 is the patch Beta reviewed
   (`/mnt/scratch/s85_combined/step3_stale_chunk_fix_final_v5.patch`, sha256 `36a1fbc6...eb94f`). v6 is
   `/mnt/scratch/s85_combined/step3_stale_chunk_fix_final_v6.patch`, sha256
   `1a38a63d145b4f45c7de49094e70fce8e75cd2022ba1bb62593fcf33bd67f4e6`. Between v5 and v6 only
   `run_step3_full_scoring.sh` (three comment lines, same line count, no code) and `docs/TODO_CONSOLIDATED.md`
   differ.
2. **The runbook** `RUNBOOK_STEP0_6_THREE_RUNS_20261203.md`: agent s83b's edit (section 3 rewritten, new step
   P01b for the rig deploy, P02b now lists `utils/step2_config.py`, "before run 1" wording), then corrected by
   the lead (below).
3. **The notes**: DESIGN, READY (s81b), READY_V2 (s83b), REPRO (s82r), ATTACK (s84x), ATTACK2 (s88x),
   READY_S85A, READY_S85B, READY_S87D, READY_S89A, U34 (s86r), this note. They are the agents' records as
   written. Where an earlier note disagrees with this one or with the runbook, the later one governs. Known
   cases: READY (s81b) says an old CT worker fails "at argparse" and "loudly" (it refuses with exit 1 and the
   retry hides it: ATTACK row 4, Beta Q9); READY (s81b) and READY_V2 give suite counts for earlier versions.

## Beta (thread X-STEP3-STALE-CHUNK, R1, REVIEW RECEIVED)

Q1, Q2, Q4, Q5, Q7, Q9: NO OBJECTION. Q3, Q6, Q8: SUGGESTION. No objection of any kind. Review:
`docs/exchange/from_beta/X-STEP3-STALE-CHUNK_R1_BETA_REVIEW.md`.

| Beta | What was done |
|---|---|
| Q3: say "any scored row with an error key" | Adopted: the two comments in `run_step3_full_scoring.sh` and runbook section 3 now say "any scored row (a row with a seed) that carries an error key". No code change; a seedless error entry is still ignored (to-do row) |
| Q6: qualify "On is unchanged" in the launcher header | Adopted: the header now says what is unchanged on the on arm and that its failure handling is new |
| Q8: add the owed to-do row; carry the early-exit limit | Adopted: new row after the three s87d rows (seedless error entries, extra result files, unreadable result file, and the early-exit case N-4) |
| Finding 2: runbook P02b lacks `utils/step2_config.py` | Already in the runbook edit that lands here (P01b and P02b both name it). Beta read the runbook on main |
| Finding 1: item 4c precedents N-2, N-4 not named in the request | Noted. N-2 is fixed by the error-row refusal; N-4's early-exit case is in the new to-do row |

## Corrections the lead made to the agents' documents

- **A misquote of the owner.** The runbook (section 3) and the design note put two sentences of the lead's task
  text inside the owner's 11:29 quote. The owner's words are: "have the stale-chunk fix in before run 1 as
  well". Both now end the quote there. The design note is in the patch Beta reviewed; this one sentence is the
  only change to it.
- **The old-worker claim** in the runbook (two places): corrected as in the list above.
- **Line anchors and counts** in runbook section 3: moved to the v5/v6 tree; the tests line now reads 29/29
  gates, 19/19 mutants; the worker's exit 1 on an error row, the non-integer seed refusal and the removal of an
  earlier output are named.
- **U-34** (two rows): answered by reading (s86r): no. Run 3 as a multi-trial search needs new launch code.
- The owner's 12:22 words in the P01b comment: spacing restored to his own.

## Suites on v6 (fresh clones at `e67ea98` + v6, CPU only, finished 18:04; `/mnt/scratch/s85_combined/logs_v6/`)

| Suite | Result |
|---|---|
| `tests/test_s81b_stale_chunk_off.py` | 29/29 gates, 19/19 mutants |
| `tests/test_step3_stale_chunk_repro.py` | 15/15 gates |
| `tests/test_item4_step2_reach.py` | 80/80 gates |
| `tests/test_s50c_c5_c1.py` | 8 passed |
| `scripts/diagnostics/e2e_step3_selftest.py --workers 3` | 18/18 gates |
| `tests/test_item4b_input_binding.py` | 34/34 gates, 32/32 mutants |
| `tests/test_item4c_history_binding.py` | 68/68 gates, 41/41 red-on-base, 61/61 mutants |

The runbook and design-note corrections were made after v6 was cut; they are documents only. Every bash block of
the runbook passes `bash -n`. `scripts/todo_landing_check.py` passes against `e67ea98`.

## UNVERIFIED

- Everything on a real rig. The rigs are powered down. They do not have the new `full_scoring_worker.py` and
  `utils/step2_config.py`; runbook P01b (the lead, owner's 12:22 ruling) deploys them and P02b checks the hashes.
- The coordinator retrying a chunk after the worker's exit 1 on an error row, end to end with real dispatch
  (Beta: UNAVAILABLE; Beta's mocked check and gate G11 cover the retry path).
- No third attack pass on the last code change (s89a) or on the wording edits.
- The full walk-forward self-test was not run on this tree; only the seven suites above.
