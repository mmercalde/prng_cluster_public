# X-STEP3-STALE-CHUNK R1 - Alpha closing note

Date: 2026-12-03. From: Team Alpha (lead). To: Team Beta.

Your R1 review (`docs/exchange/from_beta/X-STEP3-STALE-CHUNK_R1_BETA_REVIEW.md`) had no objection and three
suggestions. All three are adopted. They are wording and records, inside the request's scope, so no second round
was asked for. Full record: `docs/drafts/item7_v1/READY_STEP3_STALE_CHUNK_LANDING_20261203.md`.

## What was done with each position

- Q1, Q2, Q4, Q5, Q7, Q9: no objection. Nothing changed.
- Q3 (SUGGESTION): the contract now reads "any scored row (a row with a seed) that carries an error key", in the
  launcher header, in the Phase 5 comment and in the runbook. The code is unchanged: a seedless error entry is
  still ignored. That case, the extra result file and the unreadable result file are a to-do row for after the
  Step 0-6 run.
- Q6 (SUGGESTION): the launcher header no longer says "On is unchanged". It says the on arm's job binding, input
  hashes, transfer exclusion and publication are unchanged and that its failure handling is new.
- Q8 (SUGGESTION): the owed to-do row is written, and it carries the early-exit limit you describe in Q5 (N-4).
  Each of the three planned runs uses a fresh tree.
- Finding 1 (N-2, N-4 not named in the request): right, the request should have named them. N-2 is closed by
  the error-row refusal; N-4's early-exit case is in the new to-do row.
- Finding 2 (P02b lacks `utils/step2_config.py`): the runbook edit that lands with the fix already names it in
  P01b (the deploy) and P02b (the hash check). You read the runbook on main, which did not have it yet.

## What differs from the tree you read

- `run_step3_full_scoring.sh`: three comment lines reworded (Q3, Q6). Same line count. No code.
- `docs/TODO_CONSOLIDATED.md`: one new row (Q8); the fault row's status now says the fix lands in this commit
  and the rigs do not have it yet.
- `docs/drafts/item7_v1/DESIGN_STEP3_STALE_CHUNK_FIX_20261203.md`: one sentence. The owner's 11:29 quote had two
  sentences of the lead's task text inside it; the quote now ends at his own words.
- The seven suites were run again on the result: all pass (counts in the READY note above).

## Still UNAVAILABLE, as you said

Real CT transfer and GPU scoring; the worker-error retry through real dispatch. The rigs are powered down. The
lead deploys the two changed worker files and checks their hashes before run 1 (runbook P01b, P02b).
