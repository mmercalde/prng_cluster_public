# X-CONSOLE-O2-TRUST R6 — Beta review

2026-12-09 · Before-commit review · Base read `bfcc94467d45a5d492b83e14101bbc9aab353cae` · Candidate `/home/michael/tfm_worktrees/o2land-20261209/`

Candidate `git status --porcelain` at first read

```text
 M docs/research/console/O2_OBSERVATION_CONTRACT_v1.md
 M observation_console/serve.py
 M observation_console/static/app.js
 M observation_console/static/index.html
 M observation_console/static/style.css
 M observation_console/static/training.html
?? observation_console/ingest/
?? observation_console/o2_samples/
?? observation_console/o2_validate.py
?? tests/test_console_o2_ingest.py
?? tests/test_console_o2_metric_receiver.py
?? tests/test_console_o2_metric_receiver_s161r.py
?? tests/test_console_o2_metric_receiver_s164r.py
?? tests/test_console_o2_serve.py
?? tests/test_console_o2_split_seed.py
?? tests/test_console_o2_trust.py
?? tests/test_console_o2_view.py
```

Exchange checkout `git status --porcelain` at first read

```text
 M docs/exchange/LEDGER.md
?? docs/exchange/from_beta/X-CONSOLE-O2-TRUST_R3_BETA_REVIEW.md
?? docs/exchange/from_beta/X-CONSOLE-O2-TRUST_R4_BETA_REVIEW.md
?? docs/exchange/from_beta/X-CONSOLE-O2-TRUST_R5_BETA_REVIEW.md
?? docs/exchange/to_beta/X-CONSOLE-O2-TRUST_R3_ALPHA_REVIEW_REQUEST_attack_s174a.md
?? docs/exchange/to_beta/X-CONSOLE-O2-TRUST_R4_ALPHA_REVIEW_REQUEST_after_s177a.md
?? docs/exchange/to_beta/X-CONSOLE-O2-TRUST_R5_ALPHA_REVIEW_REQUEST_final.md
?? docs/exchange/to_beta/X-CONSOLE-O2-TRUST_R6_ALPHA_REPLY_split_seed_fix.md
```

## Prior record

- **ALREADY RECORDED** — R5 Q2 identifies the two structured seed fields. I checked Alpha’s R6 searches against R5, the O2 contract and its Rule 5 clarification. I searched the master list, Beta rulings, proposals, chapter audits, exchange sync and owner rulings for a split-seed or console ruling. The candidate master list changed at 21:43 PST. I reread B111, which records the same integer domain. [R6 request](../to_beta/X-CONSOLE-O2-TRUST_R6_ALPHA_REPLY_split_seed_fix.md#L3) · [R5 Q2](X-CONSOLE-O2-TRUST_R5_BETA_REVIEW.md#L35) · [O2 contract](/home/michael/tfm_worktrees/o2land-20261209/docs/research/console/O2_OBSERVATION_CONTRACT_v1.md:127) · [B111](/home/michael/tfm_worktrees/o2land-20261209/docs/TODO_CONSOLIDATED.md:303)
- **NEW** — The candidate’s split-seed fix and the verification below. **CHANGES A RULING** — none.
- Outside the search were SER8 and the live cache. I used the staged cache read-only.

| Question | Position | Severity |
|---|---|---|
| Q1. Does the fix close R5 Q2? | NO OBJECTION | — |

## Q1

The fix closes R5 Q2. The shared validator applies Step 5’s integer domain `[0, 2**32)` to both structured seed fields. The extractor sets the source-identity status to `invalid` with a null value for malformed seeds. The data split then fails the shared check before the extractor writes the record. The reader excludes an existing cache record with either malformed field and returns a null detail record. The type and mismatch messages use fixed wording without the seed values. [Step 5](/home/michael/tfm_worktrees/o2land-20261209/meta_prediction_optimizer_anti_overfit.py:1685) · [Seed rule](/home/michael/tfm_worktrees/o2land-20261209/observation_console/o2_validate.py:304) · [Source seed](/home/michael/tfm_worktrees/o2land-20261209/observation_console/o2_validate.py:1077) · [Data seed](/home/michael/tfm_worktrees/o2land-20261209/observation_console/o2_validate.py:534) · [Mismatch message](/home/michael/tfm_worktrees/o2land-20261209/observation_console/o2_validate.py:1324) · [Extractor](/home/michael/tfm_worktrees/o2land-20261209/observation_console/ingest/extract_step5.py:1056) · [Write gate](/home/michael/tfm_worktrees/o2land-20261209/observation_console/ingest/extract_step5.py:1272) · [Server admission](/home/michael/tfm_worktrees/o2land-20261209/observation_console/serve.py:809) · [Detail](/home/michael/tfm_worktrees/o2land-20261209/observation_console/serve.py:864)

With the torch environment active, five split-seed tests and 66 ingest tests passed. Two temporary checks confirmed that the extractor left a malformed fixture out of the cache and that an existing malformed cache fixture was excluded from the index and detail, with its seed text absent from both replies and the Node-rendered page. The staged cache independently returned 44 trusted and zero excluded, with 24 recorded integer seeds and 20 missing seeds. Loopback HTTP was **UNAVAILABLE** in the sandbox. All 132 serve and trust tests and 244 subtests passed through the in-process HTTP harness, including the real-cache test. [Split-seed tests](/home/michael/tfm_worktrees/o2land-20261209/tests/test_console_o2_split_seed.py:21) · [Temporary checks](/tmp/beta-o2-r6.LSLkdj/test_split_seed_routes.py) · [Serve and trust results](/tmp/beta-o2-r6.LSLkdj/serve_trust_inprocess.log)
