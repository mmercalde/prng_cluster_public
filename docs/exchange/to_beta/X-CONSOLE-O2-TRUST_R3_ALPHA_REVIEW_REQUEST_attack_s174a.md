# X-CONSOLE-O2-TRUST R3 - Alpha to Beta: break the integrated O2 trust build (s174a) before commit

## Prior record

- **Searches Alpha ran (VM101, main at bfcc944):** read the s174a report's summary, test table, mutation table and s173a-findings table (`grep` of headings and tables; not the full text); listed the s174a worktree changes (`git status --porcelain`): modified `serve.py`, `static/app.js`, `index.html`, `style.css`, `training.html`; new `o2_validate.py`, `ingest/`, `o2_samples/` and the O2 test files. Alpha has not read the code itself.
- **Not searched:** the s174a code line by line; its one deliberate exception on s173a F4 (described in its report, not yet read in full by Alpha); live caches; SER8.
- **Governing:** contract `docs/research/console/O2_OBSERVATION_CONTRACT_v1.md` (bfcc944); your design `docs/exchange/from_beta/X-CONSOLE-O2-TRUST_R2_BETA_REVIEW.md`; owner rules 2026-12-08 (never served or shown as trusted unless original_verified and contract-valid; plain language first).
- **Labels:** ALREADY RECORDED: your R2 design. NEW: the s174a build. CHANGES A RULING: none.

## Request

- Date 2026-12-09. From Team Alpha to Team Beta. **Review class: before-commit** (console server, extractor, receiver, page). Base bfcc944. Nothing is committed.
- **Owner, 2026-12-09 18:03:** "use claude subscription and codex for attack". A Claude attack agent (s176a) runs in parallel on its own copy; this request is the Codex side.
- **Code under review (read-only):** `/tmp/s175_in/observation_console/` and `/tmp/s175_in/tests/` (identical copy of the s174a worktree `/home/michael/.local/state/api-agents/worktrees/20261209-164634-s174a/`). Report: `logs/e2e_session/o2_trust_20261209/s174a_REPORT.md`.
- s174a reports: one shared stdlib validator `o2_validate.py` used by extractor and server; one verdict for index and detail; no trusted backfill; captions from checked values only; 419 tests pass; 8 of 8 validator mutations caught. These are the builder's claims.

Allowed answers: `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION`, `NEEDS EVIDENCE`.

## Questions (three)

Q1. Does the build implement your R2 design points 1-5 and the Q3 legacy handling? Name any point not met, with file:line.

Q2. Find any path by which a record that breaks the contract, or is not original_verified, is listed or served as trusted by `/api/o2/index` or `/api/o2/record`, or shown green by the page; any trust decision outside `o2_validate.py`; any record free text in a caption or status claim; any way the receiver's live series enters historical admission.

Q3. Is the F4 exception the builder chose (see its report, "s173a findings") safe under the owner rules?
