# TFM session handoff 2026-12-10, addendum 27 (LIVE; adds to addenda 7-26)

20:05 PST. **The B109 relay has ENDED** (about 19:51, VERDICT REVIEW RECEIVED, exit 0). Main-tree writes allowed; lane watcher restarted; owner's 19:47 ruling entered in the ruling file; board brought current.

## Main tree
`a1f7597` + unlanded exchange files: `docs/exchange/LEDGER.md` and `DEFERRED.md` (modified), `to_beta/X-B109-LIMITS_R1_ALPHA_REVIEW_REQUEST_watcher_loopback_limits.md`, `from_beta/X-B109-LIMITS_R1_BETA_REVIEW.md`.
Michael's command (told 20:05): `python3 scripts/owner_land.py --exchange X-B109-LIMITS`. It may refuse while s222a or s228a run Step 3 tests (`scripts_coordinator.py` in /tmp clones); nothing changes on a refusal; retry.

## Beta review X-B109-LIMITS R1 (read in full by the lead)
**"No LIVE objection to landing the reviewed bytes with `mode: "off"`. The switch-on objections need closing before activation."** CHANGES A RULING: none.
| Q | Position |
|---|---|
| 1 switch-off behaviour | NO OBJECTION |
| 2 ledger compatibility, atomicity | NO OBJECTION (injected an error mid-transaction: rollback left the original search open) |
| 3 own-survivor count | THEORETICAL (switch on): a concurrent publisher's hash-valid direct child is counted as WATCHER's own |
| 4 limit across restarts | SUGGESTION: have Michael confirm the carry-over across restarts -> **already decided, owner 19:47** |
| 5 settling the window | THEORETICAL: a skipped Step 3 (mtime freshness) supplies an old aggregate and spends a loop-back (reproduced on a fixture) |
| 6 refusal, take-over | THEORETICAL: a start from Step 0 executes work before "no step was started" |
| 7 tests, replacements | SUGGESTION: drop the obsolete extra-halt expectation; keep the replacement concurrency case |
| 8 activation list | THEORETICAL: move Step 3 real-route evidence and stop/replace/ownership items into the must-close list |
| 9 process exit status | THEORETICAL: code 3 also covers partly executed invocations; Gate 12 launcher |
| 10 other switch-off regressions | NO OBJECTION |
- Finding 1 (already recorded, omitted from the request): the file-hash rule `CLAUDE.md:158` governs the keep-or-replace decisions; move the B109 evidence gaps to the activation list.
- New findings 2-4 (switch on): an unrelated direct-child publication can replace the wrong search (reproduced on a fixture); Step 0 can run before an initial refusal; Gate 12 launcher releases on a port check and does not consume a B109 refusal (source trace).
- Beta's own runs: build file 219/219; attacks 5 and 6: 182 pass, 5 fail (the recorded switch-on breaks); `test_step1_search_record_stage1.py` 46/46 gates and 45/45 mutations on both main and staged with a synthetic dataset pointer.
- The five THEORETICAL items are in `docs/exchange/DEFERRED.md` (lands with the exchange).

## To land the B109 code (not yet asked of Michael)
1. **s228a** (launched 19:58, `BRIEF_s228a.md`): the fresh-copy proof CLAUDE.md requires: full suite list, BASE (clean `a1f7597`) vs NEW (+ package) clones side by side. Report `docs/drafts/watcher_b109_20261210/PROOF_s228a.md` in its worktree.
2. If the proof passes: give Michael the landing command for the package from `~/tfm_worktrees/b109-20261210` (worktree mode: `agents/watcher_agent.py utils/step1_search_ledger.py watcher_policies.json tests/test_watcher_b109_loopback.py` + the docs folder `docs/drafts/watcher_b109_20261210/` if he wants the record in), with a commit message naming Beta R1, switch off, and the owner decisions (N=3 per chain across restarts 19:33/19:47; cooldown B129 only 18:52). His yes is required; the standing go covered sending only.
3. Master-list staging after it lands: B109 status; B129 gets the full before-switch-on list (attack 6 five breaks, Beta Q3/Q5/Q6/Q8/Q9, findings 2-4, file-hash rule, `chapter_13_triggers.py:717`, B94 exit code 3, breaks 4-6).

## Owner 19:47 (now in the ruling file, verbatim)
"Keep the build's rule: the limit of 3 counts per chain of searches, including across restarts. Record it as my decision. A restart must not reset the count, or a crash loop could search forever."

## Running at 20:00
s222a (attack on R1 builder + R3 guard), s224a (short attack B123), s226a (REV8 fixes), s227a (attack on B94 round 2), s228a (B109 proof).

## Relay queue (standing go; one at a time; main must hold only landed state plus the new request)
B123 (s224a -> stage) · B94 round 2 (s227a -> reply) · scraper R3 (s226a -> confirm pass). **The B109 exchange must be landed before the next relay is sent.**
