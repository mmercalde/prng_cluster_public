# TFM session handoff 2026-12-03, addendum 4 (13:30 PST): attack results on the stale-chunk fix

Read after addendum 3. It adds to addendum 3; it replaces nothing there except the agent states below.

## Agent states at 13:27

- **s84x (attack): DONE** at 13:12. Subscription, would have been $5.24, 76 turns, 0 denials. Report: `$B4/docs/drafts/item7_v1/ATTACK_STEP3_STALE_CHUNK_FIX_20261203.md` (read in full by the lead). Demos: `$B4/tests/attack_s84x/` (a1 to a5). Evidence: `$B4/docs/drafts/item7_v1/attack_s84x_evidence/`.
- **s83b (second build): RUNNING.** No v2 patch file yet. DeepSeek balance $7.16 (was $9.67 at 13:06), so about $2.50 spent so far. Stop it near $5 if no patch.
- main `e67ea98`, clean.

**The attack was on s81b's 12:05 patch (`89cd7829...`), not its final 12:51 patch (`d5b5e700...`).** Each finding must be re-checked against the final patch before it is acted on. None of the findings below has been verified by the lead yet.

## Headline

The attack found no way to get rows from another run into `survivors_with_scores.json` with exit 0 through the real pipeline. It found two existing suites that the fix turns red, one place where the fix is weaker than claimed, and several weakened tests.

## Findings to act on (attack's numbering)

| # | Class | Finding | Smallest fix (attack's) |
|---|---|---|---|
| 1 | BREAKS | `scripts/diagnostics/e2e_step3_selftest.py --workers 3`: 18/18 on base, **16/18 with the patch** (H3, M6). H3 runs the launcher's merge in a folder with no NPZ, so the new check refuses. s81b never ran this suite; it is on the landing lists of five earlier threads | Update the suite's `parity()` to give the merge the fixture NPZ and `SURVIVORS_FILE`. Add this suite to the fix's list |
| 2 | BREAKS | `tests/test_item4c_history_binding.py` gate `G0.rd_correct_cache_off_identical_to_start` red with the patch (no set-aside for the new `[s81b]` lines). **Likely already fixed in s81b's final patch** (its final says item 4c 68/68): CHECK | Same set-aside as the sibling gate |
| 3 | GAP | The merge compares only the seed multiset with the NPZ. Rows with this run's seeds but other scores or features pass with rc 0. So against a stale chunk with the same seeds, the worker's hash check is the only guard; the merge is not a second, independent one | Per chunk: check each result against the `chunk_sha256` already recorded in `scoring_jobs.json`, and require the result's seed list to equal that chunk's, in order. Or stamp off rows with the chunk digest as the on arm does |
| 4 | GAP | Old worker on a rig. The worker at `e67ea98` refuses the new job with rc 1 and a "Step 2 chunk refused" text (not at argparse, as s81b's READY says). The coordinator then **deletes the failed result after the localhost retry**, so the manifest shows 0 failures and no warning is printed. Retries run one at a time. A fleet of old rigs would put all of Step 3 on VM101 serially, against WATCHER's 120-minute step limit. The result is still correct | One WARNING after Phase 3 naming every node that was given jobs and finished none; better, keep retried failures in the manifest. Fix the READY wording. The rig deploy plus hash check (runbook P02b) is the pre-run guard |
| 5 | MINOR, hash policy | The merge re-reads the NPZ by name; it does not reuse the chunk digests already recorded | Same fix as #3 |
| 6 | WEAKENED TEST | Three one-line mutants survive s81b's suite: compare sets instead of sorted lists; drop the removal of an old `step3_dispatch_nodes.json`; verify bytes then re-parse the file by name | Add three gates (G7b, G3b, G4b) |
| 7 | WEAKENED TEST | Item 4b's down-node off gate used to compare the whole run with a reference; it now only checks that rows and the output exist. Three mutants were deleted, not re-aimed | Compare the output with a clean off run's |
| 8, 9 | WEAKENED TEST, small | Lines tagged `[s81b]` are dropped before comparing, with only markers required; the s50c C5 mutant no longer exercises C5's own check | Compare dropped lines with an exact list; give the C5 mutant a matching NPZ |
| 10 | ON-ARM CHANGE, not reachable | A half-bound job that base refused now scores on the off branch. The real generator cannot make such a job | Note it |
| 11 | MINOR | String and float seeds pass the compare | Require int |
| 12 | MINOR, legacy | Old Step 3 producers (`run_full_scoring.sh`, `run_step3_full_scoring_v2.sh`, the `agents/` manifest path) lack the fix. WATCHER, Chapter 13 and the whitepaper workflow all use the fixed path | Have the worker refuse a job without `--chunk-sha256` once rigs are updated, or mark the old scripts retired |
| 13 | Pre-existing | `G0.step5_off_identical` in item 4c is red on base `e67ea98` too, per the attack. s81b's final says 68/68. **These two disagree: settle by running it** | Separate item |

Also reported: s84x's first full item 4c run was killed by a SIGTERM at 12:56:13, source unknown. s81b was finishing its own item 4c lanes at that time. UNVERIFIED whether one agent's cleanup killed the other's process. If so, agents must not use broad `pkill` patterns.

## What held under attack

The worker parses the bytes it verified. Stale, short or missing chunks on a rig are refused and retried on VM101 with fresh bytes. A dropped node's results are not pulled. Duplicate or extra chunk results are refused. Healthy off and on runs pass. The on arm is unchanged. No hash is recomputed where one is recorded, except #5. WATCHER, Chapter 13 and the whitepaper workflow all reach the fixed path.

## Not checkable without a rig

Real scp failure text; what worker file the rigs hold today; how long a VM101-only Step 3 takes on real counts; a remote job that times out, keeps running and writes after the retry.

## Effect on the pending list (addendum 3, section 3)

Step 4 there ("fix what the attack proved") is now concrete. After s83b finishes and is reconciled with s81b's final tests, a third build pass must cover at least #1, #3 (with #5), #4's warning, #6, #7 and #11, and re-check #2 and #13. Split it: one agent for the code and the stale-chunk suite, one for the older suites (`e2e_step3_selftest`, item 4b, item 4c, s50c). Then a second attack pass on the combined patch before Beta. The suite list for the fix is now seven: the six in addendum 3 plus `scripts/diagnostics/e2e_step3_selftest.py`.
