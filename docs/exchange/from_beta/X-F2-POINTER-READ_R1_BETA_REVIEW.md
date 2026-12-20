# X-F2-POINTER-READ · R1 · Beta before-commit review · 2026-12-19

## Prior record

I checked the request's thread search in both exchange folders, searched `docs/` including the TB rulings, proposals, chapter audits and master list for pointer reads, snapshot mixing, beside fields, status words, stat failures and swap coverage, and checked the dated rulings in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (OR). I searched Python callers for constructors, overrides and provenance use. No earlier F2 thread found.

1. **NEW — Finding 1, governing references missing from the request.** `docs/CLAUDE_CODE_INSTRUCTIONS_PHASE_6_P0_5_IMPLEMENTATION.md:44-56` governs the freeze and run provenance. `docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV6.md:593-597` specifies the forced swap gate. The later staging deadline and the specific allowance for a fresh child read govern here (OR:202-203,2681-2685). A pass on one resolve cannot establish parent-to-child continuity.
2. **ALREADY RECORDED** — Original Finding 2, atomic replacement and sequencing are in `docs/exchange/from_beta/X-6P2-SCRAPER_R1_BETA_REVIEW.md:106`, `docs/DATASET_PUBLICATION_SCHEMA_v1.md:65-74` and `docs/exchange/to_beta/X-6P2-SCRAPER_R3_ALPHA_REPLY_rev8.md:27,80`. The valid moved-pointer exception is already explicit in `ATTACK_s440a.md:227-230`. B175, B181 and B182 remain separate (`docs/TODO_CONSOLIDATED.md:425,431-432`). OR:2746,2766-2772,2880-2887,2892,2920-2922 covers Gate 22, precedence, limits and review order.
3. **NEW** — The submitted package, lookup-error probes, path-override counterexample and test counterexamples below. **CHANGES A RULING** — none proposed.

I did not search outside the local project and supplied clone for other drafts, inspect real data or live state, or contact other hosts. REV9 was unavailable in the reviewed trees.

## Read state

Both trees were at `b7122c4c6b483538a5795c2a9d09716c2e7342c9`. Initial `git status --porcelain` on main at 20:43 PDT was

```text
?? docs/exchange/to_beta/X-F2-POINTER-READ_R1_ALPHA_REVIEW_REQUEST_pointer_read_once.md
```

In `/home/michael/tfm_worktrees/f2-beta-20261219` it was

```text
 M miner/dataset_authority.py
?? docs/drafts/f2_pointer_read_20261219/
?? tests/attack_s433a/
?? tests/attack_s440a/
?? tests/test_f2_pointer_read_once.py
?? tests/test_f2_r1_beside_pointer.py
?? tests/test_f2_r2_check_error.py
```

Below, DA means the clone's `miner/dataset_authority.py`. BASE means that file at the commit above. Draft basenames refer to `docs/drafts/f2_pointer_read_20261219/` in the clone.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · One read | NO OBJECTION | — |
| Q2 · Byte identity | SUGGESTION | — |
| Q3 · Beside pointer | OBJECTION | THEORETICAL — A symlink followed by `..` in a case-2 pointer override can validate against the wrong directory, and I found no production caller using that override. |
| Q4 · Rule table | OBJECTION | LIVE — An I/O error during the normal named-file lookup labels a healthy manifest refused even though verification could not run. |
| Q5 · Non-regular targets | NO OBJECTION | — |
| Q6 · Constructor | NO OBJECTION | — |
| Q7 · Limits | OBJECTION | LIVE — The same lookup problem at the beside pointer can silently omit all pointer evidence instead of raising under L9. |
| Q8 · Tests | SUGGESTION | — |
| Q9 · Other holds | NO OBJECTION | — |

**One hold across Q4 and Q7.** Distinguish failed metadata lookups from absence. The original atomic-swap defect is closed. The error affects the evidence recorded for the explicit file. My probes retained its correct dataset digest.

## Evidence and reasoning

### Q4 and Q7 · Failed lookups

I injected a single `OSError(EIO)` into `os.stat` with ordinary synthetic regular files, an explicit v1 and its matching pointer. No writer or unusual configuration was involved.

| Failing lookup | Observed case-2 result | Required result |
|---|---|---|
| Beside pointer, DA:805 | Returned with all manifest and beside fields empty | Raise before returning a record, as for L9 |
| Named v1, DA:539, third stat of v1 | Correct pointer digest beside `refused_as_manifest` | Same digest beside `check_error` |
| Named v1 size, DA:547, fourth stat of v1 | Correct pointer digest beside `check_error` | As observed |

The third and fourth calls follow the explicit file's existence and size checks at DA:788-794. I also reproduced silent omission without injecting an exception, using a pointer override in a non-searchable synthetic directory. Direct stat raised `PermissionError`. I have no evidence of a VM101 disk incident.

Python 3.10's `exists` consumes `OSError` and returns false (`/usr/lib/python3.10/genericpath.py:16-22`). DA:539-544 then manufactures an absence refusal caught at DA:717-718. DA:803-824 skips classification entirely. The latter behavior predates F2 (BASE:549-561). The S4 stat row in `READY_s442a.md:125` and L9 in `LEAD_NOTE_s442a.md:5` miss these paths. The injected helper errors at `tests/test_f2_r2_check_error.py:295-303,315-323` bypass the failing lookup.

**Suggested correction and gate.** Use an explicit stat at each decision. Preserve genuine absence, including the existing dangling-link result. Let other lookup errors propagate before pointer bytes exist and reach the S4 `check_error` handler after hashing. Test both sites with EIO and permission errors, plus absent-file controls. Keep the case-1 error contract explicit. Also distinguish an error escaping containment from one suppressed inside non-strict `realpath` (DA:391-394, `/usr/lib/python3.10/posixpath.py:389-394,427-434`).

The remaining table matches the stated class-based split for exceptions reaching its handlers. Add the missing digest step between S0 and S2. At DA:676-682 a failure computing the digest propagates before any status can be paired. S2 catches value and recursion errors, S3 catches field conversion errors, and S4 catches authority refusals and value errors. Other ordinary exceptions there give `check_error`. Interrupts and exits escape (DA:682-722). L10 concerns S4 nesting only.

### Q1 and Q3 · Snapshot and comparison

DA:411-432,441,492-496,597-598 and DA:676-687,711-728 each use one byte buffer for the digest and decode. The alias delegates at DA:765-768. Existence tests read metadata. I found no second pointer-content read on the publication paths. The forced post-parse swap pins v1 (`tests/test_f2_pointer_read_once.py:131-153`). Refusal precedes comparison, and the accepted target must match filename, version ID and full digest under the caller's count policy (DA:514-535,560-583,711-728). Q4 covers the separate lookup failure.

**Override counterexample.** I set `pub/jump -> pub/other/deeper` and passed `pub/jump/../daily3_current.json`. The actual open read the pointer in `other`, which named v1 absent there. The normalized path in `pub` held a v2 pointer. Case 1 returned v2. Case 2 attached the digest of the pointer in `other` to explicit `pub/v1`. DA:676-677 opens before DA:695 normalizes the path used to find the target at DA:513,538. Case 1 normalizes first at DA:492-493. Use one lookup path consistently, preserving the original spelling for serialization. This also qualifies X14's equivalence claim at `READY_s442a.md:254` without changing cwd. The ordinary caller uses the alias (`agents/watcher_agent.py:1314-1319`, DA:901-916).

### Q2 · What stays byte-identical

With clock and node pinned, I compared BASE and NEW directly on the same temporary paths. The frozen JSON, run JSON and written bytes all matched for alias, explicit version with its own pointer, explicit version without a pointer, and unrelated explicit file. **A healthy pointer naming a different valid version changed all three.** The explicit identity key stayed equal in all five cases. BASE:548-563 always attached an existing pointer. DA:723-728,803-824 now clears both manifest fields and emits the beside digest with `not_this_version`. DA:321-330,1435-1444,1479-1486 carries that change into serialization.

Keep this required correction and narrow the byte-identity claim in DA:294-299 and `READY_s442a.md:162-176` to the four unchanged cases. OR:2681-2684 and `tests/attack_s433a/test_s433a_f2_attack.py:291-310` explicitly cover movement. I found no changed accepted WATCHER search identity. WATCHER supplies the frozen manifest and lineage, and the ledger requires both. Case 2 lacks lineage on both sides (DA:284-289,809-824, BASE:551-564, `agents/watcher_agent.py:955-963,1286-1289`, `utils/step1_search_ledger.py:334-339,748-753`).

### Q5, Q6 and remaining limits

- **Q5.** The size check can refuse earlier. The shared path then opens nonblocking, checks the open descriptor, and hashes and optionally rewinds and counts on that descriptor. The failed-open fallback only stats the path (DA:547-576,628-646). I found no named-target read or FIFO block outside L4/L6. Device evidence simulates a character device via fstat, so it cannot establish every driver's open behavior (`tests/test_f2_r2_check_error.py:124-150`). The bounded FIFO children exercised both cases (`tests/attack_s440a/test_s440a_f2_attack2.py:220-267`).
- **Q6.** No incompatible caller found. DA:303-319 checks non-None pairing and status membership. DA:585-603,809-842 and `tests/test_s172_resolved_execution_set.py:833-839,864-867` satisfy it. Round trips and malformed pairs are tested at `tests/test_f2_r2_check_error.py:341-376`. It does not check digest syntax. I could construct an empty-string digest with a known status, so X05 equivalence is limited to resolver output (`READY_s442a.md:246`).
- **Q7.** Apart from the lookup qualification above, L1-L8 and L10 fairly describe the reviewed scope. Atomic replacement is visible at `scripts/stage_release.py:180-189,451` and `scripts/make_loop_workspace.py:99-109`. Exclusive creation at `scripts/make_run_cut.py:159-163` is a new file. L1 cannot guarantee an in-place copy. L2 is additional named-file work. L3/L5/L10 follow the handlers above. L4/L6 remain at DA:418-419,676-677,794,185-190. L7/L8 still allow stale size or count under version mutation (DA:547,560-576,793-802). B181 already covers that risk. I found no further wrong record under ordinary atomic replacement of the pointer with immutable versions.

### Q8 and Q9 · Evidence boundaries

I ran three controlled substitutions against gate (e). It passed 300 identical cached v1 returns in alias replace mode, 300 `PointerResolutionError` exceptions in explicit truncate mode, and 150 such exceptions interleaved with real returns in explicit replace mode. The gate groups both alias digests as `consistent` and counts the exception for either target (`tests/test_f2_pointer_read_once.py:357-375,392-409`). Track distinct alias digests and permit that exception only for alias truncate. The separate s433a test does require both alias digests on replacement (`tests/attack_s433a/test_s433a_f2_attack.py:101-121`).

I also wrapped the case-1 helper in memory to reopen the pointer with `io.open`, read and discard its contents after the original call. All 174 runnable passing tests still passed, with two expected failures. The module-local open spy misses this route (`tests/test_f2_r1_beside_pointer.py:394-413`). Add an independent open count, for example a scoped audit hook in a child, and a discarded-read mutant. X15 uses the second result and tests a different failure (`READY_s442a.md:255`). The s433a child prints selected resolver fields only. Its test does not exercise the full gate or persisted provenance (`tests/attack_s433a/test_s433a_f2_attack.py:279-287,300-310`).

No additional hold. Gate 22 and the later landing proof retain their existing disposition.

## Checks run and evidence read

I verified the six request hashes twice, all 13 lead checksums, the base module hash, the docs-only base delta, `git diff --check` and the cumulative patch's reverse applicability with `--check`. In the activated torch environment I ran the five named files with `python -m pytest -q -p no:cacheprovider --tb=short -rxX` and bytecode disabled, plus the synthetic probes above. **174 passed, 2 expected failures (L1/B181), 1 fixture failure.** Socket verification here is **UNAVAILABLE** because bind returned EPERM before the resolver ran (`tests/test_f2_r2_check_error.py:98-100,113-121`). I deselected only that fixture for the discarded-read rerun.

I read Alpha's 175-pass result, both 37/37 no-fleet results and unchanged-file report (`f2r2_rerun.out:6-14,29-35`), and the reported mutation and load results (`READY_s442a.md:277-303`). I did not rerun the broad comparison, load series, full mutation set, real-pointer gates or landing proof. I opened no real dataset, launched no pipeline or worker, and changed no reviewed file.
