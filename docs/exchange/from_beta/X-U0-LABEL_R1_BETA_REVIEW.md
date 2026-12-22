## Prior record

**X-U0-LABEL · R1 · Team Beta · 2026-12-22 · Before commit**

1. **ALREADY RECORDED — governing document missing from the request.** REV9:50-51 gives precedence to `docs/DATASET_PUBLICATION_SCHEMA_v1.md`. Its lines 39-56 define a UTC instant, the ID/filename pair and the risk of timestamp reuse. Lines 59-61,73-75,80 make the full manifest digest authoritative. This matters to Q3 and Q4. A label can locate a version within one folder. It cannot establish publication validity or content identity.

- I searched the base catalog, rulings, proposals, chapters, audits, TODO, backlog, leads and exchange for the label names, gate, §5.8.1, `VERSION_FILENAME_RE`, `unreleased`, `survivor_loader` and X-6P2-SCRAPER. I checked the owner record, searched docs for exception chaining, locals, equality and expected failures, and checked the intervening exchange. **ALREADY RECORDED** — design rounds at `docs/exchange/LEDGER.md:73,137,141`, B139/B140/B191/C25 at `docs/TODO_CONSOLIDATED.md:389-390,441,476`, REV9:1206-1222,2056-2072,2488-2493,2757 and `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (RF):575-576,4211,4226,4280,4306. X-U5A-VERIFIER-OUTPUT R1 Beta:101 leaves label coverage for later.
- **NEW** — the three submitted files, Q1's inherited exception context and non-boolean comparison result, and Q6's evidence problems. **ALREADY RECORDED** — GAP-1 to 4 and 6 as limits, GAP-5's added tests and NIT-1 to 4 (request:32,84-91). **CHANGES A RULING** — none.
- **Not searched** — live data, pointers, aliases, ledgers, other machines, private archives or remotes. Only synthetic names were used.

## Snapshot

Review clone `/home/michael/tfm_worktrees/u0label-beta-r1-20261222` at `381be5316c9bdb1930c4517639637445ac6bb8c1`. Initial `git status --porcelain` gave

```text
?? docs/drafts/u0_label_beta_r1_20261222/
?? tests/test_staged_label_attack_s526a.py
?? tests/test_staged_label_u0.py
?? utils/staged_label.py
```

Main at `e0b341cfb5d28e7e57e324cd11d1ced1704525ef` differed only under `docs/exchange/`. Initial `git status --porcelain` gave

```text
?? docs/exchange/to_beta/X-U0-LABEL_R1_ALPHA_REVIEW_REQUEST_staged_label.md
```

All three request hashes and six record checksums matched. Only line 39 of the delivered request differs from its archived copy, updating main. Below, L is `utils/staged_label.py`, A is `tests/test_staged_label_attack_s526a.py`, T is `tests/test_staged_label_u0.py` and W is `scripts/stage_release.py` in the review clone. REV9 is the verified C25 copy in the records folder.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1. Leak | OBJECTION | THEORETICAL — Printing the inherited chain needs a caller that logs the traceback, and the submitted unit has no such caller. |
| Q2. Release flag | NO OBJECTION | — |
| Q3. Grammar | NO OBJECTION | — |
| Q4. Unique label | NO OBJECTION | — |
| Q5. Practice output | NO OBJECTION | — |
| Q6. Expected failures | OBJECTION | LIVE — On VM101 the GAP-3 test reports an expected failure without ever trying the package import it claims to test. |

**Only Q6 holds the commit in this review.** The dependency is already accepted. The objection concerns the evidence supplied by the test.

### Q1. The fixed message does not guarantee a clean chain

L:17-21,28-44 takes only group 1 and raises a fixed code. With plain strings and no active exception I found no digest in the result, exception text, args, instance attributes or default log output (A:81-111,131-150,255-267). A coincident digit in the allowed timestamp is immaterial.

I repeated each API call with a malformed synthetic path while handling a `ValueError` containing that path. All three errors retained the original exception as `__context__`. Ordinary traceback formatting and logging with exception information included the digest prefix. I also reproduced this with `FileNotFoundError` and `name_for_output(path, None)`. No locals formatter was involved. L:30-34,41,49 raises or propagates the new error. A:70-93 checks a clean starting context. This qualifies `ATTACK_s526a.md:254`.

At the caller boundary, test a refusal inside a name-bearing error handler. Emit only the fixed code without exception information, as verified in the control. Suppressing display with `from None` alone still leaves the context attribute. Include this case in REV9:2757.

Separately, L:47-50 returns the equality result directly. A synthetic `str` subclass returning `str(self)` from `__eq__` returned its own raw label argument when that argument held the version ID. This goes beyond NIT-1's false match (A:223-231). The comparator receives only the safe label (A:198-210). No ordinary string reproduced it. If arbitrary objects are in scope, require an exact built-in string for the label.

### Q2. Only the singleton opens the output

L:41-44 validates first and uses identity. No flag can override it. I verified JSON `1` and a mock specified as `bool` stayed hidden, while JSON `true` exposed the name (also T:85-92, A:160-180). A caller can lose the distinction before the call. Both `bool("false")` and `bool("unknown")` produced the real singleton. Pass the release decision for this version directly and keep unreadable state unknown.

### Q3. Refuse malformed names

Keep the ASCII full match and fixed fallback (L:17-21,30-36, RF:4306). The filename form agrees with `utils/dataset_publication.py:58,176`. The B191 regex at `miner/dataset_authority.py:79-81,394` accepts both cases tested at A:234-246. This says nothing about passing all manifest checks (see also `miner/dataset_authority.py:577-581`). A month of 13 still yields a safe label (A:248-252). It cannot establish the schema's UTC instant. Publication validates `published_utc` separately at `utils/dataset_publication.py:73-77`.

### Q4. Sufficient within the writer's folder once U3 enforces it

Two different suffixes matched one label (L:35-36,47-50, A:269-274). W:310-316,333-346 checks the pending candidate and compares against a parseable previous publication time under the lock. W:187-196 excludes an existing full filename. Neither check excludes a same-stamp orphan with a different suffix. Apply RF:4306 under that same lock before writing. Test with such an orphan and require refusal. For lookup, require exactly one match in that stream's folder and verify the full digest. U3 and the integrated gate remain unverified.

### Q5. Skip the helper for verified practice output

Preserve the existing output path byte for byte. Use the configured workspace, pointer and stream checks, including the replay rule, in REV9:1206-1222,2072,2757. Treat missing proof as real. Passing `True` would assert release and still introduce validation at L:41-43.

### Q6. Results of invoking all five test bodies directly

| Test | Observed reason and scope |
|---|---|
| GAP-1 formatting, A:113-117 | The formatted locals contained the prefix. The helper's own `_raise` argument tuple also contains it (A:70-74). |
| GAP-1 frames, A:119-126 | The scan found the prefix in both the unit and `_raise`. Clearing only the unit frames in memory left **both** GAP-1 tests failing at the same assertions. Restrict the frame check to the unit. Keep the full traceback test as a caller demonstration. |
| GAP-3, A:277-287 | **Wrong reason here.** Line 284 raises because `/usr/bin/python3` finds NumPy in the user site. The package import at line 285 never runs. A separate ordinary import succeeded. With `PYTHONNOUSERSITE=1` the same body reached line 287 and failed for missing NumPy at `utils/__init__.py:4` → `utils/survivor_loader.py:29`. |
| GAP-4, A:289-315 | Correct here. Baseline closure returned `(True, [], [])`. With the temporary import, line 311 reported only `utils/staged_label.py` uncovered and no missing minimum (`scripts/gate12_parity_gate.py:174-185,285-291`). |
| NIT-1, A:223-231 | Correct. The override returned true for the wrong text at line 231 (L:50). |

For GAP-3 use an isolated interpreter with `-I -S` and insert the review root explicitly. I verified that the file alone works there and package import fails specifically on NumPy. Assert that exact outcome in an ordinary test, or separate setup from the expected failure and report unavailable prerequisites explicitly. Likewise, GAP-4 can assert the exact closure delta in an ordinary test. An unexpected success fails these decorated tests, but an unrelated assertion inside the body also counts as expected.

## Checks run

I activated `~/venvs/torch` and ran both suites from `/tmp` with bytecode, pytest cache and plugin autoload disabled. Pytest gave **23 passed, 5 xfailed, 328 subtests passed**. Script runs gave **9 OK** and **19 OK including 5 expected failures**. I also ran the isolated controls described above and rechecked the hashes. I read the writer and governing records. I did not rerun the mutant campaign or run the integrated gate, pipeline, worker or fleet.
