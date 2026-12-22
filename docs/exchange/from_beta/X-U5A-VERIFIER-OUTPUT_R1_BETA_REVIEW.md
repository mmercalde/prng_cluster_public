# X-U5A-VERIFIER-OUTPUT · R1 · Beta pre-commit review · 2026-12-22

## Prior record

**1. ALREADY RECORDED — governing sources missing from the search.** Add `docs/CLAUDE_CODE_INSTRUCTIONS_PHASE_6_P0_IMPLEMENTATION.md:92-98,137-145` and the baseline evidence in `docs/PHASE_6_P0_IMPLEMENTATION_v1.md:199-235`. They establish read-only digest comparison, scratch controls and the ordinary sentinel. Neither specifies counts after an internal formatter error. Also relevant to the new test failure below are `docs/PROOF_CORE_LIST.md:3-6` and RF:2089-2094 on targeted proof and isolated reruns.

I searched the catalog, TODO, Beta rulings, proposals, chapter audits, exchange and wider Markdown record for U5a, the verifier's name, output and sentinel, boolean counts, JSON recursion, relative alias targets, non-UTF-8 paths and stdout error handling. I searched tracked main for callers and sentinel readers and checked the supplied records and owner file. RF means `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`. REV9 means the copy in the review clone's `docs/drafts/u5a_beta_r1_20261222/`, matching C25 at `docs/TODO_CONSOLIDATED.md:476`.

- **ALREADY RECORDED** — X-6P2-SCRAPER Beta R1:66, R2:69 and R3:7,119,139, REV9:1282,1340-1371,2064-2068,2493-2501, RF:575-576,4181,4210,4279 and schema §§2–3. B191 concerns the other reader (`docs/TODO_CONSOLIDATED.md:441`). B182 at line 432 concerns exceptions from that reader, a different case from Q2.
- **NEW** — the local A5 test failure, two gaps in A1, the exit summary correction, the relative alias example and the sweep count below. **CHANGES A RULING** — none.
- **Outside the search** — real publication files, other machines, private archives, external schedulers and untracked launchers. I did not run the publisher, pipeline or a worker.

## Snapshot

Review clone `/home/michael/tfm_worktrees/u5a-beta-r1-20261222`, BASE `92813f9b289a66af9bc6af0e1b5e89a3ac9b8858`. NEW is the uncommitted package there. Its initial `git status --porcelain` was

```text
 M scripts/verify_dataset_publication.py
?? docs/drafts/u5a_beta_r1_20261222/
?? tests/test_u5a_attack_s520a.py
?? tests/test_u5a_verifier_fixed_output.py
```

Main `381be5316c9bdb1930c4517639637445ac6bb8c1` differed only under `docs/exchange/`. Its initial `git status --porcelain` was

```text
?? docs/exchange/to_beta/X-U5A-VERIFIER-OUTPUT_R1_ALPHA_REVIEW_REQUEST_fixed_output.md
```

All eight recorded checksums and all three request hashes matched. The delivered request differs from the archived one only at line 76, updating main. Below, V denotes `scripts/verify_dataset_publication.py` in NEW unless marked BASE, T denotes `tests/test_u5a_attack_s520a.py`, and F denotes `tests/test_u5a_verifier_fixed_output.py`.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1. Output and R2 coverage | NO OBJECTION | — |
| Q2. A1 completeness | OBJECTION | THEORETICAL — The omitted changes require an empty dataset with a boolean count or JSON near the interpreter's recursion limit, neither evidenced in current publications. |
| Q3. Allowed tokens | NO OBJECTION | — |
| Q4. Count provenance | NO OBJECTION | — |
| Q5. Path grammar | SUGGESTION | — |
| Q6. Misuse ending | NO OBJECTION | — |
| Q7. Separate item 5 | NO OBJECTION | — |
| Additional finding 2. A5 test | OBJECTION | LIVE — The new suite reports a false failure on VM101 under the prescribed environment, including on an isolated rerun. |

**Only finding 2 holds the commit in this review.** The original M6/V6 marker disappeared. Keep the stricter checks.

## Findings beyond the questions

**2. The A5 test assumes strict stdout encoding.** T:396-407 inherits the child's environment and requires exit 1 with `UnicodeEncodeError` in full mode. With the torch environment activated here, CPython 3.10.12 uses UTF-8 with `surrogateescape` for stdout. The missing manifest path containing byte `0xff` printed as path bytes, M0 reported UNAVAILABLE, exit 2, stderr empty. BASE and NEW agreed (BASE V:102-112,266-279, NEW V:604-619,830-844). Quiet mode returned 2 on both.

The supplied attack suite ran **18/19** here. T:402 failed again alone with `2 != 1`. Setting `PYTHONIOENCODING=utf-8:strict` reproduced the reported traceback on both versions and gave **19/19** on NEW. Explicit `utf-8:surrogateescape` reproduced the default result. This qualifies A5 in the request at line 179 and explains how the result in `READY_s530a.md:35` can coexist with this failure. I did not inspect that host's environment.

Set the encoding explicitly in the test's child environment for each case. Assert strict full mode gives 1 with the encoding error, surrogateescape full mode gives 2 with M0 and empty stderr, and both quiet runs give 2 with empty stderr. Rerun the suite without a parent encoding override. No verifier change is needed for this finding.

**3. Evidence corrections.** Request line 139 and `READY_s522a.md:171-175` contradict their tables. I reproduced **0 → 1 on all eight rows 1–8** in both modes. The mapping of terminal states to numbers stays fixed (BASE V:279, NEW V:844). Also, T:78-87 contains **34** sweep entries by AST count, against 35 in request line 154 and `ATTACK_s520a.md:52`. T:205-218 uses the full list in process and three values per required field in children.

## Reasons

### Q1 · Output and R2 coverage

I found no input printing a value outside the stated classes at the named sites. V:460-510 checks parts and layouts, V:570-583 renders detail even when quiet, and V:833-842 emits only counts, fixed identifiers, descriptions and state. V:513-560 replaces boundary messages with exception types. The banner and fixed error ending are at V:604-609,858-865. This conclusion covers the current callers and the named print sites. It excludes argparse's own diagnostics (V:847-856) and the deferred staged label.

T:182-193,205-243 covers M6 through required fields (V:44-56,658-664), V6 through both endpoint and record mutations (V:336-348,764-773), and V7 similarly. F:299-331 also checks extra fields on PASS. I combined a marker in the predecessor and an extra first endpoint field with matching date/session. BASE printed it twice in full mode and zero times in quiet mode. NEW printed it zero times in either mode. Both failed M6 alone and exited 1 with empty stderr. BASE V:150-153,214-223 explains the two occurrences.

### Q2 · A1 is incomplete

Each comparison used two child processes on the same synthetic files, repeated with `--quiet`. The alias was a byte copy. I recomputed the size, digest and version name whenever the version bytes changed.

| Input | BASE, both modes | NEW, both modes |
|---|---|---|
| Version bytes `[]`, required endpoints present, `record_count: false` | PASS 0 | FAIL 1, V5 only |
| One record, manifest `notes.x` containing 989 or 990 nested arrays around integer zero | PASS 0 | FAIL 1, M1 only |
| One record, its `draw` containing the same nesting, ordinary notes | PASS 0 | FAIL 1, V3 only |

BASE V:205-210 compares zero equal to false and skips endpoints on an empty list. NEW V:221-222,751-760 rejects the boolean. Changing only false to integer zero passed both. Extend row 6 and T:434-460 to cover both boolean cases. The rejection agrees with `docs/DATASET_PUBLICATION_SCHEMA_v1.md:77`.

For the depth cases I wrote the arrays as repeated brackets around `0`. At 988 both passed, at 991 both failed. NEW full mode printed only `RecursionError` as error detail. The observed boundary is specific to this CLI and recursion limit 1000. The extra Python calls around JSON loading are consistent with the shift (BASE V:115-121,191-199,266, NEW V:520-525,622-626,737-743,830-831,858-859). The earlier nesting sample in `ATTACK_s520a.md:137` does not establish equality at every depth. Record the limit and scope the 1,183-input claim to the tested sample. I would keep the boundary handling.

Keep rows 3 and 8 as Michael directed (RF:4279). Full matching removes the newline exception and ASCII stamp digits agree with the publication name grammar (BASE V:58-59,150-152,160, NEW V:77-84,239-240,658-662,677-678, `utils/dataset_publication.py:58`). The owner's distinction from the written schema remains appropriate (`docs/DATASET_PUBLICATION_SCHEMA_v1.md:42-50,82`).

### Q3 · Reading items 1 and 2 together

REV9:1349-1366 expressly permits particular field content and exception type names. Describe these as item 2's specific allowances. A field name is a key, and its value needs its own check. V:383-413,467-487 implements that distinction. The composite renderers extract checked pieces or emit fixed text (V:322-369). T:377-394 substitutes a custom exception class in Python. It demonstrates the limit of type-name printing without showing a file-controlled class name.

### Q4 · Counts

No declared value reaches a count token today. The four inputs are file size from `getsize`, list length, total rows and failed rows (V:528-532,711-722,751-758,837). The declared inputs affect fixed suffixes (V:327-333,353-369). Exact nonnegative integer checking at V:488-492 is enough with these callers and the differing-value tests at F:420-447. Another freely constructible wrapper would give no independent evidence of origin.

### Q5 · Relative alias targets

The output restriction works as a text check. Narrow the claim about the alias's own directory. With `--alias cases/link` and link text `cases/<valid filename>`, I saw A0 print the target and the verifier exit 0. The actual file was under `cases/cases/`. V:280-291 compares directory strings, V:318-319 returns the target verbatim and V:797-824 checks content by digest. The printed directory already appeared in the argument and the basename passed grammar. I found no additional free text.

For a literal same-directory rule, allow a bare basename or an absolute target whose parent matches the absolute alias directory. Add the relative example to T:257-272. V:269-277 also tests membership in the entire registered set, while V:693-709 supplies the actual manifest directory. Shared state at V:205-218,602 could change acceptance during overlapping calls. Registration alone cannot substitute a different call's text. Per-call state would make that distinction clearer if concurrency is introduced.

### Q6 · Misuse ending

Keep fixed FAIL and exit 1. The programmer error can interrupt the report, so completed counts could mislead. Exit 2 describes unavailable input (V:19,612-619). The fixed block at V:448-453,858-865 preserves a terminal state without rendering the refused argument. F:695-728 exercises the error and ordinary control. I found no tracked main caller parsing the sentinel.

### Q7 · Staging boundary

Separate landing is sound subject to finding 2. **U5a alone is insufficient for the first real stage.** REV9:1282,1370-1371,2064-2068,2087,2493-2501,2757 also protects **byte size** (V:711-722), digest prefixes (V:680-688), and the candidate pointer digest. Include those in the later label proof, including unreadable release state. Review the banner and path-bearing diagnostics too (V:604-609,693-709,802-811).

Main permits a manual candidate via `--manifest` (BASE V:258-266). I found no tracked automatic invocation on one. The direct caller uses a synthetic publication (`tests/test_chapter1_p0_corrections.py:158-163,198-213`). The other references are path lists (`scripts/proof_select.py:37-45`, `tests/test_s172_phase4_coordinator.py:2036-2039,2054`). This review changes no staging or enablement gate.

## Verification scope

I activated `~/venvs/torch`, disabled bytecode writes and ran both suites as scripts under `/tmp`. F used hash-matched scratch copies because F:16-23,45-47 places scratch under its own root. T used the review clone through `S520A_REPO` and temporary `S520A_SCRATCH` (T:34-47,90-95). F passed **13/13**. T results are in finding 2. T's historical comparison source (T:30,410-419), the review base and main verifier all hashed to `eaaf338e7464e3f86b291603c1b7db6255eaa355849ceb72f5924a1abde3c37b`.

I ran the separate synthetic CLI comparisons above. Independent real-file replay was **UNAVAILABLE** under the request boundary. I read Alpha's report at request lines 141-155 and did not rerun its full differential, mutant matrix, chapter or coordinator suites, or landing proof.
