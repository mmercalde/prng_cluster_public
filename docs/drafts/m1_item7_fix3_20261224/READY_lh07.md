BUILT: yes

## Prior record

Base: `496fa25823fb7f145136ff13d168e01042ddc86a`. The first command, `git rev-parse --short=7 HEAD`, exited 0 and printed `496fa25`. The initial `git apply inputs_launcher/pkg/package_lg07.diff` exited 1 on the orchestrator import hunk. `git apply --verbose /tmp/lh07-refit.diff` exited 0 for all seven paths after the import refit below. Proof and scratch files are under `/tmp/lh07`, with the refitted input patch at `/tmp/lh07-refit.diff`.

- `rg -n 'B139|B200|B201|release.safe.preview|M1 item 20' docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/ -l` exited 0. The `docs/TB_RULING_*` glob includes `docs/TB_RULING_REQUEST_*`.
- **ALREADY RECORDED.** The release-output and staged-label rules are in `docs/TODO_CONSOLIDATED.md:434–435,495–496` (B139, B140, B200, B201) and in the Prior record sections of `docs/exchange/to_beta/X-U5A-VERIFIER-OUTPUT_R1_ALPHA_REVIEW_REQUEST_fixed_output.md:3–69` and `docs/exchange/to_beta/X-U0-LABEL_R1_ALPHA_REVIEW_REQUEST_staged_label.md:3–32`. `docs/DATASET_PUBLICATION_SCHEMA_v1.md:39–116` defines version filenames, pointer fields and lineage. `docs/TODO_CONSOLIDATED.md:550` (C25) locates REV9. `docs/TODO_CONSOLIDATED.md:511` (B222) and `utils/dataset_release.py:539` record the separate release check. Row 20 and its dependent work are recorded at `docs/TODO_CONSOLIDATED.md:196,518` (B223, B224).
- **ALREADY RECORDED.** `inputs_launcher/pkg/READY_lg07.md:13–45,94–105` records the previous behavior and side-file exceptions. `inputs_launcher/attack/ATTACK_l050a.md:24–50,78–85,140–142` records B1, G1, the matrix and off-mode baseline. `inputs_launcher/attack/X-M1-ITEM7_R1_GEMINI_REVIEW.md:61–69,156–163` records Q3 and finding 2.
- **NEW.** The fix and evidence below implement the owner's 2026-12-24 10:27 AM final-round instruction in the build brief. Existing caller options and CLI exit rules carry forward.
- Host and archive state, private repository, owner log, REV9 worktree, external lead/API skill files and missing earlier probes (`matrix.py`, `off_real.py`, `options.sh`) are **NOT CHECKED, outside the clone**. This run used the supplied third-attack matrix and option transcript plus synthetic fixtures.

Principal package and replay input hashes.

```text
d2677b8a46e659dd3ae01c6996d7a4edb4b29e8229f32316b9a674d84dfbb949  inputs_launcher/pkg/package_lg07.diff
40bfce009670e05a493cacd689d123cd341a52e624bb6add3cfa2a022f2d21af  inputs_launcher/pkg/READY_lg07.md
3c553bd7a5454e634481cd5dd9c6c8eebf59a387bda01b465ef7e8b182f12e95  inputs_launcher/attack/ATTACK_l050a.md
2b6dcf5443516fc45fc7235d2e4579c995a1990c9eb9f1fd45eafd79b3163f06  inputs_launcher/attack/X-M1-ITEM7_R1_GEMINI_REVIEW.md
4556ad5e3af6c48f68d469a0b52c1d3c4474f7d9df111c3dec11490a7d577f14  inputs_launcher/attack/probes/matrix2.py
1b49b4f5d49b2f8701fd7cc7a2a6129fbae1f5dd55e663720f0828028f5d4a81  inputs_launcher/attack/output/matrix2_a.txt
79c59e713de05c516e41b22a8ce6c04a3f36ded3eb263e09d49cbed73256cc0c  inputs_launcher/attack/output/options.txt
```

## Owner points

| Point | Result and location | Evidence |
|---|---|---|
| 1. Require a primary arm and check grading errors | The existing primary-arm selection at `chapter_13_diagnostics.py:274–282` feeds the preview. The quiet grading projection at `chapter_13_diagnostics.py:420–427` checks every current grade for `ERROR_*` and carries the grader's seal-file damage as a boolean. The preview withholds the label at `chapter_13_diagnostics.py:1250–1263`. `pool_contract.py:2093–2106` keeps the latest grade for each ledger-line/byte identity or target-level slot. A successful regrade in that same slot replaces its error. A still-current error in a distinct slot remains a reason to withhold the label because replacement across slots is uncertain. | `test_preview_checks_all_current_grades`, including an error persisted before the dry run and an older error replaced by a successful regrade. |
| 2. Fixed words | The preview retains the existing due-state and warning output. Where that would have produced a label, it prints existing fixed error-state words, `INVALID GRADING DATA` for an unrecognized error state, `SEAL OR LEDGER DAMAGED` for seal-file damage, or `DUE GRADE UNSETTLED` when there is no primary arm. The same text serves when the name of the arm is unset and no due grade can be selected as primary. `chapter_13_diagnostics.py:1216–1263`. | Exact stdout and empty stderr in the new tests. |
| 3. Exit codes | The new outcomes exit 0. Grading completed and supplied a status, as with the existing fixed grading-error and damage output. The CLI still returns at `chapter_13_diagnostics.py:1678–1695`. | The new stream cases assert exit 0. The inherited exception tests and matrix exercise the existing exit mapping. |
| 4. Requested stream cases | Two healthy arms with neither named in both ledger orders, line-one abstention plus a lost ledger, an older error with a healthy newest draw, an error beside a healthy named arm, and healthy named and implicit sole arms. `tests/test_u5_grading_output.py:390–508`. | Red/green counts below. |
| 5. Matrix and off | Replayed all 344 attack cases and compared the ordinary modes against clean HEAD. See matrix and off-mode measurements below. | `/tmp/lh07/matrix.log`, `matrix-checked.log` and `off-*.log` under the same scratch directory. |
| 6. Advisor's sentence | Replacement wording is in READY below. | The due grade category, primary-arm condition, current-grade scan and seal/warning checks are covered by the grading-output suite. |
| 7. Planted faults | Ten isolated source mutations exercised the changed lines. | Mutation table below. |

## Cut

| Part | Kept or out | Why |
|---|---|---|
| Existing item 7 package | Kept | The full patch carries the earlier rounds. Only the orchestrator import hunk needed text refitting on row 20. |
| Q3/B1/G1 and synthetic tests | Kept | The preview's label now follows the grade findings already available in its grading call. |
| Q2 and Q4 to Q6 | Out | The owner scoped this round to the false-healthy cases. Limits are recorded below. |
| Release wiring, runtime changes and ordinary outputs | Out | The repair uses the existing dry-run path and output words. |
| Independent read | Team Alpha handoff | The clone contract assigns the independent read to Alpha following the build. |

## Tests

Commands used `bash /tmp/lh07/run -m pytest -q -p no:cacheprovider tests/<file>`, with GPU visibility disabled, a 5,859,375 KiB virtual memory cap, numerical libraries limited to one thread and one test file per invocation.

| Run | Exit | Counts |
|---|---:|---|
| LG07 red, `test_u5_grading_output.py -k 'checks_all_current or fixed_words_for_other'` | 1 | 8 failed at output assertions, 3 passed, 31 deselected |
| LH07 green, `test_u5_grading_output.py` | 0 | 42 passed |
| Row 20, `test_chapter13_previous_result.py` | 0 | 89 passed |
| Package, `test_u5_verifier_chain.py` | 0 | 30 passed |
| Package, `test_u5_verifier_release_output.py` | 0 | 6 passed |

The named healthy arm, implicit sole healthy arm and successfully regraded control already passed on LG07. M3, M7 and M2 supply their red results by breaking the respective behavior. The six false-healthy stream cases and both fixed-word probes failed before the repair and passed afterward.

## Planted faults

`bash /tmp/lh07/run /tmp/lh07/mutate.py` exited 0. Each isolated mutant exited 1 under pytest. Logs are `/tmp/lh07/M1.log` through `M10.log`. Stream case names below are parameters of `test_preview_checks_all_current_grades`. The two projection cases are parameters of `test_preview_uses_fixed_words_for_other_findings`.

| Fault | Failing case |
|---|---|
| M1. Read only new grades | `older-error-persisted` |
| M2. Read the entire grade history | `regraded-older-error` |
| M3. Treat healthy states as errors | `healthy-named` |
| M4. Limit error scan to the primary arm | `other-arm-error` |
| M5. Skip target-level grades | `abstained-ledger-lost` |
| M6. Ignore the absence of a primary arm | `unnamed-first` |
| M7. Require an explicitly named arm | `healthy-unnamed` |
| M8. Ignore file-level seal damage | `findings0-SEAL OR LEDGER DAMAGED` |
| M9. Print an unrecognized error's raw text | `findings1-INVALID GRADING DATA` |
| M10. Print primary-arm selection details | `unnamed-reversed` |

## Matrix and ordinary modes

| Command | Exit | Results |
|---|---:|---|
| `bash /tmp/lh07/run inputs_launcher/attack/probes/matrix2.py "$PWD" /tmp/lh07/matrix` | 0 | 344 cases, 688 preview calls, zero writes, two raw leak flags, zero hit/miss differences. The same two flags appear in the supplied `inputs_launcher/attack/output/matrix2_a.txt:1–2` for `version/rows_reordered`. |
| `bash /tmp/lh07/run /tmp/lh07/matrix.py "$PWD" /tmp/lh07/matrix-checked` | 0 | 344 cases, 688 preview calls, zero leaks, zero writes, zero hit/miss differences. The scratch probe replaced the year's substring mask with a mask scoped to the complete permitted staged label inside the JSON `version` field. The probe still checked sensitive tokens and the draw value. Its output had zero preview stderr flags. |
| `bash /tmp/lh07/run /tmp/lh07/off.py <tree> "$PWD" /tmp/lh07/matrix-checked /tmp/lh07/off-<side>.json` | 0 per tree | Used clean HEAD and the final working tree. Compared 2,064 ordinary invocations plus 36 CLI option checks, including help. The comparison exited 0 with 2,100 of 2,100 equal. `/tmp/lh07/off-cmp.log`. |

The matrix found zero healthier previews within the sealed grading and publication scope. The 96 inherited exceptions were 16 each for confidence map, model metadata, survivors, policies, telemetry and previous diagnostics. The 84 exit differences matched the third attack. The ordinary run returned 2 in 62 and 99 in 22, with preview exit 0 in each. The remaining 260 exits matched. See `/tmp/lh07/matrix-checked.log:374–558` and `inputs_launcher/attack/ATTACK_l050a.md:78–85`.

The off-mode probe used the hit half of each matrix case and ran six modes per case from synthetic copies. It ran ordinary diagnostics dry and saving runs, both status commands and both verifier verbosity modes. It also replayed the 36 commands before the full-option heading in `inputs_launcher/attack/output/options.txt`. It compared exit, stdout, stderr and remaining files. It fixed timestamps and masked source and fixture roots, trace line numbers and the lock PID. The first comparison differed in 80 stderr entries because the baseline imported shared dependencies from the working tree and printed their absolute source path. Applying the same source-path mask to those tracebacks resolved all 80 differences.

## Limits

- **Q2.** The CLI has a fixed exception boundary. Direct Python preview callers can still receive exceptions with private paths or identities. `inputs_launcher/attack/X-M1-ITEM7_R1_GEMINI_REVIEW.md:49–59,160–163`.
- **Q4 and Q6.** The D17 ordinary sealed-key-set assertion, D23/D27 duplicate-key assertions, verifier root-unavailable wording and bad-argument stdout assertion remain outside this fix. `inputs_launcher/attack/X-M1-ITEM7_R1_GEMINI_REVIEW.md:71–75,95–100`.
- **Q5.** The package keeps the documented genesis/backfill behavior, file and parser edge cases, and pending release wiring. `check_released` exists at `utils/dataset_release.py:539`. The preview's label still uses `RELEASE STATUS UNAVAILABLE` at `chapter_13_diagnostics.py:1261–1263`. See `inputs_launcher/attack/X-M1-ITEM7_R1_GEMINI_REVIEW.md:77–93` and `inputs_launcher/pkg/READY_lg07.md:94–105`.
- The grade scan uses the grader's latest slot identity. It keeps errors in distinct current slots and treats file-level seal evidence conservatively when the grader cannot attribute it to a specific draw. `pool_contract.py:1689–1724,2093–2106`, `chapter_13_diagnostics.py:420–427,1250–1263`.

## READY

The label means the preview found a primary arm with a healthy newest-draw grade, no error in the grader's current view across all draws and arms, and no reported seal damage or projected grading warning.

Hand refit: `chapter_13_orchestrator.py` import hunk #1 (original `-47,7`, applied at 48) incorporates row 20's `previous_diagnostics_lock` and `PreviousDiagnosticsError` imports at `chapter_13_orchestrator.py:50–55`. The two remaining orchestrator hunks applied at lines 1302 and 1398 with offsets of 19. Diagnostics hunks #1–8 shifted by 4 lines, #9–11 by 145, and #12–13 by 147. Those offsets required zero text refits. No paths were landed from this clone.

`git -C /tmp/lh07/clean apply --check <artifact>/package_lh07.diff` exited 0 against the clean HEAD preimages. Applying the full patch there exited 0, and seven byte comparisons with the working tree passed. `git -C /tmp/lh07/refitted apply --check <artifact>/delta_since_lg07.diff` exited 0 against the refitted LG07 baseline. Applying the delta exited 0 and reproduced all seven package paths byte for byte. The delta contains two paths.

SHA-256 of changed package files and patch artifacts, from the clone root. `SHA256SUMS` also records this report's complete-file digest. The manifest has no self-entry.

```text
6d067a5d92af92f32ded80e77b7ebdc3aa2d2ddd253e03c4cc3d06746876340c  chapter_13_diagnostics.py
86de23354f5f63f6a2a95a8695f80ee696472874edf791d27d0f2b6ad8e2fe0c  chapter_13_orchestrator.py
b759eb227b124fe514fe013762d728102f309ba4063462bd9e2cda9e4b3a478f  pool_contract.py
90dcd435e154d95c46100c80ff01db0482908681a8cf90a721e5a2585e9a0acf  scripts/verify_dataset_publication.py
a38b22f1869057f4dba8e0403b265f77031bafa2bd8fa95c2ea970f83a326856  tests/test_u5_grading_output.py
3bad560a41d56c7dcfe328d417035f65831b3cc3397d38d618a13d848dd43953  tests/test_u5_verifier_chain.py
e1af5a04e4fbe9ef55ebb8ecf8bf9c9ad38a5b4026a9eda3b21fcaafcf08cb8b  tests/test_u5_verifier_release_output.py
7e93bf8db63c79cc1147cda31cd9afd302215718b0f4556878fd70f68c97c822  docs/drafts/m1_item7_fix3_20261224/package_lh07.diff
4f547e27df298c83fdb10772abd659637e76cf8ac7ade461a0ec8dc7d10ec915  docs/drafts/m1_item7_fix3_20261224/delta_since_lg07.diff
```
