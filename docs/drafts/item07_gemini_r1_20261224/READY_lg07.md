BUILT: yes

## Prior record

Base: `74952394c6bab7cb41b2b538484d4bd4f6da1906`. The first command `git rev-parse --short=7 HEAD` exited 0 and printed `7495239`. `git apply inputs_launcher/pkg/package_lf07.diff` exited 0 and applied all seven paths without a hand refit. Scratch and patch verification trees are under `/tmp/lg07`.

Search: `rg -l 'B139|B200|B201|release-safe|pre-release|staged.label' docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` exited 0 with 17 files. `docs/TB_RULING_*` includes the ruling requests. B139, B200 and B201 are **ALREADY RECORDED** at `docs/TODO_CONSOLIDATED.md:421,482,483`. The U5a fixed-output and U0 staged-label records are in `docs/exchange/from_beta/X-U5A-VERIFIER-OUTPUT_R1_BETA_REVIEW.md:61` and `docs/exchange/to_beta/X-U0-LABEL_R1_ALPHA_REVIEW_REQUEST_staged_label.md:51,55`. Item 5's separate release-check record is `docs/exchange/to_beta/X-M1-ITEM5_R1_ALPHA_REVIEW_REQUEST_dataset_release_guard.md:26,39`.

The LF07 implementation and the l040a findings are **ALREADY RECORDED** in `inputs_launcher/pkg/READY_lf07.md:3` and `inputs_launcher/attack/ATTACK_l040a.md:22–55,143–164`. The fixes and reruns below are **NEW**. No ruling changes.

The host, SER8 archives and private repository were outside this search. The first attack report `ATTACK_l032a.md`, the first attack's `probe_c13.py`, `probe_verifier.py`, `probe_cli.sh` and `compare_off.py`, earlier launcher records named by LF07, and the external ruling files and cap script are **NOT CHECKED, outside the clone**. l040a's bundled copies of probe results are under `inputs_launcher/attack/output/`.

## Owner points

| Point | Change and location | Proof |
| --- | --- | --- |
| 1. BREAK 1 and 2 | The label requires `GRADED_HIT`, `GRADED_MISS` or `ABSTAINED` and an empty warning list. The remaining known states get their literal fixed tokens. An absent due grade gets `DUE GRADE MISSING`. Any unknown state gets `UNKNOWN DUE GRADE STATE`. Warnings are projected from grader findings. The exception-to-exit mapping is at `chapter_13_diagnostics.py:1505–1532`. See the lists and projection at `chapter_13_diagnostics.py:1065–1105`. | `test_preview_classifies_every_grade_state`, `test_grader_warnings_only_in_ordinary_output`, `test_preview_exception_boundary`, and the 344-case matrix below. |
| 2. G1 | The exact scope text on the labeled preview is `"checked": "DATASET AND SEALED GRADING ONLY"`. The six ordinary side reads follow the preview return at `chapter_13_diagnostics.py:1135,1169–1193`. | `test_governed_dry_run_projection` and the side-file rows of the matrix below. |
| 3. G2 | The preview accumulates warning lines. Missing ledger plus unreadable release record after a final grade includes `SEAL LOSS SEEN, COUNT UNSETTLED` and `RELEASE RECORD UNREADABLE`, plus the due-state and unsettled lines for that fixture. Fresh grading with both faults reports `ERROR_SEAL_DAMAGED` and `RELEASE RECORD UNREADABLE`. See `chapter_13_diagnostics.py:433–452,1072–1103`. | `test_preview_reports_damage_after_final` and the matrix pair `ledger/missing + release/mid_line_bad`. |
| 4. G3 | The predecessor check rejects repeated object keys in all three JSON inputs, including the manifest. It verifies the declared predecessor's bytes and strict record prefix. Its predecessor file contains rows only, so P6 cannot establish that file's own lineage. See `scripts/verify_dataset_publication.py:647–690,729–736,862–866`. | `test_predecessor_rejects_duplicate_manifest_key` and `test_direct_edge`. |
| 5. G4, N5, N6 and LF07 wording | Ordinary grading can exit 0 and report `ERROR_SEAL_UNPROVEN` when the outcome-known log cannot establish the target's time. The preview reports that state and adds `OUTCOME KNOWN LOG UNREADABLE` when the grader records an I/O error. The LF07 table has 16 rows, comprising 15 damage cases and one control. P6 now prints `UNAVAILABLE` for unavailable evidence, with terminal exit 2 when no integrity check fails. The manifest and seal-loss statements are corrected in points 3 and 4. See `pool_contract.py:1285–1293`, `chapter_13_diagnostics.py:415–417,1078`, `scripts/verify_dataset_publication.py:594–609,924–938` and the LF07 table at `inputs_launcher/pkg/READY_lf07.md:40–59`. | `test_preview_reports_unreadable_outcome_log`, `test_unavailable_predecessor_line` and matrix outcome-known rows. |
| 6. G5 | Tests cover all 19 missed planted faults and compare the projection against all 13 states in `pool_contract.py:116–131`. They also inject an unknown state and verify its fixed fallback. | Planted-fault table and test counts below. |
| 7. N1–N4 and N7 | Carried forward below. | l040a options and first-attack records, `inputs_launcher/attack/ATTACK_l040a.md:50–54,65–70,123–125`. |

## Cut

| Part | Disposition | Reason |
| --- | --- | --- |
| Checker fixed banner, R0, label, parser and `--release-safe` | Kept | These are the existing checker display boundary. `scripts/verify_dataset_publication.py:704–715,913–918,1005–1031`. |
| Checker snapshot read, alias check and P6 | Kept | The checker ties output to checked bytes and verifies one declared predecessor. `scripts/verify_dataset_publication.py:619–690,921–941`. |
| Checker `--recorded-chain` and P7 | Out | Carried forward from LF07. That path always returned unavailable. `inputs_launcher/pkg/READY_lf07.md:24–25`. |
| Diagnostics quiet grading and `warn_torn` | Kept | The preview needs grading findings and the frozen version read. Its output uses only the fixed public words. `chapter_13_diagnostics.py:247–268,1065–1105` and `pool_contract.py:1624–1631,1806`. |
| Side files and owner-notice writes in preview | Out | The preview returns immediately after the read-only sealed grading check. The grader attempts notices only on a grading write. `chapter_13_diagnostics.py:1088–1091,1135–1140` and `pool_contract.py:2031–2045`. |
| Orchestrator fixed refusal | Kept | The opt-in refusal and status return precede construction and the normal modes. `chapter_13_orchestrator.py:1382–1392`. |
| Three LF07 test files | Kept | Two now contain the round-2 checks. The third covers existing verifier output. |

## Matrix and side-file scope

`bash /tmp/lg07/run inputs_launcher/attack/probes/matrix.py "$PWD" /tmp/lg07/matrix` exited 0 for all 344 cases. The original probe flagged 110 outputs solely for the `ERROR_` prefix, which this brief requires for fixed public error-state words. It also recorded one hit/miss output difference on the already-graded ledger-loss plus malformed-release pair. The two synthetic fixtures can cross different sides of the bad release line's mtime cutoff for existing grades. That cutoff is defined at `pool_contract.py:2228–2257`.

`bash /tmp/lg07/run /tmp/lg07/matrix.py "$PWD" /tmp/lg07/matrix-fixed` exited 0 for the same 344 cases, with both a hit and a miss per case. The probe copy fixed the grade timestamp at 2000-01-12 UTC and release-file mtime at 2000-01-13 UTC for both fixtures. It excluded only whole lines equal to one of the eight fixed `ERROR_*` words from the sensitive-token matcher. The matcher still checked draw values, version names, digests, paths, dates, the private marker and traceback text. Result: 0 leaks, 0 preview writes, empty preview stderr in all 688 runs, and 0 hit/miss differences in stdout or exit. Logs are `/tmp/lg07/matrix.log` and `/tmp/lg07/matrix-fixed.log`.

All 96 healthier rows are single side-file faults, 16 rows each for confidence map, model meta, survivors, policies, telemetry and previous diagnostics. Across the whole matrix, the preview exits 0 when the ordinary run exits 2 in 62 rows or 99 in 22 rows. These are 82 single side-file rows and both variants of the confidence-folder plus ledger-loss row. That paired row still reports the grading fault. Fourteen telemetry rows warn in the ordinary run and both modes exit 0. The other 260 rows have equal exits.

## Ordinary-mode comparison

The l040a off-mode probe copy used the same temporary streams, fixed grading timestamps and `--no-llm` for orchestrator status. The commands `bash /tmp/lg07/run /tmp/lg07/off.py run /tmp/lg07/clean /tmp/lg07/matrix-fixed /tmp/lg07/off-base.json` and `bash /tmp/lg07/run /tmp/lg07/off.py run "$PWD" /tmp/lg07/matrix-fixed /tmp/lg07/off-lg07.json` each exited 0. The run used the clone on `PYTHONPATH` for dependencies shared by both source trees and `PYTHONHASHSEED=0`. `bash /tmp/lg07/run /tmp/lg07/off.py cmp /tmp/lg07/off-base.json /tmp/lg07/off-lg07.json` exited 0 with 2,064 of 2,064 results equal after the probe's time, traceback and tree-path masking. It compared exits, output and remaining files for the ordinary dry run, diagnostics write, both status modes and both checker verbosity modes.

## Tests and planted faults

Commands were `bash /tmp/lg07/run -m pytest -q -p no:cacheprovider tests/<file>`, one test file at a time. The runner sets a 5,859,375 KiB address-space cap, disables GPU visibility and limits numerical libraries to one thread. Red used the LF07 source file for the relevant suite and the round-2 test assertions. The planted-fault runs provide the red result for regression assertions where LF07 already had the required behavior. No test stopped for memory.

| File | LF07 red | LG07 green |
| --- | --- | --- |
| `test_u5_grading_output.py` | exit 1, 11 failed, 20 passed | exit 0, 31 passed |
| `test_u5_verifier_chain.py` | exit 1, 4 failed, 26 passed | exit 0, 30 passed |
| `test_u5_verifier_release_output.py` | Inherited cases | exit 0, 6 passed |

`bash /tmp/lg07/run /tmp/lg07/mutations.py` exited 0 with 30 of 30 faults caught. The scratch copy of l040a's replacements adapts N01–N04 to the warning list and state projection and keeps N20 targeted on the current version decoder. Each row records a failing pytest process. N23 uses the subprocess timeout on a synthetic FIFO. N24 uses a synthetic snapshot with a non-regular mode from `fstat`. N29 uses extra endpoint keys, which ordinary V6 and V7 permit and P6's endpoint validation refuses.

| Planted fault | Test exit | Failing assertion's test |
| --- | ---: | --- |
| N02 damage after a final grade not reported | 1 | `test_u5_grading_output.py::test_preview_reports_damage_after_final` |
| N10 any other failure prints its text | 1 | `test_u5_grading_output.py::test_preview_exception_boundary[RuntimeError-99-GRADING FAILED]` |
| N01 unreadable release record not reported | 1 | `test_u5_grading_output.py::test_preview_reports_damage[release-0-RELEASE RECORD UNREADABLE-RELEASE RECORD UNREADABLE]` |
| N03 damaged due grade not reported | 1 | `test_u5_grading_output.py::test_preview_reports_damage[ledger-0-ERROR_SEAL_DAMAGED-ERROR_SEAL_DAMAGED]` |
| N04 label printed beside the damage text | 1 | `test_u5_grading_output.py::test_b161_identity_in_normal_output_and_no_pre_release_writes[False]` |
| N05 bad version exits 0 | 1 | `test_u5_grading_output.py::test_preview_reports_damage[version-99-DATASET VERSION INVALID-None]` |
| N06 bad pointer exits 0 | 1 | `test_u5_grading_output.py::test_preview_reports_damage[pointer-99-DATASET POINTER OR VERSION INVALID-None]` |
| N07 missing input exits 0 | 1 | `test_u5_grading_output.py::test_preview_exception_boundary[FileNotFoundError-1-GRADING INPUT MISSING]` |
| N08 bad grade data exits 0 | 1 | `test_u5_grading_output.py::test_preview_reports_damage[grades-2-INVALID GRADING DATA-None]` |
| N09 any other failure exits 0 | 1 | `test_u5_grading_output.py::test_preview_exception_boundary[RuntimeError-99-GRADING FAILED]` |
| N11 preview grades unchecked bytes | 1 | `test_u5_grading_output.py::test_preview_checks_the_resolved_version_bytes` |
| N12 seal-loss line printed when quiet | 1 | `test_u5_grading_output.py::test_preview_reports_damage_after_final` |
| N13 ordinary run loses the seal-loss line | 1 | `test_u5_grading_output.py::test_preview_reports_damage_after_final` |
| N14 ordinary run loses the release line | 1 | `test_u5_grading_output.py::test_preview_reports_damage[release-0-RELEASE RECORD UNREADABLE-RELEASE RECORD UNREADABLE]` |
| N15 preview runs on the legacy source | 1 | `test_u5_grading_output.py::test_preview_dry_run_refuses_legacy` |
| N16 '--pre-release=x' gets the ordinary parser | 1 | `test_u5_grading_output.py::test_preview_parser_rejects_attached_value[diagnostics]` |
| N17 orchestrator uses the ordinary parser | 1 | `test_u5_grading_output.py::test_preview_parser_rejects_attached_value[orchestrator]` |
| N18 orchestrator status shows history | 1 | `test_u5_grading_output.py::test_orchestrator_preview_status_does_not_open_history` |
| N19 repeated key in the predecessor allowed | 1 | `test_u5_verifier_chain.py::test_direct_edge[duplicate-FAIL]` |
| N20 repeated key in the current version allowed | 1 | `test_u5_verifier_chain.py::test_direct_edge[current-duplicate-FAIL]` |
| N21 later stamp allowed | 1 | `test_u5_verifier_chain.py::test_direct_edge[later-FAIL]` |
| N22 equal stamp refused | 1 | `test_u5_verifier_chain.py::test_direct_edge[equal-stamp-PASS]` |
| N23 a FIFO hangs the check | 1 | `test_u5_verifier_chain.py::test_predecessor_fifo_returns_promptly` |
| N24 non-regular file read | 1 | `test_u5_verifier_chain.py::test_predecessor_snapshot_refuses_nonregular_file` |
| N25 practice lineage not told apart | 1 | `test_u5_verifier_chain.py::test_predecessor_distinguishes_practice_lineage` |
| N26 linked manifest refused | 1 | `test_u5_verifier_chain.py::test_predecessor_accepts_compatibility_links[manifest]` |
| N27 linked alias refused | 1 | `test_u5_verifier_chain.py::test_predecessor_accepts_compatibility_links[alias]` |
| N28 missing predecessor evidence passes | 1 | `test_u5_verifier_chain.py::test_direct_edge[missing-UNAVAILABLE]` |
| N29 first and last draw not checked | 1 | `test_u5_verifier_chain.py::test_predecessor_requires_manifest_endpoints[first_draw]` |
| N30 '--predecessor=x' gets the ordinary parser | 1 | `test_u5_verifier_chain.py::test_predecessor_attached_value_uses_private_parser` |

## Limits

- An incorrect manifest `last_draw` and a directory in place of the grade file can still produce the label. The ordinary grading check is silent in those matrix rows as well. The checker compares `last_draw` at V7. `scripts/verify_dataset_publication.py:899–909`, `pool_contract.py:1596–1599` and matrix rows `pointer/wrong_last_draw`, `grades/folder`.
- A directory or a missing file in place of the outcome-known log is treated as an empty log by the grader. A fresh due grade then reports `ERROR_SEAL_UNPROVEN`. An existing final grade can stand silently, as in the already-graded `known/folder` row. Actual read errors have the public warning in point 5. `pool_contract.py:490–496,622–628,1285–1293`.
- A correction with changed predecessor rows gives P6 `FAIL`. A linked current version file can pass the ordinary checker and fail in the opted-in checker because snapshot reads reject version-file symlinks. Compatibility links for the manifest and alias remain supported. `scripts/verify_dataset_publication.py:619–630,689,729–733,826–831,941–965`, `test_direct_edge`, `test_predecessor_accepts_compatibility_links`.
- N1. The attack recorded a strict-ASCII `--release-safe` run ending in a traceback with exit 1. `inputs_launcher/attack/ATTACK_l040a.md:68` and `inputs_launcher/attack/output/old_probe_cli.txt`.
- N2. Misspelled options such as `--release-saef NAME` and `--pre-relase NAME` can echo the argument through the ordinary parser. `inputs_launcher/attack/ATTACK_l040a.md:125`.
- N3. An orchestrator error in the opted-in parser says `INVALID DIAGNOSTICS ARGUMENTS`. `chapter_13_diagnostics.py:1399–1402` and `test_preview_parser_rejects_attached_value[orchestrator]`.
- N4. `--release-safe` cannot exit 0. Exit 2 also serves bad arguments and a missing pointer. `scripts/verify_dataset_publication.py:723–725,935–937,1002–1007`.
- N7. The three ordinary `--help` outputs omit the opt-in options. They appear in help when the corresponding full option is present. `chapter_13_diagnostics.py:1408–1411,1493–1495`, `chapter_13_orchestrator.py:1285–1290,1382–1384`, `scripts/verify_dataset_publication.py:1010–1028`.
- Ordinary Chapter 13 can print the due draw, due target, grade state, warnings containing a staged name and exceptions containing paths. WATCHER starts the orchestrator in ordinary mode. WATCHER's own messages are tracked separately in B140. The orchestrator's opted-in mode refuses graded cycles. `chapter_13_diagnostics.py:423,1160–1173,1572–1586`, `pool_contract.py:1626`, `agents/watcher_loop.py:900–918,1606–1631`, `docs/TODO_CONSOLIDATED.md:422` and `chapter_13_orchestrator.py:1386–1392`.
- `rg -n 'check_released' scripts utils miner -g '*.py'` exited 1 with no matches. The package still gives release status unavailable even for a version already released. `scripts/verify_dataset_publication.py:913–918`, `chapter_13_diagnostics.py:1064,1103–1105`.
- The run used synthetic fixtures and covered the package suites and l040a matrix. The wider landing suite and independent review are outside this build run. The original l032a probes and its 35-fault rerun are prior evidence in `inputs_launcher/attack/ATTACK_l040a.md:57–74,143–147`.

## READY

The seven source and test paths below are the hand-landed package paths. Four of them changed in round 2. The input launcher and clone-only role file were already present.

`git apply --check` and `git apply` each exited 0 on `package_lg07.diff` in `/tmp/lg07/package-check`, populated from `git archive HEAD` for the affected tracked files. The same two commands exited 0 on `delta_since_lf07.diff` in `/tmp/lg07/delta-check`, populated from the applied LF07 files. All seven `cmp` checks exited 0 in each tree. The package has seven paths and the delta has four. No hand refits were needed.

The checksum manifest also covers this report. It has no self-entry.

```text
19635e428c3ae56c2ec284d22afca36fb323cd8c01a49c61b9318d65a87b895c  chapter_13_diagnostics.py
7b6ab41a759a577658131264b25e372c0863554e505ac3719294d6025be51894  chapter_13_orchestrator.py
b759eb227b124fe514fe013762d728102f309ba4063462bd9e2cda9e4b3a478f  pool_contract.py
90dcd435e154d95c46100c80ff01db0482908681a8cf90a721e5a2585e9a0acf  scripts/verify_dataset_publication.py
76ff24f878b15f989e10c03b313ece929e37445d25eee035958470537f58add3  tests/test_u5_grading_output.py
3bad560a41d56c7dcfe328d417035f65831b3cc3397d38d618a13d848dd43953  tests/test_u5_verifier_chain.py
e1af5a04e4fbe9ef55ebb8ecf8bf9c9ad38a5b4026a9eda3b21fcaafcf08cb8b  tests/test_u5_verifier_release_output.py
d2677b8a46e659dd3ae01c6996d7a4edb4b29e8229f32316b9a674d84dfbb949  docs/drafts/m1_item7_fix2_20261224/package_lg07.diff
fdb98ec73dcf19f609ed9d9f1c5bd6ba0bbc0fd8648ead82098cfc22aeb02091  docs/drafts/m1_item7_fix2_20261224/delta_since_lf07.diff
```
