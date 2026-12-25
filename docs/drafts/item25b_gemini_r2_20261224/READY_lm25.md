BUILT: partly

## Prior record

The first command, `git rev-parse --short=7 HEAD`, exited 0 and printed `8b4c015`. The full starting commit is `8b4c015a8e1f6559fc6b566060dca914e14ebac2`. The build took its scope from the owner's 2:52 PM authorization and the advisor's 2:56 PM scope in the brief.

- **ALREADY RECORDED.** The retrain approval switch and the part-a landing are in `docs/TODO_CONSOLIDATED.md:440` and `:537` and in the Gemini review request `docs/exchange/to_gemini/X-M1-ITEM25_R1_ALPHA_REVIEW_REQUEST_trigger_approver.md`, “What is built” and “What is not built.” The Item 26 provider contract is in `docs/drafts/item25_gemini_r1_20261224/READY_lg25.md`, “Item 26 handoff.”
- **ALREADY RECORDED.** The previous implementation, person-mode boundary and inherited limits are in `inputs_launcher/pkg/READY_ly25.md`, “Disposition” and “READY.” The CLI archive gap, drawless answer gap, damage notice gap and planted faults are in `inputs_launcher/attack/ATTACK_l101a.md`, sections 2–4 and 12–13 and “Findings.” Section 5 supplies the byte comparison and section 2 supplies the race.
- **NEW.** The archive reader, grade-time comparison, damage notice and regression evidence below. **CHANGES A RULING.** None.
- Searched for `trigger_approver|item 25 part b|B129` using `rg -l -i` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md` and `docs/exchange/`. The ruling glob includes ruling requests. Read the item-25 review request and handoff, the relevant to-do rows, and the supplied build and attack records. Searched Python source for the archive writer, authority reader and the grade and ingestion timestamp producers.
- VM101, the rig hosts, host archives, the private repository, external owner records and the prior build and attack scratch paths are **NOT CHECKED, outside the clone**. The in-clone references and probes provided the prior evidence.

## Refit

`git apply --check inputs_launcher/pkg/package_ly25.diff` exited 1 with one rejected import hunk. `git apply --exclude=chapter_13_orchestrator.py` applied four files with exit 0. The orchestrator-only `git apply --reject` applied seven hunks and exited 1 for the first. The refit preserves the current multiline diagnostics import and adds the prior package's two Chapter 13 trigger imports at line 58.

| Orchestrator hunk | Prior hunk start | Start on this base | Disposition |
| --- | ---: | ---: | --- |
| Trigger imports | 52 | 55 | Refit after the multiline diagnostics import. The old preceding line ended with `PreviousDiagnosticsError)`. The current context has `PreviousDiagnosticsError,` and a separate closing parenthesis. |
| Constructor default | 174 | 177 | Applied by offset |
| Policy resolution | 216 | 219 | Applied by offset |
| Submodule policy paths | 234 | 237 | Applied by offset |
| Policy log | 253 | 256 | Applied by offset |
| Draw binding | 583 | 593 | Applied by offset |
| Draw context cleanup | 598 | 608 | Applied by offset after accounting for the preceding hunk's six additions |
| CLI policy default | 1375 | 1387 | Applied by offset after accounting for the preceding additions |

## Disposition

| Point | Result and evidence |
| --- | --- |
| 1. WATCHER CLI archive | The existing person CLI writer preserves the request and archives `completed_by_cli` or `failed_by_cli`. The automatic reader now also recognizes those and the two corresponding legacy daemon statuses. The archive's timezone-free `approved_at` is UTC by its writer. For a drawless archive, that recorded archive time is the available answer time. Waiting and kept tests use the actual CLI archive with the execution call stubbed. `agents/watcher_agent.py:5126`, `:5182`, `:5199`, `:5669`, `agents/watcher_trigger_approval.py:150`, `:205`, `tests/test_watcher_trigger_approval.py:2391`. |
| 2. Answer without a draw | The look compares the answer with the matching counted grade's `graded_at_utc`, with `ingested_at` as fallback. An answer at or after that time applies even to a later request. A later graded draw proceeds. The first switch-on, real Chapter 13 cycle with synthetic diagnostics, null-draw request, ingestion fallback, next draw and 100 old answers are covered. The existing authority provider is absent on this commit, so these paths use synthetic authority records. If the supplied grade has neither usable time the look counts the drawless answer conservatively. `pool_contract.py:2025`, `draw_ingestion_daemon.py:192`, `agents/watcher_trigger_approval.py:88`, `:164`, `:173`, `:658`, `tests/test_watcher_trigger_approval.py:2452`. |
| 3. Damaged answer | An unreadable history or a relevant answer with no timezone defers the start and publishes a durable owner notice with the path and repair instruction. Repeated looks at the same damaged file version reuse the notice. A repair allows the request to proceed. A readable other action or draw is skipped. The existing first-child deferral still rolls back the cooldown position. `agents/watcher_trigger_approval.py:173`, `:205`, `:393`, `:401`, `:658`, `:729`, `tests/test_watcher_trigger_approval.py:2000`, `:2328`, `:2452`. |
| 4. k08 and k15 | Both regression cases passed on the refitted prior package and on the final package. Each corresponding independent mutation failed its case. The exact rejection predates the request. The duplicate carries another cycle and the same stream and draw, with cooldown neutralized in the fixture to isolate deduplication. `agents/watcher_trigger_approval.py:173`, `:629`, `tests/test_watcher_trigger_approval.py:2452`, `:2482`. |
| 5. Person bytes and last look | All 108 comparisons match the refitted prior package. Against HEAD, 98 match and 10 reproduce the attack's initialized marker with missing state differences. That fixture simulates a store that was initialized and then lost its state. The 200-try two-process race recorded zero starts with the rejection durable before the last slot look, and five starts after a rejection arrived between that look and start. See the commands and counts below and the deterministic child-boundary test at `tests/test_watcher_trigger_approval.py:2352`. |
| 6. GAP 2–6 | See the five sentences below. The sources are the matching probes and findings in `inputs_launcher/attack/ATTACK_l101a.md:236`. |

## Limits from l101a

- **GAP 2.** When WATCHER's store folder exists, Chapter 13's plain Python command can fail before recording an answer if that interpreter lacks `pydantic`.
- **GAP 3.** Chapter 13's shipped approval can record a failed attempt because it lacks a connected WATCHER, and the recorded attempt prevents the automatic retrain.
- **GAP 4.** A manual approval can start a second retrain after WATCHER has run the draw, and the manual command gives no duplicate warning.
- **GAP 5.** Chapter 13's direct `--execute` leaves no approval record for WATCHER to read.
- **GAP 6.** Chapter 13 keeps the last 100 history rows, so enough later answers and reuse of the live slot can erase the rejection WATCHER needs.

## Planted faults

The original l101a mutations were applied independently to the refitted ly25 reader and restored before the package comparison.

| Fault | Selector within `test_person_answer_uses_grade_time_and_recovers` | Mutant | Refit and final |
| --- | --- | --- | --- |
| k08 ignores an exact rejection older than the request | `exact-older` | Exit 1, 1 failed, 231 deselected | Passed in both |
| k15 allows a second approval for the same draw under a different cycle | `different-cycle` | Exit 1, 1 failed, 231 deselected | Passed in both |

## Verification

Test runs used the clone's source, a 6,000,000 KB virtual-memory cap, empty CUDA, HIP and ROCR visibility, fixed thread limits and one test file at a time. The prior attack's byte probe copy used a temporary root and the race probe copy asserted its reported before-look count. All records and execution stubs were synthetic. Run logs are in `/tmp/lm25-evidence`.

| Command | Exit and counts |
| --- | --- |
| `python3 -m pytest -p no:cacheprovider -q tests/test_watcher_trigger_approval.py -k 'cli_archive_prevents_repeat or person_answer_uses_grade_time_and_recovers'` on refitted ly25 | Exit 1, 14 failed, 6 passed, 212 deselected. CLI archive 8 red. Timing and repair 6 red. Four unrelated or newer-draw controls and two fault controls passed. Log `red-final`. |
| `python3 -m pytest -p no:cacheprovider -q tests/test_watcher_trigger_approval.py` on final | Exit 0, 232 passed including all 20 cases from the two new tests. Four Pydantic deprecation warnings. Log `green-final`. |
| Same pytest command with `-k 'person_answer_uses_grade_time_and_recovers and exact-older'` or `-k 'person_answer_uses_grade_time_and_recovers and different-cycle'` on the corresponding mutant | Each exited 1 with 1 failed and 231 deselected. Logs `k08` and `k15`. |
| `python3 /tmp/lm25-evidence/probes/bytes.py OUTPUT` on HEAD, refitted ly25 and final | Each exited 0 with 108 scenarios and zero raised cases. `cmp person-final.json person-ly25.json` exited 0. Against HEAD the matrix found 98 equal and the 10 inherited missing-state differences. |
| `python3 -m pytest -p no:cacheprovider -qs /tmp/lm25-evidence/probes/test_race_l101a.py` | Exit 0, 2 passed. Waiting 0 starts and 100 refusals. Kept 38 starts and 62 refusals. Both had zero starts after rejection was already durable at the last look. Five kept starts followed an answer in the post-look window. Log `race-final`. |
| `git apply --check --whitespace=error-all` and `git apply` for both patches on clean copies of their five input files | Exit 0 on both bases. Both reconstructions matched the five working files byte for byte, 10 comparisons with exit 0. `git diff --check` exited 0. |

## READY

The package implements both readers and the damage notice. Live draw timing remains unverified because `agents/watcher_retrain_grade.py` is absent at `8b4c015`. Item 26 must pass through the existing grade or ingestion timestamp for the drawless comparison to distinguish old answers from newer draws in production. The CLI uses its existing workspace archive and records an attempt at archive time. The race covers the last live-slot read and allows the observed post-look window.

Hand-landed paths are none under `scripts/owner_land.py:86` and `scripts/gate12_parity_gate.py:174`. The final patch touches the five paths from ly25. The round delta touches two. The banned suites were outside this proof.

SHA-256 for the changed source files and patches follows. `SHA256SUMS` carries the report hash and excludes its own checksum.

- `agents/watcher_dispatch.py` `6340a8e54c98978c78fcfeec69b94eb6d9eecdf4ff20a232c114d7b805319440`

- `agents/watcher_trigger_approval.py` `283d2a1add0716a7dfbfcbb66605a3b64b8b08a157f2cf72bfb3d65af817031d`

- `chapter_13_orchestrator.py` `0e66480f71cf574f862ff00881abfa89fb4f6cfc35d914c712cae8579c3d886d`

- `chapter_13_triggers.py` `a4b7ae86fb02ff126afc709c2faafcffc1ac6fa19c131bdea88a548272ca3ee8`

- `tests/test_watcher_trigger_approval.py` `86fbff8a9eaecfbdb63ec0eff7fb001d50e8f53b8b26a86ab7769eb1dff136d9`

- `docs/drafts/m1_item25b_fix4_20261224/package_lm25.diff` `111955dc7ea83c969c8ea549d541405ed026ca74e5d5befc052461b6b416092c`

- `docs/drafts/m1_item25b_fix4_20261224/delta_since_ly25.diff` `43dccad58f54af768ecf3b062e91e8935ce3aa60bd578f2be05dbeec2ab65791`
