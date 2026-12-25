BUILT: yes

## Prior record

Base: `cbe9799d3a51be7a298faf45eeae37747223e10`. The first command, `git rev-parse --short=7 HEAD`, exited 0 and printed `cbe9799`.

- Searched with `rg -n 'X-M1-ITEM25|X-M1-ITEM59|retrain_grade|retrain_histories|run_pending|ReservationError|LAUNCH_UNRESOLVED' docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` (exit 0). Read rows B35, B109, B129, B175, B179, B203 and B225 of the consolidated to-do and the matching review and handoff sections below.
- **ALREADY RECORDED.** The one-version requirement and configured consumers are in `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:90`. Item 25's existing approval and item 26 handoff are in the B129 and B225 rows (`docs/TODO_CONSOLIDATED.md:448`, `:547`), `docs/drafts/m1_item25_landing_set_s757a/READY_i25_land.md:48`, and `docs/exchange/to_gemini/X-M1-ITEM25_R1_ALPHA_REVIEW_REQUEST_trigger_approver.md:75`. The item 25 review records its same-boot and ambiguous-journal rules at `docs/exchange/from_gemini/X-M1-ITEM25_R1_GEMINI_REVIEW.md:49` and `:74`.
- **ALREADY RECORDED.** `inputs_launcher/pkg/READY_lz59.md` records the package, handoff and configuration order. `inputs_launcher/attack/ATTACK_l114a.md` records the three breaks, six retained limits, activation findings, and N12–N16. Its probes, mutation definitions and 468-case comparison are in `inputs_launcher/attack/`. The supplied brief records the owner's 4:20 PM approval and the advisor's 4:22 PM interpretation that a pre-step refusal spends neither approval nor cooldown.
- **NEW.** This round implements that interpretation, proves the changed boundaries and adds the activation details missing from the prior READY. The retained findings below are statuses from l114a. This round changes no ruling.
- Host and SER8 archives, rigs, private repository, out-of-clone owner and advisor originals, earlier proof directories, and any named package or file outside the clone are **NOT CHECKED, outside the clone**. Item 26's `agents/watcher_retrain_grade.py` is absent from this clone. The synthetic reader supplied by tests exercises the item 25 interface.
- Proof and scratch folders are under `/tmp/la59-proof`. Tests used synthetic records, files, authority and step stand-ins, one test file at a time, with CPU-only visibility and a 5,859,375 KiB virtual-memory limit. The named kill tests killed only their own forked test child.

## Refit

The first `git apply --verbose inputs_launcher/pkg/package_lz59.diff` exited 1 on one context hunk. Applying with `--exclude=tests/test_attack_s467a_b143_b144.py` exited 0 for the other nine paths. The first row is the manual refit. The other rows record the moved hunks; the rest of the package applied in place.

| Path | lz59 line or hunk start | Applied line or hunk start on cbe9799 |
| --- | --- | --- |
| `tests/test_attack_s467a_b143_b144.py` | Hunk 237, replacement at 240 | Replacement at 241 after round A's `_b109_round_a_undo` at 238. The existing round-A undo still runs before the item 59 undo. |
| `agents/watcher_agent.py` | 5101, 5118, 5350, 5392, 5650, 5660, 5747 | 5318, 5336, 5576, 5621, 5891, 5907, 6000 |
| `tests/test_why_report_flags.py` | 1338, 1356 | 1870, 1995 after the preceding insertions |

`package_la59.diff` contains the complete package, including item 25 part b. `delta_since_lz59.diff` starts from lz59 after the refit and contains this round's four modified paths. Both `git apply --check --whitespace=error-all` and actual application exited 0 for each patch. The complete patch was checked against the package paths extracted directly from clean HEAD; the delta was checked against the refitted lz59 snapshot. Both reproduced all ten final files byte for byte.

## Brief points

| Point | Result and evidence |
| --- | --- |
| 1. BREAK 1 | `ReservationError` is a named refusal at all five entries (`agents/watcher_dispatch.py:63`, `:89`, `:616`). The four person routes retain their normal refusal archive or history entry. WATCHER records the reason in its approval store, keeps the request while repairable, and scans the next eligible request. `tests/test_retrain_histories.py:685` drives the real rule with a synthetic protected slice, then proves the next good request runs. |
| 2. BREAK 2 | The existing approval stays in its approved phase through preparation. The first child intent writes the launch state and starts cooldown (`agents/watcher_trigger_approval.py:698`, `:838`). A named pre-step refusal records its reason and emits one owner notice through the existing warning route (`:390`, `:875`). A new, valid request can run for the same draw after a permanent pre-step refusal (`:671`, `tests/test_retrain_histories.py:762)). Tests at `:727` also show the next draw can run. |
| 3. BREAK 3 | A stop before the first child keeps WATCHER's approval and uses no cooldown (`agents/watcher_dispatch.py:604`, `:640`, `agents/watcher_trigger_approval.py:810`, `:853`). After lift it runs once on the same approval. The four person paths leave the request pending and say that no step ran and it may be given again (`agents/watcher_dispatch.py:83`, `:430`, `:1250`, `chapter_13_triggers.py:760`). The daemon uses its log (`tests/test_retrain_histories.py:808`). |
| 4. GAP 4 | Same-boot restart can revalidate the durable approval while the existing state and journal show preparation only. A kill after a first intent with unknown child identity, or a cut journal, leaves `LAUNCH_UNRESOLVED`. The notice names the journal and asks the owner to reconcile the existing approval after inspection before a fresh request (`agents/watcher_trigger_approval.py:553`, `:590`). The build, intent and cut-journal cases, including a pre-round approval record, are at `tests/test_retrain_histories.py:858`. |
| 5. GAP 7 | See the ordered activation list below. The B35 guard was run on shipped settings and on a temporary copy with the requested settings (`tests/test_b35_step2_pin_default.py:433`). |
| 6. N12–N16 | The halt, person-entry, used/rejected/bound request, and toggle-race cases are at `tests/test_retrain_histories.py:808`, `:902`, `:925`, and `:937`. All five fault removals went red; see the planted-fault table. |
| 7. Item 25 part b | `tests/test_watcher_trigger_approval.py` exited 0 with 232 passed. A synthetic rejection lodged while WATCHER's approval is held still prevents the repaired request from starting (`tests/test_retrain_histories.py:776`). The original rechecks still run during approval and at first child intent (`agents/watcher_trigger_approval.py:715`, `:793`, `:698`). |
| 8. Off is off | The 468 l114a scenarios matched item 25 part b and the refitted lz59 with the history switch off after masking volatile values and ignoring the traceback frames of injected crashes. The raw comparison had 448 exact matches and 20 traceback-only differences against each tree. Exit values, console output, calls, notices and file contents matched in all 468 scenarios. See the parity commands below. |
| 9. Retained findings | GAP 1, 2, 3, 5 and NIT 1, 2 each have one statement under READY. |

## Refusal disposition before the first step

An approval marked kept is still subject to item 25's checks at its next look, including the current grade, the original request, policy identity and any person rejection. Person-mode named refusals are archived or recorded as failed as before; the temporary halt leaves their request pending.

| Refusal or hold | WATCHER approval | Reason |
| --- | --- | --- |
| No version binding, incomplete target or snapshot reference, path outside the workspace, mismatched identity or snapshot hash, draw absent from the bound version | Closed | The immutable request cannot supply a verified handoff. A fresh, valid request can still be considered. `agents/watcher_dispatch.py:340`, `:389`; `agents/watcher_trigger_approval.py:875`. |
| Pointer or bound dataset rejected by dataset authority, or dataset shape or split rejected by the history builder | Closed | The version could not be verified or cannot supply the requested histories. `agents/watcher_dispatch.py:399`, `:502`; `utils/dataset_histories.py:120`. |
| Reservation refused, including a missing or invalid reservation file, protected range, or dataset mismatch under the reservation | Kept | The existing reservation rule may admit the same request on a later look after repair or an authorized release. It is checked again each time. `utils/dataset_histories.py:153`; `agents/watcher_dispatch.py:624`. |
| Missing history declaration, missing or incorrect Step 3 or Step 5 settings, invalid config pin, mismatched Step 5 pin, incompatible process freeze, or failure of the initial generated-history verification | Kept | These are repairable workspace or preparation conditions. The same request is revalidated before retry. `agents/watcher_dispatch.py:439`, `:509`. |
| Direct I/O error while preparing, or first step returns without reaching child intent and without a more specific prevention reason | Kept | The existing store still proves there was no launch intent and records the refusal once. `agents/watcher_dispatch.py:624`; `agents/watcher_trigger_approval.py:875`. |
| Prepared bytes fail a further integrity check at the first dispatch | Closed on an identity or verification refusal, kept on direct I/O error | An integrity refusal requires a fresh request; a direct I/O error can clear. `agents/watcher_dispatch.py:616`, `:635`. |
| Halt, busy at handoff, unavailable policy at handoff or unreadable person-answer evidence | Kept | These are temporary item 25 holds. The pre-step halt uses the same defer path. `agents/watcher_trigger_approval.py:793`, `:810`, `:853`. |
| Invalid history policy or policy changed, used or changed request, stale or mismatched grade, person rejected or already answered | Closed when a kept request fails its standing checks, or refused before approval | A kept approval cannot replace the original authority or evidence. Item 25 retains its existing distinctions for unavailable authority and receipt I/O. `agents/watcher_dispatch.py:324`, `:1250`; `agents/watcher_trigger_approval.py:605`, `:736`, `:853`. |
| First intent durable but journal or child identity ambiguous | Held for the owner | There may have been a launch. Inspect the named child journal and process state, then have the owner reconcile the approval before submitting a fresh request. `agents/watcher_trigger_approval.py:553`, `:590`. |

## Configuration order

1. In the Step 5 manifest, declare `holdout_history` in `default_params` alongside `lottery_data`. Confirm Step 3 declares `train_history` and `holdout_history` and Step 6 declares `lottery_history`. The request supplies actual paths to those fields. See `agents/watcher_dispatch.py:439`, `agent_manifests/full_scoring.json:117`, `agent_manifests/reinforcement.json:187` and `agent_manifests/prediction.json:180`.
2. Set `step2_apply` to `"on"` in the Step 3 and Step 5 manifests. Set Step 3's `config` and `survivors` to the verified pair and Step 5's effective `step2_config` to the same pin. These settings also affect ordinary invocations. The existing B35 test at `tests/test_b35_step2_pin_default.py:433` passes with shipped defaults and fails once these settings are applied. It is an activation consequence to account for when the settings are landed.
3. Run Chapter 13 in its existing actionable mode with `--pool-source sealed` and the intended `--dataset-pointer`. Use the corresponding sealed grading inputs and declare the primary arm via `--sealed-arm` when needed. That route supplies the version, SHA and requested draw, and the version must contain the draw and meet the existing Step 1 reservation check. Legacy mode is the Chapter 13 default and yields no binding for this route. See `chapter_13_orchestrator.py:415`, `:1418`, `:1444`, and `utils/dataset_histories.py:153`.
4. For automatic approval, make item 26's `agents.watcher_retrain_grade.read_trigger_authority` available under the existing item 25 approval policy, including the existing limits. That function supplies checked current and ordered grade evidence. Without it WATCHER waits as `AUTHORITY_UNAVAILABLE`. See `agents/watcher_trigger_approval.py:91`, `:313`, `:660` and `docs/exchange/to_gemini/X-M1-ITEM25_R1_ALPHA_REVIEW_REQUEST_trigger_approver.md:83`.
5. Set `retrain_histories.mode` to `"on"` in the WATCHER workspace policy last. Its shipped value is `"off"` (`watcher_policies.json:19`).

## Planted faults

Each mutant was applied in a separate temporary overlay using the replacement in `inputs_launcher/attack/faults_l114a.py:19`. Only the named test selection ran for that mutant. The unmutated cases all passed in the full histories file.

| Fault | Selection in `tests/test_retrain_histories.py` | Exit and count |
| --- | --- | --- |
| N12 drops the pre-step halt message to the store | `test_halt_during_history_build[watcher]` | 1, 1 failed |
| N13 allows person dispatch in watcher mode | `test_person_entries_refuse_when_watcher_approves` | 1, 2 failed, 2 passed |
| N14 allows explicit person CLI in watcher mode | `test_person_entries_refuse_when_watcher_approves[dispatch]` | 1, 1 failed |
| N15 accepts used, rejected or WATCHER-bound files | `test_explicit_dispatch_requires_unused_person_request` | 1, 3 failed |
| N16 dispatches unbound after the switch goes off during entry | `test_mode_off_after_entry_validation_refuses_dispatch` | 1, 1 failed |

## Verification

`bash /tmp/la59-proof/extra-proofs` ran the pytest commands below with `-q -p no:cacheprovider --tb=short` and separate temporary roots. Its red run uses `pytest_overlay.py` against the lz59 snapshot after the one context refit. The green file contains the previous 92 cases and this round's 28 new cases.

| Command or selection | Exit and counts |
| --- | --- |
| Refitted lz59, `tests/test_retrain_histories.py`, round test selection | 1, 20 failed, 8 passed, 92 deselected. Log `baseline-final.log`. The eight existing guard controls were green before the fix and tested red with mutations. |
| `tests/test_retrain_histories.py::test_recover_after_kill_at_first_step_boundary[old_approval_cut_journal]`, before tightening the check for pre-round records | 1, 1 failed. Log `red-old-journal.log`. |
| `tests/test_retrain_histories.py` | 0, 120 passed |
| `tests/test_watcher_trigger_approval.py` | 0, 232 passed |
| `tests/test_attack_s467a_b143_b144.py` | 0, 26 passed |
| `tests/test_why_report_flags.py::test_argv_builders_unchanged` | 0, 1 passed |
| `tests/test_watcher_dispatch_nollm_notify.py` | 0, 35 passed |
| `tests/test_watcher_b143_b144.py` | 0, 61 passed |
| `tests/test_watcher_b143_b144_proposal.py` | 0, 3 passed |
| `tests/test_b35_step2_pin_default.py::test_keep_other_manifests_have_no_bool_flag_args_and_apply_off`, twice in temporary copies | Shipped exit 0, 1 passed. Activation settings exit 1, 1 failed. The changed test inputs were the two manifests in step 2 above and the Step 5 declaration in step 1. |
| `python3 /tmp/la59-proof/mutations.py` | 0, 5 mutants caught; the individual pytest exit codes and counts are above |
| `bash /tmp/la59-proof/parity-run` | 0, 468 scenarios per tree, with calls to step stand-ins in 156 per tree. The item 25 part b program overlay was recovered with `git apply -R` on the attack's supplied `out/difference_against_item25b.diff`. The replay uses the attack probe with its scratch location changed to `/tmp/la59-proof` and explicit module paths for the overlays. `parity_cmp.py` reports 448 exact and 20 log-only matches per comparison. Removing just forced traceback frames matched all 468 per comparison. |
| `git diff --check -- . ':!AGENTS.md'` | 0 |

None of the six prohibited suites was needed or run. Proof used made-up inputs and no real data, training, pipeline step, worker or GPU. The owner still has the activation decision and the independent attack.

## READY

GAP 1. WATCHER still accepts differing version identities in the grade authority and the request binding when both pass their individual checks (`agents/watcher_trigger_approval.py:664`, `agents/watcher_dispatch.py:389`; l114a `test_h5`).

GAP 2. A hand-made person request can still name a version without proving release through `release_status` (`agents/watcher_dispatch.py:389`, `utils/dataset_release.py:578`; l114a `test_g1`).

GAP 3. A bound request first approved by a person after the switch is already off still takes the legacy unbound route (`agents/watcher_dispatch.py:407`; l114a `test_k5`).

GAP 5. Two concurrent invocations of explicit dispatch can still start with the same pending file (`agents/watcher_dispatch.py:1236`; l114a `test_w1`).

NIT 1. The history folder is still created before the step settings are checked, so a settings refusal may leave a folder (`agents/watcher_dispatch.py:497`; l114a `test_k6`).

NIT 2. The field `retrain_grade` still carries the version, snapshot and target (`agents/watcher_dispatch.py:374`; l114a, NIT 2).

Overlapping retrains can still share Step 3 scores and live model outputs (`agent_manifests/full_scoring.json:127`, `agent_manifests/reinforcement.json:192`; l114a `test_v7`). Chapter 13's standalone `--execute` and other dispatch step lists still use their existing routes (`chapter_13_triggers.py:877`, `:1185`, `agents/watcher_dispatch.py:597`; l114a `test_w2`). Approval recovery uses item 25's boot identity and keeps an ambiguous launch for owner review (`agents/watcher_trigger_approval.py:553`). Once a child intent is written, ordinary launch failure and reconciliation use item 25's existing paths (`agents/watcher_trigger_approval.py:860`, `:887`).

The package path requiring hand landing is `agents/watcher_agent.py` (`scripts/owner_land.py:86`). The activation manifest edits are separate and were made only in the B35 test's temporary proof copy.

SHA-256 of the ten changed package files and the two patches follows. `SHA256SUMS` also covers this READY file and excludes its own digest.


- `agents/watcher_agent.py` — `3834bbe8e6945739fcc8f1bae10eca78e9da0b08ea546b6890158c639780f1d7`

- `agents/watcher_dispatch.py` — `94ed8df529808f379bf911386b90a0ed3b852fb619f274566c93e3a229d1dfc1`

- `agents/watcher_trigger_approval.py` — `362ade373ffa6c495197ca1b51d06a800963f7cd3cc553b65b16c117a4112744`

- `chapter_13_orchestrator.py` — `b1f81dff35d012c876a794f21c087714bab6ebc73eeea2f6f1d91d7acb17dae0`

- `chapter_13_triggers.py` — `9a71fd5481d448b298bbe4974b1666a47aa799f5b6d227380ab6b02622205bbf`

- `tests/test_attack_s467a_b143_b144.py` — `2477b1088369197c4c750cceaf56abbf63425d4fefde83a8c779427d16a269d1`

- `tests/test_watcher_trigger_approval.py` — `86fbff8a9eaecfbdb63ec0eff7fb001d50e8f53b8b26a86ab7769eb1dff136d9`

- `tests/test_why_report_flags.py` — `8d1aebb2b2ae7ba3ada9bd18dc6421b7408ab96d5242dac581e25bca519ee345`

- `watcher_policies.json` — `648cd144c2a1198e8485204d0d4d2dc7dbc9126e54ce29643d8ac26b78101f84`

- `tests/test_retrain_histories.py` — `e595742142a15e9ef0f29b213df18971af5faa401f0ef474b346d4fb301d29ed`

- `docs/drafts/m1_item59_fix_20261224/package_la59.diff` — `6a753a16dd045e761a343894755546021dc66ff56c3ab6960e93096e76546085`

- `docs/drafts/m1_item59_fix_20261224/delta_since_lz59.diff` — `6ec973cd7db9e8dd1148512412b7acd7e6ad08ccbc219cacef5399cdf5b089e6`
