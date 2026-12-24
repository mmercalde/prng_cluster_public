## Prior record

Base: `b6f5e60f32ebf1e0a4fb5e0bbe83dd460153a2a5`. The first command, `git rev-parse --short=7 HEAD`, returned `b6f5e60` with exit 0. Scratch and builder test logs are under `/tmp/lg25.wMAluQ6N`. Landing proofs were outside this build.

- Ran `git grep -ilE 'trigger_approver|B129|watcher_retrain_grade|item 25' HEAD` across `docs/PROJECT_FILE_CATALOG.md`, the ruling and ruling-request files, proposals, chapters and audits, the consolidated to-do, backlog, leads and exchanges. The search returned 18 paths. Read the governing material at B129 in `docs/TODO_CONSOLIDATED.md:399`, the supersession note in `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:384`, and the B109/B129 boundary in `docs/exchange/to_beta/X-B109-LIMITS_R1_ALPHA_REVIEW_REQUEST_watcher_loopback_limits.md:24`. The round-one READY's prior record indexes the earlier search.
- **ALREADY RECORDED.** B129 governs the switch. The handoff records the person default and the three-draw cap and cooldown in `docs/TFM_SESSION_HANDOFF_20261210_ADDENDUM_2.md:20` and `docs/TFM_SESSION_HANDOFF_20261210_ADDENDUM_19.md:12`. The sealed grade contract describes regrading and withdrawal in `pool_contract.py:34` and `:45`. The round-one READY and attack record the proposal, legacy pending and interruption rulings.
- **NEW.** The attack's missing-history case and round-two fixes and evidence are recorded below. Complete history replaces the incremental handoff described in round one's READY. **CHANGES A RULING.** None.
- Searched queue writers with `git grep -n 'watcher_requests' HEAD -- '*.py' '*.sh' ':!logs/**' ':!data/**' ':!predictions/**'` and checked the production hits below. The host archives, private repository, unlanded implementation manifests, live datasets and original ruling files were outside the search.

## Attack disposition

| Point | Disposition and regression |
| --- | --- |
| BREAK 1 | **Fixed.** A snapshot missing any recorded draw cannot authorize a launch. This restores the first build's missing-history guard while allowing an earlier slot to be filled. Tests at `tests/test_watcher_trigger_approval.py:900` and `:913` reproduce the fourth-launch path after a withdrawn hit and the separate shortened-feed path. See `agents/watcher_trigger_approval.py:254`. |
| GAP 1 | **Fixed.** Canonical draw order governs both streak and cooldown across stream changes. Backfilled draws before approval retain their true positions. A historical hit before the charged streak neither opens it nor repeats the cap notice. The at-cap and in-cooldown cases are at `tests/test_watcher_trigger_approval.py:921`. See `agents/watcher_trigger_approval.py:158` and `:254`. |
| GAP 2 | **Fixed.** A valid late grade can fill an earlier slot. Existing charge positions and the approval's draw are remapped together. An earlier late grade cannot advance cooldown and the test then demonstrates release at the third subsequent draw. See `tests/test_watcher_trigger_approval.py:936` and `agents/watcher_trigger_approval.py:254`. |
| GAP 3 | **Fixed.** An unreadable file, directory or dangling link is recorded as an invalid request. An unreadable receipt is recorded as invalid. The scanner continues to the independent request in all four cases. See `tests/test_watcher_trigger_approval.py:947` and `agents/watcher_trigger_approval.py:571`. |
| GAP 4 | **Limit.** An unresolved child intent holds approval across reboot. A new boot establishes the old child is gone, while the journal can still lack the evidence needed to tell whether Step 5 ran and whether a charge is due. Clearing the hold safely needs an outcome and authority contract. The original and adapted attack both reproduce it. See `agents/watcher_trigger_approval.py:359`, attack section 2 and `test_g1_unknown_child_after_reboot_recovers`. |
| GAP 5 | **Fixed.** First write a recoverable empty store, then the initialization marker, then substantive state. The first write can fail and retry without stranding the store. The existing test that deletes initialized state still holds approval. See `agents/watcher_trigger_approval.py:211` and `tests/test_watcher_trigger_approval.py:804`, `:973`. |
| NIT 1 | **Fixed.** Rejected audit-only Selfplay emits its existing decision log entry as well as archiving. The test checks the logged status. See `agents/watcher_dispatch.py:546` and `tests/test_watcher_trigger_approval.py:996`. |
| NIT 2 | **Fixed.** Unknown queue types with audit flags return to the existing unknown-type route. The canonical Chapter 13 audit artifact still receives the existing WATCHER refusal. See `agents/watcher_dispatch.py:554` and `tests/test_watcher_trigger_approval.py:486`, `:996`. |
| NIT 3 | **Fixed.** Retry stores the superseded decision under its approval ID in `prior_decisions` within the same durable state. The test follows a notice to its original decision after approval. See `agents/watcher_trigger_approval.py:509` and `tests/test_watcher_trigger_approval.py:1004`. |
| NIT 4 | **Fixed.** Approver imports are local to tests or helpers requiring them. With the approver import intentionally unavailable, collection goes from one error to 88 cases. See `tests/test_watcher_trigger_approval.py:10`, `:619`, `:645`, `:707` and `:769`. |
| NIT 5 | **Fixed in the record.** With `--no-llm`, WATCHER retrain requests stay pending with a notice under ruling G3. The owner list below and `docs/WATCHER_POLICIES_REFERENCE.md:133` state the consequence. The attack's `test_g3_llm_switched_off` passes in both attack runs. |

The missing-history check is the weakened check identified in attack section 5. The assertion changes listed there remain in their round-one form. B3 requires workspace-wide counters, B4 explicitly requires four halt helper call sites, G3 requires accepted provenance for the actionable control, and G4 requires switching to person before approving a legacy retrain. The ABSTAINED case retains its G8 pending outcome and zero-launch assertion. The busy test still checks retry on the same request under G8. The manual refusal assertion still keys on the required person-mode instruction. The stream-change tests now supply complete history and assert the exact cap and cooldown reasons in addition to counting launches. See `tests/test_watcher_trigger_approval.py:150`, `:214`, `:534`, `:652`, `:776` and `tests/test_watcher_safety_repairs.py:619`.

## Item 26 handoff

Item 25 calls `agents.watcher_retrain_grade.read_trigger_authority(root=root)` under the workspace claim with the resolved workspace `Path`. Return `None` while current authority is unavailable. The successful mapping contains `current`, `grades` and `charges`. The provider independently verifies the exact current counted primary grade, current publication, seal and receipt. The request and its sibling receipt can supply the cycle correlation before cycle history is written. Use the explicit loop cycle ID or the orchestrator's UTC `started_at` fallback. See `chapter_13_orchestrator.py:485` and `agents/watcher_trigger_approval.py:52`, `:76`, `:114` and `:165`.

- Each grade has `cycle_id`, `stream_id`, `dataset_version`, `dataset_sha256`, `draw_id`, `grade_id` and `grade_state`. The draw ID is `YYYY-MM-DD:midday` or `YYYY-MM-DD:evening`. The stream digest covers the normalized dataset pointer, normalized sealed ledger and primary arm. The grade digest covers state, arm, record digest, ledger line and membership hit. The current entry adds `grade_ref`, `seal_ref`, `seal_sha256`, `receipt_ref` and `receipt_sha256`. See `agents/watcher_trigger_approval.py:24`, `:52` and `:165`.
- Return the complete verified counted history across stream and dataset changes, with `GRADED_HIT` or `GRADED_MISS` ordered by draw date and by midday before evening. The last entry matches current on all seven binding fields. Use the same draw ID for a regrade. Place a newly counted late draw at its chronological position. Identical bindings for a repeated draw count once. A missing previously counted draw or conflicting bindings hold approval. A confirmed withdrawal therefore keeps WATCHER on hold pending full verified history or a separate withdrawal and charge-reconciliation ruling. See `agents/watcher_trigger_approval.py:158`, `:165` and `:254`.
- Charges use stable `id`, `cycle_id`, `draw_id` and a `kind` of `refused_retrain` or `same_model_rollback`. The first kind uses the original approval cycle for that same approved retrain, so it charges once. The second requires a stable `model_id` and charges on the second rollback to that model. See `agents/watcher_trigger_approval.py:193`, `:284` and `:339`.

## Builder verification

All test commands ran in the foreground, one file at a time, with `CUDA_VISIBLE_DEVICES=` and `PYTHONDONTWRITEBYTECODE=1`. The scratch logs are named below.

| Run | Exit and counts |
| --- | --- |
| `python3 /tmp/lg25.wMAluQ6N/probe.py red`, final test file with the round-one modules exported from the staged patch. The selector covers the 13 new behavior cases in the table. Log `red-final.txt`. | Exit 1. 13 failed and 75 deselected. |
| `python3 -m pytest -p no:cacheprovider -q tests/test_watcher_trigger_approval.py`. The plain-Python control in this file starts `python3 -S` and covers person writer, approve and reject. Log `green.txt`. | Exit 0. 88 passed. |
| Missing-module collection probe using pytest `--collect-only` before localizing imports, then `python3 /tmp/lg25.wMAluQ6N/probe.py collect` after. Logs `collect-red.txt` and `collect-green.txt`. | Before exit 2, one collection error and zero tests. After exit 0, 88 collected. |
| `python3 tests/test_watcher_safety_repairs.py`. Log `safety.txt`. | Exit 0. 21 of 21 gates passed, including R3-SCAN with four halt call sites. |
| `PYTHONPATH="$PWD/tests:$PWD" python3 -m pytest -p no:cacheprovider -q inputs_launcher/attack/tests/test_attack_l016a.py`. Log `attack.txt`. | Exit 1. 28 passed and 3 failed. The failures are GAP 4, the GAP 5 fixture dropping its own grade stub when the failure patch exits, and the NIT 3 probe looking only at current decisions. |
| Same pytest command with `/tmp/lg25.wMAluQ6N/test_attack_l016a_adapted.py` as the test file. The temporary copy supplies valid dates for the older draws, restores authority before the GAP 5 retry and checks retained decision IDs for NIT 3. Log `attack-adapted.txt`. | Exit 1. 30 passed and 1 failed. The remaining failure is GAP 4. |
| `python3 /tmp/lg25.wMAluQ6N/package.py` exported the eight package paths and ran `git apply --check` and `git apply` against clean base-path copies and then against the reconstructed round-one tree. | Exit 0. Both patch sequences give the same eight working files byte for byte and match their file modes. |

## Queue writers, refit and hand landing

- The production queue writer found is `Chapter13TriggerManager.request_selfplay` at `chapter_13_triggers.py:913`, with its write at `:954`. No production creation of pending retrain or full-rerun queue files was found. The archive writers are `agents/watcher_dispatch.py:827` and `agents/watcher_agent.py:5075`. The separate Chapter 13 pending-slot writer is `chapter_13_triggers.py:546`.
- Item 21 shares the producer and consumer seams in `chapter_13_orchestrator.py` and `chapter_13_triggers.py`. B109's final package lists `watcher_policies.json` and the Chapter 13 outcome follow-up in `docs/drafts/watcher_b109_20261210/PACKAGE_B109_FINAL.md:112` and `:166`. Item 26 must meet the handoff above. B119 and B109 precede the WATCHER agent follow-on. The supplied round-one file-ownership record leaves the remaining unlanded manifests unverified.
- The eight package paths include zero hand-landed files under `scripts/owner_land.py:85`. Activation remains subject to item 26, the post-B119/B109 cross-process reservation and daemon manual-approval follow-on, live sealed grading, practice refusals and the other B129 conditions. See `docs/WATCHER_POLICIES_REFERENCE.md:163`.

## FOR THE OWNER

- The conservative withdrawal response holds approval whenever verified history omits a recorded draw. Supporting automatic recovery after a confirmed permanent withdrawal would require an explicit tombstone with provenance and a rule for replaying cooldown, streak and charges. See `agents/watcher_trigger_approval.py:262`.
- An unresolved launch intent continues to block after reboot. A recovery command would need a way to establish the Step 5 outcome, to record any charge, and to authorize the clearance. See `agents/watcher_trigger_approval.py:359`.
- `--no-llm` means WATCHER cannot approve Chapter 13 retrains on that route. The request stays pending with `HUMAN_CHECK_UNAVAILABLE` and needs a fresh cycle with a completed human-review check. See `agents/watcher_trigger_approval.py:400` and `docs/WATCHER_POLICIES_REFERENCE.md:133`.

## READY
FIXED R2: BREAK 1 of 1; GAP 4 fixed, 1 stated as limits; NIT 5 fixed, 0 stated as limits

Item file hashes follow. The folder manifest covers the report and both patches.

```text
ab546d04c790bb4250aaba51d742ecf038953c008d2a35d0fe5eaa3bd9852dfe  agents/watcher_dispatch.py
aa4c81531562c3262a25e943cae2c455fe0cd8da30fbcb81cd5a738bcfd9fc07  agents/watcher_trigger_approval.py
6415552e671bdbe9b26b0de4fff4cc729fac6998cc911e332e9ea742b93688a2  chapter_13_orchestrator.py
5bc6d4afd120d2805ccb0a6ed6785a1c1a120d5074ab292aabd178985ee2407e  chapter_13_triggers.py
87263cb10cbafa699eec3457ee666058e319c2b6beb016d63ae0944f3e54a07f  docs/WATCHER_POLICIES_REFERENCE.md
f9530041ae0cd84dcd413a5af13e257db9340aed89b85c4eaf9df6f54b670954  tests/test_watcher_safety_repairs.py
db4503505c2cac61a3fa092b4dea1662042992914fbaf490b21a7de81c7c6e24  tests/test_watcher_trigger_approval.py
b987dc62a0ca7b028e03cdceb695bb113bf8925fcf96efbcac8aa7a107b5e58d  watcher_policies.json
```
