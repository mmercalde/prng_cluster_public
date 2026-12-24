# Attack l016a on fix round 1 of M1 item 25 (Codex fix cx-lf25)

## Prior record

**Base.** `git rev-parse --short=7 HEAD` = `665e8b4`. `sha256sum -c --quiet SHA256SUMS_lead` in `~/l016a_inputs`: exit 0, no line printed. Test trees are `git archive b6f5e60`.

**Searches run.**
- `git grep -lE 'trigger_approver|B129|watcher_retrain_grade' HEAD -- docs/PROJECT_FILE_CATALOG.md 'docs/TB_RULING_*' 'docs/PROPOSAL_*' 'docs/CHAPTER_*' 'docs/*_AUDIT.md' docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`: one proposal, the to-do and twelve exchange files. They are listed as hits; I did not read them.
- `git grep -niE 'backfill|graded late|late grad|withdrawn' HEAD -- docs/TODO_CONSOLIDATED.md docs/CHAPTER_13_AUDIT.md docs/BACKLOG.md docs/LEADS.md`: I read the matching lines, cut short, and none is about the approver's draw history.
- Read: the fix READY, attack l005a, the fix brief's notes, rulings and case tables, the delta, the whole new module, and the grade states in `pool_contract.py`.

| Item | Label |
| --- | --- |
| B1 to B4, G1 to G11, N1 to N3 | ALREADY RECORDED: `ATTACK_l005a.md` |
| An intent with unknown child identity blocks approval (GAP 4) | ALREADY RECORDED: fix READY, "FOR THE OWNER". NEW: it also blocks after a reboot |
| BREAK 1, GAP 1, 2, 3 and 5, all NITs | NEW |
| CHANGES A RULING | none |

**Not searched:** VM101, SER8, the rigs, the private repository, `logs/`, the original ruling files (I used the brief's wording), Beta's review texts, unlanded packages.

## Result

**BREAK 1, GAP 5, NIT 5. Not ready for Gemini.** The four BREAKs of the first attack are fixed, and no ruling in the brief is broken. The one BREAK is new: the fix removed a check that the first build had. The switch ships at `person`, so nothing below except NIT 1 and 2 acts on landing day.

## 1. The patches

- `package_lf25.diff` on `b6f5e60`: check and apply exit 0. The eight file hashes in READY match.
- First build plus `delta_lf25.diff` gives the same tree as the package. No file differs.
- `package_lf25.diff` passes `git apply --check` on a `git archive HEAD` (`665e8b4`) tree.
- The delta touches seven files, all in the item. `agents/watcher_agent.py`, `miner/` and `utils/owner_notice.py` are untouched.

## 2. New findings

My tests are in `tests/test_attack_l016a.py`. They assert the wanted behaviour, so red is a finding. "Module" is `agents/watcher_trigger_approval.py` on the package tree.

### BREAK 1. A counted hit that is later withdrawn keeps the cap open, and a fourth retrain launches

- **Case** (`test_g9_hit_withdrawn_from_history`): three self-started retrains with no hit, so the cap is reached. Draw 8 is graded a hit and the streak goes to 0. Draw 8 is then no longer counted, so the list has draws 1 to 7 and 9 to 11, all misses. A fourth retrain launches. By the grades as they now stand, three retrains in a row had no counted hit.
- **First build:** it stops with "Authoritative counted draw history lost its recorded prefix", and nothing launches. The fix removed that check.
- **Cause:** `_track` (module `:222`) never drops a recorded draw that is missing from the list. READY's handoff tells item 26 to return only final counted draws marked hit or miss, so item 26 has no way to report a withdrawal.
- **Can it happen?** From reading `pool_contract.py`: a draw can be released as not counted (`:160-167`), and a graded line whose bytes changed or vanished becomes `ERROR_SEAL_DAMAGED`, not counted. I did not run the real grader.
- **Also lost with that check:** the module no longer notices when item 26 returns a shortened history (`test_g9_history_loses_recorded_draws`; it stopped on the first build). READY's handoff allows a partial list, so I do not count this separately.
- **Fix direction:** let the handoff carry a "no longer counted" state for a known draw, and recompute from it. Or refuse when a recorded draw inside the returned range is missing.

### GAP

**GAP 1. Older draws that arrive with a new stream count as new draws.** If the new stream's list starts with draws the state never saw, they get the newest positions. An old hit among them reopens the cap, and three of them end the cooldown. Both cases launch a retrain that should be refused (`test_b3_new_stream_brings_its_own_older_draws_cap`, `..._cooldown`). READY forbids item 26 to send such a list, but nothing in the module checks it. `draw_id` is `date:session`, so the module could compare dates.

**GAP 2. A draw counted late stops all approvals for good.** Draws 1, 2 and 4 are counted, then draw 3 is, and the list is in date order as READY asks. The module raises "Authoritative counted draws are out of order" (`:237`) on every scan and writes no refusal (`test_late_counted_draw_in_chronological_list`). `ERROR_SEAL_UNPROVEN` is documented as regraded by a later version, so a late count looks possible. READY asks both for date order and for unseen draws to be new ones; a late draw cannot satisfy both. The first build stopped too. It fails safe.

**GAP 3. G7 is fixed for damaged content only.** A request file that cannot be opened, a folder or a dead link with a request's name, or a receipt that cannot be opened still stops every later request, with only a log line (`test_g7_bad_file_variants`, four red). A cut-short file, a file that is not UTF-8 and a damaged receipt are handled.

**GAP 4. A launch intent without a child record still blocks after a reboot, and no command clears it** (`test_g1_unknown_child_after_reboot_recovers`). READY lists the block for the owner. After a reboot no child of the old boot can still run, so that part could clear itself. READY's first line says "0 stated as limits"; this is one.

**GAP 5. A failed first save blocks approvals for good.** The new marker `state.initialized` is written before `state.json` (`:200`). If that first `state.json` write fails, for example on a full disk, every later scan says "Approval state missing after initialization", although nothing was ever decided (`test_g6_marker_only_after_failed_first_save`). The marker is new in this fix. It fails safe.

### NIT

- **NIT 1.** A rejected audit-only selfplay file is archived as on HEAD, but the `REJECTED` line that HEAD appends to `watcher_decisions.jsonl` is not written (`test_n1_rejection_is_logged_as_head`; HEAD side from reading `agents/watcher_dispatch.py:617-619` on `b6f5e60`). It acts with the switch at `person`.
- **NIT 2.** An audit-only queue file of an unknown type waits for good. HEAD archives it as `UNKNOWN_TYPE` (HEAD side from reading). It acts with the switch at `person`; I know of no writer of such files.
- **NIT 3.** When a waiting request is tried again, its earlier decision record is overwritten, so the earlier notice names an `approval_id` that no record holds (`test_retry_keeps_the_record_its_notice_names`; module `:466`).
- **NIT 4.** The package's test file now imports the new module at the top. On a plain tree it gives one collection error and no per-test result. The first build's file gave 50 separate failures.
- **NIT 5.** With the language model switched off (`--no-llm`), every request ends as `HUMAN_CHECK_UNAVAILABLE`, so WATCHER can never approve one. This follows ruling G3, but READY's owner list should say it.

## 3. The four BREAKs of the first attack

Each new test named here is red on the first build and green on the package.

| Point | First attack's case now | My variation | New test |
| --- | --- | --- | --- |
| B1 | Fixed. `/usr/bin/python3` without pydantic: reject gives `rejected` and approve (launch stubbed) gives `completed`, as on the plain tree; the first build raised (`logs/plain_python.log`) | A full person cycle with the whole `agents` package made unavailable, in three proposal cases: green | `test_person_commands_and_writer_use_plain_python`, `test_person_cycle_does_not_import_approval_module` |
| B2 | Fixed | Another live process holds the claim: the request is written, then launched once the claim is free. A request written during a retrain gets a recorded `COOLDOWN` | `test_orch_trigger_while_claim_is_held_is_not_lost` |
| B3 | Fixed | Two streams alternating over 13 draws: 3 launches. A new stream with older draws: GAP 1 | `test_cap_survives_stream_change`, `test_cooldown_survives_stream_change`, `test_stream_id_same_file_other_spelling` |
| B4 | Fixed. The count is four, with the reason in a comment | The gate file run on three trees (section 6) | R3-SCAN itself |

The first attack's own file on the package: 32 passed, 4 failed. Three of the four look up the old name of the limits block. With that name changed, only `test_real_acceptance_engine_accepts_WAIT` is red. That test shows the engine accepts a WAIT, which is why G2 is handled in the orchestrator.

## 4. GAPs and NITs that READY calls fixed

| Point | Verdict | Checked by |
| --- | --- | --- |
| G1 | Fixed for a child that has ended; see GAP 4 | Run, with a real killed process: Step 3 is not charged, Step 5 is charged once |
| G2 | Fixed | Run: WAIT writes no request; an accepted FULL_RESET is refused as `PROPOSAL_ACTION_MISMATCH`; person mode still asks the person |
| G3 | Fixed as ruled: pending, recorded, one notice | Run: server down, and model switched off |
| G4 | Fixed in Chapter 13. `watcher_agent.py --approve` stays for the follow-on, as briefed | Run: refused under WATCHER; works again after switching back; a full-search request can still be approved |
| G5 | Fixed | Run (first attack's case) |
| G6 | Fixed; see GAP 5 | Run (first attack's four cases) |
| G7 | Partly fixed: GAP 3 | Run, six variants |
| G8 | Fixed | Run: a waiting request is refused after a newer draw and after a reboot |
| G9 | Fixed for hit to miss and miss to hit; see BREAK 1 | Run |
| G10 | Fixed | Run: three kinds of bad history; selfplay still runs |
| G11 | Written down; two holes, BREAK 1 and GAP 2 | Read |
| N1 | Fixed except the log line (NIT 1) | Run |
| N2 | Stated as a limit, with the manual route named | Read |
| N3 | Fixed | The package's test, two cases |

## 5. Behaviour changes and changed assertions

**Changes beyond the points of the first attack:** the removed history check (BREAK 1); queue types `full_pipeline` and `step_6_only` again end as `UNKNOWN_TYPE`, as on HEAD; Chapter 13's refusal text is reworded. The rest follows a ruling or an attack point.

**Person mode against the plain tree** (`tests/probe_person.py` of the first attack): the only differences left are the ruled wait for retrain and rerun files, dry runs that no longer archive those files or damaged ones, and a JSON list that is `INVALID` instead of an error.

**Every changed or removed assertion in the first build's test file:**

| Test | Before | After | Weaker? |
| --- | --- | --- | --- |
| `test_current_final_grade_binding` | `outcome == "refused"` for all fields | `"pending"` for `ABSTAINED`, else `"refused"` | No: follows G8; "no launch" is still asserted |
| `test_request_commitment_and_manual_commands` | text has `WATCHER-bound` | text has `require person mode` | No |
| `test_stop_after_approval` (2 lines) | `limits["primary"]` | `limits["global"]` | No: B3 |
| `test_cap_charges_duplicate_grades_and_counted_hit` (3 lines) | `limits["primary"]` | `limits["global"]` | No: B3 |
| `test_audit_artifact_and_selfplay_control` | written with `trigger_only` | written with `accepted` | No: G3 |
| `test_legacy_pending_during_switch_and_busy_retry` (setup only) | approve under WATCHER; a second request after busy | switch to person first; the same request is tried again | No: G4, G8 |

In `tests/test_watcher_safety_repairs.py` one assertion changed: `len(calls) == 3` became `== 4`. No assertion was removed without a replacement. No test covered the removed history check.

## 6. Files opened, and test runs

**Real files:** none opened by the package's tests. They work in a temporary folder with invented names, and the approver's grade source is replaced. The module reads `watcher_policies.json`, `pending_approval.json`, its own folder and `/proc/sys/kernel/random/boot_id` (`:45`). `tests/test_watcher_safety_repairs.py:50` only looks whether `/tmp/agent_halt` exists, as before. After all runs the package tree equalled a fresh one, apart from the test files and git folder I added.

CPU only, one test process at a time. No process was killed for memory; the peak was about 83 MB for the two package files.

| File | Plain `b6f5e60` | First build | Package |
| --- | --- | --- | --- |
| `tests/test_watcher_trigger_approval.py` (package version) | 0 passed, 1 collection error | 44 passed, 31 failed | **75 passed, 0 failed** |
| the same file, first build's version | 0 passed, 50 failed | 50 passed | not run |
| `tests/test_watcher_safety_repairs.py` (script) | 21 of 21, exit 0 | 20 of 21, exit 1 (R3-SCAN) | **21 of 21, exit 0** |
| my `tests/test_attack_l016a.py` | not run | 8 passed, 23 failed | 17 passed, 14 failed |

- READY reports 25 red on the first build. My 31 are those 25 plus 6 older cases whose assertions changed.
- My 14 red cases are BREAK 1 (2), GAP 1 (2), GAP 2 (1), GAP 3 (4), GAP 4 (1), GAP 5 (1), NIT 1 to 3 (3).
- The safety file needs git history. Each scratch tree got an empty `git init` folder that points at this repository's objects. Before that, four of its gates said UNAVAILABLE in all three trees.

**Left out:** `tests/test_grading_link.py` and `tests/test_ll6_inference_bundle.py`, on instruction. I did not rerun the other files that import a changed module; the landing proof must cover them.

## 7. Before Gemini

Fix round 2, the last one allowed, should take BREAK 1. GAP 1 and GAP 2 sit in the same function and the same handoff text, so they belong with it. GAP 3 and GAP 5 are small. GAP 4 can be stated as a limit.

Nothing here measures hit rate.
