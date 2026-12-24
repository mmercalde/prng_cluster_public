## Prior record

Base: `231006a0f438aaa69a759aff390ee8e0b2982b51`. This READY is the next revision of `READY_lg25.md` (Codex cx-lg25, fix round 2, base `b6f5e60f32ebf1e0a4fb5e0bbe83dd460153a2a5`). It changes no line of the package. It adds what the round-2 READY does not say: attack l020a's findings, Gemini's review, and the record Gemini found missing from the request.

Searches, run 2026-12-24 on `231006a` (commands in `REPORT_s757a.md`, "Prior record"):

- S1 `git grep -lE 'item 25|ITEM25|trigger_approver|X-M1-ITEM25|watcher_trigger_approval' HEAD --` the catalog, `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, the to-do, backlog, leads, `docs/exchange`, `docs/TEAM_BETA_*`, `CLAUDE.md`: one file, `docs/TODO_CONSOLIDATED.md` (row B129).
- S2 `git grep -nE 'item 25|items? 2[56]\b|25/26' HEAD -- 'docs/TEAM_BETA_*'`: one line, `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:122`.
- S3 `git grep -nE 'lg25|l016a|l020a|cx-lg25|watcher_retrain_grade|read_trigger_authority' HEAD -- docs`: nothing. Item 25's build, attacks and review are not yet recorded in the repository.

Documents that decide or record the subject. The first four rows are in the request; the rest are the ones Gemini's finding 1 says the request missed. Each was read at the line given, on `231006a`:

| Document | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md:415` (row B129) | The switch, default `person`; "retrain moves to watcher after the per-swap check has landed, on sealed grading, with the cooldown and the cap" (owner 2026-12-10 10:23); Q2 to Q5 of the 09:54-10:00 answers (N = 3, cooldown of 3 graded draws, queue files obey the same switch); the activation checklist (B193 note, 2026-12-21) |
| `docs/TFM_SESSION_HANDOFF_20261210_ADDENDUM_2.md:20`, `docs/TFM_SESSION_HANDOFF_20261210_ADDENDUM_19.md:12` | Person default, cap and cooldown (cited by `READY_lg25.md`; not re-read) |
| `pool_contract.py:34`, `:45` | Regrade and withdrawal in the sealed grade contract |
| `READY_lg25.md`, "Item 26 handoff" | What item 26 must supply (`agents.watcher_retrain_grade.read_trigger_authority`); item 26 is not built |
| `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:63`, `:122` | The governing strategy: "Keep the B129 activation matrix current" (track 1, WATCHER activation); "25/26 as ruled" under B, complete M1 practice learning |
| `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:160` | The completion list is not a serial phase plan; respect the handoff's holds and dependencies |
| `CLAUDE.md:192` (section 1 rule 3), `CLAUDE.md:209` (rule 9) | WATCHER may start a run by itself within its registered switches and limits; every step records the sha256 of what it reads and writes. Gemini cited `:151-159`; on `231006a` the rules sit at `:192` and `:209` |
| `docs/CHAPTER_13_AUDIT.md:80-84` (B2), `:124` and following | A 3-5-6 retrain does not see the new draw (B2); the trigger-to-WATCHER path of the chapter |
| `docs/exchange/to_beta/X-B109-LIMITS_R1_ALPHA_REVIEW_REQUEST_watcher_loopback_limits.md:24` | Plan questions 2 to 5 (self-started retrains, N = 3, cooldown, request files) belong to the approver switch, row B129 |
| `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:384` | The S176-S179 stage rules superseded 2026-12-10 ("old beta era rules") |
| `docs/TODO_CONSOLIDATED.md:429`, `:430` (B143, B144), `:488`-`:490` (B202 to B204) | WATCHER after a halted step, Step 3 freshness; the M1 path rows. Gemini cited `:411`, `:430`, `:485-491` on an older to-do; the rows have moved |

Labels:

| Item | Label |
|---|---|
| The switch, `person` default, cap 3, cooldown 3 | ALREADY RECORDED (row B129) |
| l016a's findings and round 2's fixes | ALREADY RECORDED (`ATTACK_l016a_item25_fix.md`; `READY_lg25.md`, "Attack disposition") |
| l020a's GAP 2 (withdrawn draw) and GAP 3 (reboot block) | ALREADY RECORDED (`READY_lg25.md`, "FOR THE OWNER") |
| l020a's GAP 1 and NIT 1 to 4 | NEW in the repository (recorded in `ATTACK_l020a_item25_fix2.md`, landed with this set) |
| Gemini's seven findings and its Q3, Q4, Q6 answers | NEW |
| The documents of Gemini's finding 1 | ALREADY RECORDED in the repository; NEW to this item's record (table above) |
| CHANGES A RULING | none |

Not searched: VM101, SER8, the Kamrui outside this worktree, the rig hosts, the private repository, `logs/` (the owner's ruling file is git-ignored), project files outside the repository, the M1 list itself (not in the repository), `docs/exchange/from_beta/`.

## Base and what was run

- **Base:** `231006a0f438aaa69a759aff390ee8e0b2982b51`. Main moved from the package's base `b6f5e60` through B161 (`56515f3`, which changes `chapter_13_orchestrator.py`) and other commits.
- **The package on this base.** `package_i25_land.diff` is `package_lg25.diff` regenerated against `231006a`. Its +, - and context lines are the package's own, byte for byte; only the four hunk headers of `chapter_13_orchestrator.py` move (by 95 and 100 lines, B161's insertions) and the blob ids of that file change. `git apply --check` passes on a `git archive 231006a` tree. The eight files after applying have the sha256 listed in `landing_paths.txt`; all eight equal the hashes in the Gemini request's table, so the bytes Gemini read are the bytes that land.
- **No test has ever run on a base after `b6f5e60`.** The builder's and both attackers' runs were on `b6f5e60` trees. Gemini ran nothing. s757a ran nothing. The landing proof (`PROOF_LIST_i25.md`) is the first.
- Proof and scratch folders of this job: `/tmp/s757a.RoRndx` (archive trees, removed at the end of the job). The builder's scratch `/tmp/lg25.wMAluQ6N` and the attackers' folders are named in their records.

## What acts while the switch says `person`

`trigger_approver.retrain` ships at `person` (`watcher_policies.json:201-203`; limits `:205-208`). With `person`:

1. `agents/watcher_trigger_approval.py` is never imported. `_trigger_approval` returns before the import (`agents/watcher_dispatch.py:483-488`); Chapter 13 imports it only under `watcher` (`chapter_13_orchestrator.py:582`, `chapter_13_triggers.py:537`). Everything in "Stated limits" below therefore cannot act.
2. **Queue files wait.** `learning_loop` and `pipeline_rerun` files in `watcher_requests/`, and audit files of `AUDIT_ONLY_SCHEMA`, return `WAITING_FOR_PERSON`, stay in the folder unarchived and are not counted as processed (`agents/watcher_dispatch.py:559-562`, `:483-487`, `:675`). On `231006a` they ran `dispatch_learning_loop` at once with no person (HEAD `agents/watcher_dispatch.py:594-611`). This is the change B129 asked for (owner Q5, 2026-12-10). A waiting file is logged at every scan.
3. **Audit-only selfplay files** (`status: audit_only` or `record_only: true`) are archived as `REJECTED` and logged, on a dry run too (`agents/watcher_dispatch.py:547-552`). Gemini finding 2.
4. **A queue file that is not a JSON object** returns `INVALID` instead of raising `AttributeError`; an unreadable or invalid file is no longer archived on a dry run (`agents/watcher_dispatch.py:531-540`; on HEAD it was archived on every run, HEAD `:504-507`). Gemini Q6 item 2.
5. **Manual approve and reject** refuse a pending request that carries `bound_schema`, under `person` too, and print the person-mode line; `--reject` then exits 1 (`chapter_13_triggers.py:650-656`, `:666-669`, `:704-707`, `:1079`; `chapter_13_orchestrator.py:1506`). A plain person-mode pending request is approved and rejected as before. Gemini Q6 item 4.
6. **The policy file is read from disk** at each Chapter 13 trigger (`chapter_13_triggers.py:535`, `chapter_13_orchestrator.py:576`) and at each non-dry-run WATCHER scan (`agents/watcher_dispatch.py:482-483`, `:675`), not from the copy loaded at start. If `trigger_approver.retrain` is missing or invalid, `select_trigger_approver` logs `ERROR: Missing or invalid trigger_approver.retrain; using person` each time (`chapter_13_triggers.py:63`). WATCHER reads the file in its working folder (`Path.cwd()`), so a WATCHER started from another folder logs that error at every scan and stays at `person`. Gemini Q6 item 5.
7. **Chapter 13 requests** go through `write_trigger_request`; under `person` it writes the existing pending approval file, with provenance `trigger_only` where an unvalidated trigger used to be written (`chapter_13_orchestrator.py:580-651`).
8. B161's Step 1 write-back is untouched; the new block sits after it (Gemini Q6 item 6; read: `chapter_13_orchestrator.py:572-593`).

## Stated limits

Each acts only when `trigger_approver.retrain` is `watcher`, unless the line says otherwise. Lines are on `231006a` with the package applied.

### From attack l020a (round 2, the last; `ATTACK_l020a_item25_fix2.md` section 4)

| Point | What, file and line | Under `person` | Under `watcher` |
|---|---|---|---|
| GAP 1 | One read error on a request's receipt (for example "too many open files") refuses a good request for good: `except (ValueError, OSError)` returns `REQUEST_RECEIPT_INVALID` (`agents/watcher_trigger_approval.py:414-415`), not in `RETRYABLE` (`:27`); the decision is kept and later scans answer `ALREADY_DECIDED` (`:483-484`). Same point as Gemini Q3 | nothing | the request is lost; a notice is written; a later Chapter 13 cycle can write a new request |
| GAP 2 | A counted draw that leaves the verified history holds approval for good: `if draws.keys() - latest.keys()` returns no limits (`:263-265`); deleting the state holds too (`:214-217`). The price of round 2's BREAK fix. Same point as Gemini Q4 | nothing | no retrain is approved again until the draw returns or the owner rules on a withdrawal record |
| GAP 3 | An unresolved launch after a reboot blocks (`_reconcile`, `:359-382`, branch `:377-381`). READY_lg25's reason ("the journal may not show whether Step 5 ran") holds only when the last record is a Step 5 intent; the intent is written before the child starts. Gemini Q5: clearing without a charge when there is no Step 5 intent, and with one charge when there is, is sound after a confirmed reboot, and needs `docs/WATCHER_POLICIES_REFERENCE.md:140` changed. Not built | nothing | no retrain is approved until a person clears it; selfplay still runs |
| NIT 1 | The withdrawn-draw hold reports `AUTHORITY_UNAVAILABLE` (`:438`), the same reason as "item 26 missing"; the log line (`:264`) does not name the draw | nothing | the owner cannot see why approvals stopped |
| NIT 2 | `prior_decisions` has no upper bound and the whole state is rewritten each save (`:509`, `_save` `:225-235`); l020a measured 68 KB after 40 flips | nothing | the state file grows |
| NIT 3 | A request file gone before its turn is `REFUSED` with a `REQUEST_INVALID` notice (`lstat` at `:575` inside `:573-594`); round 1 said `ALREADY_DECIDED` | nothing | a notice for a race between two callers |
| NIT 4 | The same draw twice with different bindings holds approval (`:190-194`); no package test covers it; item 26 must list each draw once | nothing | approval held |

### From Gemini (X-M1-ITEM25 R1; each read at its line by s757a, agreeing with the lead's check unless said)

| Finding | What, file and line | Under `person` | Under `watcher` | s757a |
|---|---|---|---|---|
| F1 | The request's prior record missed governing documents | — | — | Confirmed. They are added in the table above. Several of Gemini's line numbers have moved on `231006a` (given there) |
| F2 | `process_chapter_13_request(..., dry_run=True)` archives and logs an audit-only selfplay file (`agents/watcher_dispatch.py:547-552`); its neighbours check `dry_run` (`:538`, `:560`) | acts, on a dry run only (`--process-requests --dry-run`, `agents/watcher_dispatch.py` CLI) | acts the same | Confirmed as written. **I disagree that it departs from main:** on `231006a` every routed request, a dry-run `DRY_RUN_OK` included, is archived and logged after routing (HEAD `agents/watcher_dispatch.py:615-620`, unchanged in the package at `:650-655`), and the package's own test is named `test_person_audit_only_selfplay_file_as_head` and pins the dry case (`tests/test_watcher_trigger_approval.py:759-764`). The docstrings at `:521` and `:670` were already untrue on main. Fixing it is a choice for both branches, not this package |
| F3 | WATCHER finds `watcher_requests/` from its own file (`agents/watcher_dispatch.py:676-679`) but the policy and approval store from the working folder (`:482`); Chapter 13 reads `policies_path` (`chapter_13_triggers.py:535`, `chapter_13_orchestrator.py:576`) and writes under the folder of `pending_approval.json` (`chapter_13_triggers.py:539`) | only the error log of item 6 above, when WATCHER starts in another folder | two components can read two policy files and two stores; when one says `person` and the other `watcher`, nothing launches (fails safe) | Confirmed |
| F4 | `RecursionError` from JSON nested past Python's limit is not caught by `process`'s outer handler (`agents/watcher_trigger_approval.py:649`), `_state` (`:212`), `_child_states` (`:325`), the receipt read (`:410-415`) or `read_trigger_policy` (`chapter_13_triggers.py:67-72`); only `_process_request` catches it (`:583`) | `read_trigger_policy` is called under `person` too (item 6 above); a nested `watcher_policies.json` would end the scan. On main the same file already fails Chapter 13's own `json.load` at start (`chapter_13_orchestrator.py:258-259`), and the file is a tracked, hand-edited settings file | a nested receipt, state or journal ends the scan before `watcher_requests/` | Confirmed; the `person` case is added here |
| F5 | `test_real_dispatch_step_order_and_child_journal` replaces `run_step` with a stub that writes the journal itself (`tests/test_watcher_trigger_approval.py:507-531`, stub at `:512-522`); the real hooks (`agents/watcher_agent.py:3763`, `:3791`, `:3860`) are never driven by the package's tests | nothing | `_charge` (`:339`, called at `:376` and `:566`) and `_reconcile` (`:359`) depend on journal events no package test produces | Confirmed by reading |
| F6 | A passing read error on a request file records a permanent `REQUEST_INVALID` refusal under the key `[path, null]` (`agents/watcher_trigger_approval.py:583-594`); the next good read uses the request's own key (`:478`), so the same file is later approved with the false refusal beside it | nothing | an orphan refusal and owner notice next to an approval | Confirmed |
| F7 | `test_stream_id_same_file_other_spelling` compares two calls without `is not None` (`tests/test_watcher_trigger_approval.py:767-776`); `manager.reject_request()` in the plain-Python test has no assertion (`:800`) | the reject assertion concerns `person` | — | Confirmed as read; test strength only |

### Gemini's answers as limits

- **Q3** (receipt read error): the same as l020a GAP 1. Gemini: need not hold landing at `person`; fix before `watcher` (a separate retryable reason). Stated limit.
- **Q4** (withdrawn draw): keep `:263-265` as it is; removing it brings back round 1's BREAK (a withdrawn hit reopened the cap). Gemini names three ways a counted draw can drop out of `counted_view` on today's grading, which s757a read and found as stated: (1) a `not_counted` or seal-damaged line in the release record holds that key's counted grades as evidence only (`pool_contract.py:1849-1857`); (2) an unreadable release record holds every key a bad line could name (`pool_contract.py:1870-1899`) — this one clears when the record reads again, so the hold lifts; (3) target-level seal damage hides an earlier line grade (`pool_contract.py:2548-2572`). Ways 1 and 3 are permanent. Whether item 26 passes those draws through as missing depends on item 26, which is not built. Stated limit; it needs an owner ruling on a withdrawal record before `watcher`.
- **Q6** (what acts under `person`): items 1 to 6 of Gemini's answer are written in "What acts while the switch says `person`" above, items 3 to 8.

## Before the switch goes to `watcher`

Row B129's activation checklist gets one line naming the six of these that act only under `watcher`: the receipt read error (GAP 1, Q3), the two working folders (F3), nested JSON (F4), the false refusal beside a later approval (F6), the untested child journal (F5) and the withdrawn draw (GAP 2, Q4). It is the list that exists; nothing is added to it but the line (`todo_edit.diff`). The other conditions stay as `docs/WATCHER_POLICIES_REFERENCE.md:163-168` states them: owner approval, item 26, the shared launch reservation and manual-approval follow-on, live sealed grading, practice refusals.

## FOR THE OWNER

Unchanged from `READY_lg25.md`: the withdrawn-draw hold, the reboot block, and `--no-llm` meaning WATCHER cannot approve retrains on that route. Added: Gemini's Q5 answer gives a rule for the reboot block, should he want it built later; and F2 is a choice for main's dry run as a whole.

## READY

LANDING SET R2-DOC: package lines unchanged; BREAK 0; stated limits: l020a GAP 1 to 3 and NIT 1 to 4, Gemini F2 to F7, Q3, Q4; Gemini F1 answered in the prior record.

Base: 231006a0f438aaa69a759aff390ee8e0b2982b51
Proof and scratch folders: `/tmp/s757a.RoRndx` (removed at the end of s757a). Folder of this set: `docs/drafts/m1_item25_landing_set_s757a/`.

Nothing here measures hit rate.
