# X-M1-ITEM25 R1 - Alpha review request to Gemini: who approves a Chapter 13 retrain, a person or WATCHER (M1 item 25, row B129)

Drafted by one Team Alpha agent (Claude, task s744a), 2026-12-24. It wrote none of the code under review. Codex built the package; two Claude agents attacked it (l016a, l020a). Gemini reviews it in Beta's place, under the owner's yes quoted under "Request".

## Prior record

**Searches run**, 2026-12-24, on main `b7c5e937406c26d4aa9eed63fa8958b56e7a4204`:

- S1 `git grep -nE 'item 25|ITEM25|trigger_approver|X-M1-ITEM25' HEAD -- docs/PROJECT_FILE_CATALOG.md 'docs/TB_RULING_*' 'docs/PROPOSAL_*' 'docs/CHAPTER_*' 'docs/*_AUDIT.md' docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange` (the `docs/TB_RULING_*` pattern also covers `docs/TB_RULING_REQUEST_*`): one line, row B129 at `docs/TODO_CONSOLIDATED.md:411`.
- S2 `git grep -lE 'B129' HEAD -- docs/exchange docs/TODO_CONSOLIDATED.md 'docs/PROPOSAL_*' docs/LEADS.md docs/BACKLOG.md`: the to-do, `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md`, five files in `docs/exchange/from_beta/` and eight in `docs/exchange/to_beta/`. Of these only `docs/exchange/to_beta/X-M1-ITEM21_R1_ALPHA_REVIEW_REQUEST_record_only_requests.md:68` was read: item 21 quotes row B129 on request files in `watcher_requests/` obeying the same switch.
- S3 `git grep -nE 'Gemini' HEAD -- docs/TODO_CONSOLIDATED.md`: the standing rulings at `:237` (every Gemini request opens with a prior record; a relay that copies the tree does not run on VM101 during a timed proof) and the relay note at `:58`.
- The builder's and both attackers' own prior records are in the records folder: `READY_lg25.md` (first section), `ATTACK_l016a_item25_fix.md` and `ATTACK_l020a_item25_fix2.md` (first sections).

**Documents that decide or record the subject**

| Document | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md:411` (row B129) | WATCHER as the autonomous operator. The 2026-12-10 notes in that row: a `trigger_approver` block in `watcher_policies.json`, default `person`; "retrain moves to watcher after the per-swap check has landed, on sealed grading, with the cooldown and the cap" (owner 10:23); a refused retrain and a second roll-back to the same model both count toward N = 3 (owner 10:50) |
| `docs/TFM_SESSION_HANDOFF_20261210_ADDENDUM_2.md:20`, `docs/TFM_SESSION_HANDOFF_20261210_ADDENDUM_19.md:12` | The person default, the cap of three and the cooldown (cited by `READY_lg25.md`, not re-read here) |
| `pool_contract.py:34`, `:45` | Regrading and withdrawal in the sealed grade contract (cited by `READY_lg25.md`) |
| `READY_lg25.md`, section "Item 26 handoff" | What item 26 must supply: `agents.watcher_retrain_grade.read_trigger_authority`. Item 26 is not built |

**Labels**

| Item | Label |
|---|---|
| The switch, its default `person`, the cap and the cooldown | ALREADY RECORDED (row B129 and the two handoffs above) |
| Attack l016a's findings and their fixes in round 2 | ALREADY RECORDED (`ATTACK_l016a_item25_fix.md`; `READY_lg25.md`, "Attack disposition") |
| Attack l020a's three GAPs and four NITs | ALREADY RECORDED (`ATTACK_l020a_item25_fix2.md` section 4); stated below as limits |
| The code that carries out the switch, under review here | NEW |
| Row B161 landed on main after the package was built and touches `chapter_13_orchestrator.py` | NEW (see "Base commit") |

Nothing here is CHANGES A RULING.

**Not searched:** VM101, SER8, the rig hosts, the private repository, project files outside the repository, `logs/` (the owner's ruling file is git-ignored and is not in this review copy), and the Beta reviews in `docs/exchange/from_beta/` (the relay leaves that folder out of the copy).

## Request

- Owner approval: Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list"
- He said yes to the advisor's proposal, word for word: "Let Codex build Beta-class items too, with a different reviewer. A Claude agent attacks the code, and Gemini reviews it in Beta's place. The builder and the reviewer stay different models, which is what your rule protects." (The second part of "both", raising SER8 from three to five Codex jobs, does not concern this review.) The advisor, not the owner, named item 25 as one of the two trial items under that yes (10:34 AM). Ruling file lines 5416 to 5426.
- **Review class:** BEFORE COMMIT. This is WATCHER launch-path code (who may start a Chapter 13 retrain, Steps 3, 5 and 6). Gemini's review is not binding and holds nothing. The lead verifies each finding at its cited line; the owner decides what is done with it.
- **Base commit:** `b7c5e937406c26d4aa9eed63fa8958b56e7a4204` (main). The package was built and tested on `b6f5e60f32ebf1e0a4fb5e0bbe83dd460153a2a5`. It applies cleanly on the base commit (`git apply --check`, then `git apply`, checked by the drafting agent). Seven of its eight files come out byte for byte as the builder's READY lists them. The eighth, `chapter_13_orchestrator.py`, differs because row B161 (`56515f3`, sealed grade write-back, default off) landed in between; the package's own changed lines in that file are the same on both bases (compared line by line). No test has been run on the base commit; see "Proof".
- **This review copy** is a clone of main at the time the lead builds it: `b7c5e93`, or a later main commit that changes none of the eight files (the build script checks every file's sha256 and refuses otherwise). When this was drafted, main was `74952394c6bab7cb41b2b538484d4bd4f6da1906`: the base commit plus one documents-only exchange commit (X-M1-ITEM20 R1). On top, uncommitted: `package_lg25.diff` applied, this request, and the records folder `docs/drafts/item25_gemini_r1_20261224/`. Line numbers below are those of this copy unless a line says otherwise. The attack reports cite the package's line numbers on `b6f5e60`; they are the same for every file except `chapter_13_orchestrator.py`, where lines after `:451` sit about 100 lower in this copy (for example the READY's `:485` is `:584` here).

### Files under review (after the package is applied)

| File | On the base commit? | Lines (base) | sha256 in this copy |
|---|---|---|---|
| `agents/watcher_trigger_approval.py` | no, new | 651 | `aa4c81531562c3262a25e943cae2c455fe0cd8da30fbcb81cd5a738bcfd9fc07` |
| `agents/watcher_dispatch.py` | yes | 1,046 (1,012) | `ab546d04c790bb4250aaba51d742ecf038953c008d2a35d0fe5eaa3bd9852dfe` |
| `chapter_13_orchestrator.py` | yes | 1,546 (1,513) | `5fd411372d101527140a4bffd8ca96fa179a515a50e8b1aa3f8f35fefede2615` |
| `chapter_13_triggers.py` | yes | 1,126 (1,080) | `5bc6d4afd120d2805ccb0a6ed6785a1c1a120d5074ab292aabd178985ee2407e` |
| `watcher_policies.json` | yes | 218 (210) | `b987dc62a0ca7b028e03cdceb695bb113bf8925fcf96efbcac8aa7a107b5e58d` |
| `docs/WATCHER_POLICIES_REFERENCE.md` | yes | 264 (211) | `87263cb10cbafa699eec3457ee666058e319c2b6beb016d63ae0944f3e54a07f` |
| `tests/test_watcher_trigger_approval.py` | no, new | 1,014 | `db4503505c2cac61a3fa092b4dea1662042992914fbaf490b21a7de81c7c6e24` |
| `tests/test_watcher_safety_repairs.py` | yes | 679 (678) | `f9530041ae0cd84dcd413a5af13e257db9340aed89b85c4eaf9df6f54b670954` |

Records, in `docs/drafts/item25_gemini_r1_20261224/`:

| File | What it is | sha256 |
|---|---|---|
| `package_lg25.diff` | The whole change against `b6f5e60`. Read this first | `4e8b79991b0ce43e84840f577c961254af92583d01f69cd42d7bf21afd16111c` |
| `delta_lg25.diff` | Fix round 2 alone, on top of fix round 1 | `ffa9cbb2a0a85fb8c979bc9b411337cda2f5769d164f8f9bd1d711f831352729` |
| `READY_lg25.md` | The builder's report, fix round 2 (Codex, cx-lg25) | `902bcac0a9a1cb8c5b7ce8103e57ff16fb66289aebff9ff5b7202147bc68e110` |
| `ATTACK_l016a_item25_fix.md` | Attack on fix round 1 (Claude agent l016a) | `c2a489ceac484dcdaffdfac1a41e94c6f4ef853b36152de8a696d0a5487418a2` |
| `ATTACK_l020a_item25_fix2.md` | Attack on fix round 2, the last (Claude agent l020a) | `b0bf0d2ee2a4d98e7323912fcaf2ee1b50291c138507d0fda8b085a6e386cdaa` |
| `test_attack_l016a.py.txt` | l016a's test file, renamed so that no stray `.py` sits in the tree | `efb25f0b3f28618fe973fff4ad1210c23eefc055fc401bc0d27483db159cc2c4` |
| `test_attack_l016a_adapted.py.txt` | l016a's file as l020a adapted it to round 2's rules | `ffb742a887bf3e3d9ffcee0fe1b1c687f08f083a0c83e6b1c7e6684fe0b0c07c` |
| `test_attack_l020a.py.txt` | l020a's test file | `b388f9312a6801ed92e1e52b6d91ce46864dc6ee585e9f38e842746e1844b56f` |

The attacks' run logs are not in this copy. Please reach your own answers from the code first; the attack reports are each one reader's opinion.

## What is built

- **The switch.** `watcher_policies.json:201-203`, `trigger_approver.retrain`, ships at `person`. `trigger_approval_limits` (`:205-208`) holds `max_streak` 3 and `cooldown_graded_draws` 3. `select_trigger_approver` (`chapter_13_triggers.py:58-65`) returns `person` for a missing or invalid value.
- **Chapter 13 writes the request.** In the orchestrator (`chapter_13_orchestrator.py:572-593`) every former call of `request_approval` now goes through `write_trigger_request` with a provenance (`:613-653`). Only when the switch says `watcher` and the action is `learning_loop` does it attach a grade reference, and then `request_approval` (`chapter_13_triggers.py:534-545`) writes a bound request through the new module instead of the single pending slot.
- **Manual approve and reject** are refused when the switch says `watcher`, or when the pending request is a bound one (`chapter_13_triggers.py:650-656`, `:666-669`, `:704-707`); `--reject` then exits 1 (`:1079`, `chapter_13_orchestrator.py:1506`).
- **WATCHER's queue.** `learning_loop` and `pipeline_rerun` files in `watcher_requests/` no longer run through the old dispatch (the removed branch was at base `agents/watcher_dispatch.py:594-612`). They go to `_trigger_approval` (`agents/watcher_dispatch.py:477-505`, `:545-564`): under `person` they wait (`WAITING_FOR_PERSON`); under `watcher` they go to the new module. Each queue scan first calls it once (`:674`).
- **The approver** (`agents/watcher_trigger_approval.py`, new): one claim (`claim`, `:102`), a durable state (`_state`, `:211`; `_save`, `:225`), the counted draw history from item 26 (`_verified_snapshot`, `:165`; `_track`, `:254`), cap and cooldown (`_limits`, `:137`; `_charge`, `:339`), the reasons a request is refused or waits (`_reason`, `:385`; `RETRYABLE`, `:27`), launch with a child journal (`_launch`, `:526`; `_reconcile`, `:359`), and the entry `process` (`:606`).

## What is not built

- **Item 26** (`agents.watcher_retrain_grade.read_trigger_authority`). Without it every WATCHER approval waits as `AUTHORITY_UNAVAILABLE`. The contract item 26 must meet is in `READY_lg25.md`, "Item 26 handoff".
- The other B129 conditions before the switch may be set to `watcher`: the cross-process reservation and daemon manual-approval follow-on after B119 and B109, live sealed grading and practice refusals (`READY_lg25.md`, "Queue writers, refit and hand landing"; `docs/WATCHER_POLICIES_REFERENCE.md:163`).
- `pipeline_rerun` (full rerun, Steps 1 to 6) is refused under `watcher`; only Steps 3, 5 and 6 can be approved (`SCOPE`, `STEPS`, `agents/watcher_trigger_approval.py:21-22`).
- **The switch ships at `person`.** On landing day no WATCHER approval path acts.

## Proof

Nobody has run a test on the base commit `b7c5e93`. All numbers are on `b6f5e60`, CPU only, one test file at a time.

| Run | Who | Result |
|---|---|---|
| `tests/test_watcher_trigger_approval.py` on the package | builder; l020a | 88 passed, 0 failed (both) |
| the same file on round 1's code | builder; l020a | 13 failed, 75 passed (the 13 new round-2 cases) |
| the same file on plain `b6f5e60` | l020a | 6 passed, 82 failed (the module does not exist there) |
| `tests/test_watcher_safety_repairs.py` (script) on the package | builder; l020a | 21 of 21, exit 0 |
| the package's version of that file on plain `b6f5e60` | l020a | 20 of 21, exit 1 (R3-SCAN: 3 halt call sites, 4 expected) |
| collection with the approver import unavailable | builder | 88 collected (before localizing the imports: 1 error, 0 tests) |
| l016a's attack file on the package | builder; l020a | 28 passed, 3 failed as delivered; 30 passed, 1 failed adapted (the one left is l016a's GAP 4, a stated limit) |
| l020a's attack file | l020a | 28 passed, 1 failed on the package (its GAP 1); 14 passed, 15 failed on round 1's code |
| round 1's test file with only draw names changed to dates, on the package | l020a | 75 of 75 |
| person approve and reject under a Python without pydantic | builder; l020a | work |

Peak memory in l020a's runs: about 82 MB. Not run by anyone: the other test files that import a changed module, and the landing proof. Tests in l020a's file named `observe_` or `limit_` record behaviour; green there does not mean wanted.

## Stated limits (the attacker's own sense)

From `ATTACK_l020a_item25_fix2.md` section 4. The attacker's verdict: BREAK 0, GAP 3, NIT 4, ready for Gemini, with the three GAPs stated. All three fail safe: a retrain does not start when it could have. None acts while the switch says `person`.

1. **GAP 1. One passing read error on a receipt loses a good request for good.** If the receipt cannot be read during one scan (the attacker's case: too many open files), the request is refused as `REQUEST_RECEIPT_INVALID` and later scans never look at it again. Round 1 launched it on the next scan; the same error on the request file itself does recover. Cause, per the attacker: `agents/watcher_trigger_approval.py:414-415` treats every read error like damaged content, and that reason is not in `RETRYABLE` (`:27`). A notice is left, and a later cycle can write a new request. The attacker's fix direction: treat a read error on the receipt as a pending reason. Test: `test_passing_read_error_does_not_lose_a_good_request[receipt]` (`test_attack_l020a.py.txt:82`), red.
2. **GAP 2. A counted draw that disappears for good stops WATCHER's approvals for good.** A plain miss withdrawn after one retrain; twelve draws and a new hit later, nothing is approved, and deleting the state does not help. It is the price of round 2's fix of l016a's BREAK (`_track`, `:262-264`). By reading `pool_contract.py:1391-1395` the attacker expects it to be rare; the real grader was not run. Test: `test_observe_hold_is_permanent_even_after_a_new_real_hit` (`:45`). The builder states the same to the owner (`READY_lg25.md`, "FOR THE OWNER").
3. **GAP 3. An unresolved launch blocks after a reboot, and the stated reason is only partly true.** The READY says the journal may not show whether Step 5 ran. The attacker: that holds only when the last record is a Step 5 intent, because the intent is written before the child starts (`agents/watcher_agent.py:3737`, `:3750`; `agents/watcher_loop.py:185-194`). After a reboot with no intent, a Step 3 intent and a Step 5 intent, all three block (`test_limit_unknown_child_after_reboot`, `:109`); selfplay still runs (`:120`). Code: `_reconcile`, `agents/watcher_trigger_approval.py:359-384`.
4. **NIT 1.** The notice for a withdrawn draw reads `AUTHORITY_UNAVAILABLE`, as when item 26 is absent; neither notice nor log names the missing draw (`:147`).
5. **NIT 2.** Kept earlier decisions (`prior_decisions`) have no upper bound, and the whole state file is rewritten each time: 68 KB after 40 flips, against 10 KB in round 1 (`:134`).
6. **NIT 3.** A request file gone when its turn comes is now `REFUSED` with a `REQUEST_INVALID` notice; round 1 said `ALREADY_DECIDED` and recorded nothing (`:141`). Only two callers racing for one queue file cause it.
7. **NIT 4.** The same draw listed twice with different details (for example under two streams) now holds approval; round 1 took the later row. The READY's handoff says so; no package test covers it (`:66`).

Also stated by the builder: `--no-llm` means WATCHER cannot approve Chapter 13 retrains on that route; the request stays pending with `HUMAN_CHECK_UNAVAILABLE` (`docs/WATCHER_POLICIES_REFERENCE.md:133`).

## Scope

In scope: whether the change keeps retrains under a person while the switch says `person`; whether the cap and cooldown hold under `watcher`; the three GAPs; whether the changed Chapter 13 and dispatch lines act under `person`; whether the tests compare what they say. All of it can be answered by reading.

Out of scope: the owner's rulings on the switch, its default, the cap of three and the cooldown; item 26, which is not built; B109, B119 and row B161's own behaviour (landed and reviewed separately); `agents/watcher_agent.py` (not in the package); the sieve, the pipeline steps and any hit rate.

TFM is judged only by whether its prediction pools hit more often than `k/1000` on draws the sieve never saw. This change governs who may start a retrain. Please apply no state-recovery test.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`. Please give a `file:line` for each claim about the code.

**Q1. Can a retrain start that a person did not approve, while the switch says `person`?** Follow every route that can start Steps 3, 5 and 6 or a full rerun: the orchestrator's request sites (`chapter_13_orchestrator.py:572-653`), `request_approval` (`chapter_13_triggers.py:534-545`), `approve_request` and `reject_request` (`:650-707`), the queue path (`agents/watcher_dispatch.py:477-505`, `:545-564`, `:674-698`), and the early returns of `process` (`agents/watcher_trigger_approval.py:606-616`), and the person-mode wait in `_trigger_approval` (`agents/watcher_dispatch.py:482-487`). Include a missing, invalid or unreadable policy file, a policy changed between the two reads in `process` (`:610` and `:614`), and a bound request left from a time the switch said `watcher`. Out of scope: `agents/watcher_agent.py --approve`, which a person runs.

**Q2. Under `watcher`, can the cap of launches or the cooldown be passed by any order of grades, withdrawals or restarts?** Read `_limits` (`:137`), `_verified_snapshot` (`:165`), `_track` (`:254-312`), `_charge` and `_charge_cycle` (`:339-352`), `_refresh_streak` (`:353`), `_reconcile` (`:359-384`), `_decide` (`:473`), `_launch` (`:526`) and `process` (`:606-651`). Consider regrades, late grades, withdrawals, repeated draws, stream and dataset changes, a reboot between intent and child start, a deleted or half-written state, and two callers. Out of scope: whether item 26 will supply true history; assume it meets `READY_lg25.md`, "Item 26 handoff".

**Q3. GAP 1 (stated limit 1): fix before landing, or limit?** `agents/watcher_trigger_approval.py:409-415` and `RETRYABLE` (`:27`). Is the attacker's account right? Out of scope: other read errors that already recover.

**Q4. GAP 2 (stated limit 2): fix before landing, or limit?** `_track`, `:262-264`, and `pool_contract.py:1391-1395`. Is the attacker's account right, and can it happen on today's grading? Out of scope: the design of a withdrawal record (a tombstone), which would need an owner ruling.

**Q5. GAP 3, in the attacker's wording:** "After a reboot, may an unresolved launch clear itself when the journal holds no Step 5 intent, and count as one charge when it does?" Read `_reconcile` (`:359-384`), `_child_states` (`:317`), `ApprovalStepHook.intent` (`:466`), `agents/watcher_loop.py:185-194` and `agents/watcher_agent.py:3737-3750`. Out of scope: a recovery command.

**Q6. Does any changed line of `chapter_13_orchestrator.py`, `chapter_13_triggers.py` or `agents/watcher_dispatch.py` act while the switch says `person`, beyond what `READY_lg25.md` says?** The changed lines are the package's hunks in those three files. Candidates to check, not claims: queue `learning_loop` and `pipeline_rerun` files that used to run now wait (`agents/watcher_dispatch.py:559-562`); an invalid queue file in a dry run is no longer archived (`:533-540`); manual approve and reject refuse a bound request also under `person` (`chapter_13_triggers.py:650-656`); `--reject` exit codes (`:1079`; `chapter_13_orchestrator.py:1506`); the policy file read on each `learning_loop` request (`chapter_13_triggers.py:535`); the error logged for a missing switch (`:63`); the new block sits after row B161's write-back (`chapter_13_orchestrator.py:451-463`). Out of scope: row B161 itself.

**Q7. Do the tests compare what they say they compare?** In `tests/test_watcher_trigger_approval.py`: the person cases (`:102`, `:760`, `:786`, `:882`, `:996`), the history-hold cases (`:900`, `:913`), the round-2 cases (`:921-1004`), and the child-journal case (`:507`); in `tests/test_watcher_safety_repairs.py`, R3-SCAN (four halt call sites, `:619`). Does any assertion pass whatever the code does? Which missing case matters most? Out of scope: the attack files' `observe_` and `limit_` tests, which record behaviour by design.
