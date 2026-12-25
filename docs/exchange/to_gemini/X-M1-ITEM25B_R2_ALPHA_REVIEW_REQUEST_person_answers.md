# X-M1-ITEM25B R2 - Alpha review request to Gemini: item 25 part b, the final code (the person's answer, the hand-over and the kept approval), M1 item 25; row B225

Drafted by one Team Alpha agent (Claude, task s808a), 2026-12-24, on main `a5a3b07`. It wrote none of the code under review and changed no `+` or `-` line of any package. Your R1 of this thread is `X-M1-ITEM25B_R1_GEMINI_REVIEW.md` (sha256 `c59649b2aa5c3e5cfd88cdeaadec1d0fd3627a9ca3784ccba4e1af67363e9d2e`), on the request `X-M1-ITEM25B_R1_ALPHA_REVIEW_REQUEST_approver_fixes.md` (sha256 `5587b5cb2f3f55ece3b77ea8105dcb3d2fadd6b741c4b3cda6e363d23d77ac65`); both are in the records folder of this copy. Since R1, Codex built four more rounds (cx-lq25, cx-lx25, cx-ly25, cx-lm25), and three Claude agents attacked them (l087a, l101a, l109a). **This review reads everything since your R1: `delta_since_r1.diff`.** Item 25 part a is on main (`169096a`) and is not under review.

## Prior record

**Searches run**, 2026-12-24, on main `a5a3b074644ecb64f3845094180e8f792252e289`. "The record set" means `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (the glob also covers `docs/TB_RULING_REQUEST_*`), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md` and `docs/exchange/`.

- S1 `git grep -lE 'trigger_approver|B129|audit_only' HEAD -- <the record set>`: 36 files. Outside `docs/exchange/`: `docs/CHAPTER_13_AUDIT.md`, `docs/CHAPTER_13_LIVE_FEEDBACK_LOOP.md`, `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md`, the three `docs/PROPOSAL_WATCHER_KPI_GOVERNANCE_STATES_*` files, `docs/TB_RULING_S176` to `S179`, `docs/TODO_CONSOLIDATED.md`. Matched lines only. The S176 to S179 stage rules on `audit_only` are marked superseded by the owner on 2026-12-10 (`docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:384`).
- S2 `git grep -lE 'ITEM25B|POLICY_UNAVAILABLE|PERSON_ANSWER_UNAVAILABLE|PERSON_REJECTED_DRAW|cx-lm25|lm25|l109a|l101a|graded_at_utc' HEAD -- <the record set> docs/drafts`: three files, each for `graded_at_utc` only (`docs/drafts/console_v1/O0_RECONCILIATION_20261130.md`, `docs/drafts/item6_v1/READY_ITEM6_LANE_D_20261130.md`, `docs/exchange/from_gemini/X-B179-FINAL-GRADE-TARGET_R1_GEMINI_REVIEW.md`); none about this package. Neither R1 of this thread nor any round after it is on main.
- S3 `git ls-tree --name-only HEAD docs/exchange/to_gemini/ docs/exchange/from_gemini/` and `git grep -nE 'ITEM25' HEAD -- docs/exchange/GEMINI_LEDGER.md`: seven Gemini threads, all R1 (B123-D3, B179, B39, M1-ITEM19, M1-ITEM25, M1-ITEM45, M1-ITEM7); the ledger's only item 25 line is `:9`, X-M1-ITEM25 R1.
- S4 `/bin/grep -nE '^\| (B129|B143|B144|B224|B225) ' docs/TODO_CONSOLIDATED.md`: rows at `:442`, `:456`, `:457`, `:536`, `:539`; row B225 (`:539`) read whole: item 25 part a, DONE `169096a`.
- S5 commits since part a that touch the five files of the package: `8b4c015` (item 45: `agents/watcher_dispatch.py`, `chapter_13_orchestrator.py`), `2de7765` (item 7: `chapter_13_orchestrator.py`); `a5a3b07` touches none.
- The builders' and attackers' own prior records are the first sections of `READY_lm25.md`, `ATTACK_l101a.md` and `ATTACK_l109a.md` in the records folder.

**Documents that decide or record the subject**

| Document | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md:539` (row B225) | Item 25 part a, DONE `169096a`; the switch ships at `person` |
| `docs/TODO_CONSOLIDATED.md:442` (row B129) | WATCHER as the autonomous operator, owner 2026-12-10 |
| `docs/TODO_CONSOLIDATED.md:536` (row B224) | Chapter 13 takes one failed look at a file for "no file"; same kind of fault, outside this package |
| `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192` | The review route, quoted under "Request" |
| `docs/exchange/to_gemini/X-M1-ITEM25_R1_ALPHA_REVIEW_REQUEST_trigger_approver.md`; `docs/exchange/from_gemini/X-M1-ITEM25_R1_GEMINI_REVIEW.md` | Gemini's review of part a |
| `docs/drafts/item25_gemini_r1_20261224/READY_lg25.md`, "Item 26 handoff" (as cited by `READY_lm25.md` and `ATTACK_l109a.md` section 5) | The written hand-over from item 26 |
| `CLAUDE.md` section 1 rule 3; rule 9 | WATCHER may start a run by itself within its registered switches; file hashes are policy |

**Labels**

| Item | Label |
|---|---|
| Your R1 findings 1 to 6 and Q3 to Q6 | ALREADY RECORDED (your R1 review); what became of each, below |
| l087a's GAP 1 to 6 | ALREADY RECORDED (`ATTACK_l087a.md`; state from `ATTACK_l101a.md` section 1 and `READY_lx25.md`); below |
| l101a's BREAK 1, 2, GAP 1 to 7, NIT 1 to 3 | ALREADY RECORDED (`ATTACK_l101a.md`, "Findings"); state from `ATTACK_l109a.md` section 1 |
| l109a's BREAK 1, GAP 1 to 5, NIT 1 and 2 | ALREADY RECORDED (`ATTACK_l109a.md`, "Findings"); NEW to the master list |
| The code since your R1 | NEW to review |
| The switch stays at `person` | ALREADY RECORDED (`watcher_policies.json:201-203`; row B225) |
| Anything that changes a ruling | none found |

**Not searched:** VM101 beyond this worktree, the Kamrui, SER8, the rigs, the private repository, project files outside the repository, `logs/` (the owner's words below are copied from R1's request and from the drafting brief, not read in the ruling file), the relay's program (not read), the builders' evidence (`/tmp/lm25-evidence`) and the attacks' probes.

## Request

- Owner approval: Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list"
- (a) He said yes to the advisor's proposal, word for word: "Let Codex build Beta-class items too, with a different reviewer. A Claude agent attacks the code, and Gemini reviews it in Beta's place. The builder and the reviewer stay different models, which is what your rule protects." The second part of "both" (the number of Codex jobs) does not concern this review. Ruling file lines 5416 to 5426.
- (b) That trial named two items, items 25 and 52 (2026-12-23 10:31 AM). **Item 25 is one of them**; part b is item 25's fix round after Gemini's first review, so it needed no widening.
- (c) The same route stands in the workflow v1.4a, which the owner approved on 2026-12-23. `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192`, word for word: "Preserve the reported review routes: Codex-built code receives independent Claude attack and Gemini review (not Beta); Gemini-built code receives independent Claude attack and Beta review; other packages follow their existing authorized review classification. Do not silently substitute a reviewer to clear a queue."
- (d) **The route's yes stands as in R1** (the line above and (a) to (c)). Beside it, the owner's word of 2026-12-24 2:52 PM, "yes", to the advisor's question "Do I have your yes for one more small fix round each on items 25 part b, 18 and 43?". This second word names the round (cx-lm25), not the review.
- **Review class:** BEFORE COMMIT. The package changes WATCHER's request dispatcher (`agents/watcher_dispatch.py`), the trigger approval module (`agents/watcher_trigger_approval.py`) and Chapter 13's request writer (`chapter_13_triggers.py`, `chapter_13_orchestrator.py`), which together decide whether WATCHER launches Steps 3, 5 and 6. Gemini's review is not binding and holds nothing. The lead verifies each finding at its cited line; the owner decides what is done with it.

### Base commit and the copy

- **Base: `f6f5ec32b38e78d76aea1ea6ba46aae39496a81b`** (main). Item 41 is about to land beside this review; it changes `agents/watcher_agent.py` and none of the five files of the package. Item 25 part a is on main since `169096a`.
- **The copy** is the base with `package_lm25.diff` applied (66 hunks in five files), nothing committed. The build script first checks the five files' sha256 on the base against their values on `a5a3b07` (below, "before"), and the five results against `READY_lm25.md` ("after"). On `a5a3b07` (s808a, `git archive` tree, `git apply --check -v --whitespace=error-all`, exit 0) every hunk applies in place, with no offset, and the five results equal READY's list.
- **The diff under review is `delta_since_r1.diff`** (97,698 bytes, 41 hunks): part b as you reviewed it in R1, applied on `a5a3b07`, against the copy. It holds rounds lq25, lx25, ly25 and lm25 together. Per file: `agents/watcher_dispatch.py` 2 hunks (+5 −4), `agents/watcher_trigger_approval.py` 13 (+324 −37), `chapter_13_orchestrator.py` 3 (+9 −3), `chapter_13_triggers.py` 10 (+71 −19), `tests/test_watcher_trigger_approval.py` 13 (+1316 −13). How it was made: part b as reviewed (`delta_part_b_on_item20.diff`, 45 hunks) does not apply on `a5a3b07` at one hunk, the import of `chapter_13_orchestrator.py`, because item 7 rewrote the import above it; its two leading context lines and its header were refitted (`partb_r1_refit_on_a5a3b07.diff`), the other hunks moved (`agents/watcher_dispatch.py` hunks 2 to 8 by +8; `chapter_13_orchestrator.py` hunks 2 to 5 by +5, 6 by +19, 7 by +31). A line comparison of every added and removed line of the two diffs (391 lines) shows no difference. Three files of part b as reviewed equal R1's copy byte for byte (`agents/watcher_trigger_approval.py` `2572518877aa1b297997de02f742bdc31b25e1674481d40a4ce1766b6ae1c229`, `chapter_13_triggers.py` `49479ec8e086f14bbbffec5ca6931d798b31b8f9b0b69f2abc03b2e83d0e9310`, the test file `8c836e69554c684232361246b5d9ac1fd9b4a162902aa184168a5bf8bedca5ca`; R1 request, "Files in the copy"); the other two differ from R1's copy only by items 7 and 45. Applying `delta_since_r1.diff` to that tree gives the copy's five files exactly.
- **Line numbers in this request are those of the copy.** `git diff` in the copy shows the whole of part b; please read the rounds since R1 from `delta_since_r1.diff`. `agents/watcher_agent.py` is not in the package; places in it are given on `a5a3b07`, and item 41 may move them (find them by the function `_archive_pending_approval`).
- **No test has been run on this base**, by anyone; see "Proof".

### Files in the copy

| File | Lines | Hunks since R1 | sha256 before (`a5a3b07`) | sha256 in the copy |
|---|---|---|---|---|
| `agents/watcher_dispatch.py` | 1059 | 2 | `5f3548c67ef02e471afe555486376abdf1e4753b038a623b347cb2d4388a5170` | `6340a8e54c98978c78fcfeec69b94eb6d9eecdf4ff20a232c114d7b805319440` |
| `agents/watcher_trigger_approval.py` | 950 | 13 | `aa4c81531562c3262a25e943cae2c455fe0cd8da30fbcb81cd5a738bcfd9fc07` | `283d2a1add0716a7dfbfcbb66605a3b64b8b08a157f2cf72bfb3d65af817031d` |
| `chapter_13_orchestrator.py` | 1593 | 3 | `f2dccc03deed308c87103e77ba12c33953ae0f4b553dc98ebd0ecf4277252319` | `0e66480f71cf574f862ff00881abfa89fb4f6cfc35d914c712cae8579c3d886d` |
| `chapter_13_triggers.py` | 1187 | 10 | `5bc6d4afd120d2805ccb0a6ed6785a1c1a120d5074ab292aabd178985ee2407e` | `a4b7ae86fb02ff126afc709c2faafcffc1ac6fa19c131bdea88a548272ca3ee8` |
| `tests/test_watcher_trigger_approval.py` | 2529 | 13 | `db4503505c2cac61a3fa092b4dea1662042992914fbaf490b21a7de81c7c6e24` | `86fbff8a9eaecfbdb63ec0eff7fb001d50e8f53b8b26a86ab7769eb1dff136d9` |

`watcher_policies.json`, `docs/WATCHER_POLICIES_REFERENCE.md` and `tests/test_watcher_safety_repairs.py` are not in the package; they are main's.

Records, in `docs/drafts/item25b_gemini_r2_20261224/`. Your R1 review is here and not in `docs/exchange/from_gemini/`, because the relay leaves that folder out of the copy (`docs/exchange/GEMINI_RELAY_PROTOCOL.md`, section 3).

| File | What it is | sha256 |
|---|---|---|
| `delta_since_r1.diff` | The diff under review. Read this first | `e575db38e29f32ccb8245330a9b366ee2a162272edd0978ed8ae414ec116d917` |
| `package_lm25.diff` | The whole of part b on part a, as it lands | `111955dc7ea83c969c8ea549d541405ed026ca74e5d5befc052461b6b416092c` |
| `READY_lm25.md` | The last builder's report (Codex, cx-lm25) | `277999a66f2922e532081f282c3ac6ae310609758eecf9be6bbbe84d1d989a8d` |
| `ATTACK_l101a.md` | Attack on round ly25 (Claude agent l101a) | `bd89f53431675803264d0702f83855086e87b7e5ce9215249f21b4703376c8d2` |
| `ATTACK_l109a.md` | Attack on round lm25 (Claude agent l109a) | `1f534066a22f05c872d5b49c8387134325c4387827fdb56655e0c3360fc9bafd` |
| `X-M1-ITEM25B_R1_ALPHA_REVIEW_REQUEST_approver_fixes.md` | R1's request | `5587b5cb2f3f55ece3b77ea8105dcb3d2fadd6b741c4b3cda6e363d23d77ac65` |
| `X-M1-ITEM25B_R1_GEMINI_REVIEW.md` | Your R1 review | `c59649b2aa5c3e5cfd88cdeaadec1d0fd3627a9ca3784ccba4e1af67363e9d2e` |

Please reach your own answers from the code first; each attack report is one reader's opinion.

## What became of each point of your R1

| R1 point | What happened, and where in the copy |
|---|---|
| Finding 1, prior record | Answered by this request's "Prior record". Not code. |
| Finding 2, an unreadable policy at the hand-over used up the approval | **Fixed.** `prevention()` reads strictly and returns `POLICY_UNAVAILABLE` on `OSError`, `ValueError` or `RecursionError` (`agents/watcher_trigger_approval.py:732-736`); before the intent nothing is charged (`:757-761`); the cooldown is charged only with the intent (`:776-778`); after the intent and before the first child `defer()` puts the approval and the cooldown back (`:767-773`, `:779-781`, `:798-799`); the next look takes the kept approval up again (`:667-668`, `:687-692`); the scan stops after it (`:942-943`). Tests `tests/test_watcher_trigger_approval.py:1300`, `:1411`, `:1543`, `:1571`, `:1602`. |
| Finding 3, a deep policy passes the reader and fails in `digest` | **At the hand-over: fixed** (`agents/watcher_trigger_approval.py:735`; test `:1377`). In `process`, the policy is now read and digested inside the claim (`:896-900`): a policy that fails either ends the look as "nothing to do" (`0` or `WAITING_FOR_PERSON`) with no log line of its own and no notice; nothing launches. No depth cap in `read_trigger_policy` (`chapter_13_triggers.py`). |
| Finding 4, `read_jsonl` lacks `RecursionError` | **Not changed.** `agents/watcher_loop.py` is in no round. |
| Finding 5, test assertion gaps | **Fixed in the tests:** (a) `tests/test_watcher_trigger_approval.py:1222-1223`; (b) `:1036-1059` (`read_hits`); (c) the real `run_step` path with a `Popen` failure and a refusal at the first and at a later child, `:515-602`. |
| Finding 6, two person-mode differences missing from READY | The READY of that round was replaced; `READY_lm25.md`, "Disposition" point 5, gives the person comparison of this package (108 cases). |
| Q3, the store follows the start folder | **Not changed;** still a stated limit (`agents/watcher_dispatch.py:495-498` reads the policy from the program, the store from `Path.cwd()`). |
| Q4, a never-readable request is never told; a named pipe | **Not changed.** |
| Q5, deep `state.json`, journal and policy | Policy at the hand-over: fixed (above). The others **not changed**. |
| Q6, OBJECTION (THEORETICAL): the eight policy-path faults and A9 uncaught | **Fixed in the tests** in round lq25 (each fails a named test; `ATTACK_l087a.md` section 7). |

## What became of l087a's six gaps

l087a attacked round lq25. State from `ATTACK_l101a.md` section 1 (on ly25) and `ATTACK_l109a.md` section 1 (on lm25).

| l087a | State in the copy |
|---|---|
| GAP 1, a kept approval starts after the person answered the same draw | **Closed for every way l101a and l109a tried,** with one road left: l109a BREAK 1 (below). The look for his answer is `_person_prevention` (`agents/watcher_trigger_approval.py:205-243`), at the decision (`:679-686`) and at the first child (`:743-745`, `:650-654`). |
| GAP 2, a changed policy that says `person` or is invalid is not treated as changed | **Closed** (l101a: "fixed, all kinds"). Any change of the policy's sha256 closes a kept approval, under the claim, before the person check (`:904-910`); WATCHER reaches it under `person` while an approval is kept (`agents/watcher_dispatch.py:495-498`). Test `tests/test_watcher_trigger_approval.py:1656`. |
| GAP 3, an approval that can no longer launch stays open | **Closed** (l101a: "closed, one notice, counted once"). `_close_kept` (`agents/watcher_trigger_approval.py:411-419`) from `:690-691`. Test `:1698`. |
| GAP 4, no test holds the checks on a retry | **Tests added** (`:1656`, `:1698`, `:1742`, `:1776`, `:1844`, `:1867`, `:1891`, `:1902`). The builder of round lx25 recreated l087a's 13 faults and caught each by test name (`READY_lx25.md`, not in the records). l101a read those tests and did not plant the faults again; l109a did not either. |
| GAP 5, `LAUNCH_UNRESOLVED` and the cooldown charged though nothing ran | **Not fixed;** stated (`:556-560`). |
| GAP 6, a request lands in the person's slot when Chapter 13 cannot find the policy | **Not fixed;** stated (`chapter_13_triggers.py:562-580`, `:683-689`). |

## Open points after the last attack (l109a), one line each

- **BREAK 1.** A person's answer without a draw is passed over when the grade's time is later than the answer (a grade file lost and rebuilt, or a clock set back), and WATCHER then starts that draw's retrain (`agents/watcher_trigger_approval.py:200`).
- **GAP 1.** Item 26's written hand-over carries no grade or ingest time; without one, a single old answer without a draw refuses every later draw, with a reason that names his answer (`:164-170`, `:207`).
- **GAP 2.** A damaged `pending_approval.json` stops WATCHER with one error line at every look and no notice (`:608`, `:927-928`, `:948-949`).
- **GAP 3.** An answer without a draw can refuse a draw it was not about: two draws graded in one run, a draw graded during a long `watcher_agent.py --approve` (whose archive time is the end of its run, `agents/watcher_agent.py:5199` on `a5a3b07`), or an answer dated in the future.
- **GAP 4.** A rejection with its draw stops counting once the primary arm, the dataset or the ledger path changes, because that changes `stream_id`; WATCHER then starts the same draw (`agents/watcher_trigger_approval.py:188`).
- **GAP 5.** 13 of 31 planted faults are not caught; k08 on the new comparison, m12 and m13 matter most (`ATTACK_l109a.md` section 11).
- **NIT 1.** With an old damaged line in the history, he is told again after each new answer.
- **NIT 2.** A look while the archive file is half written gives a needless repair notice (3 of 50 with the pending hold removed, 0 of 100 as shipped).
- **Still open from l101a** (stated in `READY_lm25.md`, "Limits from l101a"): GAP 2, plain `python3` without `pydantic` cannot record his answer once WATCHER's store exists; GAP 3, Chapter 13's shipped approve cannot run a retrain yet ends WATCHER's approval; GAP 4, he is not told that WATCHER already ran the draw; GAP 5, `--execute` leaves no record; GAP 6, only 100 answers are kept (`chapter_13_triggers.py:930-931`). Not stated: NIT 1, the slot reused between the last two reads; NIT 2, a long-lived manager drops his row; NIT 3, the policy reference does not name the new reasons.

**The advisor's ruling on BREAK 1 and GAP 1:** advisor's ruling, 2026-12-24 3:48 PM, under the owner's delegation; the owner was told and can overturn it. No further round on this package; it lands at `person` after this review. Reason: without item 26 WATCHER approves nothing, so nothing on this road can happen before item 26 exists, and the grade's time that closes it comes only with item 26's hand-over. **It is not accepted as a limit.** Five points become work of item 26's build, each with a test, and stand in row B225's list of what comes before the switch goes to `watcher`: (1) the grade's time in the hand-over (GAP 1); (2) a rejection without a draw never lets that draw start (BREAK 1); (3) a damaged request slot tells him once (GAP 2); (4) a rejection counts when the arm or a path has changed (GAP 4); (5) the three planted faults k08, m12 and m13 (GAP 5). Please say if one of the five cannot be closed there, or if a sixth belongs on the list.

l109a's recommendation, for the owner and the advisor: state BREAK 1 and GAP 1 as limits and put one line in item 26's hand-over that the grade time is needed. Under the shipped `person` none of the points above acts.

## The switch

**The switch stays at `person`.** `watcher_policies.json:201-203`, `"trigger_approver": {"retrain": "person"}`; no round changes a setting. Under `person`, `process` returns before the claim unless an approval is kept (`agents/watcher_trigger_approval.py:891-893`). Against main, the builder and l109a found 98 of 108 person cases equal byte for byte; the ten others all have a store that kept its "initialized" mark and lost its state file, and differ only by a line `"draw": null` in `pending_approval.json` and `retrain_history.json` (`READY_lm25.md`, "Disposition" point 5; `ATTACK_l109a.md` section 7). Six of 24 queue-file cases differ as well, known since `ATTACK_l101a.md` section 8.

## Proof

Nobody has run a test on this base. All numbers are CPU only, one test file at a time, on made-up files, on base `8b4c015` with the package applied; `a5a3b07` changes none of the five files.

| Run | Who | Result |
|---|---|---|
| `tests/test_watcher_trigger_approval.py` | builder; l109a | 232 passed, both |
| The two new tests on round ly25's code | builder | 14 failed, 6 passed |
| Person comparison, 108 cases, against main and against ly25 | builder; l109a | 98 equal and 10 as above against main; 108 equal against ly25 |
| `tests/test_watcher_safety_repairs.py`, `tests/test_watcher_followup_repairs.py` | l109a | 21/21, 17/17 |
| Other WATCHER and Chapter 13 suites | l109a | listed in `ATTACK_l109a.md`, "Test runs" |
| Planted faults | builder: k08 and k15 as planted, caught; l109a: 18 of 31 caught | `READY_lm25.md`, "Planted faults"; `ATTACK_l109a.md` section 11 |

The builder marks the package `BUILT: partly`: the live grade time is not verified because item 26's module `agents/watcher_retrain_grade.py` does not exist (`agents/watcher_trigger_approval.py:88-96`); those paths ran on made-up authority records. Not run by anyone: anything in this copy as built by the script; the landing proof on `docs/PROOF_CORE_LIST.md`; the suites l109a lists as not run.

## Scope

In scope: the lines of `delta_since_r1.diff`: the look for the person's answer (history, slot, archive), the time an answer without a draw is measured by, the notice for a damaged answer, the kept approval and its retry, the hand-over to the first child, and whether anything under `person` differs from main. All of it can be answered by reading.

Out of scope: item 25 part a (on main, reviewed in X-M1-ITEM25 R1); part b as you reviewed it in R1, except where a later round changed it; items 26, 41, 43 and 59; the B129 switch-on list; `agents/watcher_agent.py` beyond `_archive_pending_approval` and the `--approve` path; the sieve, the pipeline steps and any hit rate.

TFM is judged only by whether its prediction pools hit more often than `k/1000` on draws the sieve never saw. This change governs when WATCHER may launch a retrain that Chapter 13 asked for. Please apply no state-recovery test.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`. Please give a `file:line` for each claim about the code.

**Q1. After the person's answer, given in any of the shipped ways, can WATCHER still start that draw's retrain?** The ways: Chapter 13's `--approve` and `--reject`, and `watcher_agent.py --approve`, with the history, slot and archive files they leave. `agents/watcher_trigger_approval.py:173-202` (`_matching_answer`), `:205-243` (`_person_prevention`), `:679-686`, `:743-745` with `:650-654` (first child only), `:755-756`, `:782-785`, `:800-802`; `chapter_13_triggers.py:575-578`, `:691-702`, `:921-925`; `agents/watcher_agent.py` `_archive_pending_approval` (`:5182-5199` on `a5a3b07`).

**Q2. What time is an answer without a draw measured by?** `_grading_time` `agents/watcher_trigger_approval.py:164-170`, `_answer_time` `:150-161`, the comparison `:199-201`, the grade taken from item 26's snapshot `:676-678` and passed to the hand-over `:692`, `:726`, `:744`; `read_authority` `:88-96`. In particular: when the grade's time can move after the answer (l109a BREAK 1), and when item 26 gives no time at all (l109a GAP 1).

**Q3. What does a damaged answer or a damaged slot do?** `agents/watcher_trigger_approval.py:235-238`, `_notice_person_unavailable` `:401-408`, `notice_once` `:393-398`, `:682-685`, `:748-754`; the slot through `_legacy_pending` `:103-108` at `:608` and `:927-928`, and the outer catch `:948-949`. Is the start held in every case, and is the person told once?

**Q4. Does a kept approval pass every check on a retry that the first try had to pass?** `agents/watcher_trigger_approval.py:664-674` (`_reason` with the retried row left out), `:687-692`, `process` `:904-910`, `_close_kept` `:411-419`, `_process_request` `:817-835`; tests `tests/test_watcher_trigger_approval.py:1656`, `:1698`, `:1742`, `:1776`.

**Q5. Under `person`, does anything differ from main beyond the ten named cases?** `agents/watcher_dispatch.py:495-498` (the approval module is imported and `has_kept` read before the person check), `agents/watcher_trigger_approval.py:878-884`, `:887-893`, `:118-138`; `chapter_13_triggers.py:90-100`, `:301-313` (`_save_trigger_history`), `:575-580`, `:687-702`, `:912-932` (`_record_trigger`), `:1137-1168`; `chapter_13_orchestrator.py:600-618`; `watcher_policies.json:201-203`; `READY_lm25.md`, "Disposition" point 5; `ATTACK_l109a.md` section 7.

**Q6. Do the tests hold the planted faults that matter: k08 on the new comparison, m12 and m13?** k08: a rejection with its draw passed over when older than the grade (`agents/watcher_trigger_approval.py:188-201`); m12: the archive read before the slot (`:217-234`); m13: a damaged archive file skipped (`:229-238`). Tests `tests/test_watcher_trigger_approval.py:2000`, `:2391`, `:2452`; `ATTACK_l109a.md` section 11.
