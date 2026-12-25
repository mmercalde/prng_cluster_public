# X-M1-ITEM59 R2 - Alpha review request to Gemini: item 59, the final package (what WATCHER does with a refused request, and the histories of the approved version), M1 item 59; rows B129, B225

Drafted by one Team Alpha agent (Claude, task s818a), 2026-12-24, on main `7569cf9`. It wrote none of the code under review and changed no `+` or `-` line of any package. Your R1 of this thread is `X-M1-ITEM59_R1_GEMINI_REVIEW.md` (sha256 `d6a6dea52bdf8932d388c23338f06c084d1aa86e949b463a8765caf4954f1201`), on the request `X-M1-ITEM59_R1_ALPHA_REVIEW_REQUEST_request_route.md` (sha256 `25bb0e4582494bf513eea3b3a4b38ef0001bfe11e16a3473b846c41c5dacfc63`); both are in the records folder of this copy (neither is on main). Since R1, Codex built three more rounds (cx-ly59, cx-lz59, cx-la59), and two Claude agents attacked them (l114a on ly59 and lz59, l123a on la59). **This review reads what changed in item 59 since your R1: `delta_since_r1.diff`.** Item 25 part b is under the copy, as its own package (`package_lm25.diff`), and is not under review here.

## Prior record

**Searches run**, 2026-12-24, on main `7569cf91bf116aca399faae009f5898c01c10da6`. "The record set" means `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (the glob also covers `docs/TB_RULING_REQUEST_*`), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md` and `docs/exchange/`.

- S1 `git grep -lE 'ITEM59|item 59|retrain_histories|run_pending|publish_request_binding|RepairableRefusal|RetrainHalted|HISTORIES_PREPARING|RETRAIN_REFUSED' HEAD -- <the record set> docs/drafts`: one file, `docs/drafts/m1_item45_landing_set_s799a/READY_i45_land.md` (`:220`, the Gemini ledger of item 45; not about this package). **No request, review, ruling or row for item 59 is on main.**
- S2 `git grep -lE 'la59|lz59|l114a|l123a|lr59|lm25|s818a' HEAD -- <the record set> docs/drafts`: none.
- S3 `git ls-tree --name-only HEAD docs/exchange/to_gemini/ docs/exchange/from_gemini/` and `git grep -nE 'ITEM59|ITEM25' HEAD -- docs/exchange/GEMINI_LEDGER.md`: nine Gemini threads, all R1 (B123-D3, B179, B39, M1-ITEM19, M1-ITEM25, M1-ITEM41, M1-ITEM45, M1-ITEM7, M1-ITEM9); no X-M1-ITEM59 file; the ledger's only item 25 line is `:9`, X-M1-ITEM25 R1.
- S4 `/bin/grep -nE '^\| (B35|B109|B129|B175|B225|B226|B227|B228) ' docs/TODO_CONSOLIDATED.md`: rows at `:355`, `:430`, `:450`, `:496`, `:549`, `:545`, `:546`, `:547`. Row B225 (`:549`) read whole: item 25 part a, DONE `169096a`; it holds no list yet of what comes before `watcher` (that list comes with part b's landing).
- S5 `git grep -lE 'R3-SCAN|r3_scan' HEAD -- <the record set> docs/drafts`: item 25's own records (`docs/drafts/item25_gemini_r1_20261224/`, `docs/drafts/m1_item25_landing_set_s757a/`) and its Gemini review; main's count of 4 helper calls came with item 25 part a.
- S6 `/bin/grep -nwE '59' docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md`: `:64`, `:90`, `:105`. Read as lines.
- S7 `git diff --stat cbe9799 HEAD -- <the ten files of the package and tests/test_watcher_safety_repairs.py>`: empty. The three commits since the package's base (`a2341e6`, `35531b1`, `7569cf9`) touch none of them.
- The builders' and attackers' own prior records are the first sections of `READY_la59.md`, `ATTACK_l114a.md` and `ATTACK_l123a.md` in the records folder.

**Documents that decide or record the subject**

| Document | What it holds |
|---|---|
| `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:90` | Items 42, 43 and 59: one identity requirement; reuse `derive_histories()` and the existing dataset authority |
| `docs/TODO_CONSOLIDATED.md:450` (row B129) | WATCHER as the autonomous operator, owner 2026-12-10 |
| `docs/TODO_CONSOLIDATED.md:549` (row B225) | Item 25 part a, DONE `169096a`; the switch `trigger_approver.retrain` ships at `person` |
| `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192` | The review route, quoted under "Request" |
| `X-M1-ITEM59_R1_*` (records folder) | Your R1 and its request |
| `CLAUDE.md` section 1 rule 3; rule 9 | WATCHER may start a run by itself within its registered switches; file hashes are policy |

**Labels**

| Item | Label |
|---|---|
| Your R1 Q1 to Q7 and findings 1 to 10 | ALREADY RECORDED (your R1 review); what became of each, below |
| l114a's BREAK 1 to 3, GAP 1 to 7, NIT 1 and 2 | ALREADY RECORDED (`ATTACK_l114a.md`, "Breaks", "Gaps and nits"); state from `ATTACK_l123a.md` section 1 |
| l123a's BREAK 1, GAP 1 to 9, NIT 1 and 2 | ALREADY RECORDED (`ATTACK_l123a.md`); NEW to the master list |
| The refusal faults as work of item 26, before the switch goes on | ALREADY RECORDED as the owner's word of 2026-12-24 5:42 PM (given in the lead's brief); not on main |
| The correction of `tests/test_watcher_safety_repairs.py:601-621` | NEW (another job's; l123a GAP 1) |
| The code since your R1 | NEW to review |
| A row of its own for item 59 on the master list | none found (S1); text in `TODO_ROW.md` beside this request, not in the copy |
| Anything that changes a ruling | none found |

**Not searched:** VM101 beyond this worktree, the Kamrui, SER8, the rigs, the private repository, project files outside the repository, `logs/` (the owner's words below are copied from R1's request and the drafting brief, not read in the ruling file), the relay's program (not read), the builders' proof folders (`/tmp/la59-proof`) and the attacks' probes, the patches of items 26, 43, 47 and 54.

## Request

- Owner approval: Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list"
- (a) He said yes to the advisor's proposal, word for word: "Let Codex build Beta-class items too, with a different reviewer. A Claude agent attacks the code, and Gemini reviews it in Beta's place. The builder and the reviewer stay different models, which is what your rule protects." The second part of "both" (the number of Codex jobs) does not concern this review. Ruling file lines 5416 to 5426.
- (b) That trial named two items; **item 59 was not one of them.** The advisor, not the owner, widened it on 2026-12-23 3:48 PM, under the owner's delegation, to every M1 item with a checked brief and no builder. The owner was told and could overturn it. **The advisor, not the owner, named item 59.**
- (c) The same route stands in the workflow v1.4a, which the owner approved on 2026-12-23. `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192`, word for word: "Preserve the reported review routes: Codex-built code receives independent Claude attack and Gemini review (not Beta); Gemini-built code receives independent Claude attack and Beta review; other packages follow their existing authorized review classification. Do not silently substitute a reviewer to clear a queue."
- (d) **The route's yes stands as in R1** (the line above and (a) to (c)). Beside it, two words of the owner of 2026-12-24 name the rounds, not the review: his yes to item 59's last round at 4:20 PM (as the lead's brief and `READY_la59.md`, "Prior record", give it), and his word of 5:42 PM: "Yes. Proceed with item 59 as proposed. Land it switched off, correct the existing test, and transfer the three refusal defects to item 26 as mandatory pre-activation requirements."
- **Review class:** BEFORE COMMIT. The package changes WATCHER's approval entries (`agents/watcher_agent.py`), the request dispatcher (`agents/watcher_dispatch.py`), the trigger approval module (`agents/watcher_trigger_approval.py`) and Chapter 13's approval request (`chapter_13_orchestrator.py`, `chapter_13_triggers.py`), which decide whether WATCHER launches Steps 3, 5 and 6 and on which histories. Gemini's review is not binding and holds nothing. The lead verifies each finding at its cited line; the owner decides what is done with it.

### It lands off

**The switch `retrain_histories.mode` lands at `"off"`** (`watcher_policies.json:17-20`), and `trigger_approver.retrain` stays at `"person"` (`:205-206`). l123a, in its own words: "Off is off: 468 scenarios, no difference in exit codes, printed text, calls or files." Its count against main: 448 of 468 exactly the same; the other 20 are tracebacks of a crash it forced, which name the new function, and are the same without the traceback frames (`ATTACK_l123a.md`, "Result" and section 8). The faults in what the package does after a refusal (below, l123a BREAK 1, GAP 3 and GAP 4) are, by the owner's word of 5:42 PM as the lead's brief gives it, mandatory work of item 26 before that switch goes on.

### Base commit and the copy

- **Base: main's head when the build script runs** (it refuses any other). Written on `7569cf91bf116aca399faae009f5898c01c10da6`. Since the package's own base `cbe9799`, main changed none of its files (Prior record, S7).
- **The copy** is the base plus three diffs, nothing committed: (1) item 25 part b, `package_lm25.diff` (66 hunks in five files), applied only if the base does not hold it yet; (2) item 59 alone, `package_i59_on_25b.diff` (44 hunks in nine files); (3) a correction of one test of main, below. The script checks the files' sha256 before, after part b (`READY_lm25.md`), and after item 59 (`READY_la59.md`).
- **How (2) was made and checked** (s818a, `git archive` trees after `git init`, `git apply --check -v --whitespace=error-all`): `final/package_la59.diff` (built on `cbe9799`, 91 hunks, it holds part b) applies on `7569cf9` with every hunk in place, no offset, and its ten files hash as `READY_la59.md` lists them. `package_lm25.diff` applies on `7569cf9` with every hunk in place. `package_i59_on_25b.diff` is the difference from "HEAD plus part b" to "HEAD plus the whole package"; it applies on "HEAD plus part b" with every hunk in place and gives the same ten files byte for byte (`diff -r`). A line comparison (every added line counted +1 and every removed line −1, per file, for `package_lm25.diff` plus `package_i59_on_25b.diff` against `package_la59.diff`) leaves 2,744 net lines on each side and no difference: nothing is lost or added.
- **The test correction.** One test of main turns red with this package (l123a GAP 1): `tests/test_watcher_safety_repairs.py:601-621` (`R3-SCAN`) wants exactly 4 calls of `_halt_requested` in the dispatcher; the copy has 7. Another job corrects it: the count becomes exactly 7, with the three new looks named (`agents/watcher_dispatch.py:425` in `run_pending`, `:516` in `_dispatch_bound_request`, `:639` in `_dispatch_learning_steps`); the check of the one helper `_halt_requested` stays word for word. The script takes it as a second diff, by argument with its sha256, and stops unless it changes that one file only. Made by Codex (cx-lo59), 2026-12-24: one line and two comment lines, `delta_since_la59.diff`, sha256 `5cab7f0d41db497465944d505f54e3b10cd81de9726a809d7310aa3352c27630`. With it the file gives 21 of 21 and its planted fault `R3-MUT` stays red. It is in the records folder as `test_correction_safety_repairs.diff`. It is not part of item 59's package.
- **Line numbers in this request are those of the copy.** `git diff` in the copy shows item 59 and part b together; please read item 59 since R1 from `delta_since_r1.diff`.
- **No test has been run on this copy**, by anyone; see "Proof".

### The diff under review

**`delta_since_r1.diff`** (48,563 bytes, 37 hunks): the program files of item 59 as you reviewed them in R1, laid on "HEAD plus part b", against the copy. Per file: `agents/watcher_agent.py` 5 hunks (+19 −3), `agents/watcher_dispatch.py` 12 (+202 −135), `agents/watcher_trigger_approval.py` 14 (+108 −27; R1's package did not touch this file, so this is all of item 59's change to it), `chapter_13_orchestrator.py` 1 (+1 −1), `chapter_13_triggers.py` 4 (+46 −5), `watcher_policies.json` 1 (+2 −4).

**The test files are in the records folder, not in that diff,** because request, protocol and the whole delta together would come to about 129,000 bytes (without the test files, about 83,000): `delta_since_r1_tests.diff` (46,025 bytes, 13 hunks): `tests/test_retrain_histories.py` 9 hunks (+731 −24), `tests/test_why_report_flags.py` 4 (+45 −6). `tests/test_attack_s467a_b143_b144.py` has no change since R1 once R1 is laid on this base.

**How R1 was laid on this base** (`r1_refit_on_25b.diff`, 25 hunks): `package_lr59.diff` (R1, on `16b1e35`) does not apply on "HEAD plus part b" in four files. It was merged file by file (`git merge-file`; base `16b1e35`, one side "HEAD plus part b", the other `16b1e35` plus `package_lr59.diff`). Five places conflicted, resolved by s818a as follows, and nowhere else: `agents/watcher_dispatch.py` (the `run_step` call: R1's `params[step]` and part b's `_loop=_approval_hook` joined, in the final package's own three-line form); `chapter_13_orchestrator.py` (R1's `_request_approval` placed before part b's `run_cycle(self, held_lock=...)`; part b's four `write_trigger_request(...)` calls kept, and the one request call inside `write_trigger_request` sent through `self._request_approval`, which is where R1 sent all four); `chapter_13_triggers.py` (R1's two `retrain_grade` lines placed before part b's WATCHER branch; part b's `_write_person_request` kept). A line comparison of R1's added and removed lines against the refit's differs at those places only (15 net lines: 9 on R1's side, 6 on the refit's). Applying `delta_since_r1.diff` and `delta_since_r1_tests.diff` to the refit tree gives the copy's ten files exactly.

### Files in the copy

| File | Lines | sha256 in the copy |
|---|---|---|
| `agents/watcher_agent.py` | 6024 | `3834bbe8e6945739fcc8f1bae10eca78e9da0b08ea546b6890158c639780f1d7` |
| `agents/watcher_dispatch.py` | 1400 | `94ed8df529808f379bf911386b90a0ed3b852fb619f274566c93e3a229d1dfc1` |
| `agents/watcher_trigger_approval.py` | 1031 | `362ade373ffa6c495197ca1b51d06a800963f7cd3cc553b65b16c117a4112744` |
| `chapter_13_orchestrator.py` | 1606 | `b1f81dff35d012c876a794f21c087714bab6ebc73eeea2f6f1d91d7acb17dae0` |
| `chapter_13_triggers.py` | 1238 | `9a71fd5481d448b298bbe4974b1666a47aa799f5b6d227380ab6b02622205bbf` |
| `tests/test_attack_s467a_b143_b144.py` | 250 | `2477b1088369197c4c750cceaf56abbf63425d4fefde83a8c779427d16a269d1` |
| `tests/test_retrain_histories.py` (new) | 956 | `e595742142a15e9ef0f29b213df18971af5faa401f0ef474b346d4fb301d29ed` |
| `tests/test_why_report_flags.py` | 2322 | `8d1aebb2b2ae7ba3ada9bd18dc6421b7408ab96d5242dac581e25bca519ee345` |
| `watcher_policies.json` | 222 | `648cd144c2a1198e8485204d0d4d2dc7dbc9126e54ce29643d8ac26b78101f84` |
| `tests/test_watcher_trigger_approval.py` (part b only) | | `86fbff8a9eaecfbdb63ec0eff7fb001d50e8f53b8b26a86ab7769eb1dff136d9` |
| `tests/test_watcher_safety_repairs.py` (the correction) | | printed by the build script |

Records, in `docs/drafts/item59_gemini_r2_20261224/`. Your R1 review is here and not in `docs/exchange/from_gemini/`, because the relay leaves that folder out of the copy (`docs/exchange/GEMINI_RELAY_PROTOCOL.md`, section 3).

| File | What it is | sha256 |
|---|---|---|
| `delta_since_r1.diff` | The diff under review, the programs. Read this first | `b92c388ae48879721b58ef7d940dfe68b7235da1c96b2aa3a8f706ef07739626` |
| `delta_since_r1_tests.diff` | The same, the test files | `512c4f05bb90458dd1ac40f5221a2f1499c72c94bf487d6fe5806339f161c118` |
| `package_i59_on_25b.diff` | Item 59 alone on "HEAD plus part b", as it lands | `c151a973d3daf61163dce040545d0b37d0260edf84f8e719c64864caf5f02c8f` |
| `r1_refit_on_25b.diff` | R1's package laid on "HEAD plus part b" (above) | `6faffacb0871fbb91b8736f614fd4ff858f0c72555fa88aa1457fe409c9e8c43` |
| `package_lr59.diff` | R1's package, as you read it, on `16b1e35` | `3354f0dc0bea6d4106959fb44271930165b37eee0422f414ec50f87c28e48af4` |
| `package_lm25.diff`, `READY_lm25.md` | Item 25 part b and its builder's report (Codex, cx-lm25) | `111955dc7ea83c969c8ea549d541405ed026ca74e5d5befc052461b6b416092c`, `277999a66f2922e532081f282c3ac6ae310609758eecf9be6bbbe84d1d989a8d` |
| `READY_la59.md` | The last builder's report (Codex, cx-la59) | `b76a976f5be4815b238d46d280f0a04adf2b16b471b27ec353022a92e0b32d0e` |
| `ATTACK_l114a.md` | Attack on rounds ly59 and lz59 (Claude agent l114a) | `6fe8525e590a6ed7c4e7fdee8214115d10f4f7d68465f335a85086f6e609ab22` |
| `ATTACK_l123a.md` | Attack on round la59 (Claude agent l123a) | `d4202379de78efdaf5b6a338d7d2602c516229bcf9361c4e82395cc9f757ba20` |
| `X-M1-ITEM59_R1_ALPHA_REVIEW_REQUEST_request_route.md`, `X-M1-ITEM59_R1_GEMINI_REVIEW.md` | R1's request and your R1 review | as above |
| `test_correction_safety_repairs.diff` | The correction of `R3-SCAN`, another job's | printed by the build script |

Please reach your own answers from the code first; each attack report is one reader's opinion.

## What became of each point of your R1

State from `ATTACK_l114a.md` section 2 ("Gemini") and `ATTACK_l123a.md` section 1; lines are the copy's.

| R1 point | What happened, and where in the copy |
|---|---|
| Finding 1, prior record | Answered by this request's "Prior record". Not code. |
| Q1, item 20's lock and the sealed grade (NO OBJECTION) | **Unchanged.** `_request_approval` (`chapter_13_orchestrator.py:415-426`) still reads `self._last_sealed_grading` (set under the lock at `:466-470`) after the lock; `publish_request_binding` now takes only the grade and the folder (`:423`; `agents/watcher_dispatch.py:356`). |
| Q2 and finding 2 (LIVE), `--retrain-request FILE` ignored while off | **Fixed.** `retrain_option_error` (`agents/watcher_dispatch.py:1217-1233`) refuses the option while off, with `--dry-run`, with another scope, in `watcher` mode or with another command; exit 2, one line, the file kept (`agents/watcher_agent.py:5624-5635`). Tests `tests/test_retrain_histories.py:369`. |
| Q3 and finding 3, Step 6's draw file not hashed again | **Fixed.** `_verify_request_histories` hashes the frozen file again (`agents/watcher_dispatch.py:485-494`), before each step (`:637-638`). Test `tests/test_retrain_histories.py:347`. |
| Q3 and finding 4, two retrains share Step 3's scores and the model folder | **Not fixed; stated** (`READY_la59.md`, "READY", last paragraph). l123a section 7: it can act in person mode or beside an ordinary pipeline run; two WATCHER approvals cannot overlap. |
| Q4 and finding 5, Step 5's `step2_apply` and pin not checked before Step 3 | **Fixed.** `_request_step_params` (`agents/watcher_dispatch.py:439-483`) refuses before any step on Step 5's `step2_apply` (`:467-468`) and a Step 5 pin that differs from Step 3's (`:476-482`). |
| Q5 and finding 7, the loop-back window | **Gone with its code.** l123a GAP 6: with the switch on, `--approve` no longer asks whether a loop-back window forbids the start; it matters once `step1_loopback` is also on. |
| Q6 and findings 6 and 9, the grade condition, non-object lines, `pool_grades: null` | **The grade condition is gone** from code and policy (`watcher_policies.json:17-20` has `mode` only). A non-object `default_params` is refused by name (`agents/watcher_dispatch.py:454-455`); a non-object JSON file by `read_object` (`:317-321`); an invalid `retrain_histories` value refuses with a named error (`chapter_13_triggers.py:102-104`). |
| Finding 8, late pointer snapshot, silent unbound fallback, non-atomic write | Snapshot still taken in `_request_approval`, after grading (`chapter_13_orchestrator.py:423`); a failed binding logs one line and the request goes unbound (`agents/watcher_dispatch.py:384-386`); the person request is written atomically only when it carries a draw (part b, `chapter_13_triggers.py:711-718`). l114a GAP 7, "not fixed". |
| Q7 and finding 10, the tests | **Mostly fixed:** good requests run through all five entries (`tests/test_retrain_histories.py:300`, `:507`); between-step changes `:347`. Planted faults: below. |

## The last attack (l123a), one line each

l123a's result: **BREAK 1, GAP 9, NIT 2.** The three breaks of l114a closed at every entry, by run; one approval never ran twice in 11 kill points; his rejection counted in all six moments tried; off is off (above).

- **BREAK 1.** He is told the first reason of a refusal only; a second, different reason is never told (`agents/watcher_trigger_approval.py:883`, `notice_once` `:396`; the log line is left out too, `agents/watcher_dispatch.py:616-624`).
- **GAP 1.** `tests/test_watcher_safety_repairs.py` goes from 21/21 to 20/21: `R3-SCAN` (`:601`) wants 4 calls of `_halt_requested`, the package has 7. Corrected by another job (above).
- **GAP 2.** A kept refusal builds both histories again at every look and leaves the folder (`agents/watcher_dispatch.py:505`); 5 looks, 5 folders; an estimate of about 340 MB a day for 18,000 made-up rows.
- **GAP 3.** The notice gives a reason but not what he can do; when Step 3 is blocked before its child it says only "The first step did not reach launch." (`agents/watcher_trigger_approval.py:879`).
- **GAP 4.** An error of a kind the package does not list is retried at every look with a traceback in the log and no notice (`agents/watcher_trigger_approval.py:854-858`).
- **GAP 5.** A kept approval that ran no step can still be used up: by a reboot (`:583`), by any edit of the policy file (`:816-817`, `:987`), or by a change to the request file; a fresh request for that draw is then refused as `CYCLE_ALREADY_APPROVED` (`:670-677`).
- **GAP 6.** With the switch on, `--approve` no longer asks about the loop-back window (`agents/watcher_dispatch.py:407`).
- **GAP 7.** A refusal followed by a new request gives one message per request: 6 requests, 6 messages.
- **GAP 8.** 11 of l123a's 26 planted faults and 8 of l114a's 14 are not caught (`ATTACK_l123a.md` section 11).
- **GAP 9.** A kill between the launch note and the child's first journal line holds every later retrain, also after a reboot; the notice says to "reconcile the existing approval" and l123a found no command for that (`agents/watcher_trigger_approval.py:590-600`). Item 25 alone does the same; this round makes the moment shorter.
- **NIT 1.** Chapter 13's manager writes the old request back after a stop, over a newer one (`chapter_13_triggers.py:763`).
- **NIT 2.** Some line numbers in READY are a few lines off.

**Still stated by the builder** (`READY_la59.md`, "READY"): l114a GAP 1 (two versions in one request, `test_h5`), GAP 2 (release not asked on a hand-made person request), GAP 3 (approved by a person after the switch went off), GAP 5 (one file dispatched twice), NIT 1, NIT 2; Chapter 13's standalone `--execute` and other step lists keep their existing routes.

**For item 26, mandatory before the switch goes on** (the owner's word of 5:42 PM, above; the text for row B225 is `B225_ADDITION.md` beside this request): (1) each new reason of a refusal is told, with what he can do (BREAK 1, GAP 3); (2) nothing is built again for the same refusal (GAP 2); (3) an error that is not on the list is told, not tried again without a word (GAP 4). Please say if one of the three cannot be closed there.

## Proof

Nobody has run a test on this copy. All numbers are CPU only, one test file at a time, on made-up files, on base `cbe9799` (builder) or `a2341e6` (l123a) with the package applied; main has changed none of the package's files since.

| Run | Who | Result |
|---|---|---|
| `tests/test_retrain_histories.py` | builder; l123a | 120 passed, both |
| `tests/test_watcher_trigger_approval.py` | builder; l123a | 232 passed, both |
| `tests/test_attack_s467a_b143_b144.py`, `test_watcher_dispatch_nollm_notify.py`, `test_watcher_b143_b144.py`, `test_watcher_b143_b144_proposal.py` | builder; l123a | 26, 35, 61, 3 passed |
| `tests/test_watcher_safety_repairs.py` (script form) | l123a | 20/21 with the package (21/21 with part b alone); 21/21 with the correction (cx-lo59, on `7569cf9`) |
| Off is off, 468 made-up scenarios | builder; l123a | as above |
| Planted faults | builder: 5 of 5; l114a: 16 of 30; l123a: 15 of 26 new, 6 of l114a's 14 survivors | `READY_la59.md`, "Planted faults"; `ATTACK_l123a.md` section 11 |

Not run by anyone: anything in this copy as built by the script; the landing proof on `docs/PROOF_CORE_LIST.md`; the suites l123a lists as not run. No real Step 3, 5 or 6 ran anywhere.

## Scope

In scope: the lines of `delta_since_r1.diff` (and its tests in `delta_since_r1_tests.diff`): what WATCHER and the person entries do with a refused or halted request, which refusals keep the approval and which close it, the launch note at the first child, recovery after a kill, the histories each step gets, and whether anything differs from main while off. All of it can be answered by reading.

Out of scope: item 25 part b (its own thread, X-M1-ITEM25B); items 26, 43, 47 and 54; the manifests' contents; the sieve, the pipeline steps and any hit rate.

TFM is judged only by whether its prediction pools hit more often than `k/1000` on draws the sieve never saw. This change governs which histories a retrain that Chapter 13 asked for is trained and checked on, and what happens to an approval when the retrain cannot start. Please apply no state-recovery test.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`. Please give a `file:line` for each claim about the code.

**Q1. With the switch off, does anything differ from main?** `watcher_policies.json:17-20`, `:205-206`; `read_retrain_histories_policy` `chapter_13_triggers.py:90-105`; `enabled_policy` `agents/watcher_dispatch.py:324-330`; `dispatch_learning_loop` `:598-627`; `run_pending` `:407-437`; `retrain_option_error` `:1217-1233` with `agents/watcher_agent.py:5579`, `:5624-5635`; `_request_approval` `chapter_13_orchestrator.py:415-426`; `chapter_13_triggers.py:581-582`, `:750-766`; `ATTACK_l123a.md` section 8.

**Q2. Can a request use up his approval without a step having run?** `agents/watcher_trigger_approval.py:553-600` (`_reconcile`, `:583` after a reboot), `:605-682` (`_reason`, `:670-677`), `:786-893` (`_launch`: `:816-817`, `:845-851`, `:862-872`, `:875-885`), `:987`; `agents/watcher_dispatch.py:598-627`; l123a GAP 5.

**Q3. Can a step start on histories other than the approved version's?** `_request_dataset` `agents/watcher_dispatch.py:389-405`, `_request_step_params` `:439-483`, `_verify_request_histories` `:485-494`, `_dispatch_bound_request` `:497-529`, the look before each step `:637-648`; `publish_request_binding` `:356-386`; `ATTACK_l114a.md` section 3.

**Q4. Can a kill at a step's start run one approval twice?** `ApprovalStepHook.intent` `agents/watcher_trigger_approval.py:698-709`, `begin` `:838-841`, the hook given `begin` when histories are prepared and the launch `:852-858`, `_reconcile` `:553-600`; `ATTACK_l123a.md` sections 2 and 3 (11 kill points), GAP 9.

**Q5. Can the reservation rule be passed by?** `utils/dataset_histories.py:150-153` (`check_range`, raises `ReservationError`); `agents/watcher_dispatch.py:67`, `:90-92`, `:505`, `:513-514`, `:620`; `tests/test_retrain_histories.py:685`. Is there a road from a request to Steps 3, 5 or 6 that gets histories without `build_from_frozen`, or a refusal kept as repairable (`:620`) that later runs without the rule asked again?

**Q6. Which of the faults l123a planted and the tests do not catch matter?** `ATTACK_l123a.md` section 11: M04, M05, M07, M08, M12, M14, M18, M19, M20, M21, M23, and l114a's N06, N11, N17, N24 to N27, N29; the code they touch `agents/watcher_dispatch.py:598-627`, `agents/watcher_trigger_approval.py:553-600`, `:786-893`, `chapter_13_triggers.py:750-766`; tests `tests/test_retrain_histories.py:507`, `:727`, `:808`, `:858`. Which, if any, must be held by a test before the switch goes on?
