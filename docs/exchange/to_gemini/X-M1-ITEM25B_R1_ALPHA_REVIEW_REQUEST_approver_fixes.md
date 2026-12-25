# X-M1-ITEM25B R1 - Alpha review request to Gemini: item 25 part b, the fixes for the six findings of Gemini's first review of the trigger approver (M1 item 25; row B129)

Drafted by one Team Alpha agent (Claude, task s773a), 2026-12-24, and brought to main `1965846` by a second (task s775a) and to main `d563a51` by a third (task s778a); neither changed a `+` or `-` line of the package. None of them wrote any of the code under review. Codex built part b (cx-lp25) on top of item 25 (cx-lg25); a Claude agent attacked part b (l065a: BREAK 0, GAP 7, NIT 6). Gemini reviews it in Beta's place, under the owner's yes quoted under "Request". **This review reads part b only.** Item 25 itself was Gemini's first review (X-M1-ITEM25 R1); it is in the copy as it lands, and is not under review again. Item 25's own exchange record (X-M1-ITEM25 R1: the request, Gemini's review and the ledger line) is on main since `d563a51`; item 25's code is not.

## Prior record

**Searches run**, 2026-12-24, first on main `1965846e4886f8b75b5f44b0763b8305bd457f61` (s775a), all run again by s778a on main `d563a51064f0a79ba02ec68036d72ff247b42652`; the results below are those of `d563a51`. Scope "the record set" below means `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md` and `docs/exchange/`.

- S1 `git grep -nE 'trigger_approver' HEAD -- <the record set>`: row B129 (`docs/TODO_CONSOLIDATED.md:430`, WATCHER as the autonomous operator; read its first 250 characters), and, since `d563a51`, item 25's own request and Gemini's review of it (`docs/exchange/to_gemini/X-M1-ITEM25_R1_ALPHA_REVIEW_REQUEST_trigger_approver.md`, three lines; `docs/exchange/from_gemini/X-M1-ITEM25_R1_GEMINI_REVIEW.md`, nine lines). Read as lines.
- S2 `git grep -lE 'X-M1-ITEM25|ITEM25B|item 25 part b|part b' HEAD -- docs/exchange docs/TODO_CONSOLIDATED.md`: six files. Three are of other threads (`X-SELFPLAY-DESIGN_R1_BETA_REVIEW.md`, `X-B161-SEALED-WRITE-BACK` R1 and R2 requests), where "part b" names other work; not read beyond the match. Three are item 25's own R1 record, on main since `d563a51`: the request, Gemini's review and `docs/exchange/GEMINI_LEDGER.md`. `git grep -nE 'ITEM25B|part b'` in the request and the review: no hit. **No request, review or row for part b is on main.**
- S3 `ls docs/exchange/to_gemini docs/exchange/from_gemini` and `git grep -nE 'ITEM25|ITEM59|ITEM18' HEAD -- docs/exchange/GEMINI_LEDGER.md`: five Gemini threads on main, B123-D3, B179, B39, M1-ITEM19 and M1-ITEM25; the ledger's line for item 25 is `:9` (X-M1-ITEM25 R1, 2026-12-24 08:52 PST, review sha256 `c221d138…af20f93`). **Gemini's first review of item 25 is on main since `d563a51`** (`docs/exchange/from_gemini/X-M1-ITEM25_R1_GEMINI_REVIEW.md`); the copy also holds the same bytes in the records folder (below). Item 25's code is not on main: `agents/watcher_trigger_approval.py` is not tracked at `d563a51`.
- S4 `/bin/grep -nE '^\| (B119|B129|B137|B175|B202|B203|B204|B224|B226) ' docs/TODO_CONSOLIDATED.md`: rows at `:420`, `:430`, `:438`, `:476`, `:503`, `:504`, `:505`, `:524`, `:525`. Read their first 200 characters. `/bin/grep -n 'M1' docs/TODO_CONSOLIDATED.md | /bin/grep -E '\b(25|59)\b'`: no row of its own for item 25.
- S5 `/bin/grep -nE '\b(25|59)\b' docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md`: `:51` ("approver (25)" among packages to advance), `:64` (track 2, "advance the approver (25)"), `:122` (stage B, "25/26 as ruled"). Read as lines.
- S6 `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:160` and `:192` (the review route, quoted under "Request"). Read.
- S7 the commits since part b's base: `for c in $(git rev-list c33d31d..d563a51); do git diff-tree --no-commit-id --name-only -r $c -- <the 8 files>; done`. Only `496fa25` (M1 item 20) touches one of them, `chapter_13_orchestrator.py`; `36c0a3b` (M1 item 6), `1965846` (B209), `cb4346f` (documents, row B215) and `d563a51` (exchange records of X-M1-ITEM25 R1 and X-M1-ITEM19 R1) touch none.
- The builder's and the attacker's prior records are in the records folder (`READY_lp25.md` and `ATTACK_l065a.md`, first sections).

**Documents that decide or record the subject**

| Document | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md:430` (row B129) | WATCHER as the autonomous operator, owner 2026-12-10; the switch-on prerequisites that `watcher_policies.json:204` names |
| `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:51`, `:64`, `:122` | Item 25 ("the approver") among the M1 packages to advance; "25/26 as ruled" in stage B |
| `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:160`, `:192` | Parallel work without competing edits; the review route (Codex-built code: Claude attack, Gemini review) |
| `CLAUDE.md` section 1 rule 3 | WATCHER may start a run by itself within its registered switches; agents never do |
| `docs/exchange/from_gemini/X-M1-ITEM25_R1_GEMINI_REVIEW.md` (on main since `d563a51`; the same bytes in the copy's records folder) | Gemini's first review of item 25: Q1 to Q7 and seven findings |
| `docs/exchange/to_gemini/X-M1-ITEM25_R1_ALPHA_REVIEW_REQUEST_trigger_approver.md`, `docs/exchange/GEMINI_LEDGER.md:9` (on main since `d563a51`) | Item 25's own request and its ledger line |

**Labels**

| Item | Label |
|---|---|
| The six findings of Gemini's first review (its section 4, findings 2 to 7) and Q3 | ALREADY RECORDED (Gemini's first review; `READY_lp25.md`, "Disposition") |
| Gemini's finding 1 (the first request's prior record) | ALREADY RECORDED (Gemini's first review, finding 1); answered by this section, not by code |
| The switch stays at `person` | ALREADY RECORDED (`watcher_policies.json:202`; `READY_lp25.md`, "Cut table") |
| The lost-draw hold and the block after a reboot | ALREADY RECORDED (item 25's READY, "FOR THE OWNER", as l065a cites it; not in this copy) |
| The attack's GAP 1 to 7 and NIT 1 to 6 | ALREADY RECORDED (`ATTACK_l065a.md`, "Findings"); NEW to the master list |
| Item 25's own exchange record (X-M1-ITEM25 R1) on main | ALREADY RECORDED (`d563a51`; `docs/exchange/GEMINI_LEDGER.md:9`) |
| The code of part b | NEW |
| A row of its own for item 25 on the master list | none found (S4) |
| Anything that changes a ruling | none found |

**Not searched:** VM101 beyond this worktree, the Kamrui, SER8, the rigs, the private repository, project files outside the repository, `logs/` (the owner's ruling file; the yes below is quoted from the lead's brief and item 18's request, not read by the drafting agents), item 25's own READY (`READY_lg25.md`) and its earlier attacks (l016a, l020a), which are on main since `d563a51` in `docs/drafts/item25_gemini_r1_20261224/` but were not read, the attack's probes and logs, the builder's scratch (`/tmp/lp25-build`), the three exchange files of S2 beyond their names, and the M1 table the strategy refers to.

## Request

- Owner approval: Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list"
- (a) He said yes to the advisor's proposal, word for word: "Let Codex build Beta-class items too, with a different reviewer. A Claude agent attacks the code, and Gemini reviews it in Beta's place. The builder and the reviewer stay different models, which is what your rule protects." The second part of "both" (the number of Codex jobs) does not concern this review. Ruling file lines 5416 to 5426.
- (b) That trial named two items, items 25 and 52 (2026-12-23 10:31 AM). **Item 25 is one of them**; part b is item 25's fix round after Gemini's first review, so it needed no widening.
- (c) The same route stands in the workflow v1.4a, which the owner approved on 2026-12-23. `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192`, word for word: "Preserve the reported review routes: Codex-built code receives independent Claude attack and Gemini review (not Beta); Gemini-built code receives independent Claude attack and Beta review; other packages follow their existing authorized review classification. Do not silently substitute a reviewer to clear a queue."
- **Review class:** BEFORE COMMIT. Part b changes WATCHER's request dispatcher (`agents/watcher_dispatch.py`) and the trigger approval module (`agents/watcher_trigger_approval.py`), which decide whether WATCHER launches Steps 3, 5 and 6. Gemini's review is not binding and holds nothing. The lead verifies each finding at its cited line; the owner decides what is done with it.

### Base commit

- **Base: `d563a51064f0a79ba02ec68036d72ff247b42652`** (main, the exchange records of X-M1-ITEM25 R1 and X-M1-ITEM19 R1). Item 25's own exchange record is on main since this commit; item 25's code is not, so the script takes way 1. This review copy is a clone of main's head when the lead builds it, with item 25 applied as it lands (`package_i25_on_item20.diff`) and part b on top (`delta_part_b_on_item20.diff`), nothing committed. If item 25 is already on main when the copy is built, the script applies part b alone and checks the same sha256 values at the end. The build script refuses any other base and checks the sha256 of every file below.
- **The diff under review is `delta_part_b_on_item20.diff`** in the records folder (36,612 bytes, 45 hunks in 5 files). It is the builder's `delta_since_lg25.diff` (36,520 bytes, sha256 `32174428dbe516c3374b5356ea6a2fe420657e8e5db6fc38dd91721683c7d256`, not in this copy) with one context line and that hunk's header brought up to date: in hunk 1 of `chapter_13_orchestrator.py` the import of `chapter_13_diagnostics` is item 20's two lines, and the header is `@@ -51,8 +51,8 @@`. No `+` or `-` line differs between the two files (`diff` of their `+` and `-` lines: none). `git diff` in the copy shows item 25 and part b together; please read part b from the records diff, and item 25 only as context.
- Part b was built on `c33d31de599f6ab838d9b12d53ac7cec4fb5bb98` (`READY_lp25.md`, "Prior record"); the combined package `package_lp25.diff` (not in this copy, 115,938 bytes) is item 25 and part b against that base. The attack (l065a) ran on `16b1e35`.
- Measured by s773a on `36c0a3b`, by s775a on `1965846` and again by s778a on `d563a51`, in `git archive` trees after `git init`, with `git apply --check -v --whitespace=error-all`. The two commits after `1965846` (`cb4346f`, `d563a51`) touch none of the eight files, and s778a's results are the same as s775a's:
  - Item 25 as it lands applies on `d563a51`: 27 hunks; four of the five in `chapter_13_orchestrator.py` move (+9, +9, +9, +19 lines), the rest in place.
  - Part b on top (`delta_part_b_on_item20.diff`): **all 45 hunks apply**. Orchestrator hunk 1 in place at line 51, hunks 2 to 5 move +2 lines, hunk 6 +9, hunk 7 +19; the four other files in place. The builder's `delta_since_lg25.diff` applies 44 of 45 on the same tree: its orchestrator hunk 1 has the one-line import that item 20 made two lines. **Line numbers in this request are those of this copy.** The orchestrator line numbers inside the records diff are those of the base before item 20.
  - Byte check: that copy and `package_lp25.diff` applied alone on `c33d31d` give the same sha256 for seven of the eight files. `chapter_13_orchestrator.py` differs, and the difference is exactly item 20's change to that file (49 changed lines, 34 added and 15 removed, the same lines as `git diff 16b1e35 1965846 -- chapter_13_orchestrator.py`; no later commit up to `d563a51` touches that file). After both diffs on `d563a51`, s778a measured the eight files at exactly the sha256 values and line counts of the table below.
- Item 20 (`496fa25`) takes a lock around Chapter 13's diagnostics save (`chapter_13_orchestrator.py:443-455`) and in the daemon loop (`:744-751`). Part b's orchestrator lines are outside both.
- **No test has been run on this base**, by anyone. See "Proof".
- **Item 25's own exchange record is on main since `d563a51`, and the build script's checks still hold with it there** (s778a, by reading the script against `git ls-tree d563a51`). The script refuses only if this thread's own files exist on main: `docs/exchange/to_gemini/X-M1-ITEM25B_R1_ALPHA_REVIEW_REQUEST_approver_fixes.md`, `docs/exchange/from_gemini/X-M1-ITEM25B_R1_GEMINI_REVIEW.md` and the records folder `docs/drafts/item25b_gemini_r1_20261224/`; none is there. `d563a51` adds the files of the other thread name, X-M1-ITEM25 (no B), and the folder `docs/drafts/item25_gemini_r1_20261224/`, which the script does not test and does not write. The way test looks at `agents/watcher_trigger_approval.py`, which is not tracked at `d563a51`, so the script takes way 1 and expects 13 status entries; the new tracked files of `d563a51` are committed and add no entry. The copy of Gemini's first review that the script places in the records folder has the same sha256 as main's file (`c221d138…af20f93`).

### Files in the copy (item 25 and part b applied)

Line counts are those of this copy. Part b's hunks per file are those of the records diff (the same in `delta_since_lg25.diff`).

| File | Lines | Part b (hunks) | sha256 in this copy |
|---|---|---|---|
| `agents/watcher_dispatch.py` | 1050 | 8 | `69bede0e0c0e518f98fe8fce8a19433f4eac9d13504dcb0a977bafd3c5f4e3bf` |
| `agents/watcher_trigger_approval.py` (new in item 25) | 663 | 11 | `2572518877aa1b297997de02f742bdc31b25e1674481d40a4ce1766b6ae1c229` |
| `chapter_13_orchestrator.py` | 1565 | 7 | `80c4eed6b049c448c1d89e49553d1271d7a07ab7a15bfac467ff9e9728133e74` |
| `chapter_13_triggers.py` | 1135 | 7 | `49479ec8e086f14bbbffec5ca6931d798b31b8f9b0b69f2abc03b2e83d0e9310` |
| `tests/test_watcher_trigger_approval.py` (new in item 25) | 1226 | 12 | `8c836e69554c684232361246b5d9ac1fd9b4a162902aa184168a5bf8bedca5ca` |
| `docs/WATCHER_POLICIES_REFERENCE.md` | 264 | 0 | `87263cb10cbafa699eec3457ee666058e319c2b6beb016d63ae0944f3e54a07f` |
| `tests/test_watcher_safety_repairs.py` | 679 | 0 | `f9530041ae0cd84dcd413a5af13e257db9340aed89b85c4eaf9df6f54b670954` |
| `watcher_policies.json` | 218 | 0 | `b987dc62a0ca7b028e03cdceb695bb113bf8925fcf96efbcac8aa7a107b5e58d` |

Seven of these equal `READY_lp25.md`'s list; the orchestrator differs by item 20's lines only (above).

Records, in `docs/drafts/item25b_gemini_r1_20261224/`:

| File | What it is | sha256 |
|---|---|---|
| `delta_part_b_on_item20.diff` | Part b, the diff under review (one context line and its header brought up to date, above). Read this first | `7c9a78568a8c7e9928717c6380c7fe366cc42a8dbf68c788824418845cf51097` |
| `X-M1-ITEM25_R1_GEMINI_REVIEW.md` | Gemini's first review of item 25, whose findings part b answers; the same bytes as `docs/exchange/from_gemini/X-M1-ITEM25_R1_GEMINI_REVIEW.md` on main since `d563a51` | `c221d1387f7b92c49769bcfcfa3bbf355abbe644a1f112d3cae02d486af20f93` |
| `READY_lp25.md` | The builder's report (Codex, cx-lp25) | `456f134439edaf23861d9f8abb4a177dd15ee9de80d00d5f8f8c211902a79280` |
| `ATTACK_l065a.md` | Attack on part b (Claude agent l065a) | `308a8836e9bdae1fb67bb70a43c3ecc4d2f6e59f75ea84e8cce76828d5b279af` |

Please reach your own answers from the code first; the attack report is one reader's opinion.

## The six findings and the lines that answer them

Gemini's first review, section 4, has seven findings. Finding 1 is about the first request's prior record, not the code; this request's "Prior record" answers it. Findings 2 to 7 are the six below. Q3 of that review (a read error on a receipt) is answered with finding 6.

1. **Finding 2. A dry run archived and logged an audit-only `selfplay_retrain` queue file.** Answer: `agents/watcher_dispatch.py:554-556`, a dry run returns `DRY_RUN_OK` before the archive and the decision log (`:557-561`). Test: `tests/test_watcher_trigger_approval.py:778-795` (both markers, dry and not dry; file bytes, archive folder and decision log compared).
2. **Finding 3. Chapter 13 and WATCHER read different policy files.** Answer: `chapter_13_triggers.py:57-60` (`resolve_policy_path`: an omitted path is the program's sibling `watcher_policies.json`; a given relative path is made absolute at start-up), used at `chapter_13_triggers.py:255`, `:544`, `:660` and `chapter_13_orchestrator.py:55`, `:219`, `:237`, `:242`, `:585-586`; the dispatcher reads the program's file (`agents/watcher_dispatch.py:479-486`) and hands it on (`:503`, `policy_path=`). The request store still follows the start folder (`:503`, `Path.cwd()`); see the stated limits. Tests: `tests/test_watcher_trigger_approval.py:1134` (dispatcher; missing, broken and deep program file), `:1151` (manager), `:1160` (orchestrator), `:1201` (the claim and the check before the child re-read the program's file).
3. **Finding 4. `RecursionError` from very deep JSON escaped the readers.** Answer: `agents/watcher_trigger_approval.py:40-46` (`read_object` turns it into `ValueError`), `:332` (journal), `:595` (request), `:661` (the outer catch); `chapter_13_triggers.py:73-80` (policy: logged, read as empty, so `person`); `agents/watcher_dispatch.py:543-547` (queue file: `INVALID`, archived only when not a dry run). Tests: `tests/test_watcher_trigger_approval.py:1104` and `:1173`.
4. **Finding 5. The journal test bypassed `WatcherAgent.run_step`.** Answer: `tests/test_watcher_trigger_approval.py:510-550` now runs the real `run_step` and its streaming path on three harmless fixture scripts and checks nine events in order, the step numbers 3, 5 and 6, the keys, the exit codes and the digest of each command (`:540-549`).
5. **Finding 6, and Q3 of the first review. A read error left a false refusal, or lost a good request.** Answer, request file: `agents/watcher_trigger_approval.py:592-594` logs a warning and returns `REQUEST_UNAVAILABLE`, with no decision and no notice; the scan does not count it (`:654`). Receipt: `:419-422`, a read error other than "not found" is `REQUEST_RECEIPT_UNAVAILABLE`, which is in `RETRYABLE` (`:27-28`). Queue file: `agents/watcher_dispatch.py:540-542`, kept and tried again. Tests: `tests/test_watcher_trigger_approval.py:981` and `:1055`.
6. **Finding 7. Two assertions that could pass whatever the code did.** Answer: `tests/test_watcher_trigger_approval.py:798-808` (a real date and session, and `original is not None` at `:807`); `:834` (`reject_request()` returns `None` and the slot's status is `rejected`).

The attack ran each finding's own trigger on item 25 and on part b: red on item 25, fixed on part b, all six (`ATTACK_l065a.md`, section 2).

## The switch

**The switch stays at `person`.** `watcher_policies.json:201-203`, `"trigger_approver": {"retrain": "person"}`; part b changes no setting. Under `person`, WATCHER launches no retrain that a person has not approved: queue requests to retrain or rerun wait (`agents/watcher_dispatch.py:486-490`) and the approval module is not imported (`tests/test_watcher_trigger_approval.py:916`).

## What is not built, and stated limits

These four, each one plain sentence (the attack's GAP 1, 2, 3 and 5):

1. A request that can never be read is not told to the owner: it is retried on every scan with a warning in the log and no notice (`agents/watcher_trigger_approval.py:592-594`; queue files the same, `agents/watcher_dispatch.py:540-542`).
2. One damaged request nested just under Python's limit stops the scan: it passes the check at `agents/watcher_trigger_approval.py:591`, fails when the state is saved, and the scan ends at `:661` each time without naming the file; it fails safe, because nothing is launched.
3. Started from another folder, the store follows that folder while the rules follow the program: the policy is the program's file, but the request store is under `Path.cwd()` (`agents/watcher_dispatch.py:503`), so two start folders keep two stores, each with its own cap, cooldown and lock.
4. A named pipe in the queue hangs the scan, because the read never returns (`agents/watcher_dispatch.py:536`; a receipt the same, `agents/watcher_trigger_approval.py:418`); this is older than part b.

The attack's other findings, as it states them (`ATTACK_l065a.md`, "Findings"): GAP 4, Chapter 13 can write a WATCHER request that WATCHER does not answer when its policy (through `--policies`, or a link to the program) says `watcher` and the program's own file says `person`; GAP 6, eight planted faults that undo the Chapter 13 half of the policy fix pass all 109 tests (O1 to O5, C1, C4, C6, section 10); GAP 7, READY's person-mode table leaves out the unreadable queue file that is kept and retried. NIT 1 to 6 as listed there. Its result: "BREAK 0, GAP 7, NIT 6. Ready for review: yes, with the GAPs stated." Also left from item 25, not part b: the lost-draw hold (`_track`), the block after a reboot (`_reconcile`), and item 26.

## Proof

Nobody has run a test on the base `d563a51` (nor on `1965846`). All numbers are CPU only, one test file at a time, on made-up files.

| Run | Who, on which base | Result |
|---|---|---|
| `tests/test_watcher_trigger_approval.py`, part b | builder, `c33d31d`; l065a, `16b1e35` | 109 passed, both |
| The same file with item 25's production code | builder, `c33d31d`; l065a, `16b1e35` | 19 failed, 90 passed, both |
| `tests/test_watcher_trigger_approval.py`, item 25's own version | l065a, `16b1e35` | 88 passed |
| `test_watcher_safety_repairs`, `test_watcher_followup_repairs`, `test_watcher_b143_b144_proposal`, `test_watcher_dispatch_nollm_notify`, `test_c13_audit_result_g`, `test_outcome_known_k125`, `test_b161_sealed_write_back`, `test_c13_lineage_ll13` | l065a, `16b1e35`, item 25 and part b | the first: PASS on part b, not run on item 25. The other seven the same on both: PASS; 3 passed; 35; 9 passed 1 failed (GA2 needs an old commit's tree); 11; 52; 5 passed |
| Planted faults: builder's 3; l065a's 37 | builder, `c33d31d`; l065a, `16b1e35` | 3 of 3 caught; 26 of 37 caught (GAP 6 and section 10) |
| Person mode, item 25 against part b: builder 4 cases; l065a 66 cases | builder; l065a | differences as READY's table, plus the unreadable and the very deep queue file (GAP 7) |

Not run by anyone: anything on `36c0a3b`, on `1965846`, on `d563a51` or with item 20 present; the landing proof on `docs/PROOF_CORE_LIST.md`; the files the attack names under "Not run" (among them `test_watcher_b109_loopback.py`, `test_grading_link.py`, `test_switch_check.py`).

## Scope

In scope: whether each of the six fixes closes its finding at the lines above; whether anything under `person` now acts without a person; whether the policy file each program reads is the one READY says; whether a read error, a damaged file or a deep file can lose a good request, launch a bad one, or stop the scan; whether the tests compare what they say; the stated limits as fix-or-limit questions. All of it can be answered by reading.

Out of scope: item 25's own design (reviewed in R1), item 26 (the grading contract), item 59 and item 43, the B129 switch-on list beyond the fix-or-limit questions, `agents/watcher_agent.py` beyond `run_step` and its streaming path, item 20's lock; the sieve, the pipeline steps and any hit rate.

TFM is judged only by whether its prediction pools hit more often than `k/1000` on draws the sieve never saw. This change governs when WATCHER may launch a retrain that Chapter 13 asked for. Please apply no state-recovery test.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`. Please give a `file:line` for each claim about the code.

**Q1. Does each fix close its finding?** For each of the six, read the lines under "The six findings" against the finding's own trigger in `X-M1-ITEM25_R1_GEMINI_REVIEW.md` section 4. Is there a trigger of the same finding, other than the one it named, that still gives the old result? Out of scope: the stated limits (Q3 to Q5).

**Q2. Under `person`, does part b change anything a person would see or have to do?** Read `agents/watcher_dispatch.py:530-572` and `:673-700`, and `READY_lp25.md`'s person-mode table. The attack names three kinds of difference from item 25 (`ATTACK_l065a.md`, section 3). Is there a fourth? Is any of them an action taken without a person? Out of scope: `watcher` mode.

**Q3. Which policy file and which store does each program use?** Read `chapter_13_triggers.py:57-60`, `:255`, `:544`, `:660`; `chapter_13_orchestrator.py:219`, `:256`, `:585-586`; `agents/watcher_dispatch.py:479-506`. Limit 3 (the store follows the start folder, `:503`) and GAP 4 (a request nobody answers, `chapter_13_triggers.py:59`): fix before the switch goes on, or limit? Out of scope: the design of a fix.

**Q4. Read errors.** Read `agents/watcher_trigger_approval.py:412-422`, `:580-600`, `:618-663` and `agents/watcher_dispatch.py:534-547`. Limit 1 (a request that can never be read is never told to the owner) and limit 4 (a named pipe, `agents/watcher_dispatch.py:536`, `agents/watcher_trigger_approval.py:418`): fix before the switch goes on, or limit? Can a read error now lose a request that later reads well?

**Q5. Deep files.** Read `read_object` (`agents/watcher_trigger_approval.py:40-46`), `_save` (`:229-239`), `:591` and `:661`. Limit 2 (nesting just under the limit stops the scan without naming the file): fix before the switch goes on, or limit? Is there a file other than a request that can stop the scan the same way?

**Q6. Do the tests hold the code where it is right?** `tests/test_watcher_trigger_approval.py:510-550`, `:778-795`, `:798-808`, `:818-841`, `:1055`, `:1104`, `:1134-1171`. Does any assertion pass whatever the code does? The orchestrator and manager tests (`:1151`, `:1160`) hand a policy path; the attack's faults O1 to O5, C1, C4 and C6 pass all 109 tests (GAP 6). Which of the 11 uncaught faults, if any, must be held by a test before landing? Out of scope: the attack's probes, which are not in this copy.
