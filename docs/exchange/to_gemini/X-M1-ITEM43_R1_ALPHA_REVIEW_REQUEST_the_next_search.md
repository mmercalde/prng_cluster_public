# X-M1-ITEM43 R1 - Alpha review request to Gemini: items 43 and 35 in one package, a search that ends is followed by the next one

Drafted by one Team Alpha agent (Claude, s838a), 2026-12-25; it wrote no code under review. By the job names, Codex built the package up to `lu43`, and two Claude agents corrected it (`l161a`, `l168a`). Two other Claude agents attacked it (`l157a` on `lu43`, `l165a` on `l161a`). **Round 1: Gemini has not seen items 43 or 35.** A request for an older package was drafted yesterday and never sent; it is not used here. **No independent reader has read the last correction (`l168a`, `delta_since_l165a.diff`).** Please read `package_programs.diff` first.

## Prior record

**Searches run**, 2026-12-25, on `e08f9ba644ac26539ce91c08cf7dad38e92a5394`. "The record set": `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (holds `TB_RULING_REQUEST_*`), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`.

- S1 `git grep -lE 'ITEM43|item 43|B175|step1-manifest-pin|step1_manifest_pin|step1_search_ended|STEP1_SEARCH_ENDED' HEAD -- <the record set> docs/drafts`: 19 files, read as names except row B175: the to-do list, landing sets, and requests and reviews of other items. **None is a request, review or ruling for item 43.**
- S2 the same with `'l157a|l165a|l161a|l168a|lu43|i4335'`, and with `'item 35|ITEM35'`: none.
- S3 `git ls-tree --name-only HEAD docs/exchange/to_gemini/ docs/exchange/from_gemini/ | grep -iE 'item(43|35)'` and `git grep -nE 'ITEM43|ITEM35' HEAD -- docs/exchange/GEMINI_LEDGER.md`: none.
- S4 `grep -nE '^\| *(B109|B129|B175) ' docs/TODO_CONSOLIDATED.md`: `:442`, `:462`, `:508`. B175 read in full, the other two in part.
- S5 `grep -nwE '43|35' docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md`: `:51`, `:63`, `:64`, `:90`, `:122`.
- S6 `grep -nciE 'loopback|B109' docs/WATCHER_POLICIES_REFERENCE.md`: 0.

| Document | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md:508`, B175 | Item 43: the Step 1 child gets the digest of the manifest WATCHER froze and refuses another |
| `:442`, B109; `:462`, B129 | A failed window gets a new search, limit 3 for each chain, also across restarts; "The switch stays off" (2026-12-11); the list "BEFORE SWITCH-ON" |
| Four-Track handoff (S5) `:63`, `:90` | Item 35 and the switch-on: "owner decides switch-on"; items 42, 43 and 59 are one identity requirement |
| `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:210`, `:217-219` | A search finishes on the version it was opened on; a complete search is a clean stop |
| `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192` | The review route |

If a governing document is missing here, please name it.

| Item | Label |
|---|---|
| The child's check; the next search after a failed window; limit 3 | ALREADY RECORDED (B175, B109, B129) |
| The switch ships ON | CHANGES A RULING (B109, 2026-12-11). `READY_l161a.md` and `READY_l168a.md` say the owner asked for it on 2026-12-24; his words for it are not in my inputs |
| A used-up range gets a next search | CHANGES A RULING (the PROPOSAL, `:217-219`); same source |
| A stop in the middle of a window needs a person | ALREADY RECORDED (B109, owner 2026-12-10); kept |
| Findings of `l157a` and `l165a` | ALREADY RECORDED in the two reports |
| The package | NEW to review |

**Status, not argued here:** main's record closes items (3) and (5) to (10) of "BEFORE SWITCH-ON" (`docs/TODO_CONSOLIDATED.md:462`). I did not check the others against this package.

**Not searched:** VM101 beyond this worktree, the Kamrui's other folders, SER8, the rigs, the private repository, `logs/` with the owner's ruling files (his words below are copied from yesterday's draft).

## Request

- Owner approval: Michael, 2026-12-25 10:31 AM, "yes", to the advisor's question "May Gemini review items 19, 26, 35 and 43?" (passed on by the advisor at 10:33 AM)
- (a) The route: on 2026-12-23 10:31 AM he answered "yes to both- after sending post the m1 list" to the advisor's proposal, word for word: "Let Codex build Beta-class items too, with a different reviewer. A Claude agent attacks the code, and Gemini reviews it in Beta's place. The builder and the reviewer stay different models, which is what your rule protects." The second part of "both" (the number of Codex jobs) does not concern this review. Ruling file lines 5416 to 5426.
- (b) That trial named two items, items 25 and 52 (2026-12-23 10:31 AM). **Item 43 is not one of them. The advisor, not the owner, named item 43 for this route.** His yes by name is the first line of this section.
- (c) The same route stands in the workflow v1.4a, which the owner approved on 2026-12-23. `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192`, word for word: "Preserve the reported review routes: Codex-built code receives independent Claude attack and Gemini review (not Beta); Gemini-built code receives independent Claude attack and Beta review; other packages follow their existing authorized review classification. Do not silently substitute a reviewer to clear a queue."
- (d) **The scope.** The owner's direction of 2026-12-24, 6:10 PM, on item 43, as the lead's brief gives it, names the scope, not the review: "I do not approve the proposal as currently presented. Correct the existing tests without weakening their requirements. If the remaining defects genuinely belong to the same implementation surface as item 16, resolve them together. However, the objective must be to complete and exercise the combined functionality, not simply land item 43 disabled and transfer its problems elsewhere."
- The route in (c) speaks of Codex-built code; the last two corrections are by Claude agents.
- **Review class:** BEFORE COMMIT (WATCHER and the Step 1 program). Gemini's review is not binding and holds nothing. The lead verifies each finding; the owner decides.

### What the package does

W is `agents/watcher_agent.py`, O `window_optimizer.py`, L `utils/step1_search_ledger.py`, P `watcher_policies.json`; RB, LB, RA are `tests/test_watcher_b109_round_b.py`, `_loopback.py`, `_round_a.py`. Lines are those of the applied package.

1. **The next search.** When a window fails (too few own survivors at Step 1 or 3, or every model family fails at Step 5), WATCHER closes the search, opens the next one on the newest draws in one database transaction, and goes on from Step 1 (W:4944, W:1476, W:916, L:771-840). Settings are carried (W:1446); his pins are not. He gets one text (W:5084); a missed one is made up for (W:5061).
2. **The limit.** At most three next searches in a chain. If the window after the third fails too, WATCHER halts (W:1059, W:4970-4972, P:213).
3. **A used-up range** whose last window passed gets a next search at the next full start, counted as 0 (W:4813-4818). Without a recorded pass he gets a text and no search (W:4838-4848).
4. **Which draws.** Steps 0 and 1 use the search's own version, Steps 2 to 6 the newest at the start of the run or of the next search (W:1680-1737). The child checks the version it is given (W:3614-3623, O:2040-2093).
5. **Single runs.** A start from Step 0 or 1 that ends before Step 5, and the poll's test mode, open no next search (W:1277-1281). A failed window is noted for the next full start (W:4961-4965).
6. **A busy database** ends the run with a text; the window is kept (W:4701-4707).

**It ships ON** (P:211-212). So an ordinary start of Steps 1 to 5 or 6 can now run up to four windows where main runs one, and halts after the last. A second start from Step 1 beside a WATCHER at work is refused. After a stop or kill in the middle of a window the next start from Step 1 halts for a person. Off for good: `mode` to `off` (P:211). There is no option for one run. A start at Step 2, 3 or 5 gives the same commands, texts and result as main (`l165a`, point 7, before the last correction).

### Base and copy

Base `e08f9ba644ac26539ce91c08cf7dad38e92a5394` plus `package_l168a.diff`: 113 hunks in 11 files, two of them new, nothing committed. Checked by s838a in a `git archive` tree: it applies with `--whitespace=error-all`, no offset. **The diff under review is `package_programs.diff`** (62 hunks: W +679 -57, O +126 -10, L +11 -1, P +4 -3). `package_tests.diff` (51 hunks in 7 files) is in the records folder. Together they hold the same hunks, byte for byte.

### Records, in `docs/drafts/item4335_gemini_r1_20261225/`

| File | sha256 |
|---|---|
| `package_programs.diff` | `f49631010cd38221d4d7145decb04b9cc4bf937cb6997ebf734605ece8be371e` |
| `package_tests.diff` | `f35afb02115267e7b685bd44912f68c8189681cc043297f992e22cb410cc4a54` |
| `package_l168a.diff` | `28121050e2caeba3186f6ec3c1d82c7bfba794e5c7e62a37d19a924f8f306823` |
| `delta_since_l165a.diff` | `6e3f166397a43161fad1f688045132a1e841fc19221602e6953ae02e39515c0a` |
| `READY_l161a.md` | `6c08581307ff274b891d12451121f304062032eb2c2dfc91a27cc29fb59d3075` |
| `READY_l168a.md` | `f235869503bac2db81ab33379087c13c03df6bf42aa6e0c0065b021f56e9183b` |
| `ATTACK_l157a.md` | `3156f0e9cc5f06048b41f6980165ec6d8d5e8d046699e46b49e024606cef8ce0` |
| `ATTACK_l165a.md` | `683b4c0b3ed36e43bbf17696d65813e4d5e15af90db549d5837e3772fa435ed2` |

Please reach your own answers from the code first; each report is one reader's opinion.

## The attack and the read, one line each

**`l157a`** (on `lu43`): BREAK 1, GAP 8, NIT 2.

- BREAK 1, a full run predicts from old draws without a word: **fixed** (W:1690-1695; RB:846).
- GAP 1, three suites red: **two fixed**; `tests/test_discovery_boundary.py` was corrected by reading and is **not run**.
- GAP 2, a test file fails by itself: **fixed**.
- GAP 3, a single run starts more searches: **fixed** (W:1277).
- GAP 4, used-up range: **fixed after a pass**; otherwise a text.
- GAP 5, busy database: **fixed**, he is told.
- GAP 6, 15 of 23 faults not caught: **in part**; P01, P06, P07, P09 and P20 are still without a test, of P08, P11 to P13 and P22 I found no later run.
- GAP 7, a halt after an ordinary stop: **left, stated**. GAP 8, a text can come twice: **left, stated**.
- NIT 1, late texts newest first: **left**. NIT 2, a close-only branch only tests reach (W:1515-1521): **left**.

**`l165a`** (on `l161a`): BREAK 1, GAP 8, NIT 2.

- BREAK 1, a short run beside a WATCHER at work is not refused: **fixed** by `l168a` (W:4795-4811, W:4961; RB:912, RB:936).
- GAP 1, a short run halts when a newer draw is there: **fixed** (RB:897).
- GAP 2, a second run in the same process keeps old draws: **fixed** (W:5536).
- GAP 3, used-up range stays silent: **fixed with a text** (W:4838; RB:969).
- GAP 4, 12 of 24 faults not caught: **in part**; D05, D10, P01, P06, P07, P09, P20 left without a test; D11 as planted cannot turn a test red, says the builder.
- GAP 5, a guard of item 54 dropped in a test: **fixed**.
- GAP 6, nothing starts Step 1 by itself outside test mode: **left, stated**.
- GAP 7, the newest version cannot be read (W:1715-1717), no test: **left, stated**.
- GAP 8, suites that need git: **run green** by `l168a`, except `test_discovery_boundary.py`.
- NIT 1, the policy text names neither single runs nor used-up ranges: **left**. NIT 2, order of late texts: **left**.

More limits: `READY_l168a.md`, "Limits of the whole package".

## Proof

All numbers are the builder's (`l168a`, on `e08f9ba` with the package, one test process at a time). s838a ran no test.

| Suite | Result |
|---|---|
| Round B, loop-back, round A | 193, 219, 139 passed |
| `test_b175_step1_child_manifest` | 88 passed |
| `test_watcher_b143_b144`, `test_attack_s467a_b143_b144`, `test_why_report_flags` | 61, 26, 32 passed |
| `test_why_report_auto` (script) | 24 of 24 gates, 21 of 21 mutants |
| `test_item54_inputs`, `test_practice_loop_item54` | 67, 46 passed |
| `test_watcher_loop_lane_a`; the two safety suites | 30 passed; PASS |
| Short start beside a WATCHER at work | 20 of 20 refused; the first run passed |

Not run by anyone: `test_discovery_boundary.py` to its end with the package (killed for memory under `l157a`), the landing proof, a real Step 1, a real chain. Children, datasets, texts and databases in the tests are made up.

## Scope

In scope: `package_programs.diff` and, for Q6, the changed tests. It can be answered by reading. Out of scope: item 54, item 16's workspace route, the sieve, the pipeline steps, any hit rate.

TFM is judged only by whether its prediction pools hit more often than `k/1000` on draws the sieve never saw. Nothing here measures that. Please apply no state-recovery test.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`. Please give a `file:line` for each claim about the code.

**Q1. Can one ended search get two next searches, or none, after a kill or with a second WATCHER?** The replacement L:788-799, L:831-835; the opener W:980-995; the record after the commit W:5043-5051; the restart W:4788-4818, W:5280-5298; the used-up range W:1096-1111.

**Q2. Can a run by hand of Steps 1 to 1, 2, 3 or 4 beside a WATCHER at work still spoil that WATCHER's window, or the other way round?** This was `l165a`'s BREAK 1; `l168a` closed it and nobody has read that since. W:1277-1281, W:4456-4481, W:4795-4811, W:4836-4837, W:4949-4965, W:4987-4990; tests RB:912, RB:936, RB:956.

**Q3. Is any setting of the ended search lost or changed without a word?** W:1446-1464, W:1504-1507, W:4974-4985, W:5035-5041; after a restart W:5285-5298; the child O:2040-2093, O:2733-2758.

**Q4. Can the limit of three next searches in a chain be passed, or set back to 0, without a pass at Step 5 or a person?** W:1059-1093 (a used-up range counts 0: W:1090-1092), W:4970-4973, W:4596-4610, W:4621-4662.

**Q5. Is the owner's stop kept at every step of the opening?** W:4418-4435, W:1467-1473, W:980-983, W:4819-4833, W:4966, W:4991-4996, W:5003-5019.

**Q6. Now that it is ON, what does an ordinary start do differently from main that this request does not say, and does a changed test ask for less than before?** The start W:5204-5223, W:5238-5243, W:5535-5537; a start after Step 1 W:4612-4646. Tests: LB:79-88 (rule for single runs replaced for most of the file), LB:1387, LB:1495-1497, LB:2120, LB:2153-2160, LB:2495-2510; RA:324-341; `tests/test_attack_s467a_b143_b144.py:238`.
