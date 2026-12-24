# X-M1-ITEM7 R1 - Alpha review request to Gemini: the publication check and the Chapter 13 preview show no unreleased draw (M1 item 7; rows B139, B200, B201)

Drafted by one Team Alpha agent (Claude, task s761a), 2026-12-24. It wrote none of the code under review. Codex built the package (first package, then fix rounds cx-lf07 and cx-lg07); Claude agents attacked it (l032a on the first package, l040a on fix round 1, l050a on fix round 2). Gemini reviews it in Beta's place, under the owner's yes quoted under "Request". Fix round 2 was the last one allowed; the advisor ruled on 2026-12-24 9:30 AM that no further round runs, that what is left is a stated limit, and that the review goes to Gemini, then to the finisher.

## Prior record

**Searches run**, 2026-12-24, all with `git grep` on main `6f70b93c201bb898f055499b6dd2f2122d0befb3`:

- S1 `git grep -nE 'item 7\b|ITEM7|X-M1-ITEM7|release-safe|pre-release|staged.label|B139|B200|B201' HEAD -- CLAUDE.md AGENTS.md docs/PROJECT_FILE_CATALOG.md 'docs/TB_RULING_*' 'docs/PROPOSAL_*' 'docs/CHAPTER_*' 'docs/*_AUDIT.md' docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md 'docs/TEAM_BETA_*'` (`docs/TB_RULING_*` also covers `docs/TB_RULING_REQUEST_*`; `docs/*_AUDIT.md` covers `docs/CHAPTER_13_AUDIT.md`): about 60 lines, all in `docs/TODO_CONSOLIDATED.md` but one. Most match "item 7" of the **older build order** (the walk-forward gate, landed `c265d3c`, rows B64 to B93), which is not M1 item 7; read as one line each, none decides this package. Read in full: rows B139 (`:429`), B140 (`:430`), B200 (`:490`), B201 (`:491`). `docs/CHAPTER_13_AUDIT.md:192` matched on "item 7" (the walk-forward gate); read, not this item.
- S1b `git grep -lE` with the same pattern over `docs/exchange`: 79 files. **Not read** beyond their names, except as below. No file in `docs/exchange/to_gemini/` or `from_gemini/` names item 7 (S1c, `git grep -nE 'item 7|item7|ITEM7' HEAD -- docs/exchange/GEMINI_LEDGER.md docs/exchange/to_gemini docs/exchange/from_gemini`: no hit). No earlier review of M1 item 7 is recorded. The builder cites `docs/exchange/from_beta/X-U5A-VERIFIER-OUTPUT_R1_BETA_REVIEW.md:61`, `docs/exchange/to_beta/X-U0-LABEL_R1_ALPHA_REVIEW_REQUEST_staged_label.md:51,55` and `docs/exchange/to_beta/X-M1-ITEM5_R1_ALPHA_REVIEW_REQUEST_dataset_release_guard.md:26,39` (`READY_lg07.md`, Prior record); not read by the drafting agent.
- S2 `git grep -nE 'M1 item 7|item 7 \(M1|publication check|M1 7\b' HEAD -- docs/TODO_CONSOLIDATED.md 'docs/TEAM_BETA_*' docs/exchange docs/BACKLOG.md docs/LEADS.md`: read `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:65` ("publication check (7)", in track 3 "Live ingestion and release", whose result is "unreleased data stays outside learner access") and `:49` (item 7 in the ready attack queue). Row B188 (`TODO:478`, U1, the publication check module, landed) read as one line. The other five hits are exchange files that use the words "publication check" for other subjects; read as one line each.
- S3 `/bin/grep -n '^| B222 ' docs/TODO_CONSOLIDATED.md`: row B222 (`:505`), `check_released` in `utils/dataset_release.py`, landed `684a012`, called by no program. Read the first 700 characters.
- S4 `git grep -nE 'Gemini' HEAD -- 'docs/TEAM_BETA_*'`: read `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:186,189,192` (VM101 Gemini gate: one job at a time, 120,000-byte prompt limit, no overlap with an active proof; `:192` is quoted under "Request"). `:30,73,93,96` are role text, read as one line each.
- S5 `docs/TODO_CONSOLIDATED.md:245` (standing rulings of 2026-12-15: every Gemini request opens with a prior record holding a "Searches run" block; a relay that copies the tree does not run on VM101 during a timed proof). Read.
- S6 `git grep -nE 'staged|release' HEAD -- docs/CHAPTER_13_AUDIT.md`: no hit.
- `CLAUDE.md` (in full, as this session's operating contract), `AGENTS.md` section 5, `docs/exchange/GEMINI_RELAY_PROTOCOL.md` in full.
- The builder's and the last attacker's prior records are in the records folder (`READY_lg07.md`, `ATTACK_l050a.md`, first sections).

**Documents that decide or record the subject**

| Document | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md:429` (row B139) | Owner rulings of 2026-12-11: what is unreleased is not copied or shown before the first real stage |
| `docs/TODO_CONSOLIDATED.md:430` (row B140) | WATCHER loop's own two messages that name a version; a separate small package, not this one |
| `docs/TODO_CONSOLIDATED.md:490` (row B200) | U5a, fixed output of `scripts/verify_dataset_publication.py`, landed; this package builds on it |
| `docs/TODO_CONSOLIDATED.md:491` (row B201) | U0, `utils/staged_label.py`, the label `staged-<time>Z` of a staged version, landed; this package uses it |
| `docs/TODO_CONSOLIDATED.md:505` (row B222) | `check_released` exists and has no caller |
| `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:65` | M1 item 7, "publication check (7)" |

**Labels**

| Item | Label |
|---|---|
| No unreleased draw value or staged name is shown by the checker or Chapter 13 | ALREADY RECORDED (rows B139, B200, B201) |
| `check_released` on main with no caller | ALREADY RECORDED (row B222) |
| The attack's B1, G1 to G4, N8 to N10 | ALREADY RECORDED (`ATTACK_l050a.md`); NEW to the master list |
| The builder's limits and N1 to N4, N7 | ALREADY RECORDED (`READY_lg07.md`, "Limits") |
| The advisor's ruling of 2026-12-24 9:30 AM | as the lead's brief gives it; not on the master list (not checked) |
| The code under review | NEW |
| Anything that changes a ruling | none found |

**Not searched:** VM101 beyond this worktree, SER8, the rigs, the private repository, project files outside the repository, `logs/` (the owner's ruling file; the yes below is quoted as the lead's brief gives it, not read by the drafting agent), the 79 exchange files of S1b beyond their names, the first and second attack reports (`ATTACK_l032a.md`, `ATTACK_l040a.md`) and all attack probe files and outputs (not given to the drafting agent; not in this copy), the brief of M1 item 7 (`READY_lg07.md` names no brief file by path), the builder's scratch folder.

## Request

- Owner approval: Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list"
- (a) He said yes to the advisor's proposal, word for word: "Let Codex build Beta-class items too, with a different reviewer. A Claude agent attacks the code, and Gemini reviews it in Beta's place. The builder and the reviewer stay different models, which is what your rule protects." The second part of "both" (the number of Codex jobs) does not concern this review. Ruling file lines 5416 to 5426.
- (b) That trial named two items; **item 7 was not one of them.** The advisor, not the owner, widened it on 2026-12-23 3:48 PM, under the owner's delegation, to every M1 item with a checked brief and no builder. The owner was told and could overturn it. **The advisor, not the owner, named item 7.**
- (c) The same route stands in the workflow v1.4a, which the owner approved on 2026-12-23. `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192`, word for word: "Preserve the reported review routes: Codex-built code receives independent Claude attack and Gemini review (not Beta); Gemini-built code receives independent Claude attack and Beta review; other packages follow their existing authorized review classification. Do not silently substitute a reviewer to clear a queue."
- **Review class:** BEFORE COMMIT, as the lead's brief classes it. This is display and checking code on the release path (what the publication checker and Chapter 13 may show about a version not yet released). Gemini's review is not binding and holds nothing. The lead verifies each finding at its cited line; the owner decides what is done with it.

### Base commit

- **Base: `16b1e35c5f96b47183c636a2ac045a73233a0820`** (main, row B137). The request was written on `6f70b93` (row B119); measured by the lead: `git diff --name-only 6f70b93 16b1e35` over the seven files and over `utils/dataset_publication.py`, `utils/dataset_release.py` and `utils/staged_label.py` is empty, so every statement and line number below about `6f70b93` holds here, except the line numbers of `docs/TODO_CONSOLIDATED.md`, which are those of `6f70b93`. This review copy is a clone of main's head when the lead builds it; the build script refuses any other base and checks the sha256 of every file below.
- The package `package_lg07.diff` was built on `74952394c6bab7cb41b2b538484d4bd4f6da1906` (`READY_lg07.md`, Prior record). The last attack ran on `684a012`.
- Measured by the drafting agent with `git apply --check -v` in a `git archive 6f70b93` tree: **all 42 hunks of all seven files apply in place, none moved, none failed.** No refit. After `git apply` the seven files hash exactly as `READY_lg07.md` lists them (table below).
- Why nothing moved: `git diff --stat 7495239 6f70b93` over the seven paths is empty. Between `684a012` (the attack's base) and `6f70b93`, code changed only in WATCHER, Step 5, the parameter registry, the fetch transport and their tests (rows B119 and M1 item 1); none of these modules is imported by the four source files of the package (checked by reading their import lines).
- **No test has been run on this base**, by anyone. See "Proof".

### Files under review (after the package is applied)

Line numbers in this request are those of this copy. They equal the builder's and the attacker's, since nothing moved.

| File | On main? | Lines (main) | Package (+/-, hunks) | sha256 in this copy |
|---|---|---|---|---|
| `chapter_13_diagnostics.py` | yes | 1,585 (1,470) | +125 −10, 13 | `19635e428c3ae56c2ec284d22afca36fb323cd8c01a49c61b9318d65a87b895c` |
| `chapter_13_orchestrator.py` | yes | 1,528 (1,513) | +17 −2, 3 | `7b6ab41a759a577658131264b25e372c0863554e505ac3719294d6025be51894` |
| `pool_contract.py` | yes | 2,641 (2,641) | +2 −2, 2 | `b759eb227b124fe514fe013762d728102f309ba4063462bd9e2cda9e4b3a478f` |
| `scripts/verify_dataset_publication.py` | yes | 1,045 (869) | +201 −25, 21 | `90dcd435e154d95c46100c80ff01db0482908681a8cf90a721e5a2585e9a0acf` |
| `tests/test_u5_grading_output.py` | no, new | 385 | new | `76ff24f878b15f989e10c03b313ece929e37445d25eee035958470537f58add3` |
| `tests/test_u5_verifier_chain.py` | no, new | 181 | new | `3bad560a41d56c7dcfe328d417035f65831b3cc3397d38d618a13d848dd43953` |
| `tests/test_u5_verifier_release_output.py` | no, new | 82 | new | `e1af5a04e4fbe9ef55ebb8ecf8bf9c9ad38a5b4026a9eda3b21fcaafcf08cb8b` |

Records, in `docs/drafts/item07_gemini_r1_20261224/`:

| File | What it is | sha256 |
|---|---|---|
| `package_lg07.diff` | The package as built and last attacked, against `7495239`; applies unchanged on this base. Read this first | `d2677b8a46e659dd3ae01c6996d7a4edb4b29e8229f32316b9a674d84dfbb949` |
| `delta_since_lf07.diff` | Fix round 2 alone, on top of fix round 1 (4 files) | `fdb98ec73dcf19f609ed9d9f1c5bd6ba0bbc0fd8648ead82098cfc22aeb02091` |
| `READY_lg07.md` | The builder's report, fix round 2 (Codex, cx-lg07) | `40bfce009670e05a493cacd689d123cd341a52e624bb6add3cfa2a022f2d21af` |
| `ATTACK_l050a.md` | Attack on fix round 2 (Claude agent l050a) | `3c553bd7a5454e634481cd5dd9c6c8eebf59a387bda01b465ef7e8b182f12e95` |

The attacks' probes and outputs (`output/*.txt`, `probes/*.py`), the earlier attacks l032a and l040a, `READY_lf07.md` and the builder's scratch (`/tmp/lg07`) are not in this copy. Please reach your own answers from the code first; the attack report is one reader's opinion.

## What is built

- **No switch in a configuration file.** Every new behaviour sits behind a new command-line option that no program passes today (`ATTACK_l050a.md` section 6: the WATCHER loop starts the orchestrator without them, `agents/watcher_loop.py:912-918`). Each program picks its parser by whether the full option name is in its arguments.
- **Publication checker** (`scripts/verify_dataset_publication.py`). With `--release-safe` or `--predecessor FILE` (`:1010-1029`), a fixed public banner with no paths (`:439-442`, `:708-709`); the manifest, version and alias read once each as byte snapshots (`_read_snapshot`, `:619`; used at `:729-733`, `:826-832`, `:970-973`); check R0 always reports `RELEASE STATUS UNAVAILABLE`, with the staged label (`_staged_label`, `:97`, from `utils/staged_label.py`) only when the version checks passed (`:914-918`); `--release-safe` never exits 0 (`:936-937`). `--predecessor` adds P6 (`_direct_predecessor`, `:647-690`): the named predecessor's digest and strict record prefix, with repeated JSON keys refused in all three inputs (`_unique_object`, `:640`), and `UNAVAILABLE` marks for a root version, a practice lineage or missing evidence (`:91-94`, `:602`). A fixed-text parser that does not echo bad arguments (`_PublicArgumentParser`).
- **Chapter 13 diagnostics** (`chapter_13_diagnostics.py`). With `--pre-release` (`:1404-1410`, `:1493-1495`), only `--dry-run --pool-source sealed` is accepted (`:1498-1503`); it grades without writing, quietly (`load_sealed_grading(..., quiet=True)`, `:213` on; the quiet read of the frozen records `:250-255`; `warn_torn=False` `:269`), and prints either a list of fixed words (the due grade's state, or `DUE GRADE MISSING` / `UNKNOWN DUE GRADE STATE`, plus seven warning words, `:1064-1081`, `:1092-1100`) or, only for `GRADED_HIT`, `GRADED_MISS` or `ABSTAINED` with no warning, a JSON object with `RELEASE STATUS UNAVAILABLE`, the staged label and `"checked": "DATASET AND SEALED GRADING ONLY"` (`:1101-1104`). Exceptions map to fixed words and exit codes (`:1505-1530`). `--status` prints `RELEASE STATUS UNAVAILABLE` only (`:1499-1501`).
- **Chapter 13 orchestrator** (`chapter_13_orchestrator.py`). With `--pre-release`, it refuses every mode with `GOVERNED GRADING UNAVAILABLE`, exit 2, before anything is built; `--status` prints `RELEASE STATUS UNAVAILABLE` (`:1382-1392`).
- **Pool contract** (`pool_contract.py`). The torn-line warning can be turned off by the caller (`warn_torn`, default `True`, `:1730`, `:1806`); only the quiet grading turns it off.
- **Tests.** Three new files, 31, 30 and 6 cases (`READY_lg07.md`, "Tests and planted faults").

## What is not built

- **Release status.** No mode says a version is released: `check_released` (row B222) is called by nothing, so the status is always `RELEASE STATUS UNAVAILABLE`.
- **The ordinary modes are not made safe.** Ordinary Chapter 13 still prints the newest draw, its date, session and grade state, and error text that can carry a staged path; WATCHER starts it in ordinary mode; WATCHER's own messages are row B140 (`READY_lg07.md`, "Limits", last bullets; `ATTACK_l050a.md` section 10).
- **Six side files** (confidence map, model meta, survivors, policies, telemetry, previous diagnostics) are not read by the preview; the label's own text says so.
- **Checker `--recorded-chain` and P7**, cut (`READY_lg07.md`, "Cut").
- **Off.** With none of the new options, the attack measured every output equal to main (below), `--help` included.

## Proof

Nobody has run a test on the base `16b1e35` or on `6f70b93`. All numbers are CPU only, one test file at a time, on synthetic fixtures.

| Run | Who, on which base | Result |
|---|---|---|
| `tests/test_u5_grading_output.py`, `_verifier_chain.py`, `_verifier_release_output.py` | builder, `7495239`; l050a, `684a012` | 31, 30, 6 passed (both). Before fix round 2 (fix round 1 source, round 2 tests): 11 and 4 failed |
| 344-case fault matrix (l040a's probe) | builder, `7495239`; l050a, `684a012` | preview never healthier than the ordinary dry run except the 96 side-file rows; 84 exit differences (62 are 2 against 0, 22 are 99 against 0); 0 leaks; 0 preview writes; empty preview stderr in 688 runs |
| Off-mode comparison (exit, stdout, stderr, files) | builder, `7495239`; l050a, `684a012` | 2,064 of 2,064 equal after masking times, tracebacks and tree paths; 36 command lines without the full new option equal, `--help` included |
| Planted faults: l040a's list adapted | builder; l050a | 30 of 30 caught (both) |
| Planted faults: the first attack's list | l050a, `684a012` | 35 of 35 caught |
| Planted faults: new, in this round's lines | l050a, `684a012` | 24 of 27 caught; D17, D23, D27 not caught |
| Extra streams beyond the 344 (random fault pairs, no arm named, abstained, both) | l050a, `684a012` | 948, 344, 344: 0 healthier; abstained with no arm named: 1 healthier plus 6 with only an error count (B1) |
| 19 good publications through the checker | l050a, `684a012` | none newly refused |
| Neighbouring suites (U5a, U1, staged label, dataset release, K3, B179, B193, C13 audit G, K125, B161, B133, grading link G13-G57) | l050a, `684a012` | same counts on both trees; the reds listed in section 9 are red on both and come from the archive tree lacking git history |

Peak memory: 0.75 GB for l050a; the builder's runner capped each run at 5,859,375 KiB address space and no test stopped for memory. Not run by anyone: the landing proof on the wider list (`docs/PROOF_CORE_LIST.md`), the files l050a lists as "Not run" in section 9 (`test_loop_wiring`, `test_watcher_loop_lane_a`, `test_loop_entry_replay`, `test_practice_streams`, `test_s172_phase4_coordinator`, `test_chapter1_p0_corrections`, the other grading-link gates), and anything on `6f70b93`.

## Stated limits (the attacker's own sense)

The attacker's result (`ATTACK_l050a.md`, "Result"): both BREAKs of l040a fixed; in the 344 cases the preview is never healthier than the ordinary dry run apart from the six side files; nothing leaks; off is off. **One BREAK remains, outside the 344 cases.** Fix rounds are used up; the advisor ruled these to be stated limits.

**The advisor's sentence (2026-12-24 9:30 AM), for B1: "the label speaks for the newest draw and one arm".**

1. **B1, which the attacker counts a BREAK.** The preview reads the state of one record only: `chapter_13_diagnostics.py:1092` takes `due_grade`, the newest draw and one arm. The same grading call finds errors on older draws and on other arms (in the ordinary JSON as an `ERROR_*` count), and the preview drops them and prints the healthy label; both exit 0. Shown for: an older sealed draw changed, unreadable, holding a bad value, or with its known time missing or before its seal; two arms with the named arm healthy and the other late, bad or stale; two arms, none named, healthy arm first in the ledger; ledger lost after grading with the pool abstained and no arm named. The damage passes out of sight at the next draw. The attacker also gives the case for GAP: Chapter 13 reports the newest draw by design, a named arm is the arm asked for, no value is shown and no program reads the preview.
2. **G1.** Several arms and no `--sealed-arm`: the label can show while the grader counts nothing (`counted_due` false); which arm is shown depends on the order of the ledger.
3. **G2.** `READY_lg07.md` says no code matches `check_released`; on this base `utils/dataset_release.py:539` defines it (row B222). The conclusion ("release status unavailable even for a version already released") still holds, since nothing calls it. READY's row numbers for B139 to B201 are also out of date (now `:429`, `:430`, `:490`, `:491`).
4. **G3.** Three of 27 new planted faults are not caught: **D17**, the ordinary run gains two new keys and no new test fails ("off would not be off"); D23, `--release-safe` alone refuses a repeated manifest key; D27, a repeated key refused only when the two values differ.
5. **G4.** A healthy new stream is shown as a fault: the first draw, with no sealed pool yet, gives `ERROR_MISSING`; a back-fill version with the same newest draw gives `DUE GRADE UNSETTLED`. The ordinary run says the same.
6. **N8.** A repeated manifest key is reported as `[M1] FAIL pointer manifest is valid JSON`; the refusal is right, the words name another fault. **N9.** An unfinished last ledger line gives the label; the ordinary run only records `ledger_open_tail`. **N10.** `DUE GRADE MISSING` and `ERROR_MISSING` look alike.
7. **Carried from earlier rounds, stated in `READY_lg07.md` "Limits":** a wrong manifest `last_draw` and a folder in place of the grade file still give the label (the ordinary run is silent too); a folder or missing outcome-known log is read as empty; a linked current version file passes the ordinary checker and fails the opted-in one; N1 (strict-ASCII `--release-safe` traceback), N2 (misspelled options echo through the ordinary parser), N3 (orchestrator error says `INVALID DIAGNOSTICS ARGUMENTS`), N4 (`--release-safe` cannot exit 0; exit 2 also covers bad arguments), N7 (ordinary `--help` omits the new options).

## Scope

In scope: what this package changes while none of its options is used; whether, with an option used, any value of an unreleased draw can reach a reader; the attack's B1, G1 to G4 and N8 to N10 as fix-or-limit questions; whether the tests compare what they say. All of it can be answered by reading.

Out of scope: rows B139, B140, B188, B200, B201 and B222 themselves (landed or ruled separately); the ordinary modes' own output, which is main's behaviour and B140's subject; the release policy and `check_released` callers (M1 items 5, 16 and 17); the sieve, the pipeline steps, the grading rules of `pool_contract.py` beyond the two changed lines; and any hit rate.

TFM is judged only by whether its prediction pools hit more often than `k/1000` on draws the sieve never saw. This change governs what a checker and a diagnostic may print about a version not yet released. Please apply no state-recovery test.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`. Please give a `file:line` for each claim about the code.

**Q1. What acts while the new options are not used?** Every changed line that runs without `--pre-release`, `--release-safe` or `--predecessor`: `chapter_13_diagnostics.py:222`, `:250-255`, `:263-269`, `:336`, `:363-366`, `:415-417`, `:421-422`, `:438-440`, `:450-452`, `:1123`, `:1135`, `:1404-1410`; `chapter_13_orchestrator.py:50-53`, `:1286-1287`, `:1382`, `:1386`; `pool_contract.py:1730`, `:1806`; `scripts/verify_dataset_publication.py:703-715`, `:728-735`, `:826-840`, `:914`, `:922-937`, `:970-976`, `:1010-1023`. Candidates to check, not claims: the order of the `OutcomeKnown` construction (`:263`), D17 (stated limit 4), the full-name test that picks the parser (`:1405`, checker `:1012`) against argparse's abbreviations, and any other caller of `generate_diagnostics` or `verify()`. Out of scope: the opted-in paths (Q2).

**Q2. Can any value of an unreleased draw reach a reader, a log, a file name or an error text by this package?** "Value" means a draw value, a version name or digest, a date, a path or a traceback. Read the opted-in paths: `chapter_13_diagnostics.py:1084-1104`, `:1135-1139`, `:1498-1530`; the loader under `quiet=True`, `:213-460`, including the prints at `:428` and the raise at `:259`; `utils/dataset_publication.py:141` (`_read_frozen_records`, landed, only as called here); `pool_contract.py:1624-1631`; `chapter_13_orchestrator.py:1382-1392`; `scripts/verify_dataset_publication.py:619-690`, `:700-725`, `:910-937`, `:1010-1040`. Consider stdout, stderr, exit codes, files written (owner notices, grade files, release records), and a Python caller of `generate_diagnostics(..., pre_release=True)` that sees the exception itself. Out of scope: the ordinary modes (B140 and "What is not built").

**Q3. Stated limits 1 and 2 (B1 and G1: the label speaks for the newest draw and one arm): fix before landing, or limit?** Read `chapter_13_diagnostics.py:1092-1104` and the arm choice in the loader (`:270` on, "one primary arm"). Is the attacker's account right? Does the advisor's sentence describe what the code does, completely? Out of scope: the advisor's ruling itself; the design of a fix.

**Q4. Stated limit 4 (G3; D17 above all): fix before landing, or limit?** Which test, if any, would fail if the ordinary run gained the two keys `counted_ledger_unreadable` and `outcome_known_unreadable` (set only under `quiet` at `chapter_13_diagnostics.py:415-417`)? Same question for D23 and D27 (`scripts/verify_dataset_publication.py:640`, `:729-733`). Out of scope: the 30 and 35 faults already caught.

**Q5. Stated limits 3, 5, 6 and 7 (G2, G4, N8 to N10, the carried limits): fix before landing, or limit?** One answer per item. Is any of them a behaviour, not a wording, that a reader of the preview or the checker would act on wrongly? Out of scope: the READY's row numbers.

**Q6. Do the tests compare what they say they compare?** The three new files: `tests/test_u5_grading_output.py` (18 test functions, `:11` to `:366`), `tests/test_u5_verifier_chain.py` (11, `:80` to `:175`), `tests/test_u5_verifier_release_output.py` (6, `:11` to `:62`). Does any assertion pass whatever the code does? Does `test_preview_classifies_every_grade_state` (`:292`) read the grader's own list of states (`pool_contract.py:116-131`) or a copy? Which missing case matters most? Out of scope: the attack's probes, which are not in this copy.

**Q7. Same file, same rows (own question).** The quiet loader reads the records with `_read_frozen_records(frozen)` (`chapter_13_diagnostics.py:250-253`); the ordinary loader with `PC.load_rows(frozen.path)` (`:255`). Can the two give different rows, or a different newest draw, for one file, so that the preview and the ordinary run grade different things? Out of scope: `utils/dataset_publication.py` itself (row B188, landed).
