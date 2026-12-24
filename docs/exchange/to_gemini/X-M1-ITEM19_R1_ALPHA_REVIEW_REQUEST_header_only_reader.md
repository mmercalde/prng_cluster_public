# X-M1-ITEM19 R1 - Alpha review request to Gemini: K4 reads a file holding only the approved setup header as empty (M1 item 19, Package A only; rows B176, B183)

Drafted by one Team Alpha agent (Claude, task s764a), 2026-12-24. It wrote none of the code under review. Codex built the package (first package cx-lh19, fix round 1 cx-lf19); Claude agents attacked it (l023a on the first package, l049a on fix round 1). Gemini reviews it in Beta's place, under the owner's yes quoted under "Request". The advisor ruled on 2026-12-24 9:49 AM that **Package A alone** goes to Gemini and then lands; the set-up module (the rest of the READY) is not in this review and waits for the set-up command.

## Prior record

**Searches run**, 2026-12-24, all on main `16b1e35c5f96b47183c636a2ac045a73233a0820`:

- S1 `git grep -nE '\bB176\b|item 19\b|ITEM19|X-M1-ITEM19|outcome-known-setup|_is_known_empty' HEAD -- CLAUDE.md AGENTS.md docs/PROJECT_FILE_CATALOG.md 'docs/TB_RULING_*' 'docs/PROPOSAL_*' 'docs/CHAPTER_*' 'docs/*_AUDIT.md' docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md 'docs/TEAM_BETA_*'` (`docs/TB_RULING_*` also covers `docs/TB_RULING_REQUEST_*`): five lines, all in `docs/TODO_CONSOLIDATED.md`. Read: row B176 (`:468`), row B183 (`:475`), the header note `:34` (B183 landed `7e99095`). `:497` (row B205, the owner-notice writer) and `:884` (a parked probe) matched on other words; read as one line each, neither decides this package.
- S1b `git grep -lE '\bB176\b|item 19\b|ITEM19|outcome-known-setup|_is_known_empty' HEAD -- docs/exchange`: 9 files. **Not read** beyond their names. The attack l049a cites Beta's X-B183-LEDGER-HEADER R1 Q1, Q5, Q6; not read by the drafting agent.
- S1c `git grep -nE 'item 19|item19|ITEM19|B176' HEAD -- docs/exchange/GEMINI_LEDGER.md docs/exchange/to_gemini docs/exchange/from_gemini`: no hit. No earlier Gemini review of M1 item 19 is recorded.
- S2 `/bin/grep -nE '\(19\)|setup' docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md`: read `:45` ("Kamrui — setup command attack (19)": "Keep existing result; finish the necessary minimal setup route once dependencies permit.") and `:65` (track 3, "first-seal/setup (18/19)"). `:123` read as one line.
- S3 `/bin/grep -n '^| B129 ' docs/TODO_CONSOLIDATED.md`: row B129 (`:421`), the activation checklist; read the first 1,600 characters.
- S4 `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:186-189` (VM101 Gemini gate: one job at a time, 120,000-byte prompt limit, no overlap with an active proof) and `:192` (quoted under "Request"). Read.
- S5 `docs/TODO_CONSOLIDATED.md:247` (standing rulings of 2026-12-15: every Gemini request opens with a prior record holding a "Searches run" block; a relay that copies the tree does not run on VM101 during a timed proof). Read.
- S6 callers, in a `git archive 16b1e35` tree with Package A applied: `grep -rn 'ledger_is_header_only\|is_setup_header' --include=*.py .` and `grep -rln 'outcome_known.jsonl\|receipts_path(\|read_receipts(\|OutcomeKnown(' --include=*.py .`; the hits outside `tests/` are listed in Q3.
- `AGENTS.md` section 5, `docs/exchange/GEMINI_RELAY_PROTOCOL.md` in full, `CLAUDE.md` (this session's operating contract).
- The builder's and the last attacker's prior records are in the records folder (`READY_lf19.md` and `ATTACK_l049a.md`, first sections).

**Documents that decide or record the subject**

| Document | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md:468` (row B176) | Owner 2026-12-19 4:25 PM and 4:59 PM item 7: K4 part 2, the one-time set-up command; the header line in each file, "so a real empty file has that header and nothing else. A 0-byte file then means damage or truncation, never 'empty'". OPEN, not built |
| `docs/TODO_CONSOLIDATED.md:475` (row B183) | Owner 2026-12-19 7:28 PM: the exact header bytes; `read_ledger` skips them only on physical line 1. LANDED `7e99095` (`pool_contract.is_setup_header`, `ledger_is_header_only`) |
| `docs/TODO_CONSOLIDATED.md:421` (row B129) | The activation checklist; the set-up command goes on it as a one-time step (row B176) |
| `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:45`, `:65` | M1 item 19, "setup (18/19)" |

**Labels**

| Item | Label |
|---|---|
| A header-only file is the empty state; a 0-byte file is damage | ALREADY RECORDED (rows B176, B183) |
| K4's three checks still stubs (`_closing_line_state`, `_first_seal_state`, `_floor_log_mark`) | ALREADY RECORDED (row B176, "the rest of part 2") |
| The attack's GAP-1, GAP-2, GAP-5 (K8), NIT-5, NIT-6 | ALREADY RECORDED (`ATTACK_l049a.md`); NEW to the master list |
| The builder's limits ("READY" section of `READY_lf19.md`) | ALREADY RECORDED (`READY_lf19.md`) |
| The advisor's ruling of 2026-12-24 9:49 AM (Package A alone) | as the lead's brief gives it; not on the master list (not checked) |
| The condition under "Stated limits" | ALREADY RECORDED (`ATTACK_l049a.md`, "Result") |
| The code under review | NEW |
| Anything that changes a ruling | none found |

**Not searched:** VM101 beyond this worktree, the Kamrui, SER8, the rigs, the private repository, project files outside the repository, `logs/` (the owner's ruling file; the yes below is quoted as the lead's brief and item 7's request give it, not read by the drafting agent), the 9 exchange files of S1b beyond their names, the first attack report (`ATTACK_l023a_item19.md`) and every probe file and output of either attack (not given to the drafting agent; not in this copy), the brief of M1 item 19, the builder's logs (`/tmp/lf19.rt1niU`), and the U4, U7 and U8 designs.

## Request

- Owner approval: Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list"
- (a) He said yes to the advisor's proposal, word for word: "Let Codex build Beta-class items too, with a different reviewer. A Claude agent attacks the code, and Gemini reviews it in Beta's place. The builder and the reviewer stay different models, which is what your rule protects." The second part of "both" (the number of Codex jobs) does not concern this review. Ruling file lines 5416 to 5426.
- (b) That trial named two items; **item 19 was not one of them.** The advisor, not the owner, widened it on 2026-12-23 3:48 PM, under the owner's delegation, to every M1 item with a checked brief and no builder. The owner was told and could overturn it. **The advisor, not the owner, named item 19.**
- (c) The same route stands in the workflow v1.4a, which the owner approved on 2026-12-23. `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192`, word for word: "Preserve the reported review routes: Codex-built code receives independent Claude attack and Gemini review (not Beta); Gemini-built code receives independent Claude attack and Beta review; other packages follow their existing authorized review classification. Do not silently substitute a reviewer to clear a queue."
- **Review class:** BEFORE COMMIT, as the lead's brief classes it. This is a reader on the seal-file path (what K4 accepts as an empty sealed ledger, receipts file or floor log before it writes floor lines). Gemini's review is not binding and holds nothing. The lead verifies each finding at its cited line; the owner decides what is done with it.

### Base commit

- **Base: `496fa25823fb7f145136ff13d168e01042ddc86a`** (main, M1 item 20). The request was written on `16b1e35` (rows B137 and B135); measured by the lead: `git diff --name-only 16b1e35 496fa25` over Package A's three files, `pool_contract.py`, `agents/watcher_loop.py`, `scripts/stage_release.py`, `scripts/make_loop_workspace.py` and the three older attack suites is empty, so every code line number below holds here. M1 item 20 changed `chapter_13_diagnostics.py` and `chapter_13_orchestrator.py`; Q3 names both without line numbers: please read them as they stand in this copy. Line numbers of `docs/TODO_CONSOLIDATED.md` are those of `16b1e35`; here they are 2 higher up to line 194, 3 higher from there to line 514 and 4 higher after it. This review copy is a clone of main's head when the lead builds it; the build script refuses any other base and checks the sha256 of every file below.
- Package A (`package_a_lf19.diff`) was built on `b7c5e937406c26d4aa9eed63fa8958b56e7a4204` (`READY_lf19.md`, "Fix-round evidence"). The last attack (l049a) ran on `c33d31d`.
- Measured by the rebasing agent (s767a) with `git apply --check -v` in a `git archive 16b1e35` tree: **all 15 hunks of the three files apply in place (2, 5 and 8 hunks), none moved, none failed.** No refit. After `git apply` the three files hash exactly as `READY_lf19.md` lists them (table below).
- Why nothing moved: `git diff --stat b7c5e93 16b1e35` over the three paths and `pool_contract.py` is empty; the two commits between the attack's base `c33d31d` and `16b1e35`, `6f70b93` (row B119, Step 5) and `16b1e35` (rows B137 and B135, Step 3's dead-rig re-score), touch none of them.
- `scripts/outcome_known_backfill.py` and the two test files are byte-identical in Package A and in the full fix-round package (same sha256 in `READY_lf19.md`'s table). Package A is the full package without the two new set-up files.
- **No test has been run on this base**, by anyone. See "Proof".

### Files under review (after Package A alone is applied)

Line numbers in this request are those of this copy. They equal the builder's and the attacker's, since nothing moved.

| File | Lines (main) | Package A (+/-, hunks) | sha256 in this copy |
|---|---|---|---|
| `scripts/outcome_known_backfill.py` | 397 (395) | +5 −3, 2 | `cdb2a4477b45be98b35fca0531bfa6b0ac07e76f40df121ce22aa9bad099aa48` |
| `tests/test_b183_reader_survey.py` | 197 (201) | +16 −20, 5 | `33069b88921bc0a1654fdbdf59bf74fb7b9a716f5b8e453d89b7814cfea0648e` |
| `tests/test_k4_outcome_known_backfill.py` | 555 (515) | +63 −23, 8 | `6c891689d38fba002564be500f1023f88c9706fa103670e938480c4d40be4cc2` |

Not in this copy and not under review: `utils/outcome_known_setup_state.py` and `tests/test_outcome_known_setup.py` (the set-up module and its tests).

Records, in `docs/drafts/item19_gemini_r1_20261224/`:

| File | What it is | sha256 |
|---|---|---|
| `package_a_lf19.diff` | Package A as built and last attacked, against `b7c5e93`; applies unchanged on this base. Read this first | `28497a68185c0c57736021953627835a685960977281e565d441c5da067fd603` |
| `READY_lf19.md` | The builder's report, fix round 1 (Codex, cx-lf19). It speaks of both Package A and the set-up module | `65cec20e6812186b528246d83ec18cecc354baf77523571c3d29e9ec5f8dc798` |
| `ATTACK_l049a.md` | Attack on fix round 1 (Claude agent l049a). It speaks of both | `ac55d6579a5e62c63b8b95f19e77f393152d495abfd05a14665f0d3c9bb2c8a9` |

The full package diff, the delta since lh19, the first attack (l023a), every probe and its output, and the builder's logs are not in this copy. Please reach your own answers from the code first; the attack report is one reader's opinion.

## What is built (Package A)

- **No switch, no option, no configuration.** The change acts only on files that hold the approved setup header (`pool_contract.is_setup_header`, `pool_contract.py:829-842`, landed with row B183). No code on main writes such a header (`ATTACK_l049a.md`, "Result").
- **K4, `scripts/outcome_known_backfill.py`.** `_is_known_empty` (`:149-151`) was a stub returning `False`; it now returns true only when the file's closed lines are exactly one line and that line is an approved header. `_closed_objects` (`:154-180`) skips an approved header on physical line 1 only (`:164-166`) and applies the old checks to every later line. The three strict readers that use it, `_ledger_targets` (`:132-146`), `_has_receipts` (`:183-197`) and `_read_floor_log` (`:200-217`), are not themselves changed. A 0-byte file is refused as before (`:160-161`).
- **`tests/test_b183_reader_survey.py`.** S06 becomes "header-only is known empty, 0-byte is refused" for each of the three readers (`:162-174`); the strict expected-failure marks on S07 to S09 (`:177-196`) are removed; the docstring is updated (`:15-16`).
- **`tests/test_k4_outcome_known_backfill.py`.** The fixture (`:70-85`) writes the header into the ledger, the receipts file and the ledger lock in place of 0-byte files, and no longer patches `_is_known_empty`; new damage cases (`:227-253`); the command-line test runs the module itself, dry and `--write`, with and without a known key (`:307-336`); two older tests adjusted to the header (`:426-427`, `:534-535`).

## What is not built

- **The set-up module** (`utils/outcome_known_setup_state.py`, publisher and validator) and its test file. Built in the full package, not in Package A, not in this review, called by nothing; it waits for the set-up command (advisor, 2026-12-24 9:49 AM).
- **The set-up command and preflight, the set-up-required check in loop binding and K4, command acceptance, the activation handoff** (`READY_lf19.md`, "READY" table, rows marked "Out").
- **K4's three stubs** stay stubs: `_closing_line_state`, `_first_seal_state`, `_floor_log_mark` (`scripts/outcome_known_backfill.py:86-103`; row B176, "the rest of part 2").

## Proof

Nobody has run a test on the base `496fa25` or on `16b1e35`. All numbers are CPU only, one test file at a time, on synthetic fixtures under a temporary folder.

| Run | Who, on which base | With Package A alone? | Result |
|---|---|---|---|
| `tests/test_b183_reader_survey.py` | builder, `b7c5e93` (`a-green`); l049a, `c33d31d` | yes, both | 16 passed (main: 11 passed, 3 expected failures) |
| `tests/test_k4_outcome_known_backfill.py` | builder (`a-green`); l049a | yes, both | 98 passed (main: 75 passed) |
| Survey with the new expectations on main's readers (`a-red`) | builder, `b7c5e93` | main readers | 6 failed (S06 ×3, S07, S08, S09), 10 passed |
| `tests/attack_s439a/…`, `attack_s445a/…`, `attack_s450a/…` | l049a, `c33d31d` | yes | 172 P 6 S; 238 P 2 X; 46 P 4 X; same as main. (Builder, full package: s450a 1 failed, from an untracked probe file in its clone; l049a found it green in a clean tree) |
| 39 shapes × three files × dry and `--write` (234 K4 runs) | l049a, `c33d31d` | yes | no refused run and no dry run changed a file; 10 accepted (6 = GAP-1, 4 = NIT-6); main accepts none |
| Every one-byte change of the header, 23,715 per file | l049a | yes | 88 accepted, each another valid digit in the time |
| Streams with no header (436 K4 runs: 0-byte, missing, good, torn, junk; dry, `--write`, help, wrong options) | l049a | "the package" (the report does not say which; K4's file is byte-identical in both) | exit code, output, message and files identical to main |
| Planted faults in the reader (K1-K11) | l049a | yes | 10 of 11 caught; K8 not caught (GAP-5) |

Peak memory: about 0.5 GB for l049a; the builder capped each run at 6,000,000,000 bytes address space; no test stopped for memory. Not run by anyone: `tests/test_b183_ledger_header.py` (l049a, section 3: imports no changed module, needs git history), the landing proof on the wider list (`docs/PROOF_CORE_LIST.md`), and anything on `16b1e35`.

## Stated limits (the attacker's own sense)

The attacker's result (`ATTACK_l049a.md`, "Result"): **BREAK 0, GAP 5, NIT 6.** "Package A can land alone: yes, with one condition." Which findings concern Package A:

| Finding | Concerns Package A? |
|---|---|
| GAP-1 (a ledger or receipts file cut back to its header line reads as empty) | yes |
| GAP-2 (Package A takes away K4's last stop while three checks are stubs) | yes |
| GAP-3 (publisher checks only its own seven names) | no, set-up module |
| GAP-4 (after set-up, a lost or damaged set still binds fresh) | no, set-up module and the unbuilt check; its K4 part ("K4 accepts the half-finished set") is the same reader behaviour as GAP-1 and GAP-2 |
| GAP-5 (15 planted faults pass the package's tests) | only K8 |
| NIT-1, NIT-3, NIT-4 | no, set-up module and READY's wording about it |
| NIT-2 | READY's row numbers only (records) |
| NIT-5 (`tests/attack_s450a/test_attack_s450a.py:305-306` out of date) | yes, its subject; that file is not changed by Package A |
| NIT-6 (a floor log whose header was torn and then closed, with a good row after it, is accepted) | yes |

**The condition, to stand under these limits:** nobody writes a header into a stream's files by hand before the set-up command exists.

1. **GAP-1.** A ledger or receipts file cut back to exactly its header line reads as empty; with `--write`, K4 then appends floor lines (4 in the probe). "The bytes are identical to a real empty file, so a reader cannot tell. It follows from the ruled definition of empty and is not a coding fault. READY does not state it." (`scripts/outcome_known_backfill.py:149-151`.)
2. **GAP-2.** On main K4 refused every one of 691 runs; with Package A, three header-only files and a lock are enough for K4 to write, while `_closing_line_state`, `_first_seal_state` and `_floor_log_mark` do nothing (`:86-103`). Headers plus a retained `pool_grades.jsonl`, `release_record.jsonl` or `children.jsonl`, `--write`: exit 0, 4 lines written. No code on main can make such a stream; it needs a hand-made header.
3. **GAP-5, K8.** A header with a CR, followed by rows, accepted, is not caught by the package's tests: `test_refuses_damaged_header_or_remainder` tests a CRLF header alone, never with a good row after it. The code itself refuses it (the attack's probe).
4. **NIT-5.** The comment at `tests/attack_s450a/test_attack_s450a.py:305-306`, "no seal-file state lets a write run proceed today", is no longer true with headers.
5. **NIT-6.** A floor log whose header was torn and then closed, with a good row after it, is accepted, read as records, not as empty. The tolerance of a closed torn line in the floor log is older than this package; READY does not say it also covers the header.
6. **READY's own limits** ("READY" section): "The K4 readers can also accept intact headers alongside a missing completion record or a zero-byte lock." The attacker: true, and leaves out GAP-1; "Package A is independently usable" is true to land and leaves out GAP-2 for use.

## Scope

In scope: what Package A changes for a stream with no header; how the K4 readers tell an intact header from data and damage from a header; whether the other readers and writers of the same three files and the lock meet a header the same way; the open findings above as fix-or-limit questions; whether the tests compare what they say. All of it can be answered by reading.

Out of scope: the set-up module and its tests, the set-up command, the set-up-required check and the activation handoff (not in this copy, not built or not under review); the header format and `read_ledger`'s skip (row B183, landed); K4 part 1 as landed (`6358dbd`) apart from the two changed functions; the three stubs' future contents (U4, U7, U8); the sieve, the pipeline steps and any hit rate.

TFM is judged only by whether its prediction pools hit more often than `k/1000` on draws the sieve never saw. This change governs which seal-file states K4 accepts as empty before it writes floor lines. Please apply no state-recovery test.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`. Please give a `file:line` for each claim about the code.

**Q1. What changes for a stream whose files hold no header?** Read `scripts/outcome_known_backfill.py:149-151` and `:154-180` (the header test at `:158` and `:165`) with `pool_contract.is_setup_header` (`pool_contract.py:829-842`) and `pool_contract._jsonl_closed_lines` (`pool_contract.py:490-500`). For a 0-byte, missing, torn, junk or record-holding ledger, receipts file or floor log, can any exit code, message or written line differ from main? Out of scope: files that hold a header (Q2).

**Q2. Can an intact header be taken for data, or damaged data for a header?** Same lines as Q1, and the three readers `:132-146`, `:183-197`, `:200-217`. Cases to check, not claims: a header not on physical line 1; two headers; a header with no final LF (the open tail at `:156`); a header followed by a closed torn line, in a seal file (`damaged_seal`, `:170-172`) and in the floor log (NIT-6); a header whose time is changed to another valid time; GAP-1 (a file cut back to its header). Out of scope: the header's byte format and the B183 matcher themselves (landed).

**Q3. Does every reader and writer of the same files that Package A does not change meet a header safely, and agree with K4 on what "empty" is?** Read `pool_contract.read_ledger` (`pool_contract.py:858`, skip at `:875`), `read_receipts` (`:503`), `ledger_is_header_only` (`:845-855`), `OutcomeKnown` (`:603`), the writers `append_records` (`:374`), `append_sealed` (`:455`) and `append_outcome_known` (`:663`), loop binding (`agents/watcher_loop.py:494-514`), and the other non-test files that name these files (`chapter_13_diagnostics.py`, `chapter_13_orchestrator.py`, `scripts/stage_release.py`, `scripts/make_loop_workspace.py`). Also the ledger lock: K4 takes it at `scripts/outcome_known_backfill.py:106-124` and never reads its bytes, and the test fixture writes the header into it (`tests/test_k4_outcome_known_backfill.py:79-80`). Is there a file state that one reader takes as empty and another as holding records, or that one refuses and another accepts, so that K4 writes floor lines the others would not support? Out of scope: changing any of those readers; the set-up module.

**Q4. Each finding left open: fix before landing, or limit?** One answer per item: GAP-1, GAP-2 (with the condition above), GAP-5 K8, NIT-5, NIT-6, and READY's two sentences in limit 6. Is any of them a behaviour, not a wording, that a reader or K4 would act on wrongly while the condition holds? Out of scope: GAP-3, GAP-4 and NIT-1, NIT-3, NIT-4 (set-up module); READY's row numbers; the design of a fix.

**Q5. Do the tests compare what they say they compare?** `tests/test_b183_reader_survey.py` S06 to S09 (`:162-196`); `tests/test_k4_outcome_known_backfill.py`, the fixture (`:70-85`), `test_refuses_damaged_header_or_remainder` (`:227-244`), `test_refuses_header_after_valid_floor_row` (`:247-253`), `test_cli_defaults_to_dry_run_and_reports_only_new_keys` (`:307-336`), and the changes at `:427` and `:534-535`. Does any assertion pass whatever the code does? The three older attack suites still replace `_is_known_empty` with a stand-in (`tests/attack_s439a/test_attack_s439a.py:62`, `:422`; `tests/attack_s445a/test_attack_s445a.py:48`, `:597`; `tests/attack_s450a/test_attack_s450a.py:75`, `:247`): which of their tests, if any, still exercise the code under review? Which missing case matters most? Out of scope: the set-up module's tests and the attacks' probes, which are not in this copy.
