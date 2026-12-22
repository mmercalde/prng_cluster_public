# X-B183-LEDGER-HEADER R1: Alpha review request. CODE review before commit (row B183, the sealed ledger reader skips the approved setup header line)

## Prior record

**Thread check.** X-B183-LEDGER-HEADER is a new thread. `ls docs/exchange docs/exchange/to_beta docs/exchange/from_beta | grep -i -E 'B183|LEDGER-HEADER|HEADER'` finds nothing. Beta has met the subject twice, only as a pointer: X-B133-SEAL-DAMAGE R1 (`from_beta/X-B133-SEAL-DAMAGE_R1_BETA_REVIEW.md:3`, "`docs/TODO_CONSOLIDATED.md:426,433` put zero-length file handling for K4 and the header work in B176/B183 ... None of those separate builds is required here") and R2 (`from_beta/X-B133-SEAL-DAMAGE_R2_BETA_REVIEW.md:3`, "For K4 and the separate header change see ... (B176, B183)"). Three other requests list B183 among other rows (X-U2-DRAW-SOURCE R1 `:20,:34`, R2 `:17`; X-U5A-VERIFIER-OUTPUT R1 `:39`). None reviews it.

**Owner rulings** (ruling file `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`, git-ignored; cited as RF:<line> from the lead's extract):
- 2026-12-19 7:28 PM (row B183, `docs/TODO_CONSOLIDATED.md:433`): "read_ledger skips only the exact approved header bytes, only on physical line 1, physical line numbers kept; anything else on line 1 read as today. Its own small item, Claude-built, Beta before commit, lands after B133 with a refit."
- 2026-12-19 8:54 PM (RF:2931): "(a) approved header = the exact template with only the time varying in its fixed format. (b) binding: the loop treats a header-only ledger as empty (the header IS the empty state); the setup command does not write the binding."
- 2026-12-20 7:55 AM (RF:3174): "A1 yes (the same predicate covers the header-only receipts file, with one test ...). A2 yes (B176's setup refuses while a loop cycle is open; write it into B176's row). A3 confirmed (`:60` rejected). A4 its own master-list row, not in B183."
- 2026-12-20 8:58 AM block, approved 8:55 AM (RF:3236): "B183 Limit 2: a stated limit ... The pre-seal boundary records the receipts file but nothing compares it. A2 closes the setup route. Receipt damage after a seal is B133's ground, not B183's. ... B183's path is unchanged: s462a attack, then Beta before commit, landing after B133 with a refit."
- 2026-12-20, on the 9:12 AM check-in (RF:3258): "your calls stand (s462a's A01 and A06 into B183's package, then Beta ...)".
- RF:3077 (one line in the extract): setup "writes the approved header line (B183's exact template) into each of the four files, so a 0-byte ...". See Q5.

**Master-list rows.** B183 (`:433`): OPEN. B176 (`:426`): K4 part 2, the setup command writes the header; "Waits on row B183". B133 (`:383`): DONE `34caccf` 2026-12-21. B193 (`:443`): OPEN, HIGH, not landed; it also changes `pool_contract.py`.

**Searches run** (2026-12-22, worktree at `e0b341c`):

| Command and scope | Hits |
|---|---|
| `git grep -n -E -i 'B183\|ledger header\|header line\|setup header\|outcome-known-setup\|is_setup_header\|ledger_is_header_only' -- docs/PROJECT_FILE_CATALOG.md 'docs/TB_RULING_*' 'docs/TB_RULING_REQUEST_*' 'docs/PROPOSAL_*' 'docs/CHAPTER_*' 'docs/*_AUDIT.md' docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` | rows `:426`, `:433`; the two B133 reviews and three requests above; CHAPTER "header line" hits about document headers (unrelated). No TB_RULING, PROPOSAL, AUDIT, BACKLOG or LEADS hit. |
| `git grep -n -E 'read_ledger\|read_receipts\|receipts_path\|_jsonl_closed_lines\|_count_lines\|OutcomeKnown\(\|close_open_tail\|sealed_pools\|known_log\|_read_seal_files\|grade_sealed_ledger\|load_sealed_grading' -- '*.py' ':!tests'` | the reader table in "What was built" |
| `git grep -l -E 'pool_contract\|watcher_loop' -- tests` plus `docs/PROOF_CORE_LIST.md` | the suite list (42 files) |

**Labels**

| Item | Label |
|---|---|
| The rule (7:28 PM, (a), (b), A1, A3) | ALREADY RECORDED (rulings above). Built here. |
| Refit after B133; A01/A06 in | ALREADY RECORDED (RF:3236, RF:3258). |
| K1: K4 part 1 reads a header line as malformed | NEW as a measurement; the gap is ALREADY RECORDED (`scripts/outcome_known_backfill.py:149-151` stub; row B176). |
| BASE fact: B133's `_read_seal_files` calls a header-only ledger with no receipts file `RECEIPTS_FILE_LOST` | NEW (measured). |
| H16 part 4 assertion changed for B133 | NEW (test only). |
| Limit 2 | ALREADY RECORDED (RF:3236). |

**Not searched:** the host beyond the worktree and its clones, other machines, ser8 archives, the private repository, project files not in the repository, and the ruling file itself (not on the build host; the lead's extract was read).

## Request

- **Review class: BEFORE COMMIT.** The owner's 7:28 PM ruling: "Beta before commit". The change is on the grading path (`pool_contract.read_ledger`, read by the grader, Chapter 13 and the loop) and on the loop's binding (`agents/watcher_loop.py`).
- **Base commit:** `019c1629f2465f220dcdc3307858c458ce4c5320` (main today). The package was built and measured on `e0b341c`. Main has since gained three exchange commits and the B143+B144 landing (`019c162`: `agents/watcher_agent.py`, `chapter_13_triggers.py`, `run_step3_full_scoring.sh`, tests and docs). None of them touches a file of this package: `git apply --check` on `019c162` is clean, and the two code files on `019c162` have the BASE hashes in the table below. Lead rerun in the review clone (`LEAD_RERUN.md`): test_b183_ledger_header: rc 0, 18 passed in 7.98s; test_b183_reader_survey: rc 0, 11 passed, 3 xfailed in 0.43s. The 42-suite comparison in READY_s538a was measured on `e0b341c` and was not repeated on `019c162`.
- **Where the work is:** `/home/michael/tfm_worktrees/b183-beta-r1-20261222`. It is a clone of `019c162` with `package_s538a.diff` applied, uncommitted, no remote.
  - Records: `docs/drafts/b183_refit_20261222/`, read-only: this request, `package_s538a.diff`, `READY_s538a.md`, `SHA256SUMS_s538a` (the agent's sums), `LEAD_RERUN.md`, and added by the lead: `READY_s459a.md`, `ATTACK_s462a.md`, `package_s532a.diff`. `SHA256SUMS` covers the folder.
  - **Boundary:** write nothing in that clone or the main checkout except your review file. Run anything under `/tmp`. Every fixture is synthetic. Do not open a real ledger, receipts, grade, floor-log, pointer or draw file.
- **Files under review** (two changed, two new):

| File | sha256 at BASE | sha256 with the package |
|---|---|---|
| `pool_contract.py` | `eb0a092e95531fba01ede2f11b9c4688fae26f92ba7bc1e7cac96f0e23690c72` | `af2089d89334732b9aa45e70e83e43b79a652487ea9737d73605e034b723a7ea` |
| `agents/watcher_loop.py` | `5107df5869861000c6d77f19e3567757e7672ca4c0ebee110a7ba7b2d0fa863b` | `47984dd5a59d8248ebb767e346f692a324967d5dc22901f3f115fda00dc9cb3f` |
| `tests/test_b183_ledger_header.py` (new, 1058 lines) | — | `288fd1b74f845e6f6fea8c57f73524d3420b7bd588cc15e33da4a1d8ba8062e8` |
| `tests/test_b183_reader_survey.py` (new, 201 lines) | — | `dd2f1be098c50ff77564b54b69848e8e468ec2f79366b9e2cf7c91c78c784bfd` |

## What was built

Claude agents: build round 0 (Kamrui), fix round 1 s459a (A1), attack s462a (no BREAK; F1, F2 gaps; F3 = Limit 2), refit s538a (this package, on main after B133). The code is s459a's, unchanged apart from line numbers.

- `pool_contract.py:99-106` `SETUP_HEADER_RE`, `SETUP_HEADER_LEN = 92`: the template `{"format_version":1,"created_by":"outcome-known-setup","created_utc":"YYYY-MM-DDTHH:MM:SSZ"}`, only the time varies.
- `:798` `is_setup_header(line)`: 92 bytes, full regex match, and the time is a valid UTC instant (`datetime(...)`; `:60` rejected).
- `:814` `ledger_is_header_only(path)`: the whole file is 93 bytes, one LF at the end, and line 1 is a header.
- `:827-844` `read_ledger`: a closed physical line 1 that is a header yields no entry. Every other line, and a line 1 that is anything else, is read as before, and keeps its physical number. An open tail is checked first (`:841-843`), so an unterminated header is still `OPEN_TAIL`.
- `agents/watcher_loop.py:504-509` `bind_stream`: in the "no binding" branch, a ledger or receipts file that is header-only does not count as used. The grades file and anything else still do.

**Readers on BASE of the ledger, the receipts file and the floor log** ("same" = header-only reads as 0-byte, and header + records as the records alone, lines +1). Full table: READY_s538a §2.

| Reader | BASE | NEW |
|---|---|---|
| `read_ledger` `pool_contract.py:790` | header = record 1, malformed | same |
| `read_receipts` `:470`, `OutcomeKnown` `:564`, `open_intake_intents` `:728`, `outcome_known_intake` `:748` | same (schema-keyed) | same |
| B133 `_read_seal_files` `:1586` | header-only ledger + no receipts file = `RECEIPTS_FILE_LOST` | same |
| `grade_sealed_ledger` `:1624`, Chapter 13 `chapter_13_diagnostics.py:249`, `:330` | different (through `read_ledger`) | same |
| `bind_stream` `watcher_loop.py:472`, `seal_class` `:763`, `:1009` | different | same |
| `_ledger_stats`/boundary `:744-754`, `_count_lines`, `append_sealed` | physical by design | physical by design |
| **K4 part 1** `scripts/outcome_known_backfill.py:132, :181, :198` | header-only refused like 0-byte (same); header + records **refused** where records alone pass | unchanged: **K1** |

## Evidence

- **Package gates** `tests/test_b183_ledger_header.py`, 18 gates H01-H18: NEW 18 passed (pytest and script form); BASE (test file only) 16 failed, 2 passed (H07, H15, the "as today" gates).
- **Reader survey** `tests/test_b183_reader_survey.py`: NEW 11 passed, 3 xfailed (S07-S09, strict, K1); BASE 6 failed (S01-S03, B133's seal-file reader), 5 passed, 3 xfailed. With `--runxfail`, S07-S09 fail on the K4 refusal itself.
- **Suites, BASE against NEW**, 42 files, each in its own lane, two at a time, host `kamrui`: every red set identical by test id. Reds on both: G61, `test_ll_argv_behaviour`, X3_2, E09, E28 (main); 28 host reds in `test_loop_entry_replay`, `test_loop_wiring` and `test_step23_auto_proof` ("worker_hostname 'zeus-ubuntu-vm' but this machine reports 'kamrui'"); `todo_landing_check` C2 (`:328, 442, 476`) on both, C1 on NEW only (the master list is the lead's). `test_seal_damaged_b133` 56/56, `test_k4_outcome_known_backfill` 75/75, `test_grading_code_gates` ALL PASS on both.
- **Mutants:** 14/14 killed (MB1-MB9 shipped, MB10-MB14 = s462a's X15-X18 and X1). No anchor moved.
- **On top of B193** (scratch clone, `package_s532a.diff` then this package): one offset (+24), no conflict; B183 tests 29 passed 3 xfailed, `tests/test_lost_receipt_b193.py` 14 passed.
- **Attack s462a** (on `53e19fc`): 70,972 matcher candidates against an independent oracle, 0 disagreements (now H17); the 9 × 9 bind matrix leaves every file byte-, inode- and mtime-unchanged; no BREAK.

## Questions

**Q1. K1, K4 part 1.** `_closed_objects` (`scripts/outcome_known_backfill.py:154-178`) reads a header line as a malformed ledger record, receipt or floor-log line, so K4 refuses `ERROR_BACKLOG_STATE_UNKNOWN` on any set-up file that holds records (S07-S09). Its hook `_is_known_empty` (`:149-151`) is a stub left for "Part 2 ... (B176 and B183)". Is it sound to land B183 with K1 as a strict xfail for B176, given that K4 cannot run on a set-up stream until B176 lands? Is there any path on main today where K4 meets a set-up file?

**Q2. B133's readers.** Is there a reader of the ledger, the receipts file or the floor log on `e0b341c` that is not in the table, or that reads a header differently from what the table says? In particular: does any B133 damage code (`DMG_*`, `pool_contract.py:150-159` at BASE) count lines physically, so that a header changes it on NEW? One such reader is an OBJECTION.

**Q3. H16 part 4.** Since B133, Chapter 13 grades a *missing* receipts file beside ledger lines as seal damaged and a 0-byte one as unproven. The refit compares a header-only receipts file with the 0-byte one only (refit table, READY_s538a §1). Is the 0-byte file the right twin for "header-only is the empty state", or should a header-only receipts file beside ledger lines count as lost?

**Q4. The matcher and the reader.** Is there a line 1 that the reader skips and that is not exactly an approved header (time included), or an approved header on line 1 that is not skipped when closed? Is there any way the skip changes the physical number of another line? One such input is an OBJECTION.

**Q5. Which files get a header.** Row B183 names the ledger, the receipts file and the floor log; RF:3077 says "each of the four files". If setup also heads the grades file, H18 (A06, owner RF:3258) makes `bind_stream` refuse a freshly set-up stream, and the grade readers would meet the header. Is the package's exemption (ledger and receipts only) consistent with the rulings as written?

**Q6. Binding.** `bind_stream` (`agents/watcher_loop.py:504-509`) exempts a header-only ledger or receipts file, and only those. Is the exemption the ruling's "(b)" and A1, no wider? A 0-byte ledger beside a header-only receipts file binds as fresh (s462a O1); is that B176's question, as s462a says?

## Stated limits (not asked to fix; listed so the review can say if one is wrong)

- **Limit 2** (RF:3236, the owner's words): "The pre-seal boundary records the receipts file but nothing compares it. A2 closes the setup route. Receipt damage after a seal is B133's ground, not B183's." Measured by s462a A05.
- **K1** (Q1): a strict xfail for B176.
- READY_s459a Limit 3: a header-only receipts file with a populated ledger is refused; header + receipts with no binding is refused. Limit 4: `ledger_is_header_only` keeps its name though it judges the receipts file too. Limit 7: the test docstring points to round 0's READY, which is not in the repository.
- Round 0 Limit 1 (the ledger header on a 0-byte ledger, the ledger twin of Limit 2); leap second `:60` rejected (owner A3).
- s462a: the append-only receipts route (a receipt after the boundary naming an earlier line) is by reading only.
- Host `kamrui`: the loop suites' host-bound gates did not run their bodies; they are red on both sides.

## Not asked

B176's setup command, its lock and its K4 part 2 changes. B193's grading change. B133's damage rules themselves. `chapter_13_diagnostics.py:276-283` (owner A4, its own row). Nothing here touches the sieve, the pipeline steps or the rigs. Nothing here measures hit rate.
