## Prior record

**Searches run** (task s772a, 2026-12-24, worktree HEAD `36c0a3b`):

- S1 `git grep -n -E '\bB176\b|item 19\b|ITEM19|X-M1-ITEM19|outcome-known-setup|_is_known_empty' HEAD -- docs/PROJECT_FILE_CATALOG.md 'docs/TB_RULING_*' 'docs/PROPOSAL_*' 'docs/CHAPTER_*' 'docs/*_AUDIT.md' docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md` (`TB_RULING_*` also covers `TB_RULING_REQUEST_*`): five lines, all in `docs/TODO_CONSOLIDATED.md` (`:38`, `:473` row B176, `:480` row B183, `:502` row B205, `:891` a parked probe). Read: B176 and B183 in full; `:38`, `:502` and `:891` as one line each.
- S2 `git grep -l -E 'ITEM19|ITEM7|item 19\b|B176' HEAD -- docs/exchange`: 36 files (Beta threads on B133, B183, item 7's lane 1 and plan, B193, the notice writer, and others). Read by name only. None is a Gemini file.
- S3 `ls docs/exchange/to_gemini docs/exchange/from_gemini` and the last rows of `docs/exchange/GEMINI_LEDGER.md`: three Gemini threads on main (X-B39-S149, X-B123-D3, X-B179-FINAL-GRADE-TARGET). **Neither X-M1-ITEM19 nor X-M1-ITEM7 is on main yet.**
- S4 `scripts/owner_land.py:1-60`, `:84-93`, `:328-367`, `:520-550` and `scripts/gate12_parity_gate.py:174-185`: which paths the script refuses.
- S5 the inputs given (`~/s772a_inputs`, 14 files, `sha256sum -c --quiet SHA256SUMS_lead` exit 0): READY_lf19, ATTACK_l049a, Package A, item 19's and item 7's Gemini request, review and ledger line, and the item 25 landing set used as the form.

**Documents that decide or record the subject**

| Document | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md:473` (row B176) | Owner 2026-12-19 4:25 PM and 4:59 PM item 7: the one-time set-up command and the header line, "so a real empty file has that header and nothing else. A 0-byte file then means damage or truncation, never 'empty'". OPEN, not built. Its note of 2026-12-22 says part 2 needs header-only handling and that S07-S09 then become ordinary tests |
| `docs/TODO_CONSOLIDATED.md:480` (row B183) | The exact header bytes; `read_ledger` skips them only on physical line 1. LANDED `7e99095` |
| `docs/TODO_CONSOLIDATED.md:426` (row B129) | The activation checklist; the set-up command goes on it as a one-time step |
| `READY_lf19.md` (records folder) | The builder's report, fix round 1, with the "READY" limits and the table of parts not built |
| `ATTACK_l049a.md` (records folder) | BREAK 0, GAP 5, NIT 6; "Package A can land alone: yes, with one condition" |
| `docs/exchange/from_gemini/X-M1-ITEM19_R1_GEMINI_REVIEW.md` (in this set, not on main yet) | Q1 to Q4 NO OBJECTION, Q5 SUGGESTION, three test findings |

**Labels**

| Item | Label |
|---|---|
| Header-only file is the empty state; 0-byte file is damage | ALREADY RECORDED (rows B176, B183) |
| The condition | ALREADY RECORDED (`ATTACK_l049a.md`, "Result"; the Gemini request, "Stated limits") |
| GAP-1, GAP-2, GAP-5 K8, NIT-5, NIT-6, the two READY sentences | ALREADY RECORDED (`ATTACK_l049a.md`; request "Stated limits"); NEW to the master list (row B176's note in `todo_edit.diff`) |
| K4's three stubs and the parts not built | ALREADY RECORDED (row B176, "the rest of part 2"; `READY_lf19.md` "READY" table) |
| Gemini's Q5 and its three findings | NEW (to the repository) |
| Gemini's cite `READY_lf19.md:65,72` is off (the sentences are at `:90` and `:94`) | NEW, records only |
| Anything that changes a ruling | none |

**Not searched:** the host beyond this worktree, the Kamrui, SER8, the rigs, the private repository, `logs/` (the owner's ruling file), project files outside the repository, the first attack report l023a and every probe file and log of the builder and both attacks (not given), item 7's package and its records folder `docs/drafts/item07_gemini_r1_20261224/` (not given; only item 7's exchange record is in this set), the U4, U7 and U8 designs, and the 36 exchange files of S2 beyond their names.

## What lands

**Base: `36c0a3b2cd6ee8789cc7208d7c1de34379e16c2d`** (main, M1 item 6). Proof and scratch folders: none left (s772a's trees under `/tmp/s772a*` were removed at the end of the job).

**M1 item 19, Package A alone** (rows B176 and B183): K4 (`scripts/outcome_known_backfill.py`) reads a ledger, receipts file or floor log that holds only the approved setup header as empty. It skips that header only on physical line 1 and checks every later line as before. A 0-byte file is still refused. No switch, no option, no setting. No code on main writes a header, so for today's streams nothing changes.

`utils/outcome_known_setup_state.py` and `tests/test_outcome_known_setup.py` stay out. They wait for the set-up command.

| Changed file | sha256 after the package |
|---|---|
| `scripts/outcome_known_backfill.py` | `cdb2a4477b45be98b35fca0531bfa6b0ac07e76f40df121ce22aa9bad099aa48` |
| `tests/test_b183_reader_survey.py` | `33069b88921bc0a1654fdbdf59bf74fb7b9a716f5b8e453d89b7814cfea0648e` |
| `tests/test_k4_outcome_known_backfill.py` | `6c891689d38fba002564be500f1023f88c9706fa103670e938480c4d40be4cc2` |

`package_i19_land.diff` is lf19's `package_a_lf19.diff` byte for byte (sha256 `28497a68…`). On a `git archive 36c0a3b` tree, `git apply --check -v --whitespace=error` passes; all 15 hunks apply with no offset. The three files then hash as above, which are the hashes in READY_lf19, in the Gemini request and in the attack. So the bytes built, attacked and read are the bytes that land.

## Who built, attacked and read

- **Built:** Codex, first package cx-lh19, fix round 1 cx-lf19 (base `b7c5e93`).
- **Attacked:** Claude agents l023a (first package) and l049a (fix round 1, on `c33d31d`): BREAK 0, GAP 5, NIT 6. "Package A can land alone: yes, with one condition."
- **Read:** Gemini in Beta's place, X-M1-ITEM19 R1, 2026-12-24 10:38 AM, on `496fa25`: Q1 to Q4 NO OBJECTION, Q5 SUGGESTION. It is not binding and holds nothing. Owner approval quoted in the request: Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list". The advisor, not the owner, named item 19 (request, "Request" (b)).
- **Nobody has run a test on `36c0a3b`.** The landing proof (`PROOF_LIST_i19.md`) is the first run on this base.

## Stated limits

**The condition: nobody writes a header into a stream's files by hand before the set-up command exists.**

1. **GAP-1.** A ledger or receipts file cut back to exactly its header line reads as empty, and with `--write` K4 then writes floor lines; the bytes are the same as a real empty file, so no reader can tell (`scripts/outcome_known_backfill.py:149-151`).
2. **GAP-2.** With Package A, three header-only files and a lock are enough for K4 to write, while its three checks `_closing_line_state`, `_first_seal_state` and `_floor_log_mark` still do nothing (`scripts/outcome_known_backfill.py:86-103`).
3. **GAP-5 K8.** No test in the package has a header with a CR followed by rows; the code refuses that file, but a fault that accepted it would pass the package's tests.
4. **NIT-5.** The comment at `tests/attack_s450a/test_attack_s450a.py:305-306`, "no seal-file state lets a write run proceed today", is no longer true once a file holds a header; Package A does not change that file.
5. **NIT-6.** A floor log whose header was torn and then closed, with a good row after it, is accepted and read as records, not as empty; this tolerance is older than the package.
6. **READY_lf19's two sentences.** "Package A is independently usable." is true for landing but leaves out GAP-2 for use. "The K4 readers can also accept intact headers alongside a missing completion record or a zero-byte lock." is true but leaves out GAP-1.

Gemini answered each of the six as a limit, not a fix before landing (review, Q4).

## Gemini's Q5 and its three findings: test-only suggestions, not taken

Each was read at its cited line in a `git archive 36c0a3b` tree with Package A applied.

| Finding | One sentence | Does the line say what Gemini says? |
|---|---|---|
| Q5 | Gemini suggests adding multi-line cases of a damaged header followed by a valid row to the K4 damage test. | Yes; this is finding 1. |
| 1 | `test_refuses_damaged_header_or_remainder` gives the `invalid-date` and `crlf` headers only as one-line files, and `test_refuses_header_after_valid_floor_row` puts a header on line 2 only in the floor log, not in the ledger or receipts file. | **Yes.** `tests/test_k4_outcome_known_backfill.py:230-231` are each the header alone (the only LF is the header's); `:247-252` write only `stream.log`. |
| 2 | In `test_k4_opens_only_contract_data_and_writes_no_values`, the field check `if any(...) for line in raw.splitlines()` passes if nothing was written. | **Yes.** `tests/test_k4_outcome_known_backfill.py:456-457`; the test does not count the lines it checks. Gemini also says this is older than the package and that other tests pin the four rows. |
| 3 | `test_S07_k4_ledger_header_plus_records` checks that the headed and plain ledgers give the same answer and that it is "ok", but not that the targets list holds the three targets. | **Yes.** `tests/test_b183_reader_survey.py:177-181`; two empty lists would pass. |

**3 of 3 true at their lines.** None says the code is wrong; Gemini says the submitted code at `scripts/outcome_known_backfill.py:165` is correct. They are not taken in this landing: Package A's lines are not changed. They are recorded in row B176's note for whoever writes the set-up command's tests.

Side note, records only: Gemini cites READY_lf19's two sentences as `READY_lf19.md:65` and `:72`. In the copy it read (same sha256 `65cec20e…`), they are at `:90` and `:94`.

## Parts that wait (row B176)

- The set-up command and its preflight (new `scripts/outcome_known_setup.py`).
- The set-up-required check in loop binding (`agents/watcher_loop.py:494-514`) and in K4.
- The command's tests and practice.
- The one-time step on row B129's activation checklist.
- K4's three stubs `_closing_line_state`, `_first_seal_state`, `_floor_log_mark` (`scripts/outcome_known_backfill.py:86-103`).
- The set-up module and its test file, built by cx-lf19, waiting for the command.

## Landing order and what to check first

Landings named to come first: B209, the documents set, item 49, item 25, round A, U4. Before this one lands, on the main of that moment (`M`):

1. **Code lines.** `git diff --stat 36c0a3b M -- scripts/outcome_known_backfill.py tests/test_b183_reader_survey.py tests/test_k4_outcome_known_backfill.py pool_contract.py agents/watcher_loop.py` empty means no cited line moved. Then `git apply --check -v package_i19_land.diff` on a fresh `git archive M` tree: no "offset" in the output means nothing moved; after `git apply`, the three files must hash as in the table. **U4 is the one to watch**: it covers intake and floor integration, which may touch K4's stubs at `:86-103`.
2. **The to-do.** `git apply --check todo_edit.diff` will fail once any earlier landing rewrites the "at this commit" line at the top (each landing does). Then redo by hand: the earlier landing's "at this commit" becomes "at `<its sha>`", fill its landing hash, and add this set's top line and B176 change unchanged. `git diff 36c0a3b M -- docs/TODO_CONSOLIDATED.md | grep '^[-+]| B176 '` empty means row B176 itself is untouched.
3. **The Gemini ledger.** If item 25's exchange commit lands first, its X-M1-ITEM25 line goes at the end of `docs/exchange/GEMINI_LEDGER.md` and both ledger diffs here fail on context. Then add the X-M1-ITEM7 and X-M1-ITEM19 lines at the end, in that order, byte for byte from `exchange/gemini_ledger_i07.diff` and `exchange/gemini_ledger_i19.diff`.

## READY

Package A is ready to land on `36c0a3b` under the condition above, after the targeted proof in `PROOF_LIST_i19.md` (not run here). The exchange commit (item 7 and item 19 Gemini threads and item 19's records) goes first, documents only; then the landing commit. Paths and order: `landing_paths.txt`. Base: `36c0a3b2cd6ee8789cc7208d7c1de34379e16c2d`. Proof and scratch folders: none.

Nothing here measures hit rate.
