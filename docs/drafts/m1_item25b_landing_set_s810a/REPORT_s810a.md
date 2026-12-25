## Prior record

**Searches run** (s810a, 2026-12-24, worktree HEAD `aaea577`; first command `git rev-parse --short=7 HEAD` printed `aaea577`):

- `sha256sum -c --quiet SHA256SUMS_lead` in `~/s810a_inputs`: exit 0, no output (36 files good).
- S1 `/bin/grep -rlE --exclude=LEDGER.md 'ITEM25B|item 25 part b|part b of item 25|B225|trigger_approver'` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (also the ruling requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`: 5 files, each read at its line (`READY_i25b_land.md`, "Prior record").
- S2 `ls docs/exchange/to_gemini docs/exchange/from_gemini docs/drafts | grep -iE '25b|ITEM25B'`: nothing on main but this set's folder.
- S3 the documents Gemini R2's finding 1 names, opened at their lines.
- S4 `scripts/owner_land.py` (`:20-35`, `:84-92`, `:536-551`) and `scripts/gate12_parity_gate.py:174-185`.
- S5 the code lines of the seven points, on a `git archive aaea577` tree with the package applied.
- S6 for the proof list: `/bin/grep -rlE 'watcher_dispatch|watcher_trigger_approval|chapter_13_orchestrator|chapter_13_triggers'` over `tests/` and every `*.py`/`*.sh`; `TODO_CONSOLIDATED|todo_landing_check` and `GEMINI_LEDGER|from_gemini|to_gemini` over `tests/`; the proof records of part a, items 7, 17, 19, 20, 41 and 45 under `docs/drafts/`, for last results.

**Labels:** the switch at `person` and WATCHER's approval within its switch: ALREADY RECORDED (rows B225, B129). The seven points: ALREADY RECORDED in l109a and Gemini R2; NEW to the master list. BREAK 1 closed in item 26's build: ALREADY RECORDED (advisor's ruling of 3:48 PM, quoted in the R2 request and the brief). Every other limit: ALREADY RECORDED in READY_lm25, the attacks or the reviews, except Gemini R2 finding 5 and Q4: NEW to the repository. Gemini R2 finding 1 documents: ALREADY RECORDED, NEW to this item's prior record. CHANGES A RULING: none.

**Not searched:** the host beyond this worktree, the Kamrui, SER8, the rigs, the private repository, `logs/`, project files outside the repository, the packages of the landings named to come first (except item 27's Beta request on main, for its file table), the builders' and attackers' scratch and probes, the inputs not given (`delta_since_r1.diff`, `READY_lp25.md`, `ATTACK_l065a.md`), and the relay's own test file.

## What was done

1. **The package applies on HEAD.** `git apply --check -v --whitespace=error-all package_lm25.diff` on a `git archive aaea577` tree after `git init`: passes, 66 hunks, no offset, no fuzz. The five files then hash as READY_lm25 lists them, 5 of 5 (`READY_i25b_land.md`, "What lands"). `package_i25b_land.diff` is that file byte for byte.
2. **`READY_i25b_land.md`** opens with `## Prior record` and holds: who built, attacked and reviewed, all rounds; six sentences; the seven points with their code places, each "with a test", and which files item 26's brief must allow; every other limit in one sentence each; the R1 and R2 findings table; the landing-order checks.
3. **`exchange/`**: both requests, both reviews (byte copies; their sha256 equal the ledger lines'). **The two ledger diffs as given do not apply on HEAD** (R1's needs the X-M1-ITEM19 line last, R2's the X-M1-ITEM45 line last; the ledger now ends with X-M1-ITEM41). `exchange/gemini_ledger_i25b.diff` is built again on HEAD: one hunk adding the R1 then the R2 line after X-M1-ITEM41; `diff` of its `+` lines against the two given `+` lines: no difference. `git apply --check` on HEAD: passes. The given diffs are kept in `exchange/as_given/` (not landed).
4. **`todo_edit.diff`** on HEAD (applies with `git apply --check`): a new top line; item 41's "at this commit" becomes "at `c72540e`" and its row B203 "LANDED this commit" becomes "LANDED `c72540e`"; row B225's status cell gets the part b note with "this commit" left open and the seven points; its record cell names this READY and both reviews. No new row. Made by my own text script on a scratch copy; `git diff --no-index`.
5. **`PROOF_LIST_i25b.md`**: 57 lines (31 A, 13 B, 8 C, 4 D, 1 L that the lead decides), each with form, machine, git calls, fixed paths with lines, last result and known red.
6. **`landing_paths.txt`**: 21 paths in one commit with the exchange inside it; `scripts/owner_land.py` refuses none; by hand 0; so no `HAND_LANDING_i25b.md`.
7. **Landing order**: `READY_i25b_land.md`, "Landing order and what to check first": the `git diff --stat aaea577 M` commands over the five files and over the code they import or the points cite. Found on main: item 27's Beta request lists `agents/watcher_loop.py`, which the approval module imports; if item 27 lands first, the package's own test must be run again before its 232 can be trusted.

## The seven points, read again

All seven read so at their places on the tree with the package (READY table). Two notes:

- Point 2: Gemini R2 is right that `grade_key` holds `grading_dataset_sha256` (`pool_contract.py:1570-1577`), so a new dataset version gives the same draw a new line and a new `graded_at_utc` (`:2015-2026`). l109a's sentence that the grader "keeps the first final time, also under another dataset version" (`ATTACK_l109a.md:41`) does not hold at these lines.
- Point 3: the damaged slot raises in `_person_record` (`agents/watcher_trigger_approval.py:141-147`) from `_legacy_pending` at `:608` and `:927`, and ends at `:948-949` with one error line and no notice; the to-do note names all four places.

Off cites in Gemini R2's finding 1: `AGENTS.md:83` (the section is at `:87-89`) and `docs/CHAPTER_13_AUDIT.md:124-135` (B5 and B7 are at `:98` and `:108`). Records only.

## Blocked or refused

Nothing was refused. The relay's test file was not opened at all, by choice: any command naming it names the relay, and item 41's job had such a command refused.

## Cleanup

The test tree `/var/tmp/s810a_t.*` and scratch `/var/tmp/s810a_scr` (my text scripts and copies) are removed at the end of the job. Nothing was written outside them and this folder. No test, no program of the repository, no relay, no network.

Nothing here measures hit rate; nothing is judged by whether a seed is found.
