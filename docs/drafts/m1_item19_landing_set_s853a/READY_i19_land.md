# M1 item 19: landing set of the set-up command (s853a, 2026-12-25)

**What TFM can do now.** The first lines of a real stream's seal files are written once, by one command, with a record of who and when. The command refuses, and names the file, when the stream was ever sealed, as long as one of the traces it knows is left.

## Prior record

Searches (worktree `534cc49`; "the record set" = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`): `/bin/grep -rl -i -F` for `item 19`, `ITEM19`, `outcome_known_setup`, `m1_item19`; `git ls-tree` over `docs/drafts` for `item19`; `scripts/owner_land.py:60-110`; `scripts/gate12_parity_gate.py:165-190`. Found: row B176 (the owner's words of 2026-12-19 4:25 PM and 4:59 PM), Package A's set `docs/drafts/m1_item19_landing_set_s772a/`, Gemini's round X-M1-ITEM19 R1 (Package A only).

| Item | Label |
|---|---|
| The command, its refusals, record and header line | ALREADY RECORDED (B176) |
| Attack l132a, Gemini X-M1-ITEM19B R1, the fix s849a | ALREADY RECORDED (`records/`, `exchange/`); NEW to the master list |
| This set | NEW |

CHANGES A RULING: nothing. Not searched: hosts, SER8, the private repository, `logs/`, any real stream file.

## Gemini's answers (X-M1-ITEM19B R1, on the package before s849a; not binding)

- **Q1, is every stream that ever had a seal refused:** OBJECTION, LIVE, and true: some owner notices, stopped loop cycles and scraper run reports were not looked at; closed by s849a, with 20 test cases that say so (`tests/test_outcome_known_setup_command.py:452`, `:491`, `:515`; 12 of them red on the old command).
- **Q2, old Step 6 output is accepted and not changed:** NO OBJECTION.
- **Q3, a stop at any moment leaves nothing that passes for an empty stream, and the next set-up finishes it:** NO OBJECTION (beyond GAP 1 below).
- **Q4, K4 works with plain `python3` without numpy:** NO OBJECTION.
- **Q5, the old outputs are printed but not in the completion record:** NO OBJECTION; it is a limit.

## Limits

1. Plain Step 6 output names no pool; if it is all that is left of a sealed stream, the stream is accepted.
2. Of a scraper mark only its form and length are judged, not its line count, an empty file's hash, `not_open` or the outbox; an unfinished last line is not in the mark; `data/dataset_staging/dry_runs/` is not looked at.
3. The loop's binding, the sealer and the stage do not ask whether the set-up is whole (GAP 1); nothing writes the binding before the first grade (GAP 6).
4. After the set-up the scraper takes its backlog for closed: the fault is in `utils/scraper_guards.py` on main, the command brings it out (GAP 2).
5. Few readers notice damage after the set-up (GAP 3); the attack's wider list of planted faults is not all caught (GAP 5).
6. After the set-up, a scraper mark or report of the header-only receipts file makes a repeated look refuse instead of saying "already done"; a resume needs a working git checkout.
7. No independent attack has read s849a's fix (about 24 lines); the lead has read it. The remaining test limits: `records/READY_s849a.md`.

## What turns it on

There is no switch. **The owner runs the look, then `--write`, once, on VM101, before the first real stage** (`docs/drafts/m1_item19_setup_20261224/ACTIVATION.md`). It is a condition of item 16. Until then the only thing that acts is K4's check of a set-up record, and without a record K4 goes on as before.

## The landing

**The ordinary way, no path by hand:** none of the paths is named by `scripts/owner_land.py:86-87` or `scripts/gate12_parity_gate.py:174-185`. One commit, the Gemini round inside it (its `--exchange` mode is for Beta's files only).

1. `package_i19_land.diff` is s849a's package byte for byte (sha256 `43f14601…`), 7 paths. On a fresh tree of `56a15b1`: `git apply --check -v --whitespace=error-all` passes, no offset, no fuzz; the sums after it are s849a's, 7 of 7. It shares no path with item 27.
2. To-do: `python3 todo_edit_i19.py docs/TODO_CONSOLIDATED.md <new file> --date <day> --prev <hash of the landing before> --final`; rows B176 and B129 and the top line. Tried behind item 26's edit, before and after item 27's.
3. `exchange/` and `records/item19_setup_gemini_r1_20261225/` go to the places in `landing_paths.txt`; the line of `ledger_line_i19.txt` goes last in `docs/exchange/GEMINI_LEDGER.md`, once (not there on `56a15b1`).
4. The proof (`PROOF_LIST_i19.md`), then `PROOF_RECORD.md` here, one path more in both path files.

**Commit message (proposal):** `M1 item 19: the set-up command scripts/outcome_known_setup.py writes the first lines of a real stream's seal files once and refuses a stream that shows a trace of an old seal; K4 refuses a half or damaged set-up; no switch, the owner runs it once on VM101 before the first real stage (Codex cx-la19, cx-lc19, cx-ma19, Claude s849a; attack l132a, its four breaks fixed; Gemini X-M1-ITEM19B R1 in the place of Beta, its live point closed; rows B176 and B129 noted; record docs/drafts/m1_item19_landing_set_s853a)`

Base: `56a15b1` (full sha not given to s853a; the finisher writes it), = `534cc49830e7b9c5d0c2c2f75f3557e34f4b3d46` plus the given diff.
Proof and scratch folders: none (`/var/tmp/s853a.*` removed). Nothing here measures hit rate.
