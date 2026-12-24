## Prior record

**Searches run** (s784a, 2026-12-24, worktree HEAD `4128f4f`; full list and the table of documents in `READY_i41_land.md`, "Prior record"):

- `git rev-parse --short=7 HEAD`: `4128f4f`, as the brief requires.
- `sha256sum -c --quiet SHA256SUMS_lead` in `~/s784a_inputs`: exit 0, no output (all 13 files match).
- The request's S1 over the record set (`docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`) was not run again: `git diff --name-only d563a51 HEAD` on the record set and the code the test reads lists only `docs/TODO_CONSOLIDATED.md`. Row B203 found again with `/bin/grep -n '^| B203 ' docs/TODO_CONSOLIDATED.md` (`:506`).
- `ls docs/exchange/to_gemini docs/exchange/from_gemini docs/drafts | grep -iE 'item41|ITEM41'`: nothing on main.
- Each document of Gemini's finding 1, opened at its line (READY, second table).
- Proof-list searches (`PROOF_LIST_i41.md`, "How the list was made"), and `scripts/owner_land.py` / `scripts/gate12_parity_gate.py` at the lines in `landing_paths.txt`.

**Labels**

| Item | Label |
|---|---|
| Item 41 as the one missing assertion of row B203 | ALREADY RECORDED (row B203 `:506`; strategy v1.4a row 41, `:100`) |
| The limits GAP-1, GAP-2, past the command line, NIT-1 to NIT-3 | ALREADY RECORDED (`ATTACK_l076a.md`; request "Stated limits") |
| Gemini's findings 2 to 5 as limits | NEW (to the repository) |
| Gemini's finding 1 documents | ALREADY RECORDED in their own files; NEW to this item's prior record |
| No owner yes naming item 41 | ALREADY RECORDED (request "Request" (b)) |
| The records folder path in the row (`docs/drafts/item41_gemini_r1_20261224/` in place of s778a's `docs/drafts/gemini_requests_s778a/item41/`) | NEW, records only (see "Changes to the given text") |
| Anything that changes a ruling | none |

**Not searched:** the host beyond this worktree, the Kamrui, SER8, the rigs, the private repository, `logs/`, project files outside the repository, l052a and the ll41 package, the builder's `/tmp/lm41-proof`, l076a's probes, the relay's own test file (refused, below).

## What was done

- A `git archive HEAD` tree was made in `/var/tmp/s784a_t/tree`, `git init` run in it, and `package_lm41.diff`, the ledger line and `todo_edit.diff` checked and applied there. **The package applies on `4128f4f`**: one hunk, a new file; the file hashes `3822ec89de72109f69e9e0f0df5d5faa43dad08b69a9964f4e22ccd9b9e727c3`, 225 lines, 9,236 bytes. The ledger line applies (ledger after: `477e31ed…94c1674e`). The to-do edit applies (to-do after: `3ba32b5d…0f55fdd3`).
- Gemini's findings 2 to 5 were read at their lines in that tree, and the WATCHER, loop, manifest and Step 3 shell lines they rest on. **4 of 4 are true at their lines**; findings 2 and 3 sit one and two lines below Gemini's numbers. None is wrong on today's code (READY, "Gemini's findings 2 to 5").
- The documents of Gemini's finding 1 were opened one by one. Three of Gemini's cites hold other text: the item 7 U3 READY (`:54-60`, `:157-164`; the points it means are at `:52` and `:147-148`), strategy `:87` (row 26; row 29 is `:88`), and `CLAUDE.md:455-464` (the Gemini section is `:471`).
- No test, no repository Python file and no repository program was run. The only Python run was my own small text scripts (`python3 -I`): to compare the B203 cells, build the to-do edit, fix three cites in the READY, and read the two manifests' keys as JSON.

## Deliverables (`docs/drafts/m1_item41_landing_set_s784a/`)

| File | What it is |
|---|---|
| `package_i41_land.diff` | lm41's package byte for byte (`7d6b8df8…b658757`); file after: `3822ec89…b9e727c3` |
| `READY_i41_land.md` | Who built, attacked and read; 12 limits, one sentence each; Gemini 2 to 5 at their lines; finding 1's documents; Q5 not taken; landing order |
| `exchange/to_gemini/…REQUEST_watcher_argv.md`, `exchange/from_gemini/…GEMINI_REVIEW.md`, `exchange/gemini_ledger_i41.diff` | Commit E's sources, byte for byte the inputs (`39c7fd79…`, `e49a9d95…`, `4cdb1391…`) |
| `records/item41_gemini_r1_20261224/` | `package_lm41.diff`, `READY_lm41.md`, `ATTACK_l076a.md`, the folder the request names as its records folder |
| `todo_edit.diff` | On `4128f4f`: the new top line, U4's line made "at `4128f4f`", B230's "DONE this commit" filled as `4128f4f`, row B203's status and sources cells. B203 stays OPEN; the landing hash is left as "this commit", as item 19's set does. No new row: every limit has its home in B203 |
| `PROOF_LIST_i41.md` | 24 lines, plus one the lead decides |
| `landing_paths.txt` | 15 paths in two commits; all allowed by `scripts/owner_land.py` (manifest mode), 0 by hand |
| `SHA256SUMS` | every file of the folder but itself |

## Changes to the given text

- `TODO_ROW.md`'s bracket: `<date>` → `2026-12-24`; `` `<hash>` `` → "this commit" (the model's form); `<result>` → Gemini's positions and this reading; Gemini's four limits added after "are stubbed"; "Records:" points at `docs/drafts/item41_gemini_r1_20261224/` (where the request says its records are, and where commit E puts them) and this set's READY, in place of s778a's draft folder, which does not land. Its first, second and fourth cells are as given; the first two equal main's row byte for byte.
- `todo_edit.diff` carries one context line from main that names the withdrawn test (the `cb4346f` top line, row B215 WITHDRAWN). It is not changed and no line of this set adds such wording.

## Blocked

- A command that opened the relay's own test file (to see whether it reads the real Gemini ledger) was **refused by the session's permission check**; its text named the relay. Per the brief it was not tried another way. That file is line 25 of the proof list, for the lead to decide.

## Landings before this one

Item 49, item 25, item 7, round A, item 24, item 19 and item 45 come first. To see whether one moved a line: `git diff --stat 4128f4f <main then> -- <the ten paths in READY "Landing order" step 1>`, then `git apply --check` of each diff on a fresh `git archive` tree after `git init`. The to-do edit will need redoing by hand after any of them (each rewrites the top line; item 19 also changes B176); the ledger line needs redoing only if item 7's (or any other) Gemini line lands first: then the X-M1-ITEM41 line goes last, after it.

## Clean-up

`/var/tmp/s784a_t` (the archive tree, the to-do copies and my two scripts) removed at the end of the job. Nothing else was written outside this folder.

Nothing here measures hit rate.
