## Prior record

**Searches run** (s820a, 2026-12-24, worktree HEAD `7569cf9`; first command `git rev-parse --short=7 HEAD` printed `7569cf9`):

- `sha256sum -c --quiet SHA256SUMS_lead` in `~/s820a_inputs`: exit 0, no output (21 files good).
- S1 `/bin/grep -rlE 'ITEM59|item 59|retrain_histories|run_pending|la59|lo59|l123a|l114a'` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (also the ruling requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`: no file.
- S2 `/bin/grep -rlE 'B233|i59|item59'` over the same and `docs/drafts` (this folder left out): no file.
- S3 `git ls-tree -r --name-only HEAD` over the paths this set lands: none taken.
- S4 `/bin/grep -n 'item 26' docs/TODO_CONSOLIDATED.md`: row B225 only.
- S5 the landing records of part b (`i59/model/`), round A (`docs/drafts/b129_round_a_refit_s798a/`: `HAND_LANDING.md`, `PROOF_LIST_round_a.md`, `PROOF_RECORD.md`), item 9 (`docs/drafts/m1_item9_landing_set_s803a/PROOF_LIST_i09.md`, `PROOF_RECORD.md`), `docs/drafts/b150_landing_prep_20261222/PROOF_RECORD.md:65`, `docs/drafts/b161_landing_prep_20261223/records/PROOF_NOTE2.md`; `scripts/owner_land.py:20-35`, `:80-92`, `:536-551`; `scripts/gate12_parity_gate.py:174-185`.
- S6 the Beta requests of items 6, 27 and 47 on main, for the package's paths.
- S7 for the proof list: the greps in `PROOF_LIST_i59.md`, "How the list was made", on the final tree.

**Labels:** the package, its stated limits, the 468-case comparison and the configuration order: ALREADY RECORDED (READY_la59, READY_lo59, l114a, l123a). The three refusal defects as item 26's work before the switch goes on: ALREADY RECORDED as the owner's word of 2026-12-24 5:42 PM; NEW to the repository (row B225 points 8 to 10). Row B233, the landing set, the item 47 and item 27 overlaps with this package's files: NEW. CHANGES A RULING: none.

**Not searched:** the host beyond this worktree, the Kamrui, SER8, the rigs, the private repository, `logs/` (the owner ruling file), project files outside the repository, the packages of items 6, 24, 27, 43 and 47 (only the Beta requests of 6, 27 and 47), part b's ledger diff, the R1 round's records, the builders' and attackers' scratch and probes, and the relay test files.

## What was done

1. **The package applies on HEAD plus part b.** On fresh `git archive 7569cf9` trees after `git init`: part b's `package_i25b_land.diff`, then `package_i59_on_25b.diff`, then `delta_since_la59.diff`, each `git apply --check -v` clean (no offset, no fuzz; part b with `--whitespace=error-all`); the result equals HEAD + `package_lo59.diff` (`diff -rq`: none). `package_i59_land.diff` is the two as one diff (`git diff --full-index` in a scratch index; the new test file as `new file mode`); on a third fresh tree with part b, it applies with `--whitespace=error-all`, no offset, no fuzz, and the tree equals HEAD + `package_lo59.diff`. The eleven files hash as READY_lo59 lists them, 11 of 11.
2. **B196 and item 50** touch none of the eleven files (their path lists); both change the to-do and the Gemini ledger. B196 changes two files READY cites (`agent_manifests/reinforcement.json`, `tests/test_b35_step2_pin_default.py`).
3. **`READY_i59_land.md`** opens with `## Prior record`: six sentences; off as shipped and the 468 cases; who built, attacked and reviewed; the three refusal defects in the owner's words, as points (8) to (10) for item 26; every other stated limit in one sentence with its place on the final tree (la59's GAP 1, 2, 3, 5, NIT 1, 2, the overlap, the other routes, recovery; l123a's GAP 5 to 9 and NIT 1); the order of settings for a later switch-on, with `trigger_approver.retrain` = `watcher` named; "Nobody switches anything on with this landing."
4. **`todo_edit.diff`.** Part b's own `todo_edit.diff` **no longer applies on HEAD** (`git apply --check`: "patch does not apply", line 2; item 9 and round A landed since `aaea577`). It was brought to HEAD in a scratch tree the way its READY says ("Landing order", step 2): item 9's "at this commit" became "at `35531b1`", row B181's "DONE this commit" became "DONE `35531b1`", part b's top line went on top with "Landing hash `35531b1` filled in for B181" in place of its "`c72540e` … B203" (B203 was already filled), and row B225 took part b's line unchanged (row B225 is the same on HEAD as part b's `-` line). The `+` and `-` lines differ from the given diff only there. Kept as `ref/todo_edit_25b_on_HEAD.diff` (not landed). On top of it, `todo_edit.diff` (my own text script, `git diff --no-index`): a new top line; part b's top line "at `<LEAD: part b sha>`"; row B225's "part b LANDED this commit" gets the same mark, and a new bracket with points (8) to (10) and the owner's words, its record cell names this READY; new row **B233** after B232 (the text of `i59/texts/TODO_ROW.md` with its brackets filled: "DONE this commit (2026-12-24), by the owner's hand", the record paths of this set, cx-lo59 for the correction, `<LEAD: Gemini R2>` for R2). `git apply --check` on HEAD + part b's rebuilt edit: passes; the result is byte for byte my script's output. B233 is the next free number (S2; B229 to B232 taken).
5. **`ledger_edit.diff`** on HEAD: the X-M1-ITEM59 R1 line after X-M1-ITEM9, byte for byte the `+` line of the relay's `gemini_ledger.diff` (whose context was X-B179 last, so it does not apply on HEAD), then a line `<LEAD: R2 ledger line>`. `git apply --check` on HEAD: passes. Part b's ledger diff was not given, so this diff is valid on HEAD only; after B196, 50 and part b, the two lines go last. The R1 request and review sha256 equal the ledger line's (`25bb0e45…`, `d6a6dea5…`). Landing: both requests to `docs/exchange/to_gemini/`, both reviews to `docs/exchange/from_gemini/` (R2's from the lead).
6. **`HAND_LANDING_i59.md`**: one commit by the owner's hand, in round A's way. `scripts/owner_land.py` would refuse `agents/watcher_agent.py` only (`:86`; by reading `check_governed`, `:536-551`; its other checks were not read through) and therefore the whole plan.
7. **`PROOF_LIST_i59.md`**: 123 lines (107 A, 6 B, 7 C, 3 D), each with form, machine, git calls, fixed paths with lines, last result (marked with or without item 59) and known reds; the brief's five "not run plainly" files with reasons.
8. **`landing_paths.txt`** and `landing_list.txt`: 30 paths in one commit (10 package, the to-do, the ledger and 4 exchange files, 4 records, 10 files of this folder); the landing-order commands; by reading on main, item 47 changes four of this package's files and item 27 one (plus `agents/watcher_loop.py`, which the approval module imports).
9. **`records/`**: READY_la59, ATTACK_l114a, ATTACK_l123a (to `docs/drafts/item59_gemini_r2_20261224/`, the folder the R2 request names; their sums equal the R2 request's table) and READY_lo59 (to `docs/drafts/m1_item59_test_20261224/`, the folder it names for itself). `exchange/`: the two requests and R1's review, byte copies.

## Marks left for the lead

Nine marks to fill: `<LEAD: Gemini R2>` (READY 1, `todo_edit.diff` 2, `landing_paths.txt` 1, the R2 review's sha256), `<LEAD: limits from R2 or delete>` (READY 1), `<LEAD: R2 ledger line>` (`ledger_edit.diff` 1), `<LEAD: part b sha>` (`todo_edit.diff` 3). The other occurrences of these strings (in `HAND_LANDING_i59.md`, this report, READY's "Landing order" and the comments of `landing_paths.txt`) name the marks; they are not marks.

## Blocked or refused

One command was refused by the automated check: a read-only listing (`ls`, `grep -c`, `head`) of helper files that also named the two relay test files. I did not retry it in any form that names them; I ran the helper part alone without those names, and never opened, listed or ran the relay test files. Nothing else was refused.

## Cleanup

The test trees `/var/tmp/s820a_t.*` and the scratch `/var/tmp/s820a_scr` (my text scripts and copies) are removed at the end of the job. Nothing was written outside them and this folder. No test, no program of the repository, no relay, no network.

Nothing here measures hit rate; nothing is judged by whether a seed is found.
