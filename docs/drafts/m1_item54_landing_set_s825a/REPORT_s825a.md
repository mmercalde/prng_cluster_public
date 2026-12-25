# REPORT s825a: M1 item 54, its landing set (documents only)

## Prior record

**Searches run** (worktree HEAD `1b618e0`; "the record set" = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`; the `TB_RULING_*` glob covers `docs/TB_RULING_REQUEST_*`):

1. `/bin/grep -rlE 'ITEM54|item 54|run_practice_loop|B234' <the record set>`: one file, `docs/exchange/to_beta/X-M1-ITEM47_R1_ALPHA_REVIEW_REQUEST_rig_power_on.md`, read at `:113` and `:130` (item 47's notes on the `check_all(step, ...)` line and on `tests/test_why_report_flags.py`).
2. `git ls-tree -r --name-only HEAD -- docs/exchange/to_gemini docs/exchange/from_gemini docs/drafts | grep -ciE 'item54|i54'`: 0.
3. `/bin/grep -nE 'B234' docs/TODO_CONSOLIDATED.md`: none; `grep -n 'LIBRARY LANDED'`: row 8, `:265`; `grep -nE '^\| B2(2[5-9]|3[0-9])'`: last row B232 at `:555`.
4. The test-file greps of `PROOF_LIST_i54.md` ("How the list was made"), on a `git archive 1b618e0` tree with the package applied.
5. The inputs in `~/s825a_inputs` (20 files), read by section; every code place cited in the set, opened on the applied tree.

**Labels**

| Item | Label |
|---|---|
| The package and its limits | ALREADY RECORDED (`READY_lr54.md`) |
| l148a GAP 1, 2, NIT 1 to 4; the earlier rounds' standing points | ALREADY RECORDED (their files); NEW to the master list |
| l135a NIT 3 | ALREADY RECORDED; found closed on the final tree (`tests/test_b140_loop_staged_name.py:756-758` inside `COVERED`) |
| Row B234, the row 8 note, the landing set, `REFIT_BEHIND_59.md` | NEW |
| Anything that changes a ruling | none |

**Not searched:** the host beyond this worktree, the Kamrui, SER8, the rigs, the private repository, `logs/` (the owner ruling file; his words are quoted as the brief gives them), project files outside the repository, item 59's and item 6's packages (only their path lists), Gemini's R2 review (running beside this job), and the relay test files (refused, below).

## What was done

- First command `git rev-parse --short=7 HEAD`: `1b618e0`. `sha256sum -c --quiet SHA256SUMS_lead` in `~/s825a_inputs`: exit 0, no output (all 20 files OK).
- `package_lr54.diff` on a `git archive 1b618e0` tree after `git init`: `git apply --check -v --whitespace=error-all` exit 0, no offset, no fuzz, no warning; `git apply` exit 0; the 16 files hash as READY_lr54 lists them, 16 of 16. `git diff --stat 7fae296 1b618e0` over the 16 paths: nothing.
- On a second fresh tree: `package_i54_land.diff`, `todo_edit.diff` and `ledger_edit.diff` applied one after another with `--check -v --whitespace=error-all`, all exit 0, no offset or fuzz; the tree was removed.
- My own text scripts (outside the repository, `python3 -I`, reading text only): the proof table generator; the to-do edit; a check that `LP54_HUNKS` equals `diff -U2` of WATCHER from `1b618e0` to `1b618e0` + item 54 (it does, except that one hunk carries one more context line at each end).
- No test, no program of the repository, no relay, no pipeline step, no GPU job. No commit, push, branch or stash. No network or ssh. No dataset, pointer, draw, ledger or key file was read (`docs/exchange/GEMINI_LEDGER.md` is the review ledger of the exchange, read as text to write its diff). Memory: no process near the 4 GB cap; no test was run.

## Blocked or refused

- One Bash command was refused by the automated check: a combined grep over the test tree that, among other things, counted changed-path names in `tests/test_ll_feature_settings.py`, `scripts/diagnostics/e2e_walk_forward_selftest.py`, `tests/test_gemini_relay.py` and `tests/test_beta_relay.py`. It was not retried in that form. The parts that do not name a relay file (the `agents`-package import search, and the counts for the first two files) were run as separate commands; the two relay test files were not opened or searched. `PROOF_LIST_i54.md` says so.

## Delivered (`docs/drafts/m1_item54_landing_set_s825a/`)

- `READY_i54_land.md`, `REFIT_BEHIND_59.md`, `HAND_LANDING_i54.md`, `PROOF_LIST_i54.md` (131 lines, 18 needed first), `landing_paths.txt` and `landing_list.txt` (37 paths), `todo_edit.diff` (row B234, row 8 note, top lines; valid on HEAD), `ledger_edit.diff` (R1 line; R2 mark), `package_i54_land.diff` (= `package_lr54.diff`, `c95bbb03…`), `records/item54_gemini_r2_20261224/` (READY_lr54, ATTACK_l115a, READ_l135a, READ_l148a), `exchange/to_gemini/` (both requests), `exchange/from_gemini/` (R1 review), this report and `SHA256SUMS`.
- Marks left for the lead: 5 places, 3 kinds: `<LEAD: Gemini R2>` (READY once, `todo_edit.diff` twice), `<LEAD: limits from R2 or delete>` (READY), `<LEAD: R2 ledger line>` (`ledger_edit.diff`). Plus the R2 review file itself, and its sum in `landing_paths.txt` ("at landing").

## Points for the lead

1. **Item 59 and item 54 meet in WATCHER's `main()`.** Item 59's `--retrain-request` lines (`:5579`, `:5634` on its tree) are above item 54's practice branch (`:5650` on HEAD). Without item 59's package I could not say whether hunk 6 moves; `REFIT_BEHIND_59.md` step 1 settles it with one `git apply --check`. `tests/test_why_report_flags.py`'s registered hunks are remade in any case when item 54 lands behind item 59.
2. **Item 6 changes `scripts/stage_release.py`,** whose private helpers the practice coordinator calls (`scripts/practice/run_practice_loop.py:22` and on). If item 6 lands first, the practice tests run on the tree with both (in "Needed first").
3. **Records the requests cite but that were not given** (`package_lh54.diff`, `READY_lh54.md`, `ATTACK_l080a.md`, the R2 deltas, `READY_lo54.md`): not landed; add them or leave the cites unresolved (READY, "Records not on main"). `ATTACK_l102a.md` was given but is not on the brief's records list and does not land.
4. **The R1 ledger line** was written from the review's header, not from a relay `gemini_ledger.diff` (none given).
5. **The first practice run's commands** are READY_lr54's with two corrections from l148a (do not type `set -euo pipefail`; wait for the port with `until`; `$B` under `/home/michael` and the venv line first). The waiting-for-approval line comes after the 7th release.

## Folders

- Scratch: `/var/tmp/s825a_scr`, the test tree `/var/tmp/s825a_t.dWtW` and the list files `/var/tmp/s825a_*.txt`, `/var/tmp/s825a_*.log`: removed at the end of this job.

Nothing here measures hit rate.
