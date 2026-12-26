# s830a: item 8 part A, read of the closing of Gemini's two findings

## Prior record

**Searches run** (tree at `e08f9ba`): `grep -rniE "state.?backup|B139"` over `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/PROJECT_FILE_CATALOG.md`; `grep -rliE "state.?backup" docs` (all of it, so also rulings, proposals, chapters, audits and exchange; file names only, first 40); `grep -rln "item8a|X-M1-ITEM8A" docs`; `grep -rnE "withdrawn|pending_root"` over all `*.py`. Read: row B139 (`docs/TODO_CONSOLIDATED.md:472`), the four papers in the inputs.

| Item | Label |
|---|---|
| The backup waits while a draw is unreleased or its status cannot be told | ALREADY RECORDED, row B139, owner 2026-12-24 6:51 PM |
| Torn lines, `kind` lines, wait history, hours in the notice, odd bytes | ALREADY RECORDED, Gemini review Q2 and Q4; this reads their closing |
| No program writes `withdrawn` or `pending_root` lines yet | ALREADY RECORDED, `utils/dataset_release.py:21-23` |
| G1 below (a refused version with an older name is copied) | NEW |
| N1 to N4 below | NEW |

**Not searched:** VM101 and its real script, settings, units and status file; the ruling files in `logs/`; SER8; the private repository; the full text of every document hit.

**Base:** `e08f9ba` (first command, as asked). `sha256sum -c --quiet SHA256SUMS_lead`: rc 0. Proof and scratch folders: `/tmp/s830a.*`, removed. No command was refused.

## Result: BREAK 0, GAP 1, NIT 4. Install it: yes.

Line numbers are those of `new_masked.sh`. Runs: `probe_stream.txt` (parts A to G), `probe_install.txt`, `suite_*.txt`.

### 1. Can an unreleased draw get into a copy through the closing?

**Not with anything a program on main writes today.** One made-up case does it (G1).
- With a candidate waiting, the answer is `draw-pending` before the release record is read (`:292-296`), whatever that record holds: 7 kinds of record tried. With the candidate pointer missing, the newer version file still gives `stage-incomplete` (`:329`), 7 of 7 (part B).
- Damaged in another way is still "cannot tell, so wait" in both files: torn but not closed, the torn mark in the middle or followed by a space or CR, blank line, NUL bytes, list, number, bytes not UTF-8, no schema (part A).
- Three things are looser in the release record, by the project reader's own rules: a closed torn line, a line of another schema, and a last line still open are passed over. The open last line does not hide a draw: the pointer has not moved, so the candidate or version file still makes it wait (part B). One thing is stricter: a name given twice now waits.
- The intake log stays strict. Only a closed torn line is skipped (`:304`); an open last line and an unknown schema still wait. All three real kinds of line pass.

**G1 (GAP, not live today).** If the record says a version is `withdrawn` or `pending_root`, that version's file is still in the top folder, and its name is older than the released one, the new script copies the file to both places. The reader's answer is only used for "is there an error" (`:299`); which versions it refuses is thrown away. The earlier script waited there, but only because it could not read such a line at all (part D). No program on main writes these lines, and real stages are switched off (`scripts/stage_release.py:306`). The installed script copies such a file too, so installing makes nothing worse.
**Smallest change:** `smallest_change_G1.diff`, 4 lines at `:299` and `:329`: also wait when a version file is one the record refuses. Tried on a copy: neither case gets into a copy any more, the other probe answers are unchanged, and the test file is 18 of 18. Its price: with a withdrawn version it waits until somebody moves that file away, with the daily notice. So I would not hold the installation for it. It belongs with the program that first writes `withdrawn` or `pending_root` lines, and must be in before that program runs.

### 2. Does it wait without an end, or not at all, on a good machine?

**No.** VM101 as described (no lock file, no candidate): the status check is not run at all (`:400-413`), and the dry run gives the same status line (apart from times) and the same files as the installed script, with nothing there and with only the released pointer (2 tests). Dry-run traces without a lock file do not hold it (1 test).
Released again: with a closed torn line in both files and all three intake kinds, it waited, then after the release both copies were ok (part C). The release was imitated by moving the pointer and adding the line; no real release was run.
Time: 0.15 s for 22,000 made-up draws, against a limit of 5 s (Kamrui, not VM101).

### 3. The notice

- First at six hours, then every 24, with the true hours: 6, 30, 54, 78 (test). With a timer up to 20 s off: 7, 32, 55, 79 (part F).
- **End a wait:** both ok (with or without a remark), one or both copies failed, copy 2 not set up. **Do not end it:** `skipped(locked)`, `fail(script rc=...)`, `deferred`, a line that cannot be read (part E). This is what the text at `:351-352` says.
- Odd bytes (`E9`, `FF`, `85`, NUL) in the status file do no harm.

### 4. `utils` as an empty module

**Nothing needs the real `utils/__init__.py`.** The system Python used here truly has no numpy: the real package file fails on it (`No module named 'numpy'`), and the new check answers `clear`. That run had all the code of main in place, not only the test's nine files. It loads `pool_contract`, `scripts.stage_release`, four `miner` modules, `utils.dataset_release` and `utils.staged_label`; no numpy, and no cache file is written into the tree (part G).

### 5. `item8a_backup.sh`

Run on copies in a temporary home, with stand-ins for `hostname` and `systemctl`, and with three made-up private lines.
- `look` changes nothing. `install` gives `new_masked.sh` byte for byte except the three private lines, keeps them, keeps the old file byte for byte, and keeps the file mode. `undo` gives the old file back byte for byte.
- It stops, with the file untouched, when: another line differs, a line is added, line ends are CR LF, the file is a link, the diff was changed, a second install is tried, there is no old file to undo, the service is active, or no word is given.
- `tfm_state_backup.diff` on `installed_masked.sh` gives exactly `new_masked.sh`; `bash -n` is clean.
- The folder's `SUMS` file was not among my inputs; I made one. That the real one is right was not checked; `look` checks it.

### Nits (nothing needs to be done before installing)

- **N1.** The "a backup runs now" check (`item8a_backup.sh:13`) probably never fires. A `Type=oneshot` service that is running is `activating`, not `active`. I have not seen the real unit. No harm: the file is swapped by a rename, so a running backup keeps the old one.
- **N2.** After `undo`, `install` stops because `.before_item8a` is still there. That is safe; move that file away first.
- **N3.** The ten minutes of play hold only for the repeats (`:382`), not for the first notice (`:383`). If the timer is seconds early at hour six, the first one comes at hour eight.
- **N4.** If a draw is released and every run after that dies before its answer (`fail(script ...)`), a later wait counts its hours from the earlier one. He gets a FAILED notice for each of those runs.

## Tests

`python3 -B tests/test_state_backup_defer.py <script> --baseline installed_masked.sh -v` in a `git archive HEAD` tree. Fixed paths: its only one is `/mnt/scratch/`, which it replaces by a temporary folder, and `daily3_current.json` is made up in a temporary folder; so it was run.

| Script | Result |
|---|---|
| `new_masked.sh` | 18 of 18 pass, 18 s, 43 MB |
| `before_the_fix_masked.sh` | red as it should be: 7 failure entries, all in the 3 tests on the closing |
| `new_masked.sh` with the G1 change | 18 of 18 pass |

My first form of the G1 change failed one test, because it also refused the version the pointer names. The delivered form leaves that one out.

**Limits.** `ssh`, `rsync`, `git` and the notice program are the test's stand-ins. Nothing ran on VM101, and no real backup, status, draw, pointer, ledger or release file was opened. Nothing here measures hit rate.
