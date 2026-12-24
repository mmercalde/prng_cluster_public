# REPORT s804a: item 17, the landing set renewed (documents only)

## Prior record

**Searches run**, in this worktree at `ebb6f68`, with Q = `X-M1-ITEM17|M1-ITEM17|ITEM17|item 17\b|B232|release_status|test_b140_loop_staged_name|m1_item17`:
- `/bin/grep -rlE Q docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`: Beta's X-M1-ITEM17 R1 round (request, review, `LEDGER.md:193`, `DEFERRED.md:77-79`), on main since `e221909`; and `X-6P2-SCRAPER_R2_ALPHA_REVIEW_REQUEST_rev7.md:65`, another list. Nothing else.
- `/bin/grep -rlE Q docs/drafts`: `docs/drafts/selfplay_u34_20261210/ATTACK_s408a.md:321`, read: not this item.
- `/bin/grep -nE '^\| (B140|B201|B204|B222|B226|B230|C25) ' docs/TODO_CONSOLIDATED.md`: `:445`, `:506`, `:509`, `:521`, `:529`, `:530`, `:562`. B140, B201, B222 are byte for byte as on `4128f4f`. The table's last row is B230.
- `/bin/grep -nE 'items? 16 and 17|16/17|item 17|item 45|item 25'` in the v1.4a handoff: `:49`, `:65`, `:109`.
- `scripts/owner_land.py:1-56`, `:80-92`, `:240-248`, `:513-600`, `:700-712`; `scripts/gate12_parity_gate.py:170-185`.
- The proof-list greps on the landing tree, written out in `PROOF_LIST_i17.md`.

| Item | Label |
|---|---|
| The package, its rounds, attacks, reads, Beta's review, the 24 limits, E4 | ALREADY RECORDED (`land_elsewhere/READY_i17_s801a.md`, `records/`, Beta's review on main) |
| Row B232 and its notes on B140, B201, B222; B204's landing hash | NEW (to-do text) |
| Item 25's module imports the loop; three files join the proof list | NEW (records only) |
| `owner_land.py` cannot stage the 12 ignored logs | NEW (landing mechanics) |
| The last round on the owner's yes of 2026-12-24 1:36 PM | ALREADY RECORDED, as the brief states it; the ruling text was not read |
| Anything that changes a ruling | none |

**Not searched:** `logs/` (git-ignored, not in this worktree), other machines, archives, the private repository, REV9, the landing sets of items 25, 7 and 45 (only their packages were given).

## Result

- **HEAD** `ebb6f68`: yes. **Inputs:** `sha256sum -c --quiet SHA256SUMS_lead` in `~/s804a_inputs`: exit 0, no output.
- **1. The package** (`package_i17_land.diff`, `cmp` equal to `new/package_i17_s801a.diff`): on a `git archive ebb6f68` tree after `git init`, with `base/` applied in the order 25, 7, 45, lw45 (all four applied; lw45 warns of one trailing blank at its line 21), `git apply --check -v` passes with no offset, and so does `--whitespace=error-all`. After `git apply` the five sums equal the READY's: `247a886c…`, `cf8c536b…`, `9e5bea50…`, `30d79176…`, `c9f439d2…`. Before it, the loop on that tree is `fe94eff4…`, as the READY says. The reverse check passes. **On bare `ebb6f68` the package also applies**, with offset -7 in hunks 6 to 10 of the loop; that is not the tested tree, so the landing check is by the sums.
- **2. The builder's READY** lands byte for byte at `docs/drafts/m1_item17_behind_s801a/READY_i17_s801a.md` (source `land_elsewhere/READY_i17_s801a.md`), because the test file's comment names that path (package line 1002). Its lead mark for E4 is there once, unchanged. The set's other open mark, s793a's line for the result of the delta attack s791a, is filled in `READY_i17_land.md`, with s796a, s800a and s801a. **Open marks in the set: 1** (E4).
- **3. `records/`**: 27 files (list in `landing_paths.txt`). 12 of them are s801a's logs under `records/s801a/logs/`, which `.gitignore:96` ignores. **They need `git add -f`.**
- **4. The to-do edit** (`todo_edit.diff`) applies to `ebb6f68` (`git apply --check`, also `--whitespace=error-all`, in a scratch tree and in this worktree); the file after it is sha256 `9154c00f45b01474d11859029e5362b43ce024411ec18690500c60be9c370e24`; the reverse check passes. It does five things: adds the B232 top line; changes B204's line from "at this commit" to "at `ebb6f68`"; fills B204's "DONE this commit" with `ebb6f68`; adds the notes on B140 (DONE through B232; limits 1, 2 and 24 left before real mode, on item 16's brief), B201 and B222; adds row B232 after B230. The row holds the last round, the read and what is left: limit 11 with E4 for the owner, and limits 1, 2 and 24 as "must be closed before real mode", on item 16's brief. **Which line moves when 25, 7 and 45 have landed:** B204's top line and B204's cell will already carry `ebb6f68` from item 25's landing, and each of the three adds its own top line. So the B232 top line goes above the newest of those, that line's "at this commit" becomes its landing sha, and the B232 line's "Landing hash `ebb6f68` filled in for B204" names that landing's row instead. `ROW_B232.md` says how.
- **5. The proof list**: 49 lines, s793a's 46 plus three. **6 to run again** on this package: lines 1 (`test_b140_loop_staged_name.py`, its file changed), 14 (`test_loop_entry_replay.py`), 16 (`test_step3_history_guard.py`), 17 (`test_b136_step5_all_families_failed.py`, never run on any form of the package either), 48 and 49. **Other files that load `agents/watcher_loop.py` and were not on s793a's list:** `tests/test_watcher_halt_persistence.py` (item 45; it imports `LoopRunner`; s801a ran it on this tree, 59 pass) and `tests/test_watcher_trigger_approval.py` (item 25; it imports the loop and item 25's module). `tests/test_loop_wiring.py` is now line 49. **New loading path:** item 25's `agents/watcher_trigger_approval.py` imports `agents.watcher_loop` at module level. WATCHER's dispatch `_trigger_approval` loads it on every request scan that is not a dry run. Chapter 13 loads it only when the approver is `watcher`.
- **6. `landing_paths.txt`**: 42 paths in one commit. 12 of them are by hand. `scripts/owner_land.py`'s checks refuse none of the 42: none is governed or hand-landed. But it stages with `git add --` and no `-f` (`:708`). In a scratch tree git refused a named ignored path with exit 1. So with the 12 logs in its manifest, the run fails after `land` and rolls back (exit 5).
- **Words:** none of the set's own text names the withdrawn test, a seed or a hit rate. `todo_edit.diff` is cut to 2 lines of context, so main's row B215 is not among its lines (with 3 it was). The records hold what their authors wrote; I did not search them for this.
- No test, no program of the repository, no network, no ssh, no commit, no memory stop. No command was refused.

## For the lead

1. **E4** waits for the owner (limit 11). The set marks it open in the to-do row, the top line and `READY_i17_land.md`.
2. **The 12 ignored logs.** Either the owner makes the one commit by hand, with `git add -f` for those 12, or you rename `records/s801a/logs/` to a folder `.gitignore` does not match, so that all 42 go through `owner_land.py`. If you rename it, the `logs/...` names in `REPORT_s801a.md` no longer match the path, and `landing_paths.txt` and `SHA256SUMS` need the new paths. I did not rename it.
3. **The owner's yes of 2026-12-24 1:36 PM** for the last round is cited from your brief. I did not read it. Under rule 8, the to-do row names it by its time only. Its ruling-file line is yours to add.
4. **Where s801a's files sit.** The builder's READY lands at `docs/drafts/m1_item17_behind_s801a/`, and its REPORT and logs land in `records/s801a/` here, as the brief orders. The READY's bare "REPORT_s801a.md" and the REPORT's "logs/..." names therefore resolve inside `records/s801a/`, not beside the READY. `READY_i17_land.md` gives the map.
5. **`SHA256SUMS` lists `land_elsewhere/READY_i17_s801a.md`**, which is not landed at that path. In the landed folder, `sha256sum -c` will report that one file missing. Its sum is in `landing_paths.txt` against its real path.
6. **Line 9's H10, H11, H16** (s793a's point 6) are still yours to decide.
7. The R group of the proof list rests on four import sites. A test that loads the loop through a variable path, or that sets the approver to `watcher` in a file it writes while running, would be missed.

## Clean-up

`/var/tmp/s804a_t` (archive trees, the to-do scratch, my three text scripts and two text files) is removed at the end, by its full path, after a listing. Nothing else was written outside `docs/drafts/m1_item17_landing_set_s804a/`.

Nothing here measures hit rate.
