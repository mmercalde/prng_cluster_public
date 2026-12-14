# REATTACK s355a — d1 "never delete others" (round s353a). I wrote none of it.

## Prior record

**Searches run** (worktree on main `7f92422` after the copy-in; scope: the round folder
`docs/drafts/d1_land_defaults_20261213/*.md`, which holds every record of this item, plus `docs/TODO_CONSOLIDATED.md`
item (d), and the owner-ruling listing):

```
/bin/grep -n -iE "symlink.*(swap|between)|swap|TOCTOU|SIGKILL.*(existing|flip)|left flipped|flipped" docs/drafts/d1_land_defaults_20261213/*.md
/bin/grep -n -iE "kill" ATTACK_s339a.md REATTACK_s343a.md REATTACK_s351a.md | /bin/grep -iE "existing|owner file|sibling under"
ls ~/distributed_prng_analysis/logs/e2e_session/ | grep -iE "20261213|negctl|d1_|delete"
```
I relied on READY_s353a's `## Prior record` for the wider scope (`docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`,
`docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/BACKLOG.md`, `docs/LEADS.md`,
`docs/exchange/`), run on the same commit an hour earlier. I did not rerun those searches.

**Documents that record the subject:** `docs/TODO_CONSOLIDATED.md:164` item (d); `READY_s334a.md`, `ATTACK_s339a.md`,
`READY_s340a.md`, `REATTACK_s343a.md`, `READY_s345a.md`, `READY_s347a.md`, `REATTACK_s351a.md` (N2: the
existing-sibling overwrite vs the 18:13 wording, owner's call), `READY_s353a.md` (this round, Limits).
`REATTACK_s343a.md:86` records the swap race where someone re-creates our directory (harmless `rmdir`).
`REATTACK_s351a.md:156` rates "a same-user process that writes into `data/`" as outside the threat model (NIT).
`logs/e2e_session/`: still no ruling file for the owner's 18:13 or ~18:56 answers (only
`OWNER_RULING_item7_v3_d1_pass_closes_slice_20261201.txt` matches, a different d1).

**Items raised here:**

| Item | Label |
|---|---|
| N1 stat→unlink window in `_negctl_remove_own` | NEW (the s343a:86 race was `rmdir` of an empty dir; this one is `unlink` of a file) |
| N2 path-based overwrite of the planted file follows a swapped symlink / bind mount | NEW |
| N3 the same on the existing-sibling path | NEW, pre-existing on main |
| G1 a kill inside the existing-sibling window leaves a real file flipped, size and mtime unchanged | NEW, pre-existing on main (adds to REATTACK_s351a N2) |
| A live run's folder is listed as "left for the owner to delete" | ALREADY RECORDED (READY_s353a Limits) |
| No ruling file for 18:13 / ~18:56 | ALREADY RECORDED (READY_s353a), still open |

Nothing here **CHANGES A RULING**.

**Not searched:** the host, the ser8 archives, the private repository, project files not in the repository, and the
contents of `logs/e2e_session/` (only the listing).

## Copy-in

I copied the three tracked files and `docs/drafts/d1_land_defaults_20261213/` from the s353a worktree into this
worktree (main `7f92422`). All 22 lines of READY's SHA256SUMS match (`sha256sum -c`; the list is in
`logs/ready_s353a_sums_checked_s355a.txt`). `PROOF_s315a.md` matches s353a's copy byte for byte. Its diff against
main is the one s334a correction line, so it is copied as stated.

## 1. Reruns (CPU only, in process plus child processes, scratch `../20261213-191224-s355a.scratch/`; no `--part single`)

| Run | Result | Log |
|---|---|---|
| `probes_s353a.py` | `DONE ALL OK`, rc 0, `BAD: []`. L1-L4, D1, D2, C1, C2, S1, S2, E1a, E1b, M_PRUNE, M_ID all OK | `probes_s353a_rerun_s355a.log` |
| `crash_s340a.py` SIGINT | `VERDICT OK` | `crash_s340a_rerun_s355a_SIGINT.log` |
| `crash_s340a.py` SIGTERM, SIGKILL | `VERDICT BAD`, rc 0. Child 1's folder is kept, and child 2 names it ("left for the owner to delete: [...] (1 in all)"). Child 2 has gates [True, True], removes its own entries, and leaves child 1's in place. **Expected flip only.** | `crash_s340a_rerun_s355a_SIG{TERM,KILL}.log` |
| `probes_s340a_adapted_s353a.py` | `DONE FAILURES`, rc 0. BAD on exactly the four lines READY names: P1, P1b, P7, P7b. P1/P1b: the old-form entry is named, a new token is planted, `gone []`. P7b: dead A's folder is named and kept, `gone []`. P7: B's GREEN is False because A's own finally removed A's entries during B's snapshot; `gone` lists only A's three entries. B has no code that removes another run's entries (X1 below). All four are **expected flips only.** All other arms are OK. | `probes_s340a_adapted_rerun_s355a.log` |
| `probes_s343a_adapted_s353a.py` | rc 0. Every R-line verdict is identical to s353a's log (`diff` empty): R2 ×3, R3, R4, R5, R5r FALSE (the bad event did not happen); R2d, R4b, R6-R9 TRUE | `probes_s343a_adapted_rerun_s355a.log` |

READY's verdicts reproduce. Every BAD line READY calls an expected flip is a case where a leftover is now kept and
named instead of reaped, and nothing else.

## 2. Attack (`logs/probes_s355a.py`; `probes_s355a.log`, X10 inside `unshare -rm` in `probes_s355a_X10.log`)

| Arm | What | Result |
|---|---|---|
| X1 | Static scan of the control region `:234-398` for every remove, rename or write | The only removals are `rmdir`/`unlink` with `dir_fd` at `:299`. There is no `rmtree`, `os.remove` or `rename`. The only writes are `mkdir` `:329,:337`, `open(.., "xb")` `:340`, `open(t, "r+b")` `:368`, and `utime` `:346,:373,:380`. The leftover walk opens nothing. |
| X2 | A foreign file is renamed over our `d/.sibling.bin` between `_negctl_remove_own`'s `stat` (`:297`) and `unlink` (`:299`), using an `os` proxy hook | **The foreign file is removed.** Gates [True, True]. → N1 |
| X3a | New code, planted path: our file is swapped for a symlink to an owner file outside `data/`, after snapshot `a` and before the overwrite | **The owner file's content is replaced by the sentinel text** ("ch14 land_defaults ... sibling"). GREEN FAIL, so the damage is detected but done. Our file is not removed (inode check). → N2 |
| X3b / X3c | The same swap on the existing-sibling path, new code and main | The owner file is overwritten with the sibling's bytes **in both**. GREEN FAIL in both. → N3 (pre-existing) |
| X4 | Leftover walk with: a prefix symlink to a dir, a non-prefix symlink to a dir holding a prefix entry, a symlink loop, a mode-000 dir holding a prefix entry, a non-UTF-8 prefix name, and a prefix entry inside `--out` | No raise, no symlink followed, `--out` pruned. It lists the prefix symlink and the non-UTF-8 name and skips the unreadable dir silently. The control passes. The detail prints (list `repr` escapes surrogates) and `json.dumps` works. |
| X5 | SIGKILL inside the RED snapshot on the existing-sibling path, against an owner file `data/owner_results.csv`, new code and main | **In both, the file is left with its first byte flipped** (`a,b` → `` `,b ``). Size and mtime are unchanged, because mtime is restored before the snapshot. → G1 (pre-existing) |
| X6 | Gate names in the control, new vs main | Identical (three names) |
| X8 | `data/` with 30,000 files | Leftover walk 0.048 s; one `boundary_snapshot` 1.78 s. The control takes three snapshots. |
| X9 | `/proc/self/fd` count across 5 passing runs and one 8-clash FAIL | 4 before, 4 after. No fd leak. The fds are opened, used by number in the same call and closed once, so there is no reuse window. |
| X10 | A foreign dir (holding `.sibling.bin` and `other.txt`) bind-mounted over our `d/` after snapshot `a` (user and mount namespace) | Nothing removed: `open('d', O_NOFOLLOW)` crosses the mount, the inode differs, so no `rmdir`/`unlink` happens. **The foreign `.sibling.bin` is overwritten with the sentinel text** (path-based `r+b`). GREEN FAIL naming the leftovers. → N2 |
| LIVE | Read-only `stat`/listing of `~/distributed_prng_analysis/data` | No reserved-prefix entries. The first qualifying "existing sibling" there is `data/gate12_evidence/parity_00e2ee7_20261122.json`. |

Answers to the brief's questions:

- **Delete something it did not create?** Through any code path that runs alone: no. Deletion happens only in
  `_negctl_remove_own`, only on entries in `made`, only through `O_NOFOLLOW` dir fds, and only while the device and
  inode still match. Symlinks (C1, X4), hard links (a hard link put at our name has another inode and is skipped,
  as S2 shows; a link to our inode elsewhere loses only our name), bind mounts (X10a), dead runs (D1, D2) and live
  runs (L1-L4) all hold. **Only exception:** a process that renames a file into our private folder inside the
  microsecond window between `stat` and `unlink` (X2, N1).
- **Is `_negctl_remove_own` free of TOCTOU?** Not strictly (X2). The window cannot be closed on Linux, which has no
  unlink-by-inode. It is reachable only by a process that writes into `data/.ch14_land_negctl_<pid>_<64-bit token>/d/`,
  a folder made seconds earlier that no TFM code writes into.
- **Modify something it did not create?** Planted path: yes, under the same kind of actor. The overwrite and restore
  open `t` by path (`:362`, `:368`, `:373`, `:380`), so a symlink or mount swapped into our folder redirects the
  writes (X3a, X10b; N2). The window is wider (one snapshot, seconds) and the harm is lasting: the foreign content is
  replaced. Existing path: yes, the same on main (N3). It also changes a real owner file by design (s351a N2), and a
  kill inside the window leaves that file changed (G1).
- **Leftover walk:** no symlink following, no raise, and cheap (X4, X8). A reserved entry inside an unreadable dir is
  not listed. That is harmless, because nothing reads the list.
- **Existing-sibling path:** it still flips and restores a real file of the owner's. That is pre-existing on main and
  unchanged here: s353a's E1b shows 0 of 60 differ, and X3b/X3c and X5 behave the same in both.

## 3. Do the three gates mean what they meant on main?

The gate names are identical (X6). Conditions:
- `BOUNDARY.negative_control_has_a_sibling_file`: on main, FAIL whenever no existing sibling. Now FAIL only when no
  sibling **and** planting fails (8 clashes, OSError, or the re-search returns something other than our file). This is
  the deliberate change of the owner ruling of 2026-12-12 20:04 (ALREADY RECORDED, item (d)). It is not weaker than
  that ruling. The planted file sits two levels deep and dot-named, so a snapshot that skips depth or dot-files reds
  the RED gate.
- RED: main `bool(red)`; new `bool(red) and not err`. **Stricter.** On main an OSError escaped the control and the
  rest of `finish()`; it is now a FAIL, and `finish()` continues (s345a).
- GREEN: main `not green and t.read_bytes() == orig`; new adds `restored` (the same comparison) `and not left and
  not err`. **Stricter.**
- The leftover `note` is only appended to details; no condition reads it (diff checked).

Nothing is weaker.

## 4. TODO

`diff merged.md docs/TODO_CONSOLIDATED.md` (`merged.md` sha256 `4d956fa8...45cc2`) gives one changed line, `164c164`.
A word diff shows the only change: `READY_s340a.md`)` is extended with s343a, s345a, s347a, s351a, the owner's
~18:56 choice and s353a (`logs/todo_diff_s355a.txt`). Row B147 and every other row are untouched.
`python3 scripts/todo_landing_check.py` → `todo landing check: pass against base HEAD`, rc 0
(`logs/todo_landing_check_s355a.log`).

## Ratings

| # | Rating | Finding |
|---|---|---|
| — | **BREAK** | None. No code path of the test, run alone or alongside other runs (live, dead, same pid, other namespace), deletes or changes an entry of another run or of the owner beyond what main already does on the existing-sibling path. |
| G1 | **GAP (pre-existing on main; owner's call, with s351a N2)** | Existing-sibling path: SIGKILL (and SIGTERM, which has no handler and skips the `finally`, as crash_s340a shows) inside the overwrite-to-restore window leaves a real file under `data/` with byte 0 flipped, **same size, same mtime**. Only a hash check would see it (X5, main and new identical). In the live tree the file chosen would be `data/gate12_evidence/parity_00e2ee7_20261122.json`, a cited evidence file. Lane clones normally have no such file (that is why item (d) existed), so the exposure is a run in the main tree or in a copy that carries `data/`. Possible flag-selectable options for the owner: plant-always (never touch an existing file), or limit the existing path to files under `--out`'s parent lane. Not changed here. |
| N1 | NIT | `_negctl_remove_own` `:297-299`: `stat` then `unlink` by name. A file renamed into our folder inside that window is removed (X2). This is inherent (no unlink-by-inode) and needs a same-uid process writing into a 64-bit-token folder made seconds earlier. Such a process could delete the file itself, which is the threat-model line s351a:156 draws. |
| N2 | NIT (cheap fix available) | Planted path, new code: `:362` read, `:368` `open(t, "r+b")` and `:373`/`:380` `utime` go by path, so a symlink or bind mount swapped into our folder after the plant redirects the overwrite and restore onto a foreign file and replaces its content (X3a, X10b). GREEN reds, but the content is lost. Same actor as N1, with a wider window (one snapshot). Fix if wanted: for the planted file, open with `os.open(".sibling.bin", O_RDWR \| O_NOFOLLOW, dir_fd=<d fd>)`, require the `fstat` to match the identity recorded in `made`, and use `os.utime(fd, ...)`. |
| N3 | NIT (pre-existing on main) | The same symlink swap on the existing-sibling path, between `_negctl_ok`'s `is_symlink()` and the write (X3b = X3c). |
| N4 | NIT (ALREADY RECORDED, READY Limits) | The "left for the owner to delete" list includes a live run's folder. The pid is in the name, so the owner can check `ps -p <pid>` before deleting; the detail could say so. |
| N5 | NIT (ALREADY RECORDED) | No `OWNER_RULING_*` file yet for 18:13 or ~18:56 (CLAUDE.md §1 rule 8); the lead should write it before landing. |

Hit rate: these are plumbing gates for a test harness, and nothing here measures pools against k/1000.

## Files (`logs/` is git-ignored)

```
dccfd10f2f6a82e0e54d484cd58e716be1d770be4a175eab995887c60c372198  logs/probes_s355a.py
3fab9f3dde75045935fbb4d9c447f845fdbb25d9c76a1b86103483c52a9b1d71  logs/probes_s355a.log
d45f8e00d1900bfb734af3901673d5c15cb469b563dc3468f4fc2dc45f8bfb39  logs/probes_s355a_X10.log
10c6d1338a931e6bf43d094ba59ec4e266c84e12894da314da1d53305f8178dd  logs/probes_s353a_rerun_s355a.log
d88d0979a947d392dd9bb18b798c79763d291411e6497eb88d4f0f13393c96b2  logs/crash_s340a_rerun_s355a_SIGINT.log
9144d638a07452251df08fc018a9bf0cde1704d291a935e7ba5a0ff020f71bd5  logs/crash_s340a_rerun_s355a_SIGKILL.log
d4d925cd6d6a6ce34886010f67a2e4bf3006797d5983b872a0f43768dfd122f9  logs/crash_s340a_rerun_s355a_SIGTERM.log
99b7eb0dea77307023bdaad1303ab28988b34d1b1bf835db04215372d1d5e452  logs/probes_s340a_adapted_rerun_s355a.log
706e67cbcdc8a0c017055ae147fd496cc7f31e5d76d43d687b6fb7cbc71b21c0  logs/probes_s343a_adapted_rerun_s355a.log
6876befae0c3af076d16a4312bb42ff8715378591601f69657e2eddfcaf91d9f  logs/todo_diff_s355a.txt
980a6dd6e5065374dc0b97cf48da4f762f40e21759e0a7b23419ff6709f635b2  logs/todo_landing_check_s355a.log
650800622aaa7d3900770141176d31d6e7072889386750c72284256c5d603c95  logs/ready_s353a_sums_checked_s355a.txt
```
Commands (from the worktree root, `T=tests/test_ch14_diag_land_defaults.py`, `L=docs/drafts/d1_land_defaults_20261213/logs`,
`S=../20261213-191224-s355a.scratch`, `M=$S/main_test.py` = `git show HEAD:$T`):
`python3 -B $L/probes_s355a.py $T $M $S/x`; `unshare -rm python3 -B $L/probes_s355a.py $T $M $S/x10 X10`; the
reruns exactly as READY_s353a lists them. No commit. The tracked files are unchanged from s353a.
