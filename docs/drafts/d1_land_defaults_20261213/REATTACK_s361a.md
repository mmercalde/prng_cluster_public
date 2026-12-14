# REATTACK s361a: short re-attack of d1 round s360a (always-plant negative control), change only

Owner 2026-12-13 19:45 (verbatim, `OWNER_RULING_four_track_lanes_20261209.txt:1195`): "G1: fix it now. The negative
control always plants its own backdated file and never opens or changes an existing file under data/ (this changes my
12-12 20:04 "only when none exists" to "always"). Stop the running d1 proof, fix, a short re-attack on the change
only, then rerun the proof." Standing: 18:13 "a file whose run is still alive is never touched" (`:1160`); ~18:56
"Never delete others" (`:1182`). I wrote none of the code under attack.

## Prior record

**Searches run** (worktree on main `7f92422`, with s360a's round copied in):
- `/bin/grep -rln "negative_control\|negctl"` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_*
  docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`:
  `docs/TODO_CONSOLIDATED.md`, `docs/exchange/to_beta/X-CH14-DIAG_R4_ALPHA_CLOSING_NOTE.md`,
  `docs/exchange/to_beta/X-R22-FINALFIT_R2_ALPHA_REPLY.md`. The same three READY_s360a's prior record found; I read
  no further into them than READY_s360a cites.
- `/bin/grep -rln "rename race\|renamed into\|R1n\|inode reuse" docs/drafts/d1_land_defaults_20261213/*.md`: one hit,
  `REATTACK_s355a.md:129` (N1, the stat→unlink window in `_negctl_remove_own`).
- `/bin/grep -n "19:45\|18:56\|18:13"` on the git-ignored ruling file above: `:1160`, `:1182`, `:1194-1196`.

**Documents that decide or record the subject:** `docs/TODO_CONSOLIDATED.md:164` item (d) (the control's red and its
rounds); `READY_s360a.md` (this round; its Residual 1 at `:161` is the mount-over-top window, its Question 1 the
snapshot's read-only opens); `REATTACK_s355a.md:128-131` (G1, N1, N2, N3).

**Items raised here:**

| Item | Label |
|---|---|
| T1: a directory renamed into the reserved name between mkdir and open is adopted and rmdir'd | NEW. Same window as READY_s360a Residual 1 (`:161`, mount variant), but a different outcome: Residual 1 says "the identity check then removes them"; with a rename, the identity is taken after the swap, so the foreign directory is what is removed. Distinct from s355a N1 (`REATTACK_s355a.md:129`), which is the later stat→unlink window. |
| T2: fds closed before `_negctl_remove_own` (inode reuse) | NEW |
| T3: a non-OSError from `boundary_snapshot` leaves `finish()` | NEW for this round; main's control has the same path (it has no `except` at all) |
| T4: RED passes on any diff, not one naming the planted file | NEW as a note; identical in main, so not a weakening |
| T5: an entry made but not yet tracked in `made` is left and not named in that run | NEW |
| s355a N1 | ALREADY RECORDED (`REATTACK_s355a.md:129`); not re-attacked |
| READY_s360a Question 1 (snapshot read-only opens) | ALREADY RECORDED (`READY_s360a.md` Questions 1); confirmed below by S1, not re-opened |

**Not searched:** the host, the ser8 archives, the private repository, project files outside the repository.

## Copy-in and hashes

From `/home/michael/.local/state/api-agents/worktrees/20261213-194649-s360a` I copied `tests/test_ch14_diag_land_defaults.py`,
`docs/TODO_CONSOLIDATED.md`, `docs/drafts/gate_u1b_20261211/PROOF_s315a.md` and `docs/drafts/d1_land_defaults_20261213/`
with `logs/`. READY_s360a.md is `94a6ceed7c790474acfe3ff92428a891cf4990cc7021f682d2544f34d5286ece`; the test file is
`114e6056e67ab278fece7dc35e6223a15e6a1d3c53cc561b7f5f9dc154c73c9e`. **All 15 lines of READY_s360a's SHA256SUMS check
OK** (`sha256sum -c logs/sha256sums_READY_s360a_s361a.txt`). `diff` against s353a's copy changes only the region
`:234-417`, as the brief says.

## Runs (CPU only, `nice -n 10`, in process, scratch `../20261213-200034-s361a.scratch/`; no `--part single`/`compare`)

| Run | Result | Log |
|---|---|---|
| `probes_s360a.py` (all default arms) | **rc 0, `BAD: []`, `DONE ALL OK`**: N1self, N1 ×2, N2, N3, K_SIGINT/TERM/KILL, X3a, X3d, E, G, S1, M_ADOPT, M_PATH, M_NOCHK, M_ID all OK. Reproduces READY_s360a. | `probes_s360a_rerun_s361a.log` |
| `unshare -rm probes_s360a.py … X10` | **rc 0, X10a and X10b OK** | `probes_s360a_X10_rerun_s361a.log` |
| `probes_s361a.py` (mine, arms below) | R1 **BAD**, R2 **BAD**, E1 **BAD** (all three are the findings T1, T3); R1n, I1, W1, W2, W3, F1, S1, D1 OK. The script exits 0 regardless; read `BAD:`. | `probes_s361a.log` |
| `probes_s361a_snapfail.py` | **ALL OK**: an OSError from snapshot a, RED or GREEN each gives gates `[False, False]`, no exception, own entries removed, cause named | `probes_s361a_snapfail.log` |

Commands, with `T=tests/test_ch14_diag_land_defaults.py`, `L=docs/drafts/d1_land_defaults_20261213/logs`,
`M=<git show HEAD:$T>`: `python3 -B $L/probes_s360a.py $T $M <scratch>/p360` (and `unshare -rm … X10`);
`python3 -B $L/probes_s361a.py $T <scratch>/p361`; `python3 -B $L/probes_s361a_snapfail.py $T <scratch>/psf`.

### My arms (`probes_s361a.py`)

| Arm | What it does | Result |
|---|---|---|
| R1 | Right after the exclusive `mkdir` of the top folder, a racer rmdirs ours and renames a foreign **empty** directory into the reserved name. | **BAD**. Gates `[PASS, PASS]`, no cause named. The control opens the foreign directory `O_NOFOLLOW` (it is a real directory, so this succeeds), records *its* inode as "ours", plants `d/.sibling.bin` in it, then `_negctl_remove_own` rmdirs it. The foreign directory is gone. |
| R1n | The same with a foreign **non-empty** directory. | OK for the file: its bytes, size, mtime and inode are identical, never opened. The rmdir fails (not empty), so GREEN FAILs, but its detail calls the foreign directory "planted entries removed: False ['data/.ch14_land_negctl_…']", i.e. names it as ours. |
| R2 | The same race on `d/` inside our top. | **BAD** in the same way: the foreign empty directory is adopted and rmdir'd, gates PASS. |
| I1 | During the RED snapshot a racer unlinks our `.sibling.bin`; right after our fd is closed in the `finally`, it creates its own `.sibling.bin`. | OK in 20/20 attempts on ext4: the new file never got the freed inode, so it survived. The window exists by construction (T2). |
| W1 | Overwrite `pwrite` writes half the bytes then raises EIO. | OK: the restore leaves the file byte-equal to `NEGCTL_BODY`, size 74; gates `[False, False]`; no exception; entries removed. |
| W2 | `ftruncate` raises on the restore. | OK: `[False, False]`, no exception, entries removed. |
| W3 | `pwrite` raises on the restore after a full overwrite. | OK: `[False, False]`, no exception, entries removed. |
| F1 | Wraps `os.open/close/pread/pwrite/ftruncate/fstat/utime`: any use of an fd after its close, any `dir_fd` not open, any double close, any fd left open. | OK: none; every fd the control opened is closed. |
| S1 | `strace -f -y` of a child, with an old owner file at `data/owner.csv`: every mutating syscall naming a path under `data/` (opens with write/create flags, `mkdirat`, `unlinkat`, `rmdir`, `rename*`, `utimensat`, `ftruncate`, `pwrite64`, `write`, `link*`, `symlink*`, `chmod*`, `chown*`). | OK: 14 mutating syscalls, every one on this run's reserved entry (`mkdirat` ×2, one `openat(…O_RDWR|O_CREAT|O_EXCL|O_NOFOLLOW…)`, `pwrite64` ×3, `ftruncate` ×2, `utimensat` ×3 all on that fd, `unlinkat` ×3 from the bottom up). None names `owner.csv` or any other foreign entry. |
| E1 | `boundary_snapshot` raises `RuntimeError` in the RED call. | **BAD** (T3): the exception leaves the control (and so `finish()`); the `finally` still restored and removed our entries. |
| D1 | `data/` is itself a symlink to a foreign directory holding an old file. | OK: the control plants and removes its own entries inside the foreign directory through the link; the foreign directory's entries are identical after; gates `[PASS, PASS]`. |

## Findings

| # | Rating | Finding |
|---|---|---|
| T1 | **NIT** (owner may rate otherwise; it touches "Never delete others") | `:337-342`: identity is taken from `fstat` *after* `os.open(name, O_NOFOLLOW, dir_fd=…)`, not from the `mkdir`. A directory **renamed** into the reserved name in the window between `os.mkdir` and `os.open` passes `O_NOFOLLOW` (it is not a symlink) and becomes "ours"; `_negctl_remove_own` then rmdirs it if it is empty (R1, R2: the foreign empty directory is deleted and both gates PASS with no cause). A non-empty one is not removed and its files are never opened (R1n), but GREEN's detail names it as our leftover. No file is ever opened, written, truncated or utimed; S1 holds under the race. **Reach:** a same-uid process must rmdir our fresh folder and rename into its 64-bit random name within microseconds; nothing in TFM does this. It widens READY_s360a Residual 1, whose text ("the identity check then removes them") is not true for the rename variant: the identity check is what approves the removal. A cheap partial guard: after the open, require `st_nlink == 2` and an empty listing (`os.listdir(fd)`) for the top and `d/` before recording them; that catches R1n-shaped directories and any directory with subfolders, but not an empty one. No complete fix exists without an atomic mkdir-and-open; the owner decides whether the residual is acceptable. |
| T2 | NIT | `:404-410`: the `finally` closes every fd **before** `_negctl_remove_own(made)`. While our fd is open the inode cannot be freed; once closed, a file a racer unlinked can have its inode reused by a new foreign file at the same name, and `_negctl_remove_own`'s `(st_dev, st_ino)` check would then approve unlinking it. Not observed (I1, 0/20 reuse on ext4). Fix: call `_negctl_remove_own(made)` first, close after. Same racer class as T1 and s355a N1. |
| T3 | NIT | Only `OSError` is caught. A non-OSError from `boundary_snapshot`/`boundary_diff` (E1, injected `RuntimeError`) leaves the control and `finish()` uncaught; the `finally` still restores and removes our entries, so no file is left changed. Main's control has the same path (no `except` at all), so this is not a regression; READY_s360a item 8 ("Any OSError is a FAIL … no exception leaves `finish()`") is accurate only for OSError. I found no non-OSError source in `boundary_snapshot` as written (every raising call in it is an OS call), so this needs a code bug to fire. |
| T4 | NIT (not a weakening) | RED is `bool(red) and not err`: any diff turns it RED, including an unrelated change under `data/` during the window (a live run). Main's RED is `bool(red)`, so this is no weaker. Requiring the planted path among `red` would make the control prove the snapshot saw *our* change. In every run here the detail does name the planted path. |
| T5 | NIT | An entry created but not yet appended to `made` (e.g. `mkdir("d")` succeeds and the following `os.open` fails, or the top `mkdir` succeeds and its `open` hits ELOOP) is left on disk, and the sibling-gate FAIL detail does not name it; the next run's `_negctl_leftovers` lists it "for the owner to delete". Nothing foreign is touched. |

**No BREAK. No GAP.** The control opens, writes, truncates, utimes, renames or removes nothing it did not create,
except under T1/T2's deliberate same-uid race against an unguessable name, where the only possible loss is an
**empty foreign directory** (T1, shown) or, in theory, a foreign file reusing a freed inode (T2, not shown).

### Brief questions, answered

- **O_NOFOLLOW on every component?** On the three components the control opens below `data/` (top, `d`, the file:
  `O_NOFOLLOW`, the file also `O_EXCL`), yes. `data/` itself is opened without `O_NOFOLLOW`, and `REPO`'s components
  are followed; D1 shows that a symlinked `data/` only moves where the control creates and removes its own entries.
  Nothing foreign is opened or changed.
- **`dir_fd` chain from a swapped `data/` fd?** `_negctl_remove_own` reopens `data/` by path, a second, independent
  fd; every removal is still gated on `(st_dev, st_ino)`, so a swap between the two opens removes nothing foreign
  (S1, D1). T1 is the case where the gate itself is fooled.
- **fd reuse after close?** No fd is used after its close and none is double-closed (F1); the only after-close effect
  is T2 (inode, not fd, reuse).
- **`pwrite`/`ftruncate` leaving the file shorter or longer?** No: every write is the full buffer at offset 0
  followed by `ftruncate` to its length; same-size overwrite; a half write is repaired by the restore (W1, size 74,
  bytes equal). If the restore itself fails (W2, W3) both gates FAIL and the file, ours, is removed.
- **RED/GREEN correct when the snapshot fails?** Yes for OSError at each of the three snapshots (snapfail: all
  `[False, False]`, cause named, entries removed); RED is also FAILed when only GREEN's snapshot fails, which is
  stricter than needed but not wrong. Per-file `FileNotFoundError`/`PermissionError` are swallowed inside
  `boundary_snapshot` exactly as on main (unchanged code). Non-OSError: T3.
- **Exception path out of `finish()`?** Only a non-OSError (T3) or a signal (KeyboardInterrupt; s360a's K_SIGINT
  shows the owner file untouched and cleanup done).

### The three gates are no weaker than main's

Names: the set of `gate("BOUNDARY.negative_control…` names in the new file equals main's (grep diff differs only in
order; s360a's G arm OK in my rerun).
- `negative_control_has_a_sibling_file`: emitted only as FAIL, as on main; now on plant failure, a non-qualifying
  planted file or a swapped path, instead of "no existing file".
- RED: main `bool(red)`; now `bool(red) and not err`. Stricter.
- GREEN: main `not green and t.read_bytes() == orig`; now `not green and restored and not left and not err`, with
  `restored` read through our fd. Stricter.
The object flipped is a dot-named regular file two levels below `data/`, non-empty, older than 120 s, which still
meets main's predicate for a target. Confirmed by reading `git show HEAD:tests/test_ch14_diag_land_defaults.py`
`:233-264` against `:302-417`.

## SHA256

```
114e6056e67ab278fece7dc35e6223a15e6a1d3c53cc561b7f5f9dc154c73c9e  tests/test_ch14_diag_land_defaults.py (unchanged by me)
94a6ceed7c790474acfe3ff92428a891cf4990cc7021f682d2544f34d5286ece  docs/drafts/d1_land_defaults_20261213/READY_s360a.md
d9ad56a250455e108ebae4a9fa167a044b2c2935d81bc58fa2d9f67fb737355f  docs/drafts/d1_land_defaults_20261213/logs/probes_s361a.py
7f37e1b2a762f4205f89fd4b0c4db7374b6a1203ca647b25ac14ea4926614924  docs/drafts/d1_land_defaults_20261213/logs/probes_s361a.log
8f838cd8a11af2319f488900d641ca8f62103fe070361f790db5a6a9d56014fc  docs/drafts/d1_land_defaults_20261213/logs/probes_s361a_snapfail.py
bbbf9225e9a8ffb72e369bb7e9dd965088dd603ae2b8fdfb1287b5dcd22e2a2c  docs/drafts/d1_land_defaults_20261213/logs/probes_s361a_snapfail.log
c8a77212e8bf4d62c94b8bdbf887706c5bbd0a5e467edbcb7185f249b6ed4580  docs/drafts/d1_land_defaults_20261213/logs/probes_s360a_rerun_s361a.log
7bc99c961cb893fcd61d5cd5bef970ecd1d36e3271adba00ce98c41b6afc06a8  docs/drafts/d1_land_defaults_20261213/logs/probes_s360a_X10_rerun_s361a.log
39d348abbb77a130e17491f8b47c3a5120dfd3d80836ae22eb7177e12c309100  docs/drafts/d1_land_defaults_20261213/logs/sha256sums_READY_s360a_s361a.txt
```

`logs/` is git-ignored (`git check-ignore` confirms). No code changed, no commit, no push, no pipeline launch.
