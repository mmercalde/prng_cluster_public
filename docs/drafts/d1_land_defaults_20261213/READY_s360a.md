# READY s360a: d1, the negative control ALWAYS plants its own file (owner 2026-12-13 19:45)

## Prior record

**Searches run** (worktree on main `7f92422`, with s353a's three tracked files and the d1 drafts folder copied in):
- `/bin/grep -rln "negative_control\|negctl"` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`
  found three files: `docs/TODO_CONSOLIDATED.md`, `docs/exchange/to_beta/X-CH14-DIAG_R4_ALPHA_CLOSING_NOTE.md`,
  `docs/exchange/to_beta/X-R22-FINALFIT_R2_ALPHA_REPLY.md`.
- The same scope searched for `19:45` gave no record of this ruling. The hits are the TODO's 12-05 and 12-12
  times and one unrelated proposal.
- `/bin/grep -n "19:45\|20:04\|Never delete\|18:56"` on `~/distributed_prng_analysis/logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`
  (git-ignored).

**Documents found that decide or record the subject:**
- `docs/TODO_CONSOLIDATED.md:164`, item (d) of the "Reds measured 2026-12-07" row. This row records the
  negative-control red and its fix rounds s334a to s353a.
- `OWNER_RULING_four_track_lanes_20261209.txt`:
  - `:990` is the 12-12 20:04 ruling ("only when none exists").
  - `:1182-1183` is ~18:56 ("Never delete others").
  - `:1194-1195` is 19:45, this brief's ruling, recorded word for word by the lead.
- `docs/exchange/to_beta/X-CH14-DIAG_R4_ALPHA_CLOSING_NOTE.md:84-86` describes the control to Beta as written on
  main: it "overwrites an existing sibling file under `data/`". After this round that sentence no longer describes
  the test. That file is an exchange record, so it is not edited.
- `docs/exchange/to_beta/X-R22-FINALFIT_R2_ALPHA_REPLY.md:187-189` records the old red as pre-existing. It is
  history and unchanged.
- The d1 drafts are `READY_s334a`, `s340a`, `s345a`, `s347a`, `s353a`, `ATTACK_s339a`, `REATTACK_s343a`,
  `s351a` and `s355a`. `REATTACK_s355a.md` has G1 at `:128`, N1 at `:129` and N2 at `:130`.

**Items raised here:**

| Item | Label |
|---|---|
| Always plant; remove the existing-sibling path | CHANGES A RULING: 12-12 20:04 → 19:45. The owner made the change (`:1195`). This round implements it. |
| s355a G1 (a kill inside the window leaves an owner file flipped) | ALREADY RECORDED (`REATTACK_s355a.md:128`). Closed by the above: no owner file is opened. |
| s355a N2 (path-based writes follow a swapped symlink or mount) | ALREADY RECORDED (`REATTACK_s355a.md:130`). Fixed here as the brief orders. |
| s355a N3 (the same on the existing path) | ALREADY RECORDED (`:131`). Gone with that path. |
| s355a N1 (the stat→unlink window in `_negctl_remove_own`) | ALREADY RECORDED (`:129`). Not changed. X2 still shows it. |
| The snapshot's read-only opens of existing files (see Questions) | NEW |
| A mount over the top folder between `mkdir` and `open` (Residual) | NEW |
| PROOF_s315a's correction line now misdescribes the test | NEW (see below). Not edited. |

**Not searched:** the host, the ser8 archives, the private repository, and project files outside the repository.

## Copy-in

From s353a's worktree I copied `tests/test_ch14_diag_land_defaults.py`, `docs/TODO_CONSOLIDATED.md`,
`docs/drafts/gate_u1b_20261211/PROOF_s315a.md` and `docs/drafts/d1_land_defaults_20261213/` with its `logs/`.
From s355a's worktree I copied `REATTACK_s355a.md` and its `logs/` with no-clobber; the shared files are identical.
All 22 lines of READY_s353a's SHA256SUMS check OK (`sha256sum -c`).

## Changes (`tests/test_ch14_diag_land_defaults.py`; only the region `:234-417` changed)

- **`:234-237`** `NEGCTL_MIN_AGE_S`, `NEGCTL_PREFIX` and `NEGCTL_MKDIR_TRIES` are kept. `NEGCTL_BODY` is new: the bytes
  this run writes.
- **Removed:** `_negctl_ok` and `_negctl_sibling`, the search for an existing file and the re-search of the planted
  one. No code in the file searches `data/` for a file to flip any more.
- **`:240-254` `_negctl_leftovers` and `:257-282` `_negctl_remove_own`** are unchanged. They are s353a's code.
- **`:285-299` `_negctl_swapped(p, ident)`, new.** It checks that the path `boundary_snapshot` reads still resolves
  to this run's inode (lstat by name, compared on `st_dev` and `st_ino`). If it does not, it returns the cause
  ("now resolves to a symlink to X" or "another inode") and never raises.
- **`:302-417` `boundary_negative_control`, rewritten.** The docstring quotes 19:45 and 18:13 and keeps ~18:56.
  1. It holds an fd of `data/` and makes `<prefix><pid>_<token>` with `os.mkdir(name, dir_fd=…)`. The mkdir is
     exclusive, so a clash takes a new token and is never reused; after 8 clashes it is a FAIL.
  2. It opens top and then `d` with `O_DIRECTORY|O_NOFOLLOW` relative to the parent fd it holds. Identity is taken
     from `fstat`.
  3. It creates `.sibling.bin` with `O_RDWR|O_CREAT|O_EXCL|O_NOFOLLOW` relative to the fd of `d`.
  4. It writes the body with `pwrite`, backdates the file with `os.utime(fd, …)`, then requires it to be non-empty,
     older than `NEGCTL_MIN_AGE_S`, and still resolving by path to its own inode.
  5. Read, overwrite, restore and re-check all go through that single fd: `pread`, `pwrite`, `ftruncate`,
     `utime(fd)`. The code has no path-based open, read, write, truncate or utime (probe S1).
  6. The path's identity is checked before the overwrite, after the RED snapshot and at the re-check. A mismatch is
     an error naming the cause, so both gates FAIL. When the swap is found before the overwrite, nothing is written
     at all.
  7. A `finally` closes every fd and calls `_negctl_remove_own(made)`.
  8. Any OSError is a FAIL with its cause; no exception leaves `finish()` (s345a).
  9. Other runs' reserved entries are listed with "left for the owner to delete" in the RED gate's detail.

### The three gates (names byte-identical to main's; probe G)

| Gate | Main | Now |
|---|---|---|
| `BOUNDARY.negative_control_has_a_sibling_file` | Emitted only as a FAIL, when no existing qualifying file is found. | Emitted only as a FAIL, when planting fails (8 clashes or an OSError), or the planted file is not non-empty and older than 120 s, or it does not resolve by path to this run's inode. The file that is flipped must still meet main's predicate: a regular file, not a symlink, non-empty, older than 120 s. |
| RED (`…a same-size overwrite of an existing sibling under data/ (mtime restored) turns the gate RED`) | `bool(red)` | `bool(red) and not err`. `err` now also covers a swapped path. **Stricter.** |
| GREEN (`…restored, the gate is GREEN again`) | `not green and t.read_bytes() == orig` (by path) | `not green and restored and not left and not err`. `restored` is read through the fd. **Stricter.** |

None is weaker than main's. The thing flipped is a dot-named file two levels below `data/`, so a snapshot that
skips depth or dot-files would fail RED, as in s353a. The RED gate's name still says "an existing sibling". The
brief says keep the names, so I did; the detail says "planted … (always planted; no existing file is opened)".

### `docs/TODO_CONSOLIDATED.md:164`

Only the item (d) note changes. It is extended after `READY_s353a.md`: re-attack s355a, the owner's 19:45 text
verbatim, the s360a change, and `READY_s360a.md`. No row is touched. Against s353a's copy, `diff` reports one changed
line (`164c164`).

### PROOF_s315a: its correction now misdescribes the test

The s334a correction line (`docs/drafts/gate_u1b_20261211/PROOF_s315a.md:244`) says the fix "makes the control plant
its own backdated sibling **when none exists**". After this round the control always plants. Not edited, per the
brief. It is byte-identical to s353a's copy (sha below).

## Results (CPU only, `nice -n 10`, scratch `../20261213-194649-s360a.scratch/`; no `--part single` or `--part compare`)

| Run | Result | Log |
|---|---|---|
| `probes_s360a.py` (arms below) | **rc 0, `DONE ALL OK`, `BAD: []`** | `probes_s360a.log` |
| `unshare -rm probes_s360a.py … X10` | **rc 0, X10a and X10b OK** | `probes_s360a_X10.log` |
| `probes_s353a.py` unchanged | rc 1. L1, L3, L4, D1, D2, C1, C2, S1 and S2 are OK. **L2 BAD** is only its regex on the old detail text `(no existing`. **E1 raises** `AttributeError: _negctl_sibling`, because the function it probes was removed. M_PRUNE and M_ID did not run. These are expected meaning changes, nothing else. | `probes_s353a_rerun_s360a.log` |
| `probes_s353a_adapted_s360a.py` (L2 regex → `(always planted`; E1a, E1b and M_PRUNE cut; nothing else changed) | **rc 0, ALL OK**: L1-L4, D1, D2, C1, C2, S1, S2, M_ID | `probes_s353a_adapted_s360a.log` |
| `probes_s355a.py X1 X2 X3 X4 X6 X9` | **X3a OK**: new code, planted path, symlink swap. Gates `[False, False]`, the victim is byte-identical; it was BAD in s355a. X3b OK (the test's own swap of `data/sib.txt` no longer matters; the control never opens it). X1, X4a, X4b, X6 and X9 are OK. **X2 BAD** is N1, unchanged and recorded. **X3c BAD** is main's code, the reference. | `probes_s355a_rerun_s360a.log` |
| `unshare -rm probes_s355a.py … X10` | **X10a and X10b OK**. Gates `[False, False]`, the foreign `.sibling.bin` and `other.txt` are byte-identical. X10b was BAD in s355a. | `probes_s355a_X10_rerun_s360a.log` |
| `crash_s340a.py` SIGINT | VERDICT OK | `crash_s340a_rerun_s360a_SIGINT.log` |
| `crash_s340a.py` SIGTERM, SIGKILL | `VERDICT BAD`, rc 0. This is the same expected flip as s355a: child 1's folder is kept, and child 2 passes and names it ("left for the owner to delete: [...] (1 in all)"). | `crash_s340a_rerun_s360a_SIG{TERM,KILL}.log` |
| `python3 scripts/todo_landing_check.py` | `todo landing check: pass against base HEAD`, rc 0 | `todo_landing_check_s360a.log` |

### `probes_s360a.py` arms

| Arm | What it shows |
|---|---|
| N1self | The spy sees `Path.read_bytes` and `open()`. On Python 3.10, pathlib opens through `_NormalAccessor.open`, which the spy also patches. |
| N1 ×2 | Owner files are `data/aaa_owner_results.csv` (or `data/.g`, the first file main would have flipped) and `data/gate12_evidence/parity.json`. `os.open`, `io.open`, `builtins.open`, pathlib's open, `os.utime` and `os.truncate` are patched. **The control opens, utimes and truncates them 0 times.** The spy sees exactly the 6 read-only opens made by the 3 `boundary_snapshot` calls. Bytes, size, mtime_ns, atime_ns and inode are unchanged. PASS. |
| N2 | The same run under `strace -f`. The owner file appears in exactly 3 syscalls, each `openat(…, O_RDONLY\|O_CLOEXEC)`, one per snapshot. There is no write, `utimensat`, truncate, unlink or rename on it. |
| N3 | 60 random trees from s353a's E1 generator (seed 353); 50 of them hold an existing old file that main would flip. Every tree PASSes, the target is always the planted file, and the bytes, sizes and mtimes under `data/` are unchanged. |
| K_SIGINT / K_SIGTERM / K_SIGKILL | The child is killed inside the RED snapshot, after the overwrite, with an owner file under `data/`. The owner file's bytes, size, mtime, atime and inode are unchanged. The next run passes and names any leftover. |
| X3a / X3d | Our `.sibling.bin` is swapped for a symlink to an owner file outside `data/`, after snapshot `a` or during the RED snapshot. Result: FAIL, and the detail names the cause ("… now resolves to a symlink to …"). The owner file is identical in bytes, size, mtime and atime. |
| X10 (`unshare -rm`) | A foreign directory is bind-mounted over our `d/`. Result: FAIL, cause "now resolves to another inode". Both foreign files are identical in all four fields and nothing is removed. |
| E | An injected EIO on the overwrite gives FAIL, FAIL with the OSError named. No exception escapes, and our own entries are removed. |
| G | The three gate names are identical to main's. |
| S1 | Static check: no path-based open, read, write, utime or truncate in the control; removals only in `_negctl_remove_own`; `_negctl_sibling` and `_negctl_ok` are gone. |
| M_ADOPT | Mutant: a name clash adopts the existing directory. The real code leaves the clashing directory untouched and passes; the mutant changes it. Caught. |
| M_PATH | Mutant: writes by path and does not stop at the swap. It overwrites the owner file. Caught by X3a. |
| M_NOCHK | Mutant: the swap check is off. No cause is named. Caught by X3a. |
| S2 / M_ID | s353a's S2 and its identity-off mutant. Caught. |

**Arms whose meaning changed:**
- s353a's **E1a** checked that the existing-sibling search picks the same file as main.
- s353a's **E1b** checked that the whole existing path behaves the same as main.
- s353a's **M_PRUNE** checked that a reserved entry would be adopted as the sibling.

All three probed the existing path, which no longer exists. They are replaced by N1, N2, N3 and M_ADOPT. s353a's L2
matched the old detail text. In the s355a reruns, X3b now shows only that the test's own change to `data/sib.txt`
is not the control's doing, and X3c is main's code.

**The atime fixture.** The scratch filesystem is ext4 with `relatime`. In the s360a arms, the owner and victim
files get an atime in the future and an mtime an hour back. That way neither our own reads nor the snapshot's
reads move atime, so a changed atime would mean something other than a read touched the file. The first run of
X3a/X3d was BAD on atime alone: content, mtime and ctime were unchanged, and the cause was the probe's own read
under coarse timestamps. I fixed the fixture, not the test.

## Questions for the owner

1. **"Never opens".** The control never opens an existing file under `data/` by itself. But the three
   `boundary_snapshot` calls it makes (the boundary gate it tests) open every file under `data/` outside `--out`
   read-only, to hash it. N2 measures this: three `O_RDONLY` opens per file.
   - Main does the same, and so does `finish()`'s own boundary gate, before and after the run.
   - Under relatime these reads can move a file's atime; nothing else changes.
   - Is a read-only hash read by the snapshot inside the 19:45 "never opens"? Not changed here.

## Residual (NIT, not fixed)

1. **A mount over the top folder.** Between `os.mkdir(name, dir_fd=data)` and `os.open(name, O_NOFOLLOW, dir_fd=data)`
   there is a window of microseconds. A bind mount placed over the new top folder in that window would make the run
   create `d/` and `.sibling.bin` inside the mounted directory.
   - Both are new entries made with `O_EXCL`. No existing file is opened or changed, and the identity check then
     removes them.
   - It needs a same-uid process with mount rights that is racing a name it cannot know: 64 random bits, from an
     exclusive mkdir.
2. **N1 (s355a, unchanged).** The stat→unlink window in `_negctl_remove_own`; X2 still shows it.

## SHA256SUMS

```
114e6056e67ab278fece7dc35e6223a15e6a1d3c53cc561b7f5f9dc154c73c9e  tests/test_ch14_diag_land_defaults.py
0a0e32c6f72892ecac182a789d1fe3c94eb2cde023812ad4529c511413ab7992  docs/TODO_CONSOLIDATED.md
38d56a97cb87853f1aeba0cf6a52e24020429707f4e9b2c8a7caf1eb84603d05  docs/drafts/gate_u1b_20261211/PROOF_s315a.md
ef634cd6fd0265ca1a3f2da27f47be5485f1b5203c6060cafe7eb4df66fc466b  docs/drafts/d1_land_defaults_20261213/logs/probes_s360a.py
8d256f4478fb651ff98c1bb7d26b421efbc85bf1e74bd5fca1ad00ca684bc334  docs/drafts/d1_land_defaults_20261213/logs/probes_s360a.log
09f4fc8b59cb79ac6417c7d8402786a8c70f88dd35c14a5fb68d2c8dec1cdec8  docs/drafts/d1_land_defaults_20261213/logs/probes_s360a_X10.log
4a0c3673be5e6e78b7d38314fbc444950f6bdf748b4df689ccde9dde6dc92d8d  docs/drafts/d1_land_defaults_20261213/logs/probes_s353a_adapted_s360a.py
09ca0d667802d9f6fe58e1767a0b4ce7fe585879cf490a0eebc94f94aaf60599  docs/drafts/d1_land_defaults_20261213/logs/probes_s353a_adapted_s360a.log
f329caaf95d95dc4eee6fb468e6948b1159775b73f64718e0f4126eef315e8b3  docs/drafts/d1_land_defaults_20261213/logs/probes_s353a_rerun_s360a.log
ab4c22df42810afdbc881fa37748547e2d95bf47e80af031f5987e07f3ab7aa5  docs/drafts/d1_land_defaults_20261213/logs/probes_s355a_rerun_s360a.log
5cb47756e4fd694a8e4e7fa28dbd69fe99e656ea8c3ce21d1591ab97969cf99b  docs/drafts/d1_land_defaults_20261213/logs/probes_s355a_X10_rerun_s360a.log
905301420b8ceb43f128b5fc9ddf67174a3f9254947a0fa09f5f5e2b2c01b322  docs/drafts/d1_land_defaults_20261213/logs/crash_s340a_rerun_s360a_SIGINT.log
b1e5f1c268931331b124355f438d5153a86a9b17a09885494d2f70cf91aa9703  docs/drafts/d1_land_defaults_20261213/logs/crash_s340a_rerun_s360a_SIGTERM.log
73b4698c6af1ac93656a8523867e0d25e547095556e3e9bb6ae133ab67cbf5e8  docs/drafts/d1_land_defaults_20261213/logs/crash_s340a_rerun_s360a_SIGKILL.log
e0b7eaf07fca629da237695ea72d5e65dd50e16b08f19954a3231ec95273bb59  docs/drafts/d1_land_defaults_20261213/logs/todo_landing_check_s360a.log
```

`logs/` is git-ignored (`git check-ignore` confirms). Commands, with `T=tests/test_ch14_diag_land_defaults.py`,
`L=docs/drafts/d1_land_defaults_20261213/logs` and `M=<git show HEAD:$T>`:
- `python3 -B $L/probes_s360a.py $T $M <scratch>/p360`
- `unshare -rm python3 -B $L/probes_s360a.py $T $M <scratch>/p360x10 X10`
- `python3 -B $L/probes_s353a.py $T $M <scratch>/p353`
- `python3 -B $L/probes_s353a_adapted_s360a.py $T $M <scratch>/p353b`
- `python3 -B $L/probes_s355a.py $T $M <scratch>/p355 X1 X2 X3 X4 X6 X9`, and the same with `unshare -rm` and `X10`
- `python3 -B $L/crash_s340a.py $T <scratch>/crash_<SIG> <SIG>`

No commit, no push, no pipeline launch.
