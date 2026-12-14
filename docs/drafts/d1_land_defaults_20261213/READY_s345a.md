## Prior record

**Searches run** (this worktree, main `73e0f5d` plus the s340a files copied in; `/bin/grep`, so `.json` is not skipped):
- `/bin/grep -ln "land_negctl\|negative_control_has_a_sibling\|_negctl_reap\|REATTACK_s343a" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md` (`TB_RULING_REQUEST_*` is inside the `TB_RULING_*` glob)
- `/bin/grep -rln "land_negctl\|_negctl_reap\|REATTACK_s343a\|s345a" docs/exchange docs/drafts`
- `/bin/grep -n "^| B147 " docs/TODO_CONSOLIDATED.md`, and the diff of `docs/TODO_CONSOLIDATED.md` and `PROOF_s315a.md` against `HEAD`, searched for `reap|leftover|rmtree|write|remov`

**Documents found that record the subject:**
- `docs/TODO_CONSOLIDATED.md:162`, "Reds measured 2026-12-07" item (d): this red in a fresh clone, with s334a/s340a's dated "fixed, not landed" note.
- `docs/drafts/d1_land_defaults_20261213/`: `READY_s334a.md` (the build), `ATTACK_s339a.md`, `READY_s340a.md` (the planting and reaper code fixed here), and `REATTACK_s343a.md` (G1, N1, N2, N3: the findings this round answers).
- `docs/TODO_CONSOLIDATED.md:372`, row B147 (the `--part compare` FIFO hang). It does not describe the reaper or the overwrite, so it is unchanged.
- `docs/drafts/gate_u1b_20261211/PROOF_s315a.md` `:243-244`: the corrected `--part single` figures. They are unchanged, because no fix here touches them.
- No hits in docs/exchange, TB_RULING*, PROPOSAL*, CHAPTER*, *_AUDIT.md, BACKLOG, LEADS or the catalog.

**Labels:**
- G1 (b), N1, N2: ALREADY RECORDED (`REATTACK_s343a.md` §G1, §N1, §N2). Fixed here under the brief.
- G1 (a), the pid-identity file: ALREADY RECORDED (`REATTACK_s343a.md` §G1 option a). **Not done**, by the brief.
- N3, the reaper's scope against the 20:04 ruling text: ALREADY RECORDED (`REATTACK_s343a.md` §N3). **Owner question, not acted on.** The reaper still deletes dead runs' reserved-prefix entries before the control runs. After N2 it deletes only the test's own planted layout, and it names every deletion.
- Nothing here CHANGES A RULING.

**Not searched:** the host, ser8 archives, the private repository, and project files that are not in the repository. No `logs/e2e_session/OWNER_RULING_*` file was opened.

## Start state

I copied in from `20261213-172605-s340a` (`tests/test_ch14_diag_land_defaults.py`, `docs/TODO_CONSOLIDATED.md`, `PROOF_s315a.md`, and this folder with its `logs/`) and from `20261213-175517-s343a` (`REATTACK_s343a.md`, `logs/probes_s343a.py`). `sha256sum -c` on the `READY_s340a.md` SHA256SUMS block gave 13/13 OK, including `be459c91…` (the test), `2d2be9a7…` (TODO) and `38d56a97…` (PROOF_s315a). `probes_s343a.py` is `4ecfc9ec…`, which matches `REATTACK_s343a.md`.

## Fixes (`tests/test_ch14_diag_land_defaults.py` only; no flag)

| Fix | Where | What |
|---|---|---|
| G1 (b) | `:371-399`, gates `:407-412` | The read, the overwrite, the restore and the re-check are each wrapped in `except OSError`, and the cause goes into `err` (`read:`, `overwrite:`, `restore:`, `re-check:`, plus the exception type and message). With any `err`, both `BOUNDARY.negative_control: …` gates FAIL, and the detail reads `the control could not run: [...]`. No exception leaves `boundary_negative_control`, so `finish()` goes on to its later gates. The restore stays in a `finally`, so a non-`OSError` (SIGINT's `KeyboardInterrupt`) still restores and propagates as before. One addition, beyond the brief's text: the overwrite and the restore write with `open(t, "r+b")` + `truncate()` (`put`, `:378-381`), not `write_bytes`. Probe G1b showed that `write_bytes` silently **re-created** a target deleted mid-control: there was no `OSError`, a file someone deleted came back, and the GREEN gate went red only as "`old.bin new`". With `r+b`, a vanished target raises `FileNotFoundError` and is named. The bytes written are unchanged: it is the same size, at offset 0. |
| G1 (a) | — | Not done (brief). Across PID namespaces the reaper can still remove a live run's directory. The victim now FAILs its two control gates with the cause named, and does not raise. |
| N1 | `_negctl_pid` `:257-265`; `_pid_alive` `:268-280`; reaper `:311-315` | The suffix must be `s.isascii() and s.isdigit()`, and `int()` is guarded by `except (OverflowError, ValueError)` → None. `_pid_alive` returns **None** on `OverflowError`/`ValueError` from `os.kill`. The reaper treats None as no usable pid: it leaves the entry alone and names it (`left alone … (no usable pid)`). |
| N2 | `_negctl_unplant` `:283-296`; reaper `:316-325` | No more `rmtree`. For a dead-pid reserved directory, the reaper unlinks exactly `d/.sibling.bin`, and only when `d` is a real directory (not a symlink) and the entry is not a directory; a symlink is removed as a link. It then `rmdir`s `d` and then the top directory, and each `rmdir` succeeds only on an empty directory and never follows a symlink. Anything left inside is not touched. It is named in the detail (`left <top> (pid N not alive): holds entries the test does not make [...]`, first 10). That note goes into the RED gate's detail. The GREEN gate still checks only this run's `made`, so another run's leftover does not redden it. A file or symlink with the prefix is unlinked as before. |
| N3 | — | Owner question (above), no change. |

Known edge, documented and not changed: a leftover that carries **this run's own pid** (pid reuse) and holds foreign content now stays in place. This run's exclusive `mkdir` of its top directory then fails, and `BOUNDARY.negative_control_has_a_sibling_file` FAILs naming `FileExistsError` (probe N2i). Under s340a, `rmtree` would have removed the foreign content instead.

## Probe results (in process, CPU only; scratch `~/.local/state/api-agents/worktrees/20261213-181032-s345a.scratch/`)

All runs below were side by side, each in its own scratch folder. `--part single` was **not** run (it belongs to the lead's proof).

- `probes_s340a.py` → `BAD: []`, `DONE ALL OK`, rc 0 (`logs/probes_s340a_rerun_s345a.log`).
- `crash_s340a.py` SIGINT / SIGTERM / SIGKILL → `VERDICT OK` ×3, rc 0 (`logs/crash_s340a_rerun_s345a_<SIG>.log`).
- `probes_s343a.py` (`logs/probes_s343a_rerun_s345a.log`, rc 0). Its notes are worded as the attack, so TRUE means the attack reproduced:
  - **R5 (simulated) and R5r (real `unshare -rpf`):** B still reaps A's directory (G1 a is not done). A now prints `A RESULTS` with both control gates `False`, naming `overwrite: FileNotFoundError` and `restore: FileNotFoundError`. The log has 0 `A EXC` lines.
  - **R2:** the `²`, 20-digit and `2147483653` suffixes give no exception (`raises (None)`, so the attack note reads FALSE). Each is `left alone … (no pid)` / `(no usable pid)`, and the control passes [True, True]. R2d (`abc`) is unchanged: left alone, named, passes.
  - **R4:** the attack note is FALSE, so the directory is **not** removed whole. `user_data.csv` and the inner symlink `lnk` are kept, the detail names them (`holds entries the test does not make ['lnk', 'user_data.csv']`), and the gates are [True, True]. R4b holds (the target is intact).
  - R1, R1b, R3, R6 (0 of 300 differ), R7, R8 and R9 are TRUE, as in the s343a run.
- `probes_s345a.py` (new; `logs/probes_s345a.log`) → `BAD: []`, rc 0. Arms:
  - G1a: planted parent removed mid-control. No exception; both gates FAIL naming `overwrite:` and `restore:` `FileNotFoundError`.
  - G1b: existing sibling deleted mid-control. No exception; both FAIL with `FileNotFoundError`; the file is **not** re-created.
  - G1c: `KeyboardInterrupt` during the overwrite. It propagates, and the restore and cleanup still ran.
  - G1d: plain fresh copy, [True, True].
  - N1a: `_negctl_pid` table (Unicode digits → None).
  - N1b: `_pid_alive` overflow → None; a dead pid → False.
  - N1c: `²`, `١٢`, 20-digit, `2147483653` and `2^63` suffix directories are left alone and named, and the control passes.
  - N2a: planted layout only → removed.
  - N2b: foreign file in top → kept and named; d removed; GREEN gate green.
  - N2c: foreign file in `d/` → kept and named; `.sibling.bin` removed.
  - N2d: `d` is a symlink to an outside directory holding `.sibling.bin` → not followed; the outside file is intact; the link is kept and named.
  - N2e: `d/.sibling.bin` is a symlink → the link is removed, the target is intact.
  - N2f: partial plant (empty top) → removed.
  - N2g: s334a-form file → unlinked.
  - N2h: prefix symlink → unlinked as a link only.
  - N2i: own-pid leftover holding a foreign file → kept; `has_a_sibling` FAILs naming `FileExistsError` (the edge above).
- `python3 scripts/todo_landing_check.py` → `todo landing check: pass against base HEAD`, rc 0 (`logs/todo_landing_check_s345a.log`).
- `py_compile` passes. Row B147 and PROOF_s315a are unchanged from s340a (same hashes).

## SHA256SUMS

```
f7e55c0c72b7035c383fb238f19e979544cc019757c25b3403aa8588b8670982  tests/test_ch14_diag_land_defaults.py
2d2be9a743b173e0793eba11d1ef86230dd7eb3c29db91db77235f8fa345c7cd  docs/TODO_CONSOLIDATED.md
38d56a97cb87853f1aeba0cf6a52e24020429707f4e9b2c8a7caf1eb84603d05  docs/drafts/gate_u1b_20261211/PROOF_s315a.md
09e3e2c2e82dabfb6ee09ad1dc8ec0c8123d6e2d5736afdb3ff74caf237e3aa5  docs/drafts/d1_land_defaults_20261213/REATTACK_s343a.md
4ecfc9eceae48c9b4ee4406395ccbcd01059a542fb200e01ccee55aecd3654d4  docs/drafts/d1_land_defaults_20261213/logs/probes_s343a.py
4c0be6d8729e5cb3766c252ede3092ce730098966507cecfdf7eb9ad4387c3df  docs/drafts/d1_land_defaults_20261213/logs/probes_s345a.py
7380703caf9056b64694f25b3456a881b9f53dbb2e72d20f751de6bf4ef1bee6  docs/drafts/d1_land_defaults_20261213/logs/probes_s345a.log
51daa8d4097e0a211b55af1b107b04b79c84144beab84afabd0e09f494ebc325  docs/drafts/d1_land_defaults_20261213/logs/probes_s340a_rerun_s345a.log
50fca4d0cc14bafa42c3c57ee5cd284a86b624fe1380b7e98c0df02dcce6f80c  docs/drafts/d1_land_defaults_20261213/logs/probes_s343a_rerun_s345a.log
f68a469a12106dc3d55e344fca6ff7ac8f23c09c7ded87deaf96237f4a3ac95b  docs/drafts/d1_land_defaults_20261213/logs/crash_s340a_rerun_s345a_SIGINT.log
b0e0daad85bd073d4b2ea99de55a8a45035443022564a05db09ec38e17f72454  docs/drafts/d1_land_defaults_20261213/logs/crash_s340a_rerun_s345a_SIGTERM.log
6db0e041bd977afb0e557c11eae7bce93520cf510a71b7217b8593665f9d8f72  docs/drafts/d1_land_defaults_20261213/logs/crash_s340a_rerun_s345a_SIGKILL.log
980a6dd6e5065374dc0b97cf48da4f762f40e21759e0a7b23419ff6709f635b2  docs/drafts/d1_land_defaults_20261213/logs/todo_landing_check_s345a.log
```
`logs/` is git-ignored (checked with `git check-ignore`). Commands, with `T=tests/test_ch14_diag_land_defaults.py`:
- `python3 -B logs/probes_s340a.py $T <scratch>/probes`
- `python3 -B logs/crash_s340a.py $T <scratch>/crash_<SIG> <SIG>`
- `python3 -B logs/probes_s343a.py $T <git show HEAD:$T> <scratch>/p343`
- `python3 -B logs/probes_s345a.py $T <scratch>/p345`

No commit.
