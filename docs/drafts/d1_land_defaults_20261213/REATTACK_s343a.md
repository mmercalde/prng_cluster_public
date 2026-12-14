# REATTACK s343a: short re-attack of the d1 fix round (s340a), by an agent that wrote none of it

Base: main `73e0f5d`. Worktree `~/.local/state/api-agents/worktrees/20261213-175517-s343a`. One pass on CPU, run in process. No commit, no push, no pipeline run and no `--part single` (the lead's proof runs it).

## Prior record

**Searches run** (this worktree with s340a's files copied in; `/bin/grep`, so .json files are searched too):
- `/bin/grep -ln "negctl\|negative_control_has_a_sibling" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md` (`TB_RULING_REQUEST_*` falls inside `TB_RULING_*`). Hit: `docs/TODO_CONSOLIDATED.md` only.
- `/bin/grep -rln "negctl_reap\|_pid_alive\|PID namespace\|pid namespace" docs/exchange docs/drafts`. Hits: the PWC backup stage 1/2 and shutdown reviews and drafts (`X-PWC-STAGE{1,2}_R1_BETA_REVIEW.md`, `X-PWC-SHUTDOWN_R{1,2}_BETA_REVIEW.md`, `pwc_backup_stage{1,2}_v1/`). I read the hit lines. They are about the PWC cleanup shell's process view and say nothing about this test.
- `/bin/grep -rln "s343a" docs`: nothing.
- Owner ruling file `~/distributed_prng_analysis/logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`, lines 961-1012: 12-12 18:16, 18:28, 18:30 ("Row as you wrote it"), 19:30 and 20:04 (the test fix).

**Documents found that record the subject:**
- `docs/TODO_CONSOLIDATED.md:162` item (d), with s334a's and s340a's dated note, and the row `:372` B147.
- `docs/drafts/d1_land_defaults_20261213/READY_s334a.md` (build), `ATTACK_s339a.md` (attack), `READY_s340a.md` (the fix round under review).
- `docs/drafts/gate_u1b_20261211/PROOF_s315a.md` §3 `:120`, §6 `:173-175`, §9 `:243-244`.

**Labels:**
- s339a findings 1-11: ALREADY RECORDED (`ATTACK_s339a.md`, `READY_s340a.md` table). This report gives their status only.
- Findings G1, N1, N2 and N3 below: NEW (no hit above).
- Nothing here CHANGES A RULING. N3 asks the owner a scope question about the 20:04 ruling.

**Not searched:** the host, ser8 archives, the private repository, and project files that are not in the repository.

## Hash check

I copied the three tracked files and the draft folder from the s340a worktree and ran `sha256sum -c` against the `READY_s340a.md` SHA256SUMS block. All 13 entries are OK, including `tests/test_ch14_diag_land_defaults.py` `be459c91…`, `docs/TODO_CONSOLIDATED.md` `2d2be9a7…` and `PROOF_s315a.md` `38d56a97…`. `py_compile` passes.

## 1. s339a findings 1-11: closed?

I re-ran s340a's probes myself, in process (torch venv, scratch outside the worktree):
- `probes_s340a.py` printed **`BAD: []`, `DONE ALL OK`**, with 24 `OK` checks (`logs/probes_s340a_rerun_s343a.log`).
- `crash_s340a.py` printed **`VERDICT OK`** for SIGINT, SIGTERM and SIGKILL, with `leftover after child2 []` each time (`logs/crash_s340a_rerun_s343a_{SIGINT,SIGTERM,SIGKILL}.log`). After SIGTERM and SIGKILL, child2 names the reap: `removed leftover data/.ch14_land_negctl_<pid> (pid … not alive)`.

| # | s339a | status | basis |
|---|---|---|---|
| 1 | BREAK: cleanup deletes a foreign file | **CLOSED** | P1b, P1c (foreign or intruder file intact, FAIL gate); P1d (the old order as a mutant deletes it, so the probe has teeth); my R8 (a foreign file dropped into our `d/` is kept, and so are `d/` and the top directory, because `rmdir` refuses a non-empty directory; the GREEN gate goes red and names them) |
| 2 | GAP: OSError while planting crashes `finish()` | **CLOSED** for planting (P2, P4, P4f; my R9: `utime` fails after planting → FAIL gate, planted entries removed). See G1 and N1 for two new raise paths in the new code. |
| 3 | GAP: a hard kill leaves an adopted backdated file | **CLOSED** (crash re-runs above; my R7: a deep reserved file is not adopted) |
| 4 | GAP: depth-0 plant | **CLOSED** (P9: M1-M5 all killed on the planted path) |
| 5 | GAP (low): two copies in one clone | **CLOSED** for one PID namespace (P7, P7b, P7c). It is **not** closed across PID namespaces (G1). |
| 6 | NIT: re-search not pinned | **CLOSED** (P8) |
| 7 | NIT: exactly 120 s | held as recorded (P6b) |
| 8 | Doc: "not pre-existing" | **CLOSED** (section 3 below) |
| 9 | Doc: "section 4 table" | **CLOSED**: `:120` lies in "## 3. How the runs were done" |
| 10 | B146 collision | **CLOSED** (section 3 below) |
| 11 | Mutant list | held; the file's own list is unchanged |

## 2. Attack on the new code (`:233-366`)

My probes are in `logs/probes_s343a.py` and their output is in `logs/probes_s343a_attack.log`. Every R-row below comes out of that run.

### G1. GAP (low): the reaper removes a LIVE run's planted directory when that run is in another PID namespace; the victim then raises out of `finish()`

`_pid_alive` asks `os.kill(pid, 0)` in the reaper's own namespace. A pid recorded by a run in a different PID namespace either does not exist here (`ProcessLookupError`, so the entry is reaped while that run is live) or belongs to an unrelated process here (counted as alive).
- **R5 (simulated):** live A recorded pid 4194311, which is unused here. B reaped `data/.ch14_land_negctl_4194311` while A was inside its control. A then raised `FileNotFoundError` out of `boundary_negative_control`: both `t.write_bytes` and the restore in the inner `finally` fail because the parent directory is gone. In `finish()` that exception would escape before `LAND.wrote_nothing_outside_out` and before `summary.json` is written, which is the s339a-2 class.
- **R5r (real):** A ran normally and B ran under `unshare -rpf --mount-proc`, which works unprivileged on VM101. B (namespace pid 1) noted `removed leftover data/.ch14_land_negctl_979184 (pid 979184 not alive)`. A was live, and it raised the same `FileNotFoundError`.
- The reverse direction is safe on this host by accident. A run inside a fresh namespace records a small pid (1). Outside, that pid is init, `os.kill` returns EPERM, and the entry counts as alive (R1).

The conditions are two copies sharing one `data/` across PID namespaces. That is the "two copies in one clone" setup that s339a-5 already called unsupported, so I rate it low. The proofs use separate clones and are not exposed. Repair options, flag-free and small:
- (a) Record an identity in the planted directory, such as a file holding `boot_id` plus pid start time from `/proc/<pid>/stat`, and reap only on a mismatch.
- (b) Catch `OSError` around the overwrite and restore, and turn a vanished target into a FAIL gate instead of an exception.

(b) alone is enough to keep `finish()` reaching its later gates.

### N1. NIT: an odd suffix on a reserved-prefix name makes the reaper raise; the control never runs and `finish()` aborts

`_negctl_pid` uses `s.isdigit()`, which accepts Unicode digits that `int()` either rejects or maps. `_pid_alive` lets `OverflowError` through. Measured in R2:
- `data/.ch14_land_negctl_²` raises `ValueError: invalid literal for int()`.
- `.ch14_land_negctl_99999999999999999999` raises `OverflowError: Python int too large to convert to C long`.
- `.ch14_land_negctl_2147483653` raises `OverflowError: signed integer is greater than maximum`.
- `.ch14_land_negctl_١٢` (Arabic-Indic digits) parses as pid 12.

The test itself never makes these names; someone would have to create them by hand. The failure is loud, not a false pass. Fix: `s.isascii() and s.isdigit()`, plus `except (OverflowError, ValueError)` (counted as dead or as no pid) in `_pid_alive` / `_negctl_pid`.

### N2. NIT: the reaper `rmtree`s a whole dead-pid reserved directory, not just the planted layout

R4: `data/.ch14_land_negctl_4194311/` held `user_data.csv` and a symlink to a directory outside. The reaper removed the directory whole. The detail names only the directory, not the file inside. `rmtree` did not follow the inner symlink, so the target was intact (R4b).

R3: a symlink named with the prefix that points outside `data/` is removed as a link only, and its target and the target's file are intact.

What else holds in the reaper:
- A non-numeric suffix is left alone and named (R2d).
- pid 0 counts as alive (R1b).
- EPERM counts as alive (R1).
- This run's own pid is treated as a leftover. The `finally` acts only on `made`, and `made` holds only entries whose create succeeded, so it cannot remove anything not created by this run. The one exception is a swap race in which someone deletes our directory and re-creates an empty one of the same name; then `rmdir` takes theirs, which is harmless.

The prefix is a reserved, dotted, test-specific name, so this is a NIT. A tighter reaper would unlink exactly `d/.sibling.bin`, `d` and the top directory, and leave and name anything else.

### N3. NIT (scope, for the owner): the reaper goes beyond the 20:04 ruling's text

The ruling reads: "creates its own sibling file …, runs the check, and removes it". The reaper also deletes entries left by other, dead runs before the control runs. This is s340a's answer to s339a-3. Each deletion is named in the gate detail. It is limited to reserved-prefix entries directly under `data/` and never touches anything else. I record it only so the owner sees that the test now deletes things it did not create in this run.

### What holds (attacked, nothing found)

- **Existing-sibling case unchanged.** On 300 random trees with no reserved names, `_negctl_sibling(out)` picked the same file as main's walk every time: 0 differences, and in 57 of the 300 trees both returned none (R6). The trees mixed files and dot-files at depths 0-3, empty files, ages 10/119/121/3600 s, symlinks and four `--out` placements. Main's loop was reproduced and its `dirs[:]` line asserted verbatim from `git show HEAD:`. By reading:
  - The prune line is main's plus one reserved-prefix clause.
  - Main gathered every qualifier at the first root and then broke; new returns the first sorted qualifier. These give the same file.
  - New stats fewer files after the first hit, so it has fewer chances to raise.
  - With `own=`, the only extra directory searched is this run's own top directory, and P8 pins the result.
- **Gate not weakened.** The three gate names are unchanged:
  - The RED gate is computed the same way.
  - The GREEN gate is stricter: `restored` is read before cleanup, and it adds `not left`.
  - `BOUNDARY.nothing_outside_out_changed` is computed in `finish()` (`:1612`) before the control runs, so neither reaping nor planting can change it.
  - `LAND.wrote_nothing_outside_out` exempts `data/` lines, as on main.
  - The planted path is the intended change: a fresh copy now passes instead of reddening, under the 20:04 ruling.
  - M1-M5 are all killed on the planted path.
- **Early returns.** On the two early-return paths (planting failed, re-search mismatch), the `finally` still removes `made` (R9). The leftover check is skipped there, but the gate is already False and a later run would reap the leftover.

## 3. Documents

- **PROOF_s315a `:244`** checked against the kept logs in the s315a worktree `data/s315a/logs/keep/land_single_mainpass/`:
  - sha256: `BASE.log` is `0fd3664300dea2eb0d5c676330f6e223337e96784e0713d07350d991391f26f4` and `NEW.log` is `9edb3a25c6fdf55a0abd52b48a41812f0560ce4292ebef7eeeadaa431d20c24c`. Both match the note.
  - Line 127 in each reads `102/103 gates pass; mutants killed 13/13`, with wall 7385.7 s (BASE) and 7386.6 s (NEW). Both match the note.
  - Line 120 in each is `[FAIL] BOUNDARY.negative_control_has_a_sibling_file no existing file under data/ outside --out`, which matches.
  - The note's references hold: §3 `:120` gives "102 of 103 … 7,386 s | same, 7,387 s" (rounded up, consistent), and §6 `:175` holds the quoted "my cleanup had emptied `data/`".
  - `:243` is kept as written.
  - One NIT on wording: "without a file under `data/` older than 120 s" leaves out the rest of the predicate (non-empty, a regular file, not a symlink). The note is accurate for the s315a copies, where `data/` was empty.
- **Row B147.** It is byte-identical to s334a's B146 row (`20261213-163549-s334a/docs/TODO_CONSOLIDATED.md`) once `| B146 ` is replaced by `| B147 `: `cmp` is silent. The owner approved the lead's wording at 18:30 ("Row as you wrote it"), and the row's text keeps 18:16's "first check whether the pipe has a fixed path" and 18:28's two-copies, four-copies and load facts. This tree holds one `B14[67]` row. s330a holds one B146, so there is no collision.
- `python3 scripts/todo_landing_check.py` printed `todo landing check: pass against base HEAD`, rc 0 (`logs/todo_landing_check_s343a.log`).

## Verdict

**No BREAK.**
- s339a 1-11 are closed or held as recorded.
- **G1 (GAP, low):** the reaper deletes a live run's entry across PID namespaces, and the victim then raises out of `finish()`. It needs the unsupported shared-`data/` setup.
- **N1-N3 (NIT):** odd-suffix raise, whole-directory `rmtree`, and the reaper's scope against the ruling text.
- None of them weakens what the gate checks.

## Files (git-ignored `logs/`, checked with `git check-ignore`)

```
4ecfc9eceae48c9b4ee4406395ccbcd01059a542fb200e01ccee55aecd3654d4  logs/probes_s343a.py
fa8ea78b3fb4e0f6c2a636d7ef60d6b51a07a1feca1ac41191e4409ac1fa9b54  logs/probes_s343a_attack.log
473319e52ace21eb200161a196f2d49c71e6f6f403d7900d0f22ad8c32589fd9  logs/probes_s340a_rerun_s343a.log
c17e3a1db40c496ef1b01be8a0f3bcbe91c4fb0ede0bfc1be47e8f4ade5b4785  logs/crash_s340a_rerun_s343a_SIGINT.log
1161027dad14f96b4b99c3e76b970860f839eb80e9710ba4430363471cba03e0  logs/crash_s340a_rerun_s343a_SIGTERM.log
ddae487a2e61ce3ff20a2fe32ed3e2787359e2c1764a2ac98a402129e15c8866  logs/crash_s340a_rerun_s343a_SIGKILL.log
e0b7eaf07fca629da237695ea72d5e65dd50e16b08f19954a3231ec95273bb59  logs/todo_landing_check_s343a.log
```
Commands, with `T=tests/test_ch14_diag_land_defaults.py`:
- `python3 -B logs/probes_s340a.py $T <scratch>/probes`
- `python3 -B logs/crash_s340a.py $T <scratch>/crash_<SIG> <SIG>`
- `python3 -B logs/probes_s343a.py $T <main copy from git show HEAD:> <scratch>/p343`

Scratch: `~/.local/state/api-agents/worktrees/20261213-175517-s343a.scratch/` (can be deleted).
