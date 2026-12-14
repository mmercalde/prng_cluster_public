# READY s347a — d1: run identity in the planted directory (owner condition 2026-12-13 18:13)

## Prior record

Searches run on 2026-12-13 in worktree `20261213-182552-s347a` (main `73e0f5d` plus the s345a copy-in), with
`PAT='negctl|negative_control|_pid_alive|boot_id|PID namespace|pid namespace|reaper'`:

- `/bin/grep -rlE "$PAT"` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`,
  `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/BACKLOG.md`, `docs/LEADS.md`: no hits.
- `docs/TODO_CONSOLIDATED.md`: one hit, `:162` (the "Reds measured 2026-12-07" row, item (d), with the s334a/s340a
  note). It records that the fresh-clone red is fixed but not landed. It says nothing about the reaper.
- `docs/exchange/`: `to_beta/X-CH14-DIAG_R4_ALPHA_CLOSING_NOTE.md:84` (the negative control as first built),
  `to_beta/X-R22-FINALFIT_R2_ALPHA_REPLY.md:187,189` (the pre-existing fresh-clone red). The `reaper` / `PID namespace`
  / `boot_id` hits in `X-U34B-DESIGN_R1/R2`, `X-PWC-*` and `X-RIG-GPU-PROBE_R1` are about other subsystems. I read the
  matching lines.
- `docs/drafts/d1_land_defaults_20261213/`: `READY_s334a.md`, `ATTACK_s339a.md`, `READY_s340a.md`,
  `REATTACK_s343a.md` (G1 `:53`, N3 `:90`), `READY_s345a.md` (G1(a) left open, `:32`).

What decides, authorises or records the subject:
- Owner 2026-12-12 20:04: plant a sibling when none exists (cited in `READY_s334a.md` and in TODO `:162`).
- Owner 2026-12-13 18:13 (in the brief, verbatim): "5 yes, on one condition: a file whose run is still alive is never
  touched." That answers REATTACK_s343a N3.
- REATTACK_s343a G1 and READY_s345a `:32`: G1(a) (cross-namespace reap of a live run) is open.

Labels: the identity record and the proof-of-death reaper are **ALREADY RECORDED** as open gap G1(a)
(REATTACK_s343a `:53`). This package closes it under the 18:13 condition. One change is **NEW**: leftovers without a
record (older code's files and directories) are no longer removed (see "Behaviour change"). Nothing here **CHANGES A
RULING**; it narrows what the reaper does, as the 18:13 condition requires.

Not searched: the host, the ser8 archives, the private repository, project files outside the repository,
`logs/e2e_session/OWNER_RULING_*` (git-ignored; the 18:13 text is taken from the brief).

## Copy-in

I copied in from `20261213-181032-s345a`: `tests/test_ch14_diag_land_defaults.py`, `docs/TODO_CONSOLIDATED.md`,
`docs/drafts/gate_u1b_20261211/PROOF_s315a.md`, and the whole `docs/drafts/d1_land_defaults_20261213/` with its
`logs/`. `sha256sum -c` on the READY_s345a SHA256SUMS block gave **13 of 13 OK**.

## Changes (`tests/test_ch14_diag_land_defaults.py` only; no flag)

| # | Where | What |
|---|---|---|
| 1 | `NEGCTL_ID`, `NEGCTL_PID_MAX` `:268-269` | The record's name is `.ch14_land_negctl_id.json`. It carries the reserved prefix, so `_negctl_sibling` never adopts it. A recorded pid must lie in 1..4194304. |
| 2 | `_negctl_proc` `:272`, `_negctl_proc_start` `:278` | The single /proc reader. Start time is field 22 of `/proc/<pid>/stat`, parsed after the last `)`. |
| 3 | `_negctl_view` `:284-300` | Records pid (via `readlink /proc/self`), `getpid`, start time, `boot_id`, PID-namespace inode (`os.stat('/proc/self/ns/pid').st_ino`), host (`uname().nodename`), and `proc_is_own` (the /proc pid equals `os.getpid()`). A field that cannot be read is null. |
| 4 | planting `:440-443` | After the exclusive `mkdir` of the top directory, and before `d/`, the record is written with `open(.., "x")` and added to `made`, so the run's own `finally` removes it (order: sibling, `d`, record, top). |
| 5 | `_pid_alive` `:303-314` | The own-pid special case is removed (pid reuse is now decided by start time). The function is used only as the "no process" test, after namespace equality has been proved. |
| 6 | `_negctl_dead` `:317-359` | Returns dead **only** in two cases. (a) The record's `boot_id` differs **and** the record's host equals this host. (b) Same `boot_id`, the recording run's /proc was its own, this process's /proc is its own, the namespace inodes are equal, and either `os.kill(pid,0)` finds no process or `/proc/<pid>/stat` shows a different start time. Everything else returns not proven, with the reason: no record, a symlinked record, unreadable or corrupt JSON, wrong types, a pid that is not the entry's, a null field, unreadable /proc, another namespace, another host, an unreadable stat, or the same start time. |
| 7 | `_negctl_unplant` `:362-385` | As in s345a (N2: `.sibling.bin` unlinked as a link if it is one, `rmdir` only, never `rmtree`). The record is unlinked only when it is the last entry. A leftover holding foreign content therefore keeps its record and stays named. |
| 8 | `_negctl_reap` `:388-419` | A name without a pid is left (N1). A file or symlink with the prefix is left ("not a planted directory, no identity record"). A directory goes through `_negctl_dead`, and only a proven-dead one goes to `_negctl_unplant`. `OSError` during removal becomes a note (as before). |
| 9 | docstring `:422-433` | Updated to match. |

Unchanged: the s345a G1(b) handling (`err` → both control gates FAIL, no exception; `r+b` writes), and N1/N2.

### Two additions beyond the brief's text, both narrowing
- **Host on the boot_id rule.** The brief makes a different `boot_id` definite. If `data/` were ever shared between two
  machines (NFS), a live run on the other machine would have a different `boot_id` and would be reaped, which breaks the
  18:13 condition. So a different `boot_id` counts only when the recorded host equals this host. Otherwise the entry is
  left (probe A4b). If two machines had the same hostname **and** shared `data/`, they could still collide. That is not
  a setup this project uses.
- **The pid comes from /proc, with a consistency bit.** `os.getpid()` and the /proc mount can disagree, for example
  under `unshare -p` without `--mount-proc`, or (in probe R5) when `os.getpid` is patched. The record stores both values,
  and the reaper refuses any record (and any view of its own) in which they differ. That is how R5's simulated run is
  left alone: it shares B's namespace, but its record says its /proc was not its own.

## Behaviour change (NEW; the owner may want to know)

Leftovers made by older code carry no record, so they are now **never** removed automatically. Each is named in the
RED gate's detail ("left alone … (not proven dead: no identity record)" or "(not a planted directory, no identity
record)"), and the control still passes beside them. This also covers a run killed between the top `mkdir` and the
record write, a window of microseconds (probe N2f0). Someone removes these by hand. s345a's N2i edge is unchanged: a
leftover under this run's own pid with no record makes the exclusive `mkdir` fail, and
`BOUNDARY.negative_control_has_a_sibling_file` FAILs naming `FileExistsError`.

## Results (in process, CPU only; scratch `~/.local/state/api-agents/worktrees/20261213-182552-s347a.scratch/`; all side by side)

`--part single` was **not** run (it belongs to the lead's proof).

- **`probes_s347a.py` (new)** → 35 OK, `BAD: []`, `DONE ALL OK`, rc 0 (`logs/probes_s347a.log`):
  - I0: the planted top holds `[.ch14_land_negctl_id.json, d]`, the record equals this process (pid, start, boot_id,
    pidns), and everything is removed afterwards; [True, True]. I1: when `d/` is made, the top already holds the record.
  - **A1 pid reuse** (live sleeper, recorded start = real − 1) → reaped, named "pid reuse".
  - **A2 same pid, same start** → left, "alive (same start time)".
  - **A3 other namespace** (inode + 1; live pid and absent pid) → both left. **A3r real**: A runs its control inside
    `unshare -rpf --mount-proc`, and B outside leaves A's directory ("another PID namespace"); A's gates [True, True].
  - **A4 other boot_id, same host** → reaped. A4b other boot_id, other host → left.
  - **A5 missing/corrupt record** → left in all 13 cases: none, garbage, JSON list, empty, `{}`, pid ≠ name, pid `true`,
    start a string, boot_id null, pidns null, `proc_is_own` false, pid 0, and a record that is a symlink. A5f: an
    s334a-form file with a dead pid → left.
  - **A6 unreadable /proc** → left: (a) every `/proc` read denied; (b) `readlink /proc/self` denied; (c) a live pid whose
    `/proc/<pid>/stat` is denied.
  - A7: a child writes a real record and exits; the next run reaps it ("no process"). A7b: dead with a foreign file:
    only the planted layout goes, and the foreign file and the record stay, named. A7c: a leftover under this run's own
    pid with an older start time → reaped, then this run plants and cleans up.
  - N2c-x / N2d-x / N2e-x / N2f-x: s345a's N2 layout arms rerun with a valid dead record. They give the same results as
    in s345a: a foreign `d/other.txt` is kept, a symlinked `d` is not followed, a symlinked `.sibling.bin` is removed
    as a link, and a top holding only its record is removed. N2f0 (an empty top, no record) → left.
  - **R5x / R5rx** (s343a's R5 and R5r, with A's output in full): A's directory is **not** reaped and is still present
    after B; **A's gates [True, True]**; B [True, True].
- **`probes_s343a.py`** (`logs/probes_s343a_rerun_s347a.log`, rc 0; TRUE = the attack reproduced):
  - **R5 FALSE and R5r FALSE.** B's detail reads "left alone data/.ch14_land_negctl_4194311 (not proven dead: identity
    record incomplete or not this entry's pid)" (R5) or "another PID namespace" (R5r). A's tail ends in the GREEN
    gate's "planted entries removed: True []" with no "could not run". The s343a probe cuts A's output at 300
    characters; R5x/R5rx above show A's [True, True] in full.
  - R3 FALSE and R4 FALSE: the prefix symlink and the reserved directory holding `user_data.csv` are now **left whole**
    (no record), named, and the control passes. R4b TRUE (the target is intact). R2 FALSE (no raise), as in s345a.
  - R1, R1b, R2d, R6 (0 of 300 differ), R7, R8, R9 TRUE, as before. R1 and R1b only print `_pid_alive`, which the reaper
    no longer reaches without a proven namespace.
- **`crash_s340a.py`** SIGINT / SIGTERM / SIGKILL → `VERDICT OK` ×3, rc 0. For SIGTERM and SIGKILL, child 2 reaps
  child 1's real record with "no process <pid> in this namespace and boot". The one traceback in the SIGINT log is
  child 1's `KeyboardInterrupt`, as in s345a's log.
- **`probes_s340a.py`** → `BAD: ['reaped and named; control passes', "dead A's leftover reaped and named"]`
  (`logs/probes_s340a_rerun_s347a.log`). Both are expected flips: P1 (an s334a-form file under this run's pid) and P7b
  (a dead A's directory the probe made by hand, so it has no record) are now left alone and named, with gates
  [True, True] and no exception. The record-bearing equivalents are A7 and A7c. All other arms are OK.
- **`probes_s345a.py`** → `BAD: N2a-N2h` (`logs/probes_s345a_rerun_s347a.log`). These are all the same expected flip:
  the N2 fixtures carry no record, so each is "left alone … no identity record" with [True, True] and no exception.
  Their layout logic is re-proved with records in N2c-x…N2f-x and A7/A7b. G1a-G1d, N1a-N1c and N2i are OK.
- `python3 scripts/todo_landing_check.py` → `todo landing check: pass against base HEAD`, rc 0.

## s315a PROOF note and row B147

Both still read correctly. Neither mentions the reaper. The PROOF_s315a correction is about the fresh-clone red and
the planting fix, and row B147 is the `--part compare` FIFO hang. Neither is edited. The TODO `:162` item (d) note
names s334a/s340a only; it is not wrong, but the lead may want to add s345a/s347a when landing.

## SHA256SUMS

```
c4a0b60568fa470caa36d1f5cd483d7e5470849ed0c805dadbde2f223b1a8e7d  tests/test_ch14_diag_land_defaults.py
2d2be9a743b173e0793eba11d1ef86230dd7eb3c29db91db77235f8fa345c7cd  docs/TODO_CONSOLIDATED.md
38d56a97cb87853f1aeba0cf6a52e24020429707f4e9b2c8a7caf1eb84603d05  docs/drafts/gate_u1b_20261211/PROOF_s315a.md
7d8d5c5ef421bd0f92012c1f60a4b3cb463ab74454c77d6fb83f82593a645085  docs/drafts/d1_land_defaults_20261213/logs/probes_s347a.py
2929fd91e3045e9e1e6609e3c611a8337bd7040cbcb5f260c9b54d61218bcb4c  docs/drafts/d1_land_defaults_20261213/logs/probes_s347a.log
5dd27afe0d9d0c3bf61239c44d997de44eff7f0a713bc57c6fd8f44a04b2aca4  docs/drafts/d1_land_defaults_20261213/logs/probes_s340a_rerun_s347a.log
d69e3e16059834e0a6d780d2316ba96f1fcdbf96f0971fb154b336ce83b516ae  docs/drafts/d1_land_defaults_20261213/logs/probes_s343a_rerun_s347a.log
0ca2439a71dc9c83b1480e55994fd19e4563fca012d1bf7b38d6a18ada31a38c  docs/drafts/d1_land_defaults_20261213/logs/probes_s345a_rerun_s347a.log
881fa04fd0dad8e95d5b90ea004de154098788070db20f002cb28f4edbeb0596  docs/drafts/d1_land_defaults_20261213/logs/crash_s340a_rerun_s347a_SIGINT.log
3236dd117bd5b5f3dc015cc1e10a0219ecfee6548ebd87b537ad7cf01ca260bc  docs/drafts/d1_land_defaults_20261213/logs/crash_s340a_rerun_s347a_SIGTERM.log
5dc5c063f66f5926d42cb14380426df75c2eebb908b7b284c6977abe23ffbc9b  docs/drafts/d1_land_defaults_20261213/logs/crash_s340a_rerun_s347a_SIGKILL.log
dc73f7b24f1de1966da04f54d19acecb93ce3c27ac1c136d95a181f76d441cdc  docs/drafts/d1_land_defaults_20261213/logs/todo_landing_check_s347a.log
```
`logs/` is git-ignored (`git check-ignore` confirms). Commands, with `T=tests/test_ch14_diag_land_defaults.py`:
- `python3 -B logs/probes_s340a.py $T <scratch>/probes`
- `python3 -B logs/crash_s340a.py $T <scratch>/crash_<SIG> <SIG>`
- `python3 -B logs/probes_s343a.py $T <git show HEAD:$T> <scratch>/p343`
- `python3 -B logs/probes_s345a.py $T <scratch>/p345`
- `python3 -B logs/probes_s347a.py $T <scratch>/p347`

No commit.
