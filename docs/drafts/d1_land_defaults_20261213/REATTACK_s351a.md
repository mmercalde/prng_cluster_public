# REATTACK s351a — d1 identity round s347a (attacker wrote none of it)

## Prior record

Searches run 2026-12-13 in worktree `20261213-184034-s351a` (main `7f92422` + the s347a copy-in), with
`PAT='negctl|_negctl_dead|boot_id|NSpid|ns_last_pid|flock'`:

- `/bin/grep -lE "$PAT"` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`,
  `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/BACKLOG.md`, `docs/LEADS.md`,
  `docs/TODO_CONSOLIDATED.md`. Hits: `TB_RULING_S178_KPI_GOVERNANCE.md:319`, `TB_RULING_S179_IMPLEMENTATION_AUTH.md:190`,
  `PROPOSAL_WATCHER_KPI_GOVERNANCE_STATES_v1_1.md:428` and its v1.2 addendum (all `flock` for the KPI ledger; another
  subsystem). `TODO_CONSOLIDATED.md`: `flock` hits are other rows; the item (d) row (`:164` on this copy) is the
  subject's row and records the fix as not landed.
- `/bin/grep -rlE "$PAT" docs/exchange/`: `X-ITEM6-PLAN_R3` `:70` and `X-ONE-DATASET_R2_ALPHA_REPLY` `:151` (`flock`
  as a claim lock: precedent for the fix proposed in B1, another subsystem); `X-RIG-GPU-*` (boot_id on the rigs, another
  subsystem). I read the matching lines.
- `docs/drafts/d1_land_defaults_20261213/`: READY_s334a, ATTACK_s339a, READY_s340a, REATTACK_s343a (G1 `:53`, N3 `:90`),
  READY_s345a, READY_s347a. None names a proof→removal race, a virtualised `boot_id`, or a foreign `/proc` with a
  coinciding pid.

What decides or records the subject: owner 2026-12-12 20:04 (plant a sibling when none exists); owner 2026-12-13 18:13
(verbatim, from the brief): "5 yes, on one condition: a file whose run is still alive is never touched."; REATTACK_s343a
G1 (cross-namespace reap of a live run), which READY_s347a closes for the case it tested.

Labels: B1, G1, G2 below are **NEW** (each is a way the s347a reaper touches a live run's files, which the 18:13
condition forbids). N1 (st_dev), N3 (same-hostname NFS) are **ALREADY RECORDED** in READY_s347a ("Two additions",
`:57-66`) and are confirmed, not new. N2 (existing-sibling overwrite vs the 18:13 wording) is **NEW** as a scope
question; it describes main's behaviour, unchanged here. N4 (s340a meaning shift) is **NEW**. Nothing here **CHANGES A
RULING**.

Not searched: the host, the ser8 archives, the private repository, project files outside the repository,
`logs/e2e_session/OWNER_RULING_*` (git-ignored; the 18:13 text is from the brief).

## Copy-in and master-list check

- From `20261213-182552-s347a`: `tests/test_ch14_diag_land_defaults.py`, `docs/drafts/gate_u1b_20261211/PROOF_s315a.md`,
  the whole `docs/drafts/d1_land_defaults_20261213/` with its `logs/`. `sha256sum -c` on READY_s347a's SHA256SUMS:
  **12 of 12 OK** (s347a's TODO copy checked at a side path, then not used).
- `/home/michael/tfm_worktrees/_briefs/20261213/d1_todo/merged.md`, sha256
  `4d956fa8a9da79be946896c821ccab741479faeb82b7b50ae91208d676d45cc2`, copied to `docs/TODO_CONSOLIDATED.md`.
  `git diff 7f92422 -- docs/TODO_CONSOLIDATED.md`: exactly two hunks, the item (d) note appended to the "Reds measured
  2026-12-07" row and the new row B147. B148 is unchanged (it is on main). Confirmed.
- `python3 scripts/todo_landing_check.py` → `todo landing check: pass against base HEAD`, rc 0.

## 1. Reruns (in process, CPU only, side by side; scratch `…/20261213-184034-s351a.scratch/`; no `--part single`)

| Run | Result | Log |
|---|---|---|
| `probes_s347a.py` | 35 OK, `BAD: []`, `DONE ALL OK` (same as READY) | `logs/probes_s347a_rerun_s351a.log` |
| `probes_s343a.py` (vs `git show HEAD:` test) | R1, R1b, R2d, R4b, R6 (0 of 300 differ), R7, R8, R9 TRUE; R2 ×3, R3, R4, R5, R5r FALSE — identical to READY_s347a | `logs/probes_s343a_rerun_s351a.log` |
| `crash_s340a.py` SIGINT / SIGTERM / SIGKILL | `VERDICT OK` ×3; SIGTERM/SIGKILL child 2 reaps child 1's real record ("no process … in this namespace and boot"); the one SIGINT traceback is child 1's `KeyboardInterrupt` | `logs/crash_s340a_rerun_s351a_{SIGINT,SIGTERM,SIGKILL}.log` |
| `probes_s340a.py` | `BAD: ['reaped and named; control passes', "dead A's leftover reaped and named"]` | `logs/probes_s340a_rerun_s351a.log` |

**s340a's two BADs, confirmed as the only reason:** P1 (`:18`) — the s334a-form file under this pid is reported
"left alone … (not a planted directory, no identity record)", gates [True, True], no exception. P7b (`:88`) — A's
directory was made by the probe by hand (`probes_s340a.py:136-137`), so it has no record: "left alone … (not proven
dead: no identity record)", gates [True, True]. Every other arm is OK. No other difference.

**Did any s340a check lose its meaning?** Yes, three pass for a different reason (N4, NIT):
- **P7 and P7a** ("B leaves live A's entry alone") now pass because A's hand-made directory has **no record**, not
  because A is alive (`:75-82` detail reads "no identity record"). They no longer test liveness. That meaning now
  lives in s347a A2 (same pid, same start → left), A3r and R5x/R5rx.
- **P7c** (pid 1's s334a-form file) passes on "not a planted directory", not on "pid 1 alive".
- **P1**'s collision half (a reserved file under this pid does not block planting) keeps its meaning; its reap half
  moved to s347a A7c. **P7b**'s reap meaning moved to s347a A7.
- P0, P1b, P1c, P2-P6c, P7's "not re-created by B", P8, P9 (M1-M5) keep their meaning.

## 2. Attacks on `_negctl_dead` (`:317-359`), `_negctl_unplant`, `_negctl_reap` and the record write

Probe: `logs/probes_s351a.py` (sha256 below). Each arm runs the real module code; BREAK = a live run's planted entry
was removed. Where an interleaving is needed it is placed by a wrapper around the real `_negctl_dead` (it stands in for
preemption on a loaded box; all the removal is done by the real `_negctl_unplant`).

### B1. BREAK: proof→removal race — a slow reaper removes a LIVE run's whole planted directory (T1)

`_negctl_dead` proves "dead" from the record it read at time t0; `_negctl_unplant` then removes **by name** at t1.
Nothing ties the directory at t1 to the record proved at t0, and nothing serialises reapers against planters. If in
between A's leftover is removed (by a second reaper, or by C's own reap) and a live run C that holds A's name plants it
again, the slow reaper D removes C's live `.sibling.bin`, `d/`, record and top.

Run (`unshare -rpf --mount-proc`; `ns_last_pid` steers the kernel to give C A's pid):
```
A pid 3 rc -9; leftover ['.ch14_land_negctl_id.json', 'd', 'd/.sibling.bin']
C pid 3 (== A's 3: True); C ready True; C's live layout [...id.json, 'd', 'd/.sibling.bin']; record pid 3
D's reap notes ['removed leftover data/.ch14_land_negctl_3 (pid 3 dead: no process 3 in this namespace and boot)']
C alive during D's unplant: True; C's layout after D: None
RESULT T1 BREAK
```
C's gates then FAIL ("overwrite/restore: FileNotFoundError …/.sibling.bin"; no exception). `logs/probes_s351a_T1.log`.

How reachable: it needs three runs sharing one `data/` (A dead, C live, D mid-reap), and C must hold A's name. In one
PID namespace that means pid reuse of exactly A's pid inside D's window (pid_max 4194304 here; low). In the shared-`data/`
multi-namespace setup (REATTACK_s343a G1) it needs no reuse: small pids repeat across namespaces, so C in namespace Y
naturally gets name `…_7` while D in X reaps X's dead `…_7`. Rated BREAK because the 18:13 condition is absolute and
the path is in the code's logic, not in an unsupported reading of `/proc`; its likelihood in this project's one-clone-
per-lane use is low.

Fix (proposal, narrowing only): an exclusive `fcntl.flock` on an `O_RDONLY` fd of `data/` itself (no new file), held
across the whole reap and across the plant's `mkdir` + record write. flock on a directory fd works on Linux and across
PID namespaces of one kernel. A lock not obtained within a bound → reap nothing (name the leftovers) and FAIL
`negative_control_has_a_sibling_file` naming the lock. Second layer if wanted: open the top with
`O_DIRECTORY|O_NOFOLLOW` before reading the record, read the record and unlink through `dir_fd`, and `rmdir` the top only
if `lstat(name)` matches `fstat(fd)` (st_dev, st_ino). The lock alone closes T1. Precedent: claim locks with `flock`
in `X-ITEM6-PLAN_R3` `:70` and s295a (`X-ONE-DATASET_R2_ALPHA_REPLY` `:151`).

### G1. GAP: rule (a) "other boot_id, same host" reaps a LIVE run when the reaper's boot_id view is virtualised (T2)

A reaper in its own mount namespace with a bind-mounted `/proc/sys/kernel/random/boot_id` (systemd-nspawn gives each
container a fresh boot_id this way) and the same hostname sees a live run's record as "another boot of this host":
```
D view boot_id 00000000-1111-2222-3333-444444444444 host zeus-ubuntu-vm
D notes ['removed leftover data/.ch14_land_negctl_1174771 (pid 1174771 dead: recorded in another boot (55276d68) of this host)']
A alive during D: True; A layout [...id.json, 'd', 'd/.sibling.bin'] -> None
RESULT T2 BREAK
```
(`unshare -rm` + `mount --bind`, unprivileged; `logs/probes_s351a_T2.log`.) A different boot_id is not proof of
death when it can be per-container. Needs a container or mount namespace that shares `data/` and the hostname; this
project does not use one, hence GAP.

Fix options (owner's choice, both narrowing): (i) drop rule (a): an entry from another boot is left and named, like a
no-record leftover (cost: hand removal after a crash and reboot); or (ii) keep it, AND require the record's mtime to be
earlier than this boot's start (`btime` in `/proc/stat`). A live run's record on a container that shares the kernel is
written after the kernel booted. (ii) depends on the wall clock; (i) does not.

### G2. GAP: `proc_is_own` is a pid equality, which a foreign `/proc` can satisfy by coincidence (T3)

`proc_is_own` (`:298`) is `readlink /proc/self == os.getpid()`. A process in pidns X whose `/proc` is the parent's
(joined with `nsenter -U -p`, no `-m`; or `unshare -p` without `--mount-proc`) gets True whenever its parent-namespace
pid equals its X pid. Its pidns inode (`/proc/self/ns/pid` resolves to itself) equals a live run's in X, so
`_pid_alive` (X) says alive and `_negctl_proc_start` reads `/proc/<pid>/stat` of **another process** in the parent's
`/proc`, then calls it pid reuse:
```
D hit on try 0 {"view": {"pid": 1174798, "getpid": 1174798, ..., "pidns": 4026532691, "proc_is_own": true},
 "notes": ["removed leftover data/.ch14_land_negctl_2 (pid 2 dead: pid 2 now belongs to a process started at 11,
 not the recorded 7320350 (pid reuse))"]}
A alive during D: True; A layout [...id.json, 'd', 'd/.sibling.bin'] -> None
RESULT T3 BREAK
```
(`logs/probes_s351a_T3.log`. The coincidence was steered with `ns_last_pid`; unsteered it is rare (X's pids are small,
parent pids about 1.17M here), so GAP, not BREAK.) The record side is not affected (when the two pids agree, the
recorded pid is right in the recorded namespace).

Fix (verified distinguishing): `proc_is_own` = the `NSpid:` line of `/proc/self/status` has **exactly one** field and
it equals `os.getpid()`. An ancestor's `/proc` shows one field per level: measured `NSpid: 1174823 6` through the parent
`/proc` from inside X, against `NSpid: 2` in X's own `/proc` and `NSpid: 1174825` on the host. A descendant or
unrelated `/proc` has no `/proc/self` for this process (readlink fails → None, already handled). Kernels without
`NSpid` (before 4.1) → None → left.

### Held (attacked, nothing found)

| Attack | Result |
|---|---|
| Killed between `mkdir` and the record write, then a live run reuses that pid | The top holds no record (or an empty/partial one) → every reaper leaves it. The live run's exclusive `mkdir` fails → `negative_control_has_a_sibling_file` FAIL naming `FileExistsError`; nothing touched (s347a N2f0, s345a N2i; reread `:440-447`). Cost: a red until removed by hand (recorded behaviour change). |
| Two runs racing on the same name | One namespace: impossible without reuse (→ B1). Across namespaces: `os.mkdir` is exclusive, the loser FAILs its gate and writes nothing; the reaper leaves the other namespace's entry (s347a A3, A3r). The only touch path is B1. |
| Record truncated / being written when read | **T4:** all 172 strict prefixes of a real record (one whose whole form would prove "pid reuse") → `_negctl_dead` False; the whole record → True. `open(.., "x")` + one buffered write; an empty or partial file is never proof. `logs/probes_s351a_T4.log`. |
| Record forged by another process | A same-user process can write any record into any directory under `data/` and so steer the reaper; it can equally delete the files itself. Outside the threat model; NIT, not rated. A symlinked record is refused (s347a A5). |
| Start time with `)` and spaces in comm | **T5:** comm set to `a) 1 2 ) (z` by `prctl(PR_SET_NAME)`; `_negctl_proc_start` = the value read before the rename (7317801). Field 22 after the last `)` is index 19: correct. |
| Clock independence | Start time is clock ticks since boot, compared only under an equal boot_id. A same-tick pid reuse gives an equal start → "alive" (safe direction). Rule (a) uses no clock (see G1 for its other problem). |
| st_dev of the namespace inode | **T6:** host `ns/pid` dev 4 ino 4026531836; a new pidns dev 4 ino 4026532691. nsfs is one device per kernel, so within one boot_id the inode is enough; across kernels boot_id differs. Adding st_dev is harmless and adds nothing (N1, NIT). |
| `boot_id` unreadable | Record side → null → "incomplete" → left; reaper side → "this boot's boot_id unreadable" → left (s347a A5, A6a; reread `:336-338`). |
| NFS-shared `data/` | Another host → left (s347a A4b). Two machines with the same hostname sharing `data/` → reaped live: ALREADY RECORDED by s347a (N3). The rigs are identical clones but their CT hostnames differ (CLAUDE.md §3). |
| Zombie / exec / thread | A zombie answers `kill(pid,0)` with its own start → left. exec keeps start time. `readlink /proc/self` and `/proc/<pid>/stat` both give the thread-group leader. |
| `_negctl_unplant` scope | Removes only `d/.sibling.bin` (as a link if a link), `rmdir d`, the record only when it is the last entry, `rmdir` top; never `rmtree`. Holds — except that it acts by name after the proof (B1). |

## 3. The three gates vs main, and the existing-sibling path (R6)

- `negative_control_has_a_sibling_file`: main FAILs when no sibling exists; the package plants instead (owner
  2026-12-12 20:04) and FAILs when planting fails or the re-search returns anything but the planted file. Not weaker.
- RED gate: main `bool(red)`; package `bool(red) and not err`. Stricter.
- GREEN gate: main `not green and restored`; package adds `not left and not err`. Stricter.
- The detection itself (`boundary_snapshot`/`boundary_diff`) is unchanged by the package (`git diff` touches only the
  control and its helpers).
- Existing-sibling path: s343a R6 rerun, **0 of 300** random trees pick a different sibling than main's walk. The
  only differences there are (a) reserved-prefix names are never adopted, (b) the reap runs first (B1, G1, G2 reach
  this path too), (c) `r+b` writes (a vanished target is a FAIL, not re-created). Nothing weaker.
- **N2 (NIT, scope question for the owner; pre-existing on main):** the existing-sibling path byte-flips, for the length
  of two snapshots, a real file under `data/` that is merely older than 120 s. If a live run in the same tree is
  reading that file, it reads the flipped byte. Main does the same. The 18:13 condition was given on question 5 (the
  reaper); whether its wording also reaches this overwrite is the owner's call. Runs use one clone per lane, which
  keeps this away from live pipeline files.

## Ratings

| # | Rating | Finding | Evidence |
|---|---|---|---|
| B1 | **BREAK** | Proof→removal race: a reaper removes a live run's whole planted directory by name after proving a different (dead) run's record. Fix: `flock` on `data/` across reap and plant. | T1 |
| G1 | GAP | Rule (a) treats a virtualised boot_id on the same hostname as another boot → live run reaped. Fix: drop rule (a), or add mtime < btime. | T2 |
| G2 | GAP | `proc_is_own` by pid equality is satisfiable through a foreign `/proc`; the start lookup then reads another process. Fix: `NSpid` has one field equal to `getpid`. | T3, NSpid measurement |
| N1 | NIT | st_dev adds nothing (one nsfs per kernel). | T6 |
| N2 | NIT | Existing-sibling overwrite vs the 18:13 wording (pre-existing, main). | reading |
| N3 | NIT | Same-hostname NFS sharing reaps live: ALREADY RECORDED (READY_s347a). | s347a A4b |
| N4 | NIT | s340a P7, P7a, P7c now pass on "no record" / "not a planted directory", not on liveness; liveness is tested by s347a A2, A3r, R5x. | s340a rerun `:75-94` |
| N5 | NIT | The item (d) note on the master-list copy names s334a/s340a only; s345a/s347a (and this round) are not named (READY_s347a says the same). | `merged.md` |

The 18:13 condition is **not yet met**: B1 is a path in which the test itself removes a live run's files. G1 and G2
need setups this project does not use, but each is a direct counterexample to "never touched" and each has a
one-function fix that only narrows what is reaped.

## Files and hashes

```
c4c4f58b57b54c381b165d1c5b09ebe551d250ecbf3aca989150b5fc981d4812  docs/drafts/d1_land_defaults_20261213/logs/probes_s351a.py
6250ae7ec48f01d725f74fe91414cfce7603755365826b30b284c4763c9b6a93  docs/drafts/d1_land_defaults_20261213/logs/probes_s351a_T1.log
f1eaf2ad419e4a111d6dcd92791c00508fdb8770b9fe89680549c46649601d94  docs/drafts/d1_land_defaults_20261213/logs/probes_s351a_T2.log
8a888e616c6deedb074d6fa34923c31b308f11c52c83cb351882b7e9ce71332f  docs/drafts/d1_land_defaults_20261213/logs/probes_s351a_T3.log
70ac0cd6d0f890c4eae78a87dead73c2cd9f82a919e88094e63825635bed280b  docs/drafts/d1_land_defaults_20261213/logs/probes_s351a_T4.log
bd8f2600ebf593b1627b027cf9e8484d934e4c308cd5dc6f00513a0130b4f6ab  docs/drafts/d1_land_defaults_20261213/logs/probes_s351a_T5.log
7c69b283849b033f337a61d632fdb0827a77d6c5c09166763cba57b01ab384fb  docs/drafts/d1_land_defaults_20261213/logs/probes_s351a_T6.log
90b39b10592eca5cc0ae5b42fd4b6534f4a05d1ce9efe1937948f5f1fa38ad9b  docs/drafts/d1_land_defaults_20261213/logs/probes_s347a_rerun_s351a.log
ddfb77de0e1cd731e22a1e8c998ad1d9fb0ec4e16b18a65e46ea46f6072d5728  docs/drafts/d1_land_defaults_20261213/logs/probes_s343a_rerun_s351a.log
9790dbf9708dfee869594e5bd54da0a294b378b08894a500c120219dcf5fa77c  docs/drafts/d1_land_defaults_20261213/logs/probes_s340a_rerun_s351a.log
398c01c6cea24bba255bac37cc0f090d5e72d8207c9f16b6bf697570cdfaff2b  docs/drafts/d1_land_defaults_20261213/logs/crash_s340a_rerun_s351a_SIGINT.log
54af2689030c7c320198b53f7716b1554d09c1f7e0e3b2cda8d8437343408ccf  docs/drafts/d1_land_defaults_20261213/logs/crash_s340a_rerun_s351a_SIGTERM.log
3e8b9b645c61b24d506bc2b5b3b74c596416a0b9504dcc8f148622e34f3c3e9d  docs/drafts/d1_land_defaults_20261213/logs/crash_s340a_rerun_s351a_SIGKILL.log
```
`logs/` is git-ignored. Commands (`T=tests/test_ch14_diag_land_defaults.py`, `L=docs/drafts/d1_land_defaults_20261213/logs`):
`unshare -rpf --mount-proc python3 -B $L/probes_s351a.py $T <scratch>/t1 T1`; `python3 -B $L/probes_s351a.py $T <scratch>/<arm> <arm>`
for T2-T6. No commit. The tested files are s347a's, unmodified by this round.
