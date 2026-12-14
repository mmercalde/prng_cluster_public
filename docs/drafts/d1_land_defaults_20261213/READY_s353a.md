# READY s353a — d1: "never delete others" (owner 2026-12-13 ~18:56), replacing the reaper

## Prior record

**Searches run** (worktree on main `7f92422`, after the brief's copy-in; scope: `docs/PROJECT_FILE_CATALOG.md`,
`docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`,
`docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`, plus
`docs/drafts/d1_land_defaults_20261213/` and `docs/drafts/gate_u1b_20261211/`):

```
/bin/grep -rl --include=*.md -e "<pat>" <scope above>     for pat in: negctl | "Never delete others" |
                                                           negative_control_has_a_sibling | reaper
ls ~/distributed_prng_analysis/logs/e2e_session/ | grep -i "d1|negctl|land_default|20261213|1856|delete|reap"
```

**Documents found that decide, schedule or record the subject:**
- `docs/TODO_CONSOLIDATED.md:164` (the brief's `:162`; the merged copy has two more lines above it), item (d): the
  fresh-clone red of `BOUNDARY.negative_control_has_a_sibling_file`, repair rounds s334a/s340a. The only hit for
  "Never delete others" is this round's own edit of that note.
- Owner ruling 2026-12-12 20:04 (named in the item (d) note): plant a file when no sibling exists.
- The round's records: `READY_s334a.md`, `ATTACK_s339a.md`, `READY_s340a.md`, `REATTACK_s343a.md`, `READY_s345a.md`,
  `READY_s347a.md`, `REATTACK_s351a.md` (B1 BREAK T1, G1 T2, G2 T3, N5: the item (d) note names too few rounds).
- `docs/drafts/gate_u1b_20261211/PROOF_s315a.md:174`, `:243-244`: the fresh-clone red and the s334a correction.
  It does not mention the reaper or the planted name; not edited (copied in as the brief says).
- `docs/exchange/to_beta/X-R22-FINALFIT_R2_ALPHA_REPLY.md:187`: names the red as pre-existing. History only.
- "reaper" hits in `docs/exchange/` (X-U34B-DESIGN R1-R3, X-PWC-STAGE2 R2-R3) are about the persistent-worker
  design, a different subject. Read the hit lines; not this item.
- `logs/e2e_session/`: no ruling file for the owner's 18:13 or ~18:56 answers on this item. The ~18:56 card answer is
  quoted only in this round's brief.

**Items this document raises:**

| Item | Label |
|---|---|
| Reaper removed; unique planted name; leftovers named, not removed | NEW (implements the owner's ~18:56 choice; the 18:13 condition is met trivially: no file of another run is ever touched) |
| s345a G1(b) OSError handling, `r+b` writes, reverse removal of own `made` | ALREADY RECORDED (`READY_s345a.md`), kept |
| Reserved-prefix entries never adopted, search prunes them | ALREADY RECORDED (`READY_s340a.md`, `READY_s347a.md`), kept |
| Own-entry removal now through O_NOFOLLOW directory fds with an inode check | NEW (hardening of the kept rule "never following a symlink"; see Changes) |
| The listed leftovers include a live run's folder too (the test cannot tell and does not try) | NEW (a limit, stated below) |
| No ruling file for 18:13 / ~18:56 in `logs/e2e_session/` | NEW (for the lead: CLAUDE.md §1 rule 8) |
| Existing-sibling path overwrites a real file older than 120 s (REATTACK_s351a N2) | ALREADY RECORDED (`REATTACK_s351a.md` §3, owner's call), not changed |

**Not searched:** the host, ser8 archives, the private repository, project files not in the repository, and
`logs/e2e_session/` beyond the file listing above.

## Changes (three tracked files)

`tests/test_ch14_diag_land_defaults.py` (from s347a's copy; the diff against main is still the one hunk at the
control, plus one import):
- `:51` `import secrets`.
- **Removed** with everything that existed only for the reaper: `_negctl_pid`, `NEGCTL_ID` (identity record),
  `NEGCTL_PID_MAX`, `_negctl_proc`, `_negctl_proc_start`, `_negctl_view`, `_pid_alive`, `_negctl_dead`,
  `_negctl_unplant`, `_negctl_reap`, and the identity-record write in the plant.
- Kept unchanged: `NEGCTL_MIN_AGE_S`, `NEGCTL_PREFIX` (`:234-235`), `_negctl_ok` (`:238`), `_negctl_sibling`
  (`:244`; reserved-prefix dirs pruned, reserved-prefix files never adopted, only `own` searched).
- `:258` `NEGCTL_MKDIR_TRIES = 8`.
- `:261` `_negctl_leftovers(out)`: walks `data/` outside `--out` (no symlink follow), lists every reserved-prefix
  entry (dir, file or symlink, any depth, any run, any age), does not descend into a reserved directory, touches
  nothing, never raises.
- `:278` `_negctl_remove_own(made)`: `made` is `[(path, (st_dev, st_ino), is_dir)]`, top first. Each entry is reached
  through directory fds opened `O_NOFOLLOW` from `data/` (`:289`) and removed only while it is still the entry this run
  made (same device and inode, `:298`): `unlink` for the file, `rmdir` for a directory, in reverse. Never `rmtree`,
  never through a symlink, never raises `OSError`.
- `:306` `boundary_negative_control`, docstring rewritten (owner ~18:56 and 18:13 quoted). The top directory is
  `data/.ch14_land_negctl_<pid>_<token_hex(8)>` (`:327`), made by exclusive `os.mkdir`; `FileExistsError` takes a new
  token (`:331`), the existing entry is never reused or touched; after 8 clashes the plant fails with
  `FileExistsError("8 name clashes in a row under data/")` (`:334`), which is the existing planting-failed FAIL gate.
  The identity of each entry is recorded at creation (`lstat` for the dirs, `fstat` of the open `"xb"` handle for the
  file, appended only once the open has succeeded). The `finally` calls `_negctl_remove_own(made)` (`:390`).
- Leftovers: `:320` `note = "; left for the owner to delete: [first 10] (N in all)"`, appended to the RED gate's
  detail (`:394`) and to the two `negative_control_has_a_sibling_file` FAIL details (`:349`, `:353`), which take the
  place of the old "reap" note. No gate's condition reads it.
- Kept from s345a: every `OSError` in read/overwrite/restore/re-check is a FAIL detail, never an exception out of the
  control or `finish()`; `r+b` writes (a vanished target is a FAIL, never re-created).

`docs/TODO_CONSOLIDATED.md`: the lead's merged copy (sha256 `4d956fa8...45cc2`, checked) with one edit, the item (d)
note at `:164`, which now names s334a, s339a, s340a, s343a, s345a, s347a, s351a, this round, and the owner's choice
(REATTACK_s351a N5). Row B147 and every other row untouched (`diff` against `merged.md`: that one line).

`docs/drafts/gate_u1b_20261211/PROOF_s315a.md`: copied from s347a, not edited.

## Results (in process, CPU only, `CUDA_VISIBLE_DEVICES=""`, scratch `../20261213-185752-s353a.scratch/`; no `--part single`)

**`logs/probes_s353a.py`** (new) → `DONE ALL OK`, rc 0, 14 of 14 (`logs/probes_s353a.log`):

| Arm | Result |
|---|---|
| L1 live A, another pid (host) | A's folder identical (dev, inode, mtime, bytes) across B's control; A [True, True], B [True, True]; B names A's folder |
| L2 live A and B, same pid 1, each in its own `unshare -rpf --mount-proc` | distinct tokens; A untouched; both [True, True]; B names A |
| L3 live A in a pid namespace, B on the host | A untouched; both pass; B names A |
| L4 20 B runs while A stays inside its control (s351a T1's shape) | A untouched; all 20 pass; A passes; nothing left by anyone |
| D1 A SIGKILLed inside its control, then B | A's leftover kept byte-identical; named in the RED gate only, count 1; B passes |
| D2 12 leftovers (old fixed name with a user file, s334a file, symlink out, deep file, 8 token dirs) | all kept, `data/` identical; detail shows 10 and "(12 in all)"; B passes |
| C1 first three tokens clash with a dir, a file, a symlink out | 4th token used; the three untouched; B passes, own entries gone |
| C2 all 8 tokens clash | FAIL gate "8 name clashes", no exception, nothing made or removed |
| S1 static | the only remove calls in the control region are `rmdir`/`unlink` inside `_negctl_remove_own`; no `rmtree`; no reaper name left in the file |
| S2 our file swapped for a foreign same-name file after the restore | foreign file kept; GREEN gate FAIL naming what is left |
| E1a existing path, 300 random trees (s343a R6, seed 343) | 0 of 300 pick differently from main's walk (main chose None in 57) |
| E1b existing path, 60 trees with a sibling (seed 353), whole control main vs new | 0 differ in gate results or target (detail compared with the word "existing", added in s334a, normalised); `data/` byte-identical after in both copies |
| M_PRUNE mutant: reserved entries not pruned | adopts a dead run's planted file: killed |
| M_ID mutant: inode check off | removes the foreign file in S2: killed |

**Reruns of earlier probes, unmodified** (logs `*_rerun_s353a*.log`):
- `crash_s340a.py` SIGINT → `VERDICT OK`. SIGTERM, SIGKILL → `VERDICT BAD`, rc 0: the expected flip. Child 1's
  leftover is no longer reaped; it is kept and named ("left for the owner to delete: ['data/.ch14_land_negctl_<pid>_<token>'] (1 in all)"), and child 2's gates are [True, True] in all three.
- `probes_s340a.py` → rc 1 at P1c: `FileNotFoundError` in the **probe**, which reads the intruder's file at the old
  fixed name `data/.ch14_land_negctl_<pid>`. The control itself gave a FAIL gate, no exception, intruder's file kept.
  P0a, P0b OK; P1 and P1b BAD as expected flips (an old-form entry is now a leftover, named, the control plants under
  a new name and passes; nothing removed).
- `probes_s343a.py` → rc 1 at R1: `AttributeError: _pid_alive` (removed).
- `probes_s351a.py` T1 (in `unshare -rpf --mount-proc`) → `AttributeError: _negctl_dead`; T4 → `_negctl_view`; T5 →
  `_negctl_proc_start`. These test the identity record and reaper, which no longer exist. T1's race needs a removal of
  another run's entry; no such code path exists (S1), and its shape is re-run live as L4.
  T2 and T3 → `HELD`, but **vacuously**: the probe looks for A's entries at the old fixed name and prints
  `None -> None`. Their substance (a live run in another namespace / a pid seen through a foreign `/proc`) is covered by
  L2 and L3. T6 → `HELD` (a namespace inode measurement, independent of the test).

**Name-adapted copies** (`logs/adapt_s353a.py` writes them; it changes only lines that name a removed helper, the old
fixed planted name, or the old cleanup text; behavioural expectations are kept as written):
- `probes_s340a_adapted_s353a.py` → runs to the end (`logs/probes_s340a_adapted_s353a.log`). BAD only on four expected
  flips: P1 "reaped and named", P1b "FAIL gate" (now passes under a new name, foreign file intact, `gone []`), P7
  "leaves A's alone (named)" (wording: the detail now says "left for the owner to delete"; B's gates are [True, False]
  exactly as in `probes_s340a_rerun_s351a.log:73`, because A removes its entries during B's snapshot), P7b "dead A's
  leftover reaped". P1c, P1d (mutant: marker before open and inode check off, deletes the intruder: killed), P2, P4,
  P4f (`finish()` reaches `LAND.wrote_nothing_outside_out`, writes `summary.json`), P6a-c, P7a, P7c, P8, M1-M5, P9b
  all OK.
- `probes_s343a_adapted_s353a.py` → rc 0 (`logs/probes_s343a_adapted_s353a.log`). R1/R1b not applicable (printed).
  R2 FALSE ×3 (no raise), R2d TRUE (left, named, passes), R3 FALSE and R4 FALSE (the symlink and the reserved dir with
  `user_data.csv` are now left whole and named), R4b TRUE (target intact), R5 FALSE and R5r FALSE (a live run's dir is
  not removed), R6 TRUE (0 of 300), R7 TRUE, R8 TRUE (foreign file kept, GREEN red naming it), R9 TRUE (utime failure:
  FAIL gate, own entries removed by the finally).

`python3 scripts/todo_landing_check.py` → `todo landing check: pass against base HEAD`, rc 0
(`logs/todo_landing_check_s353a.log`).

## Limits

- The leftover list cannot tell a dead run's folder from a live one's; both are named "left for the owner to delete".
  An owner deleting by that list while another run is inside its control (a few seconds) would make that run's gates
  FAIL; the test itself never does.
- Leftovers accumulate, one small directory per run killed inside the control (SIGTERM/SIGKILL; SIGINT cleans up).
- If planting fails after the top was made and a foreign file sits in it (P1c), the top and `d/` stay (`rmdir` only)
  and are not named in that FAIL detail; the next run lists them.
- The full suite (`--part single` / `--part compare`) was not run, per the brief. These are plumbing gates for a test
  harness; nothing here measures hit rate against k/1000.
- Not attacked by a second agent yet.

## SHA256SUMS

```
431a546476eb879b7d942d45bee0f0e09ec95b05abc0d3d95f0fd60edc2958fa  tests/test_ch14_diag_land_defaults.py
723b50a3b925c0e5fb0ddb9b7be8ec3e35677e9a40a41b0969c604e24fef9c96  docs/TODO_CONSOLIDATED.md
38d56a97cb87853f1aeba0cf6a52e24020429707f4e9b2c8a7caf1eb84603d05  docs/drafts/gate_u1b_20261211/PROOF_s315a.md
9da225a40144173ed12b74555ac9d8a10b2159a559a0e44781392a48b85226af  docs/drafts/d1_land_defaults_20261213/logs/probes_s353a.py
386eec4e7592f6b24cdfd05fd7a091028033f4ab256836769d15627c57c8e521  docs/drafts/d1_land_defaults_20261213/logs/probes_s353a.log
512aad4d7e42757af0c96c99cd861b27a143ebd59728b25522963d5d8d441161  docs/drafts/d1_land_defaults_20261213/logs/adapt_s353a.py
f32ea5e5a49d26620a512c3ee9095f550502e95bf40bcb19491f8b44b5ab8318  docs/drafts/d1_land_defaults_20261213/logs/probes_s340a_adapted_s353a.py
f0f3d309bf48289c0db74053157d2027c43b2511e69c11c8e9b373304819fbff  docs/drafts/d1_land_defaults_20261213/logs/probes_s340a_adapted_s353a.log
13c68f8d37d5186f9531272efe668e6d6ba41a84b00dc6393589edf5135cb65b  docs/drafts/d1_land_defaults_20261213/logs/probes_s343a_adapted_s353a.py
c1dc7e3675792fb7c048eb25dd5b37d251dc70d6d4805bea4d7bd76344c81a35  docs/drafts/d1_land_defaults_20261213/logs/probes_s343a_adapted_s353a.log
ca9d2d8f48b67e8260ac016cb7b60820ac63a57c6b3684c73f03bfcbfbb83e4f  docs/drafts/d1_land_defaults_20261213/logs/crash_s340a_rerun_s353a_SIGINT.log
b479be21128a136f4eec5c728aec7eabac61f79c4739a76582b2c8ea4a358339  docs/drafts/d1_land_defaults_20261213/logs/crash_s340a_rerun_s353a_SIGKILL.log
fe50f1c32f9db51cc0eceb15f75520bef71ff62f5518cb8b8871ed5b326c3b25  docs/drafts/d1_land_defaults_20261213/logs/crash_s340a_rerun_s353a_SIGTERM.log
cb03a3598b3411b980f19a9244f0ef05d0ef74bcee899e9af811bc916991d3f5  docs/drafts/d1_land_defaults_20261213/logs/probes_s340a_rerun_s353a.log
8b21aa531d091df08155f6fbc33bac5cfa54c00f44be72dbc605ec92f1ab4f39  docs/drafts/d1_land_defaults_20261213/logs/probes_s343a_rerun_s353a.log
d5d92f09ffc9c9a79d93e6a99648199f24a8fa26de39bb885c605ac953576b9e  docs/drafts/d1_land_defaults_20261213/logs/probes_s351a_T1_rerun_s353a.log
a16447f2ff69bbaaa94f75a37747831db3553d97635221cb9b385c4f0e09203b  docs/drafts/d1_land_defaults_20261213/logs/probes_s351a_T2_rerun_s353a.log
039104bd3bda5d0ed8743cc9048ef627bf0c8edc069f83a113834858eabc5408  docs/drafts/d1_land_defaults_20261213/logs/probes_s351a_T3_rerun_s353a.log
e8e7452ae1e7f674d60bb6973306f54db8c7931ed7681cb4b0a045c76a42a460  docs/drafts/d1_land_defaults_20261213/logs/probes_s351a_T4_rerun_s353a.log
848116965d4e092cb519dea379d0e76841b19ba1a1ca07ad56d34a61d10c27e4  docs/drafts/d1_land_defaults_20261213/logs/probes_s351a_T5_rerun_s353a.log
aeb83f6e29aacbd9d191929ee59381290290fe1e7259f3b6680db2aa21b73658  docs/drafts/d1_land_defaults_20261213/logs/probes_s351a_T6_rerun_s353a.log
dc73f7b24f1de1966da04f54d19acecb93ce3c27ac1c136d95a181f76d441cdc  docs/drafts/d1_land_defaults_20261213/logs/todo_landing_check_s353a.log
```
`logs/` is git-ignored (`git check-ignore` confirms). Commands, with `T=tests/test_ch14_diag_land_defaults.py`,
`L=docs/drafts/d1_land_defaults_20261213/logs`, `M=<git show HEAD:$T>`:
- `python3 -B $L/probes_s353a.py $T $M <scratch>/p353`
- `python3 -B $L/crash_s340a.py $T <scratch>/crash_<SIG> <SIG>`; `python3 -B $L/probes_s340a.py $T <scratch>/probes`;
  `python3 -B $L/probes_s343a.py $T $M <scratch>/p343`
- `unshare -rpf --mount-proc python3 -B $L/probes_s351a.py $T <scratch>/t1 T1`; `python3 -B $L/probes_s351a.py $T <scratch>/<arm> <arm>` for T2-T6
- `python3 -B $L/adapt_s353a.py`; `python3 -B $L/probes_s340a_adapted_s353a.py $T <scratch>/probes_ad`;
  `python3 -B $L/probes_s343a_adapted_s353a.py $T $M <scratch>/p343_ad`

No commit.
