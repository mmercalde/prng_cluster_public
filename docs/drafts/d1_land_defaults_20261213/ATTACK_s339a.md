# ATTACK s339a: held round d1 (land_defaults self-sibling fix, s334a), by an agent that did not write it

Base: main `73e0f5d`. Worktree `~/.local/state/api-agents/worktrees/20261213-171104-s339a`. No commit, no push, no pipeline run, CPU only. The full `--part single` was not run (it is the lead's proof).
Build attacked: s334a worktree `~/.local/state/api-agents/worktrees/20261213-163549-s334a`, `READY_s334a.md`.

## Prior record

**Searches run** (this worktree with the three s334a files copied in; `/bin/grep`, so .json is not skipped):
- `/bin/grep -ln "negative_control_has_a_sibling\|land_negctl\|NEGCTL" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md` (TB_RULING_REQUEST_* is inside the TB_RULING_* glob)
- `/bin/grep -rln "negative_control_has_a_sibling\|land_negctl\|wait_for_partner" docs/exchange docs/drafts`
- `/bin/grep -c "^| B146 " docs/TODO_CONSOLIDATED.md`; `/bin/grep -n "^| B14[4-9] "` in this worktree, at `HEAD` (`git show HEAD:docs/TODO_CONSOLIDATED.md`) and in the s330a worktree
- `/bin/grep -rn "s330a\|F4" ~/tfm_worktrees/_briefs/2026121[23]/` (landing order of s330a against d1)

**Documents found that record the subject:**
- `docs/TODO_CONSOLIDATED.md:162`, "Reds measured 2026-12-07", item (d): this red "in a fresh clone, which has no existing file under `data/` outside `--out`"; s334a adds its dated "fixed, not landed" note to the same cell.
- `docs/TFM_SESSION_HANDOFF_20261206_ADDENDUM_18.md:28`: "red on main too, no `data/` in a fresh copy".
- `docs/exchange/to_beta/X-R22-FINALFIT_R2_ALPHA_REPLY.md`, `docs/drafts/watcher_b109_20261210/PROOF_s234a.md`, `docs/drafts/todo_recount_20261207/STATUS_D.md`, `docs/drafts/proof_20261202/PROOF_STEP23_AND_HASH_20261202.md` and the item4/grading/hash/step5_b94 READYs and diffs: the same red seen in earlier proofs (status, not findings).
- `docs/drafts/gate_u1b_20261211/PROOF_s315a.md` sections 6 (`:173-175`) and 9 (`:243-245`).
- s330a worktree `20261212-140054-s330a`: `docs/TODO_CONSOLIDATED.md:368` row **B146** (Step 1 warm start, F4), `READY_s330a.md:55, :88, :122-124`, `package_s330a.diff`.
- Briefs for 12-12/12-13: no landing order between s330a and d1 found.
- No hits in TB_RULING*, PROPOSAL*, CHAPTER*, *_AUDIT.md, BACKLOG, LEADS or the catalog.

**Labels:**
- Findings 1-5 below (behaviour of the new planting code): NEW (the code is new in s334a).
- Finding 8 (PROOF_s315a note says "not pre-existing on main"): NEW; it contradicts what `TODO_CONSOLIDATED.md:162` (d) and `ADDENDUM_18.md:28` ALREADY RECORD.
- Finding 10 (B146 collision): NEW as a finding; s330a's READY `:122-124` ALREADY RECORDS that a collision is possible and that "the lead renumbers at landing".
- Nothing here CHANGES A RULING.

**Not searched:** the host, ser8 archives, the private repository, project files not in the repository. The owner-ruling file `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` was not opened; the 12-12 20:04 ruling is quoted from my brief.

## Hash check

The three tracked files copied from s334a into this worktree match `READY_s334a.md` SHA256SUMS:
```
2f5962fd8606528ee3e7a99edd355f691c345626581a927ba8fb4016935f3dcc  tests/test_ch14_diag_land_defaults.py
fd1938dc1ee8ca3f325f6e3beacc7b745322bd1e59b520c186d25cbc9b48fc45  docs/TODO_CONSOLIDATED.md
657594d651b212ae2bc82099c10a8bbc980d3ebe9fbca199880480ce13d05441  docs/drafts/gate_u1b_20261211/PROOF_s315a.md
```
`python3 scripts/todo_landing_check.py` here: `todo landing check: pass against base HEAD`.

## How it was probed

`logs/probes_s339a.py` and `logs/crash_s339a.py` (this folder; git-ignored by `logs/`), same route as s334a's `negctl_mutants.py`: load the edited test module (optionally with a text-replacement mutant) from a scratch copy, point `REPO` at a throwaway `git init` repo with `--out` at `data/lane/out`, set `USER_CACHE_DIRS = []`, call `boundary_negative_control(out)`. The crash probe runs that in a child, makes the first `boundary_snapshot` sleep (that is after planting and backdating, before the `finally`), sends the signal, then runs a second child in the same repo. Scratch: `~/.local/state/api-agents/worktrees/20261213-171104-s339a.scratch/` (TMPDIR was unset; `TMPDIR` set to `<scratch>/tmp`).

```
a4dd5a1de7e1f186c81f49ef44e42a3690a9df312bc987183bc50aa559a6da69  logs/probes_s339a.py
6117bca8a20e8ed4b3c2194f37355b76288192996eaceefbd2b0e3ea33850749  logs/crash_s339a.py
a01df4558d70dd284dc0412913ffef83e86eeb26e5219730e76499d24a3a0040  logs/probes.log
48be07eeeb843ac67c413b5b384ee1a759a10338fd2f88b2a8b81497349ea8ad  logs/crash_SIGINT.log
4ebff77dd8f16088e70089a74d754be17fefd493fc78f1aca1ebded4963efe67  logs/crash_SIGTERM.log
7895721a07bddb8492318dde4f5f9d3e901b4a81bd761a8a8c3a451d12840240  logs/crash_SIGKILL.log
```

## Findings

### 1. BREAK: on a name collision the `finally` deletes a file the test did not create
`tests/test_ch14_diag_land_defaults.py:258-259` sets `planted` **before** the `open(planted, "xb")` at `:261`; the `finally` at `:284-286` unlinks `planted` whenever it is not None. When `open(..., "xb")` raises `FileExistsError`, the pre-existing file of that name is deleted. The "never clobber an existing file" comment (`:261`) holds for the open and is undone by the cleanup.
Probe P1: an empty file (so the first search skips it) named `.ch14_land_negctl_sibling_<pid>.bin` under `data/`:
```
== P1 planted name collides with an existing (empty) file: gates []; EXC FileExistsError: [Errno 17] File exists: '.../p/p1/data/.ch14_land_negctl_sibling_755754.bin'; new [] gone ['data/.ch14_land_negctl_sibling_755754.bin']
```
Reach: needs a file of that exact name that does not qualify (empty, younger than 120 s, or a symlink, which `xb` also refuses) and the same pid. The realistic source is a leftover from a run killed between `open` and `utime`/`write` (finding 3) plus pid reuse: rare, but it is a write outside `--out` by the suite whose job is to prove it writes nothing outside `--out`. Fix: set the cleanup variable only after `open` returns (e.g. `created = True` inside the `with`), and unlink only if created.

### 2. GAP: any OSError while planting crashes `finish()` instead of recording a FAIL gate
`:261` is not guarded. Old code turned "no sibling" into `gate(..., False)` and carried on; new code raises out of `boundary_negative_control`, out of `finish()` (`:1542`), so the later gates (`LAND.no_existing_dir_outside_out_changed`, `LAND.wrote_nothing_outside_out`) never run and `summary.json` is not written (`:1566`).
```
== P2 data/ absent: gates []; EXC FileNotFoundError: [Errno 2] No such file or directory: '.../p2/data/.ch14_land_negctl_sibling_755754.bin'
== P4 data/ read-only (mode 555), data/lane writable: gates []; EXC PermissionError: [Errno 13] Permission denied: '.../p4/data/.ch14_land_negctl_sibling_755754.bin'
```
Reach: P4 is reachable from `main()` (the `--out` check at `:1321` and `out.mkdir(parents=True, exist_ok=True)` at `:1325` accept an existing writable parent under a read-only `data/`). P2 is not reachable from `main()` (it creates `data/` through `--out`) unless `data/` vanishes mid-run. P1 also lands here. Fix: catch `OSError` around the plant and record `negative_control_has_a_sibling_file` False with the error.

### 3. GAP: a hard kill leaves a backdated file that every later run adopts as "existing" and never removes
KeyboardInterrupt is clean (the `finally` runs). SIGTERM and SIGKILL are not (no handler in the file):
```
### SIGINT   child1 rc -2  leftover after SIGINT []                       child2 planted its own, removed: True; leftover after child2 []
### SIGTERM  child1 rc -15 leftover after SIGTERM [('.ch14_land_negctl_sibling_756561.bin', 240)]
             child2 rc 0  target existing data/.ch14_land_negctl_sibling_756561.bin ... leftover after child2 ['.ch14_land_negctl_sibling_756561.bin']
### SIGKILL  child1 rc -9  leftover after SIGKILL [('.ch14_land_negctl_sibling_756632.bin', 240)]
             child2 rc 0  target existing data/.ch14_land_negctl_sibling_756632.bin ... leftover after child2 ['.ch14_land_negctl_sibling_756632.bin']
```
The leftover is already older than 120 s (backdated by 240 s at `:263-264`), so the very next run picks it in the first search, labels it "existing", passes, and keeps it. It is git-ignored (`.gitignore:102 *.bin`, checked with `git check-ignore -v`), so it is invisible in `git status`. Proof lanes run under `timeout` (SIGTERM). The control lasts seconds at the end of a 25-min run, so a hit needs bad timing; the cost is a stray file, not a wrong gate. If the kill falls between `open` and `utime` (or before `write`), the leftover is young (or empty) and is skipped; it can then become finding 1's collision on pid reuse. Fix options: exclude `.ch14_land_negctl_sibling_*.bin` from `_negctl_sibling` and remove any whose pid is not alive (report it in the gate detail), or a SIGTERM handler that raises.

### 4. GAP (weakens the check in the fresh-clone case): the planted file sits at depth 0, so a snapshot that does not recurse passes
The planted file is directly under `data/` (`:258`). Mutant M3 makes `boundary_snapshot` (`:186-187`) stop recursing (`dirs[:] = []`, own files only). M3 survives the planted control, dies with an existing deep sibling, and misses a real leak next to `--out`:
```
== P9a M3 (snapshot does not recurse) - fresh clone, planted path: gates [(True, ...RED...), (True, ...GREEN... planted sibling removed: True)]
== P9b M3 (snapshot does not recurse) - existing deep sibling: [FAIL] ... turns the gate RED target existing data/older_run/logs/x.log; detected []
== P9c M3 finish-gate diff on a real leak to data/lane/leak.txt: []
== P9d fix finish-gate diff on the same leak: ['data: data/lane/leak.txt new']
```
So in a fresh clone (the case this fix exists for) a broken walk now gives 104/104, where before the suite was red for another reason. The planted path is otherwise strict: M4 (no content hash, size+mtime only) and M5 (snapshot skips dot-files) are both killed (P9e, P9f: RED gate FAIL, "detected []"). Fix: plant inside a subdirectory outside `--out` (e.g. `data/.ch14_land_negctl_<pid>/d/sibling.bin`, removed with its directories in the `finally`), or plant one at depth 0 and one at depth ≥ 2 and require both detected.

### 5. GAP (low): two copies in the same clone can leave a permanent leftover
Copy B's first search finds copy A's planted file (already backdated) and treats it as "existing". If A's `finally` unlinks it while B is between overwrite and restore, B's restore (`t.write_bytes(orig)` at `:280`) re-creates it, with A's backdated mtime, and nobody removes it. B still passes both gates (its RED fired on A's unlink: "detected [... gone]").
```
== P7 copy B in the same clone during copy A's control: ... detected ['data: data/.ch14_land_negctl_sibling_99999.bin gone'] ... GREEN ... changes after restore []
   A's file after both finished: True age_s 240
== P7b next run in that clone: target existing data/.ch14_land_negctl_sibling_99999.bin ... leftover still there after next run: True
```
Two copies in one clone are already unsupported: each copy's `--out` lies inside the other's watched `data/`, so `BOUNDARY.nothing_outside_out_changed` reds anyway (by reading `:186`). Two clones are independent (`REPO` comes from `__file__`, `:59`; each clone has its own `data/`). Recorded for completeness; finding 3's fix (skip and reap own-prefix files) also covers it.

### 6. NIT: the re-search after planting is not required to return the planted file
`:265` takes whatever `_negctl_sibling` returns first. Normally that is the planted file (root files are checked before subdirectories, and its name starts with `.`). If another file under `data/` turns 120 s old between the two searches, or a concurrent copy's planted file sorts first (P7c: `.ch14_land_negctl_sibling_1.bin` picked over the own pid), the control overwrites (and restores) a file it did not plant, and the detail text at `:271` says "planted <that file>". Add `t == planted` to the check when planting.

### 7. NIT: "exactly 120 s old" qualifies in practice
The test is strict (`> NEGCTL_MIN_AGE_S`, `:244`), but time passes between write and check, so a sibling stamped `now-120` is chosen (P6b: `target existing data/c_exact120`). 119 s is skipped (P6c: planted). Harmless; noted because the brief asked.

### 8. GAP (doc): the PROOF_s315a note says the red "is not pre-existing on main"
`docs/drafts/gate_u1b_20261211/PROOF_s315a.md:244`: "The one red ... is not pre-existing on main. It comes from the proof setup". Main tracks nothing under `data/` (`git ls-files data | wc -l` = 0), so every fresh clone of main has no sibling and reds; that is what `TODO_CONSOLIDATED.md:162` item (d) records ("red in a fresh clone") and `ADDENDUM_18.md:28` ("red on main too, no `data/` in a fresh copy"), and the same package keeps item (d) as is. The original line's "pre-existing" label is right; its counts are wrong. Suggested wording: "pre-existing on main in any copy without a file under `data/` older than 120 s outside `--out`; the s315a copies were such copies (section 6: 'my cleanup had emptied `data/`')".
Everything else in the note checks out against the kept logs:
```
0fd3664300dea2eb0d5c676330f6e223337e96784e0713d07350d991391f26f4  .../20261212-085247-s315a/data/s315a/logs/keep/land_single_mainpass/BASE.log
9edb3a25c6fdf55a0abd52b48a41812f0560ce4292ebef7eeeadaa431d20c24c  .../NEW.log
BASE :120 [FAIL] BOUNDARY.negative_control_has_a_sibling_file no existing file under data/ outside --out
BASE :127 102/103 gates pass; mutants killed 13/13; wall 7385.7 s
NEW  :120 [FAIL] BOUNDARY.negative_control_has_a_sibling_file no existing file under data/ outside --out
NEW  :127 102/103 gates pass; mutants killed 13/13; wall 7386.6 s
(one [FAIL] line in each log)
```
The section 6 quote (`:175`, "my cleanup had emptied `data/`") is verbatim. The original line `:243` is kept as written.

### 9. NIT (doc): "the section 4 table above" does not exist
`PROOF_s315a.md:244`. The file has no section 4. The table row that gives 102 of 103 (`:120`) is under `## 3. How the runs were done` (`:63`). Say "the section 3 table (`:120`)".

### 10. B146 numbering: both unlanded packages create a row B146; s334a must renumber (to B147)
- s334a: `docs/TODO_CONSOLIDATED.md:372` `| B146 / land_defaults --part compare, FIFO hang ...`.
- s330a (worktree `20261212-140054-s330a`, base `e8a4953`, an ancestor of `73e0f5d`, 6 commits behind): its `docs/TODO_CONSOLIDATED.md:368` `| B146 / Step 1 warm start, a pin pair no sieve can run, switch off (attack s320a F4; ...)`, also referenced in `READY_s330a.md:55, :88, :122-124` and `package_s330a.diff`.
- Main `73e0f5d` ends at B145; no landing order between the two was found in the briefs.
- **s334a renumbers.** s330a took B146 first (12-12, documented in its READY), and its number is baked into `package_s330a.diff` and its SHA256SUMS. s334a's B146 appears only in its own row and `READY_s334a.md`; no other file refers to the FIFO row by number (`PROOF_s315a.md:245` says "the land_defaults FIFO-hang row" without a number). B147 is free in both trees. Renumbering changes the `docs/TODO_CONSOLIDATED.md` sha256 in `READY_s334a.md`.
- Text check: the brief's approved FIFO text (678 chars, `_briefs/20261213/s334a.md:14`, between the opening quote and `" 12-13 addition`) and the 12-13 addition (205 chars) are both byte-for-byte substrings of the B146 row (checked in Python, `in` on the row string). Verbatim: holds.

### 11. Mutant list: right not to add a mutant to the file's own list
The `MUTANT` gates (`:1026, :1045, :1159, :1161, :1202, :1227, :1247, :1379, :1497, :1527`) are counted into `mutants_killed`/`mutants` (`:1560-1561`) and mutate Step 5 production code or its paths; the proofs compare that "13/13" across BASE and NEW. The negative control's RED gate is itself the mutant of the boundary gate. Adding MUTANT entries for the test's own helper would move the 13 that every earlier proof records. NIT only: s334a's M1/M2 (and this attack's M3-M5) live in git-ignored `logs/` folders, so they are not rerunnable from the repo; finding 4's M3 is the one worth keeping somewhere, as a check on the planted path.

## What holds

- Normal exit, any exception raised inside the outer `try`, and KeyboardInterrupt (SIGINT) all remove the planted file (P6a/P6c "planted sibling removed: True"; crash_SIGINT leftover `[]`).
- `open(..., "xb")` never overwrites content and does not follow a dangling symlink (O_EXCL) (P1: the open refused; the damage is the cleanup, finding 1).
- The existing-sibling path is unchanged: same walk order, same prune, same filters (diff of `_negctl_sibling` against the old loop body), same file chosen (P6b), same gates.
- Symlink and empty siblings are skipped and left alone; the symlink's target outside `data/` is untouched (P6a: "outside target unchanged: True"). A 119-s sibling is skipped (P6c).
- `data/` a symlink, `--out` equal to `data/` or a parent of `data/`: refused before any work by `main()` `:1319-1322` (by reading: `--out` is `resolve()`d and must start with `<REPO>/data/`; a symlinked `data/` resolves outside that prefix). Not reachable in the control.
- The planted path is not vacuous for content and naming: M2 (no backdate, s334a log), M4 (no content hash) and M5 (dot-files skipped) are killed. M1 (no cleanup) is killed by the `not left` term at `:290` (`left` computed at `:287`).
- The finish-time boundary gate (`:1538-1541`) runs before the control and is unchanged; the planted file is created and removed after it.
- Two clones side by side: independent (`REPO` from `__file__`, own `data/`).

No commit. Nothing outside this worktree, its `.scratch` folder and this folder's `logs/` was written.
