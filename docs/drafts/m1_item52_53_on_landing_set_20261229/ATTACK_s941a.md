**BREAK 0 · GAP 1 · NIT 1. The package can go on once the three-line correction in `proposed_s941a.diff` is taken.** Without that correction, the delta closes Beta's R2 Q2 only for the two spellings it names, a missing workspace and an empty one. A workspace that is relative, such as `.`, or a ledger folder that is relative or empty still frees a real-shaped stream, depending on the working directory the program runs from. This is the same underlying defect.

# ATTACK s941a: items 52 + 53, the second short read (3 program lines)

- **Base:** `99976d3`. I checked it first: `git rev-parse --short=7 HEAD` gave `99976d3`.
- **Inputs:** in `~/s941a_inputs`, `sha256sum -c --quiet SHA256SUMS_lead` returned rc 0 with no output, so every file matched.
- **Package:** `package_item52_53.diff`, sum `08f42c740da410c9…` (checked). It applied cleanly with `git apply` to a `git archive HEAD` tree.
- **The "first form" tree:** the same tree with `delta_since_read.diff` reversed, so it is exactly the code s938a read.
- **Proof and scratch folders:** `/tmp/s941a_t/`. It held the trees `new`, `first`, `old`, `fix` and `mut`, the private git index and object folders, and the work folders. It was removed at the end of this job. There are no other folders.

## Prior record

**Searches run**, in the worktree at `99976d3`:
- `grep -rlI -e <pat>` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`.
- The patterns were:
  - `_made_up_stream`
  - `WORKSPACE_PATH_MISMATCH`
  - `relative workspace\|workspace "\."\|isabs`
  - `ITEM52\|items 52`
- Code, in the package tree:
  - the writers of `loop_workspace.json`: `scripts/make_loop_workspace.py:245,330-350`, `scripts/practice/run_practice_loop.py:36-44,277-288,328,356-359` and `scripts/practice/play_once.py:67-74,412-418`;
  - `load_marker` (`scripts/make_loop_workspace.py:139-147`);
  - the loop's own loader (`agents/watcher_loop.py:330-350`);
  - the grader's call (`chapter_13_diagnostics.py:407`).

**Documents found:**
- `docs/exchange/from_beta/X-M1-ITEM52_R1_BETA_REVIEW.md` and `X-M1-ITEM52_R2_BETA_REVIEW.md`. R2 Q2 is about a missing workspace standing for the working directory; R2 Q4 is the EIO on the policy lookup.
- `docs/exchange/to_beta/X-M1-ITEM52_R1_…` and `X-M1-ITEM52_R2_…` (the requests), and `docs/exchange/LEDGER.md`.
- `docs/exchange/DEFERRED.md:82-83`: R1 Q4 and R2 Q2 recorded as deferred limits.
- s938a's report (input) and its NIT 1 and NIT 2. The new KE10 now checks the sum, which closes s938a's NIT 2.
- No document records a relative or `.` workspace, or a relative ledger folder.

**Labels:**
- **GAP 1** (a relative workspace or ledger folder frees a stream depending on the working directory): **NEW** as a spelling. Its class is ALREADY RECORDED as Beta R2 Q2 (`X-M1-ITEM52_R2_BETA_REVIEW.md:66-72`; `DEFERRED.md:83`), and the owner's words for this round ask for that class to be closed at its root.
- **NIT 1** (the two reads of the marker can disagree, and `schema` is not read strictly): **NEW**.
- Q2 and Q4 closure: ALREADY RECORDED as the open questions. This report gives their status.
- The ledger-link alias: ALREADY RECORDED as a known limit. I do not disagree with it.
- Nothing here CHANGES A RULING.

**Not searched:** the host, the ser8 archives, the private repository, project files outside the repository, and `logs/e2e_session/` owner-ruling files.

## The delta read (3 program lines, `chapter_13_diagnostics.py:276-311`)

1. The marker is read a second time, through `load_json_safe(..., pairs=_said_once)`. A name written twice therefore becomes `None`.
2. The workspace must be truthy on that second read.
3. `_made_up_stream` now runs before the `lstat` of `watcher_policies.json`. A declared made-up stream is therefore exempt even when the policy file cannot be looked up.

The first read, `load_marker` (`scripts/make_loop_workspace.py:139-147`), still does the folder comparison: `os.path.realpath(m.get("workspace", "")) == os.path.realpath(root)`. That comparison accepts any relative spelling that resolves, **from the current working directory**, to the folder. The second read checks only that the workspace is truthy. It does not compare it to the folder.

## Q1: can a real stream still be freed? Yes, by a relative spelling (GAP 1)

**Probes:** `probes/probe_s941a.py`, logs `logs/probe_new.log` (package) and `logs/probe_first.log` (first form).
- They run on KE10's made-up late stream: sealed at 09:00:01 against a draw at 09:00:00, with the switch on, using the test's own `fresh`, `_late_stream`, `_draw_cfg` and `grade_due`.
- "Checked" means ERROR_NOT_FROZEN. "Freed" means GRADED_HIT, which is the late seal counted, with no `draw_time_policy` record.

| Marker in the stream folder | Working directory | First form | Package | With `proposed_s941a.diff` |
|---|---|---|---|---|
| no `workspace` | stream folder | freed | checked | checked |
| `"workspace": "."` | stream folder | freed | **freed** | checked |
| `"workspace": "."` | elsewhere | checked | checked | checked |
| `"workspace": "predictions/.."` | stream folder | freed | **freed** | checked |
| `"workspace": "../p_relsib"` (its own name, relative) | a sibling folder | freed | **freed** | checked |
| absolute workspace, `"ledger_dir": "predictions"` | stream folder | freed | **freed** | checked |
| absolute workspace, `"ledger_dir": ""` | `predictions/` | freed | **freed** | checked |
| `ledger_dir` twice / `stream` twice | — | freed | checked | checked |
| `schema` twice (last one good) | — | freed | **freed** (NIT 1) | checked |
| changed between the two reads (2nd names `/elsewhere`) | — | freed | **freed** (NIT 1) | checked |
| changed between the two reads (2nd names `.`) | elsewhere | freed | **freed** (NIT 1) | checked |
| three folders up, naming another ledger | — | checked | checked | checked |
| three folders up, `"workspace": "."` | that folder | not shown: my probe reused the stream the row above had already graded, so the stored grade answered. By reading, the same hole as `.` above, closed by the same correction | | |
| an honest absolute marker written through a link to the folder | — | freed | freed | freed (correct) |

KE10's own new cases also pass in the package: no workspace, empty workspace, `mode` twice and `workspace` twice are checked, and the whole marker is free with EIO on the policy file.

**Why it matters (GAP 1, not BREAK):**
- No writer makes a relative marker. `make_loop_workspace` uses `os.path.abspath` (`:245`). Practice uses `Path(...).absolute()` (`run_practice_loop.py:40`). `play_once` uses `Path.cwd()` (`:70`).
- So freeing a stream needs a hand-written or misplaced partial declaration. That is the same condition Beta rated THEORETICAL for the missing workspace.
- The owner asked this round for the underlying defect to be closed, not its latest symptom. The defect is that the exemption depends on the working directory. The delta closes it for `""` and a missing name, but not for `.`, `x/..`, a relative own name, or a relative or empty `ledger_dir`.
- What goes wrong when it happens: a late seal on a real-shaped stream is counted as a hit, and the record carries no policy (`draw_time_policy` None). That is an untrue grade.

**Smallest correction** (`proposed_s941a.diff`, three lines; tried). Let the strict second read alone decide, using absolute paths only. Require all of these:
- `os.path.isabs` of both `workspace` and `stream.ledger_dir`;
- `os.path.realpath(workspace) == os.path.realpath(root)`;
- `schema == MARKER_SCHEMA`.

This also closes NIT 1, because the read that decides is the read that is checked. `load_marker` stays in place as the first gate.

## Q2: is every honest replay and practice stream still free? Yes, in the package and with the correction

Same probe. The markers were made in the shapes the writers make:
- replay: `<ws>/loop_ledger`-style, with the marker in the stream folder;
- practice: `<ws>/data/practice/<stream>/predictions`, with the marker three up.

Both were sealed late with the switch on.

| Policy file | replay | practice |
|---|---|---|
| on | free | free |
| absent | free | free |
| damaged (`{"grade_draw_time": {"mo`) | free | free |
| `mode` twice | free | free |
| `chmod 000` | free | free |
| EIO on `lstat` | free (the first form **raised**; this is Beta R2 Q4, now closed) | free (the first form raised) |
| EIO on `stat` | free | free |
| the ledger given through a link to the stream folder | free | free |
| the marker itself unreadable (`chmod 000`) | checked (correct: an unreadable declaration says nothing) | checked |

All of these give the same results in `logs/probe_fix.log`, with the correction applied.

`play_once.py` writes its marker with `ledger_dir = str(pointer.parent)`, and the pointer comes from argv and could be relative (`:67,416`). `play_once` never calls the grader (grep for `grade`/`sealed` in that file: none), so the correction cannot stop it.

The two test files also pass with the correction (see Logs).

## Q3: the order for a real stream without any marker. Unchanged

Rows `Q3 |` in `logs/probe_first.log`, `probe_new.log` and `probe_fix.log` cover the policy file in these states: on, off, absent, damaged, `chmod 000`, EIO on `lstat`, and `mode` written twice.
- The states, the sums recorded, the number of grade lines, the error types and the error texts are the same in the first form and the package.
- The texts differ only where my log cuts them at 140 characters. The work-folder names have different lengths, so the cut falls at a different character.
- The marker lookup that now comes first raises nothing for a folder without a marker: `load_marker` → `Refused`, and the loop continues.

## Q4: planted fault

My fault was to drop `pairs=_said_once` from the second read (`logs/planted_fault.diff`), so the marker is read with last-wins.
- **KE10 caught it:** `KE10 BEHAVIOUR [KE10] marker, mode twice: GRADED_HIT`, `GATES 0/1 PASS` (`logs/k3_mut_KE10.log`).
- **G58 did not catch it:** `1 passed` (`logs/lane_a_mut_g58.log`). G58 exercises honest replays only, so this is expected.
- No test catches GAP 1. If the correction is taken, a `.`-workspace case in KE10's marker loop (run from the stream folder, as the test already does with `os.chdir(d)`) would hold it. I made no test change, because the package is not to be changed by this job.

## Findings

**GAP 1: a relative declaration frees a real-shaped stream, depending on the working directory.**
- Where: `chapter_13_diagnostics.py:285-286` (package), with `scripts/make_loop_workspace.py:145`.
- Inputs: `loop_workspace.json` in the stream folder with `"mode": "replay"` and one of these:
  - `"workspace": "."`, or `"predictions/.."`, or the folder's own name relative to the working directory;
  - an absolute workspace with `"ledger_dir": "predictions"` or `""`.
  The program must run from the folder those relative paths resolve to.
- What happens: the late seal is GRADED_HIT, not ERROR_NOT_FROZEN, and there is no policy record.
- Shown by: a run (table above, `logs/probe_new.log`).
- Correction: `proposed_s941a.diff`, tried. The probe then shows 0 BAD. `test_stage_release_k3` gives GATES 17/17, with the same KX0 control text as before. `test_watcher_loop_lane_a` gives 41/41.

**NIT 1: the two reads of the marker can disagree.**
- Where: `chapter_13_diagnostics.py:283-286`.
- What happens: the second read's workspace is not compared to the folder, and `schema` is read last-wins (by `load_marker`) only. So `"schema"` written twice, or a marker rewritten between the reads, is freed.
- Why only a NIT: it needs a concurrent rewrite or a hand-made duplicate.
- Shown by: a run, through a `load_marker` wrapper that rewrites the file after the first read.
- Correction: the same diff closes it.

## Tried and found right
- Everything marked "checked" or "free" as wanted in the tables.
- The Q3 parity.
- KE10's new sum check.
- KX0 is CRASH with `AttributeError: module 'pool_contract_baseline' has no attribute 'key_grade_lines'`, the same text in the package, the fix tree and the tree without the package (`logs/k3_new.log`, `k3_fix.log`, `k3_old_KX0.log`).

## Not tried
- The full loop and the orchestrator as a subprocess. Beyond what `test_watcher_loop_lane_a` covers, I relied on the shared function `stream_draw_times`.
- A real race between the two reads. I simulated it with a wrapper instead.
- The three-folders-up `.` case on a fresh stream (see the Q1 table).
- The known limit, a read error on a link that stands for the ledger folder. I do not disagree with it.
- Every forbidden file, and every test file other than the two named.

**Memory:** every run used `systemd-run --user --scope -p MemoryMax=3G -p MemorySwapMax=0`, one at a time in the foreground. No process was killed.

**Path grep:**
- `tests/test_stage_release_k3.py` has no absolute path into `/home/michael/distributed_prng_analysis`. Its one `daily3.json` hit (`:858`) is inside a made-up temporary folder. `WORK` was set through `K3_SELFTEST_DIR=/tmp/s941a_t/k3_*`.
- `tests/test_watcher_loop_lane_a.py` has two hits, both comments naming attack files under `/home/michael/tfm_worktrees/_read/` (`:1578,1793`). Neither is a path into the repository or a dataset. `WORK` was set through `WL_SELFTEST_DIR=/tmp/s941a_t/wl_*`.
- Both files were therefore run.

**Git:** the test needs `git show 2eb65de:pool_contract.py`. I used `probes/genv.sh` (the `gitenv15.sh` pattern), with my worktree's git folder, a private index and object folder under `/tmp/s941a_t`, and no commit or clone.

## Logs
- Probes: `logs/probe_new.log`, `probe_first.log`, `probe_fix.log`, and `probe_old.log` (the base has no item 52, so its helpers are missing; it is kept for completeness).
- Tests: `logs/k3_new.log`, `k3_fix.log`, `k3_old_KX0.log`, `lane_a_new.log`, `lane_a_fix.log`.
- Planted fault: `logs/k3_mut_KE10.log`, `lane_a_mut_g58.log`, `planted_fault.diff`.
- Probes are in `probes/`. The proposed correction is `proposed_s941a.diff`. The sums are in `SHA256SUMS`.
