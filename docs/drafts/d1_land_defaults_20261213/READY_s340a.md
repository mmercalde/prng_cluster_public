# READY s340a: d1 fix round (land_defaults self-sibling fix), after attack s339a

Base: main `73e0f5d`. Worktree `~/.local/state/api-agents/worktrees/20261213-172605-s340a`. No commit, no push, no pipeline run. CPU only.
Started from s334a's build (three tracked files copied from `20261213-163549-s334a`; their hashes matched `READY_s334a.md` SHA256SUMS before any edit: `2f5962fd…`, `fd1938dc…`, `657594d6…`). `READY_s334a.md`, its `logs/`, `ATTACK_s339a.md` and its `logs/` are copied into this folder.
Owner ruling 2026-12-12 20:04 (quoted from the brief; the ruling file was not opened): "fix tests/test_ch14_diag_land_defaults.py: when no file older than 120 s exists under data/ outside --out, the negative control creates its own sibling (backdated past 120 s), runs, removes it".

## Prior record

**Searches run** (this worktree, s334a files copied in; `/bin/grep`, so .json is not skipped):
- `/bin/grep -ln "negative_control_has_a_sibling\|land_negctl\|NEGCTL" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md` (TB_RULING_REQUEST_* is inside the `TB_RULING_*` glob)
- `/bin/grep -rln "negative_control_has_a_sibling\|land_negctl" docs/exchange docs/drafts`
- `/bin/grep -c "^| B14[67] "` at `HEAD` (`git show HEAD:docs/TODO_CONSOLIDATED.md`), here, and in the s330a worktree `20261212-140054-s330a`

**Documents found that record the subject:**
- `docs/TODO_CONSOLIDATED.md:162` "Reds measured 2026-12-07" item (d): this red in a fresh clone; s334a's dated "fixed, not landed" note in the same cell (updated here, see below).
- `docs/drafts/d1_land_defaults_20261213/READY_s334a.md` (the build) and `ATTACK_s339a.md` (the attack this round answers).
- `docs/drafts/gate_u1b_20261211/PROOF_s315a.md` sections 6 and 9; `docs/exchange/to_beta/X-R22-FINALFIT_R2_ALPHA_REPLY.md`, `docs/TFM_SESSION_HANDOFF_20261206_ADDENDUM_18.md:28`, `docs/drafts/todo_recount_20261207/STATUS_D.md`, `docs/drafts/watcher_b109_20261210/PROOF_s234a.md`, `docs/drafts/proof_20261202/PROOF_STEP23_AND_HASH_20261202.md`, and the item4/grading/hash/step5_b94 READYs and diffs: the same red in earlier proofs (status).
- s330a worktree `docs/TODO_CONSOLIDATED.md`: row **B146** (Step 1 warm start, F4). `HEAD` has no B146/B147; s330a has B146 only.
- No hits in TB_RULING*, PROPOSAL*, CHAPTER*, *_AUDIT.md, BACKLOG, LEADS or the catalog.

**Labels:**
- s339a findings 1-6 (the planting code): ALREADY RECORDED (`ATTACK_s339a.md`); fixed here under the brief.
- Finding 8, 9 (PROOF_s315a note): ALREADY RECORDED (`ATTACK_s339a.md` 8, 9); fixed here. The rewrite brings the note in line with what `TODO_CONSOLIDATED.md:162` (d) and `ADDENDUM_18.md:28` already record.
- Finding 10 (B146 collision): ALREADY RECORDED (`ATTACK_s339a.md` 10; s330a `READY_s330a.md:122-124`); renumbered to B147 here.
- Nothing here CHANGES A RULING.

**Not searched:** the host, ser8 archives, the private repository, project files not in the repository. The owner-ruling file `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` was not opened.

## What changed (`tests/test_ch14_diag_land_defaults.py`, `boundary_negative_control` and helpers, `:233-366`)

- `:234` reserved prefix `NEGCTL_PREFIX = ".ch14_land_negctl_"`.
- `:237` `_negctl_ok`: the sibling predicate, unchanged (not a symlink, regular file, non-empty, older than 120 s), pulled out so both searches use it.
- `:243` `_negctl_sibling(out, own=None)`: same walk order, same `--out` prune, same predicate; in addition it never descends into a reserved-prefix directory (`:249`) and never returns a reserved-prefix file (`:252`), except that `own` (the directory this run planted) is searched.
- `:257` `_negctl_pid`, `:265` `_pid_alive` (`os.kill(pid, 0)`; this run's own pid counts as not alive, because the run has planted nothing yet, so such an entry is a leftover from pid reuse), `:277` `_negctl_reap`: removes reserved-prefix entries directly under `data/` whose pid is not alive (also the s334a form `.ch14_land_negctl_sibling_<pid>.bin`), leaves a live pid's entry alone, and returns notes; errors are noted, not raised.
- `:303` `boundary_negative_control`:
  - `:311` reap first; the notes go into the gate detail (`reap [...]`).
  - Planting (only when the first search finds nothing): `os.mkdir(data/.ch14_land_negctl_<pid>)` (exclusive), `mkdir d`, `open(d/.sibling.bin, "xb")`. Each entry goes into `made` only after its create succeeded (`:318-323`). Depth 2 below `data/`, a dot-file in dot-directories.
  - `:326-328` backdate 240 s, re-search with `own=top`.
  - `:329` any `OSError` while planting: `BOUNDARY.negative_control_has_a_sibling_file` False with the error, return (the `finally` still cleans up).
  - `:334` the re-search must return exactly the planted file, else the same gate False with "the re-search returned X, not the planted Y".
  - `:356` finally: removes only `made`, in reverse (file `unlink`, directory `rmdir`, so a directory holding someone else's file is not removed).
  - `:361-364` the GREEN gate requires every `made` entry gone (`planted entries removed: True []`).
- Existing-sibling case: same file chosen (unless it carries the reserved prefix), same three gates, same checks. Only the detail can gain `reap [...]`.
- No entry added to the file's own mutant list (s339a finding 11): the 13/13 stays comparable.

## s339a findings

| # | s339a finding | status | where | evidence (`logs/probes_s340a.log` unless named) |
|---|---|---|---|---|
| 1 | BREAK: cleanup deletes a file the test did not create | **FIXED** | `:318-323`, `:356-359` | P1c: someone else creates the file between our `mkdir` and `open("xb")` → FAIL gate, their file intact. P1d: the old bug as a mutant (marker before open) deletes it, so P1c tests the fix. P1: s339a's collision (empty file, this pid, s334a name) is now reaped as a leftover and named; the control passes. P1b: planted dir already exists, reap off → `os.mkdir` refuses, FAIL gate, foreign file intact |
| 2 | GAP: OSError while planting crashes `finish()` | **FIXED** | `:329-333` | P2 (`data/` absent): FAIL gate with `FileNotFoundError`, no exception. P4 (`data/` 555): FAIL gate with `PermissionError`. P4f: `finish()` on the read-only `data/` reaches `LAND.wrote_nothing_outside_out` and writes `summary.json` |
| 3 | GAP: hard kill leaves an adopted backdated file | **FIXED** | `:249`, `:252`, `:277-300`, `:311` | `crash_s340a_SIGTERM.log`, `crash_s340a_SIGKILL.log`: leftover `data/.ch14_land_negctl_<pid1>` after the kill; child2 reaps it, names it ("removed leftover … (pid … not alive)"), plants its own, passes; leftover after child2 `[]`. `crash_s340a_SIGINT.log`: nothing left, child2 passes. P7a: a live pid's entry is left alone and named |
| 4 | GAP: depth-0 plant lets a non-recursing snapshot pass | **FIXED** (plant at depth 2) | `:316-323` | P9: M3 (snapshot does not recurse) **killed** on the planted path ("detected []"); P9b: M3 still killed on an existing deep sibling. M1 (no cleanup) killed (GREEN: "planted entries removed: False"), M2 (no backdate) killed (re-search returned None), M4 (no content hash) killed, M5 (snapshot skips dot-files) killed |
| 5 | GAP (low): two copies in one clone leave a permanent leftover | **FIXED** (by 3) | as 3 | P7: B never adopts live A's entry, plants its own, and does not re-create A's entry after A removes it (B's own gates can go red there: two copies in one clone remain unsupported, `ATTACK_s339a.md` 5). P7b: after A dies, the next run reaps A's leftover and names it. P7c: live pid 1's s334a-form file is not adopted, not removed |
| 6 | NIT: re-search not required to return the planted file | **FIXED** | `:334-339` | P8: a top-level file turns qualifying between the two searches → FAIL "the re-search returned data/aaa_late.txt, not the planted data/.ch14_land_negctl_<pid>/d/.sibling.bin"; that file untouched; planted entries removed |
| 7 | NIT: exactly 120 s qualifies in practice | held (harmless, no change asked) | `:240` | P6b passes as before |
| 8 | Doc: PROOF_s315a says "not pre-existing on main" | **FIXED** | `docs/drafts/gate_u1b_20261211/PROOF_s315a.md:244` | Now: "is pre-existing on main in any copy without a file under `data/` older than 120 s outside `--out`; the s315a copies were such copies (section 6: "my cleanup had emptied `data/`")". `:243` kept as written |
| 9 | Doc: "section 4 table" | **FIXED** | `PROOF_s315a.md:244` | "the section 3 table (`:120`)" |
| 10 | B146 collision with s330a | **FIXED**: row is **B147** | `docs/TODO_CONSOLIDATED.md:372` | Only the number changed in the row (word diff against s334a's file: `B146`→`B147`; text otherwise byte-identical). `READY_s334a.md` copy here updated (lines 6, 26, 51). `python3 scripts/todo_landing_check.py` → `todo landing check: pass against base HEAD`, rc 0 (`logs/todo_landing_check_s340a.log`) |
| 11 | Mutant list: right not to add one | held | — | M1-M5 live in `logs/probes_s340a.py` (git-ignored) |

Also `docs/TODO_CONSOLIDATED.md:162` item (d) note: "under `data/`" → "two levels below `data/`", and a pointer to `ATTACK_s339a` / `READY_s340a.md` added.

s334a's `logs/negctl_mutants.py` cannot run unchanged against this version (its M1 text `planted.unlink(missing_ok=True)` no longer exists). Its four rows (fix fresh, fix existing, M1, M2) are P0a, P0b and P9 M1/M2 in `probes_s340a.py`. s339a's `probes_s339a.py`/`crash_s339a.py` look for the s334a file names, so they were ported as `probes_s340a.py`/`crash_s340a.py` with the same scenarios plus P1b-d, P4f, P7a, P8. Probe result: `BAD: []`, `DONE ALL OK` (24 checks).

## Runs

- Probes: `python3 -B logs/probes_s340a.py tests/test_ch14_diag_land_defaults.py <scratch>/probes` and `python3 -B logs/crash_s340a.py … <SIGINT|SIGTERM|SIGKILL>`, in process, torch venv, `TMPDIR=<scratch>/tmp`, scratch `~/.local/state/api-agents/worktrees/20261213-172605-s340a.scratch/`. All three crash logs end `VERDICT OK`.
- `--part single`, once: `git clone --shared` of this worktree checked out at `73e0f5d`, plus this test file, at `<scratch>/lane` (outside the worktree); `data/` absent before the run; `TMPDIR=<scratch>/tmp_run`; `nohup timeout 4500 python3 -u -B tests/test_ch14_diag_land_defaults.py --part single --out data/s340a/out_land_single` (torch venv), 17:29 start.
  **104/104 gates pass; mutants killed 13/13; wall 1290.1 s** (summary.json: failed `[]`). Control lines: target `planted data/.ch14_land_negctl_871482/d/.sibling.bin (no existing sibling)`, RED detected `['data: data/.ch14_land_negctl_871482/d/.sibling.bin changed']`, GREEN `changes after restore []; planted entries removed: True []`. Log `logs/run_single_s340a.log`.
- Leave-nothing (`logs/leave_nothing_s340a.log`): `find lane/data -newer marker -not -path "lane/data/s340a/*"` → only `lane/data` and `lane/data/s340a` (the `--out` mkdir and its root); `find lane/data -name ".ch14_land_negctl_*"` → nothing; `git status --porcelain` → ` M tests/test_ch14_diag_land_defaults.py`, `?? data/` (plus git's symlink-loop warning inside `--out`, `mutants_r2/S06/worker/.gitignore`, as in s334a); `tmp_run` empty.
- Not run: `--part compare`, the second copy (the lead's proof runs both).

## SHA256SUMS

```
be459c91e044c69fd833652315483dd1825341879e2f519e68d48ccc5c55412d  tests/test_ch14_diag_land_defaults.py
2d2be9a743b173e0793eba11d1ef86230dd7eb3c29db91db77235f8fa345c7cd  docs/TODO_CONSOLIDATED.md
38d56a97cb87853f1aeba0cf6a52e24020429707f4e9b2c8a7caf1eb84603d05  docs/drafts/gate_u1b_20261211/PROOF_s315a.md
480bac5bb5c42468a8446874ee1b8ef56081dd582ca53fa7070cb55eed246803  docs/drafts/d1_land_defaults_20261213/ATTACK_s339a.md
5824e12f6069b41e38bdcaeec6c9869aeaebadcc62ebc1f53528ffbb74526be3  docs/drafts/d1_land_defaults_20261213/logs/probes_s340a.py
4c4035c0a66933f35a09d0ddd7c9a33a60199b54e4e61215db07308fec1bf777  docs/drafts/d1_land_defaults_20261213/logs/probes_s340a.log
443de8e78fa17f18288959e6b3753e8ec9ec42850af25de0b7ba092393e69568  docs/drafts/d1_land_defaults_20261213/logs/crash_s340a.py
23e2fe54526d1f065c5bb6f5db4f8c693823b0eedba1ed58ba1fedf48a43f515  docs/drafts/d1_land_defaults_20261213/logs/crash_s340a_SIGINT.log
1eef92d007014c06a2667575be0c7430d6372977e09bb92729e7ca0751298388  docs/drafts/d1_land_defaults_20261213/logs/crash_s340a_SIGTERM.log
cbcd4c3af5e45ea590cb5696fa04dd073ed37c497bd055229c261f6bc706ca7e  docs/drafts/d1_land_defaults_20261213/logs/crash_s340a_SIGKILL.log
073d3f303b866ae12a529f1200af57c38ef6d7364507ddb6601bb9557e2b6aa6  docs/drafts/d1_land_defaults_20261213/logs/run_single_s340a.log
b171e1ab2dd03ad22e7c85bc88f88f4ad84a7c3abd65b50fddc040faff438f5b  docs/drafts/d1_land_defaults_20261213/logs/leave_nothing_s340a.log
e0b7eaf07fca629da237695ea72d5e65dd50e16b08f19954a3231ec95273bb59  docs/drafts/d1_land_defaults_20261213/logs/todo_landing_check_s340a.log
```
`logs/` is git-ignored (checked with `git check-ignore`). The s334a and s339a logs copied here keep their own hashes (their READY / ATTACK).

Landing: the three tracked files above, plus this READY, `READY_s334a.md` (with its s340a note) and `ATTACK_s339a.md`. The scratch folder `…/20261213-172605-s340a.scratch/` can be deleted after landing.
