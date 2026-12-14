# READY s334a: held round d1 (land_defaults self-sibling fix, PROOF_s315a correction, FIFO-hang row)

Base: main `73e0f5d`. Worktree `~/.local/state/api-agents/worktrees/20261213-163549-s334a`. No commit, no push. No pipeline run.
Owner rulings (from `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`, as quoted in the brief): 2026-12-12 20:04 (test fix + same round), 2026-12-12 18:16 / 18:28 (FIFO row), 2026-12-13 16:33 (held rounds d1-d7).

> **s340a note (2026-12-13):** this READY is superseded by `READY_s340a.md` (fix round after attack s339a). The FIFO-hang row is now **B147**; the SHA256SUMS below are s334a's and no longer match the three tracked files.

## Prior record

**Searches run** (worktree at `73e0f5d`; `/bin/grep`, so .json is not skipped):
- `/bin/grep -rln "negative_control_has_a_sibling\|wait_for_partner" docs/ --include=*.md`
- `/bin/grep -ln "land_defaults\|negative_control_has_a_sibling" docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/BACKLOG.md docs/LEADS.md docs/PROJECT_FILE_CATALOG.md` (TB_RULING_REQUEST_* are covered by the `TB_RULING_*` glob)
- `/bin/grep -rln "negative_control_has_a_sibling\|wait_for_partner" docs/exchange`
- `/bin/grep -n "FIFO\|land_defaults" docs/TODO_CONSOLIDATED.md`; B-number scan `/bin/grep -oE "^\| B[0-9]+ " docs/TODO_CONSOLIDATED.md`

**Documents found that already record the subject:**
- `docs/TODO_CONSOLIDATED.md:162`, the "Reds measured 2026-12-07" row, item (d): this red in a fresh clone, OPEN, "Repair ... (d) ... AFTER the Step 1 package lands".
- `docs/exchange/to_beta/X-R22-FINALFIT_R2_ALPHA_REPLY.md:187`: the same red, called pre-existing in a fresh clone.
- `docs/TFM_SESSION_HANDOFF_20261206_ADDENDUM_18.md:28`: the same red, "red on main too, no `data/` in a fresh copy".
- `docs/drafts/watcher_b109_20261210/PROOF_s234a.md:105`, `docs/drafts/gate_u1b_20261211/PROOF_s315a.md` sections 6 and 9: the same red seen in proofs. PROOF_s315a section 9 (`:244`) points to "the land_defaults FIFO-hang row in docs/TODO_CONSOLIDATED.md", but that row did not exist at `73e0f5d`.
- No hits in TB_RULING*, PROPOSAL*, CHAPTER*, *_AUDIT.md, BACKLOG, LEADS or the catalog.

**Labels:**
- Test fix: ALREADY RECORDED (`TODO_CONSOLIDATED.md:162` item (d)). Built now under the owner's 2026-12-12 20:04 ruling. That ruling moves the "after the Step 1 package" timing in the row; the owner made it, so no new ruling is needed.
- PROOF_s315a correction: NEW (it corrects one line of a draft).
- FIFO-hang row B147 (was B146; renumbered by s340a): NEW as a row. The owner approved the text on 12-12 at 18:16 / 18:28, and PROOF_s315a section 9 already refers to it.

**Not searched:** the host, ser8 archives, the private repository, project files outside the repo. The owner-ruling file was not opened; the quotes come from the brief.

## What changed

1. `tests/test_ch14_diag_land_defaults.py`
   - `:233` adds the constant `NEGCTL_MIN_AGE_S = 120`.
   - `:236-246` adds `_negctl_sibling(out)`, the old candidate search pulled out unchanged. It uses the same walk order, prunes `--out` the same way, and requires the same things: not a symlink, a regular file, non-empty, older than 120 s. It returns the first match, which is the old `cands[0]`.
   - `:249-291` changes `boundary_negative_control`:
     - When `_negctl_sibling` finds nothing, the control creates `data/.ch14_land_negctl_sibling_<pid>.bin` (open mode `xb`, so it never overwrites a file). It backdates the file by 240 s with `os.utime` (`:264`) and then looks it up again with the same search (`:265`). A planted file only counts if it qualifies through the real check. The red/green control then runs as before.
     - The whole body is inside a `try/finally` that removes the planted file (`:286`), including on failure.
     - The GREEN gate also requires the planted file to be gone (`:287`, `not left`).
     - When a qualifying sibling already exists, the behaviour is unchanged: same file chosen, same three gates, same checks. Only the gate detail text gains "existing"/"planted".
   - Gate count with a sibling, planted or existing: 104 (was 102 of 103 without one).
   - **Mutants:** the file's mutant list (`:1410` on) covers production code under Step 5. It has no entry for this boundary gate, so none was added there. I ran the two mutants the brief asked for in process instead, using `docs/drafts/d1_land_defaults_20261213/logs/negctl_mutants.py`. It imports the edited test module against a throwaway git repo and calls `boundary_negative_control`. Log: `negctl_mutants.log`.
     - Fix, no sibling: 2 gates, no fails, `data/` the same before and after.
     - Fix, existing old sibling: 2 gates, no fails, sibling kept.
     - **M1 (cleanup removed):** killed. The GREEN gate fails and the file is left behind.
     - **M2 (backdating skipped):** killed. `negative_control_has_a_sibling_file` fails.
2. `docs/drafts/gate_u1b_20261211/PROOF_s315a.md:244` adds a dated correction note (2026-12-13, owner ruling 12-12 20:04) under the wrong line `:243`, which is kept as written.
   - The kept logs `data/s315a/logs/keep/land_single_mainpass/{BASE,NEW}.log:127` say 102/103 gates and mutants 13/13. sha256: BASE `0fd36643…`, NEW `9edb3a25…`, full hashes in the note.
   - The red (`:120` in both) comes from the proof setup (no sibling under `data/`). It is not pre-existing on main.
   - Deviation from the brief: the agent's table row (`:120`) and section 6 (`:173-175`) already say "102 of 103" correctly. Only section 9 `:243` had "99 passed, 1 failed", so the note is there only.
3. `docs/TODO_CONSOLIDATED.md`
   - `:372` adds the new row **B147** (was B146; renumbered by s340a, attack s339a finding 10) (track X; lane -). It carries the approved text verbatim in the item column and the 12-13 lead measurement verbatim in the status column, Counted NONE.
   - `:162` item (d) gets a dated status note: fixed, not landed, with a pointer to this READY.
   - `python3 scripts/todo_landing_check.py` → `todo landing check: pass against base HEAD` (rc 0; `logs/todo_landing_check.log`).

## Runs (`--part single` only; `--part compare` not run)

The two runs ran side by side, each in its own `git clone --shared` of `73e0f5d` plus the edited test file. The clones were outside the worktree (`…/20261213-163549-s334a.scratch/lane_{a,b}`), with `TMPDIR=…scratch/tmp_{a,b}`. Command: `nohup timeout 4500 python3 -u -B tests/test_ch14_diag_land_defaults.py --part single --out data/s334a_<L>/out_land_single` (torch venv).

| run | setup | result | log (sha256) |
|---|---|---|---|
| (a) | `data/` absent before the run: no file older than 120 s | **104/104 gates, mutants 13/13, rc 0**, 1,393.7 s. Target `planted data/.ch14_land_negctl_sibling_599612.bin`, RED detected, GREEN restored, "planted sibling removed: True" | `logs/run_a.log` (`1836043051f37ff83d1fadf8725bdd5555a48f88974ca220e9a71139c6a16a41`) |
| (b) | planted `data/planted_sibling/old.txt`, mtime 2026-12-13 10:00, sha256 `0e9ede74…f8fe2` | **104/104 gates, mutants 13/13, rc 0**, 1,405.8 s. Target `existing data/planted_sibling/old.txt` (unchanged path) | `logs/run_b.log` (`477b142e7a9fad17ad87341c0faf27f2694166905252fcfdf45039319d10e631`) |

Logs are in `docs/drafts/d1_land_defaults_20261213/logs/`, which is git-ignored by the `logs/` pattern (kept on disk; hashes above and below).

## Leave-nothing check

A marker was touched just before each launch. Command: `find lane_<L>/data -newer marker_<L> -not -path "lane_<L>/data/s334a_<L>/*"`.
- Lane a: `lane_a/data` and `lane_a/data/s334a_a`. These are the directory the test's `--out` mkdir creates and its `--out` root. No other files.
- Lane b: `lane_b/data` and `lane_b/data/s334a_b`. Same as lane a.
- `find … -name ".ch14_land_negctl_sibling_*"`: nothing in either lane.
- Lane b's planted sibling is still there after the run: sha256 `0e9ede7416c0667f909651376557adede50975071c2b38077b014185b16f8fe2`, the same as before; mtime `2026-12-13 10:00:00`, the same; 38 bytes.
- `git status --porcelain` in each lane: only ` M tests/test_ch14_diag_land_defaults.py` and `?? data/`. Lane a also printed a git warning about a symlink loop inside `--out` (`data/s334a_a/out_land_single/mutants_r2/S06/worker/.gitignore`). That is inside `--out`, so it is not a leak.
- `tmp_a`, `tmp_b`: empty.

## SHA256SUMS (changed files)

```
2f5962fd8606528ee3e7a99edd355f691c345626581a927ba8fb4016935f3dcc  tests/test_ch14_diag_land_defaults.py
fd1938dc1ee8ca3f325f6e3beacc7b745322bd1e59b520c186d25cbc9b48fc45  docs/TODO_CONSOLIDATED.md
657594d651b212ae2bc82099c10a8bbc980d3ebe9fbca199880480ce13d05441  docs/drafts/gate_u1b_20261211/PROOF_s315a.md
3800ce5d3ba949d295cb146daa42266de9e250fb31c2359060eaaed5e05fc394  docs/drafts/d1_land_defaults_20261213/logs/negctl_mutants.log
737557497d4ef678819a75f942829f5a4b3d30dfebf99f4bef65534208672222  docs/drafts/d1_land_defaults_20261213/logs/negctl_mutants.py
1836043051f37ff83d1fadf8725bdd5555a48f88974ca220e9a71139c6a16a41  docs/drafts/d1_land_defaults_20261213/logs/run_a.log
477b142e7a9fad17ad87341c0faf27f2694166905252fcfdf45039319d10e631  docs/drafts/d1_land_defaults_20261213/logs/run_b.log
e0b7eaf07fca629da237695ea72d5e65dd50e16b08f19954a3231ec95273bb59  docs/drafts/d1_land_defaults_20261213/logs/todo_landing_check.log
```

Landing: the three tracked files above, plus this READY. The scratch clones in `…/20261213-163549-s334a.scratch/` can be deleted after landing.
