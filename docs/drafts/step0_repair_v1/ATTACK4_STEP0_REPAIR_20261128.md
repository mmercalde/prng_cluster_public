# ATTACK 4: Step 0 (TRSE) repair, fix pass 3 (after Beta R2)

Team Alpha attack agent, 2026-11-28. I wrote none of this code. Worktree
`/mnt/scratch/tfm_worktrees/sub/20261128-161827-s6j_step0attack4` (5c0e8d2 plus the fix-3 set). **Nothing committed
or pushed. No pipeline, WATCHER or real Step 0/Step 1 run on the main tree. No relay run. No GPU
(`CUDA_VISIBLE_DEVICES=""` on every python command). No rigs, no ssh.** The main tree was only read. Its
`trse_context.json`, `daily3.json` and `daily3_current.json` sha256 were the same before and after
(`data/attack4/main_before.txt`, `main_after.txt`; `c5c5d6e1…`, `51364816…`, `ef327526…`); `optuna_studies/` still
holds 125 files, none new. The main tree root and `.git` mtimes moved at 16:24 because another session's Beta relay
(`logs/beta_relay/X-LOOP-OVERVIEW_R1.log`) was running; not this session. No draw values were printed.

## Prior record

### Searches run (main tree, read only)

`SCOPE="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/"`

- S1 `/bin/grep -rIlE 'context_lock|context lock|undo-interrupted|undo_interrupted|resolve_step0_invocation|Step0InvocationError|pointer_identity' $SCOPE`: no hits.
- S2 `/bin/grep -rIlE 'X-STEP0-TRSE-REPAIR' $SCOPE logs/e2e_session`: R1/R2 request, reply and reviews,
  `docs/exchange/DEFERRED.md:28`, `docs/exchange/LEDGER.md:85-86`, and `from_beta/X-LOOP-OVERVIEW_R1_BETA_REVIEW.md:17-25`
  (read: a `git status` listing only, no decision).
- S3 `/bin/grep -rInE 'history.not_landed|FileExistsError|step0_landing_refresh' $SCOPE`: Beta R2 `:67,71,73`, R1 request
  `:16,34`, and `X-LL7-LL8_R1_BETA_REVIEW.md:73` (another subject; read, not related).
- S4 `ls docs/exchange/from_beta docs/exchange/to_beta | grep -i step0`: the four files above.
- Reused: the Prior record of `READY_STEP0_FIX3_20261128.md` and the N-lists of ATTACK 1-3 (in this landing set).
- Read: CLAUDE.md; `READY_STEP0_FIX3_20261128.md`; `RUNBOOK_STEP0_LANDING_REFRESH_20261128.md`; Beta R2 review in full;
  main `logs/e2e_session/OWNER_RULING_step0_build_20261128.txt` (items 1-5); ATTACK 1-3 note lists.

### Documents that decide or record this subject

| Doc | Where | What |
|---|---|---|
| owner ruling | `OWNER_RULING_step0_build_20261128.txt` 1-5 | design as written; four-field landing refresh |
| Beta R2 | F2-F5, Q4, Q5 | the items fix pass 3 targets |
| `DEFERRED.md` | `:28` | R2 Q4 deferred THEORETICAL |
| ATTACK 1 | N1-N5 | N4 (no four-field rule after landing), N5 (force) recorded |
| ATTACK 3 | N1-N6 | N2 (rerun message), N4 (busy check), N5 (no-freeze path) recorded |
| READY FIX3 | Notes 1-3 | success check reads the manifest file; generic path raises on a bad pointer |

### Labels

| Item | Label |
|---|---|
| Breaks | none |
| A1 a SIGKILL inside the stop path's undo leaves `--undo-interrupted` failing with a traceback | NEW (note) |
| A2 rerun after a kill-after-swap points at `--undo-interrupted`, which then refuses | NEW (note); the state itself ALREADY RECORDED (runbook "Interrupted run" table row 4) |
| A3 a stop at the "no history file yet" check names an evidence folder that is never made | NEW (note, cosmetic) |
| A4 `output: ""` / `null` override: check reads the manifest file, argv has no `--output` | NEW (note); base merge behaviour |
| A5 explicit dataset whose basename is `daily3.json` is mapped to the frozen version | ALREADY RECORDED (P0.5 alias mapping, `p05_resolve_dataset_path` docstring) |
| A6 a Step 0 waiting on the context lock replaces the landed file after the landing | ALREADY RECORDED (ATTACK 1 N4; ATTACK 3 N4 busy check) |
| Anything that changes a ruling | none |

### Not searched

The host outside `/home/michael/tfm_worktrees`, `/mnt/scratch` and the main tree; ser8 archives; the private
repository; project files not in the repository; chat with the owner. The design
`/home/michael/tfm_worktrees/_review/step0_design_v1.md` was not reread in full (422 lines; the READY reports cite it).

## Set-up

Copied all 12 changed/new paths from `S=/home/michael/tfm_worktrees/sub/20261128-152946-s6i_step0fix3` (`git -C $S status
--porcelain`), with `cp -p`, minus `data/`. **45/45 sha256 = the READY FIX3 landing list**
(`data/attack4/landing_list_sha256.txt`, `copyin_check.txt`); the READY report itself is byte-identical to `S`.
Scratch trees outside the repo: `/mnt/scratch/tfm_worktrees/sub/s6j_scratch/` (`base_tree` = this worktree plus copies of
the live `trse_context.json`, `daily3.json`, `daily3_current.json` and the version file
`daily3-20260801T145551443433Z-513648160d35.json`; one copy per test). It can be deleted. Drivers kept as text:
`data/attack4/killer.pyt.txt`, `probe_watch.pyt.txt`; outputs `data/attack4/runs/`. No `.py` under `data/`.

## Suite

`tests/test_step0_trse_repair.py`, once, torch venv, CPU only: **44/44 passed, `COMPLETION SENTINEL: PASS`, exit 0**
(`data/attack4/suite_run.txt`, sha256 `5748d489…`). HYGIENE (repo and main tree unchanged) PASS.

## Breaks

**NONE** under the owner's four classes.

## What was tried, by class

### Class 1 (live context / history: replace, corrupt, truncate, lose, duplicate)

| Test (live copies) | Result |
|---|---|
| Landing end to end (L1) | exit 0; 20 carried, kept 20; four fields MATCH; `RESULT: DONE`; 36 OK lines (`runs/L1_run1.txt`) |
| Rerun after DONE | exit 1 at `no history file yet`, names the last run as DONE; live and history untouched (`L1_run2.txt`) |
| SIGKILL right after the carry (K1) | live = before, history 20; rerun names the killed run and the command; `--undo-interrupted` exit 0, `UNDONE`; plain rerun exit 0, 20 kept (`K1_a..d.txt`) |
| SIGKILL right after `os.replace` | live = candidate, history 20 kept; `--undo-interrupted` refuses (live ≠ before), nothing moved (`K_after_swap_*.txt`) |
| Pointer moves before the swap | exit 1 at the recheck (`scripts/step0_landing_refresh.py:609`), live byte-identical, history to evidence; rerun exit 0 (`K_ptr_move_*.txt`) |
| SIGKILL inside the stop path's undo, after the copy, before the unlink | live = before; history 20 in the tree **and** an identical `history.not_landed.json` in evidence; no loss (see A1) |
| Three Step 0 runs at once on the old live context (C2) | one carried 20, two found them carried; history 20 entries, 20 keys, each equal to its old entry plus the tag; context has no `confirmed_windows`; no temp files left |

Step 0 holds the context lock from carry through replace (`trse_step0.py:907-919`); the landing takes it before it
reads anything (`scripts/step0_landing_refresh.py:470`) and drops it last (`:696`). The two lock files are distinct
(`trse_context_io.py:362-375` vs the history lock) and both are git-ignored (`.gitignore` diff; `git check-ignore`
checked). Step 1's write-back (`window_optimizer.py` diff, carry then append under the history lock) cannot make the
landing's undo take a Step 1 entry out: the undo moves the file only when every entry is a carried legacy entry
(`undo_this_run`).

### Class 2 (Rule A decision and Step 1 bounds vs 5c0e8d2)

Bayesian reader, the suite's own `BAYES_CHILD`, on the real files (`runs/` not kept for this table; commands in the
session, outputs above):

| Code | Context | Freeze | Bounds |
|---|---|---|---|
| 5c0e8d2 | old live | none | [6, 32] Rule A ACTIVE |
| 5c0e8d2 | old live | version V | [6, 32] |
| fix 3 | landed | version V (gate) | [6, 32] Rule A ACTIVE |
| fix 3 | landed | none | [6, 32], "identity not checked" |
| fix 3 | old live (no identity) | version V | [6, 50], refused NO_IDENTITY (intended) |

Same decision and bounds for a matching context. Rule A reads only `regime_type`, `regime_type_confidence`,
`regime_stable` (`window_optimizer_bayesian.py:658-660`), all three equal after the landing. The no-freeze path
applying Rule A unchecked is ALREADY RECORDED (ATTACK 3 N5; same as 5c0e8d2).

### Class 3 (WATCHER: wrong Step 0 command, skipped stale Step 0, failure as success)

The suite's `WATCH_CHILD` (seams stubbed, no prefreeze) against the live copies (`probe_watch.pyt.txt`):

| Params | Old live context | Landed context |
|---|---|---|
| `{}` | dispatched; argv `--lottery-data <abs V> --output <abs>/trse_context.json --k-clusters 5 --recommended-window-size 8` | skipped, Fresh |
| `k_clusters: 6` | — | dispatched, `--k-clusters 6` |
| `lottery_data` = V absolute / V relative | — | skipped (same file as frozen) |
| `output: sub/other.json` | — | dispatched, `--output <abs>/sub/other.json` |
| `output` = absolute live path | — | skipped |
| `--force-step 0` | — | dispatched, same argv |
| `lottery_data: nope.json` | — | `freshness_hard_failure`, decision `proceed / skip_on_fail` |
| `output_file: zz.json` | — | dropped; skipped |

In every case the file the check read is the file in argv (`agents/watcher_agent.py:2123`, `:2241`). No case skipped a
stale context or turned a failure into success.

### Class 4 (landing blocked with no clear message)

Every stop and refusal in the runs above printed a `STOP check failed: …` or `UNDO REFUSED: …` line with the cause.
The busy check against the real main tree lists nothing today (read-only `/proc` scan), so the landing is not
blocked now. One narrow case gives a traceback, A1 below.

## Notes (not breaks)

- **A1. SIGKILL inside the undo.** The undo copies the history to `EV/history.not_landed.json`, then removes the
  tree copy (`move_file`, `scripts/step0_landing_refresh.py:200-213`). A kill between the two leaves both. The rerun
  then says "no RESULT line … to undo it: --undo-interrupted EV"; that command raises
  `FileExistsError: EV/history.not_landed.json` from `move_file` (`:204`) as a traceback, exit 1. No data lost (both
  copies equal; live = before), and the runbook has no row for it. Needs a SIGKILL or power loss in a millisecond
  window. Fix idea: in `undo_interrupted`, if the destination exists with the same sha256, just remove the tree copy.
- **A2.** After a kill after the swap, the rerun line still says "to undo it: --undo-interrupted" (`:294`); the undo
  then refuses correctly with "it was replaced … Report". The runbook table row 4 covers the state. Wording only.
- **A3.** A stop at the `no history file yet` precondition prints `RESULT: … evidence <folder>` for a folder that is
  never created (`:693`; the folder is made only after the preconditions). Cosmetic.
- **A4.** `output: ""` or `null` in params: the check reads `<REPO_ROOT>/trse_context.json` (`agents/watcher_agent.py:1068-1072`)
  while the argv has no `--output` (empty values are dropped), so the child writes its default `trse_context.json`
  relative to WATCHER's working directory. Same file when WATCHER runs from the repo root. Contrived input.
- **A5.** An explicit dataset whose basename is `daily3.json` (any directory) is mapped to the frozen version in both
  the check and argv. Consistent; P0.5 behaviour, ALREADY RECORDED.
- **A6.** A Step 0 started during the landing waits on the context lock and, after the landing, replaces the landed
  file without a four-field check. Its history carry adds nothing. Outside actor; ALREADY RECORDED (ATTACK 1 N4,
  ATTACK 3 N4).

## Files

This report; `data/attack4/` (not for landing: copy-in check, suite output, main before/after, live copies, driver
text files, run outputs). Scratch `/mnt/scratch/tfm_worktrees/sub/s6j_scratch/` can be deleted.
