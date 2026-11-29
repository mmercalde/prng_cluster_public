# ATTACK 3: Step 0 (TRSE) repair, fix pass 2 (one read, signal undo, cross-filesystem move, busy check, lock file)

Team Alpha attack agent, 2026-11-28. Worktree `/mnt/scratch/tfm_worktrees/sub/20261128-143303-s6h_step0attack3`, on
`5c0e8d2` plus the fix-pass-2 files. I wrote none of this code. **Nothing was committed or pushed. No pipeline,
WATCHER or real Step 0/Step 1 run touched the main tree. No relay was run. No GPU (`CUDA_VISIBLE_DEVICES=""` on every
python command). No rigs, no ssh.** The main tree was only read. Its `trse_context.json`, `daily3.json`,
`daily3_current.json` and the version file were copied out, and every run used those copies. No draw values were
printed. The dates in the outputs quoted here are masked.

## Prior record

### Searches run

1. Reused, not redone: the Prior record sections of `READY_STEP0_FIX2_20261128.md` (searches 1-3, which cover
   `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`,
   `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`), attack 1
   (`/home/michael/tfm_worktrees/sub/20261128-120355-s6c_step0attack/docs/drafts/step0_repair_v1/ATTACK_STEP0_REPAIR_20261128.md`)
   and attack 2 (`.../20261128-132703-s6f_step0attack2/docs/drafts/step0_repair_v1/ATTACK2_STEP0_REPAIR_20261128.md`).
2. Added, in the main tree, same scope:
   - `/bin/grep -rIlE 'step0_landing_refresh|undo_this_run|history\.not_landed|LEFT in the tree|live context still unchanged' <scope>`:
     no hits.
   - `/bin/grep -rIlE 'trse_context_confirmed_windows|context_identity|Step 0 \(TRSE\) repair' <scope>`: one hit,
     `docs/TODO_CONSOLIDATED.md:132` (the item 6 row that schedules this repair). Read.
3. Read: main `logs/e2e_session/OWNER_RULING_step0_build_20261128.txt` (items 1-5), the runbook, the four READY reports'
   headers and FIX2 in full, attack 1 and attack 2 notes sections.

### Documents that decide or record this subject

| Doc | Where | What |
|---|---|---|
| main `logs/e2e_session/OWNER_RULING_step0_build_20261128.txt` | items 1-5 | F2-A + F3-A; old run trees left as they are; cap 50; four-field landing refresh; Beta after the build |
| main `docs/TODO_CONSOLIDATED.md` | `:132` | the repair is scheduled as the first piece of item 6 |
| `READY_STEP0_FIX2_20261128.md` | fixes 1-5, Open 1-4 | the code under attack; Open 2 (busy check may false-stop) and Open 3 (a stop may leave the history file) |
| attack 2 | K1-K5, N-a, notes | the breaks fix pass 2 answers; n1 type strictness; manifest path |
| attack 1 | E1, N1-N5 | N1 fork children import from the main tree; N4 nothing in code enforces the four-field rule |
| `RUNBOOK_STEP0_LANDING_REFRESH_20261128.md` | "After a stop" | after any stop: report and wait for a ruling, no retry |

### Labels

| Item | Label |
|---|---|
| B: none | - |
| N1 undo moves the only in-tree history copy out after an outside Step 0 | NEW |
| N2 rerun after an exit 3 or a SIGKILL is blocked with a message that names the wrong cause | NEW (the block itself: ALREADY RECORDED, FIX2 Open 3) |
| N3 WATCHER Step 0 freshness can raise on a bad pointer before the clean P0.5 block | NEW |
| N4 busy check: false stops from `claude -p` agents, misses `-m` with PYTHONPATH | NEW (false stops in general: ALREADY RECORDED, FIX2 Open 2) |
| N5 loader with no frozen dataset applies Rule A unchecked | ALREADY RECORDED (`trse_context_io.py:209-211`, design; same as 5c0e8d2) |
| Suite run 1 HYGIENE red | NEW, caused by me, not by the code |
| Anything that changes a ruling | none |

### Not searched

The host outside `/home/michael/tfm_worktrees`, `/mnt/scratch` and the main tree; ser8 archives; the private
repository; project files not in the repository (including `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`);
chat with the owner. I did not reread the design `step0_design_v1.md` in full; I relied on the READY reports for it.

## Set-up

- Copied the 10 changed or new code files and all of `docs/drafts/step0_repair_v1/` from s6g (`git -C $S status
  --porcelain`, without `data/`) with `cp -p`. `sha256sum -c` against the 35 rows of the FIX2 landing table: 35/35 OK
  (`data/attack3/setup_expect_sha256.txt`).
- Copies of the live files: `data/attack3/live_copies/` with `SHA256SUMS` (context `c5c5d6e1…`, dataset `51364816…`,
  pointer `ef327526…`). The main-tree sha256 values were the same at the start and the end (see Held).
- Each landing test ran on a fresh copy tree (`mktree.sh.txt`: this worktree's code + `miner/` + the live copies) under
  `/mnt/scratch/tfm_worktrees/sub/s6h_scratch/trees/`. The driver (`drive.pyt.txt`) loads the real
  `scripts/step0_landing_refresh.py` and calls `main()`, with one hook that fires a signal or an outside action at a
  chosen point. Then a plain rerun of the script on the same tree.

## BREAKS

**NONE** under the owner's four classes.

## Landing script, end to end, on copies of the live files

Clean run: exit 0, `RESULT: DONE`. The four fields MATCH (`short_persistence`, `0.8275`, `True`, `18068`), the carry
kept 20, trimmed 0, the loader accepts with the frozen dataset, Rule A ACTIVE (`logs/run1_clean.out`).

Stop and rerun (each on a fresh tree; "rerun" is a plain second run of the script):

| Where it was stopped | Exit | Live context | History file | Lock | Rerun |
|---|---|---|---|---|---|
| SIGTERM during the Step 0 child | 1 | byte-identical | never made | absent | 0, 20 entries |
| SIGTERM inside the carry, lock held, right after its write | 1 | byte-identical | moved to evidence | left | 0, 20 |
| SIGTERM after the carry | 1 | byte-identical | moved to evidence | left | 0, 20 |
| Ctrl-C (SIGINT) after the carry | 1 | byte-identical | moved | left | 0, 20 |
| SIGHUP after the carry | 1 | byte-identical | moved | left | 0, 20 |
| SIGTERM after the carry, then SIGINT + SIGTERM during the undo's move | 1 | byte-identical | moved (second signals ignored) | left | 0, 20 |
| SIGTERM after the carry, evidence on `/dev/shm` (tmpfs; tree on ext4) | 1 | byte-identical | moved across filesystems | left | 0, 20 |
| SIGTERM right after `os.replace` (before `swapped = True`) | 3 | replaced (recheck at `:494-498` caught it) | kept, 20 | left | 1, see N2 |
| SIGTERM during the after-checks | 3 | replaced | kept, 20 | left | 1, see N2 |
| SIGKILL after the carry | 137 | byte-identical | left in tree, 20 | left | 1, see N2 |
| outside Step 1 append between carry and swap | 1 | byte-identical | LEFT in tree, 21, logged | left | 1 (by design, FIX2 Open 3) |
| outside Step 0 replaces live between carry and swap | 1 | changed by the outsider | moved out; see N1 | left | 1 |

In every case: no temp file left in the root, no Step 0 child left alive, no duplicate entry (every rerun that landed
holds 20 entries and 20 carried keys). Logs: `data/attack3/logs/<mode>.drive.out` and `.rerun.out`.

## Other targets, by class

- **Class 1 (live files).** Step 0 writes the context with `write_json_atomic` (`trse_step0.py:807`;
  `trse_context_io.py:286-312`) only after the carry succeeded (`trse_step0.py:904-915`). The landing swap is one
  `os.replace` after a sha256-checked, fsynced temp copy (`scripts/step0_landing_refresh.py:430-451`). The undo never
  removes a lock file and never moves a file holding another writer's entry (`:256-262`; table row "outside Step 1
  append"). The carry is idempotent by content keys (`trse_context_io.py:453-458`), so the reruns added nothing twice.
- **Class 2 (Rule A).** Rule A reads only `regime_type`, `regime_type_confidence` and `regime_stable`
  (`window_optimizer_bayesian.py:647-660`, `window_optimizer_integration_final.py:3017-3029`); the window ceiling
  formula uses no other context field. On the live copies the old and new contexts give the same three values, so
  the same decision (ACTIVE). Both readers' Rule A text is byte-identical to 5c0e8d2 (suite gate G9-diff). Step 1 freezes
  the dataset before it runs (`window_optimizer.py:2077` onward), and the partition workers fork
  (`window_optimizer_integration_final.py:3275`, `set_start_method('fork')`), so the freeze is in every Rule A process
  and a context of another dataset is refused there (suite G9-part, K1-oneread).
- **Class 3 (WATCHER).** The manifest now passes only the four keys `trse_step0.py` accepts
  (`agent_manifests/trse.json:16-21`; `trse_step0.py:819-822`). `lottery_data` is a P0.5 dataset key
  (`agents/watcher_agent.py:499`), so Step 0 gets the frozen absolute path, the same file WATCHER's freshness check
  hashes (`:1045`). Freshness compares sha256, record count, cut-off and both params; a Step 1 write-back no longer
  touches the context. A Step 0 that exits non-zero still goes down the R-1 skip_on_fail path (`:1228-1255`): the
  pipeline goes on to Step 1 with a "may be stale" warning, the same as 5c0e8d2. Step 1 then refuses a context whose
  identity does not name its dataset, so the stale context gets default bounds.
- **Class 4 (landing blocked).** Every stop I made printed a `STOP ...` line naming the check and a `RESULT:` line, and
  the runbook says to report and wait after any stop. N2 is the one place the message names the wrong cause.

## NOTES (not breaks)

- **N1. The undo can move the only in-tree copy of the history out.** If another Step 0 replaces the live context in the
  gap between the landing's carry and its swap, the swap check stops the run (`:430`). The undo then moves the history
  file out (`:499-502`), because every entry in it is a carried legacy entry (`:256-258`). The tree is left with a live
  context with 0 `confirmed_windows` and no history file. The 20 entries survive only in the evidence folder
  (`history.not_landed.json` and `trse_context.before.json`). Shown: `outside_step0_before_swap.drive.out`. It needs an
  outside Step 0 started after the busy check, in a window of milliseconds, so it is not a break. Fix: run the undo only
  when the live sha256 still equals `live_sha0`, otherwise leave the file and log it.
- **N2. A rerun after an exit 3 or a SIGKILL is blocked by a misleading message.** The message is `no history file yet
  ...; if it exists a Step 0 or Step 1 write ran since landing` (`:317-319`). After an exit 3 the landing is done but not
  verified. After a SIGKILL there is no `RESULT` line. In both cases the history file is this run's own. Nothing is lost
  and the live file is safe. The runbook covers exit 3 ("report; do not undo by hand") but not a killed run. One more
  sentence would close it: "if the last run's `refresh.log` has no RESULT line, the history file is that run's carry".
- **N3. WATCHER's new Step 0 freshness check calls `p05_freeze_dataset()` outside any try** (`agents/watcher_agent.py:1045`).
  A broken pointer now raises out of `run_step` before the clean P0.5 block (`blocked_by: dataset_authority_p0_5`,
  `:2161-2235`). The pipeline loop has only a `finally` (`:3349`), so WATCHER stops with a traceback. That is loud, and it
  is not a success. Shown by reading, not run.
- **N4. Busy check edges.** Today's scan of the main tree lists nothing, so the landing would not be blocked. But two
  `claude -p` agent processes on the box have argv that matches `RUNNING_RE` (`:59`; their prompts name
  `watcher_agent`). If one runs with its cwd in the main tree, or holds a file in the tree open, the landing stops. It
  stops with the pid named, and that is safe. The other way round, the check misses a `python3 -m agents.watcher_agent`
  started from `~` with `PYTHONPATH` set to the tree, which holds no tree file open. Both shown with fake processes;
  only the miss case is a gap, and it needs an unusual launch.
- **N5. A Rule A process with no frozen dataset is not checked** (`trse_context_io.py:255-258`). It prints "identity not
  checked" and applies the context, the same as 5c0e8d2. Every Step 1 path I found freezes first, so this is a status
  (ALREADY RECORDED, design).
- **N6. The suite's own temp trees show as `trse_step0.py` processes** in `ps` while it runs. A landing run started then
  would not stop for them (other tree). Seen only.

## Held (what I ran)

| Run | Result |
|---|---|
| `tests/test_step0_trse_repair.py`, run 1 | 37/38, `HYGIENE` FAIL: `new: ['!! __pycache__/', '!! scripts/__pycache__/'] main: False`. **Caused by me**: at 14:40:58 I imported this worktree's `trse_context_io` and landing script for a read-only busy scan while the suite ran; the two `.pyc` files carry that time stamp. `main: False` means the main tree was unchanged. Log `data/attack3/logs/suite_run1_contaminated.txt` (`84cc0383…`) |
| same, run 2 (my two cache folders removed, nothing else touched while it ran) | **38/38 PASS, HYGIENE PASS, `COMPLETION SENTINEL: PASS`**, exit 0. Log `data/attack3/logs/suite_run2.txt` (`0027ef93e1fc77e2…`) |
| landing script, 13 runs + reruns on live copies | table above |

Main tree, before and after: `trse_context.json` `c5c5d6e1…`, `daily3.json` `51364816…`, `daily3_current.json`
`ef327526…`; the same three values after all runs. No history file or lock file in the main tree at either time.

## Files (all under `data/attack3/`, not for landing)

- `setup_expect_sha256.txt`: the 35 sha256 rows checked at set-up.
- `live_copies/`: copies of the four live files with `SHA256SUMS`.
- `logs/`: every driver and rerun output, both suite logs, `run1_clean.out`.
- `drive.pyt.txt`, `mktree.sh.txt`, `runmode.sh.txt`: the driver and helpers (text files; no `.py` under `data/`).
- `SHA256SUMS`: sha256 of every file above.
