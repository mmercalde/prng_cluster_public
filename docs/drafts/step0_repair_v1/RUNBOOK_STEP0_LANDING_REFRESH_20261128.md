# Runbook: the one Step 0 refresh at landing (Step 0 TRSE repair)

Team Alpha build agent, 2026-11-28. Fix pass 1 (attack break E1) rewrote this runbook: the stop rules are now
enforced by the commands, not by prose. **The owner runs it, by hand, once, in the main tree.** CPU only, about
5 s for Step 0.

**When: right after the landing commit of the Step 0 repair, and before any WATCHER `--start-step 0` run.** A
Step 0 run first would read the live context as `NO_IDENTITY`, recompute it and replace it with no four-field
check (attack note N4). Nothing in the code enforces the four-field rule; landing order is the guard.

## Prior record

- Searches: this runbook rests on the build report `READY_STEP0_CODE_20261128.md` and the fix report
  `READY_STEP0_FIX1_20261128.md` (same folder), whose Prior record sections list the searches.
- Documents: owner ruling 2026-11-28 item 4 (`logs/e2e_session/OWNER_RULING_step0_build_20261128.txt`, main
  tree); design `/home/michael/tfm_worktrees/_review/step0_design_v1.md` section 4 last paragraph and section 7 Q1;
  attack report `ATTACK_STEP0_REPAIR_20261128.md` E1 and N4 (s6c worktree).
- Labels: the refresh with a four-field check: ALREADY RECORDED (owner ruling item 4). The script
  `scripts/step0_landing_refresh.py`: NEW (fix for attack E1, NEW there).
- Not searched: the host outside the trees, ser8, the private repository, project files outside the repo.

## What it does

One command, `scripts/step0_landing_refresh.py`, does every step in one process. Each check is an `if` that
exits; nothing is piped into `tee` and no check is an `a && echo OK` list. Why a script and not shell lines: the
old runbook's shell lines lost every failure to `tee` and `&&`/`||` lists, so run as a script it replaced the live
file with a field different and after a failed carry (attack E1). In one process that cannot happen.

In order:

1. **Preconditions.** The tree has `trse_context_io.py`, `trse_step0.py`, `trse_context.json`,
   `agent_manifests/trse.json`, `miner/dataset_authority.py`; `trse_context_io` is imported from this tree; no
   history file `trse_context_confirmed_windows.json` exists yet; no `watcher_agent.py`, `window_optimizer.py` or
   `trse_step0.py` process runs with its working directory in this tree; the evidence folder is new.
2. **Evidence.** A new folder `logs/e2e_session/step0_landing_refresh_<UTC time>/` (never `/tmp`): a copy of
   the live context (evidence only, never restored from), sha256 of the live context, `daily3.json` and
   `daily3_current.json`, and `refresh.log` with every line printed.
3. **Inputs from live sources.** The dataset from `miner/dataset_authority.py` `resolve_dataset_path("daily3.json")`
   (the pointer `daily3_current.json`); it must be an absolute published version file whose sha256 equals the
   pointer's. `k_clusters` and `recommended_window_size` from `agent_manifests/trse.json` `default_params`; both
   must be integers.
4. **Step 0 into a candidate file** in the evidence folder (`--force`). Stop unless it exits 0 and writes the
   candidate. The candidate's `context_identity` must name the pointer's sha256, record count and last draw,
   and the manifest params. The live context must be unchanged by the run.
5. **The four-field check.** `regime_type`, `regime_type_confidence`, `regime_stable`, `n_draws`: same key
   present, same type, same value, no tolerance. Any difference: stop.
6. **Carry and verify.** `trse_context_io.carry_legacy_windows` copies the live file's `confirmed_windows` into the
   new history file. Stop unless the history holds exactly as many entries as the live file (20 today), the
   carry reports all kept and none trimmed, and every history entry equals its live entry as JSON values plus
   the one `carried_from` tag.
7. **The swap, last.** The live context must still have its starting sha256, and the candidate the sha256 that
   was checked. The candidate's bytes go to a temp file in the tree (mode bits of the live file), are fsynced,
   then `os.replace` puts them over `trse_context.json` in one atomic rename.
8. **After-checks (read only).** The live context equals the candidate; it is fresh by identity for the same
   dataset and params; the Step 1 loader accepts it with the pointer's dataset frozen; Rule A's inputs are
   printed (the rule itself stays in `window_optimizer_bayesian.py` and `window_optimizer_integration_final.py`).

If any check before the swap fails, the script stops, says which check, and exits 1. The live context is then
byte-identical to before (the script checks this and says so). If the carry had already made the history file,
that file is moved into the evidence folder as `history.not_landed.json` (the same entries are still in the live
context), so the tree is as before and a rerun is not blocked.

[fix pass 2, 2026-11-28] The same undo runs on Ctrl-C, SIGTERM and SIGHUP: the script prints
`STOP interrupted: ...`, moves the history file out, prints a `RESULT: STOPPED ... [interrupted: ...]` line and exits 1
(3 if the replace had already happened). The move is copy, check, remove, so an `--evidence-dir` on another
filesystem works. The history file is moved under the history lock, and only if it holds nothing but this run's
carried entries; if another writer added an entry it is left in the tree and the log says `LEFT in the tree`.
The lock file `trse_context_confirmed_windows.json.lock` is never removed (it is git-ignored, `.gitignore:48`,
and does not block a rerun). The busy-process precondition now also sees a pipeline process started from
outside the tree (by its command line or its open files), and any process holding the live context, the history
file or its lock open.

[fix pass 3, 2026-11-28] Two more guards. (a) **Context lock.** The script takes `trse_context.json.lock` (beside
the live file) first, before it reads the live context, and holds it to its very end, through the undo or the
swap. Step 0 holds the same lock from its carry through its replace. So no Step 0 can carry and then replace the
live file inside the run (Beta R2 finding 4); a Step 0 that starts during the run waits, and goes on after it.
If another process holds the lock for 60 s, the run stops at `context lock taken`. The lock file is never removed
and is git-ignored. (b) **Pointer recheck.** Just before the swap the script reads `daily3_current.json` again;
if it no longer names the dataset Step 0 used (sha256, record count, version, file name, last draw), it stops
before the swap (exit 1). A publication after the swap is caught by the after-check (exit 3) (Beta R2 finding 5).

## Commands

```bash
(
set -euo pipefail
cd /home/michael/distributed_prng_analysis
source ~/venvs/torch/bin/activate
export CUDA_VISIBLE_DEVICES=""
git log --oneline -1          # must be the landing commit of the Step 0 repair
python3 scripts/step0_landing_refresh.py
); echo "RUNBOOK EXIT $?"
```

`set -euo pipefail` makes the shell stop at the first non-zero exit. The parentheses run it in a subshell, so a
stop ends the subshell, not the owner's terminal. The script's exit code is the result:

| Exit | Meaning | Live `trse_context.json` |
|---|---|---|
| 0 | all checks passed, replaced, after-checks passed | replaced by the candidate |
| 1 | STOP before the replace (the last `STOP check failed: ...` line says which) | byte-identical to before |
| 2 | bad arguments | not touched |
| 3 | replaced, but an after-check failed | replaced; report, do not undo by hand, do not rerun (section "Interrupted run") |
| none (killed) | SIGKILL or power loss; no `RESULT` line in `refresh.log` | see section "Interrupted run" |

Expect on today's files (dry run on copies, fix report): Step 0 exit 0; `short_persistence`, `0.8275`, `True`,
`18068` all MATCH; `20 confirmed_windows entries carried: kept 20, trimmed by the 50-entry cap 0`; `SWAP`;
`RESULT: DONE`.

## Stop rules (each is enforced by the script; any one stops it and the live file stays as it was)

- a precondition fails (missing file, history file already there, a pipeline process running in the tree, the
  evidence folder already there);
- the dataset does not resolve, is not a published version file, or its sha256 differs from the pointer;
- the manifest params are not integers;
- Step 0 exits non-zero or writes no candidate, or the candidate's identity does not name the pointer's dataset;
- any of the four fields differs (no tolerance, no retry with other params);
- the carry fails, or the history does not hold every live entry, equal as JSON values;
- the live context or the candidate changed between the checks and the swap;
- the context lock is held by another process for 60 s (a Step 0 is writing);
- the pointer no longer names the dataset Step 0 used, just before the swap.

After a stop: report `RESULT` and the evidence folder to the owner and wait for a ruling. Do not retry with other
params.

## Interrupted run (exit 3, or killed with no RESULT line)

[fix pass 3, attack 3 N2] Find the run's evidence folder: the `RESULT` line names it, or it is the newest
`logs/e2e_session/step0_landing_refresh_*`. Then see which state the tree is in:

```bash
cd /home/michael/distributed_prng_analysis
EV=logs/e2e_session/step0_landing_refresh_<UTC time>      # that run's folder
grep -E '^(STOP|RESULT)' "$EV/refresh.log"                # no RESULT line = killed
sha256sum trse_context.json
cat "$EV/before.sha256" "$EV/candidate.sha256" 2>/dev/null
ls -l trse_context_confirmed_windows.json 2>/dev/null
```

| State | Live context | History file in the tree | What to do |
|---|---|---|---|
| exit 1 (any stop, Ctrl-C, SIGTERM, SIGHUP) | = `before.sha256` | none (moved to `$EV/history.not_landed.json`), unless the log says `LEFT in the tree` | report; a rerun is allowed only if no history file is in the tree |
| killed before the carry | = `before.sha256` | none | a plain rerun is allowed (it makes a new folder) |
| killed after the carry, before the replace | = `before.sha256` | yes, this run's 20 carried entries | a rerun stops at `no history file yet` and names this run. Finish the undo, then rerun: `python3 scripts/step0_landing_refresh.py --undo-interrupted "$EV"` (exit 0 = `UNDONE`) |
| exit 3, or killed after the replace | = `candidate.sha256` | yes, this run's carry (20) | the landing is done but not verified. Report the `STOP` line; do not undo by hand and do not rerun |

`--undo-interrupted` (run with the venv active, CPU only) takes the context lock and changes nothing (exit 1,
`UNDO REFUSED`) unless `$EV/refresh.log` has no `RESULT` line, the live context still has the sha256 in
`$EV/before.sha256`, and the history file exists. It then moves the history file to `$EV/history.not_landed.json`
with the same rules as the script's own undo (under the history lock; only if every entry is a carried legacy
entry) and writes `$EV/UNDO_INTERRUPTED.txt`. The same 20 entries are still in the live context.

Lock files `trse_context.json.lock` and `trse_context_confirmed_windows.json.lock` stay in every case. Never remove
them; they are git-ignored and do not block a rerun.

If the exit-3 stop was `Step 1 loader accepts it` after a publication (the pointer moved after the swap), the live
context is built on the older dataset. Its 20 entries are in the history file. The next Step 0 will find it stale
by identity and rebuild it; that carry adds nothing (the new context has no `confirmed_windows`). Whether to run
that Step 0 now is the owner's call.

## Not covered

Other run trees with their own copy of `trse_context.json` are left as they are (owner ruling 2026-11-28 item 2).
Under the strict loader they get default bounds until someone refreshes them.
